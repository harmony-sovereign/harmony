//! Bounded, deterministic rate limiter and structured `WARN` logger for
//! gateway peer admission and allowlist rejections.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Default cooldown window between repeated `WARN` logs for the same rejection key.
pub const DEFAULT_REJECTION_LOG_COOLDOWN: Duration = Duration::from_secs(30);
/// Maximum number of distinct rejection keys tracked in memory before oldest-entry eviction.
pub const DEFAULT_REJECTION_LOG_MAX_KEYS: usize = 1024;

/// Control-plane or transport stage where a peer was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RejectionStage {
    TlsHandshake,
    RpcAllowlist,
    RpcAdmission,
    LanBeacon,
}

impl RejectionStage {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TlsHandshake => "tls_handshake",
            Self::RpcAllowlist => "rpc_allowlist",
            Self::RpcAdmission => "rpc_admission",
            Self::LanBeacon => "lan_beacon",
        }
    }
}

/// Explicit, secret-free reason a peer was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RejectionReason {
    PeerNotInAllowlist,
    PeerRevoked,
    InvalidCertDer,
    MissingClientCert,
    AdmissionProofInvalid,
}

impl RejectionReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PeerNotInAllowlist => "peer_not_in_allowlist",
            Self::PeerRevoked => "peer_revoked",
            Self::InvalidCertDer => "invalid_cert_der",
            Self::MissingClientCert => "missing_client_cert",
            Self::AdmissionProofInvalid => "admission_proof_invalid",
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct WindowState {
    window_start: Instant,
    last_emitted: Instant,
    suppressed: u64,
}

/// Bounded per-key rate limiter for gateway rejection `WARN` logs.
#[derive(Debug)]
pub struct RejectionLogLimiter {
    cooldown: Duration,
    max_keys: usize,
    entries: Mutex<HashMap<(String, RejectionStage, RejectionReason), WindowState>>,
}

impl Default for RejectionLogLimiter {
    fn default() -> Self {
        Self::new(
            DEFAULT_REJECTION_LOG_COOLDOWN,
            DEFAULT_REJECTION_LOG_MAX_KEYS,
        )
    }
}

impl RejectionLogLimiter {
    /// Create a rate limiter with the given cooldown window and maximum tracked key capacity.
    pub fn new(cooldown: Duration, max_keys: usize) -> Self {
        Self {
            cooldown,
            max_keys: max_keys.max(1),
            entries: Mutex::new(HashMap::new()),
        }
    }

    /// Number of tracked keys currently retained in memory.
    pub fn tracked_len(&self) -> usize {
        self.entries
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    /// Check whether a `WARN` log should be emitted at `now` for `(key, stage, reason)`.
    ///
    /// Returns `Some(0)` on first sight, `None` while within the cooldown window, and
    /// `Some(suppressed_count)` on the first event after the window expires.
    pub fn check_at(
        &self,
        key: &str,
        stage: RejectionStage,
        reason: RejectionReason,
        now: Instant,
    ) -> Option<u64> {
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        let map_key = (key.to_string(), stage, reason);
        if let Some(state) = entries.get_mut(&map_key) {
            if now.saturating_duration_since(state.window_start) >= self.cooldown {
                let suppressed = state.suppressed;
                state.window_start = now;
                state.last_emitted = now;
                state.suppressed = 0;
                return Some(suppressed);
            }
            state.suppressed = state.suppressed.saturating_add(1);
            return None;
        }

        if entries.len() >= self.max_keys {
            if let Some(oldest_key) = entries
                .iter()
                .min_by_key(|(_, state)| state.last_emitted)
                .map(|(k, _)| k.clone())
            {
                entries.remove(&oldest_key);
            }
        }
        entries.insert(
            map_key,
            WindowState {
                window_start: now,
                last_emitted: now,
                suppressed: 0,
            },
        );
        Some(0)
    }

    /// Emit a rate-limited structured `tracing::warn!` if allowed by the cooldown window.
    pub fn emit_rejection_warn(
        &self,
        peer_id: Option<&str>,
        remote_addr: Option<SocketAddr>,
        stage: RejectionStage,
        reason: RejectionReason,
    ) {
        self.emit_rejection_warn_at(peer_id, remote_addr, stage, reason, Instant::now());
    }

    /// Clock-injectable variant of [`Self::emit_rejection_warn`] for deterministic tests.
    pub fn emit_rejection_warn_at(
        &self,
        peer_id: Option<&str>,
        remote_addr: Option<SocketAddr>,
        stage: RejectionStage,
        reason: RejectionReason,
        now: Instant,
    ) {
        let safe_peer_id = match peer_id.map(str::trim).filter(|id| !id.is_empty()) {
            Some(id) => id,
            None if reason == RejectionReason::MissingClientCert => "missing_client_cert",
            None => "unverified",
        };
        let limiter_key = if safe_peer_id != "unverified" && safe_peer_id != "missing_client_cert" {
            safe_peer_id.to_string()
        } else if let Some(addr) = remote_addr {
            addr.ip().to_string()
        } else {
            safe_peer_id.to_string()
        };

        if let Some(suppressed_count) = self.check_at(&limiter_key, stage, reason, now) {
            if let Some(addr) = remote_addr {
                tracing::warn!(
                    peer_id = %safe_peer_id,
                    remote_addr = %addr,
                    stage = stage.as_str(),
                    reason = reason.as_str(),
                    suppressed_count,
                    "rejected unauthorized peer connection"
                );
            } else {
                tracing::warn!(
                    peer_id = %safe_peer_id,
                    stage = stage.as_str(),
                    reason = reason.as_str(),
                    suppressed_count,
                    "rejected unauthorized peer connection"
                );
            }
        }
    }
}
