//! Disjoint transport-layer TLS / QUIC handshake rejection hook.
//!
//! Correlates TLS certificate verification rejections (`record_tls_rejection`)
//! with inbound QUIC accept failures (`notify_handshake_failed`) so `WARN` logs
//! include both the peer's certificate fingerprint and its remote socket address,
//! rate-limited via [`RejectionLogLimiter`].

use crate::network::rejection_log::{RejectionLogLimiter, RejectionReason, RejectionStage};
use std::collections::VecDeque;
use std::net::SocketAddr;
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

const RECENT_TLS_REJECTION_CAP: usize = 32;
const RECENT_TLS_REJECTION_TTL: Duration = Duration::from_secs(5);

/// Reason a peer was rejected during TLS certificate verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TlsRejectionReason {
    PeerNotInAllowlist,
    PeerRevoked,
}

impl From<TlsRejectionReason> for RejectionReason {
    fn from(reason: TlsRejectionReason) -> Self {
        match reason {
            TlsRejectionReason::PeerNotInAllowlist => Self::PeerNotInAllowlist,
            TlsRejectionReason::PeerRevoked => Self::PeerRevoked,
        }
    }
}

struct TlsRejectionTracker {
    recent: Mutex<VecDeque<(Instant, String, TlsRejectionReason)>>,
    limiter: RejectionLogLimiter,
}

impl TlsRejectionTracker {
    fn new() -> Self {
        Self {
            recent: Mutex::new(VecDeque::with_capacity(RECENT_TLS_REJECTION_CAP)),
            limiter: RejectionLogLimiter::default(),
        }
    }

    fn record_tls(&self, peer_id: &str, reason: TlsRejectionReason, now: Instant) {
        let mut recent = self.recent.lock().unwrap_or_else(PoisonError::into_inner);
        while recent
            .front()
            .is_some_and(|(ts, _, _)| now.saturating_duration_since(*ts) > RECENT_TLS_REJECTION_TTL)
        {
            recent.pop_front();
        }
        if recent.len() >= RECENT_TLS_REJECTION_CAP {
            recent.pop_front();
        }
        recent.push_back((now, peer_id.to_string(), reason));
    }

    fn notify_handshake_failed_at(
        &self,
        remote_addr: Option<SocketAddr>,
        err: &quinn::ConnectionError,
        now: Instant,
    ) {
        let correlated = {
            let mut recent = self.recent.lock().unwrap_or_else(PoisonError::into_inner);
            while recent.front().is_some_and(|(ts, _, _)| {
                now.saturating_duration_since(*ts) > RECENT_TLS_REJECTION_TTL
            }) {
                recent.pop_front();
            }
            recent.pop_back()
        };

        if let Some((_, peer_id, tls_reason)) = correlated {
            self.limiter.emit_rejection_warn_at(
                Some(&peer_id),
                remote_addr,
                RejectionStage::TlsHandshake,
                tls_reason.into(),
                now,
            );
            return;
        }

        let err_text = err.to_string();
        let fallback_reason = if err_text.contains("certificate_required") {
            Some(RejectionReason::MissingClientCert)
        } else if err_text.contains("bad_certificate")
            || err_text.contains("invalid peer certificate")
        {
            Some(RejectionReason::InvalidCertDer)
        } else {
            None
        };

        if let Some(reason) = fallback_reason {
            self.limiter.emit_rejection_warn_at(
                None,
                remote_addr,
                RejectionStage::TlsHandshake,
                reason,
                now,
            );
        }
    }
}

fn global_tracker() -> &'static TlsRejectionTracker {
    static TRACKER: OnceLock<TlsRejectionTracker> = OnceLock::new();
    TRACKER.get_or_init(TlsRejectionTracker::new)
}

/// Record a TLS certificate verification rejection for correlation in the QUIC accept loop.
pub(crate) fn record_tls_rejection(peer_id: &str, reason: TlsRejectionReason) {
    global_tracker().record_tls(peer_id, reason, Instant::now());
}

/// Notify the rejection logger that an inbound QUIC handshake failed.
pub(crate) fn notify_handshake_failed(
    remote_addr: Option<SocketAddr>,
    err: &quinn::ConnectionError,
) {
    global_tracker().notify_handshake_failed_at(remote_addr, err, Instant::now());
}

#[cfg(test)]
#[path = "rejection_tests.rs"]
mod tests;
