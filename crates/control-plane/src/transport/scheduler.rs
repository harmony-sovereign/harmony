//! Priority-isolated QUIC stream pools, overlay-safe MTU profiles, and
//! deterministic transport fault classification for Wi-Fi-resilient hops.

use super::TransportError;
use protocol::{Message, RpcErrorCode};
use std::fmt;
use std::str::FromStr;
use std::time::Duration;

/// RFC 9000 minimum QUIC UDP payload size used as the automatic blackhole downgrade floor.
pub const BLACKHOLE_FLOOR_MTU: u16 = 1200;

/// Bounded same-hop retry backoff schedule (in milliseconds) for transient Wi-Fi loss.
pub const TRANSIENT_RETRY_BACKOFFS_MS: [u64; 3] = [40, 100, 220];

const MAX_POOLED_CONTROL_STREAMS: usize = 8;
const MAX_POOLED_ACTIVATION_STREAMS: usize = 16;
const MAX_POOLED_BULK_STREAMS: usize = 4;

/// QUIC stream priority class isolating control-plane RPCs from activation bursts
/// and bulk shard/adapter transfers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum StreamClass {
    Control = 100,
    Activation = 10,
    BulkTransfer = 0,
}

impl StreamClass {
    /// Quinn `SendStream::set_priority` value for this stream class.
    pub const fn priority(self) -> i32 {
        self as i32
    }

    /// Classify an outbound [`Message`] into its isolated [`StreamClass`].
    pub fn for_message(msg: &Message) -> Self {
        match msg {
            Message::Ping(_)
            | Message::Pong(_)
            | Message::PeerHeartbeat(_)
            | Message::PeerRegister(_)
            | Message::RegisterAck(_)
            | Message::PeerDirectorySync(_)
            | Message::ClaimLayersRequest(_)
            | Message::ClaimLayersResponse(_)
            | Message::CancelSessionRequest(_)
            | Message::DiscoCommitRequest(_)
            | Message::EvictCacheRequest(_)
            | Message::Ack(_)
            | Message::Error(_)
            | Message::SplitSliceRequest(_)
            | Message::SplitSliceResponse(_)
            | Message::GetClusterAssignmentRequest(_)
            | Message::ClusterAssignmentResponse(_)
            | Message::PublishCentroids(_) => Self::Control,

            Message::ForwardRequest(_)
            | Message::ForwardResponse(_)
            | Message::VerifyBatchRequest(_)
            | Message::VerifyBatchResponse(_)
            | Message::DiscoDraftRequest(_)
            | Message::DiscoVerifyResponse(_)
            | Message::ExportKvSnapshotRequest(_)
            | Message::ExportKvSnapshotResponse(_)
            | Message::ImportKvSnapshotRequest(_)
            | Message::RagQueryRequest(_)
            | Message::RagQueryResponse(_)
            | Message::SubQueryRequest(_)
            | Message::SubQueryResponse(_) => Self::Activation,

            Message::AdapterManifestRequest(_)
            | Message::AdapterManifestResponse(_)
            | Message::AdapterChunkRequest(_)
            | Message::AdapterChunkResponse(_)
            | Message::ShardManifestRequest(_)
            | Message::ShardManifestResponse(_)
            | Message::ShardChunkRequest(_)
            | Message::ShardChunkResponse(_)
            | Message::RagIngestRequest(_)
            | Message::RagIngestResponse(_)
            | Message::RagDocListRequest(_)
            | Message::RagDocListResponse(_)
            | Message::RagDocDeleteRequest(_)
            | Message::RagDocDeleteResponse(_) => Self::BulkTransfer,
        }
    }
}

/// Per-peer idle bidirectional stream pools isolated by [`StreamClass`].
#[derive(Default)]
pub(super) struct PriorityStreamPools {
    control: Vec<(quinn::SendStream, quinn::RecvStream)>,
    activation: Vec<(quinn::SendStream, quinn::RecvStream)>,
    bulk: Vec<(quinn::SendStream, quinn::RecvStream)>,
}

impl PriorityStreamPools {
    pub(super) fn pop(
        &mut self,
        class: StreamClass,
    ) -> Option<(quinn::SendStream, quinn::RecvStream)> {
        match class {
            StreamClass::Control => self.control.pop(),
            StreamClass::Activation => self.activation.pop(),
            StreamClass::BulkTransfer => self.bulk.pop(),
        }
    }

    pub(super) fn push(
        &mut self,
        class: StreamClass,
        send: quinn::SendStream,
        recv: quinn::RecvStream,
    ) {
        let (pool, cap) = match class {
            StreamClass::Control => (&mut self.control, MAX_POOLED_CONTROL_STREAMS),
            StreamClass::Activation => (&mut self.activation, MAX_POOLED_ACTIVATION_STREAMS),
            StreamClass::BulkTransfer => (&mut self.bulk, MAX_POOLED_BULK_STREAMS),
        };
        if pool.len() < cap {
            pool.push((send, recv));
        }
    }
}

/// Overlay-safe DPLPMTUD upper-bound profiles (`--mtu-profile <lan|wifi|vpn-overlay>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MtuProfile {
    #[default]
    Lan,
    Wifi,
    VpnOverlay,
}

impl MtuProfile {
    /// DPLPMTUD UDP payload upper bound for this profile.
    pub const fn mtu_upper_bound(self) -> u16 {
        match self {
            Self::Lan => 1452,
            Self::Wifi => 1360,
            Self::VpnOverlay => 1280,
        }
    }

    /// Stepwise downgrade on suspected PMTUD blackhole, floored at [`BLACKHOLE_FLOOR_MTU`].
    pub const fn downgrade_on_blackhole(current_mtu: u16) -> u16 {
        if current_mtu > 1360 {
            1360
        } else if current_mtu > 1280 {
            1280
        } else {
            BLACKHOLE_FLOOR_MTU
        }
    }
}

impl fmt::Display for MtuProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lan => f.write_str("lan"),
            Self::Wifi => f.write_str("wifi"),
            Self::VpnOverlay => f.write_str("vpn-overlay"),
        }
    }
}

impl FromStr for MtuProfile {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "lan" => Ok(Self::Lan),
            "wifi" | "wi-fi" => Ok(Self::Wifi),
            "vpn-overlay" | "vpn_overlay" | "vpn" | "overlay" => Ok(Self::VpnOverlay),
            other => Err(format!(
                "invalid --mtu-profile '{other}'; expected lan, wifi, or vpn-overlay"
            )),
        }
    }
}

/// Fault classification separating transient Wi-Fi loss from codec mismatches,
/// session KV offset desyncs, worker overload timeouts, and hard stage failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TransportFaultClass {
    TransientTransport,
    CodecMismatch,
    OffsetMismatch { cache_holds: u32 },
    WorkerOverloadTimeout,
    HardStageFailure,
}

/// Classify a [`TransportError`] into [`TransportFaultClass`].
pub fn classify_transport_error(err: &TransportError) -> TransportFaultClass {
    match err {
        TransportError::Timeout { .. } => TransportFaultClass::TransientTransport,
        TransportError::Io(msg) if msg.to_ascii_lowercase().contains("connection lost") => {
            TransportFaultClass::HardStageFailure
        }
        TransportError::Io(_) => TransportFaultClass::TransientTransport,
        TransportError::Codec(_) => TransportFaultClass::CodecMismatch,
        TransportError::Remote { message, .. } if is_offset_mismatch_message(message) => {
            TransportFaultClass::OffsetMismatch {
                cache_holds: parse_offset_mismatch_cache_holds(message),
            }
        }
        TransportError::Remote {
            code: RpcErrorCode::Internal,
            message,
        } if is_worker_overload_timeout_message(message) => {
            TransportFaultClass::WorkerOverloadTimeout
        }
        TransportError::Remote {
            code: RpcErrorCode::BadRequest,
            message,
        } if is_codec_mismatch_message(message) => TransportFaultClass::CodecMismatch,
        TransportError::Bind(_)
        | TransportError::Connect(_)
        | TransportError::PeerIdMismatch { .. }
        | TransportError::NoConnection(_)
        | TransportError::Tls(_)
        | TransportError::Remote { .. }
        | TransportError::Closed => TransportFaultClass::HardStageFailure,
    }
}

/// Returns `true` when `message` describes a worker KV `OffsetMismatch`.
pub fn is_offset_mismatch_message(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    lower.contains("offsetmismatch") || lower.contains("offset mismatch")
}

/// Parse `cache holds <N> tokens` from an `OffsetMismatch` error message, defaulting to `0`.
pub fn parse_offset_mismatch_cache_holds(message: &str) -> u32 {
    let lower = message.to_ascii_lowercase();
    let Some(idx) = lower.find("cache holds") else {
        return 0;
    };
    let rest = &lower[idx + "cache holds".len()..];
    rest.split_whitespace()
        .next()
        .and_then(|tok| {
            tok.trim_matches(|c: char| !c.is_ascii_digit())
                .parse::<u32>()
                .ok()
        })
        .unwrap_or(0)
}

/// Returns `true` when `message` describes a worker-side `handler timed out` overload.
pub fn is_worker_overload_timeout_message(message: &str) -> bool {
    message.to_ascii_lowercase().contains("handler timed out")
}

fn is_codec_mismatch_message(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    lower.contains("wire")
        || lower.contains("codec")
        || lower.contains("dtype")
        || lower.contains("activation")
        || lower.contains("int8")
}

/// Compute a deterministic +/-20% jittered retry delay from [`TRANSIENT_RETRY_BACKOFFS_MS`].
pub fn jittered_retry_delay(attempt: usize, seed: u64) -> Duration {
    let base_ms = TRANSIENT_RETRY_BACKOFFS_MS
        [attempt.min(TRANSIENT_RETRY_BACKOFFS_MS.len().saturating_sub(1))];
    let hash = seed
        .wrapping_add(attempt as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        >> 32;
    let pct_offset = (hash % 41) as i64 - 20;
    let adjusted_ms = ((base_ms as i64) * (100 + pct_offset) / 100).max(1) as u64;
    Duration::from_millis(adjusted_ms)
}

#[cfg(test)]
#[path = "scheduler_tests.rs"]
mod tests;
