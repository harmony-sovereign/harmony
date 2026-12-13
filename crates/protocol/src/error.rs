//! Protocol-level error types shared across all Harmony Sovereign planes and wire codecs.

use thiserror::Error;

/// Unified error returned by protocol framing, payload parsing, and trait contracts.
#[derive(Error, Debug)]
pub enum ProtocolError {
    /// Failed to interpret raw bytes or shape metadata in a [`crate::TensorPayload`].
    #[error("Failed to parse tensor payload: {0}")]
    TensorParse(String),

    /// Encountered an unexpected or incompatible [`crate::DataType`] for the operation.
    #[error("Unsupported data type: {0}")]
    UnsupportedDtype(String),

    /// Constructed a [`crate::LayerRange`] where `start >= end`.
    #[error("Invalid layer range: start={start}, end={end}")]
    InvalidLayerRange {
        /// Inclusive start layer index.
        start: u16,
        /// Exclusive end layer index.
        end: u16,
    },

    /// Transport or peer-connection failure surfaced at the protocol boundary.
    #[error("Network error: {0}")]
    Network(String),

    /// Bincode serialization or deserialization failure on a wire message.
    #[error("Serialization error: {0}")]
    Serialization(String),

    /// Advertised peer capability violates swarm invariants (e.g. vocab or layer mismatch).
    #[error("Peer capability mismatch: {0}")]
    PeerCapabilityMismatch(String),

    /// Invalid KV-cache offset, eviction, or snapshot migration state.
    #[error("KV cache state error: {0}")]
    KvCacheError(String),

    /// Requested operation is unsupported by the target backend implementation.
    #[error("Unsupported by this backend: {0}")]
    Unsupported(String),

    /// Execution error raised inside a compute or knowledge backend.
    #[error("Backend error: {0}")]
    Backend(String),

    /// Malformed, truncated, oversized, or version-mismatched length-prefixed wire frame.
    #[error("Wire frame error: {0}")]
    Frame(String),

    /// Activation tensor payload violates rank, element-count, or context bounds.
    #[error("Invalid activation payload: {0}")]
    InvalidActivation(String),
}

/// Convenience result alias using [`ProtocolError`].
pub type Result<T> = std::result::Result<T, ProtocolError>;
