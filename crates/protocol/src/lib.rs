//! Core domain types and traits for the Harmony Sovereign distributed inference network.
//!
//! This crate defines the foundational protocol structures shared across all planes:
//! - Control plane (peer discovery, routing)
//! - Knowledge plane (federated RAG)
//! - Compute plane (distributed inference)
//! - Latency engine (quantization, speculative decoding)
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod activation;
pub mod codec;
pub mod error;
pub mod kv_cache;
pub mod messages;
pub mod moe;
pub mod serialization;
pub mod signing;
pub mod traits;
pub mod turboquant;
pub mod types;
pub mod wire_quant;

pub use activation::{
    decode_aswt_frame, encode_aswt_frame, AswtWireSnapshot, AswtWireTelemetry,
    ACTIVATION_HEADER_BYTES, ACTIVATION_MAGIC, ACTIVATION_WIRE_VERSION, FLAG_QUANT_INT8,
    MAX_ACTIVATION_RANK, MAX_WIRE_SEQ_LEN, VALID_ACTIVATION_FLAGS,
};
pub use codec::{ActivationCodec, CodecError, Fp16Codec, Int8PerTokenCodec};
pub use error::{sanitize_peer_error, ProtocolError, Result, MAX_SANITIZED_PEER_ERROR_LEN};
pub use kv_cache::{
    KvCacheConfig, KvCacheDType, KV_Q4_0_BLOCK_BYTES, KV_Q8_0_BLOCK_BYTES, KV_QUANT_BLOCK_SIZE,
};
pub use messages::*;
pub use moe::{
    CpuRepackMode, ExpertLayerStats, MoeConfigError, MoeLayerGeometry, MoeSplitMode, TensorRole,
    MAX_EXPERTS_PER_LAYER, MAX_TOP_K_EXPERTS,
};
pub use traits::*;
pub use turboquant::*;
pub use types::*;
pub use wire_quant::{
    negotiate_hop_wire_dtype, NegotiatedHopWire, PeerWireCapabilities, ResolvedWirePrecision,
    WireCodecNegotiator, WireQuantDirective, WireQuantMode, DEFAULT_WIRE_QUANT,
};

#[cfg(test)]
#[path = "lib_tests.rs"]
pub mod tests;
