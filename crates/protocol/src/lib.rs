//! Core domain types and traits for the Harmony Sovereign distributed inference network.
//!
//! This crate defines the foundational protocol structures shared across all planes:
//! - Control plane (peer discovery, routing)
//! - Knowledge plane (federated RAG)
//! - Compute plane (distributed inference)
//! - Latency engine (quantization, speculative decoding)
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod activation;
pub mod error;
pub mod messages;
pub mod serialization;
pub mod traits;
pub mod turboquant;
pub mod types;

pub use activation::{
    ACTIVATION_HEADER_BYTES, ACTIVATION_MAGIC, ACTIVATION_WIRE_VERSION, MAX_ACTIVATION_RANK,
    MAX_WIRE_SEQ_LEN,
};
pub use error::{ProtocolError, Result};
pub use messages::*;
pub use traits::*;
pub use turboquant::*;
pub use types::*;

#[cfg(test)]
#[path = "lib_tests.rs"]
pub mod tests;
