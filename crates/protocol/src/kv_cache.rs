//! Runtime attention KV-cache quantization format and configuration types.
//!
//! Defines [`KvCacheDType`] (`F16`, `Q8_0`, `Q4_0`) and [`KvCacheConfig`] for
//! independent Key/Value precision control in the compute plane.
//!
//! Note: [`crate::KvQuantMode::TurboQuant`] remains separate and intact for WAN
//! `KvSessionSnapshot` P/D migration and federated RAG vectors.

use crate::{ProtocolError, MAX_WIRE_SEQ_LEN};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// Block size (elements per scale) for `Q8_0` and `Q4_0` KV-cache quantization.
pub const KV_QUANT_BLOCK_SIZE: usize = 32;

/// Encoded byte size of one `Q8_0` block (32 `i8` values + 1 `f16` scale).
pub const KV_Q8_0_BLOCK_BYTES: usize = 34;

/// Encoded byte size of one `Q4_0` block (16 packed nibble bytes + 1 `f16` scale).
pub const KV_Q4_0_BLOCK_BYTES: usize = 18;

/// Runtime attention KV-cache storage precision for Key or Value tensors.
///
/// Separate from weight k-quants (`q4_k`/`q8_k`) and from [`crate::KvQuantMode::TurboQuant`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum KvCacheDType {
    /// Standard 16-bit IEEE-754 floating point (2 bytes/element, baseline).
    #[default]
    F16,
    /// Block-32 8-bit symmetric quantization (`34` bytes / 32 elements, ~47% savings vs. `F16`).
    Q8_0,
    /// Block-32 4-bit quantization (`18` bytes / 32 elements, ~72% savings vs. `F16`).
    ///
    /// Note: `Q4_0` dequantization carries higher decode overhead at long contexts than `Q8_0` or `F16`.
    Q4_0,
}

impl KvCacheDType {
    /// Number of scalar elements per quantization block (`1` for `F16`, `32` for `Q8_0`/`Q4_0`).
    #[inline]
    pub const fn block_size(self) -> usize {
        match self {
            Self::F16 => 1,
            Self::Q8_0 | Self::Q4_0 => KV_QUANT_BLOCK_SIZE,
        }
    }

    /// Number of encoded bytes per quantization block (`2` for `F16`, `34` for `Q8_0`, `18` for `Q4_0`).
    #[inline]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::Q8_0 => KV_Q8_0_BLOCK_BYTES,
            Self::Q4_0 => KV_Q4_0_BLOCK_BYTES,
        }
    }

    /// Canonical CLI/env slug (`"f16"`, `"q8_0"`, or `"q4_0"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }

    /// Returns `true` when this dtype uses block quantization (`Q8_0` or `Q4_0`).
    #[inline]
    pub const fn is_quantized(self) -> bool {
        !matches!(self, Self::F16)
    }

    /// Approximate KV memory savings percentage compared to `F16` (`0.0`, `46.875`, or `71.875`).
    #[inline]
    pub const fn approx_savings_pct_vs_f16(self) -> f32 {
        match self {
            Self::F16 => 0.0,
            Self::Q8_0 => 46.875,
            Self::Q4_0 => 71.875,
        }
    }

    /// Validate that `head_dim` is positive and evenly divisible by [`Self::block_size`].
    pub fn validate_head_dim(self, head_dim: usize) -> Result<(), ProtocolError> {
        if head_dim == 0 {
            return Err(ProtocolError::InvalidActivation(
                "KV cache head_dim must be greater than 0".to_string(),
            ));
        }
        let block = self.block_size();
        if !head_dim.is_multiple_of(block) {
            return Err(ProtocolError::InvalidActivation(format!(
                "KV cache dtype '{}' requires head_dim ({head_dim}) to be divisible by block size {block}",
                self.as_str()
            )));
        }
        Ok(())
    }

    /// Compute the exact encoded byte length of one head vector of length `head_dim`.
    pub fn row_bytes(self, head_dim: usize) -> Result<usize, ProtocolError> {
        self.validate_head_dim(head_dim)?;
        let blocks = head_dim / self.block_size();
        blocks.checked_mul(self.block_bytes()).ok_or_else(|| {
            ProtocolError::InvalidActivation("KV cache row_bytes overflows usize".to_string())
        })
    }
}

impl fmt::Display for KvCacheDType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for KvCacheDType {
    type Err = ProtocolError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f16" | "fp16" => Ok(Self::F16),
            "q8_0" | "q8" => Ok(Self::Q8_0),
            "q4_0" | "q4" => Ok(Self::Q4_0),
            other => Err(ProtocolError::InvalidActivation(format!(
                "unsupported KV cache dtype '{other}'; expected one of: f16, q8_0, q4_0"
            ))),
        }
    }
}

/// Per-device / per-slice runtime KV-cache configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvCacheConfig {
    /// Storage dtype for Key tensors (`F16`, `Q8_0`, or `Q4_0`).
    pub cache_type_k: KvCacheDType,
    /// Storage dtype for Value tensors (`F16`, `Q8_0`, or `Q4_0`).
    pub cache_type_v: KvCacheDType,
    /// Hard byte cap enforced across all sessions in the pool.
    pub max_bytes: u64,
    /// Maximum sequence length (tokens) per session.
    pub max_tokens: u32,
}

impl Default for KvCacheConfig {
    fn default() -> Self {
        Self {
            cache_type_k: KvCacheDType::F16,
            cache_type_v: KvCacheDType::F16,
            max_bytes: 512 * 1024 * 1024,
            max_tokens: MAX_WIRE_SEQ_LEN,
        }
    }
}

impl KvCacheConfig {
    /// Construct a [`KvCacheConfig`] with explicit K/V dtypes and hard capacity limits.
    pub const fn new(
        cache_type_k: KvCacheDType,
        cache_type_v: KvCacheDType,
        max_bytes: u64,
        max_tokens: u32,
    ) -> Self {
        Self {
            cache_type_k,
            cache_type_v,
            max_bytes,
            max_tokens,
        }
    }

    /// Validate model geometry (`num_layers`, `num_kv_heads`, `head_dim`) against
    /// both `cache_type_k` and `cache_type_v` block alignment and checked arithmetic.
    pub fn validate_geometry(
        &self,
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<(), ProtocolError> {
        if num_layers == 0 {
            return Err(ProtocolError::InvalidActivation(
                "KV cache num_layers must be greater than 0".to_string(),
            ));
        }
        if num_kv_heads == 0 {
            return Err(ProtocolError::InvalidActivation(
                "KV cache num_kv_heads must be greater than 0".to_string(),
            ));
        }
        let _ = self.per_token_bytes(num_layers, num_kv_heads, head_dim)?;
        Ok(())
    }

    /// Exact encoded bytes per token across `num_layers` and `num_kv_heads` for both K and V.
    pub fn per_token_bytes(
        &self,
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<u64, ProtocolError> {
        let k_row = self.cache_type_k.row_bytes(head_dim)?;
        let v_row = self.cache_type_v.row_bytes(head_dim)?;
        let kv_per_head = (k_row as u64).checked_add(v_row as u64).ok_or_else(|| {
            ProtocolError::InvalidActivation("KV per-head bytes overflows u64".to_string())
        })?;
        let heads_x_layers = (num_kv_heads as u64)
            .checked_mul(num_layers as u64)
            .ok_or_else(|| {
                ProtocolError::InvalidActivation("KV heads * layers overflows u64".to_string())
            })?;
        kv_per_head.checked_mul(heads_x_layers).ok_or_else(|| {
            ProtocolError::InvalidActivation("KV per_token_bytes overflows u64".to_string())
        })
    }

    /// Baseline `F16` bytes per token across `num_layers` and `num_kv_heads`.
    pub fn fp16_per_token_bytes(
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<u64, ProtocolError> {
        let row = KvCacheDType::F16.row_bytes(head_dim)?;
        let kv_per_head = (row as u64).checked_mul(2).ok_or_else(|| {
            ProtocolError::InvalidActivation("FP16 KV per-head bytes overflows u64".to_string())
        })?;
        let heads_x_layers = (num_kv_heads as u64)
            .checked_mul(num_layers as u64)
            .ok_or_else(|| {
                ProtocolError::InvalidActivation("FP16 KV heads * layers overflows u64".to_string())
            })?;
        kv_per_head.checked_mul(heads_x_layers).ok_or_else(|| {
            ProtocolError::InvalidActivation("FP16 per_token_bytes overflows u64".to_string())
        })
    }
}

#[cfg(test)]
#[path = "kv_cache_tests.rs"]
mod tests;
