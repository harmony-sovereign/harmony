//! Model format detection, memory profiling, and safe GGUF / Safetensors loaders.

pub mod gguf_safe;
pub mod gguf_sharded;

#[cfg(test)]
mod tests;

pub use gguf_safe::{
    SafeGgufHeaderParser, ValidatedGgufHeader, ValidatedGgufTensor, MAX_GGUF_ARRAY_ELEMENTS,
    MAX_GGUF_HEADER_BYTES, MAX_GGUF_METADATA_KV, MAX_GGUF_STRING_BYTES, MAX_GGUF_TENSORS,
};
pub use gguf_sharded::{discover_gguf_shards, GgufShardedWeights};

use crate::candle_backend::{CResult, CandleConfig, CandleError, SafetensorsWeights, WeightSource};
use crate::path_safety::{
    load_sha256sums_from_dir, validate_contained_file_with_security,
    verify_file_checksum_against_manifest, ModelLoadSecurity,
};
use candle_core::DType;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// On-disk model artifact layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArtifactFormat {
    SafetensorsSharded,
    GgufSingle,
    GgufSharded,
}

/// Format-accurate memory footprint profile used by slice placement and KV budgeting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelMemoryProfile {
    pub format: ModelArtifactFormat,
    pub per_layer_weight_bytes: u64,
    pub stage0_embedding_bytes: u64,
    pub tail_head_bytes: u64,
    pub kv_bytes_per_token_per_layer: u64,
    pub quantization_tag: String,
}

impl ModelMemoryProfile {
    /// Estimate the memory (in MiB, rounded up) required for a contiguous slice `[start, end)`.
    pub fn estimated_slice_mb(&self, start: u16, end: u16, n_layers: u16, kv_tokens: usize) -> u32 {
        let layers = u64::from(end.saturating_sub(start));
        let weight_bytes = layers.saturating_mul(self.per_layer_weight_bytes);
        let stage0 = if start == 0 {
            self.stage0_embedding_bytes
        } else {
            0
        };
        let tail = if end >= n_layers {
            self.tail_head_bytes
        } else {
            0
        };
        let kv_bytes = layers
            .saturating_mul(u64::try_from(kv_tokens).unwrap_or(u64::MAX))
            .saturating_mul(self.kv_bytes_per_token_per_layer);
        let total = weight_bytes
            .saturating_add(stage0)
            .saturating_add(tail)
            .saturating_add(kv_bytes);
        u32::try_from(total.div_ceil(1024 * 1024)).unwrap_or(u32::MAX)
    }

    /// Per-layer weight + default 2048-token KV headroom in MiB (rounded up).
    pub fn estimated_layer_mb(&self, max_positions: usize) -> u32 {
        let kv_tokens = max_positions.min(2048);
        let per_layer_kv = u64::try_from(kv_tokens)
            .unwrap_or(2048)
            .saturating_mul(self.kv_bytes_per_token_per_layer);
        let total = self.per_layer_weight_bytes.saturating_add(per_layer_kv);
        u32::try_from(total.div_ceil(1024 * 1024))
            .unwrap_or(u32::MAX)
            .max(1)
    }

    /// Build a profile from a [`CandleConfig`] assuming FP16 weights (used for metadata-only estimates).
    pub fn from_fp16_config(cfg: &CandleConfig, format: ModelArtifactFormat) -> Self {
        let per_layer_weight_bytes = u64::try_from(cfg.layer_params())
            .unwrap_or(u64::MAX)
            .saturating_mul(2);
        let embed_bytes = u64::try_from(cfg.vocab_size)
            .unwrap_or(u64::MAX)
            .saturating_mul(u64::try_from(cfg.hidden_size).unwrap_or(u64::MAX))
            .saturating_mul(2);
        let kv_bytes_per_token_per_layer = 2u64
            .saturating_mul(u64::try_from(cfg.n_kv_heads).unwrap_or(u64::MAX))
            .saturating_mul(u64::try_from(cfg.head_dim).unwrap_or(u64::MAX))
            .saturating_mul(2);
        Self {
            format,
            per_layer_weight_bytes,
            stage0_embedding_bytes: embed_bytes,
            tail_head_bytes: embed_bytes,
            kv_bytes_per_token_per_layer,
            quantization_tag: "F16".to_string(),
        }
    }

    /// Build a profile from a [`CandleConfig`] and a Safetensors dtype.
    pub fn from_safetensors_config(
        cfg: &CandleConfig,
        dtype: DType,
        _has_tied_embeddings: bool,
    ) -> Self {
        let elem_bytes = match dtype {
            DType::F32 => 4u64,
            DType::F16 | DType::BF16 => 2u64,
            _ => u64::try_from(dtype.size_in_bytes()).unwrap_or(4),
        };
        let per_layer_weight_bytes = u64::try_from(cfg.layer_params())
            .unwrap_or(u64::MAX)
            .saturating_mul(elem_bytes);
        let embed_bytes = u64::try_from(cfg.vocab_size)
            .unwrap_or(u64::MAX)
            .saturating_mul(u64::try_from(cfg.hidden_size).unwrap_or(u64::MAX))
            .saturating_mul(elem_bytes);
        let kv_bytes_per_token_per_layer = 2u64
            .saturating_mul(u64::try_from(cfg.n_kv_heads).unwrap_or(u64::MAX))
            .saturating_mul(u64::try_from(cfg.head_dim).unwrap_or(u64::MAX))
            .saturating_mul(2);
        Self {
            format: ModelArtifactFormat::SafetensorsSharded,
            per_layer_weight_bytes,
            stage0_embedding_bytes: embed_bytes,
            tail_head_bytes: embed_bytes,
            kv_bytes_per_token_per_layer,
            quantization_tag: format!("{dtype:?}"),
        }
    }
}

/// Format-agnostic model loader contract.
pub trait ModelFormatLoader: Send + Sync {
    /// Inspect model headers/metadata to produce an accurate memory profile.
    fn probe_profile(&self) -> CResult<ModelMemoryProfile>;
    /// Open the underlying [`WeightSource`] while enforcing [`ModelLoadSecurity`].
    fn open_weight_source(&self, security: &ModelLoadSecurity) -> CResult<Arc<dyn WeightSource>>;
}

/// [`ModelFormatLoader`] implementation for GGUF files and split-shard directories.
pub struct GgufModelLoader {
    path: PathBuf,
    security: ModelLoadSecurity,
}

impl GgufModelLoader {
    /// Create a GGUF loader for a single `.gguf` file or directory of `.gguf` shards.
    pub fn new(path: impl Into<PathBuf>, security: ModelLoadSecurity) -> Self {
        Self {
            path: path.into(),
            security,
        }
    }
}

impl ModelFormatLoader for GgufModelLoader {
    fn probe_profile(&self) -> CResult<ModelMemoryProfile> {
        let (weights, cfg) = GgufShardedWeights::open_with_security(&self.path, &self.security)?;
        Ok(weights.memory_profile(&cfg))
    }

    fn open_weight_source(&self, security: &ModelLoadSecurity) -> CResult<Arc<dyn WeightSource>> {
        let (weights, _cfg) = GgufShardedWeights::open_with_security(&self.path, security)?;
        Ok(Arc::new(weights))
    }
}

/// [`ModelFormatLoader`] implementation for Safetensors files and sharded directories.
pub struct SafetensorsModelLoader {
    path: PathBuf,
    security: ModelLoadSecurity,
}

impl SafetensorsModelLoader {
    /// Create a Safetensors loader for a `.safetensors` file or directory.
    pub fn new(path: impl Into<PathBuf>, security: ModelLoadSecurity) -> Self {
        Self {
            path: path.into(),
            security,
        }
    }
}

impl ModelFormatLoader for SafetensorsModelLoader {
    fn probe_profile(&self) -> CResult<ModelMemoryProfile> {
        let config_dir = if self.path.is_dir() {
            self.path.clone()
        } else {
            self.path
                .parent()
                .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
        };
        let config_path =
            validate_contained_file_with_security(&config_dir, "config.json", &self.security)?;
        let manifest = load_sha256sums_from_dir(&config_dir, &self.security)?;
        verify_file_checksum_against_manifest(
            "config.json",
            &config_path,
            manifest.as_ref(),
            self.security.require_checksums,
            false,
        )?;
        let text = std::fs::read_to_string(&config_path)
            .map_err(|e| CandleError::Config(format!("reading {}: {e}", config_path.display())))?;
        let cfg = CandleConfig::from_hf_json(&text)?;
        let weights = SafetensorsWeights::open_with_security(&self.path, &self.security)?;
        Ok(weights.memory_profile(&cfg))
    }

    fn open_weight_source(&self, security: &ModelLoadSecurity) -> CResult<Arc<dyn WeightSource>> {
        let weights = SafetensorsWeights::open_with_security(&self.path, security)?;
        Ok(Arc::new(weights))
    }
}
