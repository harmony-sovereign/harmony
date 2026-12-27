//! Model format detection, memory profiling, and safe GGUF / Safetensors loaders.

pub mod gguf_safe;
pub mod gguf_sharded;

#[cfg(test)]
mod tests;

pub use gguf_safe::{
    SafeGgufHeaderParser, ValidatedGgufHeader, ValidatedGgufTensor, MAX_GGUF_ARRAY_ELEMENTS,
    MAX_GGUF_HEADER_BYTES, MAX_GGUF_METADATA_ALLOC_BYTES, MAX_GGUF_METADATA_KV,
    MAX_GGUF_STRING_BYTES, MAX_GGUF_TENSORS,
};
pub use gguf_sharded::{discover_gguf_shards, GgufShardedWeights};

use crate::candle_backend::{CResult, CandleConfig, CandleError, SafetensorsWeights, WeightSource};
use crate::path_safety::{
    load_sha256sums_from_dir, validate_contained_file_with_security,
    verify_file_checksum_against_manifest, GgufStorageMode, ModelLoadSecurity,
};
use candle_core::quantized::GgmlDType;
use candle_core::DType;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// On-disk model artifact layout.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ModelArtifactFormat {
    #[default]
    SafetensorsSharded,
    GgufSingle,
    GgufSharded,
}

/// Format-accurate memory footprint profile used by slice placement and KV budgeting.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelMemoryProfile {
    pub format: ModelArtifactFormat,
    pub per_layer_weight_bytes: u64,
    pub stage0_embedding_bytes: u64,
    pub tail_head_bytes: u64,
    pub kv_bytes_per_token_per_layer: u64,
    pub quantization_tag: String,
    /// Exact per-layer weight byte totals for mixed-precision models (indexed by layer `0..n_layers`).
    pub per_layer_weight_bytes_exact: Vec<u64>,
    /// Per-layer MoE role breakdown (`empty` when dense or unprobed).
    pub moe_layers: Vec<protocol::moe::MoeLayerGeometry>,
}

impl ModelMemoryProfile {
    /// Returns `true` iff at least one layer has `num_experts > 0`.
    pub fn is_moe(&self) -> bool {
        self.moe_layers.iter().any(|g| g.is_moe_layer())
    }

    /// Borrow MoE geometry for `layer_idx` when present.
    pub fn moe_layer(&self, layer_idx: u16) -> Option<&protocol::moe::MoeLayerGeometry> {
        self.moe_layers.get(usize::from(layer_idx))
    }

    /// Exact always-active hot-trunk bytes across `[start, end)`
    /// (equals `exact_slice_weight_bytes` for dense models).
    pub fn hot_trunk_slice_bytes(&self, start: u16, end: u16) -> u64 {
        if !self.is_moe() {
            return self.exact_slice_weight_bytes(start, end);
        }
        let mut sum = 0u64;
        for idx in start..end {
            let bytes = self
                .moe_layer(idx)
                .map(|g| g.hot_trunk_bytes)
                .unwrap_or_else(|| {
                    self.exact_layer_weight_bytes(idx)
                        .unwrap_or(self.per_layer_weight_bytes)
                });
            sum = sum.saturating_add(bytes);
        }
        sum
    }

    /// Exact routed-expert bytes across `[start, end)` (`0` for dense models).
    pub fn cold_routed_experts_slice_bytes(&self, start: u16, end: u16) -> u64 {
        if !self.is_moe() {
            return 0;
        }
        let mut sum = 0u64;
        for idx in start..end {
            let bytes = self
                .moe_layer(idx)
                .map_or(0, |g| g.routed_experts_total_bytes);
            sum = sum.saturating_add(bytes);
        }
        sum
    }
    /// Exact weight bytes for `layer_idx` when mixed-precision per-layer metadata is available.
    pub fn exact_layer_weight_bytes(&self, layer_idx: u16) -> Option<u64> {
        self.per_layer_weight_bytes_exact
            .get(usize::from(layer_idx))
            .copied()
    }

    /// Exact weight bytes across `[start, end)` using per-layer totals when available.
    pub fn exact_slice_weight_bytes(&self, start: u16, end: u16) -> u64 {
        if !self.per_layer_weight_bytes_exact.is_empty() {
            let mut sum = 0u64;
            for idx in start..end {
                let layer_bytes = self
                    .exact_layer_weight_bytes(idx)
                    .unwrap_or(self.per_layer_weight_bytes);
                sum = sum.saturating_add(layer_bytes);
            }
            return sum;
        }
        u64::from(end.saturating_sub(start)).saturating_mul(self.per_layer_weight_bytes)
    }

    /// Estimate the memory (in MiB, rounded up) required for a contiguous slice `[start, end)`.
    pub fn estimated_slice_mb(&self, start: u16, end: u16, n_layers: u16, kv_tokens: usize) -> u32 {
        let layers = u64::from(end.saturating_sub(start));
        let weight_bytes = self.exact_slice_weight_bytes(start, end);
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
            per_layer_weight_bytes_exact: Vec::new(),
            moe_layers: Vec::new(),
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
            per_layer_weight_bytes_exact: Vec::new(),
            moe_layers: Vec::new(),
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

/// Extension trait for quantized weight backends (GGUF Q4_0/Q4_K/Q5_K/Q6_K/Q8_0).
pub trait QuantizedWeightBackend: ModelFormatLoader {
    /// Return the configured GGUF storage access mode (`AuditedMmap` vs `PureSafeReader`).
    fn storage_mode(&self) -> GgufStorageMode;
    /// Return the supported GGML quantized dtypes for this backend.
    fn supported_ggml_dtypes(&self) -> &'static [GgmlDType];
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

impl QuantizedWeightBackend for GgufModelLoader {
    fn storage_mode(&self) -> GgufStorageMode {
        self.security.gguf_storage_mode
    }

    fn supported_ggml_dtypes(&self) -> &'static [GgmlDType] {
        &[
            GgmlDType::Q4_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_0,
            GgmlDType::Q5_1,
            GgmlDType::Q8_0,
            GgmlDType::Q8_1,
            GgmlDType::Q2K,
            GgmlDType::Q3K,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
            GgmlDType::Q8K,
            GgmlDType::F16,
            GgmlDType::BF16,
            GgmlDType::F32,
        ]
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
