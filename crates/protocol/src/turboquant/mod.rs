//! Pure-Rust, data-oblivious **TurboQuant** vector & KV-cache compression
//! (`Walsh-Hadamard Rotation + PolarQuant + 1-bit QJL`) and Hadamard-rotated
//! 4-bit WAN activation quantization.
//!
//! Zero calibration datasets or model fine-tuning are required:
//! 1. **Stage 1 (Outlier-Flattening Walsh-Hadamard + PolarQuant):** A seeded
//!    fast Walsh-Hadamard orthogonal rotation ($O(d \log d)$ additions/subtractions,
//!    $Q^T Q = I$) spreads channel outliers uniformly across coordinates so pairs
//!    follow $\mathcal{N}(0, I_2)$, which are quantized via MSE-optimal 2D polar
//!    Lloyd-Max shell codebooks using a single global vector norm.
//! 2. **Stage 2 (1-Bit Quantized Johnson-Lindenstrauss Residual Sketch):** The
//!    Stage-1 residual $r = y - \hat{y}_{\text{polar}}$ is projected by an
//!    independent orthogonal FastJL transform $S$ into 1-bit signs
//!    $z = \text{sign}(S r) \in \{-1, +1\}^P$, enabling an **unbiased**
//!    asymmetric inner-product estimator:
//!    $$\langle q, k \rangle \approx \langle q_{\text{rot}}, \hat{k}_{\text{polar}} \rangle
//!      + \sqrt{\frac{\pi}{2 P}} \|r\|_2 \langle S q_{\text{rot}}, z_{\text{qjl}} \rangle$$

pub mod codebook;
pub mod codec;
pub mod hadamard_int4;
pub mod math;

#[cfg(test)]
mod tests;

pub use codec::{
    PreparedTurboQuery, TurboQuantBatch, TurboQuantCodec, TurboQuantVector,
    MAX_TURBOQUANT_BATCH_ROWS, MAX_TURBOQUANT_DIM,
};
pub use hadamard_int4::{hadamard_int4_dequantize, hadamard_int4_quantize};
pub use math::{
    f16_bits_to_f32, f32_to_f16_bits, padded_hadamard_dim, walsh_hadamard_rotate,
    walsh_hadamard_unrotate,
};

use serde::{Deserialize, Serialize};

/// Deterministic seed for Stage-1 PolarQuant Walsh-Hadamard sign randomization.
pub const TURBOQUANT_POLAR_SEED: u64 = 0x5451_504F_4C41_5201;
/// Independent deterministic seed for Stage-2 1-bit QJL residual projection.
pub const TURBOQUANT_QJL_SEED: u64 = 0x514A_4C31_9E37_79B9;
/// Deterministic seed for WAN Hadamard-rotated 4-bit activation compression.
pub const HADAMARD_INT4_SEED: u64 = 0x4841_4434_5741_4E01;

/// KV-cache quantization policy selectable via `--kv-quant`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum KvQuantMode {
    /// Use TurboQuant on RAM-constrained CPU workers while keeping CUDA/Metal
    /// device-resident caches in native floating point (and compressing WAN snapshots).
    #[default]
    Auto,
    /// Always store KV cache entries in packed ~3.5-bit TurboQuant format (~5x memory savings).
    TurboQuant,
    /// Store KV cache entries in uncompressed 16-bit/native floating-point format.
    Fp16,
}

impl KvQuantMode {
    /// Return the canonical CLI / API string identifier for this mode.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::TurboQuant => "turboquant",
            Self::Fp16 => "fp16",
        }
    }

    /// Effective KV memory capacity multiplier for layer auto-sizing.
    pub fn capacity_multiplier(self, gpu_resident: bool) -> f32 {
        match self {
            Self::TurboQuant => 4.8,
            Self::Auto if !gpu_resident => 4.8,
            Self::Auto | Self::Fp16 => 1.0,
        }
    }
}

impl std::str::FromStr for KvQuantMode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "turboquant" | "tq" => Ok(Self::TurboQuant),
            "fp16" | "f16" | "none" => Ok(Self::Fp16),
            other => Err(format!(
                "invalid --kv-quant '{other}'; expected auto, turboquant, or fp16"
            )),
        }
    }
}

/// Bit-width preset for TurboQuant (`PolarQuant + 1-bit QJL`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum TurboQuantPrecision {
    /// ~3.25-3.5 bits/channel: 24-centroid 2D Polar codebook (5 pairs / 23 bits = 2.30 b/ch)
    /// + 1-bit QJL residual sketch (1.0 b/ch) + f16 norms (>= 4.55x smaller than FP16).
    #[default]
    Standard3p5Bit,
    /// ~2.5 bits/channel: 8-centroid 2D Polar codebook (3 bits per pair = 1.5 b/ch)
    /// + 1-bit QJL residual sketch (1.0 b/ch) (~5.8x smaller than FP16).
    Compact2p5Bit,
}

/// Live KV-cache memory telemetry comparing actual stored bytes against `FP16` equivalent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvMemoryStats {
    /// Actual compressed bytes held in KV session caches.
    pub stored_bytes: u64,
    /// Equivalent uncompressed FP16 byte footprint for the same sequence length.
    pub fp16_equivalent_bytes: u64,
}

impl KvMemoryStats {
    /// Ratio of FP16 equivalent bytes to actual stored bytes (`1.0` when empty).
    pub fn compression_ratio(&self) -> f64 {
        if self.stored_bytes == 0 {
            return 1.0;
        }
        (self.fp16_equivalent_bytes as f64) / (self.stored_bytes as f64)
    }

    /// Bytes saved relative to uncompressed FP16 storage.
    pub fn saved_bytes(&self) -> u64 {
        self.fp16_equivalent_bytes.saturating_sub(self.stored_bytes)
    }
}

/// Portable TurboQuant-compressed KV cache snapshot for WAN failover migration and shadow priming.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvSessionSnapshot {
    /// Layer range covered by this snapshot.
    pub layer_range: crate::LayerRange,
    /// Committed sequence length captured in each layer batch.
    pub seq_len: u32,
    /// Number of key/value attention heads per token.
    pub n_kv_heads: u16,
    /// Per-head embedding dimension.
    pub head_dim: u16,
    /// Per-layer `(keys, values)` TurboQuant batches.
    pub layers: Vec<(TurboQuantBatch, TurboQuantBatch)>,
}

impl KvSessionSnapshot {
    /// Serialized payload size of this snapshot in bytes.
    pub fn wire_bytes(&self) -> usize {
        12 + self
            .layers
            .iter()
            .map(|(k, v)| k.wire_bytes() + v.wire_bytes())
            .sum::<usize>()
    }

    /// Uncompressed FP16 byte equivalent for the snapshot's sequence length and layer count.
    pub fn fp16_equivalent_bytes(&self) -> usize {
        let per_layer =
            (self.seq_len as usize) * (self.n_kv_heads as usize) * (self.head_dim as usize) * 2 * 2;
        per_layer * self.layers.len()
    }

    /// Extract a sub-snapshot containing only layers in `[start..end)` for live slice splitting.
    pub fn slice_layers(&self, start: u16, end: u16) -> Option<KvSessionSnapshot> {
        if start >= end || start < self.layer_range.start || end > self.layer_range.end {
            return None;
        }
        let rel_start = (start - self.layer_range.start) as usize;
        let rel_end = (end - self.layer_range.start) as usize;
        let layers = self.layers.get(rel_start..rel_end)?.to_vec();
        Some(KvSessionSnapshot {
            layer_range: crate::LayerRange { start, end },
            seq_len: self.seq_len,
            n_kv_heads: self.n_kv_heads,
            head_dim: self.head_dim,
            layers,
        })
    }
}
