//! Shared Mixture-of-Experts (MoE) geometry, tensor-role, and configuration vocabulary.
//!
//! This module is zero-internal-dependency and shared across `protocol`, `compute-plane`,
//! `latency-engine`, and `node-daemon`.

use std::fmt;
use std::str::FromStr;

/// Hard upper bound on routed experts per transformer layer (bounds fixed-size arrays to <= 4 KiB/layer).
pub const MAX_EXPERTS_PER_LAYER: u16 = 512;

/// Hard upper bound on active routed experts selected per token (`top_k`).
pub const MAX_TOP_K_EXPERTS: u16 = 32;

/// Validation error for MoE geometry and configuration flags.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub enum MoeConfigError {
    /// Routed expert count exceeds [`MAX_EXPERTS_PER_LAYER`].
    #[error("expert count {count} exceeds MAX_EXPERTS_PER_LAYER ({MAX_EXPERTS_PER_LAYER})")]
    TooManyExperts { count: u16 },
    /// `top_k` is zero, exceeds `num_experts`, or exceeds [`MAX_TOP_K_EXPERTS`].
    #[error(
        "invalid MoE top_k={top_k} for num_experts={num_experts} (MAX_TOP_K_EXPERTS={MAX_TOP_K_EXPERTS})"
    )]
    InvalidTopK { top_k: u16, num_experts: u16 },
    /// Unrecognized `--moe-split-mode` string.
    #[error("invalid MoE split mode '{0}' (expected layer, role-aware, or auto)")]
    InvalidSplitMode(String),
    /// Unrecognized `--moe-cpu-repack` string.
    #[error("invalid MoE CPU repack mode '{0}' (expected off, auto, or force)")]
    InvalidCpuRepackMode(String),
    /// Checked integer arithmetic overflowed when computing layer byte totals.
    #[error("checked arithmetic overflow in MoE geometry at layer {layer_idx}")]
    GeometryOverflow { layer_idx: u16 },
    /// A split expert tensor referenced an out-of-range expert index.
    #[error(
        "expert index {expert_idx} out of range for num_experts={num_experts} at layer {layer_idx}"
    )]
    InvalidExpertIndex {
        layer_idx: u16,
        expert_idx: u16,
        num_experts: u16,
    },
    /// Structural mismatch between MoE metadata and layer tensor layout.
    #[error("malformed MoE geometry at layer {layer_idx}: {reason}")]
    MalformedGeometry { layer_idx: u16, reason: String },
}

/// Functional execution role of a model weight tensor (architecture- and model-name-agnostic).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum TensorRole {
    /// Stage-0 token embedding matrix (`token_embd.weight` / `model.embed_tokens.weight`).
    Embedding,
    /// Per-token attention projections, QK-norms, and layer RMSNorms (100% token activation).
    AttentionAndNorm,
    /// MoE router gating projection (`ffn_gate_inp*` / `*.gate.weight`; 100% token activation, FP32 logits).
    RouterGate,
    /// Always-active shared expert FFN (`ffn_*_shexp*` / `shared_expert*`; 100% token activation).
    SharedExpert,
    /// Sparse routed expert FFN (`expert_idx: None` for packed 3D `*_exps.weight`, `Some(e)` for split expert `e`).
    RoutedExpert { expert_idx: Option<u16> },
    /// Standard dense SwiGLU FFN tensor in non-MoE layers.
    DenseFfn,
    /// Terminal norm and language-model projection head (`output_norm` / `output` / `lm_head`).
    OutputHead,
}

/// Operator-selectable partitioning policy for MoE layers (`--moe-split-mode`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum MoeSplitMode {
    /// Legacy whole-layer contiguous VRAM/RAM split (`M6` baseline behavior).
    Layer,
    /// Pin 100% of hot trunks (`AttentionAndNorm + RouterGate + SharedExpert`) in VRAM first,
    /// then pack routed experts into remaining VRAM and spill cold routed experts to host RAM.
    RoleAware,
    /// Automatically enable `RoleAware` iff `profile.is_moe()`, otherwise `Layer` (zero dense overhead).
    #[default]
    Auto,
}

impl fmt::Display for MoeSplitMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Layer => f.write_str("layer"),
            Self::RoleAware => f.write_str("role-aware"),
            Self::Auto => f.write_str("auto"),
        }
    }
}

impl FromStr for MoeSplitMode {
    type Err = MoeConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "layer" => Ok(Self::Layer),
            "role-aware" | "role_aware" | "roleaware" => Ok(Self::RoleAware),
            "auto" => Ok(Self::Auto),
            other => Err(MoeConfigError::InvalidSplitMode(other.to_string())),
        }
    }
}

/// Startup/load-time CPU cache-line repacking policy for RAM-resident MoE experts (`--moe-cpu-repack`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CpuRepackMode {
    /// Keep canonical GGUF block layout in memory (`zero` repack time/overhead).
    Off,
    /// Repack CPU-resident quantized experts when supported SIMD is detected and RAM budget permits.
    #[default]
    Auto,
    /// Always repack CPU-resident quantized experts into contiguous cache-line-aligned tiles.
    Force,
}

impl fmt::Display for CpuRepackMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Off => f.write_str("off"),
            Self::Auto => f.write_str("auto"),
            Self::Force => f.write_str("force"),
        }
    }
}

impl FromStr for CpuRepackMode {
    type Err = MoeConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" => Ok(Self::Off),
            "auto" => Ok(Self::Auto),
            "force" => Ok(Self::Force),
            other => Err(MoeConfigError::InvalidCpuRepackMode(other.to_string())),
        }
    }
}

/// Exact byte-accurate MoE geometry for a single decoder layer `layer_idx`.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MoeLayerGeometry {
    /// Zero-based decoder layer index.
    pub layer_idx: u16,
    /// `0` for dense layers (supports hybrid models with dense prefix layers + MoE upper layers).
    pub num_experts: u16,
    /// `0` for dense layers; `1..=min(num_experts, MAX_TOP_K_EXPERTS)` for MoE layers.
    pub top_k: u16,
    /// Count of always-active shared experts in this layer (`0` when absent).
    pub num_shared_experts: u16,
    /// Intermediate FFN dimension per routed expert (`0` when dense or unspecified).
    pub expert_intermediate_size: usize,
    /// Always-active bytes (`AttentionAndNorm + RouterGate + SharedExpert`, or full layer if dense).
    pub hot_trunk_bytes: u64,
    /// Router gate tensor bytes (`0` when dense).
    pub router_gate_bytes: u64,
    /// Always-active shared expert bytes (`0` when absent).
    pub shared_expert_bytes: u64,
    /// Total bytes across all `num_experts` routed experts (`0` if dense).
    pub routed_experts_total_bytes: u64,
    /// Upper-bound byte footprint of one routed expert (`0` if dense).
    pub single_expert_bytes: u64,
    /// `true` when experts are stored in packed 3D GGUF `ffn_{gate,up,down}_exps` tensors.
    pub packed_3d_experts: bool,
}

impl MoeLayerGeometry {
    /// Returns `true` iff this layer contains routed MoE experts.
    pub fn is_moe_layer(&self) -> bool {
        self.num_experts > 0
    }

    /// Validate expert counts, `top_k` bounds, structural invariants, and checked byte totals.
    pub fn validate(&self) -> Result<(), MoeConfigError> {
        if self.num_experts == 0 {
            if self.top_k != 0 {
                return Err(MoeConfigError::InvalidTopK {
                    top_k: self.top_k,
                    num_experts: 0,
                });
            }
            if self.routed_experts_total_bytes != 0 || self.packed_3d_experts {
                return Err(MoeConfigError::MalformedGeometry {
                    layer_idx: self.layer_idx,
                    reason: "routed expert tensors present with num_experts == 0".to_string(),
                });
            }
            let _ = self.total_layer_bytes()?;
            return Ok(());
        }

        if self.num_experts > MAX_EXPERTS_PER_LAYER {
            return Err(MoeConfigError::TooManyExperts {
                count: self.num_experts,
            });
        }
        if self.top_k == 0 || self.top_k > self.num_experts || self.top_k > MAX_TOP_K_EXPERTS {
            return Err(MoeConfigError::InvalidTopK {
                top_k: self.top_k,
                num_experts: self.num_experts,
            });
        }

        let _ = self.total_layer_bytes()?;
        let _ = self.active_bytes_per_token()?;
        Ok(())
    }

    /// Checked `hot_trunk_bytes + routed_experts_total_bytes`.
    pub fn total_layer_bytes(&self) -> Result<u64, MoeConfigError> {
        self.hot_trunk_bytes
            .checked_add(self.routed_experts_total_bytes)
            .ok_or(MoeConfigError::GeometryOverflow {
                layer_idx: self.layer_idx,
            })
    }

    /// Checked active bytes touched by a single token (`hot_trunk_bytes + top_k * single_expert_bytes`).
    pub fn active_bytes_per_token(&self) -> Result<u64, MoeConfigError> {
        let routed = u64::from(self.top_k)
            .checked_mul(self.single_expert_bytes)
            .ok_or(MoeConfigError::GeometryOverflow {
                layer_idx: self.layer_idx,
            })?;
        self.hot_trunk_bytes
            .checked_add(routed)
            .ok_or(MoeConfigError::GeometryOverflow {
                layer_idx: self.layer_idx,
            })
    }
}

/// Per-layer routing statistics snapshot consumed by `latency-engine` replica placement.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ExpertLayerStats {
    /// Zero-based decoder layer index.
    pub layer_idx: u16,
    /// Total routed experts in this layer.
    pub num_experts: u16,
    /// Cumulative routed token assignments observed on this layer.
    pub total_routed_tokens: u64,
    /// Normalized Shannon routing entropy in `[0.0, 1.0]` (`0.0` = maximally skewed, `1.0` = uniform).
    pub normalized_entropy: f32,
    /// Per-expert EWMA activation frequency in `[0.0, 1.0]`, length `== num_experts`.
    pub expert_frequencies: Vec<f32>,
}

/// Non-breaking MoE runtime telemetry snapshot emitted by `compute-plane` and surfaced by `node-daemon`.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MoeTelemetrySnapshot {
    pub moe_is_active: bool,
    pub moe_dense_pinned_bytes: u64,
    pub moe_cpu_branch_experts: u64,
    pub moe_gpu_branch_experts: u64,
    pub moe_remote_expert_hops: u64,
    pub moe_replicated_hits: u64,
    pub moe_branch_imbalance_ms: f64,
    pub moe_migration_bytes: u64,
    pub moe_thrash_fallbacks: u64,
}

impl MoeTelemetrySnapshot {
    /// Merge another stage's MoE telemetry into `self` across pipeline hops.
    pub fn merge_stage(&mut self, other: &Self) {
        if !other.moe_is_active {
            return;
        }
        self.moe_is_active = true;
        self.moe_dense_pinned_bytes = self
            .moe_dense_pinned_bytes
            .saturating_add(other.moe_dense_pinned_bytes);
        self.moe_cpu_branch_experts = self
            .moe_cpu_branch_experts
            .saturating_add(other.moe_cpu_branch_experts);
        self.moe_gpu_branch_experts = self
            .moe_gpu_branch_experts
            .saturating_add(other.moe_gpu_branch_experts);
        self.moe_remote_expert_hops = self
            .moe_remote_expert_hops
            .saturating_add(other.moe_remote_expert_hops);
        self.moe_replicated_hits = self
            .moe_replicated_hits
            .saturating_add(other.moe_replicated_hits);
        if other.moe_branch_imbalance_ms > self.moe_branch_imbalance_ms {
            self.moe_branch_imbalance_ms = other.moe_branch_imbalance_ms;
        }
        self.moe_migration_bytes = self
            .moe_migration_bytes
            .saturating_add(other.moe_migration_bytes);
        self.moe_thrash_fallbacks = self
            .moe_thrash_fallbacks
            .saturating_add(other.moe_thrash_fallbacks);
    }
}

#[cfg(test)]
#[path = "moe_tests.rs"]
mod moe_tests;
