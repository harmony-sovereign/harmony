//! Role-aware Hybrid Mixture-of-Experts (MoE) engine (`M7`).
//!
//! Provides architecture-agnostic tensor role classification, byte-accurate MoE layer geometry,
//! and role-aware VRAM/RAM partitioning (`M7.1`), with subsequent submodules for roofline
//! branch splitting (`M7.2`), deterministic canonical merging (`M7.3`), activation tracking
//! (`M7.4`), and quantized CPU kernels (`M7.5`).

pub mod activation_map;
pub mod coordinator;
pub mod cpu_kernel;
pub mod geometry;
pub mod oom_recovery;
pub mod placement_policy;
pub mod plan;
pub mod q4k_repack;
pub mod splitter;
pub mod vram_cache;

#[cfg(test)]
mod activation_map_tests;
#[cfg(test)]
mod coordinator_tests;
#[cfg(test)]
mod cpu_kernel_tests;
#[cfg(test)]
mod geometry_plan_tests;
#[cfg(test)]
mod oom_recovery_tests;
#[cfg(test)]
mod placement_policy_tests;
#[cfg(test)]
mod q4k_repack_tests;
#[cfg(test)]
mod splitter_tests;
#[cfg(test)]
mod vram_cache_tests;

pub use activation_map::{ExpertActivationMap, DEFAULT_ACTIVATION_DECAY, MAX_ACTIVATION_MAP_CELLS};
pub use coordinator::{
    merge_expert_outputs, DualMicroBatchCoordinator, ExpertContribution, ExpertOutputAccumulator,
    MicroBatchRange, DEFAULT_MAX_MERGE_SCRATCH_BYTES,
};
pub use cpu_kernel::{
    CanonicalExpertTensor, CpuRepackDecision, CpuSimdCapability, DualLayoutPolicy,
    QuantWeightDType, QuantizedMoeCpuKernel, RepackedExpertWeight, TensorLayout,
};

pub use geometry::{classify_tensor_role, extract_gguf_moe_geometries, extract_hf_moe_geometries};
pub use plan::{compute_role_aware_moe_plan, LayerExpertSplit, RoleAwareMoePlan};
pub use splitter::{
    ExpertBranchSplitter, ExpertExecBranch, ExpertSplitDecision, MoeDynamicPlacementPolicy,
    RooflineExpertSplitter,
};

/// Unified error type for the Hybrid MoE engine.
#[derive(Debug, thiserror::Error)]
pub enum MoeError {
    /// MoE configuration or geometry validation failure.
    #[error("MoE config error: {0}")]
    Config(#[from] protocol::moe::MoeConfigError),
    /// VRAM/RAM budget or placement constraint failure.
    #[error("MoE memory budget error: {0}")]
    Budget(String),
    /// Untrusted router logits/indices validation failure.
    #[error("invalid router output at layer {layer_idx}, token {token_idx}: {reason}")]
    InvalidRouting {
        layer_idx: u16,
        token_idx: usize,
        reason: String,
    },
    /// MoE execution or kernel failure.
    #[error("MoE execution error: {0}")]
    Execution(String),
    /// Underlying Candle tensor error.
    #[error("candle tensor error: {0}")]
    Candle(#[from] candle_core::Error),
}
