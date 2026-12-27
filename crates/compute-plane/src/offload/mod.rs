//! Controlled GPU-VRAM + System-RAM offloading and double-buffered H2D staging.

pub mod buffer_pool;
pub mod planner;
pub mod scheduler;

#[cfg(test)]
mod scheduler_tests;
#[cfg(test)]
mod tests;

pub use buffer_pool::{
    OffloadBufferPool, OffloadTelemetry, StagingSlot, DEFAULT_STAGING_RING_SLOTS,
    MAX_STAGING_RING_SLOTS,
};
pub use planner::{
    compute_layer_offload_plan, compute_layer_offload_plan_with_ring_slots, LayerOffloadPlan,
    DEFAULT_H2D_BANDWIDTH_BYTES_PER_MS, DEFAULT_WORKSPACE_RESERVE_BYTES, GPU_DISPLAY_RESERVE_MB,
};
pub use scheduler::{
    AntiThrashCircuitBreaker, DenseStaticPolicy, DynamicCachePolicyConfig, DynamicPlacementPolicy,
    InferencePhase, LayerHotnessHint, OffloadCostEstimate, OffloadCostProfile, OffloadExecTarget,
    OffloadMode, PhaseAwareOffloadScheduler, DEFAULT_HOST_RAM_BW_GBPS, DEFAULT_PCIE_H2D_GBPS,
};
