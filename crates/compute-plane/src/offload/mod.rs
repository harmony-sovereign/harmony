//! Controlled GPU-VRAM + System-RAM offloading and double-buffered H2D staging.

pub mod buffer_pool;
pub mod planner;

#[cfg(test)]
mod tests;

pub use buffer_pool::{
    OffloadBufferPool, OffloadTelemetry, StagingSlot, DEFAULT_STAGING_RING_SLOTS,
};
pub use planner::{
    compute_layer_offload_plan, LayerOffloadPlan, DEFAULT_H2D_BANDWIDTH_BYTES_PER_MS,
    DEFAULT_WORKSPACE_RESERVE_BYTES, GPU_DISPLAY_RESERVE_MB,
};
