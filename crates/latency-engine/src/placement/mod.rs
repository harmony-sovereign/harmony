//! Halda-inspired N-device heterogeneous placement planner (`M4`).
//!
//! Provides sanitized [`DeviceProfile`] capacity/bandwidth modeling,
//! [`ModelLayerFootprint`] byte-accurate layer sizing (consuming `M1` mixed-precision
//! per-layer weights and `M2` KV-cache byte budgets), and [`HaldaPlacementPlanner`]
//! for weak-node pruning, contiguous layer pinning, and proportional spillover.

pub mod planner;
pub mod profile;

#[cfg(test)]
mod tests;

pub use planner::{
    HaldaPlacementPlanner, PlacementConfig, PlacementError, PlacementPlan, StageAssignment,
};
pub use profile::{DeviceProfile, DeviceTier, ModelLayerFootprint, SanitizedDeviceProfile};
