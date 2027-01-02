//! Pure, deterministic, panic-free heterogeneous cluster layer allocation engine.
//!
//! This module contains zero network, filesystem, clock, or async I/O. All math
//! uses checked or saturating operations with explicit NaN/zero/inf guards and
//! deterministic `peer_id` tie-breaking.

pub mod calibration_weights;
pub mod cost_model;
pub mod feedback;
pub mod overlap;
pub mod planner;
pub mod skew_rebalancer;
pub mod strategy;
pub mod types;

#[cfg(test)]
mod cost_model_tests;
#[cfg(test)]
mod feedback_tests;
#[cfg(test)]
mod overlap_tests;
#[cfg(test)]
mod planner_tests;
#[cfg(test)]
mod strategy_tests;
#[cfg(test)]
mod types_tests;

pub use calibration_weights::{
    compute_weighted_layer_score, derive_calibrated_node_metrics, CalibratedNodeMetrics,
    DEFAULT_CPU_BW_GBPS, DEFAULT_CUDA_BW_GBPS, DEFAULT_CUDA_PCIE_GBPS,
};
pub use cost_model::{
    DenseLayerCostEstimator, LayerCostEstimator, MoeLayerCostEstimator, NodeWeight,
    DEFAULT_GPU_HEADROOM_MB,
};
pub use feedback::{FeedbackConfig, PerformanceTracker};
pub use overlap::{DisjointValidator, OverlapDetector};
pub use planner::{HeterogeneousPlanner, PlannerHysteresisConfig};
pub use skew_rebalancer::{
    PeerHealthSignal, RebalanceDecision, SkewReason, SkewRebalancer, SkewRebalancerConfig,
};
pub use strategy::{AllocationStrategy, CapacityStrategy, LatencyStrategy, ThroughputStrategy};
pub use types::{
    AllocationError, AllocationObjective, AllocationPlan, LayerAssignment, ModelLayerProfile,
    NodeCapacityProfile, NodeDecision, NodeRoleClass, OverlapReport, OverlapSpan, StandbyReason,
};
