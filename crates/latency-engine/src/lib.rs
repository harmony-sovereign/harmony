//! Latency engine: activation quantization, speculative decoding coordination, async prefilling.
//!
//! Responsibilities:
//! - Block-scaled INT8/INT4 quantization for WAN transmission
//! - Speculative decoding state machine (draft + verify + rollback)
//! - Asynchronous context prefilling orchestration
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod audit;
pub mod kv_compass;
pub mod link_quality;
pub mod moe_placement;
pub mod path_solver;
pub mod pd_scheduler;
pub mod placement;
pub mod prefill;
pub mod quantizer;
pub mod speculative;

pub use audit::{compare_activations, AuditComparison, DEFAULT_COSINE_TOLERANCE};
pub use kv_compass::{select_stage_zero_replica, KvCompassSelection, StageZeroReplica};
pub use link_quality::{
    link_penalty_ms, LinkHealthSample, LinkHealthSnapshot, LinkHysteresisConfig,
    LinkQualityEstimator, LinkStabilityState,
};
pub use moe_placement::{
    select_expert_route, EntropyAwareReplicaPlanner, ExpertPlacementError, ExpertPlacementPolicy,
    ExpertReplicaAssignment, ExpertRouteDecision, ExpertRouteTarget, LayerActivationSummary,
    LayerReplicaPlan, NodeExpertBudget, MAX_EXPERT_REPLICA_SLOTS,
};
pub use path_solver::{
    queue_aware_replica_score_ms, solve_min_latency_pipeline,
    solve_min_latency_pipeline_with_policy, CandidateStageNode, JitterEstimator, PathSolverPolicy,
    SolvedRoute, DEFAULT_MS_PER_TOKEN,
};
pub use pd_scheduler::{plan_pd_disaggregation, PdCandidatePeer, PdDisaggPlan};
pub use placement::{
    DeviceProfile, DeviceTier, HaldaPlacementPlanner, ModelLayerFootprint, PlacementConfig,
    PlacementError, PlacementPlan, SanitizedDeviceProfile, StageAssignment,
};
pub use prefill::{AsyncPrefillScheduler, PrefillWavefrontStep};
pub use quantizer::ActivationQuantizer;
pub use speculative::{AdaptiveDraftController, RoundOutcome, SpeculativeCoordinator};

use thiserror::Error;

#[derive(Error, Debug)]
pub enum LatencyError {
    #[error("Quantization error: {0}")]
    QuantizationError(String),
    #[error("Speculative decoding error: {0}")]
    SpeculativeError(String),
    #[error("Prefill scheduling error: {0}")]
    PrefillError(String),
}

pub type Result<T> = std::result::Result<T, LatencyError>;

#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;
