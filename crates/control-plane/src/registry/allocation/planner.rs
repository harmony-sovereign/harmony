//! Stateful pure heterogeneous cluster planner with hysteresis and deterministic tie-breaking.

use super::cost_model::{DenseLayerCostEstimator, LayerCostEstimator, MoeLayerCostEstimator};
use super::strategy::{
    sort_nodes_deterministically, AllocationStrategy, CapacityStrategy, LatencyStrategy,
    ThroughputStrategy,
};
use super::types::{
    AllocationError, AllocationObjective, AllocationPlan, ModelLayerProfile, NodeCapacityProfile,
    NodeDecision, StandbyReason,
};
use protocol::{PeerId, PlannerState};
use std::collections::BTreeMap;

/// Hysteresis configuration preventing oscillation on noisy RTT or throughput jitter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlannerHysteresisConfig {
    pub min_improvement_ratio: f64,
    pub rtt_deadband_ms: f64,
    pub min_replan_interval_ms: u64,
}

impl Default for PlannerHysteresisConfig {
    fn default() -> Self {
        Self {
            min_improvement_ratio: 0.10,
            rtt_deadband_ms: 1.5,
            min_replan_interval_ms: 5_000,
        }
    }
}

#[derive(Debug, Clone)]
struct PreviousSnapshot {
    objective: AllocationObjective,
    plan: AllocationPlan,
    last_rtt_by_peer: BTreeMap<PeerId, f64>,
    max_stage_ms: f64,
    planned_at_ms: u64,
}

/// Pure, clock-free heterogeneous cluster planner with hysteresis and deterministic tie-breaking.
#[derive(Debug, Clone, Default)]
pub struct HeterogeneousPlanner {
    hysteresis: PlannerHysteresisConfig,
    previous: Option<PreviousSnapshot>,
}

impl HeterogeneousPlanner {
    pub fn new(hysteresis: PlannerHysteresisConfig) -> Self {
        Self {
            hysteresis,
            previous: None,
        }
    }

    pub fn reset(&mut self) {
        self.previous = None;
    }

    pub fn plan(
        &mut self,
        objective: AllocationObjective,
        model: &ModelLayerProfile,
        nodes: &[NodeCapacityProfile],
        now_ms: u64,
    ) -> Result<AllocationPlan, AllocationError> {
        let sorted = sort_nodes_deterministically(nodes);
        let dense_est = DenseLayerCostEstimator::default();
        let moe_est = MoeLayerCostEstimator::default();
        let estimator: &dyn LayerCostEstimator = if model.is_moe { &moe_est } else { &dense_est };

        let candidate = match objective {
            AllocationObjective::Latency => LatencyStrategy.allocate(model, &sorted, estimator)?,
            AllocationObjective::Throughput => {
                ThroughputStrategy.allocate(model, &sorted, estimator)?
            }
            AllocationObjective::Capacity => {
                CapacityStrategy.allocate(model, &sorted, estimator)?
            }
        };

        let candidate_max_ms = max_stage_latency(&candidate);
        let current_rtts: BTreeMap<PeerId, f64> = sorted
            .iter()
            .map(|n| (n.peer_id.clone(), n.sanitized_rtt_ms()))
            .collect();

        if let Some(prev) = &self.previous {
            let same_objective = prev.objective == objective;
            let same_peers = prev.last_rtt_by_peer.len() == current_rtts.len()
                && prev
                    .last_rtt_by_peer
                    .keys()
                    .all(|k| current_rtts.contains_key(k));
            let prev_converged = prev.plan.planner_state == PlannerState::Converged;
            let cand_converged = candidate.planner_state == PlannerState::Converged;
            let within_cooldown =
                now_ms.saturating_sub(prev.planned_at_ms) < self.hysteresis.min_replan_interval_ms;
            let rtt_within_deadband = prev.last_rtt_by_peer.iter().all(|(id, old_rtt)| {
                current_rtts.get(id).is_some_and(|new_rtt| {
                    (new_rtt - old_rtt).abs() <= self.hysteresis.rtt_deadband_ms
                })
            });
            let improvement = if prev.max_stage_ms > 0.0 && candidate_max_ms.is_finite() {
                (prev.max_stage_ms - candidate_max_ms) / prev.max_stage_ms
            } else {
                0.0
            };

            if same_objective
                && same_peers
                && prev_converged
                && cand_converged
                && (within_cooldown
                    || (rtt_within_deadband && improvement < self.hysteresis.min_improvement_ratio))
            {
                let mut held = prev.plan.clone();
                for decision in &mut held.decisions {
                    if let NodeDecision::Standby { reason, .. } = decision {
                        if *reason == StandbyReason::HurtsSerialLatency
                            || *reason == StandbyReason::AllLayersCovered
                        {
                            // Preserve existing standby reason or mark ConvergedNoRebalance
                            *reason = StandbyReason::ConvergedNoRebalance;
                        }
                    }
                }
                return Ok(held);
            }
        }

        self.previous = Some(PreviousSnapshot {
            objective,
            plan: candidate.clone(),
            last_rtt_by_peer: current_rtts,
            max_stage_ms: candidate_max_ms,
            planned_at_ms: now_ms,
        });
        Ok(candidate)
    }
}

fn max_stage_latency(plan: &AllocationPlan) -> f64 {
    plan.decisions
        .iter()
        .filter_map(|d| match d {
            NodeDecision::Active(a) => Some(a.estimated_stage_ms),
            NodeDecision::Standby { .. } => None,
        })
        .fold(0.0_f64, f64::max)
}
