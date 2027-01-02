//! Pure allocation strategies: Latency, Throughput, and Capacity.

use super::cost_model::LayerCostEstimator;
use super::overlap::{DisjointValidator, OverlapDetector};
use super::types::{
    AllocationError, AllocationObjective, AllocationPlan, LayerAssignment, ModelLayerProfile,
    NodeCapacityProfile, NodeDecision, NodeRoleClass, OverlapReport, StandbyReason,
};
use protocol::{AssignmentMode, KvQuantMode, LayerRange, PeerId, PlannerState};
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};

/// Pure strategy interface for partitioning uncovered model layers across healthy peers.
pub trait AllocationStrategy {
    fn objective(&self) -> AllocationObjective;

    fn allocate(
        &self,
        model: &ModelLayerProfile,
        nodes: &[NodeCapacityProfile],
        estimator: &dyn LayerCostEstimator,
    ) -> Result<AllocationPlan, AllocationError>;
}

/// Minimizes serial pipeline latency by parking slow LAN CPU peers when GPUs fit.
#[derive(Debug, Clone, Copy, Default)]
pub struct LatencyStrategy;

/// Balances min-max stage latency across healthy nodes within pledged memory caps.
#[derive(Debug, Clone, Copy, Default)]
pub struct ThroughputStrategy;

/// Pools memory across GPU and CPU nodes, placing CPU nodes on disjoint interior slices.
#[derive(Debug, Clone, Copy, Default)]
pub struct CapacityStrategy;

pub(crate) fn sort_nodes_deterministically(
    nodes: &[NodeCapacityProfile],
) -> Vec<NodeCapacityProfile> {
    let mut host_min_rtt: HashMap<&str, u64> = HashMap::new();
    for n in nodes {
        let rtt_us = (n.sanitized_rtt_ms() * 1000.0).round() as u64;
        host_min_rtt
            .entry(n.host_ip.as_str())
            .and_modify(|cur| *cur = (*cur).min(rtt_us))
            .or_insert(rtt_us);
    }
    let mut sorted = nodes.to_vec();
    sorted.sort_by_key(|n| {
        let min_rtt = host_min_rtt.get(n.host_ip.as_str()).copied().unwrap_or(0);
        (
            min_rtt,
            n.host_ip.clone(),
            n.role.role_rank(),
            Reverse(n.vram_usable_mb),
            Reverse(n.ram_usable_mb),
            n.peer_id.clone(),
        )
    });
    sorted
}

enum Prepared<'a> {
    Early(AllocationPlan),
    Ready {
        decisions_by_id: BTreeMap<PeerId, NodeDecision>,
        auto_nodes: Vec<&'a NodeCapacityProfile>,
        gaps: Vec<LayerRange>,
        manual_slices: Vec<(PeerId, LayerRange)>,
        rejected_peers: Vec<(PeerId, String)>,
        overlap_report: OverlapReport,
    },
}

fn prepare_plan<'a>(
    objective: AllocationObjective,
    model: &ModelLayerProfile,
    sorted_nodes: &'a [NodeCapacityProfile],
    estimator: &dyn LayerCostEstimator,
) -> Result<Prepared<'a>, AllocationError> {
    if model.total_layers == 0 {
        return Err(AllocationError::InvalidModel(
            "total_layers must be > 0".into(),
        ));
    }

    let mut decisions_by_id: BTreeMap<PeerId, NodeDecision> = BTreeMap::new();
    let mut rejected_peers: Vec<(PeerId, String)> = Vec::new();
    let mut manual_slices: Vec<(PeerId, LayerRange)> = Vec::new();
    let mut auto_nodes: Vec<&NodeCapacityProfile> = Vec::new();

    for node in sorted_nodes {
        if !node.healthy {
            rejected_peers.push((node.peer_id.clone(), "peer marked unhealthy".into()));
            decisions_by_id.insert(
                node.peer_id.clone(),
                NodeDecision::Standby {
                    peer_id: node.peer_id.clone(),
                    reason: StandbyReason::InsufficientMemory,
                },
            );
            continue;
        }
        match node.manual_range {
            Some(range) => {
                if range.start >= range.end || range.end > model.total_layers {
                    rejected_peers.push((
                        node.peer_id.clone(),
                        format!(
                            "manual layer range [{}, {}) out of bounds for {}-layer model",
                            range.start, range.end, model.total_layers
                        ),
                    ));
                    decisions_by_id.insert(
                        node.peer_id.clone(),
                        NodeDecision::Standby {
                            peer_id: node.peer_id.clone(),
                            reason: StandbyReason::InsufficientMemory,
                        },
                    );
                } else {
                    manual_slices.push((node.peer_id.clone(), range));
                    let mem = estimator.estimate_slice_bytes(model, node, range);
                    let ms = estimator.estimate_stage_ms(model, node, range);
                    decisions_by_id.insert(
                        node.peer_id.clone(),
                        NodeDecision::Active(LayerAssignment {
                            peer_id: node.peer_id.clone(),
                            range,
                            mode: AssignmentMode::Manual,
                            estimated_mem_bytes: mem,
                            estimated_stage_ms: ms,
                        }),
                    );
                }
            }
            None => auto_nodes.push(node),
        }
    }

    let overlap_report = OverlapDetector::analyze(model.total_layers, &manual_slices);
    if overlap_report.overlapping_layer_count > 0 {
        for node in auto_nodes {
            decisions_by_id.insert(
                node.peer_id.clone(),
                NodeDecision::Standby {
                    peer_id: node.peer_id.clone(),
                    reason: StandbyReason::OverlapConflict,
                },
            );
        }
        return Ok(Prepared::Early(AllocationPlan {
            objective,
            planner_state: PlannerState::Conflict,
            decisions: collect_decisions(sorted_nodes, &decisions_by_id),
            overlap_report,
            rejected_peers,
        }));
    }

    if overlap_report.gaps.is_empty() {
        for node in auto_nodes {
            decisions_by_id.insert(
                node.peer_id.clone(),
                NodeDecision::Standby {
                    peer_id: node.peer_id.clone(),
                    reason: StandbyReason::AllLayersCovered,
                },
            );
        }
        let state = if rejected_peers.is_empty() {
            PlannerState::Converged
        } else {
            PlannerState::Degraded
        };
        return Ok(Prepared::Early(AllocationPlan {
            objective,
            planner_state: state,
            decisions: collect_decisions(sorted_nodes, &decisions_by_id),
            overlap_report,
            rejected_peers,
        }));
    }

    let gaps = overlap_report.gaps.clone();
    Ok(Prepared::Ready {
        decisions_by_id,
        auto_nodes,
        gaps,
        manual_slices,
        rejected_peers,
        overlap_report,
    })
}

fn collect_decisions(
    sorted_nodes: &[NodeCapacityProfile],
    by_id: &BTreeMap<PeerId, NodeDecision>,
) -> Vec<NodeDecision> {
    sorted_nodes
        .iter()
        .filter_map(|n| by_id.get(&n.peer_id).cloned())
        .collect()
}

fn partition_gap_proportionally(gap: LayerRange, weights: &[u64]) -> Vec<(usize, LayerRange)> {
    let total_gap = usize::from(gap.end.saturating_sub(gap.start));
    if total_gap == 0 || weights.is_empty() {
        return Vec::new();
    }
    let k = weights.len().min(total_gap);
    let active_weights: Vec<u64> = weights.iter().take(k).map(|&w| w.max(1)).collect();
    let total_w: u128 = active_weights.iter().map(|&w| u128::from(w)).sum();

    let mut counts = vec![1usize; k];
    let remaining = total_gap - k;
    if remaining > 0 && total_w > 0 {
        let mut fracs: Vec<(usize, u128)> = Vec::with_capacity(k);
        let mut assigned = 0usize;
        for (idx, &w) in active_weights.iter().enumerate() {
            let num = (remaining as u128) * u128::from(w);
            let add = (num / total_w) as usize;
            counts[idx] += add;
            assigned += add;
            fracs.push((idx, num % total_w));
        }
        fracs.sort_by_key(|&(idx, rem)| (Reverse(rem), idx));
        for &(idx, _) in fracs.iter().take(remaining.saturating_sub(assigned)) {
            counts[idx] += 1;
        }
    }

    let mut out = Vec::with_capacity(k);
    let mut cursor = gap.start;
    for (idx, cnt) in counts.into_iter().enumerate() {
        if cnt > 0 {
            let end = cursor.saturating_add(cnt as u16);
            out.push((idx, LayerRange { start: cursor, end }));
            cursor = end;
        }
    }
    out
}

struct GapAssignmentParams<'a> {
    objective: AllocationObjective,
    model: &'a ModelLayerProfile,
    sorted_nodes: &'a [NodeCapacityProfile],
    candidates: &'a [(&'a NodeCapacityProfile, u64, u64)],
    gaps: &'a [LayerRange],
    estimator: &'a dyn LayerCostEstimator,
}

/// Largest prefix of `wanted` that respects both the node's slice cap
/// (`NodeCapacityProfile::max_slice_layers`) and its memory budget.
///
/// Returns `(fitted_range, estimated_bytes)`, or `None` when not even a single
/// layer fits — only then is the node rejected as `InsufficientMemory`. Trimming
/// instead of rejecting keeps a low-RAM or capped peer in the pipeline (the old
/// `HardwareAwarePlanner::plan_slice` contract: "the run that fits").
fn fit_slice_to_capacity(
    estimator: &dyn LayerCostEstimator,
    model: &ModelLayerProfile,
    node: &NodeCapacityProfile,
    wanted: LayerRange,
    mem_cap_bytes: u64,
) -> Option<(LayerRange, u64)> {
    if mem_cap_bytes == 0 || wanted.start >= wanted.end {
        return None;
    }
    let wanted_len = usize::from(wanted.end - wanted.start);
    let cap_len = node
        .max_slice_layers
        .filter(|cap| *cap > 0)
        .map_or(wanted_len, |cap| wanted_len.min(usize::from(cap)));
    let capped = LayerRange {
        start: wanted.start,
        end: wanted.start + u16::try_from(cap_len).unwrap_or(u16::MAX),
    };
    // A `GpuPrimary` node is one whose operator forced `gpu-only`: it must hold its
    // whole share inside VRAM. Trimming it would silently downgrade that policy
    // into partial coverage, so keep the loud `InsufficientMemory` rejection.
    let trimmable = node.role != NodeRoleClass::GpuPrimary;
    let mut len = if trimmable {
        cap_len
    } else {
        let needed = estimator.estimate_slice_bytes(model, node, capped);
        return (needed <= mem_cap_bytes).then_some((capped, needed));
    };
    while len > 0 {
        let candidate = LayerRange {
            start: wanted.start,
            end: wanted.start + u16::try_from(len).unwrap_or(u16::MAX),
        };
        let needed = estimator.estimate_slice_bytes(model, node, candidate);
        if needed <= mem_cap_bytes {
            return Some((candidate, needed));
        }
        len -= 1;
    }
    None
}

fn assign_gaps_across_candidates(
    params: GapAssignmentParams<'_>,
    mut decisions_by_id: BTreeMap<PeerId, NodeDecision>,
    manual_slices: Vec<(PeerId, LayerRange)>,
    mut rejected_peers: Vec<(PeerId, String)>,
) -> Result<AllocationPlan, AllocationError> {
    let GapAssignmentParams {
        objective,
        model,
        sorted_nodes,
        candidates,
        gaps,
        estimator,
    } = params;
    if candidates.is_empty() {
        let remaining_gaps = OverlapDetector::analyze(model.total_layers, &manual_slices).gaps;
        return Ok(AllocationPlan {
            objective,
            planner_state: PlannerState::Degraded,
            decisions: collect_decisions(sorted_nodes, &decisions_by_id),
            overlap_report: OverlapReport {
                spans: Vec::new(),
                overlapping_layer_count: 0,
                gaps: remaining_gaps,
            },
            rejected_peers,
        });
    }

    let mut all_slices = manual_slices;
    let total_gap_layers: usize = gaps
        .iter()
        .map(|g| usize::from(g.end.saturating_sub(g.start)))
        .sum();
    let mut cursor = 0usize;

    for (g_idx, gap) in gaps.iter().enumerate() {
        let gap_len = usize::from(gap.end.saturating_sub(gap.start));
        let left = candidates.len().saturating_sub(cursor);
        if left == 0 || gap_len == 0 {
            break;
        }
        let share = if g_idx + 1 == gaps.len() {
            left
        } else {
            ((gap_len * candidates.len()) / total_gap_layers.max(1))
                .max(1)
                .min(left)
        };
        let sub_cands = &candidates[cursor..cursor + share];
        let sub_weights: Vec<u64> = sub_cands.iter().map(|&(_, w, _)| w.max(1)).collect();
        let parts = partition_gap_proportionally(*gap, &sub_weights);
        // Layers dropped from one candidate's share (slice cap or memory budget)
        // roll forward to the next candidate so the stage stays contiguous; any
        // remainder at the end of the gap is left for later joiners.
        let mut next_start = gap.start;
        for (local_i, range) in parts {
            let (node, _, mem_cap_bytes) = sub_cands[local_i];
            let start = next_start;
            if start >= range.end {
                decisions_by_id.insert(
                    node.peer_id.clone(),
                    NodeDecision::Standby {
                        peer_id: node.peer_id.clone(),
                        reason: StandbyReason::AllLayersCovered,
                    },
                );
                continue;
            }
            match fit_slice_to_capacity(
                estimator,
                model,
                node,
                LayerRange {
                    start,
                    end: range.end,
                },
                mem_cap_bytes,
            ) {
                Some((fitted, needed)) => {
                    let stage_ms = estimator.estimate_stage_ms(model, node, fitted);
                    all_slices.push((node.peer_id.clone(), fitted));
                    decisions_by_id.insert(
                        node.peer_id.clone(),
                        NodeDecision::Active(LayerAssignment {
                            peer_id: node.peer_id.clone(),
                            range: fitted,
                            mode: AssignmentMode::Auto,
                            estimated_mem_bytes: needed,
                            estimated_stage_ms: stage_ms,
                        }),
                    );
                    next_start = fitted.end;
                }
                None => {
                    let needed = estimator.estimate_slice_bytes(model, node, range);
                    rejected_peers.push((
                        node.peer_id.clone(),
                        format!(
                            "slice [{}, {}) requires {} bytes, exceeding budget {} bytes",
                            range.start, range.end, needed, mem_cap_bytes
                        ),
                    ));
                    decisions_by_id.insert(
                        node.peer_id.clone(),
                        NodeDecision::Standby {
                            peer_id: node.peer_id.clone(),
                            reason: StandbyReason::InsufficientMemory,
                        },
                    );
                }
            }
        }
        for &(node, _, _) in sub_cands {
            if !decisions_by_id.contains_key(&node.peer_id) {
                decisions_by_id.insert(
                    node.peer_id.clone(),
                    NodeDecision::Standby {
                        peer_id: node.peer_id.clone(),
                        reason: StandbyReason::AllLayersCovered,
                    },
                );
            }
        }
        cursor = cursor.saturating_add(share);
    }

    for &(node, _, _) in &candidates[cursor..] {
        decisions_by_id.insert(
            node.peer_id.clone(),
            NodeDecision::Standby {
                peer_id: node.peer_id.clone(),
                reason: StandbyReason::AllLayersCovered,
            },
        );
    }

    DisjointValidator::assert_disjoint(model.total_layers, &all_slices)?;
    let post_report = OverlapDetector::analyze(model.total_layers, &all_slices);
    let planner_state = if post_report.gaps.is_empty() && rejected_peers.is_empty() {
        PlannerState::Converged
    } else {
        PlannerState::Degraded
    };

    Ok(AllocationPlan {
        objective,
        planner_state,
        decisions: collect_decisions(sorted_nodes, &decisions_by_id),
        overlap_report: post_report,
        rejected_peers,
    })
}

impl AllocationStrategy for LatencyStrategy {
    fn objective(&self) -> AllocationObjective {
        AllocationObjective::Latency
    }

    fn allocate(
        &self,
        model: &ModelLayerProfile,
        nodes: &[NodeCapacityProfile],
        estimator: &dyn LayerCostEstimator,
    ) -> Result<AllocationPlan, AllocationError> {
        let sorted = sort_nodes_deterministically(nodes);
        let (mut decisions_by_id, auto_nodes, gaps, manual_slices, rejected_peers, _) =
            match prepare_plan(self.objective(), model, &sorted, estimator)? {
                Prepared::Early(plan) => return Ok(plan),
                Prepared::Ready {
                    decisions_by_id,
                    auto_nodes,
                    gaps,
                    manual_slices,
                    rejected_peers,
                    overlap_report,
                } => (
                    decisions_by_id,
                    auto_nodes,
                    gaps,
                    manual_slices,
                    rejected_peers,
                    overlap_report,
                ),
            };

        let gpu_auto: Vec<&NodeCapacityProfile> = auto_nodes
            .iter()
            .copied()
            .filter(|n| n.role.is_gpu())
            .collect();
        let cpu_auto: Vec<&NodeCapacityProfile> = auto_nodes
            .iter()
            .copied()
            .filter(|n| !n.role.is_gpu())
            .collect();

        let total_gap_bytes: u64 = gaps
            .iter()
            .map(|g| model.slice_bytes(*g, KvQuantMode::Fp16, false))
            .fold(0u64, u64::saturating_add);
        let total_gpu_budget: u64 = gpu_auto
            .iter()
            .map(|n| estimator.node_weight(model, n).memory_budget_bytes)
            .fold(0u64, u64::saturating_add);

        let gpus_cover_all = !gpu_auto.is_empty() && total_gap_bytes <= total_gpu_budget;
        let active_pool: Vec<&NodeCapacityProfile> = if gpus_cover_all {
            for cpu in &cpu_auto {
                decisions_by_id.insert(
                    cpu.peer_id.clone(),
                    NodeDecision::Standby {
                        peer_id: cpu.peer_id.clone(),
                        reason: StandbyReason::HurtsSerialLatency,
                    },
                );
            }
            gpu_auto
        } else {
            auto_nodes
        };

        let n_active = active_pool.len();
        let embed_mb = model.embed_bytes.div_ceil(1024 * 1024);
        let head_mb = model.head_bytes.div_ceil(1024 * 1024);
        let candidates: Vec<(&NodeCapacityProfile, u64, u64)> = active_pool
            .into_iter()
            .enumerate()
            .map(|(idx, n)| {
                let nw = estimator.node_weight(model, n);
                let mut w = nw.speed_weight;
                if idx == 0 && gaps.first().is_some_and(|g| g.start == 0) {
                    w = w.saturating_sub(embed_mb / 16);
                }
                if idx + 1 == n_active && gaps.last().is_some_and(|g| g.end == model.total_layers) {
                    w = w.saturating_sub(head_mb / 16);
                }
                (n, w.max(1), nw.memory_budget_bytes)
            })
            .collect();

        assign_gaps_across_candidates(
            GapAssignmentParams {
                objective: self.objective(),
                model,
                sorted_nodes: &sorted,
                candidates: &candidates,
                gaps: &gaps,
                estimator,
            },
            decisions_by_id,
            manual_slices,
            rejected_peers,
        )
    }
}

impl AllocationStrategy for ThroughputStrategy {
    fn objective(&self) -> AllocationObjective {
        AllocationObjective::Throughput
    }

    fn allocate(
        &self,
        model: &ModelLayerProfile,
        nodes: &[NodeCapacityProfile],
        estimator: &dyn LayerCostEstimator,
    ) -> Result<AllocationPlan, AllocationError> {
        let sorted = sort_nodes_deterministically(nodes);
        let (mut decisions_by_id, auto_nodes, gaps, manual_slices, mut rejected_peers, _) =
            match prepare_plan(self.objective(), model, &sorted, estimator)? {
                Prepared::Early(plan) => return Ok(plan),
                Prepared::Ready {
                    decisions_by_id,
                    auto_nodes,
                    gaps,
                    manual_slices,
                    rejected_peers,
                    overlap_report,
                } => (
                    decisions_by_id,
                    auto_nodes,
                    gaps,
                    manual_slices,
                    rejected_peers,
                    overlap_report,
                ),
            };

        let mut candidates: Vec<(&NodeCapacityProfile, u64, u64)> = Vec::new();
        for n in auto_nodes {
            let nw = estimator.node_weight(model, n);
            if nw.memory_budget_bytes == 0 {
                rejected_peers.push((n.peer_id.clone(), "zero usable memory budget".into()));
                decisions_by_id.insert(
                    n.peer_id.clone(),
                    NodeDecision::Standby {
                        peer_id: n.peer_id.clone(),
                        reason: StandbyReason::InsufficientMemory,
                    },
                );
            } else {
                candidates.push((n, nw.speed_weight.max(1), nw.memory_budget_bytes));
            }
        }

        if gaps.len() == 1 && candidates.len() > 1 {
            let gap = gaps[0];
            for _ in 0..4 {
                let w: Vec<u64> = candidates.iter().map(|c| c.1).collect();
                let parts = partition_gap_proportionally(gap, &w);
                if parts.len() <= 1 {
                    break;
                }
                let lats: Vec<f64> = parts
                    .iter()
                    .map(|&(i, r)| estimator.estimate_stage_ms(model, candidates[i].0, r))
                    .collect();
                let avg_ms = lats.iter().sum::<f64>() / (lats.len() as f64);
                if avg_ms <= 0.0 || !avg_ms.is_finite() {
                    break;
                }
                for (i, lat) in lats.into_iter().enumerate() {
                    if lat > 0.0 && lat.is_finite() {
                        let ratio = (avg_ms / lat).clamp(0.5, 2.0);
                        candidates[i].1 =
                            ((candidates[i].1 as f64) * ratio).round().max(1.0) as u64;
                    }
                }
            }
        }

        assign_gaps_across_candidates(
            GapAssignmentParams {
                objective: self.objective(),
                model,
                sorted_nodes: &sorted,
                candidates: &candidates,
                gaps: &gaps,
                estimator,
            },
            decisions_by_id,
            manual_slices,
            rejected_peers,
        )
    }
}

impl AllocationStrategy for CapacityStrategy {
    fn objective(&self) -> AllocationObjective {
        AllocationObjective::Capacity
    }

    fn allocate(
        &self,
        model: &ModelLayerProfile,
        nodes: &[NodeCapacityProfile],
        estimator: &dyn LayerCostEstimator,
    ) -> Result<AllocationPlan, AllocationError> {
        let sorted = sort_nodes_deterministically(nodes);
        let (mut decisions_by_id, auto_nodes, gaps, manual_slices, rejected_peers, _) =
            match prepare_plan(self.objective(), model, &sorted, estimator)? {
                Prepared::Early(plan) => return Ok(plan),
                Prepared::Ready {
                    decisions_by_id,
                    auto_nodes,
                    gaps,
                    manual_slices,
                    rejected_peers,
                    overlap_report,
                } => (
                    decisions_by_id,
                    auto_nodes,
                    gaps,
                    manual_slices,
                    rejected_peers,
                    overlap_report,
                ),
            };

        let gpu_auto: Vec<&NodeCapacityProfile> = auto_nodes
            .iter()
            .copied()
            .filter(|n| n.role.is_gpu())
            .collect();
        let cpu_auto: Vec<&NodeCapacityProfile> = auto_nodes
            .iter()
            .copied()
            .filter(|n| !n.role.is_gpu())
            .collect();

        let has_gpus = !gpu_auto.is_empty();
        let mut ordered: Vec<(&NodeCapacityProfile, u64, u64)> = Vec::new();

        if has_gpus {
            let touches_start = gaps.first().is_some_and(|g| g.start == 0);
            let touches_end = gaps.last().is_some_and(|g| g.end == model.total_layers);
            let need_gpu_ends = usize::from(touches_start) + usize::from(touches_end);

            let mut interior_cpus = Vec::new();
            for cpu in cpu_auto {
                let nw = estimator.node_weight(model, cpu);
                let cpu_cap_bytes = nw.ram_bytes.saturating_mul(80) / 100;
                if gpu_auto.len() >= need_gpu_ends && gaps.len() == 1 {
                    interior_cpus.push((cpu, nw.capacity_weight.max(1), cpu_cap_bytes));
                } else if cpu.role == NodeRoleClass::CpuInteriorOnly {
                    decisions_by_id.insert(
                        cpu.peer_id.clone(),
                        NodeDecision::Standby {
                            peer_id: cpu.peer_id.clone(),
                            reason: StandbyReason::InteriorPlacementUnavailable,
                        },
                    );
                } else {
                    interior_cpus.push((cpu, nw.capacity_weight.max(1), cpu_cap_bytes));
                }
            }

            let mut gpu_cands: Vec<(&NodeCapacityProfile, u64, u64)> = gpu_auto
                .into_iter()
                .map(|g| {
                    let nw = estimator.node_weight(model, g);
                    (g, nw.capacity_weight.max(1), nw.memory_budget_bytes)
                })
                .collect();

            if let Some(first_gpu) = gpu_cands.first().copied() {
                ordered.push(first_gpu);
                ordered.extend(interior_cpus);
                ordered.extend(gpu_cands.drain(1..));
            }
        } else {
            for cpu in cpu_auto {
                let nw = estimator.node_weight(model, cpu);
                let cpu_cap_bytes = nw.ram_bytes.saturating_mul(80) / 100;
                ordered.push((cpu, nw.capacity_weight.max(1), cpu_cap_bytes));
            }
        }

        assign_gaps_across_candidates(
            GapAssignmentParams {
                objective: self.objective(),
                model,
                sorted_nodes: &sorted,
                candidates: &ordered,
                gaps: &gaps,
                estimator,
            },
            decisions_by_id,
            manual_slices,
            rejected_peers,
        )
    }
}
