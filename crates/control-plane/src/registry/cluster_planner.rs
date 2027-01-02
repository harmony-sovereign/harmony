//! Coordinator-owned global cluster layer assignment planner (`compute_cluster_plan`)
//! acting as a backward-compatible facade over [`super::allocation`], with
//! manual-first pinning, fail-closed post-plan disjointness validation,
//! fast-GPU preference, topology-aware ordering, and heterogeneous VRAM/RAM spillover.

use super::allocation::{
    derive_calibrated_node_metrics, AllocationError, AllocationObjective, DisjointValidator,
    HeterogeneousPlanner, ModelLayerProfile, NodeCapacityProfile, NodeDecision, NodeRoleClass,
    OverlapReport, SkewRebalancer,
};
use protocol::{
    AllocationRequest, AssignmentMode, ClusterModelSpec, KvQuantMode, LayerOverlap, LayerRange,
    PeerId, PeerLayerAssignment, PlannerState, SpilloverPolicy, WorkerHardwareTelemetry,
};
use std::collections::{BTreeMap, HashMap};

/// Default GPU activation workspace headroom reserved per CUDA stage (MiB).
pub const DEFAULT_GPU_HEADROOM_MB: u64 = super::allocation::DEFAULT_GPU_HEADROOM_MB;
/// Default KV-cache context window used when planning slice memory footprints.
pub const DEFAULT_PLANNER_KV_CTX: usize = 2048;

/// Peer input fed into [`compute_cluster_plan`].
#[derive(Debug, Clone, PartialEq)]
pub struct PlannerPeerInput {
    pub peer_id: PeerId,
    pub host_ip: String,
    pub allocation_request: AllocationRequest,
    pub hardware: WorkerHardwareTelemetry,
    pub link_rtt_ms: f32,
}

/// Options governing [`compute_cluster_plan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClusterPlanOptions {
    pub objective: AllocationObjective,
    pub allow_layer_overlap: bool,
    pub kv_quant: KvQuantMode,
    pub target_ctx: usize,
    pub gpu_headroom_mb: u64,
    /// Maximum layers any single node may hold in one stage (`0` = uncapped).
    /// Keeps a lone auto peer from swallowing the whole model so later joiners
    /// still get a slice.
    pub max_slice_layers: u16,
}

impl Default for ClusterPlanOptions {
    fn default() -> Self {
        Self {
            objective: AllocationObjective::Latency,
            allow_layer_overlap: false,
            kv_quant: KvQuantMode::Auto,
            target_ctx: DEFAULT_PLANNER_KV_CTX,
            gpu_headroom_mb: DEFAULT_GPU_HEADROOM_MB,
            // Uncapped unless the caller wires `LayerPlan::max_slice_layers` in
            // (the live coordinator does; pure planner callers stay free to split
            // a whole model across as few stages as they like).
            max_slice_layers: 0,
        }
    }
}

/// Complete deterministic cluster plan produced by the coordinator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClusterPlan {
    pub objective: AllocationObjective,
    pub planner_state: PlannerState,
    pub assignments: Vec<PeerLayerAssignment>,
    pub rejected_peers: Vec<(PeerId, String)>,
    pub layer_overlaps: Vec<LayerOverlap>,
    pub overlapping_layer_count: u16,
    pub layer_gaps: Vec<LayerRange>,
}

fn is_cuda_worker(hw: &WorkerHardwareTelemetry) -> bool {
    hw.backend.eq_ignore_ascii_case("cuda") && hw.vram_usable_mb > 0
}

fn evaluate_peer_spillover(
    model: &ModelLayerProfile,
    peer: &PlannerPeerInput,
    range: LayerRange,
    options: &ClusterPlanOptions,
) -> Result<(SpilloverPolicy, u64), String> {
    let is_cuda = is_cuda_worker(&peer.hardware);
    let total_bytes = model.slice_bytes(range, options.kv_quant, !is_cuda);
    let slice_mb = total_bytes.div_ceil(1024 * 1024);
    let ovr = peer.hardware.spillover_override;

    if !is_cuda {
        if ovr == Some(SpilloverPolicy::GpuOnly) {
            return Err(format!(
                "peer {} is CPU-only and cannot satisfy forced gpu-only policy",
                peer.peer_id
            ));
        }
        let ram_usable = u64::from(peer.hardware.ram_usable_mb);
        if ram_usable > 0 && slice_mb > ram_usable {
            return Err(format!(
                "peer {} CPU slice [{}, {}) requires {} MB, exceeding usable RAM {} MB",
                peer.peer_id, range.start, range.end, slice_mb, ram_usable
            ));
        }
        return Ok((ovr.unwrap_or(SpilloverPolicy::AllowCpuHotPath), 0));
    }

    let vram_usable = u64::from(peer.hardware.vram_usable_mb);
    let needed_vram = slice_mb.saturating_add(options.gpu_headroom_mb);
    if needed_vram <= vram_usable {
        return Ok((ovr.unwrap_or(SpilloverPolicy::GpuOnly), 0));
    }
    if ovr == Some(SpilloverPolicy::GpuOnly) {
        return Err(format!(
            "peer {} slice [{}, {}) needs {} MB VRAM (incl. {} MB headroom), exceeding usable VRAM {} MB under forced gpu-only policy",
            peer.peer_id, range.start, range.end, needed_vram, options.gpu_headroom_mb, vram_usable
        ));
    }
    let excess_mb = needed_vram.saturating_sub(vram_usable);
    let ram_usable = u64::from(peer.hardware.ram_usable_mb);
    if excess_mb > ram_usable {
        return Err(format!(
            "peer {} slice [{}, {}) requires {} MB RAM offload, exceeding usable RAM {} MB",
            peer.peer_id, range.start, range.end, excess_mb, ram_usable
        ));
    }
    Ok((
        ovr.unwrap_or(SpilloverPolicy::GpuPreferred),
        peer.hardware
            .ram_offload_override_mb
            .unwrap_or(excess_mb)
            .min(ram_usable),
    ))
}

fn to_layer_overlaps(
    report: &OverlapReport,
    host_ip_by_peer: &HashMap<&str, &str>,
) -> Vec<LayerOverlap> {
    report
        .spans
        .iter()
        .map(|s| {
            let host_ips = s
                .peer_ids
                .iter()
                .map(|id| {
                    host_ip_by_peer
                        .get(id.as_str())
                        .copied()
                        .unwrap_or("unknown")
                        .to_string()
                })
                .collect();
            LayerOverlap {
                start: s.start,
                end: s.end,
                peers: s.peer_ids.clone(),
                host_ips,
            }
        })
        .collect()
}

/// Compute the global, deterministic, gap-free and overlap-checked [`ClusterPlan`]
/// across all connected compute peers by delegating to [`HeterogeneousPlanner`].
pub fn compute_cluster_plan(
    model: &ClusterModelSpec,
    peers: &[PlannerPeerInput],
    options: &ClusterPlanOptions,
) -> ClusterPlan {
    compute_cluster_plan_internal(model, peers, options, None)
}

/// Compute [`ClusterPlan`] using calibrated hardware metrics and an active [`SkewRebalancer`].
pub fn compute_cluster_plan_with_rebalancer(
    model: &ClusterModelSpec,
    peers: &[PlannerPeerInput],
    options: &ClusterPlanOptions,
    rebalancer: &SkewRebalancer,
) -> ClusterPlan {
    compute_cluster_plan_internal(model, peers, options, Some(rebalancer))
}

fn compute_cluster_plan_internal(
    model: &ClusterModelSpec,
    peers: &[PlannerPeerInput],
    options: &ClusterPlanOptions,
    rebalancer: Option<&SkewRebalancer>,
) -> ClusterPlan {
    if model.total_layers == 0 {
        return ClusterPlan {
            objective: options.objective,
            planner_state: PlannerState::Degraded,
            assignments: Vec::new(),
            rejected_peers: Vec::new(),
            layer_overlaps: Vec::new(),
            overlapping_layer_count: 0,
            layer_gaps: Vec::new(),
        };
    }

    let model_profile = ModelLayerProfile::from_cluster_spec(model, options.target_ctx);
    let peer_by_id: HashMap<&str, &PlannerPeerInput> =
        peers.iter().map(|p| (p.peer_id.as_str(), p)).collect();
    let host_ip_by_peer: HashMap<&str, &str> = peers
        .iter()
        .map(|p| (p.peer_id.as_str(), p.host_ip.as_str()))
        .collect();

    let mut assignments_by_id: BTreeMap<String, PeerLayerAssignment> = BTreeMap::new();
    let mut rejected_peers: Vec<(PeerId, String)> = Vec::new();
    let mut nodes: Vec<NodeCapacityProfile> = Vec::with_capacity(peers.len());

    for peer in peers {
        let is_cuda = is_cuda_worker(&peer.hardware);
        if !is_cuda
            && peer.allocation_request == AllocationRequest::Auto
            && peer.hardware.spillover_override == Some(SpilloverPolicy::GpuOnly)
        {
            rejected_peers.push((
                peer.peer_id.clone(),
                "CPU-only worker excluded under forced gpu-only spillover policy".into(),
            ));
            assignments_by_id.insert(
                peer.peer_id.clone(),
                PeerLayerAssignment {
                    peer_id: peer.peer_id.clone(),
                    mode: AssignmentMode::Standby,
                    range: None,
                    recommended_spillover: SpilloverPolicy::GpuOnly,
                    recommended_ram_offload_mb: 0,
                    standby_reason: Some("excluded by forced gpu-only policy".into()),
                    standby_reason_code: Some(protocol::StandbyReason::ForcedGpuOnly),
                },
            );
            continue;
        }

        let role = if is_cuda {
            if peer.hardware.spillover_override == Some(SpilloverPolicy::GpuOnly) {
                NodeRoleClass::GpuPrimary
            } else {
                NodeRoleClass::GpuWithRamOffload
            }
        } else {
            NodeRoleClass::CpuFallback
        };

        let manual_range = match peer.allocation_request {
            AllocationRequest::Manual { start, end } => Some(LayerRange { start, end }),
            AllocationRequest::Auto => None,
        };

        let calibrated = derive_calibrated_node_metrics(&peer.hardware, is_cuda);
        let mut node = NodeCapacityProfile {
            peer_id: peer.peer_id.clone(),
            host_ip: peer.host_ip.clone(),
            role,
            backend: peer.hardware.backend.clone(),
            vram_usable_mb: u64::from(peer.hardware.vram_usable_mb),
            ram_usable_mb: u64::from(peer.hardware.ram_usable_mb),
            link_rtt_ms: peer.link_rtt_ms,
            measured_tok_s: calibrated.measured_tok_s,
            est_bw_gbps: calibrated.est_bw_gbps,
            pcie_h2d_gbps: calibrated.pcie_h2d_gbps,
            manual_range,
            healthy: true,
            kv_quant: options.kv_quant,
            max_slice_layers: (options.max_slice_layers > 0).then_some(options.max_slice_layers),
        };
        if let Some(reb) = rebalancer {
            reb.apply_to_node_profile(&mut node);
        }
        nodes.push(node);
    }

    let mut planner = HeterogeneousPlanner::default();
    let alloc_plan = planner
        .plan(options.objective, &model_profile, &nodes, 0)
        .unwrap_or_else(|err| super::allocation::AllocationPlan {
            objective: options.objective,
            planner_state: PlannerState::Degraded,
            decisions: Vec::new(),
            overlap_report: OverlapReport::default(),
            rejected_peers: vec![("cluster".into(), err.to_string())],
        });

    for (peer_id, msg) in &alloc_plan.rejected_peers {
        let mut formatted = msg.clone();
        if let Some(peer) = peer_by_id.get(peer_id.as_str()) {
            if peer.hardware.spillover_override == Some(SpilloverPolicy::GpuOnly)
                && !formatted.contains("gpu-only")
            {
                formatted.push_str(" (forced gpu-only policy)");
            }
        }
        rejected_peers.push((peer_id.clone(), formatted));
    }

    let mut active_slices: Vec<(PeerId, LayerRange)> = Vec::new();
    for decision in &alloc_plan.decisions {
        match decision {
            NodeDecision::Active(a) => {
                let Some(peer) = peer_by_id.get(a.peer_id.as_str()).copied() else {
                    continue;
                };
                let (policy, offload_mb) =
                    match evaluate_peer_spillover(&model_profile, peer, a.range, options) {
                        Ok(v) => v,
                        Err(err) => {
                            if !rejected_peers.iter().any(|(id, _)| id == &a.peer_id) {
                                rejected_peers.push((a.peer_id.clone(), err));
                            }
                            (
                                peer.hardware
                                    .spillover_override
                                    .unwrap_or(SpilloverPolicy::GpuPreferred),
                                peer.hardware.ram_offload_override_mb.unwrap_or(0),
                            )
                        }
                    };
                active_slices.push((a.peer_id.clone(), a.range));
                assignments_by_id.insert(
                    a.peer_id.clone(),
                    PeerLayerAssignment {
                        peer_id: a.peer_id.clone(),
                        mode: a.mode,
                        range: Some(a.range),
                        recommended_spillover: policy,
                        recommended_ram_offload_mb: offload_mb,
                        standby_reason: None,
                        standby_reason_code: None,
                    },
                );
            }
            NodeDecision::Standby { peer_id, reason } => {
                let Some(peer) = peer_by_id.get(peer_id.as_str()).copied() else {
                    continue;
                };
                let reason_code = match reason {
                    super::allocation::StandbyReason::HurtsSerialLatency => {
                        protocol::StandbyReason::HurtsSerialLatency
                    }
                    super::allocation::StandbyReason::AllLayersCovered => {
                        protocol::StandbyReason::AllLayersCovered
                    }
                    super::allocation::StandbyReason::ConvergedNoRebalance => {
                        protocol::StandbyReason::ConvergedNoRebalance
                    }
                    super::allocation::StandbyReason::OverlapConflict => {
                        protocol::StandbyReason::OverlapConflict
                    }
                    super::allocation::StandbyReason::ForcedGpuOnly => {
                        protocol::StandbyReason::ForcedGpuOnly
                    }
                    super::allocation::StandbyReason::InsufficientMemory => {
                        protocol::StandbyReason::InsufficientMemory
                    }
                    super::allocation::StandbyReason::InteriorPlacementUnavailable => {
                        protocol::StandbyReason::InteriorPlacementUnavailable
                    }
                };
                assignments_by_id.insert(
                    peer_id.clone(),
                    PeerLayerAssignment {
                        peer_id: peer_id.clone(),
                        mode: AssignmentMode::Standby,
                        range: None,
                        recommended_spillover: peer
                            .hardware
                            .spillover_override
                            .unwrap_or(SpilloverPolicy::GpuPreferred),
                        recommended_ram_offload_mb: 0,
                        standby_reason: Some(reason.as_str().to_string()),
                        standby_reason_code: Some(reason_code),
                    },
                );
            }
        }
    }

    // Post-plan disjointness check across all combined manual + auto slices.
    let mut planner_state = alloc_plan.planner_state;
    let mut overlap_report = alloc_plan.overlap_report.clone();
    if let Err(AllocationError::OverlapDetected(post_report)) =
        DisjointValidator::assert_disjoint(model.total_layers, &active_slices)
    {
        overlap_report = post_report;
        if !options.allow_layer_overlap {
            planner_state = PlannerState::Conflict;
        } else if overlap_report.gaps.is_empty() && rejected_peers.is_empty() {
            planner_state = PlannerState::Converged;
        } else {
            planner_state = PlannerState::Degraded;
        }
    } else if !rejected_peers.is_empty() && planner_state == PlannerState::Converged {
        planner_state = PlannerState::Degraded;
    }

    let layer_overlaps = to_layer_overlaps(&overlap_report, &host_ip_by_peer);

    ClusterPlan {
        objective: alloc_plan.objective,
        planner_state,
        assignments: peers
            .iter()
            .filter_map(|p| assignments_by_id.get(&p.peer_id).cloned())
            .collect(),
        rejected_peers,
        layer_overlaps,
        overlapping_layer_count: overlap_report.overlapping_layer_count,
        layer_gaps: overlap_report.gaps,
    }
}

#[cfg(test)]
#[path = "cluster_planner_tests.rs"]
mod tests;
