//! Coordinator-owned global cluster layer assignment planner (`compute_cluster_plan`)
//! with manual-first pinning, fail-closed overlap detection, fast-GPU preference,
//! topology-aware ordering, and heterogeneous VRAM/RAM spillover balancing.

use protocol::{
    AllocationRequest, AssignmentMode, ClusterModelSpec, KvQuantMode, LayerOverlap, LayerRange,
    PeerId, PeerLayerAssignment, PlannerState, SpilloverPolicy, WorkerHardwareTelemetry,
};
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};

/// Default GPU activation workspace headroom reserved per CUDA stage (MiB).
pub const DEFAULT_GPU_HEADROOM_MB: u64 = 256;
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
    pub allow_layer_overlap: bool,
    pub kv_quant: KvQuantMode,
    pub target_ctx: usize,
    pub gpu_headroom_mb: u64,
}

impl Default for ClusterPlanOptions {
    fn default() -> Self {
        Self {
            allow_layer_overlap: false,
            kv_quant: KvQuantMode::Auto,
            target_ctx: DEFAULT_PLANNER_KV_CTX,
            gpu_headroom_mb: DEFAULT_GPU_HEADROOM_MB,
        }
    }
}

/// Complete deterministic cluster plan produced by the coordinator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClusterPlan {
    pub planner_state: PlannerState,
    pub assignments: Vec<PeerLayerAssignment>,
    pub rejected_peers: Vec<(PeerId, String)>,
    pub layer_overlaps: Vec<LayerOverlap>,
    pub layer_gaps: Vec<LayerRange>,
}

fn is_cuda_worker(hw: &WorkerHardwareTelemetry) -> bool {
    hw.backend.eq_ignore_ascii_case("cuda") && hw.vram_usable_mb > 0
}

fn kv_bytes_for_layers(
    model: &ClusterModelSpec,
    num_layers: u16,
    target_ctx: usize,
    kv_quant: KvQuantMode,
    is_cpu: bool,
) -> u64 {
    let fp16 = u64::from(num_layers)
        .saturating_mul(u64::try_from(target_ctx).unwrap_or(u64::MAX))
        .saturating_mul(model.kv_bytes_per_token_per_layer_fp16);
    let tq = match kv_quant {
        KvQuantMode::TurboQuant => true,
        KvQuantMode::Auto => is_cpu,
        KvQuantMode::Fp16 => false,
    };
    if tq {
        fp16.div_ceil(5)
    } else {
        fp16
    }
}

fn slice_total_bytes(
    model: &ClusterModelSpec,
    start: u16,
    end: u16,
    target_ctx: usize,
    kv_quant: KvQuantMode,
    is_cpu: bool,
) -> u64 {
    let mut sum = 0u64;
    for idx in start..end {
        let i = usize::from(idx);
        let pinned = model.per_layer_pinned_bytes.get(i).copied().unwrap_or(0);
        let expert = model.per_layer_expert_bytes.get(i).copied().unwrap_or(0);
        sum = sum.saturating_add(pinned).saturating_add(expert);
    }
    if start == 0 {
        sum = sum.saturating_add(model.embed_bytes);
    }
    if end >= model.total_layers && model.total_layers > 0 {
        let head = if start == 0 && model.tie_word_embeddings {
            model.head_bytes.saturating_sub(model.embed_bytes)
        } else {
            model.head_bytes
        };
        sum = sum.saturating_add(head);
    }
    sum.saturating_add(kv_bytes_for_layers(
        model,
        end.saturating_sub(start),
        target_ctx,
        kv_quant,
        is_cpu,
    ))
}

fn compute_overlaps(
    total_layers: u16,
    pinned: &[(&PlannerPeerInput, LayerRange)],
) -> Vec<LayerOverlap> {
    let n = usize::from(total_layers);
    let mut holders: Vec<Vec<(String, String)>> = vec![Vec::new(); n];
    for (peer, range) in pinned {
        for layer in range.start..range.end.min(total_layers) {
            holders[usize::from(layer)].push((peer.peer_id.clone(), peer.host_ip.clone()));
        }
    }
    let mut overlaps = Vec::new();
    let mut i = 0usize;
    while i < n {
        if holders[i].len() > 1 {
            let mut key = holders[i].clone();
            key.sort();
            let mut j = i + 1;
            while j < n {
                let mut next_key = holders[j].clone();
                next_key.sort();
                if next_key == key {
                    j += 1;
                } else {
                    break;
                }
            }
            let peers = key.iter().map(|(p, _)| p.clone()).collect();
            let host_ips = key.iter().map(|(_, ip)| ip.clone()).collect();
            overlaps.push(LayerOverlap {
                start: i as u16,
                end: j as u16,
                peers,
                host_ips,
            });
            i = j;
        } else {
            i += 1;
        }
    }
    overlaps
}

fn compute_uncovered_gaps(total_layers: u16, covered: &[LayerRange]) -> Vec<LayerRange> {
    let n = usize::from(total_layers);
    let mut flags = vec![false; n];
    for r in covered {
        for layer in r.start..r.end.min(total_layers) {
            flags[usize::from(layer)] = true;
        }
    }
    let mut gaps = Vec::new();
    let mut i = 0usize;
    while i < n {
        if !flags[i] {
            let mut j = i + 1;
            while j < n && !flags[j] {
                j += 1;
            }
            gaps.push(LayerRange {
                start: i as u16,
                end: j as u16,
            });
            i = j;
        } else {
            i += 1;
        }
    }
    gaps
}

fn sort_active_topology(peers: &mut [&PlannerPeerInput]) {
    let mut host_min_rtt: HashMap<&str, u64> = HashMap::new();
    for p in peers.iter() {
        let rtt_micros = (p.link_rtt_ms.max(0.0) * 1000.0).round() as u64;
        host_min_rtt
            .entry(p.host_ip.as_str())
            .and_modify(|cur| *cur = (*cur).min(rtt_micros))
            .or_insert(rtt_micros);
    }
    peers.sort_by_key(|p| {
        let min_rtt = host_min_rtt.get(p.host_ip.as_str()).copied().unwrap_or(0);
        let backend_rank: u8 = if is_cuda_worker(&p.hardware) { 0 } else { 1 };
        (
            min_rtt,
            p.host_ip.clone(),
            backend_rank,
            Reverse(p.hardware.vram_usable_mb),
            Reverse(p.hardware.ram_usable_mb),
            p.peer_id.clone(),
        )
    });
}

fn evaluate_peer_spillover(
    model: &ClusterModelSpec,
    peer: &PlannerPeerInput,
    range: LayerRange,
    options: &ClusterPlanOptions,
) -> Result<(SpilloverPolicy, u64), String> {
    let is_cuda = is_cuda_worker(&peer.hardware);
    let total_bytes = slice_total_bytes(
        model,
        range.start,
        range.end,
        options.target_ctx,
        options.kv_quant,
        !is_cuda,
    );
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
            let end = cursor + (cnt as u16);
            out.push((idx, LayerRange { start: cursor, end }));
            cursor = end;
        }
    }
    out
}

/// Compute the global, deterministic, gap-free and overlap-checked [`ClusterPlan`]
/// across all connected compute peers.
pub fn compute_cluster_plan(
    model: &ClusterModelSpec,
    peers: &[PlannerPeerInput],
    options: &ClusterPlanOptions,
) -> ClusterPlan {
    let total_layers = model.total_layers;
    let mut assignments_by_id: BTreeMap<String, PeerLayerAssignment> = BTreeMap::new();
    let mut rejected_peers: Vec<(PeerId, String)> = Vec::new();
    let mut valid_manual: Vec<(&PlannerPeerInput, LayerRange)> = Vec::new();
    let mut auto_peers: Vec<&PlannerPeerInput> = Vec::new();

    for peer in peers {
        match peer.allocation_request {
            AllocationRequest::Manual { start, end } => {
                if start >= end || end > total_layers {
                    let msg = format!(
                        "manual layer range [{start}, {end}) is out of bounds for {total_layers}-layer model"
                    );
                    tracing::error!(peer = %peer.peer_id, "{msg}");
                    rejected_peers.push((peer.peer_id.clone(), msg));
                } else {
                    let range = LayerRange { start, end };
                    valid_manual.push((peer, range));
                }
            }
            AllocationRequest::Auto => auto_peers.push(peer),
        }
    }

    let layer_overlaps = compute_overlaps(total_layers, &valid_manual);
    if !layer_overlaps.is_empty() {
        for ov in &layer_overlaps {
            tracing::error!(
                start = ov.start,
                end = ov.end,
                peers = ?ov.peers,
                host_ips = ?ov.host_ips,
                "manual layer overlap detected across [{}, {})",
                ov.start,
                ov.end
            );
        }
    }

    for (peer, range) in &valid_manual {
        let (policy, offload_mb) = match evaluate_peer_spillover(model, peer, *range, options) {
            Ok(v) => v,
            Err(err) => {
                rejected_peers.push((peer.peer_id.clone(), err));
                (
                    peer.hardware
                        .spillover_override
                        .unwrap_or(SpilloverPolicy::GpuPreferred),
                    peer.hardware.ram_offload_override_mb.unwrap_or(0),
                )
            }
        };
        assignments_by_id.insert(
            peer.peer_id.clone(),
            PeerLayerAssignment {
                peer_id: peer.peer_id.clone(),
                mode: AssignmentMode::Manual,
                range: Some(*range),
                recommended_spillover: policy,
                recommended_ram_offload_mb: offload_mb,
                standby_reason: None,
            },
        );
    }

    if !layer_overlaps.is_empty() && !options.allow_layer_overlap {
        for peer in &auto_peers {
            assignments_by_id.insert(
                peer.peer_id.clone(),
                PeerLayerAssignment {
                    peer_id: peer.peer_id.clone(),
                    mode: AssignmentMode::Standby,
                    range: None,
                    recommended_spillover: SpilloverPolicy::GpuPreferred,
                    recommended_ram_offload_mb: 0,
                    standby_reason: Some("manual layer overlap conflict".into()),
                },
            );
        }
        let covered: Vec<LayerRange> = valid_manual.iter().map(|(_, r)| *r).collect();
        let layer_gaps = compute_uncovered_gaps(total_layers, &covered);
        return ClusterPlan {
            planner_state: PlannerState::Conflict,
            assignments: peers
                .iter()
                .filter_map(|p| assignments_by_id.get(&p.peer_id).cloned())
                .collect(),
            rejected_peers,
            layer_overlaps,
            layer_gaps,
        };
    }

    let manual_ranges: Vec<LayerRange> = valid_manual.iter().map(|(_, r)| *r).collect();
    let gaps = compute_uncovered_gaps(total_layers, &manual_ranges);
    if gaps.is_empty() {
        for peer in &auto_peers {
            assignments_by_id.insert(
                peer.peer_id.clone(),
                PeerLayerAssignment {
                    peer_id: peer.peer_id.clone(),
                    mode: AssignmentMode::Standby,
                    range: None,
                    recommended_spillover: SpilloverPolicy::GpuPreferred,
                    recommended_ram_offload_mb: 0,
                    standby_reason: Some("all layers already assigned".into()),
                },
            );
        }
        return ClusterPlan {
            planner_state: if layer_overlaps.is_empty() && rejected_peers.is_empty() {
                PlannerState::Converged
            } else if !layer_overlaps.is_empty() && !options.allow_layer_overlap {
                PlannerState::Conflict
            } else {
                PlannerState::Degraded
            },
            assignments: peers
                .iter()
                .filter_map(|p| assignments_by_id.get(&p.peer_id).cloned())
                .collect(),
            rejected_peers,
            layer_overlaps,
            layer_gaps: Vec::new(),
        };
    }

    let mut cuda_auto: Vec<&PlannerPeerInput> = Vec::new();
    let mut cpu_auto: Vec<&PlannerPeerInput> = Vec::new();
    for peer in &auto_peers {
        if is_cuda_worker(&peer.hardware) {
            cuda_auto.push(*peer);
        } else {
            cpu_auto.push(*peer);
        }
    }

    let total_gap_mb: u64 = gaps
        .iter()
        .map(|g| {
            slice_total_bytes(
                model,
                g.start,
                g.end,
                options.target_ctx,
                options.kv_quant,
                false,
            )
            .div_ceil(1024 * 1024)
        })
        .sum();
    let total_cuda_usable_mb: u64 = cuda_auto
        .iter()
        .map(|p| u64::from(p.hardware.vram_usable_mb).saturating_sub(options.gpu_headroom_mb))
        .sum();
    let fast_gpu_fits = !cuda_auto.is_empty() && total_gap_mb <= total_cuda_usable_mb;

    let mut active_auto: Vec<&PlannerPeerInput> = if fast_gpu_fits {
        for peer in &cpu_auto {
            assignments_by_id.insert(
                peer.peer_id.clone(),
                PeerLayerAssignment {
                    peer_id: peer.peer_id.clone(),
                    mode: AssignmentMode::Standby,
                    range: None,
                    recommended_spillover: SpilloverPolicy::GpuPreferred,
                    recommended_ram_offload_mb: 0,
                    standby_reason: Some(
                        "model fits in GPU VRAM across active CUDA workers".into(),
                    ),
                },
            );
        }
        cuda_auto
    } else {
        let mut pool = cuda_auto;
        for peer in cpu_auto {
            if peer.hardware.spillover_override == Some(SpilloverPolicy::GpuOnly) {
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
                    },
                );
            } else {
                pool.push(peer);
            }
        }
        pool
    };

    sort_active_topology(&mut active_auto);

    if active_auto.is_empty() {
        return ClusterPlan {
            planner_state: PlannerState::Degraded,
            assignments: peers
                .iter()
                .filter_map(|p| assignments_by_id.get(&p.peer_id).cloned())
                .collect(),
            rejected_peers,
            layer_overlaps,
            layer_gaps: gaps,
        };
    }

    let embed_mb = model.embed_bytes.div_ceil(1024 * 1024);
    let head_mb = model.head_bytes.div_ceil(1024 * 1024);
    let n_active = active_auto.len();
    let weights: Vec<u64> = active_auto
        .iter()
        .enumerate()
        .map(|(idx, p)| {
            let mut w = if is_cuda_worker(&p.hardware) {
                let vram =
                    u64::from(p.hardware.vram_usable_mb).saturating_sub(options.gpu_headroom_mb);
                if fast_gpu_fits {
                    vram
                } else {
                    vram.saturating_mul(4)
                        .saturating_add(u64::from(p.hardware.ram_usable_mb))
                }
            } else {
                u64::from(p.hardware.ram_usable_mb / 2)
                    .saturating_add(u64::from(p.hardware.cpu_cores) * 16)
            };
            if idx == 0 && gaps.first().is_some_and(|g| g.start == 0) {
                w = w.saturating_sub(embed_mb);
            }
            if idx + 1 == n_active && gaps.last().is_some_and(|g| g.end == total_layers) {
                w = w.saturating_sub(head_mb);
            }
            w.max(1)
        })
        .collect();

    let mut assigned_auto_ranges: Vec<LayerRange> = Vec::new();
    let mut worker_cursor = 0usize;
    let total_gap_layers: usize = gaps.iter().map(|g| usize::from(g.end - g.start)).sum();

    for (g_idx, gap) in gaps.iter().enumerate() {
        let gap_len = usize::from(gap.end - gap.start);
        let workers_left = active_auto.len().saturating_sub(worker_cursor);
        if workers_left == 0 {
            break;
        }
        let share = if g_idx + 1 == gaps.len() {
            workers_left
        } else {
            ((gap_len * active_auto.len()) / total_gap_layers.max(1))
                .max(1)
                .min(workers_left)
        };
        let sub_weights = &weights[worker_cursor..worker_cursor + share];
        let parts = partition_gap_proportionally(*gap, sub_weights);
        for (local_i, range) in parts {
            let peer = active_auto[worker_cursor + local_i];
            match evaluate_peer_spillover(model, peer, range, options) {
                Ok((policy, offload_mb)) => {
                    assigned_auto_ranges.push(range);
                    assignments_by_id.insert(
                        peer.peer_id.clone(),
                        PeerLayerAssignment {
                            peer_id: peer.peer_id.clone(),
                            mode: AssignmentMode::Auto,
                            range: Some(range),
                            recommended_spillover: policy,
                            recommended_ram_offload_mb: offload_mb,
                            standby_reason: None,
                        },
                    );
                }
                Err(err) => {
                    rejected_peers.push((peer.peer_id.clone(), err.clone()));
                    assignments_by_id.insert(
                        peer.peer_id.clone(),
                        PeerLayerAssignment {
                            peer_id: peer.peer_id.clone(),
                            mode: AssignmentMode::Standby,
                            range: None,
                            recommended_spillover: peer
                                .hardware
                                .spillover_override
                                .unwrap_or(SpilloverPolicy::GpuPreferred),
                            recommended_ram_offload_mb: 0,
                            standby_reason: Some(err),
                        },
                    );
                }
            }
        }
        worker_cursor += share;
    }

    for peer in active_auto.iter().skip(worker_cursor) {
        assignments_by_id
            .entry(peer.peer_id.clone())
            .or_insert_with(|| PeerLayerAssignment {
                peer_id: peer.peer_id.clone(),
                mode: AssignmentMode::Standby,
                range: None,
                recommended_spillover: SpilloverPolicy::GpuPreferred,
                recommended_ram_offload_mb: 0,
                standby_reason: Some("no remaining uncovered layers".into()),
            });
    }

    let mut all_covered = manual_ranges;
    all_covered.extend(assigned_auto_ranges);
    let layer_gaps = compute_uncovered_gaps(total_layers, &all_covered);
    let planner_state = if !layer_overlaps.is_empty() && !options.allow_layer_overlap {
        PlannerState::Conflict
    } else if layer_gaps.is_empty() && rejected_peers.is_empty() {
        PlannerState::Converged
    } else {
        PlannerState::Degraded
    };

    ClusterPlan {
        planner_state,
        assignments: peers
            .iter()
            .filter_map(|p| assignments_by_id.get(&p.peer_id).cloned())
            .collect(),
        rejected_peers,
        layer_overlaps,
        layer_gaps,
    }
}

#[cfg(test)]
#[path = "cluster_planner_tests.rs"]
mod tests;
