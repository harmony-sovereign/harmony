//! Hardware-aware contiguous layer-slice gap allocator for joining workers.

use protocol::{ComputeClass, ExecutionMode, LayerRange, PeerCapability, SpilloverPolicy};
use std::net::{IpAddr, SocketAddr};

/// Maximum trailing uncovered layers automatically absorbed past `max_slice_layers`
/// when the joining node's pledged memory budget covers `[start..total_layers)`.
const AUTO_TAIL_ABSORB_MAX_LAYERS: u16 = 6;

/// Input parameters for hardware-aware contiguous layer placement.
#[derive(Debug, Clone)]
pub struct PlacementRequest<'a> {
    pub total_layers: u16,
    pub layer_mem_mb: u32,
    pub max_slice_layers: u16,
    pub max_slice_explicit: bool,
    pub pledged_ram_mb: u32,
    pub pledged_vram_mb: u32,
    pub kv_headroom_mb: u32,
    pub claimant_host_ip: Option<IpAddr>,
    pub spillover_policy: SpilloverPolicy,
    pub force_stages: Option<u16>,
    pub existing_peers: &'a [PeerCapability],
}

/// Outcome of a hardware-aware layer placement calculation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementDecision {
    pub range: Option<LayerRange>,
    pub is_standby_fallback: bool,
    pub reason: String,
}

/// Trait for hardware-aware contiguous layer-slice placement planners.
pub trait LayerPlacementPlanner {
    /// Compute the optimal contiguous layer slice for a joining worker.
    fn plan_slice(&self, req: &PlacementRequest<'_>) -> PlacementDecision;
}

/// Default hardware-aware planner enforcing GPU-preferred tiering, dynamic
/// slice caps, and host-adjacent contiguous tie-breaking.
#[derive(Debug, Clone, Copy, Default)]
pub struct HardwareAwarePlanner;

impl LayerPlacementPlanner for HardwareAwarePlanner {
    fn plan_slice(&self, req: &PlacementRequest<'_>) -> PlacementDecision {
        if req.total_layers == 0 || req.layer_mem_mb == 0 {
            return PlacementDecision {
                range: None,
                is_standby_fallback: false,
                reason: "model total_layers or layer_mem_mb is not configured".into(),
            };
        }

        let claimant_class = if req.pledged_vram_mb > 0 {
            ComputeClass::Gpu
        } else {
            ComputeClass::Cpu
        };

        if claimant_class == ComputeClass::Cpu && req.spillover_policy == SpilloverPolicy::GpuOnly {
            return PlacementDecision {
                range: None,
                is_standby_fallback: false,
                reason: "CPU-only worker rejected under gpu-only spillover policy".into(),
            };
        }

        let usable_budget_mb = match claimant_class {
            ComputeClass::Gpu => req.pledged_vram_mb.saturating_sub(req.kv_headroom_mb),
            ComputeClass::Cpu => req.pledged_ram_mb,
        };
        let fit_by_budget = u16::try_from(usable_budget_mb / req.layer_mem_mb).unwrap_or(u16::MAX);
        if fit_by_budget == 0 {
            return PlacementDecision {
                range: None,
                is_standby_fallback: false,
                reason: format!(
                    "no uncovered slice fits {} MB ({} MB per layer)",
                    usable_budget_mb, req.layer_mem_mb
                ),
            };
        }

        let effective_max_slice = if let Some(stages) = req.force_stages.filter(|&n| n >= 1) {
            req.total_layers.div_ceil(stages).max(1)
        } else if !req.max_slice_explicit && claimant_class == ComputeClass::Gpu {
            req.total_layers.max(1)
        } else {
            req.max_slice_layers.max(1)
        };
        let fit = fit_by_budget.min(req.total_layers).min(effective_max_slice);

        let all_rep = count_replication(req.total_layers, req.existing_peers, false);
        let gpu_rep = count_replication(req.total_layers, req.existing_peers, true);
        let gpu_covers_all = gpu_rep.iter().all(|&c| c > 0);

        let (target_rep_slice, is_standby_fallback, reason) = match req.spillover_policy {
            SpilloverPolicy::GpuPreferred => match claimant_class {
                ComputeClass::Gpu => {
                    if !gpu_covers_all {
                        (&gpu_rep, false, String::new())
                    } else {
                        (&all_rep, false, String::new())
                    }
                }
                ComputeClass::Cpu => {
                    if gpu_covers_all {
                        (
                            &all_rep,
                            true,
                            "standby fallback replica (GPU hot path complete)".to_string(),
                        )
                    } else {
                        (&all_rep, false, String::new())
                    }
                }
            },
            SpilloverPolicy::GpuOnly => (&gpu_rep, false, String::new()),
            SpilloverPolicy::AllowCpuHotPath => (&all_rep, false, String::new()),
        };

        let range = select_best_run(
            req.total_layers,
            fit,
            fit_by_budget,
            req.force_stages.is_none(),
            target_rep_slice,
            req.claimant_host_ip,
            req.existing_peers,
        );

        PlacementDecision {
            range,
            is_standby_fallback,
            reason,
        }
    }
}

fn count_replication(total_layers: u16, peers: &[PeerCapability], gpu_only: bool) -> Vec<u32> {
    let mut replication = vec![0u32; total_layers as usize];
    for capability in peers {
        if capability.execution_mode != ExecutionMode::TensorSlice {
            continue;
        }
        if gpu_only && capability.compute_class() != ComputeClass::Gpu {
            continue;
        }
        let range = capability.layer_range;
        if !range.is_valid() || range.start >= total_layers {
            continue;
        }
        let end = range.end.min(total_layers);
        for idx in range.start..end {
            replication[idx as usize] = replication[idx as usize].saturating_add(1);
        }
    }
    replication
}

fn extract_host_ip(listen_addr: &str) -> Option<IpAddr> {
    if let Ok(sa) = listen_addr.parse::<SocketAddr>() {
        return Some(sa.ip());
    }
    listen_addr.split(':').next()?.parse::<IpAddr>().ok()
}

fn select_best_run(
    total_layers: u16,
    fit: u16,
    fit_by_budget: u16,
    allow_tail_absorb: bool,
    replication: &[u32],
    claimant_host_ip: Option<IpAddr>,
    existing_peers: &[PeerCapability],
) -> Option<LayerRange> {
    let min_replication = *replication.iter().min()?;
    let mut best: Option<(bool, u16, std::cmp::Reverse<u16>, u16)> = None;

    let mut start = 0usize;
    while start < replication.len() {
        if replication[start] != min_replication {
            start += 1;
            continue;
        }
        let mut end = start;
        while end < replication.len() && replication[end] == min_replication {
            end += 1;
        }
        let run_len = (end - start) as u16;
        let mut candidate_len = run_len.min(fit);
        if allow_tail_absorb
            && min_replication == 0
            && end == total_layers as usize
            && run_len > candidate_len
        {
            let tail_remaining = run_len - candidate_len;
            if tail_remaining <= AUTO_TAIL_ABSORB_MAX_LAYERS && fit_by_budget >= run_len {
                candidate_len = run_len;
            }
        }

        let start_u16 = start as u16;
        let end_u16 = end as u16;
        let touches_before = claimant_host_ip.is_some_and(|ip| {
            existing_peers.iter().any(|p| {
                p.execution_mode == ExecutionMode::TensorSlice
                    && p.layer_range.is_valid()
                    && p.layer_range.end == start_u16
                    && extract_host_ip(&p.listen_addr) == Some(ip)
            })
        });
        let touches_after = claimant_host_ip.is_some_and(|ip| {
            existing_peers.iter().any(|p| {
                p.execution_mode == ExecutionMode::TensorSlice
                    && p.layer_range.is_valid()
                    && p.layer_range.start == end_u16
                    && extract_host_ip(&p.listen_addr) == Some(ip)
            })
        });

        let candidate_start = if !touches_before && touches_after {
            end_u16.saturating_sub(candidate_len)
        } else {
            start_u16
        };
        let adjacent = touches_before || touches_after;
        let score = (
            adjacent,
            candidate_len,
            std::cmp::Reverse(candidate_start),
            candidate_start,
        );
        if best.is_none_or(|b| (score.0, score.1, score.2) > (b.0, b.1, b.2)) {
            best = Some(score);
        }
        start = end;
    }

    let (_, best_len, _, best_start) = best?;
    LayerRange::new(best_start, best_start.saturating_add(best_len)).ok()
}

/// Recommend a contiguous tensor slice covering the longest lowest-replication
/// run that fits `available_budget_mb` and `max_slice_layers`. Uncovered gaps
/// (`replication == 0`) are always prioritized before adding standby redundancy.
pub(super) fn recommend_from_capabilities<'a>(
    total_layers: u16,
    layer_mb: u32,
    max_slice_layers: u16,
    available_budget_mb: u32,
    capabilities: impl Iterator<Item = &'a PeerCapability>,
) -> Option<LayerRange> {
    let existing_peers: Vec<PeerCapability> = capabilities.cloned().collect();
    HardwareAwarePlanner
        .plan_slice(&PlacementRequest {
            total_layers,
            layer_mem_mb: layer_mb,
            max_slice_layers,
            max_slice_explicit: true,
            pledged_ram_mb: available_budget_mb,
            pledged_vram_mb: 0,
            kv_headroom_mb: 0,
            claimant_host_ip: None,
            spillover_policy: SpilloverPolicy::AllowCpuHotPath,
            force_stages: None,
            existing_peers: &existing_peers,
        })
        .range
}
