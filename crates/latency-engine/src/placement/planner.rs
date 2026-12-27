//! Halda-inspired N-device heterogeneous placement solver (`M4`).

use super::profile::{DeviceProfile, DeviceTier, ModelLayerFootprint, SanitizedDeviceProfile};
use crate::link_quality::{link_penalty_ms, LinkQualityEstimator, LinkStabilityState};
use protocol::{LayerRange, SpilloverPolicy};
use std::collections::{BTreeMap, HashMap};
use thiserror::Error;

/// Typed errors returned by [`HaldaPlacementPlanner`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PlacementError {
    #[error("cannot plan placement on an empty cluster")]
    EmptyCluster,
    #[error("model total_layers must be greater than 0")]
    ZeroLayers,
    #[error("no authenticated, healthy, non-zero-capacity devices available")]
    NoEligibleDevices,
    #[error("gpu-only policy rejected spillover: GPU tier capacity is insufficient")]
    GpuOnlySpilloverRejected,
    #[error("insufficient cluster capacity: required {required_bytes} bytes, available {available_bytes} bytes")]
    InsufficientClusterCapacity {
        required_bytes: u64,
        available_bytes: u64,
    },
    #[error("checked arithmetic overflow while computing layer byte budgets")]
    ArithmeticOverflow,
    #[error("placement plan invariant violated: {0}")]
    PlanInvariantViolation(String),
}

/// Configuration knobs for [`HaldaPlacementPlanner`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlacementConfig {
    pub spillover_policy: SpilloverPolicy,
    /// Extra latency penalty (ms) per cross-host stage handoff.
    pub cross_host_handoff_ms: f64,
    /// Extra latency penalty (ms) per relayed hop.
    pub relayed_hop_penalty_ms: f64,
    /// Per-layer penalty (ms) when executing from host/unified RAM spillover.
    pub ram_spillover_penalty_ms: f64,
    /// Per-layer penalty (ms) when executing on a CPU-only worker.
    pub cpu_only_penalty_ms: f64,
    /// Penalty (ms) applied when [`LinkQualityEstimator`] marks a peer `Degraded`.
    pub link_degraded_penalty_ms: f64,
    /// When `true` (default), prune slower/weaker devices once the fastest subset
    /// covers `[0, total_layers)`. Set `false` for same-host multi-GPU partitioning
    /// where all fast local GPUs should participate proportionally.
    pub prefer_minimal_subset: bool,
}

impl Default for PlacementConfig {
    fn default() -> Self {
        Self {
            spillover_policy: SpilloverPolicy::GpuPreferred,
            cross_host_handoff_ms: 6.0,
            relayed_hop_penalty_ms: 25.0,
            ram_spillover_penalty_ms: 12.0,
            cpu_only_penalty_ms: 20.0,
            link_degraded_penalty_ms: 30.0,
            prefer_minimal_subset: true,
        }
    }
}

/// Single contiguous stage assignment produced by [`HaldaPlacementPlanner`].
#[derive(Debug, Clone, PartialEq)]
pub struct StageAssignment {
    pub peer_id: String,
    pub host_id: String,
    pub tier: DeviceTier,
    pub layer_range: LayerRange,
    pub estimated_layer_ms: f64,
    pub link_cost_ms: f64,
    pub allocated_bytes: u64,
    pub uses_ram_spillover: bool,
}

/// Verified N-device placement plan covering `[0, total_layers)`.
#[derive(Debug, Clone, PartialEq)]
pub struct PlacementPlan {
    pub stages: Vec<StageAssignment>,
    /// Authenticated/healthy devices that were pruned (received `0` layers).
    pub pruned_peers: Vec<String>,
    pub estimated_step_latency_ms: f64,
    pub cross_host_hops: usize,
    pub used_spillover: bool,
}

#[derive(Debug, Clone)]
struct ScoredDevice {
    profile: SanitizedDeviceProfile,
    effective_usable_bytes: u64,
    max_fit_layers: u16,
    layer_latency_ms: f64,
    link_cost_ms: f64,
    speed_weight: f64,
}

/// Halda-inspired N-device placement solver with weak-node pruning and contiguous layer pinning.
#[derive(Debug, Clone, Copy, Default)]
pub struct HaldaPlacementPlanner;

impl HaldaPlacementPlanner {
    /// Compute a verified, contiguous, weak-node-pruned placement plan across `N >= 1` devices.
    pub fn plan(
        &self,
        devices: &[DeviceProfile],
        model: &ModelLayerFootprint,
        config: &PlacementConfig,
        link_estimator: Option<&LinkQualityEstimator>,
    ) -> Result<PlacementPlan, PlacementError> {
        if model.total_layers == 0 {
            return Err(PlacementError::ZeroLayers);
        }
        if devices.is_empty() {
            return Err(PlacementError::EmptyCluster);
        }

        let avg_layer_bytes = model.average_layer_bytes()?;
        let mut layer_costs = Vec::with_capacity(usize::from(model.total_layers));
        for idx in 0..model.total_layers {
            layer_costs.push(model.layer_total_bytes(idx)?);
        }

        let mut sanitized: Vec<SanitizedDeviceProfile> =
            devices.iter().filter_map(DeviceProfile::sanitize).collect();
        if sanitized.is_empty() {
            return Err(PlacementError::NoEligibleDevices);
        }
        sanitized.sort_by(|a, b| a.tier.cmp(&b.tier).then_with(|| a.peer_id.cmp(&b.peer_id)));

        let mut pool_remaining: HashMap<String, u64> = HashMap::new();
        let mut scored = Vec::with_capacity(sanitized.len());

        for dev in sanitized {
            let raw_usable = dev.usable_bytes();
            let effective_usable = if let Some(pool_id) = &dev.shared_memory_pool_id {
                let rem = pool_remaining.entry(pool_id.clone()).or_insert(raw_usable);
                let alloc = (*rem).min(raw_usable);
                *rem = rem.saturating_sub(alloc);
                alloc
            } else {
                raw_usable
            };
            if effective_usable == 0 {
                continue;
            }

            let max_fit_by_bytes = max_layers_fitting(&layer_costs, effective_usable);
            let max_fit = dev
                .max_layers_cap
                .map_or(max_fit_by_bytes, |cap| max_fit_by_bytes.min(cap))
                .min(model.total_layers);
            if max_fit == 0 {
                continue;
            }

            let (layer_latency_ms, link_cost_ms) =
                score_device(&dev, avg_layer_bytes, config, link_estimator);
            let total_per_layer = (layer_latency_ms
                + (link_cost_ms / f64::from(model.total_layers.max(1))))
            .max(1e-4);
            let speed_weight = 1.0 / total_per_layer;

            scored.push(ScoredDevice {
                profile: dev,
                effective_usable_bytes: effective_usable,
                max_fit_layers: max_fit,
                layer_latency_ms,
                link_cost_ms,
                speed_weight,
            });
        }

        if scored.is_empty() {
            let required = model.slice_total_bytes(0, model.total_layers)?;
            return Err(PlacementError::InsufficientClusterCapacity {
                required_bytes: required,
                available_bytes: 0,
            });
        }

        let (mut gpu_tier, mut spillover_tier): (Vec<ScoredDevice>, Vec<ScoredDevice>) = scored
            .into_iter()
            .partition(|d| d.profile.tier == DeviceTier::GpuVram);

        let cmp_speed = |a: &ScoredDevice, b: &ScoredDevice| {
            b.speed_weight
                .total_cmp(&a.speed_weight)
                .then_with(|| a.profile.peer_id.cmp(&b.profile.peer_id))
        };
        gpu_tier.sort_by(cmp_speed);
        spillover_tier.sort_by(cmp_speed);

        let gpu_capacity: u32 = gpu_tier.iter().map(|d| u32::from(d.max_fit_layers)).sum();
        let total_needed = u32::from(model.total_layers);

        let mut active = Vec::new();
        let mut pruned_peers = Vec::new();

        match config.spillover_policy {
            SpilloverPolicy::GpuOnly => {
                if gpu_tier.is_empty() || gpu_capacity < total_needed {
                    return Err(PlacementError::GpuOnlySpilloverRejected);
                }
                if config.prefer_minimal_subset {
                    select_minimal_subset(
                        &gpu_tier,
                        model.total_layers,
                        &mut active,
                        &mut pruned_peers,
                    );
                } else {
                    active.extend(gpu_tier);
                }
                for d in spillover_tier {
                    pruned_peers.push(d.profile.peer_id);
                }
            }
            SpilloverPolicy::GpuPreferred => {
                if gpu_capacity >= total_needed {
                    if config.prefer_minimal_subset {
                        select_minimal_subset(
                            &gpu_tier,
                            model.total_layers,
                            &mut active,
                            &mut pruned_peers,
                        );
                    } else {
                        active.extend(gpu_tier);
                    }
                    for d in spillover_tier {
                        pruned_peers.push(d.profile.peer_id);
                    }
                } else {
                    let mut combined = gpu_tier;
                    combined.extend(spillover_tier);
                    let total_cap: u32 = combined.iter().map(|d| u32::from(d.max_fit_layers)).sum();
                    if total_cap < total_needed {
                        let required = model.slice_total_bytes(0, model.total_layers)?;
                        let avail: u64 = combined
                            .iter()
                            .try_fold(0u64, |acc, d| acc.checked_add(d.effective_usable_bytes))
                            .ok_or(PlacementError::ArithmeticOverflow)?;
                        return Err(PlacementError::InsufficientClusterCapacity {
                            required_bytes: required,
                            available_bytes: avail,
                        });
                    }
                    select_minimal_subset(
                        &combined,
                        model.total_layers,
                        &mut active,
                        &mut pruned_peers,
                    );
                }
            }
            SpilloverPolicy::AllowCpuHotPath => {
                let mut combined = gpu_tier;
                combined.extend(spillover_tier);
                combined.sort_by(cmp_speed);
                let total_cap: u32 = combined.iter().map(|d| u32::from(d.max_fit_layers)).sum();
                if total_cap < total_needed {
                    let required = model.slice_total_bytes(0, model.total_layers)?;
                    let avail: u64 = combined
                        .iter()
                        .try_fold(0u64, |acc, d| acc.checked_add(d.effective_usable_bytes))
                        .ok_or(PlacementError::ArithmeticOverflow)?;
                    return Err(PlacementError::InsufficientClusterCapacity {
                        required_bytes: required,
                        available_bytes: avail,
                    });
                }
                select_minimal_subset(
                    &combined,
                    model.total_layers,
                    &mut active,
                    &mut pruned_peers,
                );
            }
        }

        order_for_co_location(&mut active);
        let counts = allocate_proportional(&active, model)?;
        let plan = build_and_verify_plan(active, pruned_peers, &counts, model, config)?;
        Ok(plan)
    }
}

fn max_layers_fitting(layer_costs: &[u64], usable_bytes: u64) -> u16 {
    let mut sum = 0u64;
    let mut count = 0u16;
    for &cost in layer_costs {
        let Some(next) = sum.checked_add(cost) else {
            break;
        };
        if next > usable_bytes {
            break;
        }
        sum = next;
        count = count.saturating_add(1);
    }
    count
}

fn score_device(
    dev: &SanitizedDeviceProfile,
    avg_layer_bytes: u64,
    config: &PlacementConfig,
    link_estimator: Option<&LinkQualityEstimator>,
) -> (f64, f64) {
    let bytes_per_ms = dev.memory_bw_gbps * 1_000_000.0;
    let weight_read_ms = (avg_layer_bytes as f64) / bytes_per_ms;
    let compute_ms = match dev.tier {
        DeviceTier::GpuVram => 4.0 / dev.compute_tflops,
        DeviceTier::UnifiedOrHostRam => {
            (6.0 / dev.compute_tflops) + config.ram_spillover_penalty_ms
        }
        DeviceTier::CpuOnly => (10.0 / dev.compute_tflops) + config.cpu_only_penalty_ms,
    };

    let (rtt, jitter, loss, retx, estimator_degraded) = if dev.is_local_loopback {
        (dev.link_rtt_ms, 0.0, 0.0, 0.0, false)
    } else if let Some(snap) = link_estimator.and_then(|e| e.snapshot(&dev.peer_id)) {
        (
            snap.ewma_rtt_ms.max(dev.link_rtt_ms),
            snap.ewma_jitter_ms.max(dev.link_jitter_ms),
            snap.ewma_loss_rate.max(dev.link_loss_rate),
            dev.retransmit_rate,
            snap.stability == LinkStabilityState::Degraded,
        )
    } else {
        (
            dev.link_rtt_ms,
            dev.link_jitter_ms,
            dev.link_loss_rate,
            dev.retransmit_rate,
            false,
        )
    };

    let relay_penalty = if dev.is_local_loopback {
        0.0
    } else {
        f64::from(dev.relayed_hops) * config.relayed_hop_penalty_ms
    };
    let degraded_penalty = if estimator_degraded {
        config.link_degraded_penalty_ms
    } else {
        0.0
    };
    let link_cost_ms =
        rtt + 1.5 * jitter + link_penalty_ms(loss, retx, 0) + relay_penalty + degraded_penalty;
    (weight_read_ms + compute_ms, link_cost_ms)
}

fn select_minimal_subset(
    sorted_devices: &[ScoredDevice],
    total_layers: u16,
    active: &mut Vec<ScoredDevice>,
    pruned: &mut Vec<String>,
) {
    let mut covered: u32 = 0;
    let target = u32::from(total_layers);
    for dev in sorted_devices {
        if covered < target {
            covered = covered.saturating_add(u32::from(dev.max_fit_layers));
            active.push(dev.clone());
        } else {
            pruned.push(dev.profile.peer_id.clone());
        }
    }
    pruned.sort();
}

fn order_for_co_location(active: &mut Vec<ScoredDevice>) {
    let mut groups: BTreeMap<String, Vec<ScoredDevice>> = BTreeMap::new();
    for dev in active.drain(..) {
        groups
            .entry(dev.profile.host_id.clone())
            .or_default()
            .push(dev);
    }
    let mut host_groups: Vec<(String, f64, Vec<ScoredDevice>)> = groups
        .into_iter()
        .map(|(host_id, mut devs)| {
            devs.sort_by(|a, b| {
                b.speed_weight
                    .total_cmp(&a.speed_weight)
                    .then_with(|| a.profile.peer_id.cmp(&b.profile.peer_id))
            });
            let best_speed = devs.first().map_or(0.0, |d| d.speed_weight);
            (host_id, best_speed, devs)
        })
        .collect();
    host_groups.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (_, _, devs) in host_groups {
        active.extend(devs);
    }
}

fn allocate_proportional(
    active: &[ScoredDevice],
    model: &ModelLayerFootprint,
) -> Result<Vec<u16>, PlacementError> {
    let total_layers = model.total_layers;
    let total_weight: f64 = active.iter().map(|d| d.speed_weight).sum();
    if !total_weight.is_finite() || total_weight <= 0.0 {
        return Err(PlacementError::PlanInvariantViolation(
            "non-positive total speed weight across active devices".into(),
        ));
    }

    let mut counts = vec![0u16; active.len()];
    let mut remainders = vec![0.0f64; active.len()];
    for (i, dev) in active.iter().enumerate() {
        let exact = (f64::from(total_layers) * dev.speed_weight) / total_weight;
        let floor_val = (exact.floor() as u16).min(dev.max_fit_layers);
        counts[i] = floor_val;
        remainders[i] = exact - f64::from(floor_val);
    }

    let assigned: u16 = counts.iter().copied().sum();
    let mut leftover = total_layers.saturating_sub(assigned);
    if leftover > 0 {
        let mut order: Vec<usize> = (0..active.len()).collect();
        order.sort_by(|&a, &b| {
            remainders[b]
                .total_cmp(&remainders[a])
                .then_with(|| active[b].speed_weight.total_cmp(&active[a].speed_weight))
                .then_with(|| active[a].profile.peer_id.cmp(&active[b].profile.peer_id))
        });
        while leftover > 0 {
            let mut progressed = false;
            for &idx in &order {
                if leftover == 0 {
                    break;
                }
                if counts[idx] < active[idx].max_fit_layers {
                    counts[idx] = counts[idx].saturating_add(1);
                    leftover -= 1;
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
    }

    let final_sum: u16 = counts.iter().copied().sum();
    if final_sum != total_layers {
        return Err(PlacementError::PlanInvariantViolation(format!(
            "allocated {final_sum} layers != total_layers {total_layers}"
        )));
    }
    Ok(counts)
}

fn build_and_verify_plan(
    active: Vec<ScoredDevice>,
    mut pruned_peers: Vec<String>,
    counts: &[u16],
    model: &ModelLayerFootprint,
    config: &PlacementConfig,
) -> Result<PlacementPlan, PlacementError> {
    let mut stages = Vec::with_capacity(active.len());
    let mut cursor = 0u16;

    for (dev, &len) in active.into_iter().zip(counts.iter()) {
        if len == 0 {
            pruned_peers.push(dev.profile.peer_id);
            continue;
        }
        let end = cursor
            .checked_add(len)
            .ok_or(PlacementError::ArithmeticOverflow)?;
        let range = LayerRange::new(cursor, end)
            .map_err(|e| PlacementError::PlanInvariantViolation(e.to_string()))?;
        let allocated_bytes = model.slice_total_bytes(range.start, range.end)?;
        let uses_ram_spillover = dev.profile.tier != DeviceTier::GpuVram;
        stages.push(StageAssignment {
            peer_id: dev.profile.peer_id,
            host_id: dev.profile.host_id,
            tier: dev.profile.tier,
            layer_range: range,
            estimated_layer_ms: dev.layer_latency_ms,
            link_cost_ms: dev.link_cost_ms,
            allocated_bytes,
            uses_ram_spillover,
        });
        cursor = end;
    }

    if stages.is_empty() || cursor != model.total_layers {
        return Err(PlacementError::PlanInvariantViolation(format!(
            "stages failed to cover [0, {}) (cursor={cursor})",
            model.total_layers
        )));
    }
    for (idx, win) in stages.windows(2).enumerate() {
        if win[0].layer_range.end != win[1].layer_range.start {
            return Err(PlacementError::PlanInvariantViolation(format!(
                "non-contiguous gap/overlap at stage {idx}"
            )));
        }
    }

    pruned_peers.sort();
    let cross_host_hops = stages
        .windows(2)
        .filter(|w| w[0].host_id != w[1].host_id)
        .count();
    let used_spillover = stages.iter().any(|s| s.uses_ram_spillover);

    let compute_ms: f64 = stages
        .iter()
        .map(|s| s.estimated_layer_ms * f64::from(s.layer_range.layer_count()))
        .sum();
    let link_ms: f64 = stages.iter().map(|s| s.link_cost_ms).sum();
    let handoff_ms = (cross_host_hops as f64) * config.cross_host_handoff_ms;

    Ok(PlacementPlan {
        stages,
        pruned_peers,
        estimated_step_latency_ms: compute_ms + link_ms + handoff_ms,
        cross_host_hops,
        used_spillover,
    })
}
