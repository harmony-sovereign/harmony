//! Halda-backed multi-GPU VRAM-weighted layer partitioner with configurable WDDM/OS headroom.

use super::gpu_discovery::DiscoveredGpu;
use anyhow::{bail, Result};
use latency_engine::{
    DeviceProfile, DeviceTier, HaldaPlacementPlanner, ModelLayerFootprint, PlacementConfig,
    PlacementError,
};
use protocol::moe::MoeSplitMode;
use protocol::{LayerRange, SpilloverPolicy};
use std::collections::HashMap;

/// Input parameters for multi-GPU VRAM-weighted layer partitioning.
#[derive(Debug, Clone, Default)]
pub struct MultiGpuPartitionInput {
    pub gpus: Vec<DiscoveredGpu>,
    pub headroom_mb: u32,
    pub requested_range: Option<LayerRange>,
    pub layer_mem_mb: Option<u32>,
    pub max_slice_layers: Option<u16>,
    /// Total layers inferred from `--total-layers` or model `config.json`, used
    /// when `requested_range` is `None` (`--layers auto`).
    pub inferred_total_layers: Option<u16>,
    /// Extra Stage-0 VRAM overhead (e.g. `embed_tokens` + `lm_head`) deducted
    /// from GPU 0's effective weight when partitioning from layer `0`.
    pub stage0_overhead_mb: u32,
    /// When true and `inferred_total_layers` fits within aggregate GPU VRAM,
    /// partition `[0, total_layers)` deterministically across local GPUs.
    pub standalone_or_full_model_fit: bool,
    /// MoE split policy (`Auto`/`RoleAware` pins hot trunks across all `N` GPUs first).
    pub moe_split_mode: MoeSplitMode,
    /// Optional per-layer always-active hot-trunk bytes (`RoleAware` MoE partitioning).
    pub hot_trunk_layer_bytes: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuWorkerAssignment {
    pub gpu: DiscoveredGpu,
    pub usable_vram_mb: u32,
    pub vram_pledge_gb: f64,
    pub assigned_layers: Option<LayerRange>,
    pub sequential_stagger: bool,
}

pub fn default_vram_headroom_mb() -> u32 {
    if cfg!(windows) {
        768
    } else {
        512
    }
}

pub fn plan_multi_gpu_slices(input: &MultiGpuPartitionInput) -> Result<Vec<GpuWorkerAssignment>> {
    plan_multi_gpu_slices_with_footprint(input, &[])
}

/// Partition `[start, end)` across `N` local GPUs using [`HaldaPlacementPlanner`] and
/// optional exact per-layer weight byte totals from `M1` [`compute_plane::ModelMemoryProfile`].
pub fn plan_multi_gpu_slices_with_footprint(
    input: &MultiGpuPartitionInput,
    exact_layer_weight_bytes: &[u64],
) -> Result<Vec<GpuWorkerAssignment>> {
    let eligible: Vec<(DiscoveredGpu, u32)> = input
        .gpus
        .iter()
        .filter_map(|gpu| {
            let usable = gpu.vram_free_mb.saturating_sub(input.headroom_mb);
            if usable == 0 {
                return None;
            }
            if let Some(mem_per_layer) = input.layer_mem_mb.filter(|&m| m > 0) {
                if usable < mem_per_layer {
                    return None;
                }
            }
            Some((gpu.clone(), usable))
        })
        .collect();

    if eligible.is_empty() {
        if let Some(range) = input.requested_range.filter(|r| r.end > r.start) {
            bail!(
                "cannot partition explicit --layers {}..{}: no eligible GPUs have sufficient usable VRAM after {} MB headroom",
                range.start,
                range.end,
                input.headroom_mb
            );
        }
        return Ok(Vec::new());
    }

    let explicit_range = input.requested_range.filter(|r| r.end > r.start);
    let auto_full_range = if explicit_range.is_none() && input.standalone_or_full_model_fit {
        input
            .inferred_total_layers
            .filter(|&t| t > 0)
            .map(|total| LayerRange {
                start: 0,
                end: total,
            })
    } else {
        None
    };

    let Some((range, is_explicit_range)) = explicit_range
        .map(|r| (r, true))
        .or_else(|| auto_full_range.map(|r| (r, false)))
    else {
        return Ok(eligible
            .into_iter()
            .map(|(gpu, usable_vram_mb)| GpuWorkerAssignment {
                gpu,
                usable_vram_mb,
                vram_pledge_gb: f64::from(usable_vram_mb) / 1024.0,
                assigned_layers: None,
                sequential_stagger: true,
            })
            .collect());
    };

    let total_layers = range.end - range.start;
    let mib: u64 = 1024 * 1024;
    let default_layer_bytes = u64::from(input.layer_mem_mb.unwrap_or(1).max(1)) * mib;
    let active_footprint =
        if input.moe_split_mode != MoeSplitMode::Layer && !input.hot_trunk_layer_bytes.is_empty() {
            &input.hot_trunk_layer_bytes[..]
        } else {
            exact_layer_weight_bytes
        };
    let slice_exact_weights: Vec<u64> = if !active_footprint.is_empty() {
        (range.start..range.end)
            .map(|idx| {
                active_footprint
                    .get(usize::from(idx))
                    .copied()
                    .unwrap_or(default_layer_bytes)
                    .max(mib)
            })
            .collect()
    } else {
        Vec::new()
    };

    let model = ModelLayerFootprint {
        total_layers,
        per_layer_weight_bytes: slice_exact_weights,
        default_layer_weight_bytes: default_layer_bytes,
        kv_bytes_per_token_per_layer: 0,
        target_kv_tokens: 0,
        stage0_overhead_bytes: if range.start == 0 {
            u64::from(input.stage0_overhead_mb) * mib
        } else {
            0
        },
        tail_overhead_bytes: 0,
    };

    let profiles: Vec<DeviceProfile> = eligible
        .iter()
        .enumerate()
        .map(|(idx, (_, usable))| {
            let effective_usable_mb = if idx == 0 && range.start == 0 {
                usable.saturating_sub(input.stage0_overhead_mb).max(1)
            } else {
                *usable
            };
            DeviceProfile {
                peer_id: format!("gpu-{idx}"),
                host_id: "local".to_string(),
                tier: DeviceTier::GpuVram,
                free_vram_bytes: u64::from(effective_usable_mb) * mib,
                kv_headroom_bytes: 0,
                memory_bw_gbps: (f64::from(effective_usable_mb) / 1000.0).max(0.5),
                compute_tflops: 1_000_000.0,
                is_local_loopback: true,
                max_layers_cap: input.max_slice_layers,
                ..Default::default()
            }
        })
        .collect();

    let cfg = PlacementConfig {
        spillover_policy: SpilloverPolicy::GpuOnly,
        prefer_minimal_subset: false,
        ..Default::default()
    };

    match HaldaPlacementPlanner.plan(&profiles, &model, &cfg, None) {
        Ok(plan) => {
            let count_by_peer: HashMap<String, u16> = plan
                .stages
                .into_iter()
                .map(|s| (s.peer_id, s.layer_range.layer_count()))
                .collect();
            let mut cursor = range.start;
            let mut out = Vec::new();
            for (idx, (gpu, usable_vram_mb)) in eligible.into_iter().enumerate() {
                let len = count_by_peer
                    .get(&format!("gpu-{idx}"))
                    .copied()
                    .unwrap_or(0);
                if len == 0 {
                    continue;
                }
                let slice = LayerRange {
                    start: cursor,
                    end: cursor + len,
                };
                cursor += len;
                out.push(GpuWorkerAssignment {
                    gpu,
                    usable_vram_mb,
                    vram_pledge_gb: f64::from(usable_vram_mb) / 1024.0,
                    assigned_layers: Some(slice),
                    sequential_stagger: false,
                });
            }
            Ok(out)
        }
        Err(
            PlacementError::GpuOnlySpilloverRejected
            | PlacementError::InsufficientClusterCapacity { .. },
        ) => {
            if !is_explicit_range {
                return Ok(eligible
                    .into_iter()
                    .map(|(gpu, usable_vram_mb)| GpuWorkerAssignment {
                        gpu,
                        usable_vram_mb,
                        vram_pledge_gb: f64::from(usable_vram_mb) / 1024.0,
                        assigned_layers: None,
                        sequential_stagger: true,
                    })
                    .collect());
            }
            let vram_caps: Vec<u16> = eligible
                .iter()
                .enumerate()
                .map(|(idx, (_, usable))| {
                    let effective_usable = if idx == 0 && range.start == 0 {
                        usable
                            .saturating_sub(input.stage0_overhead_mb)
                            .max(input.layer_mem_mb.unwrap_or(0))
                    } else {
                        *usable
                    };
                    if let Some(mem_per_layer) = input.layer_mem_mb.filter(|&m| m > 0) {
                        u16::try_from(effective_usable / mem_per_layer).unwrap_or(u16::MAX)
                    } else {
                        u16::MAX
                    }
                })
                .collect();
            let caps: Vec<u16> = vram_caps
                .iter()
                .map(|&vcap| vcap.min(input.max_slice_layers.unwrap_or(u16::MAX)))
                .collect();
            let total_capacity: u32 = caps.iter().map(|&c| u32::from(c)).sum();
            let total_vram_capacity: u32 = vram_caps.iter().map(|&c| u32::from(c)).sum();
            if let Some(max_slice) = input.max_slice_layers {
                if total_vram_capacity >= u32::from(total_layers) {
                    let min_needed = minimum_max_slice_layers(&vram_caps, total_layers);
                    bail!(
                        "explicit --layers {}..{} ({total_layers} layers) exceeds multi-GPU assignable capacity ({total_capacity} layers across {} GPUs); constrained by --max-slice-layers={max_slice}. Increase --max-slice-layers to at least {min_needed}.",
                        range.start,
                        range.end,
                        eligible.len()
                    );
                }
            }
            bail!(
                "explicit --layers {}..{} ({total_layers} layers) exceeds multi-GPU assignable capacity ({total_capacity} layers across {} GPUs) due to usable VRAM after {} MB headroom (layer_mem_mb={:?}).",
                range.start,
                range.end,
                eligible.len(),
                input.headroom_mb,
                input.layer_mem_mb
            );
        }
        Err(other) => bail!("multi-GPU placement failed: {other}"),
    }
}

fn minimum_max_slice_layers(vram_caps: &[u16], target_layers: u16) -> u16 {
    let mut lo = 1u16;
    let mut hi = target_layers;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let cap: u32 = vram_caps.iter().map(|&c| u32::from(c.min(mid))).sum();
        if cap >= u32::from(target_layers) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}
