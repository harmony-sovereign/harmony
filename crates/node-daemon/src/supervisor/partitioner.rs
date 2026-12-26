//! Pure VRAM-weighted layer partitioner with configurable WDDM/OS headroom.

use super::gpu_discovery::DiscoveredGpu;
use anyhow::{bail, Result};
use protocol::LayerRange;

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
    let weights: Vec<u32> = eligible
        .iter()
        .enumerate()
        .map(|(idx, (_, usable))| {
            if idx == 0 && range.start == 0 {
                usable.saturating_sub(input.stage0_overhead_mb).max(1)
            } else {
                *usable
            }
        })
        .collect();
    let total_weight: u64 = weights.iter().map(|&w| u64::from(w)).sum();
    if total_weight == 0 {
        bail!(
            "cannot partition explicit --layers {}..{}: total usable VRAM across GPUs is 0 MB",
            range.start,
            range.end
        );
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
    if total_capacity < u32::from(total_layers) {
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

    let mut counts = vec![0u16; eligible.len()];
    let mut remainders = vec![0u64; eligible.len()];
    for (i, &weight) in weights.iter().enumerate() {
        let num = u64::from(total_layers) * u64::from(weight);
        let base = u16::try_from(num / total_weight).unwrap_or(u16::MAX);
        counts[i] = base.min(caps[i]);
        remainders[i] = num % total_weight;
    }

    let assigned_sum: u16 = counts.iter().copied().sum();
    let mut leftover = total_layers.saturating_sub(assigned_sum);
    if leftover > 0 {
        let mut order: Vec<usize> = (0..eligible.len()).collect();
        order.sort_by(|&a, &b| {
            remainders[b]
                .cmp(&remainders[a])
                .then_with(|| weights[b].cmp(&weights[a]))
                .then_with(|| a.cmp(&b))
        });
        while leftover > 0 {
            let mut progressed = false;
            for &idx in &order {
                if leftover == 0 {
                    break;
                }
                if counts[idx] < caps[idx] {
                    counts[idx] += 1;
                    leftover -= 1;
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
    }

    let mut cursor = range.start;
    let mut out = Vec::new();
    for (i, (gpu, usable_vram_mb)) in eligible.into_iter().enumerate() {
        let len = counts[i];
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
