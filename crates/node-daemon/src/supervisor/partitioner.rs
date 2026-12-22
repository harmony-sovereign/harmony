//! Pure VRAM-weighted layer partitioner with configurable WDDM/OS headroom.

use super::gpu_discovery::DiscoveredGpu;
use protocol::LayerRange;

#[derive(Debug, Clone)]
pub struct MultiGpuPartitionInput {
    pub gpus: Vec<DiscoveredGpu>,
    pub headroom_mb: u32,
    pub requested_range: Option<LayerRange>,
    pub layer_mem_mb: Option<u32>,
    pub max_slice_layers: Option<u16>,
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

pub fn plan_multi_gpu_slices(input: &MultiGpuPartitionInput) -> Vec<GpuWorkerAssignment> {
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
        return Vec::new();
    }

    let Some(range) = input.requested_range.filter(|r| r.end > r.start) else {
        return eligible
            .into_iter()
            .map(|(gpu, usable_vram_mb)| GpuWorkerAssignment {
                gpu,
                usable_vram_mb,
                vram_pledge_gb: f64::from(usable_vram_mb) / 1024.0,
                assigned_layers: None,
                sequential_stagger: true,
            })
            .collect();
    };

    let total_layers = range.end - range.start;
    let total_weight: u64 = eligible.iter().map(|(_, u)| u64::from(*u)).sum();
    if total_weight == 0 {
        return Vec::new();
    }

    let caps: Vec<u16> = eligible
        .iter()
        .map(|(_, usable)| {
            let mut cap = input.max_slice_layers.unwrap_or(u16::MAX);
            if let Some(mem_per_layer) = input.layer_mem_mb.filter(|&m| m > 0) {
                let fit = u16::try_from(*usable / mem_per_layer).unwrap_or(u16::MAX);
                cap = cap.min(fit);
            }
            cap
        })
        .collect();

    let mut counts = vec![0u16; eligible.len()];
    let mut remainders = vec![0u64; eligible.len()];
    for (i, (_, usable)) in eligible.iter().enumerate() {
        let num = u64::from(total_layers) * u64::from(*usable);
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
                .then_with(|| eligible[b].1.cmp(&eligible[a].1))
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
    out
}
