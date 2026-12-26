//! Live slice-splitting planner for overloaded `TensorSlice` clusters.
//!
//! When `0..total_layers` is already 100% covered and a joining `--layers auto`
//! worker allows live rebalancing, [`plan_overload_slice_split`] identifies the
//! highest-load healthy `TensorSlice` worker with at least 2 layers and carves
//! its upper half `[mid..end)` for delegation.

use super::PeerInfo;
use protocol::{ComputeClass, ExecutionMode, LayerRange, PeerId, SpilloverPolicy};

/// Result of planning an overload-driven live slice split on an active donor worker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedSliceSplit {
    /// Peer ID of the overloaded worker giving up its upper half.
    pub donor_peer_id: PeerId,
    /// Narrowed contiguous range `[start..mid)` retained by the donor.
    pub retained_range: LayerRange,
    /// Upper contiguous range `[mid..end)` assigned to the joining worker.
    pub delegated_range: LayerRange,
}

/// When `0..total_layers` has zero uncovered layers and `allow_rebalance_split == true`,
/// pick the highest-load healthy `TensorSlice` worker with `layer_count() >= 2` and split
/// its upper half `[mid..end)` (`<= affordable_layers`) for the joining worker.
pub fn plan_overload_slice_split(
    total_layers: u16,
    layer_mem_mb: u32,
    pledged_mb: u32,
    entries: &[PeerInfo],
) -> Option<PlannedSliceSplit> {
    plan_overload_slice_split_with_policy(
        total_layers,
        layer_mem_mb,
        pledged_mb,
        0,
        SpilloverPolicy::AllowCpuHotPath,
        entries,
    )
}

/// Hardware-aware overload slice split respecting [`SpilloverPolicy`].
///
/// Under [`SpilloverPolicy::GpuPreferred`], a joining CPU-only worker never splits
/// active GPU donors once GPUs already cover `0..total_layers`, and a joining GPU
/// worker skips overload splitting while GPU-uncovered layers still exist.
pub fn plan_overload_slice_split_with_policy(
    total_layers: u16,
    layer_mem_mb: u32,
    pledged_ram_mb: u32,
    pledged_vram_mb: u32,
    spillover_policy: SpilloverPolicy,
    entries: &[PeerInfo],
) -> Option<PlannedSliceSplit> {
    if total_layers == 0 || layer_mem_mb == 0 {
        return None;
    }
    let claimant_class = if pledged_vram_mb > 0 {
        ComputeClass::Gpu
    } else {
        ComputeClass::Cpu
    };
    if claimant_class == ComputeClass::Cpu && spillover_policy == SpilloverPolicy::GpuOnly {
        return None;
    }
    let pledged_mb = if claimant_class == ComputeClass::Gpu {
        pledged_vram_mb
    } else {
        pledged_ram_mb
    };
    let affordable_layers = u16::try_from(pledged_mb / layer_mem_mb).unwrap_or(u16::MAX);
    if affordable_layers == 0 {
        return None;
    }

    let mut covered = vec![false; total_layers as usize];
    let mut gpu_covered = vec![false; total_layers as usize];
    for info in entries {
        if info.provisional || info.capability.execution_mode != ExecutionMode::TensorSlice {
            continue;
        }
        let range = info.capability.layer_range;
        if !range.is_valid() || range.start >= total_layers {
            continue;
        }
        let end = range.end.min(total_layers) as usize;
        for slot in covered.iter_mut().take(end).skip(range.start as usize) {
            *slot = true;
        }
        if info.capability.compute_class() == ComputeClass::Gpu {
            for slot in gpu_covered.iter_mut().take(end).skip(range.start as usize) {
                *slot = true;
            }
        }
    }
    let gpu_covers_all = gpu_covered.into_iter().all(|c| c);
    if spillover_policy == SpilloverPolicy::GpuPreferred {
        if claimant_class == ComputeClass::Cpu && gpu_covers_all {
            return None;
        }
        if claimant_class == ComputeClass::Gpu && !gpu_covers_all {
            return None;
        }
    }
    if !covered.into_iter().all(|c| c) {
        return None;
    }

    let donor = entries
        .iter()
        .filter(|info| {
            !info.provisional
                && info.capability.execution_mode == ExecutionMode::TensorSlice
                && info.capability.layer_range.is_valid()
                && info.capability.layer_range.end <= total_layers
                && info.capability.layer_range.layer_count() >= 2
        })
        .max_by(|a, b| {
            (
                a.load.queue_depth,
                a.load.active_sessions,
                a.capability.layer_range.layer_count(),
            )
                .cmp(&(
                    b.load.queue_depth,
                    b.load.active_sessions,
                    b.capability.layer_range.layer_count(),
                ))
                .then_with(|| b.capability.peer_id.cmp(&a.capability.peer_id))
        })?;

    let range = donor.capability.layer_range;
    let count = range.layer_count();
    let half = count / 2;
    let delegated_len = half.min(affordable_layers).max(1);
    let mid = range.end.checked_sub(delegated_len)?;
    let retained_range = LayerRange::new(range.start, mid).ok()?;
    let delegated_range = LayerRange::new(mid, range.end).ok()?;

    Some(PlannedSliceSplit {
        donor_peer_id: donor.capability.peer_id.clone(),
        retained_range,
        delegated_range,
    })
}
