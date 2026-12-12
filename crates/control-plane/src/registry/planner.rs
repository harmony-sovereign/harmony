//! Contiguous lowest-replication layer-slice gap allocator for joining workers.

use protocol::{ExecutionMode, LayerRange, PeerCapability};

/// Maximum trailing uncovered layers automatically absorbed past `max_slice_layers`
/// when the joining node's pledged memory budget covers `[start..total_layers)`.
const AUTO_TAIL_ABSORB_MAX_LAYERS: u16 = 6;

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
    if total_layers == 0 || layer_mb == 0 {
        return None;
    }

    let fit_by_budget = (available_budget_mb / layer_mb) as u16;
    if fit_by_budget == 0 {
        return None;
    }
    let max_slice = max_slice_layers.max(1);
    let fit = fit_by_budget.min(total_layers).min(max_slice);
    if fit == 0 {
        return None;
    }

    let mut replication = vec![0u32; total_layers as usize];
    for capability in capabilities {
        if capability.execution_mode != ExecutionMode::TensorSlice {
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

    let mut min_replication = u32::MAX;
    for &count in &replication {
        if count < min_replication {
            min_replication = count;
        }
    }
    if min_replication == u32::MAX {
        return None;
    }
    let target_replication = min_replication;

    let mut best_start = None;
    let mut best_len = 0u16;
    let mut start = 0usize;
    while start < replication.len() {
        if replication[start] != target_replication {
            start += 1;
            continue;
        }
        let mut end = start;
        while end < replication.len() && replication[end] == target_replication {
            end += 1;
        }
        let run_len = (end - start) as u16;
        let mut candidate_len = run_len.min(fit);
        if target_replication == 0 && end == total_layers as usize && run_len > candidate_len {
            let tail_remaining = run_len - candidate_len;
            if tail_remaining <= AUTO_TAIL_ABSORB_MAX_LAYERS && fit_by_budget >= run_len {
                candidate_len = run_len;
            }
        }
        if candidate_len > best_len {
            best_len = candidate_len;
            best_start = Some(start as u16);
        }
        start = end;
    }

    let start = best_start?;
    let end = start.saturating_add(best_len);
    LayerRange::new(start, end).ok()
}
