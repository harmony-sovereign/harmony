//! Role-aware VRAM/RAM partitioning for Hybrid MoE slices (`M7.1`).
//!
//! Pins 100% of hot trunks (`AttentionAndNorm + RouterGate + SharedExpert`) in GPU VRAM
//! first, then packs routed experts into remaining VRAM and spills cold routed experts to
//! host RAM while reserving a bounded expert DMA staging ring and KV cache budget.

use crate::loader::ModelMemoryProfile;
use crate::moe::MoeError;
use crate::offload::{
    compute_layer_offload_plan_with_ring_slots, LayerOffloadPlan, MAX_STAGING_RING_SLOTS,
};
use protocol::moe::MoeSplitMode;
use protocol::LayerRange;
use std::ops::Range;

/// Maximum per-layer hot-expert replica slots configurable via `--moe-expert-replicas`.
pub const MAX_EXPERT_REPLICA_SLOTS: u16 = 16;

/// Per-layer routed-expert split between GPU VRAM and host system RAM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerExpertSplit {
    /// Zero-based decoder layer index.
    pub layer_idx: u16,
    /// `true` when the always-active hot trunk is pinned in GPU VRAM.
    pub hot_trunk_on_gpu: bool,
    /// Range of routed expert indices `[0..k)` resident in GPU VRAM.
    pub gpu_resident_experts: Range<u16>,
    /// Range of routed expert indices `[k..num_experts)` resident in host RAM.
    pub cpu_ram_experts: Range<u16>,
    /// Total GPU VRAM bytes consumed by this layer (`hot_trunk + gpu_resident_experts`).
    pub vram_bytes: u64,
    /// Total host RAM bytes consumed by this layer (`cpu_ram_experts`, plus trunk if CPU-only).
    pub ram_bytes: u64,
}

/// Complete role-aware VRAM/RAM offload plan for a slice `[slice.start..slice.end)`.
#[derive(Debug, Clone, PartialEq)]
pub struct RoleAwareMoePlan {
    /// Contiguous decoder layer slice owned by this worker.
    pub slice: LayerRange,
    /// Resolved split mode (`Layer` for dense models or `--moe-split-mode layer`, `RoleAware` otherwise).
    pub effective_mode: MoeSplitMode,
    /// Baseline `M6` whole-layer offload plan (identical to `compute_layer_offload_plan_with_ring_slots`).
    pub fallback_layer_plan: LayerOffloadPlan,
    /// Per-layer hot-trunk + routed-expert split across `[slice.start..slice.end)`.
    pub per_layer_splits: Vec<LayerExpertSplit>,
    /// Total VRAM bytes pinned for always-active hot trunks across the slice.
    pub pinned_hot_trunk_vram_bytes: u64,
    /// Total VRAM bytes used by GPU-resident routed experts (and replica slots).
    pub resident_experts_vram_bytes: u64,
    /// Total host RAM bytes used by offloaded routed experts.
    pub offloaded_experts_ram_bytes: u64,
    /// VRAM bytes reserved for the expert DMA staging ring when RAM experts exist.
    pub expert_staging_ring_bytes: u64,
    /// Remaining VRAM budget allocated to the KV cache.
    pub kv_vram_budget_bytes: u64,
    /// Host RAM budget allocated for KV cache spill.
    pub kv_ram_spill_bytes: u64,
}

/// Compute a role-aware MoE VRAM/RAM plan for `slice`.
///
/// When `mode == MoeSplitMode::Layer`, or `mode == MoeSplitMode::Auto && !profile.is_moe()`,
/// this returns a zero-overhead plan mirroring `fallback_layer_plan`.
#[allow(clippy::too_many_arguments)]
pub fn compute_role_aware_moe_plan(
    profile: &ModelMemoryProfile,
    slice: LayerRange,
    mode: MoeSplitMode,
    usable_vram_bytes: u64,
    max_ram_offload_bytes: u64,
    max_context_tokens: usize,
    safety_margin_bytes: u64,
    ring_slots: usize,
    replica_slots_per_layer: u16,
) -> Result<RoleAwareMoePlan, MoeError> {
    if !(2..=MAX_STAGING_RING_SLOTS).contains(&ring_slots) {
        return Err(MoeError::Budget(format!(
            "staging ring requires 2..={MAX_STAGING_RING_SLOTS} slots (got {ring_slots})"
        )));
    }
    if replica_slots_per_layer > MAX_EXPERT_REPLICA_SLOTS {
        return Err(MoeError::Budget(format!(
            "replica_slots_per_layer ({replica_slots_per_layer}) exceeds MAX_EXPERT_REPLICA_SLOTS ({MAX_EXPERT_REPLICA_SLOTS})"
        )));
    }

    let effective_mode = match mode {
        MoeSplitMode::Layer => MoeSplitMode::Layer,
        MoeSplitMode::Auto if !profile.is_moe() => MoeSplitMode::Layer,
        MoeSplitMode::Auto | MoeSplitMode::RoleAware => MoeSplitMode::RoleAware,
    };

    if effective_mode == MoeSplitMode::Layer {
        let fallback_layer_plan = compute_layer_offload_plan_with_ring_slots(
            profile,
            slice,
            usable_vram_bytes,
            max_ram_offload_bytes,
            max_context_tokens,
            safety_margin_bytes,
            ring_slots,
        )
        .map_err(|e| MoeError::Budget(e.to_string()))?;
        return Ok(build_layer_mode_mirror(profile, slice, fallback_layer_plan));
    }

    let fallback_layer_plan = compute_layer_offload_plan_with_ring_slots(
        profile,
        slice,
        usable_vram_bytes,
        max_ram_offload_bytes,
        max_context_tokens,
        safety_margin_bytes,
        ring_slots,
    )
    .unwrap_or(LayerOffloadPlan {
        total_slice_layers: slice.layer_count(),
        gpu_resident_layers: slice.start..slice.start,
        ram_staged_layers: slice.start..slice.end,
        kv_vram_budget_bytes: 0,
        kv_ram_spill_bytes: 0,
        predicted_h2d_ms_per_step: 0.0,
    });

    compute_role_aware_internal(
        profile,
        slice,
        fallback_layer_plan,
        usable_vram_bytes,
        max_ram_offload_bytes,
        max_context_tokens,
        safety_margin_bytes,
        ring_slots,
        replica_slots_per_layer,
    )
}

fn build_layer_mode_mirror(
    profile: &ModelMemoryProfile,
    slice: LayerRange,
    fallback_layer_plan: LayerOffloadPlan,
) -> RoleAwareMoePlan {
    let mut per_layer_splits = Vec::with_capacity(usize::from(slice.layer_count()));
    let mut pinned_hot_trunk_vram_bytes = 0u64;
    let mut offloaded_ram_bytes = 0u64;

    for layer_idx in slice.start..slice.end {
        let on_gpu = fallback_layer_plan.gpu_resident_layers.contains(&layer_idx);
        let layer_bytes = profile
            .exact_layer_weight_bytes(layer_idx)
            .unwrap_or(profile.per_layer_weight_bytes);
        if on_gpu {
            pinned_hot_trunk_vram_bytes = pinned_hot_trunk_vram_bytes.saturating_add(layer_bytes);
        } else {
            offloaded_ram_bytes = offloaded_ram_bytes.saturating_add(layer_bytes);
        }
        per_layer_splits.push(LayerExpertSplit {
            layer_idx,
            hot_trunk_on_gpu: on_gpu,
            gpu_resident_experts: 0..0,
            cpu_ram_experts: 0..0,
            vram_bytes: if on_gpu { layer_bytes } else { 0 },
            ram_bytes: if on_gpu { 0 } else { layer_bytes },
        });
    }

    let kv_vram_budget_bytes = fallback_layer_plan.kv_vram_budget_bytes;
    let kv_ram_spill_bytes = fallback_layer_plan.kv_ram_spill_bytes;
    RoleAwareMoePlan {
        slice,
        effective_mode: MoeSplitMode::Layer,
        fallback_layer_plan,
        per_layer_splits,
        pinned_hot_trunk_vram_bytes,
        resident_experts_vram_bytes: 0,
        offloaded_experts_ram_bytes: offloaded_ram_bytes,
        expert_staging_ring_bytes: 0,
        kv_vram_budget_bytes,
        kv_ram_spill_bytes,
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_role_aware_internal(
    profile: &ModelMemoryProfile,
    slice: LayerRange,
    fallback_layer_plan: LayerOffloadPlan,
    usable_vram_bytes: u64,
    max_ram_offload_bytes: u64,
    max_context_tokens: usize,
    safety_margin_bytes: u64,
    ring_slots: usize,
    replica_slots_per_layer: u16,
) -> Result<RoleAwareMoePlan, MoeError> {
    if slice.end <= slice.start {
        return Err(MoeError::Budget(format!(
            "invalid empty layer range {}..{}",
            slice.start, slice.end
        )));
    }
    let total_slice_layers = slice.layer_count();
    let kv_tokens = u64::try_from(max_context_tokens)
        .map_err(|_| MoeError::Budget("max_context_tokens exceeds u64".to_string()))?;
    let kv_needed_bytes = u64::from(total_slice_layers)
        .checked_mul(kv_tokens)
        .and_then(|v| v.checked_mul(profile.kv_bytes_per_token_per_layer))
        .ok_or_else(|| MoeError::Budget("KV cache byte calculation overflow".to_string()))?;

    let mut total_hot_trunk_bytes = 0u64;
    let mut total_routed_bytes = 0u64;
    let mut max_single_expert_bytes = 0u64;
    for layer_idx in slice.start..slice.end {
        if let Some(geom) = profile.moe_layer(layer_idx) {
            total_hot_trunk_bytes = total_hot_trunk_bytes
                .checked_add(geom.hot_trunk_bytes)
                .ok_or_else(|| MoeError::Budget("hot trunk byte calculation overflow".into()))?;
            total_routed_bytes = total_routed_bytes
                .checked_add(geom.routed_experts_total_bytes)
                .ok_or_else(|| {
                    MoeError::Budget("routed expert byte calculation overflow".into())
                })?;
            max_single_expert_bytes = max_single_expert_bytes.max(geom.single_expert_bytes);
        } else {
            let layer_bytes = profile
                .exact_layer_weight_bytes(layer_idx)
                .unwrap_or(profile.per_layer_weight_bytes);
            total_hot_trunk_bytes = total_hot_trunk_bytes
                .checked_add(layer_bytes)
                .ok_or_else(|| MoeError::Budget("hot trunk byte calculation overflow".into()))?;
        }
    }

    if usable_vram_bytes == 0 {
        let total_weights = total_hot_trunk_bytes
            .checked_add(total_routed_bytes)
            .ok_or_else(|| MoeError::Budget("slice weight byte calculation overflow".into()))?;
        if max_ram_offload_bytes == 0 || total_weights > max_ram_offload_bytes {
            return Err(MoeError::Budget(format!(
                "role-aware CPU-only slice ({total_weights} bytes) exceeds max_ram_offload_bytes ({max_ram_offload_bytes} bytes)"
            )));
        }
        let mut per_layer_splits = Vec::with_capacity(usize::from(total_slice_layers));
        for layer_idx in slice.start..slice.end {
            let (trunk, routed, num_exp) = match profile.moe_layer(layer_idx) {
                Some(g) => (
                    g.hot_trunk_bytes,
                    g.routed_experts_total_bytes,
                    g.num_experts,
                ),
                None => (
                    profile
                        .exact_layer_weight_bytes(layer_idx)
                        .unwrap_or(profile.per_layer_weight_bytes),
                    0,
                    0,
                ),
            };
            per_layer_splits.push(LayerExpertSplit {
                layer_idx,
                hot_trunk_on_gpu: false,
                gpu_resident_experts: 0..0,
                cpu_ram_experts: 0..num_exp,
                vram_bytes: 0,
                ram_bytes: trunk.saturating_add(routed),
            });
        }
        let kv_ram_spill_bytes = kv_needed_bytes.min(max_ram_offload_bytes - total_weights);
        return Ok(RoleAwareMoePlan {
            slice,
            effective_mode: MoeSplitMode::RoleAware,
            fallback_layer_plan,
            per_layer_splits,
            pinned_hot_trunk_vram_bytes: 0,
            resident_experts_vram_bytes: 0,
            offloaded_experts_ram_bytes: total_weights,
            expert_staging_ring_bytes: 0,
            kv_vram_budget_bytes: 0,
            kv_ram_spill_bytes,
        });
    }

    let avail_vram = usable_vram_bytes.checked_sub(safety_margin_bytes).ok_or_else(|| {
        MoeError::Budget(format!(
            "usable_vram_bytes ({usable_vram_bytes}) is smaller than safety_margin_bytes ({safety_margin_bytes})"
        ))
    })?;

    if total_hot_trunk_bytes > avail_vram {
        return Err(MoeError::Budget(format!(
            "mandatory hot trunks ({total_hot_trunk_bytes} bytes) exceed available VRAM ({avail_vram} bytes)"
        )));
    }

    let vram_after_trunks = avail_vram - total_hot_trunk_bytes;
    let all_experts_fit_in_vram = total_routed_bytes <= vram_after_trunks;
    let expert_staging_ring_bytes = if all_experts_fit_in_vram || max_single_expert_bytes == 0 {
        0
    } else {
        (ring_slots as u64)
            .checked_mul(max_single_expert_bytes)
            .ok_or_else(|| MoeError::Budget("expert staging ring byte overflow".into()))?
    };

    if !all_experts_fit_in_vram && max_ram_offload_bytes == 0 {
        return Err(MoeError::Budget(format!(
            "routed experts ({total_routed_bytes} bytes) exceed remaining VRAM ({vram_after_trunks} bytes) and max_ram_offload_bytes is 0"
        )));
    }

    let mut remaining_vram = vram_after_trunks.saturating_sub(expert_staging_ring_bytes);
    let mut resident_experts_vram_bytes = 0u64;
    let mut offloaded_experts_ram_bytes = 0u64;
    let mut per_layer_splits = Vec::with_capacity(usize::from(total_slice_layers));

    let moe_layer_count = (slice.start..slice.end)
        .filter(|&idx| profile.moe_layer(idx).is_some_and(|g| g.is_moe_layer()))
        .count() as u64;
    let even_vram_per_moe_layer =
        if !all_experts_fit_in_vram && replica_slots_per_layer == 0 && moe_layer_count > 1 {
            Some(remaining_vram / moe_layer_count)
        } else {
            None
        };

    for layer_idx in slice.start..slice.end {
        let Some(geom) = profile.moe_layer(layer_idx).filter(|g| g.is_moe_layer()) else {
            let trunk_bytes = profile
                .moe_layer(layer_idx)
                .map(|g| g.hot_trunk_bytes)
                .unwrap_or_else(|| {
                    profile
                        .exact_layer_weight_bytes(layer_idx)
                        .unwrap_or(profile.per_layer_weight_bytes)
                });
            per_layer_splits.push(LayerExpertSplit {
                layer_idx,
                hot_trunk_on_gpu: true,
                gpu_resident_experts: 0..0,
                cpu_ram_experts: 0..0,
                vram_bytes: trunk_bytes,
                ram_bytes: 0,
            });
            continue;
        };

        let target_gpu_experts = if all_experts_fit_in_vram || geom.single_expert_bytes == 0 {
            geom.num_experts
        } else {
            let layer_budget =
                even_vram_per_moe_layer.map_or(remaining_vram, |even| even.min(remaining_vram));
            let max_fit = u16::try_from(
                (layer_budget / geom.single_expert_bytes).min(u64::from(geom.num_experts)),
            )
            .unwrap_or(geom.num_experts);
            if replica_slots_per_layer > 0 {
                max_fit.min(replica_slots_per_layer)
            } else {
                max_fit
            }
        };

        let gpu_exp_bytes = if target_gpu_experts == geom.num_experts {
            geom.routed_experts_total_bytes
        } else {
            u64::from(target_gpu_experts)
                .checked_mul(geom.single_expert_bytes)
                .unwrap_or(geom.routed_experts_total_bytes)
                .min(geom.routed_experts_total_bytes)
        };
        let ram_exp_bytes = geom
            .routed_experts_total_bytes
            .saturating_sub(gpu_exp_bytes);

        remaining_vram = remaining_vram.saturating_sub(gpu_exp_bytes);
        resident_experts_vram_bytes = resident_experts_vram_bytes.saturating_add(gpu_exp_bytes);
        offloaded_experts_ram_bytes = offloaded_experts_ram_bytes.saturating_add(ram_exp_bytes);

        per_layer_splits.push(LayerExpertSplit {
            layer_idx,
            hot_trunk_on_gpu: true,
            gpu_resident_experts: 0..target_gpu_experts,
            cpu_ram_experts: target_gpu_experts..geom.num_experts,
            vram_bytes: geom.hot_trunk_bytes.saturating_add(gpu_exp_bytes),
            ram_bytes: ram_exp_bytes,
        });
    }

    if offloaded_experts_ram_bytes > max_ram_offload_bytes {
        return Err(MoeError::Budget(format!(
            "offloaded routed experts ({offloaded_experts_ram_bytes} bytes) exceed max_ram_offload_bytes ({max_ram_offload_bytes} bytes)"
        )));
    }

    let kv_vram_budget_bytes = remaining_vram.min(kv_needed_bytes);
    let kv_spill_needed = kv_needed_bytes - kv_vram_budget_bytes;
    let remaining_ram = max_ram_offload_bytes - offloaded_experts_ram_bytes;
    let kv_ram_spill_bytes = kv_spill_needed.min(remaining_ram);

    Ok(RoleAwareMoePlan {
        slice,
        effective_mode: MoeSplitMode::RoleAware,
        fallback_layer_plan,
        per_layer_splits,
        pinned_hot_trunk_vram_bytes: total_hot_trunk_bytes,
        resident_experts_vram_bytes,
        offloaded_experts_ram_bytes,
        expert_staging_ring_bytes,
        kv_vram_budget_bytes,
        kv_ram_spill_bytes,
    })
}
