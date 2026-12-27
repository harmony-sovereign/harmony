//! Deterministic GPU-VRAM vs. System-RAM layer and KV-cache offload planner.

use crate::candle_backend::{engine_err, CResult};
use crate::loader::ModelMemoryProfile;
use protocol::LayerRange;
use std::ops::Range;

/// Display/OS/WDDM VRAM reserve in MiB subtracted from auto-probed GPU free VRAM.
pub const GPU_DISPLAY_RESERVE_MB: u32 = 350;

/// Default CUDA/Metal activation workspace reserve (128 MiB).
pub const DEFAULT_WORKSPACE_RESERVE_BYTES: u64 = 128 * 1024 * 1024;

/// Conservative PCIe Gen3/Gen4 x16 effective H2D bandwidth (~12 GiB/s) in bytes/ms.
pub const DEFAULT_H2D_BANDWIDTH_BYTES_PER_MS: u64 = 12 * 1024 * 1024;

/// Number of temporal ping-pong (`front`/`back`) DMA staging buffers reserved in VRAM
/// per slice when RAM staging is active.
const STAGING_RING_SLOTS: u64 = crate::offload::DEFAULT_STAGING_RING_SLOTS as u64;

/// Output of [`compute_layer_offload_plan`] partitioning a slice across VRAM and host RAM.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerOffloadPlan {
    pub total_slice_layers: u16,
    pub gpu_resident_layers: Range<u16>,
    pub ram_staged_layers: Range<u16>,
    pub kv_vram_budget_bytes: u64,
    pub kv_ram_spill_bytes: u64,
    pub predicted_h2d_ms_per_step: f32,
}

impl LayerOffloadPlan {
    /// Number of layers pinned in GPU VRAM.
    pub fn gpu_layer_count(&self) -> u16 {
        self.gpu_resident_layers
            .end
            .saturating_sub(self.gpu_resident_layers.start)
    }

    /// Number of layers staged from host RAM.
    pub fn ram_layer_count(&self) -> u16 {
        self.ram_staged_layers
            .end
            .saturating_sub(self.ram_staged_layers.start)
    }

    /// True when at least one layer is staged from host RAM.
    pub fn uses_ram_offload(&self) -> bool {
        self.ram_layer_count() > 0
    }
}

/// Partition `slice` into contiguous GPU-resident prefix layers `[start..gpu_cutoff)` and
/// host-RAM-staged overflow layers `[gpu_cutoff..end)`, sizing VRAM KV and RAM spill budgets
/// without exceeding `usable_vram_bytes` or `max_ram_offload_bytes` using the default
/// [`DEFAULT_STAGING_RING_SLOTS`] (`2`) ring depth.
pub fn compute_layer_offload_plan(
    profile: &ModelMemoryProfile,
    slice: LayerRange,
    usable_vram_bytes: u64,
    max_ram_offload_bytes: u64,
    max_context_tokens: usize,
    safety_margin_bytes: u64,
) -> CResult<LayerOffloadPlan> {
    compute_layer_offload_plan_with_ring_slots(
        profile,
        slice,
        usable_vram_bytes,
        max_ram_offload_bytes,
        max_context_tokens,
        safety_margin_bytes,
        STAGING_RING_SLOTS as usize,
    )
}

/// Partition `slice` into contiguous GPU-resident prefix layers and host-RAM-staged overflow
/// layers with a configurable `ring_slots` (`2..=MAX_STAGING_RING_SLOTS`) DMA ring depth.
pub fn compute_layer_offload_plan_with_ring_slots(
    profile: &ModelMemoryProfile,
    slice: LayerRange,
    usable_vram_bytes: u64,
    max_ram_offload_bytes: u64,
    max_context_tokens: usize,
    safety_margin_bytes: u64,
    ring_slots: usize,
) -> CResult<LayerOffloadPlan> {
    if !(2..=crate::offload::MAX_STAGING_RING_SLOTS).contains(&ring_slots) {
        return Err(engine_err(format!(
            "staging ring requires 2..={} slots (got {ring_slots})",
            crate::offload::MAX_STAGING_RING_SLOTS
        )));
    }
    if slice.end <= slice.start {
        return Err(engine_err(format!(
            "invalid empty layer range {}..{}",
            slice.start, slice.end
        )));
    }
    let total_slice_layers = slice.end - slice.start;
    let per_layer_bytes = profile.per_layer_weight_bytes;

    let all_layers_weight_bytes = u64::from(total_slice_layers)
        .checked_mul(per_layer_bytes)
        .ok_or_else(|| engine_err("slice weight byte calculation overflow"))?;

    let kv_tokens = u64::try_from(max_context_tokens)
        .map_err(|_| engine_err("max_context_tokens exceeds u64"))?;
    let kv_needed_bytes = u64::from(total_slice_layers)
        .checked_mul(kv_tokens)
        .and_then(|v| v.checked_mul(profile.kv_bytes_per_token_per_layer))
        .ok_or_else(|| engine_err("KV cache byte calculation overflow"))?;

    // Pure CPU/RAM mode when no usable GPU VRAM is available.
    if usable_vram_bytes == 0 {
        if max_ram_offload_bytes == 0 {
            return Err(engine_err(
                "cannot place slice: usable_vram_bytes is 0 and max_ram_offload_bytes is 0 (strict VRAM-only)",
            ));
        }
        if all_layers_weight_bytes > max_ram_offload_bytes {
            return Err(engine_err(format!(
                "slice weights ({all_layers_weight_bytes} bytes) exceed max_ram_offload_bytes ({max_ram_offload_bytes} bytes)"
            )));
        }
        let remaining_ram = max_ram_offload_bytes - all_layers_weight_bytes;
        let kv_ram_spill_bytes = kv_needed_bytes.min(remaining_ram);
        return Ok(LayerOffloadPlan {
            total_slice_layers,
            gpu_resident_layers: slice.start..slice.start,
            ram_staged_layers: slice.start..slice.end,
            kv_vram_budget_bytes: 0,
            kv_ram_spill_bytes,
            predicted_h2d_ms_per_step: 0.0,
        });
    }

    let avail_vram = usable_vram_bytes
        .checked_sub(safety_margin_bytes)
        .ok_or_else(|| {
            engine_err(format!(
                "usable_vram_bytes ({usable_vram_bytes}) is smaller than safety_margin_bytes ({safety_margin_bytes})"
            ))
        })?;

    // Fast path: all slice layers fit in VRAM without RAM staging (no staging ring needed).
    if all_layers_weight_bytes <= avail_vram {
        let remaining_vram = avail_vram - all_layers_weight_bytes;
        let kv_vram_budget_bytes = remaining_vram.min(kv_needed_bytes);
        let kv_spill_needed = kv_needed_bytes - kv_vram_budget_bytes;
        let kv_ram_spill_bytes = kv_spill_needed.min(max_ram_offload_bytes);

        return Ok(LayerOffloadPlan {
            total_slice_layers,
            gpu_resident_layers: slice.start..slice.end,
            ram_staged_layers: slice.end..slice.end,
            kv_vram_budget_bytes,
            kv_ram_spill_bytes,
            predicted_h2d_ms_per_step: 0.0,
        });
    }

    // Overflow path: some or all layers must be staged from host RAM.
    if max_ram_offload_bytes == 0 {
        return Err(engine_err(format!(
            "slice weights ({all_layers_weight_bytes} bytes) exceed available VRAM ({avail_vram} bytes) and max_ram_offload_bytes is 0"
        )));
    }

    let staging_ring_bytes = (ring_slots as u64)
        .checked_mul(per_layer_bytes)
        .ok_or_else(|| engine_err("staging ring byte calculation overflow"))?;

    let vram_for_resident = avail_vram.checked_sub(staging_ring_bytes).ok_or_else(|| {
        engine_err(format!(
            "available VRAM ({avail_vram} bytes) cannot fit the {ring_slots}-slot staging ring ({staging_ring_bytes} bytes)"
        ))
    })?;

    let gpu_layers_u64 = vram_for_resident
        .checked_div(per_layer_bytes)
        .unwrap_or(u64::from(total_slice_layers))
        .min(u64::from(total_slice_layers));
    let gpu_layers =
        u16::try_from(gpu_layers_u64).map_err(|_| engine_err("gpu layer count overflows u16"))?;
    let ram_layers = total_slice_layers - gpu_layers;

    let ram_weight_bytes = u64::from(ram_layers)
        .checked_mul(per_layer_bytes)
        .ok_or_else(|| engine_err("RAM offloaded weight calculation overflow"))?;

    if ram_weight_bytes > max_ram_offload_bytes {
        return Err(engine_err(format!(
            "RAM offloaded layers ({ram_layers} layers = {ram_weight_bytes} bytes) exceed max_ram_offload_bytes ({max_ram_offload_bytes} bytes)"
        )));
    }

    let gpu_weight_bytes = u64::from(gpu_layers)
        .checked_mul(per_layer_bytes)
        .ok_or_else(|| engine_err("GPU resident weight calculation overflow"))?;
    let remaining_vram = vram_for_resident - gpu_weight_bytes;
    let remaining_ram = max_ram_offload_bytes - ram_weight_bytes;

    let kv_vram_budget_bytes = remaining_vram.min(kv_needed_bytes);
    let kv_spill_needed = kv_needed_bytes - kv_vram_budget_bytes;
    let kv_ram_spill_bytes = kv_spill_needed.min(remaining_ram);

    let predicted_h2d_ms_per_step =
        (ram_weight_bytes as f64 / DEFAULT_H2D_BANDWIDTH_BYTES_PER_MS as f64) as f32;

    let gpu_cutoff = slice
        .start
        .checked_add(gpu_layers)
        .ok_or_else(|| engine_err("gpu_cutoff overflows u16"))?;

    Ok(LayerOffloadPlan {
        total_slice_layers,
        gpu_resident_layers: slice.start..gpu_cutoff,
        ram_staged_layers: gpu_cutoff..slice.end,
        kv_vram_budget_bytes,
        kv_ram_spill_bytes,
        predicted_h2d_ms_per_step,
    })
}
