//! Configurable ping-pong / ring DMA staging pool for overlapped H2D weight transfer.
//!
//! Each GPU device / loaded slice owns its own [`OffloadBufferPool`] instance,
//! using temporal `ping`/`pong` (`front`/`back`) staging buffers—never shared across GPUs.

use crate::candle_backend::{engine_err, CResult};
use crate::offload::scheduler::OffloadMode;
use std::time::Instant;
use zeroize::Zeroize;

/// Default temporal ping-pong ring depth (`ping` / `pong` DMA staging buffers).
pub const DEFAULT_STAGING_RING_SLOTS: usize = 2;
/// Maximum permitted temporal DMA staging ring slots per device.
pub const MAX_STAGING_RING_SLOTS: usize = 16;

/// Single reusable staging slot inside [`OffloadBufferPool`].
#[derive(Debug)]
pub struct StagingSlot<T> {
    bounce_buf: Vec<u8>,
    capacity_bytes: usize,
    occupied_bytes: usize,
    staged_layer: Option<u16>,
    payload: Option<T>,
}

impl<T> StagingSlot<T> {
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            bounce_buf: vec![0u8; capacity_bytes],
            capacity_bytes,
            occupied_bytes: 0,
            staged_layer: None,
            payload: None,
        }
    }

    /// Configured byte capacity of this slot (fixed after startup).
    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    /// Current pointer of the backing bounce buffer (stable across reuses).
    pub fn buffer_ptr(&self) -> usize {
        self.bounce_buf.as_ptr() as usize
    }

    /// Bytes occupied by the currently staged layer.
    pub fn occupied_bytes(&self) -> usize {
        self.occupied_bytes
    }

    /// Layer index currently staged in this slot, if any.
    pub fn staged_layer(&self) -> Option<u16> {
        self.staged_layer
    }

    /// Write raw bytes into the pre-allocated bounce buffer without reallocating.
    pub fn write_bounce_bytes(&mut self, bytes: &[u8]) -> CResult<()> {
        if bytes.len() > self.capacity_bytes {
            return Err(engine_err(format!(
                "staged layer ({} bytes) exceeds slot capacity ({} bytes)",
                bytes.len(),
                self.capacity_bytes
            )));
        }
        self.bounce_buf[..bytes.len()].copy_from_slice(bytes);
        self.occupied_bytes = bytes.len();
        Ok(())
    }

    /// Stage a typed payload and layer index into this slot.
    pub fn set_payload(
        &mut self,
        layer_idx: u16,
        occupied_bytes: usize,
        payload: T,
    ) -> CResult<()> {
        if occupied_bytes > self.capacity_bytes {
            return Err(engine_err(format!(
                "staged layer {layer_idx} ({occupied_bytes} bytes) exceeds slot capacity ({} bytes)",
                self.capacity_bytes
            )));
        }
        self.staged_layer = Some(layer_idx);
        self.occupied_bytes = occupied_bytes;
        self.payload = Some(payload);
        Ok(())
    }

    /// Borrow the staged payload.
    pub fn payload(&self) -> Option<&T> {
        self.payload.as_ref()
    }

    /// Clear logical occupancy and deterministically zeroize occupied bounce bytes
    /// while retaining the pre-allocated buffer capacity.
    ///
    /// Note: `zeroize` wipes user-space heap bytes; OS-level `mlock` page pinning is separate.
    pub fn clear(&mut self) {
        let n = self.occupied_bytes.min(self.bounce_buf.len());
        self.bounce_buf[..n].zeroize();
        self.staged_layer = None;
        self.occupied_bytes = 0;
        self.payload = None;
    }

    /// Read-only view of the occupied prefix of the bounce buffer (for testing/inspection).
    pub fn bounce_bytes(&self) -> &[u8] {
        &self.bounce_buf[..self.occupied_bytes.min(self.bounce_buf.len())]
    }
}

impl<T> Drop for StagingSlot<T> {
    fn drop(&mut self) {
        self.bounce_buf.zeroize();
    }
}

/// Telemetry captured from phase-aware offload execution and double-buffered RAM -> GPU staging.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OffloadTelemetry {
    pub ram_offloaded_layers: u16,
    pub last_step_h2d_ms: f32,
    pub total_h2d_transfers: u64,
    pub pool_allocations: u64,
    pub offload_prefill_gpu_prefetch_layers: u64,
    pub offload_decode_cpu_ram_layers: u64,
    pub offload_h2d_bytes: u64,
    pub offload_h2d_ms: f64,
    pub offload_activation_bounce_bytes: u64,
    pub offload_cache_thrash_fallbacks: u64,
    pub moe_thrash_fallbacks: u64,
    pub offload_phase_switches: u64,
    pub offload_mode: OffloadMode,
}

/// Per-slice temporal ping-pong DMA staging ring (`ping`/`pong` or `front`/`back` buffers,
/// defaulting to [`DEFAULT_STAGING_RING_SLOTS`] = 2) allocated once at slice load.
pub struct OffloadBufferPool<T> {
    slots: Box<[StagingSlot<T>]>,
    max_staging_bytes: usize,
    allocations_count: u64,
    total_h2d_transfers: u64,
    last_step_h2d_ms: f32,
}

impl<T: Send> OffloadBufferPool<T> {
    /// Allocate the default 2-slot (`ping`/`pong`) staging ring once, bounded by `max_staging_bytes`.
    pub fn new(slot_capacity_bytes: usize, max_staging_bytes: usize) -> CResult<Self> {
        Self::with_ring_slots(
            DEFAULT_STAGING_RING_SLOTS,
            slot_capacity_bytes,
            max_staging_bytes,
        )
    }

    /// Allocate a configurable `ring_slots` (`>= 2`) DMA staging ring once at slice load,
    /// bounded by `max_staging_bytes`.
    pub fn with_ring_slots(
        ring_slots: usize,
        slot_capacity_bytes: usize,
        max_staging_bytes: usize,
    ) -> CResult<Self> {
        if !(2..=MAX_STAGING_RING_SLOTS).contains(&ring_slots) {
            return Err(engine_err(format!(
                "staging ring requires 2..={MAX_STAGING_RING_SLOTS} ping/pong slots (got {ring_slots})"
            )));
        }
        let total_required = slot_capacity_bytes
            .checked_mul(ring_slots)
            .ok_or_else(|| engine_err("staging pool size overflows usize"))?;
        if total_required > max_staging_bytes {
            return Err(engine_err(format!(
                "{ring_slots}-slot staging pool ({total_required} bytes) exceeds max_staging_bytes ({max_staging_bytes} bytes)"
            )));
        }
        let slots: Vec<StagingSlot<T>> = (0..ring_slots)
            .map(|_| StagingSlot::new(slot_capacity_bytes))
            .collect();
        Ok(Self {
            slots: slots.into_boxed_slice(),
            max_staging_bytes,
            allocations_count: ring_slots as u64,
            total_h2d_transfers: 0,
            last_step_h2d_ms: 0.0,
        })
    }

    /// Configured number of temporal DMA staging slots in this ring (`>= 2`).
    pub fn ring_slots(&self) -> usize {
        self.slots.len()
    }

    /// Configured maximum total staging bytes across all ring slots.
    pub fn max_staging_bytes(&self) -> usize {
        self.max_staging_bytes
    }

    /// Number of slot allocations performed (remains equal to `ring_slots` after startup).
    pub fn allocations_count(&self) -> u64 {
        self.allocations_count
    }

    /// Total H2D layer transfers performed across all forward steps.
    pub fn total_h2d_transfers(&self) -> u64 {
        self.total_h2d_transfers
    }

    /// Elapsed H2D staging time in milliseconds for the most recent step.
    pub fn last_step_h2d_ms(&self) -> f32 {
        self.last_step_h2d_ms
    }

    /// Borrow the underlying staging buffer pointers (`ping`, `pong`, ...) for
    /// zero-reallocation and zero-cross-device-aliasing verification.
    pub fn slot_buffer_ptrs(&self) -> Vec<usize> {
        self.slots.iter().map(StagingSlot::buffer_ptr).collect()
    }

    /// Clear and zeroize all staging slots on session eviction or pool reset.
    pub fn clear_all(&mut self) {
        for slot in self.slots.iter_mut() {
            slot.clear();
        }
    }

    /// Execute `layer_indices` with double-buffered temporal `ping`/`pong` overlap:
    /// 1. Prime the `front` (`ping`) buffer with `layer_indices[0]`.
    /// 2. For each `i`: concurrently stage `layer_indices[i + 1]` into the `back` (`pong`)
    ///    buffer `ring[(i + 1) % N]` while executing `execute_fn` on the `front` (`ping`)
    ///    buffer `ring[i % N]`.
    pub fn run_pipelined<S, E>(
        &mut self,
        layer_indices: &[u16],
        stage_fn: &S,
        mut execute_fn: E,
    ) -> CResult<()>
    where
        S: Fn(u16, &mut StagingSlot<T>) -> CResult<()> + Sync,
        E: FnMut(u16, &StagingSlot<T>) -> CResult<()>,
    {
        if layer_indices.is_empty() {
            self.last_step_h2d_ms = 0.0;
            return Ok(());
        }

        let ring_len = self.slots.len();
        let mut h2d_ns: u128 = 0;

        // Prime the initial front (ping) buffer with the first RAM-staged layer.
        let t0 = Instant::now();
        stage_fn(layer_indices[0], &mut self.slots[0])?;
        h2d_ns = h2d_ns.saturating_add(t0.elapsed().as_nanos());
        self.total_h2d_transfers = self.total_h2d_transfers.saturating_add(1);

        for i in 0..layer_indices.len() {
            let cur_layer = layer_indices[i];
            let next_layer = layer_indices.get(i + 1).copied();
            let exec_idx = i % ring_len;
            let stage_idx = (i + 1) % ring_len;

            if let Some(next_l) = next_layer {
                // `ring_len >= 2` guarantees `exec_idx != stage_idx`.
                let (exec_slot, stage_slot): (&StagingSlot<T>, &mut StagingSlot<T>) =
                    if exec_idx < stage_idx {
                        let (left, right) = self.slots.split_at_mut(stage_idx);
                        (&left[exec_idx], &mut right[0])
                    } else {
                        let (left, right) = self.slots.split_at_mut(exec_idx);
                        (&right[0], &mut left[stage_idx])
                    };

                let mut stage_elapsed_ns: u128 = 0;
                let (exec_res, stage_res) = std::thread::scope(|scope| {
                    let stage_handle = scope.spawn(|| {
                        let ts = Instant::now();
                        let res = stage_fn(next_l, stage_slot);
                        let elapsed = ts.elapsed().as_nanos();
                        (res, elapsed)
                    });
                    let exec_res = execute_fn(cur_layer, exec_slot);
                    let (stage_res, elapsed) = match stage_handle.join() {
                        Ok(pair) => pair,
                        Err(_) => (Err(engine_err("H2D staging thread panicked")), 0),
                    };
                    stage_elapsed_ns = elapsed;
                    (exec_res, stage_res)
                });
                h2d_ns = h2d_ns.saturating_add(stage_elapsed_ns);
                self.total_h2d_transfers = self.total_h2d_transfers.saturating_add(1);
                stage_res?;
                exec_res?;
            } else {
                execute_fn(cur_layer, &self.slots[exec_idx])?;
            }
        }

        self.last_step_h2d_ms = (h2d_ns as f64 / 1_000_000.0) as f32;
        Ok(())
    }
}
