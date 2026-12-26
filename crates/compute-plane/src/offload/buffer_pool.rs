//! Fixed 2-slot ping-pong staging ring for double-buffered H2D weight transfer.

use crate::candle_backend::{engine_err, CResult};
use std::time::Instant;

/// Fixed ping-pong ring depth (`slot[0]` and `slot[1]`).
pub const DEFAULT_STAGING_RING_SLOTS: usize = 2;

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

    /// Clear logical occupancy while retaining the pre-allocated buffer capacity.
    pub fn clear(&mut self) {
        self.staged_layer = None;
        self.occupied_bytes = 0;
        self.payload = None;
    }
}

/// Telemetry captured from double-buffered RAM -> GPU staging.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OffloadTelemetry {
    pub ram_offloaded_layers: u16,
    pub last_step_h2d_ms: f32,
    pub total_h2d_transfers: u64,
    pub pool_allocations: u64,
}

/// Fixed 2-slot ping-pong staging ring (`slot[0]`, `slot[1]`) allocated once at slice load.
pub struct OffloadBufferPool<T> {
    slots: [StagingSlot<T>; DEFAULT_STAGING_RING_SLOTS],
    max_staging_bytes: usize,
    allocations_count: u64,
    total_h2d_transfers: u64,
    last_step_h2d_ms: f32,
}

impl<T: Send> OffloadBufferPool<T> {
    /// Allocate the 2-slot ping-pong ring once, bounded by `max_staging_bytes`.
    pub fn new(slot_capacity_bytes: usize, max_staging_bytes: usize) -> CResult<Self> {
        let total_required = slot_capacity_bytes
            .checked_mul(DEFAULT_STAGING_RING_SLOTS)
            .ok_or_else(|| engine_err("staging pool size overflows usize"))?;
        if total_required > max_staging_bytes {
            return Err(engine_err(format!(
                "2-slot staging pool ({total_required} bytes) exceeds max_staging_bytes ({max_staging_bytes} bytes)"
            )));
        }
        Ok(Self {
            slots: [
                StagingSlot::new(slot_capacity_bytes),
                StagingSlot::new(slot_capacity_bytes),
            ],
            max_staging_bytes,
            allocations_count: DEFAULT_STAGING_RING_SLOTS as u64,
            total_h2d_transfers: 0,
            last_step_h2d_ms: 0.0,
        })
    }

    /// Configured maximum total staging bytes across both slots.
    pub fn max_staging_bytes(&self) -> usize {
        self.max_staging_bytes
    }

    /// Number of slot allocations performed (remains `2` after startup).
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

    /// Borrow the underlying `[slot0, slot1]` pointers for zero-reallocation verification.
    pub fn slot_buffer_ptrs(&self) -> [usize; DEFAULT_STAGING_RING_SLOTS] {
        [self.slots[0].buffer_ptr(), self.slots[1].buffer_ptr()]
    }

    /// Execute `layer_indices` with double-buffered ping-pong overlap:
    /// 1. Stage `layer_indices[0]` into `slot[0]`.
    /// 2. For each `i`: concurrently stage `layer_indices[i + 1]` into `slot[(i + 1) % 2]`
    ///    while executing `execute_fn` on `slot[i % 2]`.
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

        let mut h2d_ns: u128 = 0;

        // Prime slot[0] with the first RAM-staged layer.
        let t0 = Instant::now();
        stage_fn(layer_indices[0], &mut self.slots[0])?;
        h2d_ns = h2d_ns.saturating_add(t0.elapsed().as_nanos());
        self.total_h2d_transfers = self.total_h2d_transfers.saturating_add(1);

        let (slot0, slot1) = self.slots.split_at_mut(1);
        let s0 = &mut slot0[0];
        let s1 = &mut slot1[0];

        for i in 0..layer_indices.len() {
            let cur_layer = layer_indices[i];
            let next_layer = layer_indices.get(i + 1).copied();
            let (exec_slot, stage_slot) = if i % 2 == 0 {
                (&*s0, &mut *s1)
            } else {
                (&*s1, &mut *s0)
            };

            if let Some(next_l) = next_layer {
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
                execute_fn(cur_layer, exec_slot)?;
            }
        }

        self.last_step_h2d_ms = (h2d_ns as f64 / 1_000_000.0) as f32;
        Ok(())
    }
}
