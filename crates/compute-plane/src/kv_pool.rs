//! Per-device, fixed-capacity, block-aligned [`KvCachePool`] with deterministic zeroization.
//!
//! Each pool instance is scoped strictly to a single device / loaded layer slice
//! (never a global singleton), enforces hard `max_bytes` / `max_tokens` caps via
//! checked arithmetic, supports block-aligned rollback (`truncate_to`) for `M5`
//! Prompt Lookup Decoding, and zeroizes backing buffers on truncation, eviction,
//! and drop.
//!
//! Memory savings vs. `F16` baseline:
//! - `Q8_0` (34B / 32 elems): ~47% (`46.875%`) KV memory reduction with minimal quality loss.
//! - `Q4_0` (18B / 32 elems): ~72% (`71.875%`) KV memory reduction, with higher dequantization
//!   overhead during decode at long contexts compared to `Q8_0` or `F16`.
//!
//! Note: `zeroize` performs volatile memory wipes on heap buffers; OS-level
//! `mlock` / swap pinning is outside `zeroize` itself.

use crate::kv_quant::{dequantize_kv_row, quantize_kv_row};
use crate::{ComputeError, Result};
use protocol::KvCacheConfig;
use std::collections::HashMap;
use zeroize::Zeroize;

/// Fixed-capacity byte slab allocated once up front and never reallocated.
///
/// Zeroizes all backing bytes on [`Drop`] and supports range zeroization on
/// truncation/eviction without leaving unzeroized copies in freed heap memory.
pub struct ZeroizedByteSlab {
    data: Vec<u8>,
}

impl ZeroizedByteSlab {
    /// Allocate a fixed-capacity zeroed slab of `len` bytes.
    pub fn new_zeroed(len: usize) -> Self {
        Self {
            data: vec![0u8; len],
        }
    }

    /// Read-only view of the slab.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    /// Mutable view of the slab (never changes capacity or reallocates).
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// Volatile-wipe `[start..end]` in-place.
    #[inline]
    pub fn zeroize_range(&mut self, start: usize, end: usize) {
        let clamped_end = end.min(self.data.len());
        if start < clamped_end {
            self.data[start..clamped_end].zeroize();
        }
    }

    /// Volatile-wipe the entire slab.
    #[inline]
    pub fn zeroize_all(&mut self) {
        self.data.zeroize();
    }
}

impl Drop for ZeroizedByteSlab {
    fn drop(&mut self) {
        self.data.zeroize();
    }
}

/// Telemetry snapshot for a [`KvCachePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvPoolStats {
    /// Total fixed-capacity bytes currently allocated across active sessions.
    pub allocated_bytes: u64,
    /// Bytes actively occupied by committed tokens across active sessions.
    pub active_used_bytes: u64,
    /// Equivalent `F16` bytes for the same committed tokens.
    pub active_fp16_equivalent_bytes: u64,
    /// Number of active sessions in this pool.
    pub active_sessions: usize,
    /// Cumulative LRU evictions performed to honor `max_bytes` / `max_sessions`.
    pub evictions: u64,
}

struct SessionSlot {
    len_tokens: usize,
    k_slab: ZeroizedByteSlab,
    v_slab: ZeroizedByteSlab,
    last_touched: u64,
}

impl SessionSlot {
    fn allocate(k_layer_stride: usize, v_layer_stride: usize, num_layers: usize) -> Result<Self> {
        let k_total = num_layers
            .checked_mul(k_layer_stride)
            .ok_or_else(|| ComputeError::KvCacheError("K slab size overflows usize".to_string()))?;
        let v_total = num_layers
            .checked_mul(v_layer_stride)
            .ok_or_else(|| ComputeError::KvCacheError("V slab size overflows usize".to_string()))?;
        Ok(Self {
            len_tokens: 0,
            k_slab: ZeroizedByteSlab::new_zeroed(k_total),
            v_slab: ZeroizedByteSlab::new_zeroed(v_total),
            last_touched: 0,
        })
    }
}

/// Per-device, block-aligned KV-cache pool with fixed-capacity slots and zeroization.
pub struct KvCachePool {
    device_id: String,
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    config: KvCacheConfig,
    max_sessions: usize,
    k_row_bytes: usize,
    v_row_bytes: usize,
    k_tok_bytes: usize,
    v_tok_bytes: usize,
    k_layer_stride: usize,
    v_layer_stride: usize,
    slot_capacity_tokens: usize,
    slot_bytes: u64,
    per_tok_bytes: u64,
    fp16_per_tok_bytes: u64,
    sessions: HashMap<u64, SessionSlot>,
    touch_clock: u64,
    evictions: u64,
}

impl KvCachePool {
    /// Construct a new [`KvCachePool`] scoped to `device_id`.
    ///
    /// Validates `head_dim % block_size == 0`, non-zero geometry, checked byte
    /// calculations, and ensures at least 1 token fits within `config.max_bytes`.
    pub fn new(
        device_id: impl Into<String>,
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        config: KvCacheConfig,
        max_sessions: usize,
    ) -> Result<Self> {
        config
            .validate_geometry(num_layers, num_kv_heads, head_dim)
            .map_err(|e| ComputeError::KvCacheError(e.to_string()))?;

        let k_row_bytes = config
            .cache_type_k
            .row_bytes(head_dim)
            .map_err(|e| ComputeError::KvCacheError(e.to_string()))?;
        let v_row_bytes = config
            .cache_type_v
            .row_bytes(head_dim)
            .map_err(|e| ComputeError::KvCacheError(e.to_string()))?;

        let k_tok_bytes = num_kv_heads
            .checked_mul(k_row_bytes)
            .ok_or_else(|| ComputeError::KvCacheError("k_tok_bytes overflows usize".to_string()))?;
        let v_tok_bytes = num_kv_heads
            .checked_mul(v_row_bytes)
            .ok_or_else(|| ComputeError::KvCacheError("v_tok_bytes overflows usize".to_string()))?;

        let per_tok_bytes = config
            .per_token_bytes(num_layers, num_kv_heads, head_dim)
            .map_err(|e| ComputeError::KvCacheError(e.to_string()))?;
        let fp16_per_tok_bytes =
            KvCacheConfig::fp16_per_token_bytes(num_layers, num_kv_heads, head_dim)
                .map_err(|e| ComputeError::KvCacheError(e.to_string()))?;

        let max_tokens_by_bytes =
            usize::try_from(config.max_bytes / per_tok_bytes.max(1)).unwrap_or(usize::MAX);
        let slot_capacity_tokens = (config.max_tokens as usize).min(max_tokens_by_bytes);
        if slot_capacity_tokens == 0 {
            return Err(ComputeError::KvCacheError(format!(
                "KvCacheConfig::max_bytes ({}) is smaller than 1 token ({per_tok_bytes} bytes)",
                config.max_bytes
            )));
        }

        let k_layer_stride = slot_capacity_tokens
            .checked_mul(k_tok_bytes)
            .ok_or_else(|| {
                ComputeError::KvCacheError("k_layer_stride overflows usize".to_string())
            })?;
        let v_layer_stride = slot_capacity_tokens
            .checked_mul(v_tok_bytes)
            .ok_or_else(|| {
                ComputeError::KvCacheError("v_layer_stride overflows usize".to_string())
            })?;
        let slot_bytes = (slot_capacity_tokens as u64)
            .checked_mul(per_tok_bytes)
            .ok_or_else(|| ComputeError::KvCacheError("slot_bytes overflows u64".to_string()))?;

        Ok(Self {
            device_id: device_id.into(),
            num_layers,
            num_kv_heads,
            head_dim,
            config,
            max_sessions: max_sessions.max(1),
            k_row_bytes,
            v_row_bytes,
            k_tok_bytes,
            v_tok_bytes,
            k_layer_stride,
            v_layer_stride,
            slot_capacity_tokens,
            slot_bytes,
            per_tok_bytes,
            fp16_per_tok_bytes,
            sessions: HashMap::new(),
            touch_clock: 0,
            evictions: 0,
        })
    }

    /// Identifier of the device / slice that owns this pool.
    #[inline]
    pub fn device_id(&self) -> &str {
        &self.device_id
    }

    /// Active [`KvCacheConfig`] for this pool.
    #[inline]
    pub fn config(&self) -> KvCacheConfig {
        self.config
    }

    /// Maximum tokens per session slot in this pool.
    #[inline]
    pub fn slot_capacity_tokens(&self) -> usize {
        self.slot_capacity_tokens
    }

    /// Number of active sessions in this pool.
    #[inline]
    pub fn active_sessions(&self) -> usize {
        self.sessions.len()
    }

    /// Committed token length for `session_id` (`0` if absent).
    #[inline]
    pub fn session_len(&self, session_id: u64) -> usize {
        self.sessions.get(&session_id).map_or(0, |s| s.len_tokens)
    }

    /// Total pre-allocated slab bytes across all active sessions.
    #[inline]
    pub fn allocated_bytes(&self) -> u64 {
        (self.sessions.len() as u64).saturating_mul(self.slot_bytes)
    }

    /// Return a telemetry snapshot for this pool.
    pub fn stats(&self) -> KvPoolStats {
        let total_tokens: u64 = self
            .sessions
            .values()
            .map(|s| s.len_tokens as u64)
            .fold(0u64, u64::saturating_add);
        KvPoolStats {
            allocated_bytes: self.allocated_bytes(),
            active_used_bytes: total_tokens.saturating_mul(self.per_tok_bytes),
            active_fp16_equivalent_bytes: total_tokens.saturating_mul(self.fp16_per_tok_bytes),
            active_sessions: self.sessions.len(),
            evictions: self.evictions,
        }
    }

    fn ensure_session_slot(&mut self, session_id: u64) -> Result<&mut SessionSlot> {
        self.touch_clock = self.touch_clock.wrapping_add(1);
        let now = self.touch_clock;
        if !self.sessions.contains_key(&session_id) {
            while self.sessions.len() >= self.max_sessions
                || self.allocated_bytes().saturating_add(self.slot_bytes) > self.config.max_bytes
            {
                let Some(victim) = self
                    .sessions
                    .iter()
                    .min_by_key(|(&id, s)| (s.last_touched, id))
                    .map(|(&id, _)| id)
                else {
                    break;
                };
                if let Some(mut removed) = self.sessions.remove(&victim) {
                    removed.k_slab.zeroize_all();
                    removed.v_slab.zeroize_all();
                    self.evictions += 1;
                }
            }
            if self.allocated_bytes().saturating_add(self.slot_bytes) > self.config.max_bytes {
                return Err(ComputeError::KvCacheError(format!(
                    "hard KV byte cap ({}) exceeded for session {session_id}",
                    self.config.max_bytes
                )));
            }
            let slot =
                SessionSlot::allocate(self.k_layer_stride, self.v_layer_stride, self.num_layers)?;
            self.sessions.insert(session_id, slot);
        }
        let slot = self.sessions.get_mut(&session_id).ok_or_else(|| {
            ComputeError::KvCacheError("session slot missing after insert".to_string())
        })?;
        slot.last_touched = now;
        Ok(slot)
    }

    /// Quantize and write one token's `(K, V)` vectors (`num_kv_heads * head_dim` `f32` each)
    /// into `session_id` at `(layer_idx, token_pos)` without reallocating backing slabs.
    pub fn append_token_kv(
        &mut self,
        session_id: u64,
        layer_idx: usize,
        token_pos: usize,
        k_f32: &[f32],
        v_f32: &[f32],
    ) -> Result<()> {
        if layer_idx >= self.num_layers {
            return Err(ComputeError::KvCacheError(format!(
                "layer_idx {layer_idx} out of bounds (num_layers={})",
                self.num_layers
            )));
        }
        if token_pos >= self.slot_capacity_tokens {
            return Err(ComputeError::KvCacheError(format!(
                "token_pos {token_pos} exceeds slot_capacity_tokens ({})",
                self.slot_capacity_tokens
            )));
        }
        let expected_elems = self.num_kv_heads * self.head_dim;
        if k_f32.len() != expected_elems || v_f32.len() != expected_elems {
            return Err(ComputeError::KvCacheError(format!(
                "append_token_kv expected {expected_elems} elements, got k={} v={}",
                k_f32.len(),
                v_f32.len()
            )));
        }

        let k_dtype = self.config.cache_type_k;
        let v_dtype = self.config.cache_type_v;
        let k_row_bytes = self.k_row_bytes;
        let v_row_bytes = self.v_row_bytes;
        let k_base = layer_idx * self.k_layer_stride + token_pos * self.k_tok_bytes;
        let v_base = layer_idx * self.v_layer_stride + token_pos * self.v_tok_bytes;
        let head_dim = self.head_dim;
        let num_kv_heads = self.num_kv_heads;

        let slot = self.ensure_session_slot(session_id)?;
        let k_dst = &mut slot.k_slab.as_mut_slice()[k_base..k_base + num_kv_heads * k_row_bytes];
        let v_dst = &mut slot.v_slab.as_mut_slice()[v_base..v_base + num_kv_heads * v_row_bytes];

        for h in 0..num_kv_heads {
            let src_slice = &k_f32[h * head_dim..(h + 1) * head_dim];
            let dst_slice = &mut k_dst[h * k_row_bytes..(h + 1) * k_row_bytes];
            quantize_kv_row(k_dtype, src_slice, dst_slice)?;
        }
        for h in 0..num_kv_heads {
            let src_slice = &v_f32[h * head_dim..(h + 1) * head_dim];
            let dst_slice = &mut v_dst[h * v_row_bytes..(h + 1) * v_row_bytes];
            quantize_kv_row(v_dtype, src_slice, dst_slice)?;
        }
        Ok(())
    }

    /// Commit `len_tokens` as the active valid sequence length for `session_id`.
    pub fn commit_session_len(&mut self, session_id: u64, len_tokens: usize) -> Result<()> {
        if len_tokens > self.slot_capacity_tokens {
            return Err(ComputeError::KvCacheError(format!(
                "commit_session_len {len_tokens} exceeds slot_capacity_tokens ({})",
                self.slot_capacity_tokens
            )));
        }
        if let Some(slot) = self.sessions.get_mut(&session_id) {
            slot.len_tokens = len_tokens;
        }
        Ok(())
    }

    /// Dequantize `[start_tok..end_tok)` for `(session_id, layer_idx)` in
    /// `[num_kv_heads, seq_len, head_dim]` layout into caller-provided `k_out` / `v_out`.
    pub fn read_kv_range(
        &self,
        session_id: u64,
        layer_idx: usize,
        start_tok: usize,
        end_tok: usize,
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<()> {
        if layer_idx >= self.num_layers {
            return Err(ComputeError::KvCacheError(format!(
                "layer_idx {layer_idx} out of bounds (num_layers={})",
                self.num_layers
            )));
        }
        let slot = self
            .sessions
            .get(&session_id)
            .ok_or_else(|| ComputeError::KvCacheError(format!("unknown session {session_id}")))?;
        if end_tok > slot.len_tokens || start_tok > end_tok {
            return Err(ComputeError::KvCacheError(format!(
                "invalid range {start_tok}..{end_tok} for session len {}",
                slot.len_tokens
            )));
        }
        let seq_len = end_tok - start_tok;
        let expected_elems = seq_len * self.num_kv_heads * self.head_dim;
        if k_out.len() != expected_elems || v_out.len() != expected_elems {
            return Err(ComputeError::KvCacheError(format!(
                "read_kv_range output buffer mismatch: expected {expected_elems}"
            )));
        }

        let k_slice = slot.k_slab.as_slice();
        let v_slice = slot.v_slab.as_slice();
        for tok_off in 0..seq_len {
            let tok = start_tok + tok_off;
            let k_base = layer_idx * self.k_layer_stride + tok * self.k_tok_bytes;
            let v_base = layer_idx * self.v_layer_stride + tok * self.v_tok_bytes;
            for h in 0..self.num_kv_heads {
                let out_idx = (h * seq_len + tok_off) * self.head_dim;
                let k_src =
                    &k_slice[k_base + h * self.k_row_bytes..k_base + (h + 1) * self.k_row_bytes];
                let v_src =
                    &v_slice[v_base + h * self.v_row_bytes..v_base + (h + 1) * self.v_row_bytes];
                dequantize_kv_row(
                    self.config.cache_type_k,
                    k_src,
                    &mut k_out[out_idx..out_idx + self.head_dim],
                )?;
                dequantize_kv_row(
                    self.config.cache_type_v,
                    v_src,
                    &mut v_out[out_idx..out_idx + self.head_dim],
                )?;
            }
        }
        Ok(())
    }

    /// Roll back `session_id` to `pos` tokens and volatile-zeroize all tail slots `[pos..old_len)`.
    pub fn truncate_to(&mut self, session_id: u64, pos: usize) -> Result<()> {
        if pos == 0 {
            self.evict_session(session_id);
            return Ok(());
        }
        let Some(slot) = self.sessions.get_mut(&session_id) else {
            return Ok(());
        };
        if pos >= slot.len_tokens {
            return Ok(());
        }
        let old_len = slot.len_tokens;
        for layer_idx in 0..self.num_layers {
            let k_start = layer_idx * self.k_layer_stride + pos * self.k_tok_bytes;
            let k_end = layer_idx * self.k_layer_stride + old_len * self.k_tok_bytes;
            slot.k_slab.zeroize_range(k_start, k_end);

            let v_start = layer_idx * self.v_layer_stride + pos * self.v_tok_bytes;
            let v_end = layer_idx * self.v_layer_stride + old_len * self.v_tok_bytes;
            slot.v_slab.zeroize_range(v_start, v_end);
        }
        slot.len_tokens = pos;
        self.touch_clock = self.touch_clock.wrapping_add(1);
        slot.last_touched = self.touch_clock;
        Ok(())
    }

    /// Evict `session_id` and volatile-zeroize its backing K/V slabs before dropping.
    pub fn evict_session(&mut self, session_id: u64) -> bool {
        if let Some(mut slot) = self.sessions.remove(&session_id) {
            slot.k_slab.zeroize_all();
            slot.v_slab.zeroize_all();
            true
        } else {
            false
        }
    }

    /// Zeroize and remove all sessions from this pool.
    pub fn clear(&mut self) {
        for (_, mut slot) in self.sessions.drain() {
            slot.k_slab.zeroize_all();
            slot.v_slab.zeroize_all();
        }
    }

    /// Inspect raw committed `(K, V)` bytes for `(session_id, layer_idx)`.
    pub fn read_raw_layer_bytes(
        &self,
        session_id: u64,
        layer_idx: usize,
    ) -> Option<(&[u8], &[u8])> {
        if layer_idx >= self.num_layers {
            return None;
        }
        let slot = self.sessions.get(&session_id)?;
        let k_start = layer_idx * self.k_layer_stride;
        let k_end = k_start + slot.len_tokens * self.k_tok_bytes;
        let v_start = layer_idx * self.v_layer_stride;
        let v_end = v_start + slot.len_tokens * self.v_tok_bytes;
        Some((
            &slot.k_slab.as_slice()[k_start..k_end],
            &slot.v_slab.as_slice()[v_start..v_end],
        ))
    }

    /// Verify that all tail bytes `[len_tokens..capacity_tokens)` across every layer are `0u8`.
    pub fn inspect_session_tail_is_zero(&self, session_id: u64) -> Option<bool> {
        let slot = self.sessions.get(&session_id)?;
        for layer_idx in 0..self.num_layers {
            let k_tail_start = layer_idx * self.k_layer_stride + slot.len_tokens * self.k_tok_bytes;
            let k_tail_end = (layer_idx + 1) * self.k_layer_stride;
            if slot.k_slab.as_slice()[k_tail_start..k_tail_end]
                .iter()
                .any(|&b| b != 0)
            {
                return Some(false);
            }
            let v_tail_start = layer_idx * self.v_layer_stride + slot.len_tokens * self.v_tok_bytes;
            let v_tail_end = (layer_idx + 1) * self.v_layer_stride;
            if slot.v_slab.as_slice()[v_tail_start..v_tail_end]
                .iter()
                .any(|&b| b != 0)
            {
                return Some(false);
            }
        }
        Some(true)
    }
}

impl Drop for KvCachePool {
    fn drop(&mut self) {
        self.clear();
    }
}

#[cfg(test)]
#[path = "kv_pool_tests.rs"]
mod tests;
