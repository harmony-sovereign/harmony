//! Distributed KV cache state machines:
//! - [`PrefixKvCache`]: rolling FNV-1a chain-hashed block store in
//!   compressed [`TurboQuantBatch`] format with byte-bounded LRU eviction.
//! - [`KvCacheManager`]: per-session sequence offset and capacity tracker.

use crate::Result;
use protocol::{
    compute_kv_block_chain_hashes, kv_bloom_from_hashes, DraftId, SessionId, TurboQuantBatch,
};
use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

/// Matched prefix blocks returned by [`PrefixKvCache::match_prefix`].
#[derive(Debug, Clone, Default)]
pub struct PrefixCacheMatch {
    pub matched_tokens: usize,
    /// Per-block vector of `(K, V)` batches across each hosted layer.
    pub blocks: Vec<Vec<(TurboQuantBatch, TurboQuantBatch)>>,
}

#[derive(Debug, Clone)]
struct PrefixBlockEntry {
    chain_hash: u64,
    layers: Vec<(TurboQuantBatch, TurboQuantBatch)>,
    byte_size: usize,
}

impl Drop for PrefixBlockEntry {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        for (k, v) in &mut self.layers {
            k.norms_f16.zeroize();
            k.qjl_scales_u8.zeroize();
            v.norms_f16.zeroize();
            v.qjl_scales_u8.zeroize();
        }
    }
}

/// Content-addressed rolling-hash Prefix KV Cache storing `16`- or `32`-token
/// K/V blocks in compressed [`TurboQuantBatch`] format with byte-bounded LRU eviction.
pub struct PrefixKvCache {
    block_tokens: usize,
    max_bytes: usize,
    stored_bytes: usize,
    evictions: u64,
    lru: VecDeque<PrefixBlockEntry>,
}

impl PrefixKvCache {
    pub fn new(block_tokens: usize, max_bytes: usize) -> Self {
        Self {
            block_tokens: block_tokens.max(1),
            max_bytes,
            stored_bytes: 0,
            evictions: 0,
            lru: VecDeque::new(),
        }
    }

    pub fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    pub fn stored_bytes(&self) -> usize {
        self.stored_bytes
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Return a 1024-bit (`16 x u64`) `KVCompass` Bloom filter of active cached blocks and block size.
    pub fn prefix_kv_bloom(&self) -> (Vec<u64>, u16) {
        if self.lru.is_empty() {
            return (Vec::new(), 0);
        }
        let hashes: Vec<u64> = self.lru.iter().map(|e| e.chain_hash).collect();
        (kv_bloom_from_hashes(&hashes), self.block_tokens as u16)
    }

    /// Insert consecutive full-block `(K, V)` batches starting from token offset `0`.
    pub fn insert_prefix_blocks(
        &mut self,
        vocab_fingerprint: u64,
        tokens: &[u32],
        block_layers: &[Vec<(TurboQuantBatch, TurboQuantBatch)>],
    ) {
        if self.max_bytes == 0 {
            return;
        }
        let max_blocks = (tokens.len() / self.block_tokens).min(block_layers.len());
        let hashes = compute_kv_block_chain_hashes(
            vocab_fingerprint,
            self.block_tokens,
            &tokens[..max_blocks * self.block_tokens],
        );

        for (layers, chain_hash) in block_layers.iter().take(max_blocks).zip(hashes) {
            let byte_size: usize = layers
                .iter()
                .map(|(k, v)| k.wire_bytes() + v.wire_bytes())
                .sum();
            if byte_size > self.max_bytes {
                return;
            }

            if let Some(pos) = self.lru.iter().position(|e| e.chain_hash == chain_hash) {
                if let Some(removed) = self.lru.remove(pos) {
                    self.stored_bytes = self.stored_bytes.saturating_sub(removed.byte_size);
                }
            }

            while self.stored_bytes + byte_size > self.max_bytes {
                let Some(oldest) = self.lru.pop_front() else {
                    break;
                };
                self.stored_bytes = self.stored_bytes.saturating_sub(oldest.byte_size);
                self.evictions += 1;
            }

            self.stored_bytes += byte_size;
            self.lru.push_back(PrefixBlockEntry {
                chain_hash,
                layers: layers.clone(),
                byte_size,
            });
        }
    }

    /// Match the longest prefix of complete blocks in `tokens`, always leaving at
    /// least 1 trailing token uncached so the caller can compute output activations/logits.
    pub fn match_prefix(&mut self, vocab_fingerprint: u64, tokens: &[u32]) -> PrefixCacheMatch {
        if tokens.len() <= self.block_tokens {
            return PrefixCacheMatch::default();
        }
        let max_blocks = (tokens.len() - 1) / self.block_tokens;
        let hashes = compute_kv_block_chain_hashes(
            vocab_fingerprint,
            self.block_tokens,
            &tokens[..max_blocks * self.block_tokens],
        );
        let mut blocks = Vec::new();

        for chain_hash in hashes {
            let Some(pos) = self.lru.iter().position(|e| e.chain_hash == chain_hash) else {
                break;
            };
            let Some(entry) = self.lru.remove(pos) else {
                break;
            };
            blocks.push(entry.layers.clone());
            self.lru.push_back(entry);
        }

        let matched_tokens = blocks.len() * self.block_tokens;
        PrefixCacheMatch {
            matched_tokens,
            blocks,
        }
    }
}

/// Default upper bound on total sequence positions per session when model `max_position_embeddings` is larger or unset.
pub const DEFAULT_MAX_CONTEXT_LEN: u32 = protocol::MAX_WIRE_SEQ_LEN;
/// Default resident KV-cache byte budget (`512 MiB`) when no node RAM/VRAM pledge is provided.
pub const DEFAULT_MAX_KV_CACHE_BYTES: u64 = 512 * 1024 * 1024;
/// Conservative per-token KV estimate (`64 KiB`) used when exact per-layer tensor byte counts are unavailable.
pub const DEFAULT_KV_BYTES_PER_TOKEN: u64 = 64 * 1024;

/// Ring-buffer session state tracker for distributed KV cache.
pub struct KvCacheManager {
    sessions: HashMap<SessionId, SessionKvCache>,
    settled_drafts: HashMap<SessionId, (DraftId, u32)>,
    max_sessions: usize,
    max_context_len: u32,
    max_kv_cache_bytes: u64,
    bytes_per_token_estimate: u64,
    resident_kv_bytes: u64,
}

struct SessionKvCache {
    sequence_offset: u32,
    max_capacity: u32,
    approx_bytes: u64,
    last_touched: Instant,
}

impl Default for KvCacheManager {
    fn default() -> Self {
        Self::new()
    }
}

impl KvCacheManager {
    pub fn new() -> Self {
        Self::with_limits(
            crate::candle_backend::MAX_SESSIONS,
            DEFAULT_MAX_CONTEXT_LEN,
            DEFAULT_MAX_KV_CACHE_BYTES,
        )
    }

    /// Construct a [`KvCacheManager`] with explicit session, context-length, and byte-budget caps.
    pub fn with_limits(max_sessions: usize, max_context_len: u32, max_kv_cache_bytes: u64) -> Self {
        Self {
            sessions: HashMap::new(),
            settled_drafts: HashMap::new(),
            max_sessions: max_sessions.max(1),
            max_context_len: max_context_len.max(1),
            max_kv_cache_bytes: max_kv_cache_bytes.max(1),
            bytes_per_token_estimate: DEFAULT_KV_BYTES_PER_TOKEN,
            resident_kv_bytes: 0,
        }
    }

    /// Update the active `max_context_len` and `max_kv_cache_bytes` budget.
    pub fn set_limits(&mut self, max_context_len: u32, max_kv_cache_bytes: u64) {
        self.max_context_len = max_context_len.max(1);
        self.max_kv_cache_bytes = max_kv_cache_bytes.max(1);
        for cache in self.sessions.values_mut() {
            cache.max_capacity = cache.max_capacity.min(self.max_context_len);
        }
    }

    /// Override the per-token byte estimate used for approximate resident KV accounting.
    pub fn set_bytes_per_token_estimate(&mut self, bytes_per_token: u64) {
        self.bytes_per_token_estimate = bytes_per_token.max(1);
    }

    pub fn max_context_len(&self) -> u32 {
        self.max_context_len
    }

    pub fn max_kv_cache_bytes(&self) -> u64 {
        self.max_kv_cache_bytes
    }

    pub fn resident_kv_bytes(&self) -> u64 {
        self.resident_kv_bytes
    }

    /// Validate `offset + seq_len <= self.max_context_len` using checked arithmetic.
    pub fn validate_request_bounds(
        &self,
        offset: u32,
        seq_len: u32,
    ) -> std::result::Result<(), protocol::ProtocolError> {
        let end = offset.checked_add(seq_len).ok_or_else(|| {
            protocol::ProtocolError::InvalidActivation(format!(
                "sequence_offset {offset} + seq_len {seq_len} overflows u32"
            ))
        })?;
        if end > self.max_context_len {
            return Err(protocol::ProtocolError::InvalidActivation(format!(
                "positions {offset}..{end} exceed max_context_len {}",
                self.max_context_len
            )));
        }
        Ok(())
    }

    /// Evict least-recently-used idle sessions (excluding `protected`) until both
    /// `sessions.len() <= max_sessions` and `resident_kv_bytes <= max_kv_cache_bytes`.
    pub fn evict_lru_if_needed(&mut self, protected: Option<SessionId>) -> Vec<SessionId> {
        let mut evicted = Vec::new();
        while self.sessions.len() > self.max_sessions
            || self.resident_kv_bytes > self.max_kv_cache_bytes
        {
            let Some(victim) = self
                .sessions
                .iter()
                .filter(|(&id, _)| Some(id) != protected)
                .min_by_key(|(&id, cache)| (cache.last_touched, id.0))
                .map(|(&id, _)| id)
            else {
                break;
            };
            if let Some(removed) = self.sessions.remove(&victim) {
                self.resident_kv_bytes =
                    self.resident_kv_bytes.saturating_sub(removed.approx_bytes);
            }
            self.settled_drafts.remove(&victim);
            evicted.push(victim);
        }
        evicted
    }

    /// Record exact or updated approximate KV bytes for `session_id`.
    pub fn update_session_bytes(&mut self, session_id: SessionId, approx_bytes: u64) {
        if let Some(cache) = self.sessions.get_mut(&session_id) {
            self.resident_kv_bytes = self
                .resident_kv_bytes
                .saturating_sub(cache.approx_bytes)
                .saturating_add(approx_bytes);
            cache.approx_bytes = approx_bytes;
        }
    }

    /// Create or retrieve session KV cache, returning `(effective_cap, evicted_lru_sessions)`.
    pub fn get_or_create_with_evictions(
        &mut self,
        session_id: SessionId,
        capacity: u32,
    ) -> Result<(u32, Vec<SessionId>)> {
        let effective_cap = capacity.min(self.max_context_len);
        let mut evicted = Vec::new();
        if !self.sessions.contains_key(&session_id) {
            while self.sessions.len() >= self.max_sessions {
                let Some(victim) = self
                    .sessions
                    .iter()
                    .min_by_key(|(&id, cache)| (cache.last_touched, id.0))
                    .map(|(&id, _)| id)
                else {
                    break;
                };
                if let Some(removed) = self.sessions.remove(&victim) {
                    self.resident_kv_bytes =
                        self.resident_kv_bytes.saturating_sub(removed.approx_bytes);
                }
                self.settled_drafts.remove(&victim);
                evicted.push(victim);
            }
            self.sessions.insert(
                session_id,
                SessionKvCache {
                    sequence_offset: 0,
                    max_capacity: effective_cap,
                    approx_bytes: 0,
                    last_touched: Instant::now(),
                },
            );
        } else if let Some(cache) = self.sessions.get_mut(&session_id) {
            cache.last_touched = Instant::now();
        }
        Ok((effective_cap, evicted))
    }

    /// Create or retrieve session KV cache.
    pub fn get_or_create(&mut self, session_id: SessionId, capacity: u32) -> Result<u32> {
        let (cap, _) = self.get_or_create_with_evictions(session_id, capacity)?;
        Ok(cap)
    }

    /// Append to KV cache (increment sequence offset). Fails if the session's
    /// capacity or `max_context_len` would be exceeded.
    pub fn append(&mut self, session_id: SessionId, num_tokens: u32) -> Result<u32> {
        let bpt = self.bytes_per_token_estimate;
        let max_ctx = self.max_context_len;
        if let Some(cache) = self.sessions.get_mut(&session_id) {
            let new_offset = cache
                .sequence_offset
                .checked_add(num_tokens)
                .ok_or_else(|| {
                    crate::ComputeError::KvCacheError(format!(
                        "session {:?} sequence_offset {} + {num_tokens} overflows u32",
                        session_id, cache.sequence_offset
                    ))
                })?;
            let limit = cache.max_capacity.min(max_ctx);
            if new_offset > limit {
                return Err(crate::ComputeError::KvCacheError(format!(
                    "session {:?} would exceed capacity {limit} ({new_offset} tokens)",
                    session_id
                )));
            }
            cache.sequence_offset = new_offset;
            let new_bytes = u64::from(new_offset).saturating_mul(bpt);
            self.resident_kv_bytes = self
                .resident_kv_bytes
                .saturating_sub(cache.approx_bytes)
                .saturating_add(new_bytes);
            cache.approx_bytes = new_bytes;
            cache.last_touched = Instant::now();
            Ok(cache.sequence_offset)
        } else {
            Err(crate::ComputeError::KvCacheError(format!(
                "Session {:?} not found",
                session_id
            )))
        }
    }

    /// Evict KV cache entries before offset.
    pub fn evict_before(&mut self, session_id: SessionId, offset: u32) -> Result<()> {
        let bpt = self.bytes_per_token_estimate;
        if let Some(cache) = self.sessions.get_mut(&session_id) {
            if offset < cache.sequence_offset {
                cache.sequence_offset = offset;
                let new_bytes = u64::from(offset).saturating_mul(bpt);
                self.resident_kv_bytes = self
                    .resident_kv_bytes
                    .saturating_sub(cache.approx_bytes)
                    .saturating_add(new_bytes);
                cache.approx_bytes = new_bytes;
            }
            cache.last_touched = Instant::now();
            Ok(())
        } else {
            Err(crate::ComputeError::KvCacheError(format!(
                "Session {:?} not found",
                session_id
            )))
        }
    }

    /// Remove session (cleanup after inference complete).
    pub fn remove_session(&mut self, session_id: SessionId) -> Result<()> {
        if let Some(removed) = self.sessions.remove(&session_id) {
            self.resident_kv_bytes = self.resident_kv_bytes.saturating_sub(removed.approx_bytes);
        }
        self.settled_drafts.remove(&session_id);
        Ok(())
    }

    /// Apply `committed_kv_len` iff `draft_id` has not yet been settled for `session_id`.
    /// Returns `Ok(true)` if this `draft_id` (or a newer one) was already settled (idempotent no-op).
    pub fn settle_draft_idempotent(
        &mut self,
        session_id: SessionId,
        draft_id: DraftId,
        committed_kv_len: u32,
    ) -> Result<bool> {
        if let Some(&(last_draft_id, _)) = self.settled_drafts.get(&session_id) {
            if draft_id <= last_draft_id {
                return Ok(true);
            }
        }
        let bpt = self.bytes_per_token_estimate;
        let max_ctx = self.max_context_len;
        let Some(cache) = self.sessions.get_mut(&session_id) else {
            return Err(crate::ComputeError::KvCacheError(format!(
                "Session {:?} not found",
                session_id
            )));
        };
        let limit = cache.max_capacity.min(max_ctx);
        if committed_kv_len > limit {
            return Err(crate::ComputeError::KvCacheError(format!(
                "session {:?} committed_kv_len {committed_kv_len} exceeds capacity {limit}",
                session_id
            )));
        }
        cache.sequence_offset = committed_kv_len;
        let new_bytes = u64::from(committed_kv_len).saturating_mul(bpt);
        self.resident_kv_bytes = self
            .resident_kv_bytes
            .saturating_sub(cache.approx_bytes)
            .saturating_add(new_bytes);
        cache.approx_bytes = new_bytes;
        cache.last_touched = Instant::now();
        self.settled_drafts
            .insert(session_id, (draft_id, committed_kv_len));
        Ok(false)
    }

    pub fn session_count(&self) -> usize {
        self.sessions.len()
    }

    /// Return all currently active session identifiers.
    pub fn active_session_ids(&self) -> Vec<SessionId> {
        self.sessions.keys().copied().collect()
    }

    /// Mark a session as recently used.
    pub fn touch(&mut self, session_id: SessionId) -> Result<()> {
        let cache = self.sessions.get_mut(&session_id).ok_or_else(|| {
            crate::ComputeError::KvCacheError(format!("Session {:?} not found", session_id))
        })?;
        cache.last_touched = Instant::now();
        Ok(())
    }

    /// Sessions idle for at least `ttl`.
    pub fn stale_sessions(&self, ttl: Duration) -> Vec<SessionId> {
        self.sessions
            .iter()
            .filter_map(|(id, cache)| (cache.last_touched.elapsed() >= ttl).then_some(*id))
            .collect()
    }

    /// Get current sequence offset.
    pub fn current_offset(&self, session_id: SessionId) -> Result<u32> {
        self.sessions
            .get(&session_id)
            .map(|c| c.sequence_offset)
            .ok_or_else(|| {
                crate::ComputeError::KvCacheError(format!("Session {:?} not found", session_id))
            })
    }
}

#[cfg(test)]
#[path = "cache_tests.rs"]
mod tests;
