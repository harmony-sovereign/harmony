//! Byte-bounded GPU VRAM expert cache pool (`C2`).
//!
//! Provides [`BoundedGpuExpertPool`] implementing [`ExpertCacheStore`] and
//! [`ExpertCacheView`] with checked byte accounting, monotonic LRU eviction,
//! and OOM reclamation, completely decoupled from CUDA/hardware types.

use std::collections::HashMap;

/// Composite key identifying a routed MoE expert within a model slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExpertKey {
    /// Zero-based decoder layer index.
    pub layer_idx: u16,
    /// Zero-based routed expert index within the layer.
    pub expert_idx: u16,
}

impl ExpertKey {
    /// Construct a new [`ExpertKey`].
    pub const fn new(layer_idx: u16, expert_idx: u16) -> Self {
        Self {
            layer_idx,
            expert_idx,
        }
    }
}

/// Outcome of inserting an expert into [`BoundedGpuExpertPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheInsertOutcome {
    /// Expert was inserted into the pool, possibly after evicting colder entries.
    Inserted {
        evicted_count: usize,
        evicted_bytes: u64,
    },
    /// Expert was already present in the pool and its weight/LRU timestamp were refreshed.
    UpdatedExisting,
    /// Expert byte footprint exceeds the pool's total capacity (or capacity is zero).
    SkippedOversized {
        expert_bytes: u64,
        capacity_bytes: u64,
    },
    /// Checked byte arithmetic overflowed `u64`.
    SkippedOverflow,
}

/// Summary of bytes and entries reclaimed by an LRU or OOM eviction pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EvictionReport {
    /// Number of expert entries evicted.
    pub evicted_count: usize,
    /// Total VRAM bytes reclaimed.
    pub evicted_bytes: u64,
    /// Pool `used_bytes` after eviction.
    pub remaining_used_bytes: u64,
}

/// Runtime counters and capacity telemetry for [`BoundedGpuExpertPool`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GpuExpertCacheStats {
    pub used_bytes: u64,
    pub capacity_bytes: u64,
    pub entry_count: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub promotions: u64,
    pub oom_recoveries: u64,
}

/// Read-only view of GPU expert cache residency and LRU victim state for placement policies.
pub trait ExpertCacheView: Send + Sync {
    /// Returns `true` if `(layer, expert)` is currently resident in the GPU cache.
    fn contains_gpu(&self, layer: u16, expert: u16) -> bool;
    /// Current bytes occupied by resident GPU experts.
    fn used_bytes(&self) -> u64;
    /// Maximum byte budget of the GPU expert pool.
    fn capacity_bytes(&self) -> u64;
    /// Remaining unallocated bytes (`capacity_bytes - used_bytes`).
    fn free_bytes(&self) -> u64;
    /// Number of resident experts in the pool.
    fn entry_count(&self) -> usize;
    /// Returns the least-recently-used resident expert key and its EWMA score, if non-empty.
    fn lru_victim_ewma(&self) -> Option<(ExpertKey, f64)>;
}

/// Byte-bounded GPU expert cache store interface.
pub trait ExpertCacheStore<W>: Send + Sync {
    /// Look up a resident expert on GPU, refreshing its LRU timestamp on hit.
    fn get_gpu(&mut self, layer: u16, expert: u16) -> Option<&W>;
    /// Insert or update an expert within `capacity_bytes`, evicting LRU entries as needed.
    fn insert_gpu_within_budget(
        &mut self,
        layer: u16,
        expert: u16,
        weight: W,
        bytes: u64,
    ) -> CacheInsertOutcome;
    /// Evict LRU entries until at least `target_free_bytes` are free (or pool is empty).
    fn evict_lru_bytes(&mut self, target_free_bytes: u64) -> EvictionReport;
    /// Reclaim at least `min_reclaim_bytes` on CUDA/device OOM (clearing all if needed).
    fn clear_layer_or_all_on_oom(&mut self, min_reclaim_bytes: u64) -> EvictionReport;
    /// Return a snapshot of cache counters and byte usage.
    fn stats(&self) -> GpuExpertCacheStats;
}

/// Compute the global slice expert VRAM pool capacity using saturating subtraction.
pub fn compute_expert_pool_budget(
    clamped_usable_vram_bytes: u64,
    pinned_trunk_bytes: u64,
    kv_vram_reserve_bytes: u64,
    activation_workspace_reserve_bytes: u64,
) -> u64 {
    clamped_usable_vram_bytes
        .saturating_sub(pinned_trunk_bytes)
        .saturating_sub(kv_vram_reserve_bytes)
        .saturating_sub(activation_workspace_reserve_bytes)
}

#[derive(Debug, Clone)]
struct PoolEntry<W> {
    weight: W,
    bytes: u64,
    last_access_tick: u64,
    ewma_score: f64,
}

/// Slice-shared, byte-bounded LRU GPU expert cache pool.
#[derive(Debug)]
pub struct BoundedGpuExpertPool<W> {
    capacity_bytes: u64,
    used_bytes: u64,
    lru_clock: u64,
    entries: HashMap<ExpertKey, PoolEntry<W>>,
    hits: u64,
    misses: u64,
    evictions: u64,
    promotions: u64,
    oom_recoveries: u64,
}

impl<W> BoundedGpuExpertPool<W> {
    /// Construct a new [`BoundedGpuExpertPool`] with the given byte capacity.
    pub fn new(capacity_bytes: u64) -> Self {
        Self {
            capacity_bytes,
            used_bytes: 0,
            lru_clock: 0,
            entries: HashMap::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
            promotions: 0,
            oom_recoveries: 0,
        }
    }

    /// Update the stored EWMA score for a resident expert (if present).
    pub fn set_resident_ewma(&mut self, layer: u16, expert: u16, ewma: f64) {
        if let Some(entry) = self.entries.get_mut(&ExpertKey::new(layer, expert)) {
            entry.ewma_score = if ewma.is_finite() { ewma } else { 0.0 };
        }
    }

    /// Record an OOM recovery event in cache telemetry.
    pub fn record_oom_recovery(&mut self) {
        self.oom_recoveries = self.oom_recoveries.saturating_add(1);
    }

    fn next_tick(&mut self) -> u64 {
        self.lru_clock = self.lru_clock.wrapping_add(1);
        self.lru_clock
    }

    fn find_lru_victim(&self, exclude: Option<ExpertKey>) -> Option<ExpertKey> {
        self.entries
            .iter()
            .filter(|(k, _)| Some(**k) != exclude)
            .min_by_key(|(k, v)| (v.last_access_tick, *k))
            .map(|(k, _)| *k)
    }

    fn evict_one(&mut self, key: ExpertKey) -> u64 {
        if let Some(removed) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(removed.bytes);
            self.evictions = self.evictions.saturating_add(1);
            removed.bytes
        } else {
            0
        }
    }
}

impl<W: Send + Sync> ExpertCacheView for BoundedGpuExpertPool<W> {
    fn contains_gpu(&self, layer: u16, expert: u16) -> bool {
        self.entries.contains_key(&ExpertKey::new(layer, expert))
    }

    fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    fn free_bytes(&self) -> u64 {
        self.capacity_bytes.saturating_sub(self.used_bytes)
    }

    fn entry_count(&self) -> usize {
        self.entries.len()
    }

    fn lru_victim_ewma(&self) -> Option<(ExpertKey, f64)> {
        self.find_lru_victim(None)
            .and_then(|k| self.entries.get(&k).map(|e| (k, e.ewma_score)))
    }
}

impl<W: Send + Sync> ExpertCacheStore<W> for BoundedGpuExpertPool<W> {
    fn get_gpu(&mut self, layer: u16, expert: u16) -> Option<&W> {
        let key = ExpertKey::new(layer, expert);
        if self.entries.contains_key(&key) {
            let tick = self.next_tick();
            self.hits = self.hits.saturating_add(1);
            let entry = self.entries.get_mut(&key)?;
            entry.last_access_tick = tick;
            Some(&entry.weight)
        } else {
            self.misses = self.misses.saturating_add(1);
            None
        }
    }

    fn insert_gpu_within_budget(
        &mut self,
        layer: u16,
        expert: u16,
        weight: W,
        bytes: u64,
    ) -> CacheInsertOutcome {
        if self.capacity_bytes == 0 || bytes > self.capacity_bytes {
            return CacheInsertOutcome::SkippedOversized {
                expert_bytes: bytes,
                capacity_bytes: self.capacity_bytes,
            };
        }

        let key = ExpertKey::new(layer, expert);
        if let Some(old_bytes) = self.entries.get(&key).map(|e| e.bytes) {
            if bytes > old_bytes {
                let delta = bytes - old_bytes;
                while self
                    .used_bytes
                    .checked_add(delta)
                    .is_none_or(|new_used| new_used > self.capacity_bytes)
                {
                    let Some(victim) = self.find_lru_victim(Some(key)) else {
                        return CacheInsertOutcome::SkippedOverflow;
                    };
                    self.evict_one(victim);
                }
            }
            let tick = self.next_tick();
            let base = self.used_bytes.saturating_sub(old_bytes);
            let Some(new_used) = base.checked_add(bytes) else {
                return CacheInsertOutcome::SkippedOverflow;
            };
            self.used_bytes = new_used;
            if let Some(entry) = self.entries.get_mut(&key) {
                entry.weight = weight;
                entry.bytes = bytes;
                entry.last_access_tick = tick;
            }
            return CacheInsertOutcome::UpdatedExisting;
        }

        let mut evicted_count = 0usize;
        let mut evicted_bytes = 0u64;
        while self
            .used_bytes
            .checked_add(bytes)
            .is_none_or(|new_used| new_used > self.capacity_bytes)
        {
            let Some(victim) = self.find_lru_victim(None) else {
                return CacheInsertOutcome::SkippedOverflow;
            };
            evicted_bytes = evicted_bytes.saturating_add(self.evict_one(victim));
            evicted_count += 1;
        }

        let Some(new_used) = self.used_bytes.checked_add(bytes) else {
            return CacheInsertOutcome::SkippedOverflow;
        };
        let tick = self.next_tick();
        self.used_bytes = new_used;
        self.promotions = self.promotions.saturating_add(1);
        self.entries.insert(
            key,
            PoolEntry {
                weight,
                bytes,
                last_access_tick: tick,
                ewma_score: 0.0,
            },
        );
        CacheInsertOutcome::Inserted {
            evicted_count,
            evicted_bytes,
        }
    }

    fn evict_lru_bytes(&mut self, target_free_bytes: u64) -> EvictionReport {
        let mut evicted_count = 0usize;
        let mut evicted_bytes = 0u64;
        while self.free_bytes() < target_free_bytes {
            let Some(victim) = self.find_lru_victim(None) else {
                break;
            };
            evicted_bytes = evicted_bytes.saturating_add(self.evict_one(victim));
            evicted_count += 1;
        }
        EvictionReport {
            evicted_count,
            evicted_bytes,
            remaining_used_bytes: self.used_bytes,
        }
    }

    fn clear_layer_or_all_on_oom(&mut self, min_reclaim_bytes: u64) -> EvictionReport {
        let mut evicted_count = 0usize;
        let mut evicted_bytes = 0u64;
        while evicted_bytes < min_reclaim_bytes {
            let Some(victim) = self.find_lru_victim(None) else {
                break;
            };
            evicted_bytes = evicted_bytes.saturating_add(self.evict_one(victim));
            evicted_count += 1;
        }
        EvictionReport {
            evicted_count,
            evicted_bytes,
            remaining_used_bytes: self.used_bytes,
        }
    }

    fn stats(&self) -> GpuExpertCacheStats {
        GpuExpertCacheStats {
            used_bytes: self.used_bytes,
            capacity_bytes: self.capacity_bytes,
            entry_count: self.entries.len(),
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            promotions: self.promotions,
            oom_recoveries: self.oom_recoveries,
        }
    }
}
