use super::vram_cache::{
    compute_expert_pool_budget, BoundedGpuExpertPool, CacheInsertOutcome, ExpertCacheStore,
    ExpertCacheView, ExpertKey,
};

const MIB: u64 = 1024 * 1024;

#[test]
fn compute_expert_pool_budget_subtracts_reserves_with_saturation() {
    // T1: 7168 MiB budget - 504 MiB trunks - 512 MiB KV+workspace = 6152 MiB
    assert_eq!(
        compute_expert_pool_budget(7168 * MIB, 504 * MIB, 384 * MIB, 128 * MIB),
        6152 * MIB
    );
    // Saturates to 0 when reserves exceed usable VRAM.
    assert_eq!(
        compute_expert_pool_budget(512 * MIB, 400 * MIB, 200 * MIB, 64 * MIB),
        0
    );
}

#[test]
fn pool_enforces_strict_byte_cap_and_lru_eviction() {
    let expert_bytes = 3 * MIB;
    let mut pool = BoundedGpuExpertPool::new(7 * MIB); // Fits at most 2 experts (6 MiB <= 7 MiB)

    assert_eq!(
        pool.insert_gpu_within_budget(0, 10, "w10", expert_bytes),
        CacheInsertOutcome::Inserted {
            evicted_count: 0,
            evicted_bytes: 0,
        }
    );
    assert_eq!(
        pool.insert_gpu_within_budget(0, 20, "w20", expert_bytes),
        CacheInsertOutcome::Inserted {
            evicted_count: 0,
            evicted_bytes: 0,
        }
    );
    assert_eq!(pool.used_bytes(), 6 * MIB);
    assert_eq!(pool.free_bytes(), MIB);
    assert_eq!(pool.entry_count(), 2);

    // Touch (0, 10) so (0, 20) becomes the LRU victim.
    assert_eq!(pool.get_gpu(0, 10), Some(&"w10"));
    assert!(pool.contains_gpu(0, 20));
    assert_eq!(
        pool.lru_victim_ewma().map(|(k, _)| k),
        Some(ExpertKey::new(0, 20))
    );

    // Inserting (1, 30) must evict (0, 20), keeping used_bytes == 6 MiB <= 7 MiB.
    assert_eq!(
        pool.insert_gpu_within_budget(1, 30, "w30", expert_bytes),
        CacheInsertOutcome::Inserted {
            evicted_count: 1,
            evicted_bytes: expert_bytes,
        }
    );
    assert!(!pool.contains_gpu(0, 20));
    assert!(pool.contains_gpu(0, 10));
    assert!(pool.contains_gpu(1, 30));
    assert_eq!(pool.used_bytes(), 6 * MIB);

    // Updating existing key refreshes weight without double-counting bytes.
    assert_eq!(
        pool.insert_gpu_within_budget(0, 10, "w10_v2", expert_bytes),
        CacheInsertOutcome::UpdatedExisting
    );
    assert_eq!(pool.get_gpu(0, 10), Some(&"w10_v2"));
    assert_eq!(pool.used_bytes(), 6 * MIB);

    let stats = pool.stats();
    assert_eq!(stats.hits, 2);
    assert_eq!(stats.misses, 0);
    assert_eq!(stats.evictions, 1);
    assert_eq!(stats.promotions, 3);
}

#[test]
fn pool_handles_zero_capacity_oversized_and_overflow_without_evicting() {
    let mut zero_pool: BoundedGpuExpertPool<&str> = BoundedGpuExpertPool::new(0);
    assert_eq!(
        zero_pool.insert_gpu_within_budget(0, 0, "w0", 2 * MIB),
        CacheInsertOutcome::SkippedOversized {
            expert_bytes: 2 * MIB,
            capacity_bytes: 0,
        }
    );
    assert_eq!(zero_pool.used_bytes(), 0);
    assert_eq!(zero_pool.get_gpu(0, 0), None);
    assert_eq!(zero_pool.stats().misses, 1);

    let mut small_pool = BoundedGpuExpertPool::new(4 * MIB);
    assert_eq!(
        small_pool.insert_gpu_within_budget(0, 1, "w1", 2 * MIB),
        CacheInsertOutcome::Inserted {
            evicted_count: 0,
            evicted_bytes: 0,
        }
    );
    // Oversized expert must NOT evict existing (0, 1).
    assert_eq!(
        small_pool.insert_gpu_within_budget(0, 2, "w2", 5 * MIB),
        CacheInsertOutcome::SkippedOversized {
            expert_bytes: 5 * MIB,
            capacity_bytes: 4 * MIB,
        }
    );
    assert!(small_pool.contains_gpu(0, 1));
    assert_eq!(small_pool.used_bytes(), 2 * MIB);

    // Checked u64 overflow when updating existing key with huge byte count.
    let mut huge_pool = BoundedGpuExpertPool::new(u64::MAX);
    huge_pool.insert_gpu_within_budget(0, 0, "a", 100);
    assert_eq!(
        huge_pool.insert_gpu_within_budget(0, 1, "b", u64::MAX),
        CacheInsertOutcome::Inserted {
            evicted_count: 1,
            evicted_bytes: 100,
        }
    );
    // Direct u64 overflow when capacity == u64::MAX and existing + new > u64::MAX is prevented by eviction,
    // while evict_lru_bytes / clear_layer_or_all_on_oom reclaim cleanly.
    let oom_rep = huge_pool.clear_layer_or_all_on_oom(1);
    assert_eq!(oom_rep.evicted_count, 1);
    assert_eq!(oom_rep.remaining_used_bytes, 0);
}

#[test]
fn pool_evict_lru_bytes_and_oom_reclaim_exact_bytes() {
    let mut pool = BoundedGpuExpertPool::new(10 * MIB);
    for i in 0..4u16 {
        pool.insert_gpu_within_budget(0, i, i, 2 * MIB);
    }
    assert_eq!(pool.used_bytes(), 8 * MIB);
    assert_eq!(pool.free_bytes(), 2 * MIB);

    // Target 5 MiB free -> needs 3 MiB more -> evicts 2 entries (4 MiB) -> 6 MiB free.
    let rep = pool.evict_lru_bytes(5 * MIB);
    assert_eq!(rep.evicted_count, 2);
    assert_eq!(rep.evicted_bytes, 4 * MIB);
    assert_eq!(rep.remaining_used_bytes, 4 * MIB);
    assert!(!pool.contains_gpu(0, 0));
    assert!(!pool.contains_gpu(0, 1));
    assert!(pool.contains_gpu(0, 2));
    assert!(pool.contains_gpu(0, 3));

    pool.set_resident_ewma(0, 2, 0.75);
    assert_eq!(pool.lru_victim_ewma(), Some((ExpertKey::new(0, 2), 0.75)));

    pool.record_oom_recovery();
    let oom = pool.clear_layer_or_all_on_oom(10 * MIB);
    assert_eq!(oom.evicted_count, 2);
    assert_eq!(oom.evicted_bytes, 4 * MIB);
    assert_eq!(oom.remaining_used_bytes, 0);
    assert_eq!(pool.stats().oom_recoveries, 1);
}

#[test]
fn pool_update_existing_larger_evicts_lru_and_evict_past_capacity_drains_cleanly() {
    let mut pool = BoundedGpuExpertPool::new(6 * MIB);
    pool.insert_gpu_within_budget(0, 1, "a", 2 * MIB);
    pool.insert_gpu_within_budget(0, 2, "b", 3 * MIB);
    assert_eq!(pool.used_bytes(), 5 * MIB);

    // Growing (0, 2) from 3 MiB to 5 MiB must evict (0, 1) to stay <= 6 MiB.
    assert_eq!(
        pool.insert_gpu_within_budget(0, 2, "b_big", 5 * MIB),
        CacheInsertOutcome::UpdatedExisting
    );
    assert!(!pool.contains_gpu(0, 1));
    assert_eq!(pool.used_bytes(), 5 * MIB);

    // Requesting more free bytes than capacity drains the pool cleanly without looping.
    let rep = pool.evict_lru_bytes(10 * MIB);
    assert_eq!(rep.evicted_count, 1);
    assert_eq!(rep.remaining_used_bytes, 0);
}
