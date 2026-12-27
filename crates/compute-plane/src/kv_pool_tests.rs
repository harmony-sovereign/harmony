//! Tests for [`crate::kv_pool`] (`KvCachePool`, hard byte caps, rollback, zeroization, N-device isolation).

use super::*;
use protocol::{KvCacheConfig, KvCacheDType};
use std::sync::{Arc, Mutex};
use std::thread;

fn sample_kv(tok: usize, n_heads: usize, head_dim: usize, salt: f32) -> (Vec<f32>, Vec<f32>) {
    let len = n_heads * head_dim;
    let k = (0..len)
        .map(|i| (((tok * 17 + i) % 53) as f32 / 53.0 - 0.5) * 4.0 + salt)
        .collect();
    let v = (0..len)
        .map(|i| (((tok * 31 + i) % 61) as f32 / 61.0 - 0.5) * 3.0 - salt)
        .collect();
    (k, v)
}

#[test]
fn validates_geometry_overflow_and_byte_caps() {
    let bad_cfg = KvCacheConfig::new(KvCacheDType::Q8_0, KvCacheDType::F16, 1024 * 1024, 64);
    assert!(KvCachePool::new("cuda:0", 4, 2, 80, bad_cfg, 8).is_err());

    let ok_cfg = KvCacheConfig::new(KvCacheDType::Q8_0, KvCacheDType::Q4_0, 1024 * 1024, 64);
    assert!(KvCachePool::new("cpu", 0, 2, 64, ok_cfg, 8).is_err());
    assert!(KvCachePool::new("cpu", 4, 0, 64, ok_cfg, 8).is_err());
    assert!(KvCachePool::new("cpu", usize::MAX, 2, 64, ok_cfg, 8).is_err());

    let tiny_cfg = KvCacheConfig::new(KvCacheDType::F16, KvCacheDType::F16, 16, 64);
    assert!(KvCachePool::new("cpu", 4, 2, 64, tiny_cfg, 8).is_err());
}

#[test]
fn rollback_truncation_matches_pre_draft_state_and_zeroizes_tail() {
    for (k_dt, v_dt) in [
        (KvCacheDType::F16, KvCacheDType::F16),
        (KvCacheDType::Q8_0, KvCacheDType::Q8_0),
        (KvCacheDType::Q4_0, KvCacheDType::Q4_0),
        (KvCacheDType::Q8_0, KvCacheDType::Q4_0),
    ] {
        let cfg = KvCacheConfig::new(k_dt, v_dt, 4 * 1024 * 1024, 32);
        let mut pool = KvCachePool::new("cuda:0", 2, 2, 64, cfg, 4).unwrap();

        for tok in 0..5 {
            for layer in 0..2 {
                let (k, v) = sample_kv(tok, 2, 64, layer as f32 * 0.1);
                pool.append_token_kv(1, layer, tok, &k, &v).unwrap();
            }
        }
        pool.commit_session_len(1, 5).unwrap();

        let snap_k0 = pool.read_raw_layer_bytes(1, 0).unwrap().0.to_vec();
        let snap_v1 = pool.read_raw_layer_bytes(1, 1).unwrap().1.to_vec();

        for tok in 5..9 {
            for layer in 0..2 {
                let (k, v) = sample_kv(tok, 2, 64, 9.9);
                pool.append_token_kv(1, layer, tok, &k, &v).unwrap();
            }
        }
        pool.commit_session_len(1, 9).unwrap();
        assert_eq!(pool.session_len(1), 9);

        pool.truncate_to(1, 5).unwrap();
        assert_eq!(pool.session_len(1), 5);

        let (k0_after, _) = pool.read_raw_layer_bytes(1, 0).unwrap();
        let (_, v1_after) = pool.read_raw_layer_bytes(1, 1).unwrap();
        assert_eq!(k0_after, snap_k0.as_slice());
        assert_eq!(v1_after, snap_v1.as_slice());
        assert_eq!(pool.inspect_session_tail_is_zero(1), Some(true));

        let (k5, v5) = sample_kv(55, 2, 64, 0.2);
        pool.append_token_kv(1, 0, 5, &k5, &v5).unwrap();
        pool.commit_session_len(1, 6).unwrap();
        let mut k_out = vec![0.0f32; 6 * 2 * 64];
        let mut v_out = vec![0.0f32; 6 * 2 * 64];
        pool.read_kv_range(1, 0, 0, 6, &mut k_out, &mut v_out)
            .unwrap();
        assert!(k_out.iter().all(|x| x.is_finite()));
        assert!(v_out.iter().all(|x| x.is_finite()));
    }
}

#[test]
fn eviction_and_drop_zeroize_backing_slabs_and_enforce_hard_cap() {
    // 2 layers * 2 heads * 64 dim * Q8_0 (68B per head * 2 = 272B per tok * 2 layers = 544B/tok).
    // 8 tokens => 4352B per session. With max_bytes = 6000, only 1 session fits -> LRU evicts!
    let cfg = KvCacheConfig::new(KvCacheDType::Q8_0, KvCacheDType::Q8_0, 6000, 8);
    let mut pool = KvCachePool::new("cuda:1", 2, 2, 64, cfg, 4).unwrap();

    let (k, v) = sample_kv(0, 2, 64, 1.0);
    pool.append_token_kv(10, 0, 0, &k, &v).unwrap();
    pool.commit_session_len(10, 1).unwrap();
    assert_eq!(pool.active_sessions(), 1);
    assert!(pool.allocated_bytes() <= 6000);

    pool.append_token_kv(20, 0, 0, &k, &v).unwrap();
    pool.commit_session_len(20, 1).unwrap();
    assert_eq!(pool.active_sessions(), 1);
    assert_eq!(pool.session_len(10), 0);
    assert_eq!(pool.session_len(20), 1);
    assert_eq!(pool.stats().evictions, 1);

    assert!(pool.evict_session(20));
    assert!(!pool.evict_session(20));
    assert_eq!(pool.active_sessions(), 0);
    assert_eq!(pool.allocated_bytes(), 0);

    let mut slab = ZeroizedByteSlab::new_zeroed(128);
    slab.as_mut_slice().fill(0xAA);
    slab.zeroize_range(32, 96);
    assert!(slab.as_slice()[..32].iter().all(|&b| b == 0xAA));
    assert!(slab.as_slice()[32..96].iter().all(|&b| b == 0));
    assert!(slab.as_slice()[96..].iter().all(|&b| b == 0xAA));
    slab.zeroize_all();
    assert!(slab.as_slice().iter().all(|&b| b == 0));
}

#[test]
fn n_device_isolation_and_concurrent_session_lifecycle() {
    for device_count in [4usize, 10] {
        let pools: Vec<Arc<Mutex<KvCachePool>>> = (0..device_count)
            .map(|idx| {
                let dtype = match idx % 3 {
                    0 => KvCacheDType::F16,
                    1 => KvCacheDType::Q8_0,
                    _ => KvCacheDType::Q4_0,
                };
                let cfg = KvCacheConfig::new(dtype, dtype, 1024 * 1024, 16);
                Arc::new(Mutex::new(
                    KvCachePool::new(format!("device:{idx}"), 2, 2, 64, cfg, 8).unwrap(),
                ))
            })
            .collect();

        let handles: Vec<_> = pools
            .iter()
            .enumerate()
            .map(|(dev_idx, pool)| {
                let pool = Arc::clone(pool);
                thread::spawn(move || {
                    let mut guard = pool.lock().unwrap();
                    assert_eq!(guard.device_id(), format!("device:{dev_idx}"));
                    for sess in 1u64..=3 {
                        for tok in 0..4 {
                            let (k, v) = sample_kv(tok, 2, 64, dev_idx as f32);
                            guard.append_token_kv(sess, 0, tok, &k, &v).unwrap();
                            guard.append_token_kv(sess, 1, tok, &k, &v).unwrap();
                        }
                        guard.commit_session_len(sess, 4).unwrap();
                    }
                    guard.truncate_to(2, 2).unwrap();
                    assert_eq!(guard.session_len(2), 2);
                    assert!(guard.evict_session(1));
                    assert_eq!(guard.active_sessions(), 2);
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }
    }
}

#[test]
fn error_paths_edge_cases_and_max_sessions_eviction() {
    let cfg = KvCacheConfig::new(KvCacheDType::Q8_0, KvCacheDType::Q4_0, 1024 * 1024, 8);
    let mut pool = KvCachePool::new("cpu", 2, 2, 64, cfg, 1).unwrap();
    assert_eq!(pool.config(), cfg);
    assert_eq!(pool.slot_capacity_tokens(), 8);

    let (k, v) = sample_kv(0, 2, 64, 0.25);
    assert!(pool.append_token_kv(1, 2, 0, &k, &v).is_err());
    assert!(pool.append_token_kv(1, 0, 8, &k, &v).is_err());
    assert!(pool.append_token_kv(1, 0, 0, &k[..4], &v).is_err());
    assert!(pool.append_token_kv(1, 0, 0, &k, &v[..4]).is_err());
    assert!(pool.commit_session_len(1, 9).is_err());
    assert!(pool.commit_session_len(999, 1).is_ok());

    pool.append_token_kv(1, 0, 0, &k, &v).unwrap();
    pool.append_token_kv(1, 1, 0, &k, &v).unwrap();
    pool.commit_session_len(1, 1).unwrap();

    // max_sessions = 1 forces eviction of session 1 when session 2 arrives.
    pool.append_token_kv(2, 0, 0, &k, &v).unwrap();
    pool.commit_session_len(2, 1).unwrap();
    assert_eq!(pool.active_sessions(), 1);
    assert_eq!(pool.session_len(1), 0);

    // read_kv_range error paths.
    let mut k_out = vec![0.0f32; 2 * 64];
    let mut v_out = vec![0.0f32; 2 * 64];
    assert!(pool
        .read_kv_range(2, 2, 0, 1, &mut k_out, &mut v_out)
        .is_err());
    assert!(pool
        .read_kv_range(999, 0, 0, 1, &mut k_out, &mut v_out)
        .is_err());
    assert!(pool
        .read_kv_range(2, 0, 0, 2, &mut k_out, &mut v_out)
        .is_err());
    assert!(pool
        .read_kv_range(2, 0, 1, 0, &mut k_out, &mut v_out)
        .is_err());
    assert!(pool
        .read_kv_range(2, 0, 0, 1, &mut k_out[..2], &mut v_out)
        .is_err());
    assert!(pool
        .read_kv_range(2, 0, 0, 1, &mut k_out, &mut v_out[..2])
        .is_err());

    // truncate_to edge cases: unknown session, pos >= len, pos == 0.
    assert!(pool.truncate_to(999, 1).is_ok());
    assert!(pool.truncate_to(2, 5).is_ok());
    assert!(pool.truncate_to(2, 0).is_ok());
    assert_eq!(pool.active_sessions(), 0);

    // read_raw_layer_bytes / inspect_session_tail_is_zero edge cases.
    assert!(pool.read_raw_layer_bytes(2, 0).is_none());
    assert!(pool.read_raw_layer_bytes(2, 2).is_none());
    assert!(pool.inspect_session_tail_is_zero(2).is_none());

    // zeroize_range with inverted bounds is a safe no-op.
    let mut slab = ZeroizedByteSlab::new_zeroed(16);
    slab.as_mut_slice().fill(0x55);
    slab.zeroize_range(10, 4);
    assert!(slab.as_slice().iter().all(|&b| b == 0x55));

    // inspect_session_tail_is_zero detects non-zero tail bytes in K or V.
    pool.append_token_kv(3, 0, 0, &k, &v).unwrap();
    pool.commit_session_len(3, 1).unwrap();
    assert_eq!(pool.inspect_session_tail_is_zero(3), Some(true));
    let k_tail_idx = pool.k_layer_stride - 1;
    pool.sessions.get_mut(&3).unwrap().k_slab.as_mut_slice()[k_tail_idx] = 0xAA;
    assert_eq!(pool.inspect_session_tail_is_zero(3), Some(false));
    pool.sessions.get_mut(&3).unwrap().k_slab.as_mut_slice()[k_tail_idx] = 0;
    let v_tail_idx = pool.v_layer_stride - 1;
    pool.sessions.get_mut(&3).unwrap().v_slab.as_mut_slice()[v_tail_idx] = 0xBB;

    assert_eq!(pool.inspect_session_tail_is_zero(3), Some(false));
    assert!(SessionSlot::allocate(usize::MAX, 10, 4).is_err());
    assert!(SessionSlot::allocate(10, usize::MAX, 4).is_err());
}

#[test]
fn savings_metrics_reflect_q8_and_q4_reductions() {
    let cfg_q8 = KvCacheConfig::new(KvCacheDType::Q8_0, KvCacheDType::Q8_0, 1024 * 1024, 16);
    let mut pool_q8 = KvCachePool::new("cpu", 2, 2, 64, cfg_q8, 2).unwrap();
    let (k, v) = sample_kv(0, 2, 64, 0.5);
    pool_q8.append_token_kv(1, 0, 0, &k, &v).unwrap();
    pool_q8.append_token_kv(1, 1, 0, &k, &v).unwrap();
    pool_q8.commit_session_len(1, 1).unwrap();
    let stats_q8 = pool_q8.stats();
    assert!(stats_q8.active_used_bytes < stats_q8.active_fp16_equivalent_bytes);

    let cfg_q4 = KvCacheConfig::new(KvCacheDType::Q4_0, KvCacheDType::Q4_0, 1024 * 1024, 16);
    let mut pool_q4 = KvCachePool::new("cpu", 2, 2, 64, cfg_q4, 2).unwrap();
    pool_q4.append_token_kv(1, 0, 0, &k, &v).unwrap();
    pool_q4.append_token_kv(1, 1, 0, &k, &v).unwrap();
    pool_q4.commit_session_len(1, 1).unwrap();
    let stats_q4 = pool_q4.stats();
    assert!(stats_q4.active_used_bytes < stats_q8.active_used_bytes);
}
