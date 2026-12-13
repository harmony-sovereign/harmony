use super::*;
use std::time::{Duration, Instant};

#[test]
fn test_kv_cache_manager_basic() {
    let mut manager = KvCacheManager::new();
    let session_id = SessionId(1);

    manager.get_or_create(session_id, 1024).unwrap();
    manager.append(session_id, 10).unwrap();

    let offset = manager.current_offset(session_id).unwrap();
    assert_eq!(offset, 10);
}

#[test]
fn test_kv_cache_eviction() {
    let mut manager = KvCacheManager::new();
    let session_id = SessionId(1);

    manager.get_or_create(session_id, 1024).unwrap();
    manager.append(session_id, 20).unwrap();
    manager.evict_before(session_id, 10).unwrap();

    let offset = manager.current_offset(session_id).unwrap();
    assert_eq!(offset, 10);
}

#[test]
fn test_kv_cache_capacity_is_enforced() {
    let mut manager = KvCacheManager::new();
    let session_id = SessionId(1);

    manager.get_or_create(session_id, 16).unwrap();
    manager.append(session_id, 16).unwrap();
    assert!(manager.append(session_id, 1).is_err());
    assert_eq!(manager.current_offset(session_id).unwrap(), 16);

    manager.evict_before(session_id, 8).unwrap();
    assert_eq!(manager.append(session_id, 8).unwrap(), 16);
}

#[test]
fn test_kv_cache_session_cleanup() {
    let mut manager = KvCacheManager::new();
    let session_id = SessionId(1);

    manager.get_or_create(session_id, 1024).unwrap();
    manager.remove_session(session_id).unwrap();

    let result = manager.current_offset(session_id);
    assert!(result.is_err());
}

#[test]
fn test_kv_cache_stale_sessions() {
    let mut manager = KvCacheManager::new();
    let stale = SessionId(10);
    let fresh = SessionId(11);

    manager.get_or_create(stale, 32).unwrap();
    manager.get_or_create(fresh, 32).unwrap();
    if let Some(cache) = manager.sessions.get_mut(&stale) {
        cache.last_touched = Instant::now() - Duration::from_secs(30);
    }

    let stale_ids = manager.stale_sessions(Duration::from_secs(10));
    assert!(stale_ids.contains(&stale));
    assert!(!stale_ids.contains(&fresh));
}

#[test]
fn test_prefix_kv_cache_rolling_hash_hit_miss_and_lru_eviction() {
    use crate::turboquant::{quantize_contiguous, TurboQuantCodec};

    let codec = TurboQuantCodec::default();
    let block_tokens = 16usize;
    // Cap cache at ~6 KB so inserting extra prefixes triggers LRU eviction
    let mut prefix_cache = PrefixKvCache::new(block_tokens, 6 * 1024);

    let system_tokens: Vec<u32> = (1..=32).collect();
    let fake_kv = vec![0.25f32; block_tokens * 64];
    let k_batch = quantize_contiguous(&codec, &fake_kv, 64);
    let v_batch = quantize_contiguous(&codec, &fake_kv, 64);

    prefix_cache.insert_prefix_blocks(
        0xABCD,
        &system_tokens,
        &[
            vec![(k_batch.clone(), v_batch.clone())],
            vec![(k_batch.clone(), v_batch.clone())],
        ],
    );

    // Query extending the 32-token system prompt by 5 user tokens -> hits 2 blocks (32 tokens)!
    let mut turn1 = system_tokens.clone();
    turn1.extend([101, 102, 103, 104, 105]);
    let hit = prefix_cache.match_prefix(0xABCD, &turn1);
    assert_eq!(hit.matched_tokens, 32);
    assert_eq!(hit.blocks.len(), 2);

    // Different vocab fingerprint misses cleanly
    assert_eq!(prefix_cache.match_prefix(0x9999, &turn1).matched_tokens, 0);

    // Divergent middle token hits only the first 16-token block!
    let mut partial = system_tokens.clone();
    partial[20] = 9999;
    partial.extend([201, 202]);
    let partial_hit = prefix_cache.match_prefix(0xABCD, &partial);
    assert_eq!(partial_hit.matched_tokens, 16);
    assert_eq!(partial_hit.blocks.len(), 1);

    // Insert many distinct prefixes to exceed the 6 KB budget -> oldest LRU blocks evict
    for extra in 0..40u32 {
        let toks: Vec<u32> = (0..16).map(|i| 5000 + extra * 32 + i).collect();
        prefix_cache.insert_prefix_blocks(
            0xABCD,
            &toks,
            &[vec![(k_batch.clone(), v_batch.clone())]],
        );
    }
    assert!(prefix_cache.stored_bytes() <= 6 * 1024);
    assert!(prefix_cache.evictions() > 0);
}

#[test]
fn test_kv_cache_settle_draft_idempotent() {
    let mut manager = KvCacheManager::new();
    let session_id = SessionId(7);
    manager.get_or_create(session_id, 128).unwrap();
    manager.append(session_id, 10).unwrap();

    // First settlement of DraftId(1) at committed_kv_len = 7 updates offset.
    assert!(!manager
        .settle_draft_idempotent(session_id, DraftId(1), 7)
        .unwrap());
    assert_eq!(manager.current_offset(session_id).unwrap(), 7);

    // Duplicate settlement of DraftId(1) (or older DraftId(0)) is an idempotent no-op.
    assert!(manager
        .settle_draft_idempotent(session_id, DraftId(1), 7)
        .unwrap());
    assert!(manager
        .settle_draft_idempotent(session_id, DraftId(0), 2)
        .unwrap());
    assert_eq!(manager.current_offset(session_id).unwrap(), 7);

    // Newer DraftId(2) advances/settles again.
    manager.append(session_id, 4).unwrap();
    assert!(!manager
        .settle_draft_idempotent(session_id, DraftId(2), 9)
        .unwrap());
    assert_eq!(manager.current_offset(session_id).unwrap(), 9);
}

#[test]
fn test_prefix_kv_cache_exports_kv_compass_bloom() {
    use crate::turboquant::{quantize_contiguous, TurboQuantCodec};

    let codec = TurboQuantCodec::default();
    let mut prefix_cache = PrefixKvCache::new(16, 64 * 1024);
    assert_eq!(prefix_cache.prefix_kv_bloom(), (Vec::new(), 0));

    let tokens: Vec<u32> = (1..=32).collect();
    let fake_kv = vec![0.25f32; 16 * 64];
    let k_batch = quantize_contiguous(&codec, &fake_kv, 64);
    let v_batch = quantize_contiguous(&codec, &fake_kv, 64);
    prefix_cache.insert_prefix_blocks(
        0x7777,
        &tokens,
        &[
            vec![(k_batch.clone(), v_batch.clone())],
            vec![(k_batch, v_batch)],
        ],
    );

    let (bloom, block_tokens) = prefix_cache.prefix_kv_bloom();
    assert_eq!(block_tokens, 16);
    assert_eq!(bloom.len(), protocol::KV_COMPASS_BLOOM_WORDS);
    let expected_hashes = protocol::compute_kv_block_chain_hashes(0x7777, 16, &tokens);
    assert!(protocol::kv_bloom_contains(&bloom, expected_hashes[0]));
    assert!(protocol::kv_bloom_contains(&bloom, expected_hashes[1]));
}

#[test]
fn test_kv_cache_manager_enforces_max_context_len_and_lru_byte_budget() {
    let mut manager = KvCacheManager::with_limits(4, 100, 1024);
    manager.set_bytes_per_token_estimate(100);

    // Context bound validation
    assert!(manager.validate_request_bounds(90, 10).is_ok());
    assert!(matches!(
        manager.validate_request_bounds(90, 11),
        Err(protocol::ProtocolError::InvalidActivation(_))
    ));
    assert!(matches!(
        manager.validate_request_bounds(u32::MAX, 1),
        Err(protocol::ProtocolError::InvalidActivation(_))
    ));

    // Insert 3 sessions consuming 400 + 400 + 400 = 1200 bytes > 1024 byte budget
    for s in [1u64, 2, 3] {
        let sid = SessionId(s);
        manager.get_or_create(sid, 1024).unwrap(); // clamped to max_context_len = 100
        manager.append(sid, 4).unwrap();
        if let Some(cache) = manager.sessions.get_mut(&sid) {
            cache.last_touched = Instant::now() - Duration::from_secs(10 - s);
        }
    }
    assert_eq!(manager.resident_kv_bytes(), 1200);
    let evicted = manager.evict_lru_if_needed(Some(SessionId(3)));
    assert_eq!(evicted, vec![SessionId(1)]);
    assert_eq!(manager.resident_kv_bytes(), 800);
    assert!(manager.current_offset(SessionId(1)).is_err());
    assert_eq!(manager.current_offset(SessionId(2)).unwrap(), 4);
    assert_eq!(manager.current_offset(SessionId(3)).unwrap(), 4);
}
