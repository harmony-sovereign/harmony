use super::*;
use protocol::{compute_kv_block_chain_hashes, kv_bloom_from_hashes};

#[test]
fn test_kv_compass_selects_slower_cached_replica_only_when_compute_savings_exceed_rtt_delta() {
    let vocab_fingerprint = 0xCAFE_BABEu64;
    let block_tokens = 16u16;
    let prompt_tokens: Vec<u32> = (1..=260).collect();
    let cached_hashes = compute_kv_block_chain_hashes(
        vocab_fingerprint,
        block_tokens as usize,
        &prompt_tokens[..256],
    );
    assert_eq!(cached_hashes.len(), 16);
    let bloom_b = kv_bloom_from_hashes(&cached_hashes);

    // 256 cached tokens * (50.0 / 256.0) ms/token = 50.0 ms compute savings.
    let ms_per_prefill_token = 50.0 / 256.0;

    // Case 1: Replica A (5 ms, empty) vs Replica B (25 ms, 256 cached tokens):
    // 50 ms savings > (25 - 5) = 20 ms RTT delta -> selects B with cache affinity.
    let replicas_select_b = vec![
        StageZeroReplica {
            peer_id: "replica-a".into(),
            ewma_rtt_ms: 5.0,
            compute_score: 10.0,
            active_sessions: 0,
            kv_prefix_bloom: Vec::new(),
            kv_block_tokens: 0,
        },
        StageZeroReplica {
            peer_id: "replica-b".into(),
            ewma_rtt_ms: 25.0,
            compute_score: 10.0,
            active_sessions: 0,
            kv_prefix_bloom: bloom_b.clone(),
            kv_block_tokens: block_tokens,
        },
    ];
    let sel = select_stage_zero_replica(
        &replicas_select_b,
        vocab_fingerprint,
        &prompt_tokens,
        ms_per_prefill_token,
    )
    .expect("should select a replica");
    assert_eq!(sel.peer_id, "replica-b");
    assert_eq!(sel.matched_tokens, 256);
    assert!((sel.saved_prefill_compute_ms - 50.0).abs() < 1e-6);
    assert!((sel.rtt_delta_ms - 20.0).abs() < 1e-6);
    assert!(sel.cache_affinity_used);

    // Case 2: Replica B RTT rises to 80 ms -> 50 ms savings < (80 - 5) = 75 ms RTT delta -> selects A.
    let replicas_select_a = vec![
        replicas_select_b[0].clone(),
        StageZeroReplica {
            ewma_rtt_ms: 80.0,
            ..replicas_select_b[1].clone()
        },
    ];
    let sel_a = select_stage_zero_replica(
        &replicas_select_a,
        vocab_fingerprint,
        &prompt_tokens,
        ms_per_prefill_token,
    )
    .expect("should select fastest replica");
    assert_eq!(sel_a.peer_id, "replica-a");
    assert!(!sel_a.cache_affinity_used);
}
