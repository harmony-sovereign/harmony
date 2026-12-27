//! Integration tests for M5 Prompt Lookup Decoding + M2 quantized KV rollback
//! (`F16`, `Q8_0`, `Q4_0`) across mid-block and multi-block boundaries.

use compute_plane::kv_pool::KvCachePool;
use compute_plane::{NgramDraftProposer, PromptLookupConfig, SamplingParams, SpeculativeVerifier};
use protocol::{KvCacheConfig, KvCacheDType};

fn make_kv_vec(token_pos: usize, layer_idx: usize, elems: usize) -> Vec<f32> {
    (0..elems)
        .map(|i| ((token_pos * 17 + layer_idx * 7 + i) % 31) as f32 * 0.05 - 0.75)
        .collect()
}

#[test]
fn pld_kv_rollback_matches_non_speculative_across_f16_q8_0_and_q4_0_block_boundaries() {
    let num_layers = 2usize;
    let num_kv_heads = 2usize;
    let head_dim = 64usize; // 2 blocks of 32 per head
    let elems = num_kv_heads * head_dim;

    for dtype in [KvCacheDType::F16, KvCacheDType::Q8_0, KvCacheDType::Q4_0] {
        let cfg = KvCacheConfig {
            cache_type_k: dtype,
            cache_type_v: dtype,
            max_bytes: 16 * 1024 * 1024,
            max_tokens: 256,
        };
        let mut spec_pool =
            KvCachePool::new("gpu-0", num_layers, num_kv_heads, head_dim, cfg, 4).unwrap();
        let mut ref_pool =
            KvCachePool::new("gpu-0", num_layers, num_kv_heads, head_dim, cfg, 4).unwrap();

        let sid_spec = 42u64;
        let sid_ref = 99u64;

        // Prefill 35 tokens (crosses 32-token boundary -> mid-block at 35).
        for pos in 0..35 {
            for layer in 0..num_layers {
                let k = make_kv_vec(pos, layer, elems);
                let v = make_kv_vec(pos + 100, layer, elems);
                spec_pool
                    .append_token_kv(sid_spec, layer, pos, &k, &v)
                    .unwrap();
                ref_pool
                    .append_token_kv(sid_ref, layer, pos, &k, &v)
                    .unwrap();
            }
        }
        spec_pool.commit_session_len(sid_spec, 35).unwrap();
        ref_pool.commit_session_len(sid_ref, 35).unwrap();

        // Simulate speculative batch of 6 tokens appended (35..41), then only 2 accepted -> truncate_to(37)!
        for pos in 35..41 {
            for layer in 0..num_layers {
                let k = make_kv_vec(pos, layer, elems);
                let v = make_kv_vec(pos + 100, layer, elems);
                spec_pool
                    .append_token_kv(sid_spec, layer, pos, &k, &v)
                    .unwrap();
            }
        }
        spec_pool.commit_session_len(sid_spec, 41).unwrap();

        // Rollback rejected tail [37..41) -> zeroizes discarded slots.
        spec_pool.truncate_to(sid_spec, 37).unwrap();
        assert_eq!(spec_pool.session_len(sid_spec), 37);

        // Append the 2 accepted tokens in reference pool.
        for pos in 35..37 {
            for layer in 0..num_layers {
                let k = make_kv_vec(pos, layer, elems);
                let v = make_kv_vec(pos + 100, layer, elems);
                ref_pool
                    .append_token_kv(sid_ref, layer, pos, &k, &v)
                    .unwrap();
            }
        }
        ref_pool.commit_session_len(sid_ref, 37).unwrap();

        // Verify raw bytes in [0..37) are bit-identical and tail bytes beyond 37 are zeroized.
        for layer in 0..num_layers {
            let (sk, sv) = spec_pool.read_raw_layer_bytes(sid_spec, layer).unwrap();
            let (rk, rv) = ref_pool.read_raw_layer_bytes(sid_ref, layer).unwrap();
            assert_eq!(sk, rk, "K mismatch for {dtype:?} layer {layer}");
            assert_eq!(sv, rv, "V mismatch for {dtype:?} layer {layer}");

            let mut sk_out = vec![0.0_f32; 37 * elems];
            let mut sv_out = vec![0.0_f32; 37 * elems];
            let mut rk_out = vec![0.0_f32; 37 * elems];
            let mut rv_out = vec![0.0_f32; 37 * elems];
            spec_pool
                .read_kv_range(sid_spec, layer, 0, 37, &mut sk_out, &mut sv_out)
                .unwrap();
            ref_pool
                .read_kv_range(sid_ref, layer, 0, 37, &mut rk_out, &mut rv_out)
                .unwrap();
            assert_eq!(sk_out, rk_out);
            assert_eq!(sv_out, rv_out);
        }

        // Subsequent token lands cleanly at pos 37 (and multi-block rollback 70 -> 33).
        for pos in 37..70 {
            for layer in 0..num_layers {
                let k = make_kv_vec(pos, layer, elems);
                let v = make_kv_vec(pos + 100, layer, elems);
                spec_pool
                    .append_token_kv(sid_spec, layer, pos, &k, &v)
                    .unwrap();
            }
        }
        spec_pool.commit_session_len(sid_spec, 70).unwrap();
        spec_pool.truncate_to(sid_spec, 33).unwrap();
        assert_eq!(spec_pool.session_len(sid_spec), 33);
    }
}

#[test]
fn pld_proposer_plus_verifier_greedy_matches_sequential_token_by_token() {
    let vocab = 16usize;
    let prompt = vec![1u32, 2, 3, 4, 5, 6, 1, 2, 3];
    let oracle_next = [4u32, 5, 6, 7, 1, 2, 3, 4];

    let make_logits_for_target = |tok: u32| -> Vec<f32> {
        let mut row = vec![-5.0_f32; vocab];
        row[tok as usize] = 10.0;
        row
    };

    let proposer = NgramDraftProposer::try_new(PromptLookupConfig {
        enabled: true,
        min_ngram: 1,
        max_ngram: 3,
        max_draft_tokens: 4,
        max_lookup_window: 1024,
        min_accept_rate: 0.25,
    })
    .unwrap();
    let mut verifier = SpeculativeVerifier::new(SamplingParams::default(), 1).unwrap();

    let mut history = prompt.clone();
    let mut generated = Vec::new();
    while generated.len() < oracle_next.len() {
        let remaining = oracle_next.len() - generated.len();
        let draft = proposer.propose(&history, remaining, 64);
        let base = generated.len();
        let mut batch_logits = Vec::new();
        for step in 0..=draft.len() {
            let target = oracle_next.get(base + step).copied().unwrap_or(0);
            batch_logits.extend(make_logits_for_target(target));
        }
        let outcome = verifier.verify(&draft, &batch_logits, vocab, &[]).unwrap();
        let take = outcome.emitted_tokens.len().min(remaining);
        generated.extend_from_slice(&outcome.emitted_tokens[..take]);
        history.extend_from_slice(&outcome.emitted_tokens[..take]);
    }
    assert_eq!(generated, oracle_next);
}
