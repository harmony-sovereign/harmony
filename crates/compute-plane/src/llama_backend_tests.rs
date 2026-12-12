use super::*;

#[test]
fn common_prefix_counts_shared_leading_tokens() {
    assert_eq!(common_prefix(&[1, 2, 3], &[1, 2, 9, 4]), 2);
    assert_eq!(common_prefix(&[], &[1]), 0);
    assert_eq!(common_prefix(&[1, 2], &[1, 2]), 2);
}

#[test]
fn argmax_picks_largest_first_on_ties() {
    assert_eq!(argmax(&[0.1, 3.0, -1.0, 3.0]), Some(1));
    assert_eq!(argmax(&[]), None);
    assert_eq!(argmax(&[f32::NEG_INFINITY]), Some(0));
}

#[test]
fn accept_prefix_returns_correction_or_bonus() {
    assert_eq!(accept_prefix(&[5, 6, 7], &[5, 6, 9, 1]), (2, Some(9)));
    assert_eq!(accept_prefix(&[5, 6], &[5, 6, 8]), (2, Some(8)));
    assert_eq!(accept_prefix(&[5], &[4, 2]), (0, Some(4)));
    assert_eq!(accept_prefix(&[], &[3]), (0, Some(3)));
}

#[test]
fn kv_manager_mirrors_cache_length_both_directions() {
    let mut mgr = KvCacheManager::new();
    let s = SessionId(7);
    sync_kv_manager(&mut mgr, s, 10, 4096);
    assert_eq!(mgr.current_offset(s).unwrap(), 10);
    sync_kv_manager(&mut mgr, s, 14, 4096);
    assert_eq!(mgr.current_offset(s).unwrap(), 14);
    sync_kv_manager(&mut mgr, s, 11, 4096);
    assert_eq!(mgr.current_offset(s).unwrap(), 11);
}

#[tokio::test]
async fn missing_model_file_is_an_error_not_a_panic() {
    let err = LlamaCppBackend::load(LlamaConfig::new("/nonexistent/model.gguf")).await;
    assert!(matches!(err, Err(ProtocolError::Backend(_))));
}

/// Runs against a real model when `HARMONY_TEST_GGUF` points at a GGUF
/// file; otherwise it is skipped.
#[tokio::test]
async fn real_gguf_greedy_verification_and_kv_rollback() {
    let Some(path) = std::env::var_os("HARMONY_TEST_GGUF") else {
        eprintln!("HARMONY_TEST_GGUF not set; skipping");
        return;
    };
    let mut cfg = LlamaConfig::new(path);
    cfg.n_ctx = 512;
    let mut engine = LlamaCppBackend::load(cfg).await.expect("model loads");
    let n = engine.n_layer();

    assert!(matches!(
        engine.load_layer_slice(0, n.max(2) - 1).await,
        Err(ProtocolError::Unsupported(_))
    ));
    assert!(matches!(
        engine.load_layer_slice(0, n + 1).await,
        Err(ProtocolError::InvalidLayerRange { .. })
    ));
    engine.load_layer_slice(0, n).await.unwrap();

    // Greedy continuation of a short context.
    let context: Vec<u32> = vec![1, 15, 27, 33, 8];
    let session = SessionId(42);
    let ctx_payload = TensorPayload::from_token_ids(&context);
    let first = engine
        .forward_activations(ctx_payload.clone(), session)
        .await
        .unwrap();
    let t0 = first.to_token_ids().unwrap()[0];
    assert_eq!(engine.kv_offset(session).await, Some(context.len() as u32));

    // Extend by greedy decoding to build a perfect draft.
    let mut grown = context.clone();
    grown.push(t0);
    let second = engine
        .forward_activations(TensorPayload::from_token_ids(&grown), session)
        .await
        .unwrap();
    let t1 = second.to_token_ids().unwrap()[0];
    let perfect = vec![t0, t1];

    let result = engine
        .verify_speculative_batch(perfect.clone(), ctx_payload.clone())
        .await
        .unwrap();
    assert_eq!(result.accepted_count, 2);
    assert!(result.correction_token.is_some(), "bonus token");
    assert_eq!(
        engine.kv_offset(session).await,
        Some(context.len() as u32 + 2),
        "accepted drafts stay cached"
    );

    // A wrong second token is rejected and rolled back out of the cache.
    let wrong = vec![t0, t1.wrapping_add(1)];
    let result = engine
        .verify_speculative_batch(wrong, ctx_payload)
        .await
        .unwrap();
    assert_eq!(result.accepted_count, 1);
    assert_eq!(result.correction_token, Some(t1));
    assert_eq!(
        engine.kv_offset(session).await,
        Some(context.len() as u32 + 1)
    );

    engine.evict_kv_cache(SessionId(1), 2).await.unwrap();
    assert_eq!(engine.kv_offset(session).await, Some(2));
}
