use super::*;
use compute_plane::{reference_token, MockBackend};
use protocol::SpeculativeBatch;
use std::time::Duration;

const RANGE: LayerRange = LayerRange { start: 0, end: 8 };

async fn handler(quantize: bool) -> NodeHandler {
    let mut engine = MockBackend::new().with_reference_target();
    engine.load_layer_slice(0, 8).await.unwrap();
    let engine: SharedEngine = Arc::new(Mutex::new(Box::new(engine)));
    NodeHandler::new(
        engine,
        Arc::new(RwLock::new(Some(RANGE))),
        Arc::new(ActivationQuantizer::new(128)),
        quantize,
    )
}

fn forward_req(offset: u32, tokens: u32, range: LayerRange) -> Message {
    let values = vec![0.5f32; (tokens * 4) as usize];
    Message::ForwardRequest(ForwardRequest {
        session_id: SessionId(1),
        sequence_offset: SequenceOffset(offset),
        layer_range: range,
        activations: TensorPayload::from_f32(vec![1, tokens, 4], &values)
            .with_sequence_offset(offset),
        remaining_hops: vec![],
        verify_draft_tokens: None,
        discard_output: false,
        repetition_penalty: 1.0,
        penalty_tokens: vec![],
        draft_id: None,
        draft_probs: vec![],
        adapter_id: None,
        early_exit_threshold: 1.0,
        grammar: None,
        prompt_token_len: 0,
        wire_dtype: None,
        terminal_sample: None,
    })
}

fn code(msg: &Message) -> Option<RpcErrorCode> {
    match msg {
        Message::Error(e) => Some(e.code),
        _ => None,
    }
}

#[tokio::test]
async fn forward_advances_cache_and_quantizes_the_response() {
    let h = handler(true).await;
    let from = "peer".to_string();

    let Message::ForwardResponse(resp) = h.handle(&from, forward_req(0, 3, RANGE)).await else {
        panic!("expected ForwardResponse");
    };
    assert!(matches!(
        resp.activations.dtype,
        DataType::Int8 { block_size: 128 }
    ));
    assert_eq!(resp.activations.shape, vec![1, 3, 4]);

    // Cache now holds 3 tokens: the next request must start at 3.
    assert_eq!(
        code(&h.handle(&from, forward_req(0, 1, RANGE)).await),
        Some(RpcErrorCode::OffsetMismatch)
    );
    assert!(matches!(
        h.handle(&from, forward_req(3, 2, RANGE)).await,
        Message::ForwardResponse(_)
    ));
    assert_eq!(h.stats().forwards.load(Ordering::Relaxed), 2);
    assert_eq!(h.stats().tokens_processed.load(Ordering::Relaxed), 5);
}

#[tokio::test]
async fn fp32_wire_when_quantization_disabled() {
    let h = handler(false).await;
    let Message::ForwardResponse(resp) = h.handle(&"p".into(), forward_req(0, 2, RANGE)).await
    else {
        panic!("expected ForwardResponse");
    };
    assert_eq!(resp.activations.dtype, DataType::Fp32);
}

#[tokio::test]
async fn accepts_int8_input_and_rejects_wrong_layer_range() {
    let h = handler(true).await;
    let q = ActivationQuantizer::new(128);
    let int8 = q
        .quantize_payload(&TensorPayload::from_f32(vec![1, 2, 4], &[0.25; 8]))
        .unwrap();
    let req = Message::ForwardRequest(ForwardRequest {
        session_id: SessionId(1),
        sequence_offset: SequenceOffset(0),
        layer_range: RANGE,
        activations: int8,
        remaining_hops: vec![],
        verify_draft_tokens: None,
        discard_output: false,
        repetition_penalty: 1.0,
        penalty_tokens: vec![],
        draft_id: None,
        draft_probs: vec![],
        adapter_id: None,
        early_exit_threshold: 1.0,
        grammar: None,
        prompt_token_len: 0,
        wire_dtype: None,
        terminal_sample: None,
    });
    assert!(matches!(
        h.handle(&"p".into(), req).await,
        Message::ForwardResponse(_)
    ));

    let other = LayerRange { start: 8, end: 16 };
    assert_eq!(
        code(&h.handle(&"p".into(), forward_req(2, 1, other)).await),
        Some(RpcErrorCode::LayerMismatch)
    );
}

#[tokio::test]
async fn evict_rolls_back_cache_and_is_idempotent() {
    let h = handler(true).await;
    let from = "p".to_string();
    h.handle(&from, forward_req(0, 6, RANGE)).await;

    let evict = |offset| {
        Message::EvictCacheRequest(EvictCacheRequest {
            session_id: SessionId(1),
            before_offset: offset,
        })
    };
    assert_eq!(h.handle(&from, evict(4)).await, Message::Ack(protocol::Ack));
    assert_eq!(h.handle(&from, evict(4)).await, Message::Ack(protocol::Ack));
    // Rolled back to 4, so a request at 4 is accepted and 6 is not.
    assert_eq!(
        code(&h.handle(&from, forward_req(6, 1, RANGE)).await),
        Some(RpcErrorCode::OffsetMismatch)
    );
    assert!(matches!(
        h.handle(&from, forward_req(4, 1, RANGE)).await,
        Message::ForwardResponse(_)
    ));

    // Unknown session: still Ack.
    let unknown = Message::EvictCacheRequest(EvictCacheRequest {
        session_id: SessionId(99),
        before_offset: 0,
    });
    assert_eq!(h.handle(&from, unknown).await, Message::Ack(protocol::Ack));
}
#[tokio::test]
async fn verify_returns_accepted_prefix_and_correction() {
    let h = handler(true).await;
    let last = 5u32;
    let mut draft: Vec<u32> = (1..=3).map(|i| reference_token(last + i)).collect();
    draft[1] ^= 1;
    let acts = TensorPayload::from_f32(vec![1, 4, 4], &[0.1; 16]).with_sequence_offset(last);
    let req = Message::VerifyBatchRequest(VerifyBatchRequest {
        batch: SpeculativeBatch {
            tokens: draft,
            session_id: SessionId(1),
            sequence_offset: last,
        },
        activations: ActivationQuantizer::new(128)
            .quantize_payload(&acts)
            .unwrap(),
        repetition_penalty: 1.0,
        penalty_tokens: vec![],
        adapter_id: None,
        grammar: None,
        prompt_token_len: 0,
    });
    let Message::VerifyBatchResponse(resp) = h.handle(&"p".into(), req).await else {
        panic!("expected VerifyBatchResponse");
    };
    assert_eq!(resp.result.accepted_count, 1);
    assert_eq!(
        resp.result.correction_token,
        Some(reference_token(last + 2))
    );
}

#[tokio::test]
async fn rag_queries_are_served_from_the_local_index_and_validated() {
    let mut store = knowledge_plane::LocalVectorStore::new("e1", 2);
    store
        .add_chunk("doc.md#0".into(), "quic notes".into(), vec![1.0, 0.0])
        .unwrap();
    store
        .add_chunk("doc.md#1".into(), "cooking".into(), vec![0.0, 1.0])
        .unwrap();
    let h = handler(true)
        .await
        .with_knowledge(Arc::new(KnowledgeState::new(store)));
    let query = |embedder: &str, embedding: Vec<f32>| {
        Message::RagQueryRequest(RagQueryRequest {
            session_id: SessionId(3),
            embedder_id: embedder.into(),
            query_embedding: embedding,
            lsh_keys: vec![0],
            top_k: 1,
            query_text: None,
            document_ids: Vec::new(),
        })
    };

    let Message::RagQueryResponse(resp) = h.handle(&"p".into(), query("e1", vec![0.9, 0.1])).await
    else {
        panic!("expected RagQueryResponse");
    };
    assert_eq!(resp.session_id, SessionId(3));
    assert_eq!(resp.chunks.len(), 1);
    assert_eq!(resp.chunks[0].text, "quic notes");
    assert_eq!(h.stats().rag_queries.load(Ordering::Relaxed), 1);

    assert_eq!(
        code(&h.handle(&"p".into(), query("other", vec![1.0, 0.0])).await),
        Some(RpcErrorCode::BadRequest)
    );
    assert_eq!(
        code(&h.handle(&"p".into(), query("e1", vec![1.0])).await),
        Some(RpcErrorCode::BadRequest)
    );
    assert_eq!(
        code(
            &h.handle(&"p".into(), query("e1", vec![f32::NAN, 0.0]))
                .await
        ),
        Some(RpcErrorCode::BadRequest)
    );

    // A node without knowledge refuses cleanly.
    let bare = handler(true).await;
    assert_eq!(
        code(&bare.handle(&"p".into(), query("e1", vec![1.0, 0.0])).await),
        Some(RpcErrorCode::Unsupported)
    );
}

#[tokio::test]
async fn rejects_requests_before_layers_are_assigned_and_control_messages() {
    let engine: SharedEngine = Arc::new(Mutex::new(Box::new(MockBackend::new())));
    let h = NodeHandler::new(
        engine,
        Arc::new(RwLock::new(None)),
        Arc::new(ActivationQuantizer::new(128)),
        true,
    );
    assert_eq!(
        code(&h.handle(&"p".into(), forward_req(0, 1, RANGE)).await),
        Some(RpcErrorCode::LayerMismatch)
    );
    assert_eq!(
        code(
            &h.handle(&"p".into(), Message::Ping(protocol::Ping { nonce: 1 }))
                .await
        ),
        Some(RpcErrorCode::BadRequest)
    );
}

#[tokio::test]
async fn evicting_to_zero_forgets_the_session() {
    let h = handler(true).await;
    let from = "p".to_string();
    h.handle(&from, forward_req(0, 4, RANGE)).await;
    assert_eq!(h.active_sessions().await, 1);
    let evict = Message::EvictCacheRequest(EvictCacheRequest {
        session_id: SessionId(1),
        before_offset: 0,
    });
    assert_eq!(h.handle(&from, evict).await, Message::Ack(protocol::Ack));
    assert_eq!(h.active_sessions().await, 0);
    // A replay from scratch is accepted again.
    assert!(matches!(
        h.handle(&from, forward_req(0, 2, RANGE)).await,
        Message::ForwardResponse(_)
    ));
}

#[tokio::test]
async fn chained_forwards_need_a_network_and_a_sane_hop_list() {
    let h = handler(true).await;
    let hop = |id: &str, start: u16, end: u16| PipelineHop {
        peer_id: id.into(),
        listen_addr: "127.0.0.1:9".into(),
        layer_range: LayerRange { start, end },
    };
    let chained = |hops: Vec<PipelineHop>| {
        let Message::ForwardRequest(mut r) = forward_req(0, 1, RANGE) else {
            unreachable!()
        };
        r.remaining_hops = hops;
        Message::ForwardRequest(r)
    };

    // No network attached: the stage still computes but cannot relay.
    assert_eq!(
        code(&h.handle(&"p".into(), chained(vec![hop("b", 8, 16)])).await),
        Some(RpcErrorCode::RouteFailed)
    );
    let too_many = (0..=MAX_CHAIN_HOPS as u16)
        .map(|i| hop("x", 8 + i, 9 + i))
        .collect();
    assert_eq!(
        code(&h.handle(&"p".into(), chained(too_many)).await),
        Some(RpcErrorCode::BadRequest)
    );
}

#[tokio::test]
async fn cancel_session_sets_flag_without_waiting_for_state_lock() {
    let h = handler(true).await;
    let _state_guard = h.state.lock().await;
    let req = Message::CancelSessionRequest(CancelSessionRequest {
        session_id: SessionId(1),
    });
    let response = tokio::time::timeout(Duration::from_millis(50), h.handle(&"p".into(), req))
        .await
        .expect("cancel_session should not block on state lock");
    assert_eq!(response, Message::Ack(protocol::Ack));
    assert!(h.session_cancelled(SessionId(1)));
}

#[tokio::test]
async fn dropped_forward_marks_session_cancelled_flag() {
    let h = handler(true).await;
    let engine = {
        let state = h.state.lock().await;
        Arc::clone(&state.engine)
    };
    let _engine_guard = engine.lock().await;
    let peer = "p".to_string();
    let fut = h.handle(&peer, forward_req(0, 2, RANGE));
    let timed_out = tokio::time::timeout(Duration::from_millis(20), fut).await;
    assert!(
        timed_out.is_err(),
        "forward should still be waiting on engine lock"
    );
    assert!(h.session_cancelled(SessionId(1)));
}

#[tokio::test]
async fn sub_queries_are_bounded_and_need_an_answerer() {
    let bare = handler(true).await;
    let req = |prompt: String, ctx: String, max: u32| {
        Message::SubQueryRequest(SubQueryRequest {
            request_id: 7,
            sub_prompt: prompt,
            context_slice: ctx,
            max_tokens: max,
        })
    };
    assert_eq!(
        code(
            &bare
                .handle(&"p".into(), req("q".into(), "c".into(), 8))
                .await
        ),
        Some(RpcErrorCode::Unsupported)
    );

    let h = handler(true)
        .await
        .with_answerer(Arc::new(MockBackend::new()));
    let Message::SubQueryResponse(resp) = h
        .handle(&"p".into(), req("what".into(), "# Title\nbody".into(), 100))
        .await
    else {
        panic!("expected SubQueryResponse");
    };
    assert_eq!((resp.request_id, resp.answer.as_str()), (7, "[Title] what"));
    assert_eq!(h.stats().subqueries.load(Ordering::Relaxed), 1);

    let huge = "x".repeat(MAX_SUBQUERY_CONTEXT_BYTES + 1);
    assert_eq!(
        code(&h.handle(&"p".into(), req("q".into(), huge, 8)).await),
        Some(RpcErrorCode::BadRequest)
    );
    let long_prompt = "x".repeat(MAX_SUBQUERY_PROMPT_BYTES + 1);
    assert_eq!(
        code(&h.handle(&"p".into(), req(long_prompt, "c".into(), 8)).await),
        Some(RpcErrorCode::BadRequest)
    );
}

#[tokio::test]
async fn terminal_stage_verifies_in_the_forward_call() {
    let last = 5u32;
    let draft: Vec<u32> = (1..=3).map(|i| reference_token(last + i)).collect();
    let fused = |range: LayerRange, tokens: Option<Vec<u32>>| {
        let values = vec![0.1f32; 4 * 4];
        Message::ForwardRequest(ForwardRequest {
            session_id: SessionId(1),
            sequence_offset: SequenceOffset(last),
            layer_range: range,
            activations: TensorPayload::from_f32(vec![1, 4, 4], &values).with_sequence_offset(last),
            remaining_hops: vec![],
            verify_draft_tokens: tokens,
            discard_output: false,
            repetition_penalty: 1.0,
            penalty_tokens: vec![],
            draft_id: None,
            draft_probs: vec![],
            adapter_id: None,
            early_exit_threshold: 1.0,
            grammar: None,
            prompt_token_len: 0,
            wire_dtype: None,
            terminal_sample: None,
        })
    };

    // Terminal: forward + verification in one reply, logits stay home.
    let terminal = handler(true).await.with_total_layers(8);
    // The mock needs the cache offset to match the request, so prefill first.
    terminal
        .handle(&"p".into(), forward_req(0, last, RANGE))
        .await;
    let Message::ForwardResponse(resp) = terminal
        .handle(&"p".into(), fused(RANGE, Some(draft.clone())))
        .await
    else {
        panic!("expected ForwardResponse");
    };
    let verdict = resp.verification.expect("verification attached");
    assert_eq!(verdict.accepted_count, 3);
    assert_eq!(verdict.correction_token, Some(reference_token(last + 4)));
    assert_eq!(resp.activations.total_elements(), 0);
    assert_eq!(terminal.stats().verifies.load(Ordering::Relaxed), 1);

    // Without a verify request the same stage answers with activations.
    let plain = handler(true).await.with_total_layers(8);
    plain.handle(&"p".into(), forward_req(0, last, RANGE)).await;
    let Message::ForwardResponse(resp) = plain.handle(&"p".into(), fused(RANGE, None)).await else {
        panic!("expected ForwardResponse");
    };
    assert!(resp.verification.is_none() && resp.activations.total_elements() > 0);

    // A non-terminal stage with nobody after it cannot verify; bad batch sizes are refused.
    let middle = handler(true).await.with_total_layers(32);
    assert_eq!(
        code(
            &middle
                .handle(&"p".into(), fused(RANGE, Some(draft.clone())))
                .await
        ),
        Some(RpcErrorCode::BadRequest)
    );
    for bad in [vec![], vec![1; MAX_VERIFY_TOKENS + 1]] {
        assert_eq!(
            code(&terminal.handle(&"p".into(), fused(RANGE, Some(bad))).await),
            Some(RpcErrorCode::BadRequest)
        );
    }
}

#[tokio::test]
async fn speculative_round1_truncates_unsettled_tail_without_offset_mismatch() {
    let h = handler(true).await;
    let from = "peer".to_string();

    // Prefill 233 tokens (cache_len = 233).
    assert!(matches!(
        h.handle(&from, forward_req(0, 233, RANGE)).await,
        Message::ForwardResponse(_)
    ));

    // Speculative round 0 appends 1 unverified token (cache_len = 234) without explicit eviction.
    let Message::ForwardRequest(mut round0) = forward_req(233, 1, RANGE) else {
        unreachable!()
    };
    round0.draft_id = Some(DraftId(1));
    assert!(matches!(
        h.handle(&from, Message::ForwardRequest(round0)).await,
        Message::ForwardResponse(_)
    ));

    // Round 1 starts at committed start_offset = 233 (< cache_len = 234) with a new DraftId.
    let Message::ForwardRequest(mut round1) = forward_req(233, 2, RANGE) else {
        unreachable!()
    };
    round1.draft_id = Some(DraftId(2));
    assert!(
        matches!(
            h.handle(&from, Message::ForwardRequest(round1)).await,
            Message::ForwardResponse(_)
        ),
        "Round 1 starting at committed offset 233 must truncate the unsettled tail instead of failing with OffsetMismatch"
    );

    // Subsequent forward at 235 succeeds cleanly.
    let Message::ForwardRequest(mut round2) = forward_req(235, 2, RANGE) else {
        unreachable!()
    };
    round2.draft_id = Some(DraftId(3));
    assert!(matches!(
        h.handle(&from, Message::ForwardRequest(round2)).await,
        Message::ForwardResponse(_)
    ));
}

#[tokio::test]
async fn remote_rag_write_is_rejected_by_default_and_allowed_when_enabled() {
    use control_plane::{ControlPlaneNetwork, LayerPlan, NetworkConfig};
    use knowledge_plane::{compress_payload_zstd, DeterministicHashEmbedder, LocalVectorStore};
    use std::net::SocketAddr;

    let embedder = Arc::new(DeterministicHashEmbedder::new(8));
    let store = LocalVectorStore::new(embedder.id(), 8);
    let knowledge = Arc::new(KnowledgeState::new(store));

    let make_ingest = |filename: &str, text: &str| {
        let (compressed, uncompressed_len) = compress_payload_zstd(text.as_bytes()).unwrap();
        Message::RagIngestRequest(RagIngestRequest {
            filename: filename.into(),
            compressed_body: bytes::Bytes::from(compressed),
            uncompressed_len,
            tags: vec!["t1".into()],
            timestamp_ms: 1_700_000_000_000,
        })
    };
    let make_delete = |doc_id: String| {
        Message::RagDocDeleteRequest(RagDocDeleteRequest {
            document_id: doc_id,
            tag: None,
        })
    };

    // Default handler (`allow_remote_rag_write == false`) rejects both ingest & delete.
    let default_h = handler(true)
        .await
        .with_knowledge(knowledge.clone())
        .with_embedder(embedder.clone());
    assert_eq!(
        code(
            &default_h
                .handle(&"remote-peer".into(), make_ingest("secret.md", "hello"))
                .await
        ),
        Some(RpcErrorCode::Rejected)
    );
    assert_eq!(
        code(
            &default_h
                .handle(&"remote-peer".into(), make_delete("deadbeef".into()))
                .await
        ),
        Some(RpcErrorCode::Rejected)
    );
    assert!(knowledge.is_empty());

    // Opt-in `--allow-remote-rag-write` with an attached network permits ingest and delete.
    let net = ControlPlaneNetwork::start(
        NetworkConfig {
            listen_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            plan: LayerPlan::default(),
            lan_discovery: false,
            ..NetworkConfig::default()
        },
        Arc::new(handler(true).await),
    )
    .await
    .expect("start control plane");

    let writable_h = handler(true)
        .await
        .with_knowledge(knowledge.clone())
        .with_embedder(embedder)
        .with_allow_remote_rag_write(true)
        .with_rag_allowed_peers(["trusted-writer"]);
    writable_h.attach_network(&net);

    // Unlisted peer is still rejected even when allow_remote_rag_write is true.
    assert_eq!(
        code(
            &writable_h
                .handle(&"unlisted-peer".into(), make_ingest("evil.md", "poison"))
                .await
        ),
        Some(RpcErrorCode::Rejected)
    );
    assert!(knowledge.is_empty());

    // Listed peer ingests and deletes cleanly.
    let Message::RagIngestResponse(ingest_resp) = writable_h
        .handle(
            &"trusted-writer".into(),
            make_ingest("allowed.md", "trusted corpus note"),
        )
        .await
    else {
        panic!("expected RagIngestResponse");
    };
    assert!(!ingest_resp.deduplicated);
    assert_eq!(knowledge.total_documents(), 1);

    let Message::RagDocDeleteResponse(del_resp) = writable_h
        .handle(
            &"trusted-writer".into(),
            make_delete(ingest_resp.document_id),
        )
        .await
    else {
        panic!("expected RagDocDeleteResponse");
    };
    assert!(del_resp.deleted);
    assert_eq!(knowledge.total_documents(), 0);

    net.shutdown().await;
}

#[tokio::test]
async fn rag_private_and_allowed_peers_enforce_read_isolation() {
    let mut store = knowledge_plane::LocalVectorStore::new("e1", 2);
    store
        .add_chunk("doc.md#0".into(), "private note".into(), vec![1.0, 0.0])
        .unwrap();
    let knowledge = Arc::new(KnowledgeState::new(store));

    let query = Message::RagQueryRequest(RagQueryRequest {
        session_id: SessionId(9),
        embedder_id: "e1".into(),
        query_embedding: vec![1.0, 0.0],
        lsh_keys: vec![0],
        top_k: 1,
        query_text: None,
        document_ids: Vec::new(),
    });
    let list = Message::RagDocListRequest(RagDocListRequest { tag_filter: None });

    // Private with empty allowlist rejects every remote peer for both query & list.
    let private_closed = handler(true)
        .await
        .with_knowledge(knowledge.clone())
        .with_rag_private(true);
    assert_eq!(
        code(&private_closed.handle(&"peer-a".into(), query.clone()).await),
        Some(RpcErrorCode::Rejected)
    );
    assert_eq!(
        code(&private_closed.handle(&"peer-a".into(), list.clone()).await),
        Some(RpcErrorCode::Rejected)
    );

    // Private with `--rag-allowed-peers` permits listed peers (normalizing sha256:/case) and rejects others.
    let allowed_hex = "ab".repeat(32);
    let private_scoped = handler(true)
        .await
        .with_knowledge(knowledge.clone())
        .with_rag_private(true)
        .with_rag_allowed_peers([format!("SHA256:{}", allowed_hex.to_ascii_uppercase())]);
    assert!(matches!(
        private_scoped.handle(&allowed_hex, query.clone()).await,
        Message::RagQueryResponse(_)
    ));
    assert!(matches!(
        private_scoped.handle(&allowed_hex, list.clone()).await,
        Message::RagDocListResponse(_)
    ));
    assert_eq!(
        code(&private_scoped.handle(&"cd".repeat(32), query.clone()).await),
        Some(RpcErrorCode::Rejected)
    );
    assert_eq!(
        code(&private_scoped.handle(&"cd".repeat(32), list.clone()).await),
        Some(RpcErrorCode::Rejected)
    );

    // Non-private with explicit `--rag-allowed-peers` still enforces the allowlist.
    let non_private_scoped = handler(true)
        .await
        .with_knowledge(knowledge)
        .with_rag_allowed_peers(["peer-a"]);
    assert!(matches!(
        non_private_scoped
            .handle(&"peer-a".into(), query.clone())
            .await,
        Message::RagQueryResponse(_)
    ));
    assert_eq!(
        code(&non_private_scoped.handle(&"peer-b".into(), query).await),
        Some(RpcErrorCode::Rejected)
    );
    assert_eq!(
        code(&non_private_scoped.handle(&"peer-b".into(), list).await),
        Some(RpcErrorCode::Rejected)
    );
}

#[tokio::test]
async fn forward_and_verify_reject_invalid_activations_and_bound_kv_sessions() {
    // 1. Sequence offset + seq_len > max_context_len and rank > 4 fail fast with BadRequest
    let h = handler(false).await.with_kv_budget(16, 1024 * 1024);
    assert_eq!(
        code(&h.handle(&"p".into(), forward_req(12, 5, RANGE)).await),
        Some(RpcErrorCode::BadRequest)
    );

    let bad_rank_req = Message::ForwardRequest(ForwardRequest {
        session_id: SessionId(2),
        sequence_offset: SequenceOffset(0),
        layer_range: RANGE,
        activations: TensorPayload::new(vec![1, 1, 1, 1, 4], DataType::Fp32, vec![0u8; 16]),
        remaining_hops: vec![],
        verify_draft_tokens: None,
        discard_output: false,
        repetition_penalty: 1.0,
        penalty_tokens: vec![],
        draft_id: None,
        draft_probs: vec![],
        adapter_id: None,
        early_exit_threshold: 1.0,
        grammar: None,
        prompt_token_len: 0,
        wire_dtype: None,
        terminal_sample: None,
    });
    assert_eq!(
        code(&h.handle(&"p".into(), bad_rank_req).await),
        Some(RpcErrorCode::BadRequest)
    );

    let verify_oob = Message::VerifyBatchRequest(VerifyBatchRequest {
        batch: SpeculativeBatch {
            tokens: vec![1, 2],
            session_id: SessionId(3),
            sequence_offset: 14,
        },
        activations: TensorPayload::from_f32(vec![1, 3, 4], &[0.1; 12]).with_sequence_offset(14),
        repetition_penalty: 1.0,
        penalty_tokens: vec![],
        adapter_id: None,
        grammar: None,
        prompt_token_len: 0,
    });
    assert_eq!(
        code(&h.handle(&"p".into(), verify_oob).await),
        Some(RpcErrorCode::BadRequest)
    );

    // 2. Tight KV byte budget evicts oldest LRU sessions automatically
    // Default KvCacheManager estimate is 64 KiB/token -> 4 tokens = 256 KiB/session.
    // With 300 KiB budget, at most 1 session of 4 tokens fits.
    let bounded = handler(false).await.with_kv_budget(32, 300 * 1024);
    let mut r1 = forward_req(0, 4, RANGE);
    if let Message::ForwardRequest(ref mut inner) = r1 {
        inner.session_id = SessionId(100);
    }
    assert!(matches!(
        bounded.handle(&"p".into(), r1).await,
        Message::ForwardResponse(_)
    ));
    assert_eq!(bounded.active_sessions().await, 1);

    let mut r2 = forward_req(0, 4, RANGE);
    if let Message::ForwardRequest(ref mut inner) = r2 {
        inner.session_id = SessionId(101);
    }
    assert!(matches!(
        bounded.handle(&"p".into(), r2).await,
        Message::ForwardResponse(_)
    ));
    assert_eq!(bounded.active_sessions().await, 1);
}

#[tokio::test]
async fn rag_query_rejects_oversized_query_text_over_16kb() {
    let mut store = knowledge_plane::LocalVectorStore::new("e1", 2);
    store
        .add_chunk("doc.md#0".into(), "test note".into(), vec![1.0, 0.0])
        .unwrap();
    let knowledge = Arc::new(KnowledgeState::new(store));
    let h = handler(true).await.with_knowledge(knowledge);

    let oversized = Message::RagQueryRequest(RagQueryRequest {
        session_id: SessionId(42),
        embedder_id: "e1".into(),
        query_embedding: vec![1.0, 0.0],
        lsh_keys: vec![0],
        top_k: 1,
        query_text: Some("q".repeat(knowledge_plane::MAX_RAG_QUERY_TEXT_BYTES + 1)),
        document_ids: Vec::new(),
    });
    assert_eq!(
        code(&h.handle(&"peer-a".into(), oversized).await),
        Some(RpcErrorCode::BadRequest)
    );
}

#[tokio::test]
async fn test_supports_native_wire_dtypes_updates_atomically_and_auto_resolves_per_hop() {
    let h = handler(true)
        .await
        .with_wire_quant_mode(protocol::WireQuantMode::Auto);
    assert!(!h.supports_native_wire_dtypes());
    h.set_supports_native_wire_dtypes(true);
    assert!(h.supports_native_wire_dtypes());
    h.set_supports_native_wire_dtypes(false);
    assert!(!h.supports_native_wire_dtypes());

    // Without network attached, Auto treats unknown peer as non-loopback -> Int8PerToken
    assert_eq!(
        h.resolve_hop_wire_dtype("remote-peer", None),
        protocol::WireDType::Int8PerToken
    );
    // Explicit wire_dtype always wins
    assert_eq!(
        h.resolve_hop_wire_dtype("remote-peer", Some(protocol::WireDType::Bf16)),
        protocol::WireDType::Bf16
    );
}

#[tokio::test]
async fn handler_negotiates_aswt_int8_with_v1_peer_and_falls_back_to_fp16_for_legacy_peer() {
    let h = Arc::new(
        handler(true)
            .await
            .with_wire_quant_mode(protocol::WireQuantMode::Int8),
    );
    let net_cfg = control_plane::NetworkConfig {
        listen_addr: "127.0.0.1:0".parse().unwrap(),
        plan: control_plane::LayerPlan {
            total_layers: 28,
            layer_mem_mb: 512,
            max_slice_layers: 28,
            vocab_fingerprint: 0,
        },
        ..control_plane::NetworkConfig::default()
    };
    let net = control_plane::ControlPlaneNetwork::start(net_cfg, h.clone())
        .await
        .unwrap();
    h.attach_network(&net);
    net.registry()
        .configure_coordinator(None, 5000, false, true);

    let mut v1_cap = protocol::PeerCapability {
        peer_id: "peer-v1".to_string(),
        available_ram_mb: 8192,
        available_vram_mb: 8192,
        compute_score: 1.0,
        rtt_bucket_ms: 2,
        layer_range: LayerRange { start: 12, end: 28 },
        execution_mode: protocol::ExecutionMode::TensorSlice,
        specialization: protocol::ComputeSpecialization::default(),
        quantization_capable: true,
        listen_addr: "192.168.0.180:7777".to_string(),
        token_input: false,
        vocab_fingerprint: 0,
        total_layers: Some(28),
        activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
        uptime_pct: 1.0,
        answers_subqueries: false,
        advertised_models: Vec::new(),
        advertised_adapters: Vec::new(),
        build_sha: None,
        compiled_backends: Vec::new(),
    };
    net.registry()
        .register(
            "peer-v1",
            protocol::PeerRegister {
                admission: None,
                capability: v1_cap.clone(),
                role: protocol::NodeRole::ComputeWorker,
                load: protocol::LoadMetrics::default(),
                knowledge: None,
                kv_prefix_bloom: Vec::new(),
                kv_block_tokens: 16,
                allocation_request: protocol::AllocationRequest::Auto,
                hardware: None,
                link_rtt_ms: None,
                wire_quant: None,
            },
        )
        .unwrap();

    // ASWT v1 quantization-capable peer negotiates Int8PerToken with 0 fallbacks.
    assert_eq!(
        h.resolve_hop_wire_dtype("peer-v1", None),
        protocol::WireDType::Int8PerToken
    );
    assert_eq!(net.transport().wire_telemetry().fp16_fallbacks, 0);

    // Legacy peer (activation_wire_version = 0) falls back to F16 and increments counter.
    v1_cap.peer_id = "peer-legacy".to_string();
    v1_cap.activation_wire_version = 0;
    net.registry()
        .register(
            "peer-legacy",
            protocol::PeerRegister {
                admission: None,
                capability: v1_cap.clone(),
                role: protocol::NodeRole::ComputeWorker,
                load: protocol::LoadMetrics::default(),
                knowledge: None,
                kv_prefix_bloom: Vec::new(),
                kv_block_tokens: 16,
                allocation_request: protocol::AllocationRequest::Auto,
                hardware: None,
                link_rtt_ms: None,
                wire_quant: None,
            },
        )
        .unwrap();
    assert_eq!(
        h.resolve_hop_wire_dtype("peer-legacy", Some(protocol::WireDType::Int8PerToken)),
        protocol::WireDType::F16
    );
    assert_eq!(net.transport().wire_telemetry().fp16_fallbacks, 1);

    // Non-quantization-capable peer also falls back to F16 and increments counter.
    v1_cap.peer_id = "peer-noquant".to_string();
    v1_cap.activation_wire_version = protocol::ACTIVATION_WIRE_VERSION;
    v1_cap.quantization_capable = false;
    net.registry()
        .register(
            "peer-noquant",
            protocol::PeerRegister {
                admission: None,
                capability: v1_cap,
                role: protocol::NodeRole::ComputeWorker,
                load: protocol::LoadMetrics::default(),
                knowledge: None,
                kv_prefix_bloom: Vec::new(),
                kv_block_tokens: 16,
                allocation_request: protocol::AllocationRequest::Auto,
                hardware: None,
                link_rtt_ms: None,
                wire_quant: None,
            },
        )
        .unwrap();
    assert_eq!(
        h.resolve_hop_wire_dtype("peer-noquant", None),
        protocol::WireDType::F16
    );
    assert_eq!(net.transport().wire_telemetry().fp16_fallbacks, 2);

    // Auto mode keeps same-host loopback on F16 and remote peer on Int8PerToken,
    // handling bare IP, empty listen_addr, and simulated WAN RTT edges.
    let h_auto = Arc::new(
        handler(true)
            .await
            .with_wire_quant_mode(protocol::WireQuantMode::Auto),
    );
    h_auto.attach_network(&net);
    let mut same_host_cap = protocol::PeerCapability {
        peer_id: "peer-same-host".to_string(),
        available_ram_mb: 8192,
        available_vram_mb: 8192,
        compute_score: 1.0,
        rtt_bucket_ms: 1,
        layer_range: LayerRange { start: 12, end: 28 },
        execution_mode: protocol::ExecutionMode::TensorSlice,
        specialization: protocol::ComputeSpecialization::default(),
        quantization_capable: true,
        listen_addr: "127.0.0.1".to_string(),
        token_input: false,
        vocab_fingerprint: 0,
        total_layers: Some(28),
        activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
        uptime_pct: 1.0,
        answers_subqueries: false,
        advertised_models: Vec::new(),
        advertised_adapters: Vec::new(),
        build_sha: None,
        compiled_backends: Vec::new(),
    };
    net.registry()
        .register(
            "peer-same-host",
            protocol::PeerRegister {
                admission: None,
                capability: same_host_cap.clone(),
                role: protocol::NodeRole::ComputeWorker,
                load: protocol::LoadMetrics::default(),
                knowledge: None,
                kv_prefix_bloom: Vec::new(),
                kv_block_tokens: 16,
                allocation_request: protocol::AllocationRequest::Auto,
                hardware: None,
                link_rtt_ms: None,
                wire_quant: None,
            },
        )
        .unwrap();
    assert_eq!(
        h_auto.resolve_hop_wire_dtype("peer-same-host", None),
        protocol::WireDType::F16
    );

    same_host_cap.peer_id = "peer-empty-addr".to_string();
    same_host_cap.listen_addr = String::new();
    net.registry()
        .register(
            "peer-empty-addr",
            protocol::PeerRegister {
                admission: None,
                capability: same_host_cap,
                role: protocol::NodeRole::ComputeWorker,
                load: protocol::LoadMetrics::default(),
                knowledge: None,
                kv_prefix_bloom: Vec::new(),
                kv_block_tokens: 16,
                allocation_request: protocol::AllocationRequest::Auto,
                hardware: None,
                link_rtt_ms: None,
                wire_quant: None,
            },
        )
        .unwrap();
    assert_eq!(
        h_auto.resolve_hop_wire_dtype("peer-empty-addr", None),
        protocol::WireDType::Int8PerToken
    );

    // Fp16 mode with non-F16/non-Int8 default_wire_dtype (Bf16) preserves default_wire_dtype.
    let h_bf16 = handler(true)
        .await
        .with_wire_quant_mode(protocol::WireQuantMode::Fp16)
        .with_wire_dtype(protocol::WireDType::Bf16);
    assert_eq!(
        h_bf16.resolve_hop_wire_dtype("peer-v1", None),
        protocol::WireDType::Bf16
    );

    net.shutdown().await;
}

#[tokio::test]
async fn chained_two_stage_forward_reports_both_stages_compute_micros_network_micros_and_aswt_int8_bytes(
) {
    use control_plane::NetworkDiscovery;
    let mut e0 = MockBackend::new().with_reference_target();
    e0.load_layer_slice(0, 12).await.unwrap();
    let h0 = Arc::new(
        NodeHandler::new(
            Arc::new(Mutex::new(Box::new(e0))),
            Arc::new(RwLock::new(Some(LayerRange { start: 0, end: 12 }))),
            Arc::new(ActivationQuantizer::new(128)),
            true,
        )
        .with_total_layers(28)
        .with_wire_quant_mode(protocol::WireQuantMode::Int8),
    );
    let mut e1 = MockBackend::new().with_reference_target();
    e1.load_layer_slice(12, 28).await.unwrap();
    let h1 = Arc::new(
        NodeHandler::new(
            Arc::new(Mutex::new(Box::new(e1))),
            Arc::new(RwLock::new(Some(LayerRange { start: 12, end: 28 }))),
            Arc::new(ActivationQuantizer::new(128)),
            true,
        )
        .with_total_layers(28)
        .with_wire_quant_mode(protocol::WireQuantMode::Int8),
    );

    let net_cfg = |total_layers: u16| control_plane::NetworkConfig {
        listen_addr: "127.0.0.1:0".parse().unwrap(),
        plan: control_plane::LayerPlan {
            total_layers,
            layer_mem_mb: 512,
            max_slice_layers: total_layers,
            vocab_fingerprint: 0,
        },
        lan_discovery: false,
        dns_seeds: Vec::new(),
        ..control_plane::NetworkConfig::default()
    };
    let mut net0 = control_plane::ControlPlaneNetwork::start(net_cfg(28), h0.clone())
        .await
        .unwrap();
    let net1 = control_plane::ControlPlaneNetwork::start(net_cfg(28), h1.clone())
        .await
        .unwrap();
    h0.attach_network(&net0);
    h1.attach_network(&net1);

    let addr1 = net1.local_addr().unwrap();
    net0.bootstrap(vec![format!("{}@{}", net1.local_peer_id(), addr1)])
        .await
        .unwrap();
    let cap1 = protocol::PeerCapability {
        peer_id: net1.local_peer_id().clone(),
        available_ram_mb: 8192,
        available_vram_mb: 8192,
        compute_score: 1.0,
        rtt_bucket_ms: 1,
        layer_range: LayerRange { start: 12, end: 28 },
        execution_mode: protocol::ExecutionMode::TensorSlice,
        specialization: protocol::ComputeSpecialization::default(),
        quantization_capable: true,
        listen_addr: addr1.to_string(),
        token_input: false,
        vocab_fingerprint: 0,
        total_layers: Some(28),
        activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
        uptime_pct: 1.0,
        answers_subqueries: false,
        advertised_models: Vec::new(),
        advertised_adapters: Vec::new(),
        build_sha: None,
        compiled_backends: Vec::new(),
    };
    net0.registry()
        .register(
            net1.local_peer_id(),
            protocol::PeerRegister {
                admission: None,
                capability: cap1,
                role: protocol::NodeRole::ComputeWorker,
                load: protocol::LoadMetrics::default(),
                knowledge: None,
                kv_prefix_bloom: Vec::new(),
                kv_block_tokens: 16,
                allocation_request: protocol::AllocationRequest::Auto,
                hardware: None,
                link_rtt_ms: None,
                wire_quant: None,
            },
        )
        .unwrap();

    let req = Message::ForwardRequest(ForwardRequest {
        session_id: SessionId(707),
        sequence_offset: SequenceOffset(0),
        layer_range: LayerRange { start: 0, end: 12 },
        activations: TensorPayload::from_f32(vec![1, 2, 16], &[0.25f32; 32]),
        remaining_hops: vec![protocol::PipelineHop {
            peer_id: net1.local_peer_id().clone(),
            listen_addr: addr1.to_string(),
            layer_range: LayerRange { start: 12, end: 28 },
        }],
        verify_draft_tokens: Some(vec![1]),
        discard_output: false,
        repetition_penalty: 1.0,
        penalty_tokens: Vec::new(),
        draft_id: None,
        draft_probs: Vec::new(),
        adapter_id: None,
        early_exit_threshold: 1.0,
        grammar: None,
        prompt_token_len: 0,
        wire_dtype: Some(protocol::WireDType::Int8PerToken),
        terminal_sample: None,
    });

    let reply = h0.handle(&"gateway-peer".into(), req).await;
    match reply {
        Message::ForwardResponse(resp) => {
            assert_eq!(resp.stage_telemetry.len(), 2);
            let s0 = &resp.stage_telemetry[0];
            let s1 = &resp.stage_telemetry[1];
            assert_eq!(s0.peer_id, *net0.local_peer_id());
            assert_eq!(s0.layer_range, LayerRange { start: 0, end: 12 });
            assert_eq!(
                s0.outbound_wire_dtype,
                Some(protocol::WireDType::Int8PerToken)
            );
            assert!(s0.outbound_wire_bytes > 0);
            assert_eq!(s1.peer_id, *net1.local_peer_id());
            assert_eq!(s1.layer_range, LayerRange { start: 12, end: 28 });
            assert_eq!(s1.downstream_network_micros, 0);
            assert_eq!(s1.outbound_wire_dtype, None);
            assert_eq!(s1.outbound_wire_bytes, 0);
            assert_eq!(resp.compute_micros, s0.compute_micros + s1.compute_micros);
        }
        other => panic!("expected ForwardResponse, got {other:?}"),
    }

    net0.shutdown().await;
    net1.shutdown().await;
}

#[tokio::test]
async fn forward_respects_negotiated_target_wire_dtype_when_wire_dtype_is_none_and_mode_is_auto() {
    use control_plane::NetworkDiscovery;
    let mut e0 = MockBackend::new().with_reference_target();
    e0.load_layer_slice(0, 12).await.unwrap();
    let h0 = Arc::new(
        NodeHandler::new(
            Arc::new(Mutex::new(Box::new(e0))),
            Arc::new(RwLock::new(Some(LayerRange { start: 0, end: 12 }))),
            Arc::new(ActivationQuantizer::new(128)),
            true,
        )
        .with_total_layers(28)
        .with_wire_quant_mode(protocol::WireQuantMode::Auto)
        .with_prefer_lan_fp16(),
    );
    let mut e1 = MockBackend::new().with_reference_target();
    e1.load_layer_slice(12, 28).await.unwrap();
    let h1 = Arc::new(
        NodeHandler::new(
            Arc::new(Mutex::new(Box::new(e1))),
            Arc::new(RwLock::new(Some(LayerRange { start: 12, end: 28 }))),
            Arc::new(ActivationQuantizer::new(128)),
            true,
        )
        .with_total_layers(28)
        .with_wire_quant_mode(protocol::WireQuantMode::Auto),
    );

    let net_cfg = |total_layers: u16, simulated_rtt_ms: u64| control_plane::NetworkConfig {
        listen_addr: "127.0.0.1:0".parse().unwrap(),
        plan: control_plane::LayerPlan {
            total_layers,
            layer_mem_mb: 512,
            max_slice_layers: total_layers,
            vocab_fingerprint: 0,
        },
        lan_discovery: false,
        dns_seeds: Vec::new(),
        transport: control_plane::TransportConfig {
            simulated_rtt_ms,
            ..control_plane::TransportConfig::default()
        },
        ..control_plane::NetworkConfig::default()
    };
    let mut net0 = control_plane::ControlPlaneNetwork::start(net_cfg(28, 4), h0.clone())
        .await
        .unwrap();
    let net1 = control_plane::ControlPlaneNetwork::start(net_cfg(28, 0), h1.clone())
        .await
        .unwrap();
    h0.attach_network(&net0);
    h1.attach_network(&net1);

    let addr1 = net1.local_addr().unwrap();
    net0.bootstrap(vec![format!("{}@{}", net1.local_peer_id(), addr1)])
        .await
        .unwrap();
    // Register remote-host IP so WireCodecNegotiator chooses Int8PerToken (not same-host F16).
    let cap1 = protocol::PeerCapability {
        peer_id: net1.local_peer_id().clone(),
        available_ram_mb: 8192,
        available_vram_mb: 8192,
        compute_score: 1.0,
        rtt_bucket_ms: 2,
        layer_range: LayerRange { start: 12, end: 28 },
        execution_mode: protocol::ExecutionMode::TensorSlice,
        specialization: protocol::ComputeSpecialization::default(),
        quantization_capable: true,
        listen_addr: "192.168.0.180:7777".to_string(),
        token_input: false,
        vocab_fingerprint: 0,
        total_layers: Some(28),
        activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
        uptime_pct: 1.0,
        answers_subqueries: false,
        advertised_models: Vec::new(),
        advertised_adapters: Vec::new(),
        build_sha: None,
        compiled_backends: Vec::new(),
    };
    net0.registry()
        .register(
            net1.local_peer_id(),
            protocol::PeerRegister {
                admission: None,
                capability: cap1,
                role: protocol::NodeRole::ComputeWorker,
                load: protocol::LoadMetrics::default(),
                knowledge: None,
                kv_prefix_bloom: Vec::new(),
                kv_block_tokens: 16,
                allocation_request: protocol::AllocationRequest::Auto,
                hardware: None,
                link_rtt_ms: None,
                wire_quant: None,
            },
        )
        .unwrap();

    let req = Message::ForwardRequest(ForwardRequest {
        session_id: SessionId(708),
        sequence_offset: SequenceOffset(0),
        layer_range: LayerRange { start: 0, end: 12 },
        activations: TensorPayload::from_f32(vec![1, 2, 16], &[0.25f32; 32]),
        remaining_hops: vec![protocol::PipelineHop {
            peer_id: net1.local_peer_id().clone(),
            listen_addr: addr1.to_string(),
            layer_range: LayerRange { start: 12, end: 28 },
        }],
        verify_draft_tokens: Some(vec![1]),
        discard_output: false,
        repetition_penalty: 1.0,
        penalty_tokens: Vec::new(),
        draft_id: None,
        draft_probs: Vec::new(),
        adapter_id: None,
        early_exit_threshold: 1.0,
        grammar: None,
        prompt_token_len: 0,
        wire_dtype: None,
        terminal_sample: None,
    });

    let reply = h0.handle(&"gateway-peer".into(), req).await;
    match reply {
        Message::ForwardResponse(resp) => {
            assert_eq!(resp.stage_telemetry.len(), 2);
            assert_eq!(
                resp.stage_telemetry[0].outbound_wire_dtype,
                Some(protocol::WireDType::Int8PerToken)
            );
        }
        other => panic!("expected ForwardResponse, got {other:?}"),
    }

    net0.shutdown().await;
    net1.shutdown().await;
}
