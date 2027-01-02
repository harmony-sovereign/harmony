use crate::handler::{NodeHandler, SharedEngine};
use compute_plane::MockBackend;
use control_plane::RequestHandler;
use latency_engine::ActivationQuantizer;
use protocol::{
    DiscoCommitRequest, DiscoDraftRequest, DraftId, ForwardRequest, InferenceEngine, LayerRange,
    Message, SequenceOffset, SessionId, TensorPayload,
};
use std::sync::{Arc, RwLock};
use tokio::sync::Mutex;

const RANGE: LayerRange = LayerRange { start: 0, end: 8 };

async fn test_handler() -> NodeHandler {
    let mut engine = MockBackend::new().with_reference_target();
    engine.load_layer_slice(0, 8).await.unwrap();
    let engine: SharedEngine = Arc::new(Mutex::new(Box::new(engine)));
    NodeHandler::new(
        engine,
        Arc::new(RwLock::new(Some(RANGE))),
        Arc::new(ActivationQuantizer::new(128)),
        false,
    )
    .with_total_layers(8)
}

#[tokio::test]
async fn test_duplicate_draft_id_forward_and_commit_are_idempotent() {
    let h = test_handler().await;
    let from = "peer-a".to_string();

    // Forward 7 tokens at offset 0 with DraftId(1) twice.
    let values = vec![0.5f32; 7 * 4];
    let fwd = Message::ForwardRequest(ForwardRequest {
        session_id: SessionId(1),
        sequence_offset: SequenceOffset(0),
        layer_range: RANGE,
        activations: TensorPayload::from_f32(vec![1, 7, 4], &values).with_sequence_offset(0),
        remaining_hops: Vec::new(),
        verify_draft_tokens: None,
        discard_output: false,
        repetition_penalty: 1.0,
        penalty_tokens: Vec::new(),
        draft_id: Some(DraftId(1)),
        draft_probs: Vec::new(),
        adapter_id: None,
        early_exit_threshold: 1.0,
        grammar: None,
        prompt_token_len: 0,
        wire_dtype: None,
        terminal_sample: None,
    });

    let first_reply = h.handle(&from, fwd.clone()).await;
    assert!(matches!(first_reply, Message::ForwardResponse(_)));

    let second_reply = h.handle(&from, fwd).await;
    assert_eq!(
        second_reply, first_reply,
        "duplicate ForwardRequest with same DraftId must return cached response without OffsetMismatch"
    );

    // Commit DraftId(1) at committed_kv_len = 5 twice.
    let commit = Message::DiscoCommitRequest(DiscoCommitRequest {
        session_id: SessionId(1),
        draft_id: DraftId(1),
        committed_kv_len: 5,
    });
    assert_eq!(
        h.handle(&from, commit.clone()).await,
        Message::Ack(protocol::Ack)
    );
    assert_eq!(h.handle(&from, commit).await, Message::Ack(protocol::Ack));

    // A subsequent forward at offset 5 must succeed (proving KV offset is 5, not 10 or 14).
    let next_values = vec![0.25f32; 4];
    let next_fwd = Message::ForwardRequest(ForwardRequest {
        session_id: SessionId(1),
        sequence_offset: SequenceOffset(5),
        layer_range: RANGE,
        activations: TensorPayload::from_f32(vec![1, 1, 4], &next_values).with_sequence_offset(5),
        remaining_hops: Vec::new(),
        verify_draft_tokens: None,
        discard_output: false,
        repetition_penalty: 1.0,
        penalty_tokens: Vec::new(),
        draft_id: Some(DraftId(2)),
        draft_probs: Vec::new(),
        adapter_id: None,
        early_exit_threshold: 1.0,
        grammar: None,
        prompt_token_len: 0,
        wire_dtype: None,
        terminal_sample: None,
    });
    assert!(
        matches!(h.handle(&from, next_fwd).await, Message::ForwardResponse(_)),
        "KV offset after idempotent commit must be 5"
    );
}

#[tokio::test]
async fn test_disco_draft_request_deduplicates_on_retry() {
    let mut engine = MockBackend::new().with_reference_target();
    engine.load_layer_slice(0, 8).await.unwrap();
    let engine: SharedEngine = Arc::new(Mutex::new(Box::new(engine)));
    let h = NodeHandler::new(
        engine,
        Arc::new(RwLock::new(Some(RANGE))),
        Arc::new(ActivationQuantizer::new(128)),
        false,
    )
    .with_total_layers(8)
    .with_token_slice_input();

    let req = Message::DiscoDraftRequest(DiscoDraftRequest {
        session_id: SessionId(9),
        draft_id: DraftId(1),
        sequence_offset: SequenceOffset(0),
        anchor_token: 42,
        candidate_tokens: vec![
            compute_plane::reference_token(1),
            compute_plane::reference_token(2) ^ 1,
            compute_plane::reference_token(3),
        ],
        draft_probs: vec![0.9, 0.8, 0.7],
        repetition_penalty: 1.0,
        penalty_tokens: Vec::new(),
    });
    let from = "peer-b".to_string();
    let first = h.handle(&from, req.clone()).await;
    let Message::DiscoVerifyResponse(resp) = &first else {
        panic!("expected DiscoVerifyResponse, got {first:?}");
    };
    assert_eq!(resp.draft_id, DraftId(1));
    assert_eq!(resp.accepted_count, 1);
    assert_eq!(resp.settled_kv_len, 2);

    // Retrying the exact DiscoDraftRequest returns the identical cached DiscoVerifyResponse.
    let retry = h.handle(&from, req).await;
    assert_eq!(retry, first);
}
