//! Tests for opt-in Inference Receipt (`H-03`) gateway attachment and canonical output hashing.

use super::super::cache::CachedCompletion;
use super::super::chat::chat_completions;
use super::super::rag_research::{deep_research_endpoint, rag_query};
use super::super::tests::test_state;
use super::super::tools_json::OpenAiToolCall;
use axum::body::to_bytes;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::Json;
use knowledge_plane::{DeterministicHashEmbedder, EmbeddingProvider, LocalVectorStore};
use protocol::signing::jcs::canonicalize_jcs;
use protocol::signing::receipt::{
    hash_rag_chunk_blake3, verify_inference_receipt, SignedInferenceReceipt,
};
use protocol::signing::SigningError;
use protocol::{QueryAnswerer, Result as ProtocolResult};
use serde_json::{json, Value};
use std::sync::Arc;

struct StaticAnswerer(String);

#[async_trait::async_trait]
impl QueryAnswerer for StaticAnswerer {
    async fn answer(
        &self,
        _query: &str,
        _context: &str,
        _max_tokens: u32,
    ) -> ProtocolResult<(String, u32)> {
        Ok((self.0.clone(), 4))
    }
}

fn decode_sse_json_events(body: &[u8]) -> Vec<Value> {
    let text = String::from_utf8_lossy(body);
    text.split("\n\n")
        .filter_map(|frame| {
            let data = frame
                .lines()
                .filter_map(|l| l.strip_prefix("data:"))
                .map(str::trim)
                .collect::<Vec<_>>()
                .join("\n");
            if data.is_empty() || data == "[DONE]" {
                return None;
            }
            serde_json::from_str::<Value>(&data).ok()
        })
        .collect()
}

#[tokio::test]
async fn receipts_omitted_by_default_across_chat_rag_and_research() {
    let mut state = test_state(None).await;
    state.answerer = Some(Arc::new(StaticAnswerer("clean answer".to_string())));

    let resp = chat_completions(
        State(state.clone()),
        None,
        HeaderMap::new(),
        Json(
            serde_json::from_value(json!({
                "model": "swarm-auto",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": false,
                "max_tokens": 4
            }))
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    let json_body: Value = serde_json::from_slice(&body).unwrap();
    assert!(
        json_body.get("inference_receipt").is_none(),
        "inference_receipt must be omitted when disabled by default"
    );

    let rag_resp = rag_query(
        State(state.clone()),
        None,
        HeaderMap::new(),
        Json(serde_json::from_value(json!({"query": "hello"})).unwrap()),
    )
    .await;
    assert_eq!(rag_resp.status(), StatusCode::OK);
    let rag_body = to_bytes(rag_resp.into_body(), 1024 * 1024).await.unwrap();
    let rag_json: Value = serde_json::from_slice(&rag_body).unwrap();
    assert!(rag_json.get("inference_receipt").is_none());

    let res_resp = deep_research_endpoint(
        State(state),
        None,
        HeaderMap::new(),
        Json(serde_json::from_value(json!({"query": "hello", "stream": false})).unwrap()),
    )
    .await;
    assert_eq!(res_resp.status(), StatusCode::OK);
    let res_body = to_bytes(res_resp.into_body(), 1024 * 1024).await.unwrap();
    let res_json: Value = serde_json::from_slice(&res_body).unwrap();
    assert!(res_json.get("inference_receipt").is_none());
}
#[tokio::test]
async fn chat_completion_blocking_and_cached_produce_verifiable_receipt() {
    let state = test_state(None).await.with_inference_receipts(true, true);
    let resolver = state.net.key_resolver();

    let mut headers = HeaderMap::new();
    headers.insert("x-harmony-tenant", HeaderValue::from_static("tenant-a"));
    headers.insert(
        "x-harmony-parent-task-id",
        HeaderValue::from_static("parent-123"),
    );

    let req_val = json!({
        "model": "swarm-auto",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": false,
        "max_tokens": 4
    });

    let resp1 = chat_completions(
        State(state.clone()),
        None,
        headers.clone(),
        Json(serde_json::from_value(req_val.clone()).unwrap()),
    )
    .await;
    assert_eq!(resp1.status(), StatusCode::OK);
    let body1 = to_bytes(resp1.into_body(), 1024 * 1024).await.unwrap();
    let v1: Value = serde_json::from_slice(&body1).unwrap();
    let content1 = v1["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();
    let signed1: SignedInferenceReceipt =
        serde_json::from_value(v1["inference_receipt"].clone()).unwrap();
    assert_eq!(signed1.receipt.caller_tenant.as_deref(), Some("tenant-a"));
    assert_eq!(
        signed1.receipt.parent_task_id.as_deref(),
        Some("parent-123")
    );
    assert!(signed1.receipt.eu_ai_act_art50.is_some());
    assert!(!signed1.receipt.peer_ids.is_empty());
    assert!(!signed1.receipt.layer_ranges.is_empty());
    verify_inference_receipt(&signed1, content1.as_bytes(), &resolver, None).unwrap();

    let mut tampered_out = content1.as_bytes().to_vec();
    tampered_out.push(b'!');
    assert!(matches!(
        verify_inference_receipt(&signed1, &tampered_out, &resolver, None),
        Err(SigningError::OutputHashMismatch)
    ));

    let resp2 = chat_completions(
        State(state),
        None,
        headers,
        Json(serde_json::from_value(req_val).unwrap()),
    )
    .await;
    assert_eq!(resp2.status(), StatusCode::OK);
    assert_eq!(resp2.headers().get("x-harmony-cache").unwrap(), "HIT");
    let body2 = to_bytes(resp2.into_body(), 1024 * 1024).await.unwrap();
    let v2: Value = serde_json::from_slice(&body2).unwrap();
    assert_eq!(v2["swarm_telemetry"]["cache_hit"], "exact");
    let signed2: SignedInferenceReceipt =
        serde_json::from_value(v2["inference_receipt"].clone()).unwrap();
    verify_inference_receipt(&signed2, content1.as_bytes(), &resolver, None).unwrap();
}

#[tokio::test]
async fn chat_completion_sse_and_tool_calls_pin_exact_output_bytes() {
    let state = test_state(None).await;
    let resolver = state.net.key_resolver();

    let mut headers = HeaderMap::new();
    headers.insert(
        "x-harmony-include-receipt",
        HeaderValue::from_static("true"),
    );

    let resp = chat_completions(
        State(state.clone()),
        None,
        headers.clone(),
        Json(
            serde_json::from_value(json!({
                "model": "swarm-auto",
                "messages": [{"role": "user", "content": "stream me"}],
                "stream": true,
                "max_tokens": 4
            }))
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    let events = decode_sse_json_events(&body);
    let summary = events.last().expect("final summary chunk");
    let mut full_text = String::new();
    for ev in &events {
        if let Some(s) = ev["choices"][0]["delta"]["content"].as_str() {
            full_text.push_str(s);
        }
    }
    let signed: SignedInferenceReceipt =
        serde_json::from_value(summary["inference_receipt"].clone()).unwrap();
    verify_inference_receipt(&signed, full_text.as_bytes(), &resolver, None).unwrap();

    let calls: Vec<OpenAiToolCall> = vec![serde_json::from_value(json!({
        "id": "call_1",
        "type": "function",
        "function": {
            "name": "lookup",
            "arguments": "{\"q\":\"test\"}"
        }
    }))
    .unwrap()];
    let bytes_only_calls = super::canonical_chat_output_bytes(None, Some(&calls));
    let expected_only_calls = canonicalize_jcs(&serde_json::to_value(&calls).unwrap()).unwrap();
    assert_eq!(bytes_only_calls, expected_only_calls);

    let bytes_both = super::canonical_chat_output_bytes(Some("thinking"), Some(&calls));
    let expected_both = canonicalize_jcs(&json!({
        "content": "thinking",
        "tool_calls": calls,
    }))
    .unwrap();
    assert_eq!(bytes_both, expected_both);
}

#[tokio::test]
async fn rag_and_deep_research_attach_receipts_without_raw_chunk_leakage() {
    let secret_phrase = "CONFIDENTIAL_CORPUS_STRING_998877";
    let embedder = Arc::new(DeterministicHashEmbedder::new(
        crate::rag::HASH_EMBEDDING_DIM,
    ));
    let emb = embedder
        .embed(&[secret_phrase.to_string()])
        .await
        .unwrap()
        .pop()
        .unwrap();
    let mut store = LocalVectorStore::new(embedder.id(), crate::rag::HASH_EMBEDDING_DIM);
    store
        .add_chunk(
            "doc-secret.txt#0".to_string(),
            secret_phrase.to_string(),
            emb,
        )
        .unwrap();
    let ks = Arc::new(crate::rag::KnowledgeState::new(store));

    let mut state = test_state(None)
        .await
        .with_knowledge_engine(embedder, Some(ks))
        .with_inference_receipts(true, true);
    state.answerer = Some(Arc::new(StaticAnswerer("synthesized answer".to_string())));
    let resolver = state.net.key_resolver();

    let rag_resp = rag_query(
        State(state.clone()),
        None,
        HeaderMap::new(),
        Json(serde_json::from_value(json!({"query": secret_phrase, "max_tokens": 8})).unwrap()),
    )
    .await;
    assert_eq!(rag_resp.status(), StatusCode::OK);
    let rag_bytes = to_bytes(rag_resp.into_body(), 1024 * 1024).await.unwrap();
    let rag_json: Value = serde_json::from_slice(&rag_bytes).unwrap();
    let receipt_val = rag_json["inference_receipt"].clone();
    let receipt_str = serde_json::to_string(&receipt_val).unwrap();
    assert!(
        !receipt_str.contains(secret_phrase),
        "raw RAG chunk text must NEVER appear in serialized receipt"
    );
    let signed_rag: SignedInferenceReceipt = serde_json::from_value(receipt_val).unwrap();
    assert_eq!(
        signed_rag.receipt.rag_chunk_blake3,
        vec![hash_rag_chunk_blake3(secret_phrase.as_bytes())]
    );
    let rag_answer = rag_json["answer"].as_str().unwrap_or("");
    verify_inference_receipt(&signed_rag, rag_answer.as_bytes(), &resolver, None).unwrap();

    let res_resp = deep_research_endpoint(
        State(state.clone()),
        None,
        HeaderMap::new(),
        Json(serde_json::from_value(json!({"query": secret_phrase, "stream": false})).unwrap()),
    )
    .await;
    assert_eq!(res_resp.status(), StatusCode::OK);
    let res_bytes = to_bytes(res_resp.into_body(), 1024 * 1024).await.unwrap();
    let res_json: Value = serde_json::from_slice(&res_bytes).unwrap();
    let signed_res: SignedInferenceReceipt =
        serde_json::from_value(res_json["inference_receipt"].clone()).unwrap();
    let res_answer = res_json["answer"].as_str().unwrap();
    verify_inference_receipt(&signed_res, res_answer.as_bytes(), &resolver, None).unwrap();
    assert_eq!(
        signed_res.receipt.rag_chunk_blake3,
        vec![hash_rag_chunk_blake3(secret_phrase.as_bytes())]
    );

    let sse_resp = deep_research_endpoint(
        State(state),
        None,
        HeaderMap::new(),
        Json(serde_json::from_value(json!({"query": secret_phrase, "stream": true})).unwrap()),
    )
    .await;
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let sse_bytes = to_bytes(sse_resp.into_body(), 1024 * 1024).await.unwrap();
    let events = decode_sse_json_events(&sse_bytes);
    let final_ev = events
        .into_iter()
        .find(|e| e["type"] == "final_answer")
        .expect("final_answer SSE event");
    let signed_sse: SignedInferenceReceipt =
        serde_json::from_value(final_ev["inference_receipt"].clone()).unwrap();
    let sse_answer = final_ev["answer"].as_str().unwrap();
    verify_inference_receipt(&signed_sse, sse_answer.as_bytes(), &resolver, None).unwrap();
}

#[tokio::test]
async fn receipt_helpers_and_semantic_cache_hit_cover_all_branches() {
    let manifest_hex = "a".repeat(64);
    let mut state = test_state(None)
        .await
        .with_inference_receipts(false, false)
        .with_model_provenance(Some("deadbeef1234".to_string()), Some(manifest_hex.clone()));
    state.total_layers_hint = Some(16);
    let resolver = state.net.key_resolver();

    let mut headers = HeaderMap::new();
    headers.insert("x-harmony-include-receipt", HeaderValue::from_static("yes"));
    let ctx = super::extract_receipt_context(&state, &headers);
    assert!(ctx.include_receipt);

    assert!(super::canonical_chat_output_bytes(None, None).is_empty());

    // Build completion with empty stages + speculative stats
    let completion = CachedCompletion {
        text: "speculative output".to_string(),
        prompt_tokens: 3,
        tokens_generated: 2,
        ttft_ms: 1.0,
        total_latency_ms: 2.0,
        compute_latency_ms: 1.5,
        network_latency_ms: 0.5,
        tokens_per_second: 100.0,
        acceptance_rate: 1.0,
        stage_hops: 1,
        cross_host_hops: 0,
        wire_quant: "fp16",
        wire_bytes: 64,
        stages: Vec::new(),
        kv_quant_mode: "none",
        kv_compression_ratio: 1.0,
        early_exit_layer: None,
        active_adapter: None,
        rag_route_peers: Vec::new(),
        tool_calls: None,
        proposed_draft_tokens: 2,
        accepted_draft_tokens: 2,
        draft_steps: 1,
        draft_bypassed_steps: 0,
        hop_amortization_ratio: 1.0,
        moe_telemetry: compute_plane::MoeStepTelemetry::default(),
        queue_wait_ms: 0.0,
        recovery_ms: 0.0,
        recovery_reason: None,
        replayed_tokens: 0,
        relay_fallback_used: false,
        prefill_latency_ms: 0.0,
        decode_latency_ms: 0.0,
        decode_tokens_per_second: 0.0,
    };
    let signed = super::build_completion_receipt(&state, &ctx, "repo/model", "t-1", &completion)
        .expect("signed receipt");
    assert_eq!(signed.receipt.model_ref, "repo/model@deadbeef1234");
    assert_eq!(signed.receipt.weight_manifest_hash, manifest_hex);
    assert!(signed.receipt.speculative);
    assert_eq!(signed.receipt.peer_ids, vec![state.local_peer_id.clone()]);
    assert_eq!(
        signed.receipt.layer_ranges,
        vec![protocol::LayerRange { start: 0, end: 16 }]
    );
    verify_inference_receipt(&signed, b"speculative output", &resolver, None).unwrap();

    // RAG receipt without completion (retrieval-only /v1/rag/query)
    let rag_signed = super::build_rag_receipt(
        &state,
        &ctx,
        "repo/model@pinned",
        "rag-1",
        None,
        vec!["b".repeat(64)],
        None,
    )
    .expect("rag receipt");
    assert_eq!(rag_signed.receipt.model_ref, "repo/model@pinned");
    verify_inference_receipt(&rag_signed, b"", &resolver, None).unwrap();

    // RAG receipt with completion (empty stages fallback) and fail-closed invalid digest
    let rag_with_comp = super::build_rag_receipt(
        &state,
        &ctx,
        "repo/model",
        "rag-2",
        Some("speculative output"),
        vec!["b".repeat(64)],
        Some(&completion),
    )
    .expect("rag receipt with completion");
    verify_inference_receipt(&rag_with_comp, b"speculative output", &resolver, None).unwrap();
    assert!(super::build_rag_receipt(
        &state,
        &ctx,
        "repo/model",
        "rag-bad",
        Some("x"),
        vec!["raw-text-leak".to_string()],
        None,
    )
    .is_none());

    // Research receipt with explicit peers_used and fail-closed invalid digest
    let res_signed = super::build_research_receipt(
        &state,
        &ctx,
        "repo/model",
        "res-1",
        "answer",
        vec!["c".repeat(64)],
        &["peer-x".to_string()],
    )
    .expect("research receipt");
    assert_eq!(res_signed.receipt.peer_ids, vec!["peer-x".to_string()]);
    verify_inference_receipt(&res_signed, b"answer", &resolver, None).unwrap();
    assert!(super::build_research_receipt(
        &state,
        &ctx,
        "repo/model",
        "res-bad",
        "answer",
        vec!["raw-text-leak".to_string()],
        &[],
    )
    .is_none());

    // Semantic cache hit + cached SSE response
    let sem_state = test_state(None)
        .await
        .with_response_caching(16, Some(0.5))
        .with_inference_receipts(true, false);
    let sem_resolver = sem_state.net.key_resolver();
    let r1 = chat_completions(
        State(sem_state.clone()),
        None,
        HeaderMap::new(),
        Json(
            serde_json::from_value(json!({
                "model": "swarm-auto",
                "messages": [{"role": "user", "content": "semantic query alpha"}],
                "stream": false,
                "max_tokens": 4
            }))
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(r1.status(), StatusCode::OK);
    let r2 = chat_completions(
        State(sem_state),
        None,
        HeaderMap::new(),
        Json(
            serde_json::from_value(json!({
                "model": "swarm-auto",
                "messages": [{"role": "user", "content": "semantic query alpha"}],
                "stream": true,
                "max_tokens": 4,
                "cache_nonce": "bypass-exact-only"
            }))
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(r2.status(), StatusCode::OK);
    let sse_body = to_bytes(r2.into_body(), 1024 * 1024).await.unwrap();
    let events = decode_sse_json_events(&sse_body);
    let summary = events.last().expect("summary");
    let mut full = String::new();
    for ev in &events {
        if let Some(s) = ev["choices"][0]["delta"]["content"].as_str() {
            full.push_str(s);
        }
    }
    let signed_sem: SignedInferenceReceipt =
        serde_json::from_value(summary["inference_receipt"].clone()).unwrap();
    verify_inference_receipt(&signed_sem, full.as_bytes(), &sem_resolver, None).unwrap();
}
