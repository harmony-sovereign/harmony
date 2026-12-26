use super::super::chat::{chat_completions, ChatCompletionRequest, ChatMessage};
use super::super::tests::test_state_with_counting_engine;
use axum::body::to_bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::Json;
use serde_json::Value;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

#[tokio::test]
async fn test_singleflight_coalesces_10_concurrent_identical_sse_and_json_requests() {
    let forwards = Arc::new(AtomicUsize::new(0));
    let state =
        test_state_with_counting_engine(forwards.clone(), Duration::from_millis(40), 256, None)
            .await;

    let mut handles = Vec::with_capacity(10);
    for idx in 0..10usize {
        let state = state.clone();
        let stream = idx % 2 == 0;
        handles.push(tokio::spawn(async move {
            let req = ChatCompletionRequest {
                model: Some("swarm-auto".to_string()),
                messages: vec![ChatMessage::text("user", "coalesce identical prompt")],
                stream: Some(stream),
                max_tokens: Some(4),
                repetition_penalty: None,
                temperature: None,
                seed: None,
                user: None,
                cache_nonce: None,
                tools: None,
                tool_choice: None,
                response_format: None,
            };
            let resp = chat_completions(State(state), None, HeaderMap::new(), Json(req)).await;
            assert_eq!(resp.status(), StatusCode::OK);
            let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
            (stream, String::from_utf8_lossy(&bytes).into_owned())
        }));
    }

    let mut texts = Vec::with_capacity(10);
    for h in handles {
        let (stream, body) = h.await.unwrap();
        if stream {
            assert!(
                body.contains("data: [DONE]"),
                "SSE must end with [DONE]: {body}"
            );
            let mut combined = String::new();
            for line in body.lines() {
                let Some(payload) = line.strip_prefix("data: ") else {
                    continue;
                };
                if payload == "[DONE]" {
                    continue;
                }
                if let Ok(v) = serde_json::from_str::<Value>(payload) {
                    if let Some(delta) = v["choices"][0]["delta"]["content"].as_str() {
                        combined.push_str(delta);
                    }
                }
            }
            texts.push(combined);
        } else {
            let v: Value = serde_json::from_str(&body).unwrap();
            let content = v["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .to_string();
            texts.push(content);
        }
    }

    assert_eq!(
        forwards.load(Ordering::SeqCst),
        1,
        "10 concurrent identical requests must coalesce into 1 swarm forward pass"
    );
    let expected = &texts[0];
    assert!(!expected.is_empty());
    for t in &texts {
        assert_eq!(t, expected);
    }

    state.net.shutdown().await;
}

#[tokio::test]
async fn test_exact_lru_and_turboquant_semantic_cache_hit_thresholds() {
    // 1) Default: semantic cache disabled (None), exact cache enabled (256).
    let forwards_default = Arc::new(AtomicUsize::new(0));
    let state_default = test_state_with_counting_engine(
        forwards_default.clone(),
        Duration::from_millis(5),
        256,
        None,
    )
    .await;

    let req1 = basic_chat_request("distributed speculative decoding latency", false);
    let resp1 = chat_completions(
        State(state_default.clone()),
        None,
        HeaderMap::new(),
        Json(req1),
    )
    .await;
    assert_eq!(resp1.status(), StatusCode::OK);
    let json1: Value =
        serde_json::from_slice(&to_bytes(resp1.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(json1["swarm_telemetry"]["cache_hit"], "none");
    assert_eq!(forwards_default.load(Ordering::SeqCst), 1);

    // Repeat identical request -> Exact cache hit with 0 new forwards.
    let req1_repeat = basic_chat_request("distributed speculative decoding latency", false);
    let resp1_repeat = chat_completions(
        State(state_default.clone()),
        None,
        HeaderMap::new(),
        Json(req1_repeat),
    )
    .await;
    assert_eq!(resp1_repeat.status(), StatusCode::OK);
    let json1_repeat: Value = serde_json::from_slice(
        &to_bytes(resp1_repeat.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(json1_repeat["swarm_telemetry"]["cache_hit"], "exact");
    assert_eq!(forwards_default.load(Ordering::SeqCst), 1);

    // Paraphrased query with semantic cache disabled (None) -> live forward (cache_hit: "none").
    let req_paraphrase_off =
        basic_chat_request("what is distributed speculative decoding latency", false);
    let resp_off = chat_completions(
        State(state_default.clone()),
        None,
        HeaderMap::new(),
        Json(req_paraphrase_off),
    )
    .await;
    assert_eq!(resp_off.status(), StatusCode::OK);
    let json_off: Value =
        serde_json::from_slice(&to_bytes(resp_off.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(json_off["swarm_telemetry"]["cache_hit"], "none");
    assert_eq!(forwards_default.load(Ordering::SeqCst), 2);
    state_default.net.shutdown().await;

    // 2) Semantic cache enabled at threshold 0.85: paraphrased query hits semantically.
    let forwards_sem = Arc::new(AtomicUsize::new(0));
    let state_sem = test_state_with_counting_engine(
        forwards_sem.clone(),
        Duration::from_millis(5),
        256,
        Some(0.85),
    )
    .await;

    let req_seed = basic_chat_request("distributed speculative decoding latency", false);
    let resp_seed = chat_completions(
        State(state_sem.clone()),
        None,
        HeaderMap::new(),
        Json(req_seed),
    )
    .await;
    assert_eq!(resp_seed.status(), StatusCode::OK);
    assert_eq!(forwards_sem.load(Ordering::SeqCst), 1);

    let req_paraphrase_on =
        basic_chat_request("what is distributed speculative decoding latency", false);
    let resp_sem = chat_completions(
        State(state_sem.clone()),
        None,
        HeaderMap::new(),
        Json(req_paraphrase_on),
    )
    .await;
    assert_eq!(resp_sem.status(), StatusCode::OK);
    let json_sem: Value =
        serde_json::from_slice(&to_bytes(resp_sem.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(json_sem["swarm_telemetry"]["cache_hit"], "semantic");
    assert_eq!(forwards_sem.load(Ordering::SeqCst), 1);

    state_sem.net.shutdown().await;
}

fn basic_chat_request(prompt: &str, stream: bool) -> ChatCompletionRequest {
    ChatCompletionRequest {
        model: Some("swarm-auto".to_string()),
        messages: vec![ChatMessage::text("user", prompt)],
        stream: Some(stream),
        max_tokens: Some(4),
        repetition_penalty: None,
        temperature: None,
        seed: None,
        user: None,
        cache_nonce: None,
        tools: None,
        tool_choice: None,
        response_format: None,
    }
}

#[tokio::test]
async fn chat_completions_sets_x_harmony_cache_miss_then_hit_across_json_and_sse() {
    let forwards = Arc::new(AtomicUsize::new(0));
    let state =
        test_state_with_counting_engine(forwards.clone(), Duration::from_millis(5), 256, None)
            .await;

    // 1. Cold JSON request -> X-Harmony-Cache: MISS, X-Harmony-Cache-Tier: none
    let resp_json_miss = chat_completions(
        State(state.clone()),
        None,
        HeaderMap::new(),
        Json(basic_chat_request("cache header json prompt", false)),
    )
    .await;
    assert_eq!(resp_json_miss.status(), StatusCode::OK);
    assert_eq!(
        resp_json_miss
            .headers()
            .get("x-harmony-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    assert_eq!(
        resp_json_miss
            .headers()
            .get("x-harmony-cache-tier")
            .and_then(|v| v.to_str().ok()),
        Some("none")
    );
    assert!(resp_json_miss
        .headers()
        .get("x-harmony-wire-quant")
        .is_some());
    assert!(resp_json_miss
        .headers()
        .get("x-harmony-stage-hops")
        .is_some());

    // 2. Warm JSON request -> X-Harmony-Cache: HIT, X-Harmony-Cache-Tier: exact
    let resp_json_hit = chat_completions(
        State(state.clone()),
        None,
        HeaderMap::new(),
        Json(basic_chat_request("cache header json prompt", false)),
    )
    .await;
    assert_eq!(resp_json_hit.status(), StatusCode::OK);
    assert_eq!(
        resp_json_hit
            .headers()
            .get("x-harmony-cache")
            .and_then(|v| v.to_str().ok()),
        Some("HIT")
    );
    assert_eq!(
        resp_json_hit
            .headers()
            .get("x-harmony-cache-tier")
            .and_then(|v| v.to_str().ok()),
        Some("exact")
    );

    // 3. Cold SSE request -> X-Harmony-Cache: MISS, then Warm SSE -> X-Harmony-Cache: HIT
    let resp_sse_miss = chat_completions(
        State(state.clone()),
        None,
        HeaderMap::new(),
        Json(basic_chat_request("cache header sse prompt", true)),
    )
    .await;
    assert_eq!(resp_sse_miss.status(), StatusCode::OK);
    assert_eq!(
        resp_sse_miss
            .headers()
            .get("x-harmony-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let _ = to_bytes(resp_sse_miss.into_body(), usize::MAX)
        .await
        .unwrap();

    let resp_sse_hit = chat_completions(
        State(state.clone()),
        None,
        HeaderMap::new(),
        Json(basic_chat_request("cache header sse prompt", true)),
    )
    .await;
    assert_eq!(resp_sse_hit.status(), StatusCode::OK);
    assert_eq!(
        resp_sse_hit
            .headers()
            .get("x-harmony-cache")
            .and_then(|v| v.to_str().ok()),
        Some("HIT")
    );

    state.net.shutdown().await;
}

#[tokio::test]
async fn x_harmony_cache_bypass_and_cache_control_no_cache_force_cold_miss() {
    let forwards = Arc::new(AtomicUsize::new(0));
    let state =
        test_state_with_counting_engine(forwards.clone(), Duration::from_millis(5), 256, None)
            .await;

    let resp1 = chat_completions(
        State(state.clone()),
        None,
        HeaderMap::new(),
        Json(basic_chat_request("bypass cache prompt", false)),
    )
    .await;
    assert_eq!(resp1.status(), StatusCode::OK);
    assert_eq!(forwards.load(Ordering::SeqCst), 1);

    let mut bypass_headers = HeaderMap::new();
    bypass_headers.insert("x-harmony-cache-bypass", "1".parse().unwrap());
    let resp2 = chat_completions(
        State(state.clone()),
        None,
        bypass_headers,
        Json(basic_chat_request("bypass cache prompt", false)),
    )
    .await;
    assert_eq!(resp2.status(), StatusCode::OK);
    assert_eq!(
        resp2
            .headers()
            .get("x-harmony-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    assert_eq!(forwards.load(Ordering::SeqCst), 2);

    let mut no_cache_headers = HeaderMap::new();
    no_cache_headers.insert(
        axum::http::header::CACHE_CONTROL,
        "no-cache".parse().unwrap(),
    );
    let resp3 = chat_completions(
        State(state.clone()),
        None,
        no_cache_headers,
        Json(basic_chat_request("bypass cache prompt", false)),
    )
    .await;
    assert_eq!(resp3.status(), StatusCode::OK);
    assert_eq!(
        resp3
            .headers()
            .get("x-harmony-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    assert_eq!(forwards.load(Ordering::SeqCst), 3);

    // Cache-Control: no-store forces cold miss AND skips storing in exact_cache.
    let mut no_store_headers = HeaderMap::new();
    no_store_headers.insert(
        axum::http::header::CACHE_CONTROL,
        "no-store".parse().unwrap(),
    );
    let resp4 = chat_completions(
        State(state.clone()),
        None,
        no_store_headers,
        Json(basic_chat_request("no store fresh prompt", false)),
    )
    .await;
    assert_eq!(resp4.status(), StatusCode::OK);
    assert_eq!(forwards.load(Ordering::SeqCst), 4);

    // Subsequent identical request without no-store is still a MISS because no-store did not cache.
    let resp5 = chat_completions(
        State(state.clone()),
        None,
        HeaderMap::new(),
        Json(basic_chat_request("no store fresh prompt", false)),
    )
    .await;
    assert_eq!(resp5.status(), StatusCode::OK);
    assert_eq!(
        resp5
            .headers()
            .get("x-harmony-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    assert_eq!(forwards.load(Ordering::SeqCst), 5);

    state.net.shutdown().await;
}

#[test]
fn canonical_request_hash_distinguishes_seed_and_temperature() {
    use super::canonical_request_hash;

    let turns = vec![("user".to_string(), "hello".to_string())];
    let base = canonical_request_hash(
        "qwen",
        None,
        1,
        128,
        1.1,
        Some(0.2),
        Some(42),
        None,
        None,
        &turns,
        None,
    );
    let diff_seed = canonical_request_hash(
        "qwen",
        None,
        1,
        128,
        1.1,
        Some(0.2),
        Some(43),
        None,
        None,
        &turns,
        None,
    );
    let diff_temp = canonical_request_hash(
        "qwen",
        None,
        1,
        128,
        1.1,
        Some(0.7),
        Some(42),
        None,
        None,
        &turns,
        None,
    );
    let diff_nonce = canonical_request_hash(
        "qwen",
        None,
        1,
        128,
        1.1,
        Some(0.2),
        Some(42),
        Some("alice"),
        Some("nonce-1"),
        &turns,
        None,
    );
    assert_ne!(base, diff_seed);
    assert_ne!(base, diff_temp);
    assert_ne!(base, diff_nonce);
}

#[tokio::test]
async fn sse_final_chunk_includes_openai_usage_completion_tokens_and_stage_compute_vs_network_telemetry(
) {
    let forwards = Arc::new(AtomicUsize::new(0));
    let state =
        test_state_with_counting_engine(forwards.clone(), Duration::from_millis(5), 256, None)
            .await;

    let resp = chat_completions(
        State(state.clone()),
        None,
        HeaderMap::new(),
        Json(basic_chat_request("sse usage telemetry prompt", true)),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    let body = String::from_utf8_lossy(&bytes);

    let mut final_chunk: Option<Value> = None;
    for line in body.lines() {
        let Some(payload) = line.strip_prefix("data: ") else {
            continue;
        };
        if payload == "[DONE]" {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(payload) {
            if v.get("swarm_telemetry").is_some() {
                final_chunk = Some(v);
            }
        }
    }
    let chunk = final_chunk.expect("final SSE chunk with swarm_telemetry");
    assert!(
        chunk["usage"]["completion_tokens"].as_u64().unwrap_or(0) > 0,
        "final SSE chunk must include usage.completion_tokens: {chunk}"
    );
    assert!(
        chunk["usage"]["prompt_tokens"].as_u64().unwrap_or(0) > 0,
        "final SSE chunk must include usage.prompt_tokens: {chunk}"
    );
    assert!(chunk["swarm_telemetry"]["compute_latency_ms"].is_number());
    assert!(chunk["swarm_telemetry"]["network_latency_ms"].is_number());
    assert!(chunk["swarm_telemetry"]["cross_host_hops"].is_number());
    assert!(chunk["swarm_telemetry"]["wire_quant"].is_string());
    assert!(chunk["swarm_telemetry"]["stages"].is_array());

    state.net.shutdown().await;
}

#[tokio::test]
async fn sse_response_sets_x_accel_buffering_no_and_no_cache_headers() {
    let forwards = Arc::new(AtomicUsize::new(0));
    let state =
        test_state_with_counting_engine(forwards.clone(), Duration::from_millis(5), 256, None)
            .await;

    let resp = chat_completions(
        State(state.clone()),
        None,
        HeaderMap::new(),
        Json(basic_chat_request("sse anti-buffering headers", true)),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("x-accel-buffering")
            .and_then(|v| v.to_str().ok()),
        Some("no")
    );
    assert_eq!(
        resp.headers()
            .get(axum::http::header::CACHE_CONTROL)
            .and_then(|v| v.to_str().ok()),
        Some("no-cache, no-transform")
    );

    state.net.shutdown().await;
}
