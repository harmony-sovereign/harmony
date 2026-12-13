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

    let req1 = ChatCompletionRequest {
        model: Some("swarm-auto".to_string()),
        messages: vec![ChatMessage::text(
            "user",
            "distributed speculative decoding latency",
        )],
        stream: Some(false),
        max_tokens: Some(4),
        repetition_penalty: None,
        tools: None,
        tool_choice: None,
        response_format: None,
    };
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
    let req1_repeat = ChatCompletionRequest {
        model: Some("swarm-auto".to_string()),
        messages: vec![ChatMessage::text(
            "user",
            "distributed speculative decoding latency",
        )],
        stream: Some(false),
        max_tokens: Some(4),
        repetition_penalty: None,
        tools: None,
        tool_choice: None,
        response_format: None,
    };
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
    let req_paraphrase_off = ChatCompletionRequest {
        model: Some("swarm-auto".to_string()),
        messages: vec![ChatMessage::text(
            "user",
            "what is distributed speculative decoding latency",
        )],
        stream: Some(false),
        max_tokens: Some(4),
        repetition_penalty: None,
        tools: None,
        tool_choice: None,
        response_format: None,
    };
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

    let req_seed = ChatCompletionRequest {
        model: Some("swarm-auto".to_string()),
        messages: vec![ChatMessage::text(
            "user",
            "distributed speculative decoding latency",
        )],
        stream: Some(false),
        max_tokens: Some(4),
        repetition_penalty: None,
        tools: None,
        tool_choice: None,
        response_format: None,
    };
    let resp_seed = chat_completions(
        State(state_sem.clone()),
        None,
        HeaderMap::new(),
        Json(req_seed),
    )
    .await;
    assert_eq!(resp_seed.status(), StatusCode::OK);
    assert_eq!(forwards_sem.load(Ordering::SeqCst), 1);

    let req_paraphrase_on = ChatCompletionRequest {
        model: Some("swarm-auto".to_string()),
        messages: vec![ChatMessage::text(
            "user",
            "what is distributed speculative decoding latency",
        )],
        stream: Some(false),
        max_tokens: Some(4),
        repetition_penalty: None,
        tools: None,
        tool_choice: None,
        response_format: None,
    };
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
