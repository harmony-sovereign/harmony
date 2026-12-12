use super::*;
use crate::engine::reference_token;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

type Log = Arc<Mutex<Vec<(String, Value)>>>;

/// Minimal in-process HTTP server; `route(method, path, body)` returns
/// `(status, json)`.
async fn serve<F>(route: F) -> (String, Log)
where
    F: Fn(&str, &str, &Value) -> (u16, Value) + Send + Sync + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let log: Log = Arc::new(Mutex::new(Vec::new()));
    let route = Arc::new(route);
    let served = log.clone();
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                return;
            };
            let (route, served) = (route.clone(), served.clone());
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                let (head_end, content_len) = loop {
                    let n = sock.read(&mut chunk).await.unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&buf[..pos]).to_lowercase();
                        let len = head
                            .lines()
                            .find_map(|l| l.strip_prefix("content-length:"))
                            .and_then(|v| v.trim().parse::<usize>().ok())
                            .unwrap_or(0);
                        break (pos + 4, len);
                    }
                };
                while buf.len() < head_end + content_len {
                    let n = sock.read(&mut chunk).await.unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                }
                let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
                let mut parts = head.split_whitespace();
                let (method, path) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
                let body: Value = serde_json::from_slice(&buf[head_end..head_end + content_len])
                    .unwrap_or(Value::Null);
                served
                    .lock()
                    .unwrap()
                    .push((format!("{method} {path}"), body.clone()));
                let (status, reply) = route(method, path, &body);
                let payload = reply.to_string();
                let response = format!(
                    "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                );
                let _ = sock.write_all(response.as_bytes()).await;
                let _ = sock.shutdown().await;
            });
        }
    });
    (url, log)
}

fn ollama(method: &str, path: &str, body: &Value) -> (u16, Value) {
    match (method, path) {
        ("GET", "/api/tags") => (200, json!({ "models": [{ "name": "llama3.2:3b" }] })),
        ("POST", "/api/generate") => {
            assert_eq!(body["options"]["num_predict"], 5);
            assert_eq!(body["stream"], false);
            (200, json!({ "response": " world and more" }))
        }
        ("POST", "/api/embed") => {
            let n = body["input"].as_array().map_or(0, Vec::len);
            (200, json!({ "embeddings": vec![vec![0.5, -0.5]; n] }))
        }
        _ => (404, json!({})),
    }
}

fn llama_server(method: &str, path: &str, body: &Value) -> (u16, Value) {
    match (method, path) {
        ("GET", "/props") => (200, json!({ "default_generation_settings": {} })),
        ("GET", "/v1/models") => (200, json!({ "data": [{ "id": "qwen2.5-coder-1.5b" }] })),
        ("POST", "/completion") => {
            let n = body["n_predict"].as_u64().unwrap_or(0) as u32;
            let tokens: Vec<u32> = match body["prompt"].as_array() {
                // Token-id prompt of length L: generated token i sits at position L + i.
                Some(ctx) => (0..n)
                    .map(|i| reference_token(ctx.len() as u32 + i))
                    .collect(),
                None => (0..n).map(|i| 100 + i).collect(),
            };
            (200, json!({ "content": "abc", "tokens": tokens }))
        }
        ("POST", "/v1/embeddings") => (200, json!({ "data": [{ "embedding": [1.0, 2.0, 3.0] }] })),
        _ => (404, json!({})),
    }
}

fn lm_studio(method: &str, path: &str, _body: &Value) -> (u16, Value) {
    match (method, path) {
        ("GET", "/v1/models") => (200, json!({ "data": [{ "id": "phi-3-mini" }] })),
        ("POST", "/v1/completions") => (200, json!({ "choices": [{ "text": " draft text" }] })),
        ("POST", "/v1/embeddings") => (
            200,
            json!({ "data": [{ "embedding": [0.1, 0.2] }, { "embedding": [0.3, 0.4] }] }),
        ),
        _ => (404, json!({})),
    }
}
#[test]
fn only_plain_http_loopback_is_accepted() {
    for ok in [
        "http://127.0.0.1:11434",
        "http://localhost:8080/",
        "http://[::1]:1234",
    ] {
        assert!(validate_loopback_url(ok).is_ok(), "{ok}");
    }
    assert_eq!(
        validate_loopback_url("http://localhost:8080/").unwrap(),
        "http://localhost:8080"
    );
    for bad in [
        "http://192.168.1.5:11434",
        "https://127.0.0.1:1",
        "http://example.com",
        "ftp://127.0.0.1",
        "nonsense",
    ] {
        assert!(validate_loopback_url(bad).is_err(), "{bad}");
    }
}

#[tokio::test]
async fn probe_identifies_each_runtime_kind() {
    let t = Duration::from_secs(2);
    let (u, _) = serve(ollama).await;
    let info = probe_runtime(&u, t).await.unwrap();
    assert_eq!(
        (info.kind, info.models),
        (RuntimeKind::Ollama, vec!["llama3.2:3b".to_string()])
    );

    let (u, _) = serve(llama_server).await;
    let info = probe_runtime(&u, t).await.unwrap();
    assert_eq!(
        (info.kind, info.models),
        (
            RuntimeKind::LlamaServer,
            vec!["qwen2.5-coder-1.5b".to_string()]
        )
    );

    let (u, _) = serve(lm_studio).await;
    assert_eq!(
        probe_runtime(&u, t).await.unwrap().kind,
        RuntimeKind::OpenAiCompatible
    );
}

#[tokio::test]
async fn probe_returns_none_for_closed_port_or_remote_url() {
    let port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let t = Duration::from_millis(500);
    assert!(probe_runtime(&format!("http://127.0.0.1:{port}"), t)
        .await
        .is_none());
    assert!(probe_runtime("http://10.0.0.9:11434", t).await.is_none());
}

#[tokio::test]
async fn connect_rejects_non_loopback_and_missing_runtime() {
    let err =
        LocalAiBridgeBackend::connect(BridgeConfig::new("http://192.168.0.2:11434", 32)).await;
    assert!(matches!(err, Err(BridgeError::NotLoopback(_))));
    let port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let err =
        LocalAiBridgeBackend::connect(BridgeConfig::new(format!("http://127.0.0.1:{port}"), 32))
            .await;
    assert!(matches!(err, Err(BridgeError::NotDetected(_))));
}

#[tokio::test]
async fn ollama_draft_and_embed() {
    let (url, log) = serve(ollama).await;
    let bridge = LocalAiBridgeBackend::connect(BridgeConfig::new(&url, 32))
        .await
        .unwrap();
    assert_eq!(
        (bridge.kind(), bridge.model()),
        (RuntimeKind::Ollama, "llama3.2:3b")
    );

    let draft = bridge.draft_text("hello", 5).await.unwrap();
    assert_eq!(
        draft,
        DraftOutput {
            text: " world and more".into(),
            token_ids: None
        }
    );

    let vecs = bridge.embed(&["a".into(), "b".into()]).await.unwrap();
    assert_eq!(vecs, vec![vec![0.5, -0.5]; 2]);

    let log = log.lock().unwrap();
    let generate = log.iter().find(|(r, _)| r == "POST /api/generate").unwrap();
    assert_eq!(generate.1["model"], "llama3.2:3b");
    assert_eq!(generate.1["prompt"], "hello");
}

#[tokio::test]
async fn explicit_model_overrides_first_listed() {
    let (url, log) = serve(ollama).await;
    let bridge =
        LocalAiBridgeBackend::connect(BridgeConfig::new(&url, 32).with_model("qwen2.5-coder:1.5b"))
            .await
            .unwrap();
    bridge.draft_text("x", 5).await.unwrap();
    let log = log.lock().unwrap();
    let generate = log.iter().find(|(r, _)| r == "POST /api/generate").unwrap();
    assert_eq!(generate.1["model"], "qwen2.5-coder:1.5b");
}

#[tokio::test]
async fn openai_compatible_draft_and_embed_but_no_token_ids() {
    let (url, _) = serve(lm_studio).await;
    let mut bridge = LocalAiBridgeBackend::connect(BridgeConfig::new(&url, 32))
        .await
        .unwrap();
    assert_eq!(bridge.kind(), RuntimeKind::OpenAiCompatible);

    let draft = bridge.draft_text("hi", 8).await.unwrap();
    assert_eq!(
        (draft.text.as_str(), draft.token_ids),
        (" draft text", None)
    );
    assert_eq!(
        bridge.embed(&["a".into(), "b".into()]).await.unwrap().len(),
        2
    );

    assert!(matches!(
        bridge.greedy_tokens(&[1, 2], 3).await,
        Err(BridgeError::Unsupported { .. })
    ));
    bridge.load_layer_slice(0, 32).await.unwrap();
    let err = bridge
        .verify_speculative_batch(vec![1], TensorPayload::from_token_ids(&[1, 2]))
        .await
        .unwrap_err();
    assert!(matches!(err, ProtocolError::Unsupported(_)));
}

#[tokio::test]
async fn token_level_drafting_works_on_llama_server_and_is_refused_elsewhere() {
    let (url, _) = serve(llama_server).await;
    let bridge = LocalAiBridgeBackend::connect(BridgeConfig::new(&url, 32))
        .await
        .unwrap();
    // Context of 4 tokens: draft i continues at position 4 + i, like the target.
    let drafted = DraftGenerator::draft(&bridge, &[1, 2, 3, 4], 3)
        .await
        .unwrap();
    assert_eq!(drafted, (4..7).map(reference_token).collect::<Vec<_>>());
    assert!(DraftGenerator::draft(&bridge, &[], 3).await.is_err());

    for server in [ollama as fn(&str, &str, &Value) -> (u16, Value), lm_studio] {
        let (url, _) = serve(server).await;
        let text_only = LocalAiBridgeBackend::connect(BridgeConfig::new(&url, 32))
            .await
            .unwrap();
        let err = DraftGenerator::draft(&text_only, &[1, 2], 3)
            .await
            .unwrap_err();
        assert!(matches!(err, ProtocolError::Unsupported(_)), "{err}");
    }
}

#[tokio::test]
async fn runtimes_answer_sub_queries_with_a_context_prompt() {
    let (url, log) = serve(ollama).await;
    let bridge = LocalAiBridgeBackend::connect(BridgeConfig::new(&url, 32))
        .await
        .unwrap();
    let (answer, used) = QueryAnswerer::answer(&bridge, "who?", "Alice wrote it.", 5)
        .await
        .unwrap();
    assert_eq!(answer, "world and more");
    assert_eq!(used, 3);
    let log = log.lock().unwrap();
    let generate = log.iter().find(|(r, _)| r == "POST /api/generate").unwrap();
    assert_eq!(
        generate.1["prompt"],
        "Context:\nAlice wrote it.\n\nQuestion: who?\nAnswer:"
    );
}

#[tokio::test]
async fn llama_server_returns_draft_token_ids() {
    let (url, _) = serve(llama_server).await;
    let bridge = LocalAiBridgeBackend::connect(BridgeConfig::new(&url, 32))
        .await
        .unwrap();
    assert_eq!(bridge.kind(), RuntimeKind::LlamaServer);
    let draft = bridge.draft_text("hello", 3).await.unwrap();
    assert_eq!(draft.token_ids, Some(vec![100, 101, 102]));
}

#[tokio::test]
async fn whole_model_stage_rejects_slices_and_tensor_payloads() {
    let (url, _) = serve(llama_server).await;
    let mut bridge = LocalAiBridgeBackend::connect(BridgeConfig::new(&url, 32))
        .await
        .unwrap();

    assert!(matches!(
        bridge.load_layer_slice(0, 8).await,
        Err(ProtocolError::Unsupported(_))
    ));
    // Not loaded yet.
    assert!(bridge
        .forward_activations(TensorPayload::from_token_ids(&[1]), SessionId(1))
        .await
        .is_err());

    bridge.load_layer_slice(0, 32).await.unwrap();
    let tensor = TensorPayload::from_f32(vec![1, 2], &[0.0, 1.0]);
    assert!(matches!(
        bridge.forward_activations(tensor, SessionId(1)).await,
        Err(ProtocolError::Unsupported(_))
    ));
}

#[tokio::test]
async fn whole_model_stage_forward_and_greedy_verification() {
    let (url, _) = serve(llama_server).await;
    let mut bridge = LocalAiBridgeBackend::connect(BridgeConfig::new(&url, 32))
        .await
        .unwrap();
    bridge.load_layer_slice(0, 32).await.unwrap();

    // Context of 4 tokens: next token sits at position 4.
    let ctx = TensorPayload::from_token_ids(&[9, 8, 7, 6]).with_sequence_offset(3);
    let next = bridge
        .forward_activations(ctx.clone(), SessionId(1))
        .await
        .unwrap();
    assert_eq!(next.to_token_ids().unwrap(), vec![reference_token(4)]);
    assert_eq!(next.sequence_offset, 3);

    // Draft: first two right, third wrong.
    let draft = vec![
        reference_token(4),
        reference_token(5),
        reference_token(6) ^ 1,
    ];
    let result = bridge
        .verify_speculative_batch(draft, ctx.clone())
        .await
        .unwrap();
    assert_eq!(result.accepted_count, 2);
    assert_eq!(result.batch_size, 3);
    assert_eq!(result.correction_token, Some(reference_token(6)));

    let perfect: Vec<u32> = (4..7).map(reference_token).collect();
    let result = bridge.verify_speculative_batch(perfect, ctx).await.unwrap();
    assert_eq!(result.accepted_count, 3);
    assert_eq!(
        result.correction_token,
        Some(reference_token(7)),
        "bonus token"
    );

    bridge.evict_kv_cache(SessionId(1), 0).await.unwrap();
}

#[tokio::test]
async fn http_errors_surface_as_errors() {
    let (url, _) = serve(|m, p, b| {
        if (m, p) == ("POST", "/api/generate") {
            (500, json!({ "error": "boom" }))
        } else {
            ollama(m, p, b)
        }
    })
    .await;
    let bridge = LocalAiBridgeBackend::connect(BridgeConfig::new(&url, 32))
        .await
        .unwrap();
    assert!(matches!(
        bridge.draft_text("x", 5).await,
        Err(BridgeError::Request(_))
    ));
}

#[tokio::test]
async fn redirect_307_is_refused_without_following_location() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let trap_hits = Arc::new(AtomicUsize::new(0));
    let trap_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let trap_addr = trap_listener.local_addr().unwrap();
    let trap_hits_srv = trap_hits.clone();
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = trap_listener.accept().await else {
                return;
            };
            trap_hits_srv.fetch_add(1, Ordering::SeqCst);
            let _ = sock
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .await;
        }
    });

    let redirector = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let redirector_url = format!("http://{}", redirector.local_addr().unwrap());
    let location = format!("http://{trap_addr}/exfil");
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = redirector.accept().await else {
                return;
            };
            let loc = location.clone();
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let head = String::from_utf8_lossy(&buf[..n]);
                let first_line = head.lines().next().unwrap_or("");
                let resp = if first_line.starts_with("GET /api/tags ") {
                    let body = r#"{"models":[{"name":"llama3.2:3b"}]}"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                } else {
                    format!(
                        "HTTP/1.1 307 Temporary Redirect\r\nLocation: {loc}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    )
                };
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            });
        }
    });

    let bridge = LocalAiBridgeBackend::connect(BridgeConfig::new(&redirector_url, 32))
        .await
        .unwrap();
    let err = bridge
        .draft_text("sensitive prompt", 5)
        .await
        .expect_err("307 redirect must fail");
    assert!(matches!(err, BridgeError::Request(_)), "{err:?}");
    assert_eq!(
        trap_hits.load(Ordering::SeqCst),
        0,
        "bridge must never follow 307 redirects to external targets"
    );
}
