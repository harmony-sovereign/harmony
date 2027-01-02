//! End-to-end integration tests for the HTTP API (`serve`, `/v1/chat/completions`,
//! `/v1/rag/query`, `/v1/research/deep`, `/dashboard`, `/metrics`), bearer auth,
//! rate limiting, and audit JSONL output.

use axum::routing::get;
use axum::{Json, Router};
use clap::Parser;
use compute_plane::{load_tokenizer, probe_runtime, MockBackend, RuntimeKind};
use node_daemon::cli::CliArgs;
use node_daemon::client::ClientConfig;
use node_daemon::http_api::{spawn_http_api, spawn_http_api_with_listener, HttpApiState};
use node_daemon::orchestrator::EngineKind;
use node_daemon::{Config, NodeMode, Orchestrator};
use protocol::{InferenceEngine, LayerRange, SessionId, WorkReceipt};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tokenizers::models::wordlevel::WordLevel;
use tokenizers::pre_tokenizers::whitespace::Whitespace;
use tokenizers::AddedToken;
use tokio::sync::watch;

const TOTAL_LAYERS: u16 = 32;

fn node_config(mode: NodeMode, layers: Option<(u16, u16)>) -> Config {
    Config {
        mode,
        layers,
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        quic_timeout_ms: 2000,
        probe_environment: false,
        total_layers: Some(TOTAL_LAYERS),
        generate_tokens: 0,
        // Mock swarms run many simulated nodes on one host and share its RAM-pledge
        // ledger; a small explicit pledge keeps every test self-sufficient instead of
        // halving whatever the concurrently running tests have left.
        contribute_ram_gb: Some(0.06),
        ..Config::default()
    }
}

async fn start_mock_node_with_retries(cfg: Config, label: &str) -> Orchestrator {
    let mut last_error = String::new();
    for attempt in 1..=5 {
        match Orchestrator::start_with_engine(
            cfg.clone(),
            Box::new(MockBackend::new().with_reference_target()),
            EngineKind::Mock,
        )
        .await
        {
            Ok(orchestrator) => return orchestrator,
            Err(err) => {
                last_error = err.to_string();
                if attempt < 5 {
                    tokio::time::sleep(Duration::from_millis(250)).await;
                }
            }
        }
    }
    panic!("start {label} after retries: {last_error}");
}

fn free_addr() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral socket");
    let addr = listener.local_addr().expect("local addr");
    drop(listener);
    addr
}

fn chatml_tokenizer_file() -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "harmony-chatml-{}-{}.json",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let vocab: HashMap<String, u32> = [
        ("[UNK]", 0),
        ("assistant", 10),
        ("system", 11),
        ("user", 12),
        ("rules", 13),
        ("hello", 14),
        ("<|im_start|>", 151644),
        ("<|im_end|>", 151645),
    ]
    .into_iter()
    .map(|(token, id)| (token.to_string(), id))
    .collect();
    let model = WordLevel::builder()
        .vocab(vocab.into_iter().collect())
        .unk_token("[UNK]".into())
        .build()
        .expect("word-level model");
    let mut tokenizer = tokenizers::Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(Whitespace {}));
    tokenizer.add_special_tokens(&[
        AddedToken::from("<|im_start|>", true),
        AddedToken::from("<|im_end|>", true),
    ]);
    tokenizer.save(&path, false).expect("save tokenizer");
    path
}

struct HttpSwarm {
    client: Orchestrator,
    worker: Orchestrator,
}

impl HttpSwarm {
    async fn spawn() -> Self {
        let worker_cfg = node_config(NodeMode::SwarmNode, Some((0, TOTAL_LAYERS)));
        let worker_engine: Box<dyn InferenceEngine> =
            Box::new(MockBackend::new().with_reference_target());
        let worker = Orchestrator::start_with_engine(worker_cfg, worker_engine, EngineKind::Mock)
            .await
            .expect("start worker");

        let mut client_cfg = node_config(NodeMode::Client, None);
        client_cfg.bootstrap_peers = vec![format!(
            "{}@{}",
            worker.peer_id(),
            worker.local_addr().expect("worker addr")
        )];
        let client = Orchestrator::start(client_cfg).await.expect("start client");

        // Ensure a generation target exists before spinning the HTTP API.
        client
            .client()
            .wait_for_target(Duration::from_secs(5))
            .await
            .expect("target is ready");

        Self { client, worker }
    }

    fn api_state(&self) -> HttpApiState {
        self.api_state_with_limits(None, None)
    }

    fn api_state_with_limits(
        &self,
        api_key: Option<String>,
        rate_limit_rpm: Option<u32>,
    ) -> HttpApiState {
        HttpApiState::new(
            self.client.network().clone(),
            ClientConfig {
                total_layers: TOTAL_LAYERS,
                fused_verify: false,
                ..ClientConfig::default()
            },
            None,
            self.client.drafter(),
            load_tokenizer(None).expect("tokenizer"),
            Duration::from_secs(5),
            12,
            vec!["mock-32".to_string()],
            self.client.peer_id().clone(),
            Some(TOTAL_LAYERS),
            api_key,
            rate_limit_rpm,
        )
    }

    async fn shutdown(self) {
        self.client.shutdown().await;
        self.worker.shutdown().await;
    }
}

async fn wait_for_http(base_url: &str) {
    let client = reqwest::Client::new();
    for _ in 0..80 {
        if let Ok(resp) = client.get(format!("{base_url}/v1/models")).send().await {
            if resp.status().is_success() || resp.status() == reqwest::StatusCode::UNAUTHORIZED {
                return;
            }
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("HTTP API did not become ready");
}

async fn wait_for_healthz(client: &reqwest::Client, base_url: &str) {
    for _ in 0..200 {
        if let Ok(resp) = client.get(format!("{base_url}/healthz")).send().await {
            if resp.status().is_success() {
                return;
            }
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("HTTP API /healthz did not become ready within 2s at {base_url}");
}

async fn spawn_mock_server(
    app: Router,
) -> (String, watch::Sender<bool>, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock server");
    let addr = listener.local_addr().expect("mock addr");
    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
    let handle = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = shutdown_rx.changed().await;
            })
            .await
            .expect("mock server exits cleanly");
    });
    (format!("http://{addr}"), shutdown_tx, handle)
}

#[tokio::test]
async fn http_chat_endpoints_and_streaming_work_against_live_swarm() {
    let swarm = HttpSwarm::spawn().await;
    let state = swarm.api_state();
    let listen_addr = free_addr();
    let base_url = format!("http://{listen_addr}");
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let http_task = spawn_http_api(state, listen_addr, shutdown_rx);

    wait_for_http(&base_url).await;
    let client = reqwest::Client::new();

    let root = client
        .get(format!("{base_url}/"))
        .send()
        .await
        .expect("GET /");
    assert!(root.status().is_success());
    let html = root.text().await.expect("html body");
    assert!(html.contains("Harmony Console"));

    let models: Value = client
        .get(format!("{base_url}/v1/models"))
        .send()
        .await
        .expect("GET /v1/models")
        .json()
        .await
        .expect("models json");
    assert_eq!(models["object"], "list");
    assert_eq!(models["data"][0]["id"], "mock-32");

    let status: Value = client
        .get(format!("{base_url}/v1/swarm/status"))
        .send()
        .await
        .expect("GET /v1/swarm/status")
        .json()
        .await
        .expect("status json");
    assert!(status["known_peers"].as_u64().unwrap_or(0) >= 1);
    assert_eq!(status["total_layers"].as_u64(), Some(TOTAL_LAYERS as u64));

    let non_stream_resp = client
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-32",
            "messages": [{"role": "user", "content": "hello from test"}],
            "max_tokens": 10
        }))
        .send()
        .await
        .expect("POST non-stream");
    let non_stream_status = non_stream_resp.status();
    let non_stream_text = non_stream_resp.text().await.expect("non-stream body");
    assert!(
        non_stream_status.is_success(),
        "non-stream status {non_stream_status}: {non_stream_text}"
    );
    let non_stream: Value = serde_json::from_str(&non_stream_text).expect("non-stream json");
    assert_eq!(non_stream["object"], "chat.completion");
    assert_eq!(non_stream["choices"][0]["finish_reason"], "stop");
    assert!(non_stream["choices"][0]["message"]["content"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));

    let post_chat_status: Value = client
        .get(format!("{base_url}/v1/swarm/status"))
        .send()
        .await
        .expect("GET /v1/swarm/status after chat")
        .json()
        .await
        .expect("status json after chat");
    assert!(post_chat_status["peers"]
        .as_array()
        .is_some_and(|peers| peers
            .iter()
            .any(|p| p["verified_tokens"].as_u64().unwrap_or(0) > 0)));

    let metrics = client
        .get(format!("{base_url}/metrics"))
        .send()
        .await
        .expect("GET /metrics")
        .text()
        .await
        .expect("metrics body");
    assert!(metrics.contains("harmony_active_peers"));
    assert!(metrics.contains("harmony_verified_tokens_total"));
    assert!(metrics.contains("harmony_active_kv_sessions"));
    assert!(metrics.contains("harmony_peer_rtt_ms"));
    assert!(metrics.contains("harmony_requests_total"));
    assert!(metrics.contains("harmony_failovers_total"));

    let stream_text = client
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-32",
            "messages": [{"role": "user", "content": "stream me"}],
            "stream": true,
            "max_tokens": 10
        }))
        .send()
        .await
        .expect("POST stream")
        .text()
        .await
        .expect("stream body");

    let events: Vec<&str> = stream_text
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .collect();
    assert!(events.len() >= 2, "{stream_text}");
    assert_eq!(events.last().copied(), Some("[DONE]"), "{stream_text}");

    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .collect();
    assert!(chunks.iter().any(|e| {
        e["choices"][0]["delta"]["content"]
            .as_str()
            .is_some_and(|s| !s.is_empty())
    }));
    assert!(chunks
        .iter()
        .any(|e| e["choices"][0]["finish_reason"] == "stop"));

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), http_task).await;
    swarm.shutdown().await;
}

#[tokio::test]
async fn runtime_discovery_handles_mock_ollama_and_openai_servers() {
    let ollama_app = Router::new().route(
        "/api/tags",
        get(|| async {
            Json(json!({"models": [{"name": "qwen2.5:0.5b"}, {"name": "nomic-embed-text"}]}))
        }),
    );
    let (ollama_url, ollama_shutdown, ollama_task) = spawn_mock_server(ollama_app).await;

    let detected = probe_runtime(&ollama_url, Duration::from_secs(1))
        .await
        .expect("runtime detected");
    assert_eq!(detected.kind, RuntimeKind::Ollama);
    assert!(detected.models.iter().any(|m| m == "qwen2.5:0.5b"));

    let _ = ollama_shutdown.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), ollama_task).await;

    let openai_app = Router::new().route(
        "/v1/models",
        get(|| async { Json(json!({"data": [{"id": "local-openai-model"}]})) }),
    );
    let (openai_url, openai_shutdown, openai_task) = spawn_mock_server(openai_app).await;

    let detected = probe_runtime(&openai_url, Duration::from_secs(1))
        .await
        .expect("runtime detected");
    assert_eq!(detected.kind, RuntimeKind::OpenAiCompatible);
    assert_eq!(detected.models, vec!["local-openai-model".to_string()]);

    let _ = openai_shutdown.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), openai_task).await;
}

#[tokio::test]
async fn serve_without_total_layers_and_two_zero_flag_contributors_auto_split_28_layers() {
    let tokenizer_path = chatml_tokenizer_file();

    let mut serve_cfg: Config = CliArgs::try_parse_from(["harmony", "serve"])
        .expect("parse serve args")
        .into();
    serve_cfg.listen_addr = "127.0.0.1:0".into();
    serve_cfg.ping_interval_ms = 100;
    serve_cfg.quic_timeout_ms = 2000;
    serve_cfg.max_slice_layers = 14;
    serve_cfg.layer_mem_mb = 1;
    serve_cfg.total_layers = None;
    serve_cfg.generate_tokens = 0;
    serve_cfg.probe_environment = false;
    serve_cfg.tokenizer_path = Some(tokenizer_path.clone());
    // Simulated nodes share this host's RAM-pledge ledger; ask for slice-sized
    // budgets instead of the default half-of-what-is-left (which starves when the
    // whole test binary runs in parallel).
    serve_cfg.contribute_ram_gb = Some(0.02);
    let serve = Orchestrator::start_with_engine(
        serve_cfg,
        Box::new(MockBackend::new().with_reference_target()),
        EngineKind::Mock,
    )
    .await
    .expect("start serve orchestrator");

    let mut c1_cfg: Config = CliArgs::try_parse_from([
        "harmony",
        "--mode",
        "swarm-node",
        "--candle-model",
        "dummy.safetensors",
        "contribute",
    ])
    .expect("parse contributor 1 args")
    .into();
    c1_cfg.listen_addr = "127.0.0.1:0".into();
    c1_cfg.bootstrap_peers = vec![format!(
        "{}@{}",
        serve.peer_id(),
        serve.local_addr().expect("serve addr")
    )];
    c1_cfg.total_layers = Some(28);
    c1_cfg.max_slice_layers = 14;
    c1_cfg.layer_mem_mb = 1;
    c1_cfg.generate_tokens = 0;
    c1_cfg.ping_interval_ms = 100;
    c1_cfg.quic_timeout_ms = 2000;
    c1_cfg.probe_environment = false;
    c1_cfg.tokenizer_path = Some(tokenizer_path.clone());
    c1_cfg.contribute_ram_gb = Some(0.04);
    assert!(
        c1_cfg.auto_assign_layers,
        "zero-flag contribute should auto-enable auto-layers"
    );
    let c1 = start_mock_node_with_retries(c1_cfg, "contributor 1").await;

    let mut c2_cfg: Config = CliArgs::try_parse_from([
        "harmony",
        "--mode",
        "swarm-node",
        "--candle-model",
        "dummy.safetensors",
        "contribute",
    ])
    .expect("parse contributor 2 args")
    .into();
    c2_cfg.listen_addr = "127.0.0.1:0".into();
    c2_cfg.bootstrap_peers = vec![format!(
        "{}@{}",
        serve.peer_id(),
        serve.local_addr().expect("serve addr")
    )];
    c2_cfg.total_layers = Some(28);
    c2_cfg.max_slice_layers = 14;
    c2_cfg.layer_mem_mb = 1;
    c2_cfg.generate_tokens = 0;
    c2_cfg.ping_interval_ms = 100;
    c2_cfg.quic_timeout_ms = 2000;
    c2_cfg.probe_environment = false;
    c2_cfg.tokenizer_path = Some(tokenizer_path.clone());
    c2_cfg.contribute_ram_gb = Some(0.04);
    assert!(
        c2_cfg.auto_assign_layers,
        "zero-flag contribute should auto-enable auto-layers"
    );
    let c2 = start_mock_node_with_retries(c2_cfg, "contributor 2").await;

    serve
        .client()
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("serve discovers a full route");

    let ranges = [
        c1.assigned_layers().expect("c1 assigned"),
        c2.assigned_layers().expect("c2 assigned"),
    ];
    assert!(
        ranges.contains(&protocol::LayerRange { start: 0, end: 14 })
            && ranges.contains(&protocol::LayerRange { start: 14, end: 28 }),
        "contributors should auto-split the 28-layer model into complementary halves: {ranges:?}"
    );

    let state = HttpApiState::new(
        serve.network().clone(),
        ClientConfig {
            total_layers: 0,
            fused_verify: false,
            ..ClientConfig::default()
        },
        None,
        serve.drafter(),
        serve.tokenizer(),
        Duration::from_secs(5),
        12,
        vec!["mock-28".to_string()],
        serve.peer_id().clone(),
        None,
        None,
        None,
    );
    let listen_addr = free_addr();
    let base_url = format!("http://{listen_addr}");
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let http_task = spawn_http_api(state, listen_addr, shutdown_rx);
    wait_for_http(&base_url).await;

    let client = reqwest::Client::new();
    let chat_resp = client
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-28",
            "messages": [
                {"role": "system", "content": "rules"},
                {"role": "user", "content": "hello"}
            ],
            "max_tokens": 8
        }))
        .send()
        .await
        .expect("chat request");
    let status = chat_resp.status();
    let body = chat_resp.text().await.expect("chat body");
    assert!(status.is_success(), "chat status {status}: {body}");

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), http_task).await;
    c2.shutdown().await;
    c1.shutdown().await;
    serve.shutdown().await;
    let _ = std::fs::remove_file(tokenizer_path);
}

#[tokio::test]
async fn http_api_enforces_bearer_auth_and_rate_limits() {
    let swarm = HttpSwarm::spawn().await;

    // 1. Without --trusted-proxies, spoofed X-Forwarded-For must be ignored (all requests share socket IP).
    let state = swarm.api_state_with_limits(Some("secret-key".to_string()), Some(1));
    let listen_addr = free_addr();
    let base_url = format!("http://{listen_addr}");
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let http_task = spawn_http_api(state, listen_addr, shutdown_rx);
    let client = reqwest::Client::new();
    wait_for_healthz(&client, &base_url).await;

    let auth_models = client
        .get(format!("{base_url}/v1/models"))
        .header("Authorization", "Bearer secret-key")
        .header("x-forwarded-for", "1.1.1.1")
        .send()
        .await
        .expect("auth models");
    assert!(auth_models.status().is_success());

    let spoofed_xff_throttled = client
        .get(format!("{base_url}/v1/models"))
        .header("Authorization", "Bearer secret-key")
        .header("x-forwarded-for", "2.2.2.2")
        .send()
        .await
        .expect("spoofed xff throttled");
    assert_eq!(
        spoofed_xff_throttled.status(),
        reqwest::StatusCode::TOO_MANY_REQUESTS
    );

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), http_task).await;

    // 2. With --trusted-proxies 127.0.0.1/32, forwarded client IPs get independent buckets.
    let trusted = node_daemon::http_api::parse_trusted_proxies(&["127.0.0.1/32".to_string()])
        .expect("trusted proxy cidr");
    let proxy_state = swarm
        .api_state_with_limits(Some("secret-key".to_string()), Some(1))
        .with_trusted_proxies(trusted);
    let proxy_addr = free_addr();
    let proxy_url = format!("http://{proxy_addr}");
    let (proxy_tx, proxy_rx) = watch::channel(false);
    let proxy_task = spawn_http_api(proxy_state, proxy_addr, proxy_rx);
    wait_for_healthz(&client, &proxy_url).await;

    let unauth_models = client
        .get(format!("{proxy_url}/v1/models"))
        .header("x-forwarded-for", "10.0.0.1")
        .send()
        .await
        .expect("unauth models");
    assert_eq!(unauth_models.status(), reqwest::StatusCode::UNAUTHORIZED);

    let auth_models = client
        .get(format!("{proxy_url}/v1/models"))
        .header("Authorization", "Bearer secret-key")
        .header("x-forwarded-for", "1.1.1.1")
        .send()
        .await
        .expect("auth models");
    assert!(auth_models.status().is_success());

    let throttled_models = client
        .get(format!("{proxy_url}/v1/models"))
        .header("Authorization", "Bearer secret-key")
        .header("x-forwarded-for", "1.1.1.1")
        .send()
        .await
        .expect("throttled models");
    assert_eq!(
        throttled_models.status(),
        reqwest::StatusCode::TOO_MANY_REQUESTS
    );

    let unauth_chat = client
        .post(format!("{proxy_url}/v1/chat/completions"))
        .header("x-forwarded-for", "10.0.0.3")
        .json(&json!({
            "model": "mock-32",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 8
        }))
        .send()
        .await
        .expect("unauth chat");
    assert_eq!(unauth_chat.status(), reqwest::StatusCode::UNAUTHORIZED);

    let auth_chat = client
        .post(format!("{proxy_url}/v1/chat/completions"))
        .header("Authorization", "Bearer secret-key")
        .header("x-forwarded-for", "2.2.2.2")
        .json(&json!({
            "model": "mock-32",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 8
        }))
        .send()
        .await
        .expect("auth chat");
    assert!(auth_chat.status().is_success());

    let _ = proxy_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), proxy_task).await;
    swarm.shutdown().await;
}

#[tokio::test]
async fn second_turn_kv_reuse_matches_fresh_prefill_output() {
    let swarm = HttpSwarm::spawn().await;
    let client = swarm.client.client();
    let drafter = swarm.client.drafter();
    let target = client
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("target ready");

    let session = SessionId(0xA11CE);
    let turn1_prompt = vec![11, 12, 13, 14];
    let turn1 = client
        .generate(&target, session, &turn1_prompt, 8, drafter.as_ref())
        .await
        .expect("turn 1 generation");
    assert!(!turn1.tokens.is_empty(), "turn 1 should generate tokens");

    let mut cached_prefix = turn1_prompt.clone();
    cached_prefix.extend(turn1.tokens.iter().copied());
    let _ = cached_prefix.pop();
    assert!(
        !cached_prefix.is_empty(),
        "cached prefix should not be empty"
    );

    let mut turn2_prompt = cached_prefix.clone();
    turn2_prompt.extend([31, 32, 33]);

    let reused = client
        .generate_with_cached_prefix(
            &target,
            session,
            &turn2_prompt,
            cached_prefix.len(),
            8,
            drafter.as_ref(),
        )
        .await
        .expect("turn 2 reused generation");

    assert_eq!(
        swarm.worker.active_sessions().await,
        1,
        "second turn should reuse the original KV session id"
    );

    let fresh = client
        .generate(
            &target,
            SessionId(session.0.wrapping_add(1)),
            &turn2_prompt,
            8,
            drafter.as_ref(),
        )
        .await
        .expect("fresh full-prefill generation");

    assert_eq!(
        reused.tokens, fresh.tokens,
        "KV prefix reuse must match fresh prefill output"
    );

    swarm.shutdown().await;
}

#[derive(Debug, Deserialize)]
struct LoggedReceipt {
    peer_id: String,
    session_id: u64,
    layer_start: u16,
    layer_end: u16,
    verified_tokens: u32,
    timestamp_ms: u64,
    signature_hex: String,
    verifying_key_hex: String,
}

fn decode_hex(bytes: &str) -> Result<Vec<u8>, String> {
    if !bytes.len().is_multiple_of(2) {
        return Err("hex string must have even length".to_string());
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let mut chars = bytes.chars();
    while let (Some(hi), Some(lo)) = (chars.next(), chars.next()) {
        let hi = hi
            .to_digit(16)
            .ok_or_else(|| format!("invalid hex digit '{hi}'"))?;
        let lo = lo
            .to_digit(16)
            .ok_or_else(|| format!("invalid hex digit '{lo}'"))?;
        out.push(((hi << 4) | lo) as u8);
    }
    Ok(out)
}

#[tokio::test]
async fn signed_work_receipts_are_persisted_as_jsonl_and_verify() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let log_path = std::env::temp_dir().join(format!(
        "harmony-workreceipts-{}-{}.jsonl",
        std::process::id(),
        nanos
    ));
    let _ = std::fs::remove_file(&log_path);

    let worker_cfg = node_config(NodeMode::SwarmNode, Some((0, TOTAL_LAYERS)));
    let worker_engine: Box<dyn InferenceEngine> =
        Box::new(MockBackend::new().with_reference_target());
    let worker = Orchestrator::start_with_engine(worker_cfg, worker_engine, EngineKind::Mock)
        .await
        .expect("start worker");

    let mut client_cfg = node_config(NodeMode::Client, None);
    client_cfg.audit_log_path = Some(log_path.clone());
    client_cfg.bootstrap_peers = vec![format!(
        "{}@{}",
        worker.peer_id(),
        worker.local_addr().expect("worker addr")
    )];
    let client_node = Orchestrator::start(client_cfg).await.expect("start client");
    let target = client_node
        .client()
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("target ready");

    let report = client_node
        .client()
        .generate(
            &target,
            SessionId(42),
            &[11, 12, 13, 14],
            8,
            client_node.drafter().as_ref(),
        )
        .await
        .expect("generation for receipts");
    assert!(
        !report.tokens.is_empty(),
        "generation should produce tokens"
    );

    let mut lines = Vec::new();
    for _ in 0..40 {
        let text = std::fs::read_to_string(&log_path).unwrap_or_default();
        lines = text
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(ToOwned::to_owned)
            .collect::<Vec<_>>();
        if !lines.is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(!lines.is_empty(), "audit JSONL should contain receipts");

    let key_hex = client_node.network().work_receipt_verifying_key_hex();
    for line in lines {
        let logged: LoggedReceipt = serde_json::from_str(&line).expect("parse receipt line");
        assert_eq!(logged.verifying_key_hex, key_hex);
        let signature = decode_hex(&logged.signature_hex).expect("decode signature hex");
        let receipt = WorkReceipt {
            peer_id: logged.peer_id,
            session_id: SessionId(logged.session_id),
            layer_range: LayerRange {
                start: logged.layer_start,
                end: logged.layer_end,
            },
            verified_tokens: logged.verified_tokens,
            timestamp_ms: logged.timestamp_ms,
            signature,
        };
        assert!(
            client_node.network().verify_work_receipt(&receipt),
            "persisted receipt signature must verify"
        );
    }

    client_node.shutdown().await;
    worker.shutdown().await;
    let _ = std::fs::remove_file(&log_path);
}

#[tokio::test]
async fn http_multiturn_chained_draft_k1_reuses_kv_without_offset_mismatch() {
    use node_daemon::client::GenerationTarget;
    let pinned = |n: &Orchestrator| format!("{}@{}", n.peer_id(), n.local_addr().expect("addr"));

    // Turn 1: use MockBackend drafter (draft_k = 1) against real CandleSliceBackend workers
    // so drafts reject on Turn 1 and Turn 2 with PrefixSessionCache reuse.
    let mut cfg = compute_plane::CandleConfig::tiny();
    cfg.n_layers = 8;
    let e0 = compute_plane::CandleSliceBackend::from_tiny_config(cfg.clone(), 77).expect("e0");
    let e1 = compute_plane::CandleSliceBackend::from_tiny_config(cfg, 77).expect("e1");
    let mut w0_cfg = node_config(NodeMode::SwarmNode, Some((0, 4)));
    w0_cfg.total_layers = Some(8);
    w0_cfg.direct_chaining = true;
    w0_cfg.fused_verify = true;
    let w0 = Orchestrator::start_with_engine(w0_cfg, Box::new(e0), EngineKind::Candle)
        .await
        .expect("w0");

    let mut w1_cfg = node_config(NodeMode::SwarmNode, Some((4, 8)));
    w1_cfg.total_layers = Some(8);
    w1_cfg.bootstrap_peers = vec![pinned(&w0)];
    w1_cfg.direct_chaining = true;
    w1_cfg.fused_verify = true;
    let w1 = Orchestrator::start_with_engine(w1_cfg, Box::new(e1), EngineKind::Candle)
        .await
        .expect("w1");

    let http_addr: SocketAddr = "127.0.0.1:0".parse().expect("addr");
    let mut gw_cfg = node_config(NodeMode::Client, None);
    gw_cfg.total_layers = Some(8);
    gw_cfg.bootstrap_peers = vec![pinned(&w0)];
    gw_cfg.direct_chaining = true;
    gw_cfg.fused_verify = true;
    gw_cfg.specu_draft_k = 1;
    gw_cfg.specu_progressive = false;
    let gw =
        Orchestrator::start_with_engine(gw_cfg, Box::new(MockBackend::new()), EngineKind::Mock)
            .await
            .expect("gw");

    let target = gw
        .client()
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("pipeline ready");
    assert!(matches!(target, GenerationTarget::Pipeline(_)));

    let listener = tokio::net::TcpListener::bind(http_addr)
        .await
        .expect("bind");
    let bound_addr = listener.local_addr().expect("local addr");
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let mut state = HttpApiState::new(
        gw.network().clone(),
        gw.client_config(),
        None,
        gw.drafter(),
        gw.tokenizer(),
        Duration::from_secs(5),
        8,
        vec!["tiny-8".into()],
        gw.peer_id().clone(),
        Some(8),
        None,
        None,
    );
    state = state.with_response_caching(0, None);
    let drafter_mismatch = compute_plane::CandleDrafter::from_tiny_config(
        {
            let mut c = compute_plane::CandleConfig::tiny();
            c.n_layers = 8;
            c
        },
        99,
    )
    .expect("mismatch drafter");
    let gw_cli1 = state.client();
    let gw_target = gw_cli1
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("gw target");
    let session = SessionId(0xBEEF);
    let prompt1: Vec<u32> = (10..30).collect();
    let t1 = gw_cli1
        .generate(&gw_target, session, &prompt1, 4, &drafter_mismatch)
        .await
        .expect("gw turn 1");
    assert!(t1.failovers.is_empty(), "{:?}", t1.failovers);
    assert!(t1.kv_rollbacks > 0);
    let mut cached_prefix = prompt1.clone();
    cached_prefix.extend(t1.tokens.iter().copied());
    cached_prefix.pop();
    let mut prompt2 = cached_prefix.clone();
    prompt2.extend([41, 42]);
    let gw_cli2 = state.client();
    let t2 = gw_cli2
        .generate_with_cached_prefix(
            &gw_target,
            session,
            &prompt2,
            cached_prefix.len(),
            4,
            &drafter_mismatch,
        )
        .await
        .expect("gw turn 2");
    assert!(t2.failovers.is_empty(), "{:?}", t2.failovers);
    assert!(t2.kv_rollbacks > 0);
    assert!(t2.chained_rounds >= t2.rounds);
    assert_eq!(
        w0.active_sessions().await,
        1,
        "HttpApiState client() must reuse Turn 1 KV session with monotonic DraftId"
    );

    let http_task = spawn_http_api_with_listener(state, listener, shutdown_rx);
    let base_url = format!("http://{bound_addr}");
    let http = reqwest::Client::new();
    wait_for_healthz(&http, &base_url).await;

    // Turn 1: multi-token response with rejected drafts (draft_k = 1).
    let r1 = http
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&json!({
            "model": "tiny-8",
            "messages": [{"role": "user", "content": "alpha beta gamma delta epsilon"}],
            "max_tokens": 4
        }))
        .send()
        .await
        .expect("turn 1");
    assert!(r1.status().is_success());
    let body1: Value = r1.json().await.expect("json1");
    let assistant_reply = body1["choices"][0]["message"]["content"]
        .as_str()
        .expect("content1")
        .to_string();

    // Turn 2: extends Turn 1 (hits PrefixSessionCache) and also rejects drafts.
    let r2 = http
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&json!({
            "model": "tiny-8",
            "messages": [
                {"role": "user", "content": "alpha beta gamma delta epsilon"},
                {"role": "assistant", "content": assistant_reply},
                {"role": "user", "content": "zeta eta theta"}
            ],
            "max_tokens": 4
        }))
        .send()
        .await
        .expect("turn 2");
    assert!(r2.status().is_success());

    let status: Value = http
        .get(format!("{base_url}/v1/swarm/status?format=json"))
        .send()
        .await
        .expect("status")
        .json()
        .await
        .expect("status json");
    assert_eq!(
        status["failovers_total"].as_u64(),
        Some(0),
        "multi-turn KV reuse with rejected drafts must have zero OffsetMismatch failovers: {status}"
    );
    assert!(
        w0.handler_stats().chained_forwards.load(Ordering::Relaxed) >= 4,
        "direct chaining must remain active across both turns"
    );

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), http_task).await;
    gw.shutdown().await;
    w1.shutdown().await;
    w0.shutdown().await;
}

#[tokio::test]
async fn test_web_ui_uses_flat_dark_palette_zero_gradients_and_exposes_multimodal_uploader_and_budget_meter(
) {
    let swarm = HttpSwarm::spawn().await;
    let state = swarm.api_state();
    let listen_addr = free_addr();
    let base_url = format!("http://{listen_addr}");
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let http_task = spawn_http_api(state, listen_addr, shutdown_rx);
    wait_for_http(&base_url).await;

    let client = reqwest::Client::new();
    let resp = client
        .get(format!("{base_url}/"))
        .send()
        .await
        .expect("GET /");
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    let html = resp.text().await.expect("GET / html body");

    assert!(html.contains("<title>Harmony Console</title>"));
    assert!(html.contains(">Harmony Console</h1>"));
    // The flat dark palette is served from the shared theme stylesheet rather than
    // inlined into the chat HTML: dark surfaces plus one green accent.
    let theme_css = client
        .get(format!("{base_url}/assets/shared/theme.css"))
        .send()
        .await
        .expect("GET /assets/shared/theme.css")
        .text()
        .await
        .expect("theme.css body");
    for token in ["#0b1116", "#111920", "#17212a", "#e6edf3", "#22b573"] {
        assert!(
            theme_css.contains(token),
            "expected shared/theme.css to contain {token}"
        );
    }
    for token in [
        "new-chat-btn",
        "context-dropzone",
        "paste-snippet-btn",
        "context-budget-pill",
        "/v1/rag/documents",
        "localStorage",
    ] {
        assert!(
            html.contains(token),
            "expected web_ui.html to contain {token}"
        );
    }
    assert!(
        !html.contains("linear-gradient"),
        "web_ui.html must not contain linear-gradient"
    );
    assert!(
        !html.contains("radial-gradient"),
        "web_ui.html must not contain radial-gradient"
    );

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), http_task).await;
    swarm.shutdown().await;
}

#[tokio::test]
async fn test_modular_chat_assets_include_auto_document_ids_context_routing() {
    let swarm = HttpSwarm::spawn().await;
    let state = swarm.api_state();
    let listen_addr = free_addr();
    let base_url = format!("http://{listen_addr}");
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let http_task = spawn_http_api(state, listen_addr, shutdown_rx);
    wait_for_http(&base_url).await;

    let client = reqwest::Client::new();
    let app_js = client
        .get(format!("{base_url}/assets/chat.js"))
        .send()
        .await
        .expect("GET /assets/chat.js");
    assert_eq!(app_js.status(), reqwest::StatusCode::OK);
    assert_eq!(
        app_js
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("application/javascript; charset=utf-8")
    );
    let body = app_js.text().await.expect("chat.js text");
    assert!(
        body.contains("document_ids"),
        "chat.js must route attached document_ids through /v1/rag/query"
    );
    assert!(
        body.contains("ContextDrawerController"),
        "chat.js must bundle ContextDrawerController synchronously"
    );
    assert!(
        body.contains("StreamTextSmoother"),
        "chat.js must bundle StreamTextSmoother for smooth rAF streaming"
    );

    let chat_css = client
        .get(format!("{base_url}/assets/chat/chat.css"))
        .send()
        .await
        .expect("GET /assets/chat/chat.css")
        .text()
        .await
        .expect("chat.css text");
    assert!(chat_css.contains(".thinking-loader"));
    assert!(!chat_css.contains("linear-gradient"));
    assert!(!chat_css.contains("radial-gradient"));
    // The streaming caret is rendered by `message-list.ts` (bundled into chat.js)
    // and the reduced-motion rule lives in the shared theme stylesheet.
    assert!(
        body.contains("stream-caret"),
        "chat.js must render the streaming caret"
    );
    let theme_css = client
        .get(format!("{base_url}/assets/shared/theme.css"))
        .send()
        .await
        .expect("GET /assets/shared/theme.css")
        .text()
        .await
        .expect("theme.css text");
    assert!(
        theme_css.contains("prefers-reduced-motion"),
        "shared theme must honour reduced-motion"
    );

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), http_task).await;
    swarm.shutdown().await;
}

#[tokio::test]
async fn test_modular_web_assets_routes_and_strict_content_types() {
    let swarm = HttpSwarm::spawn().await;
    let state = swarm.api_state();
    let listen_addr = free_addr();
    let base_url = format!("http://{listen_addr}");
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let http_task = spawn_http_api(state, listen_addr, shutdown_rx);
    wait_for_http(&base_url).await;

    let client = reqwest::Client::new();
    let expected = [
        ("/", "text/html; charset=utf-8"),
        ("/dashboard", "text/html; charset=utf-8"),
        ("/assets/shared/theme.css", "text/css; charset=utf-8"),
        ("/assets/chat/chat.css", "text/css; charset=utf-8"),
        ("/assets/dashboard/dashboard.css", "text/css; charset=utf-8"),
        ("/assets/chat.js", "application/javascript; charset=utf-8"),
        (
            "/assets/dashboard.js",
            "application/javascript; charset=utf-8",
        ),
    ];
    let mut bodies = HashMap::new();
    for (route, ctype) in expected {
        let resp = client
            .get(format!("{base_url}{route}"))
            .send()
            .await
            .expect("GET asset");
        assert_eq!(resp.status(), reqwest::StatusCode::OK, "route={route}");
        assert_eq!(
            resp.headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some(ctype),
            "route={route}"
        );
        assert_eq!(
            resp.headers()
                .get("x-content-type-options")
                .and_then(|v| v.to_str().ok()),
            Some("nosniff"),
            "route={route}"
        );
        bodies.insert(route, resp.text().await.expect("body text"));
    }

    let dash_js = &bodies["/assets/dashboard.js"];
    // The topology view was reworked: live hop animation is gone, but the stage
    // telemetry (`host_ip`, `forward_steps`), the connection badge and the RAG
    // document route must all still be bundled.
    assert!(
        dash_js.contains("host_ip")
            && dash_js.contains("forward_steps")
            && dash_js.contains("connection-badge")
            && dash_js.contains("/v1/rag/documents")
    );
    assert!(bodies["/assets/chat.js"].contains("/v1/rag/documents"));

    let missing = client
        .get(format!("{base_url}/assets/does-not-exist.js"))
        .send()
        .await
        .expect("GET missing");
    assert_eq!(missing.status(), reqwest::StatusCode::NOT_FOUND);

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), http_task).await;
    swarm.shutdown().await;
}

#[tokio::test]
async fn test_rag_query_with_document_ids_handles_broad_overview_prompt_in_chunk_order() {
    use knowledge_plane::{DeterministicHashEmbedder, EmbeddingProvider, LocalVectorStore};
    use node_daemon::rag::{KnowledgeState, HASH_EMBEDDING_DIM};
    use std::sync::Arc;

    let swarm = HttpSwarm::spawn().await;
    let embedder = Arc::new(DeterministicHashEmbedder::new(HASH_EMBEDDING_DIM));
    let store = LocalVectorStore::new_turboquant(embedder.id(), HASH_EMBEDDING_DIM);
    let knowledge = Arc::new(KnowledgeState::new(store));
    let state = swarm
        .api_state()
        .with_knowledge_engine(embedder, Some(knowledge));
    let listen_addr = free_addr();
    let base_url = format!("http://{listen_addr}");
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let http_task = spawn_http_api(state, listen_addr, shutdown_rx);
    wait_for_http(&base_url).await;

    let client = reqwest::Client::new();
    let long_doc = format!(
        "# Page 1\n{}\n\n# Page 2\n{}\n\n# Page 3\n{}",
        "Hydrogen swarm architecture overview paragraph one. ".repeat(14),
        "TurboQuant KV compression saves memory paragraph two. ".repeat(14),
        "DISCO speculative verification finishes paragraph three. ".repeat(14),
    );
    let up1: Value = client
        .post(format!("{base_url}/v1/rag/documents"))
        .json(&json!({ "filename": "brief.md", "content": long_doc }))
        .send()
        .await
        .expect("upload brief.md")
        .json()
        .await
        .expect("up1 json");
    let brief_id = up1["document_id"].as_str().expect("brief id").to_string();

    let _up2: Value = client
        .post(format!("{base_url}/v1/rag/documents"))
        .json(&json!({ "filename": "cafeteria.md", "content": "Cafeteria lunch menu features tomato soup and grilled cheese." }))
        .send().await.expect("upload cafeteria.md").json().await.expect("up2 json");

    let rag: Value = client
        .post(format!("{base_url}/v1/rag/query"))
        .json(&json!({ "query": "describe the document attached", "top_k": 5, "document_ids": [brief_id] }))
        .send().await.expect("rag query").json().await.expect("rag json");

    let chunks = rag["chunks"].as_array().expect("chunks array");
    assert!(
        chunks.len() >= 2,
        "expected multi-chunk overview, got {rag}"
    );
    for (idx, chunk) in chunks.iter().enumerate() {
        let sid = chunk["source_id"].as_str().expect("source_id");
        assert!(sid.starts_with("brief.md#"), "unexpected source_id {sid}");
        assert!(
            sid.ends_with(&format!("#{idx}")),
            "expected ascending chunk #{idx}, got {sid}"
        );
    }

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), http_task).await;
    swarm.shutdown().await;
}

#[tokio::test]
async fn test_deep_research_chatml_gateway_dispatches_real_pipeline_synthesis_without_prompt_echo()
{
    use async_trait::async_trait;
    use protocol::{KvMemoryStats, KvQuantMode, TensorPayload, VerificationResult};
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;

    struct RecordingSliceWorker {
        forwards: Arc<AtomicUsize>,
        stop_id: u32,
        token_id: u32,
        kv_stored: u64,
        kv_fp16: u64,
    }

    #[async_trait]
    impl InferenceEngine for RecordingSliceWorker {
        async fn load_layer_slice(&mut self, _start: u16, _end: u16) -> protocol::Result<()> {
            Ok(())
        }
        async fn forward_activations(
            &mut self,
            activations: TensorPayload,
            _sequence_id: SessionId,
        ) -> protocol::Result<TensorPayload> {
            self.forwards.fetch_add(1, Ordering::Relaxed);
            Ok(activations)
        }
        async fn verify_speculative_batch(
            &self,
            draft_tokens: Vec<u32>,
            _activations: TensorPayload,
        ) -> protocol::Result<VerificationResult> {
            self.forwards.fetch_add(1, Ordering::Relaxed);
            Ok(VerificationResult {
                accepted_count: 0,
                batch_size: draft_tokens.len() as u32,
                correction_token: Some(self.stop_id),
                output_activations: None,
            })
        }
        async fn verify_speculative_batch_with_penalty(
            &self,
            draft_tokens: Vec<u32>,
            _activations: TensorPayload,
            _repetition_penalty: f32,
            _penalty_tokens: Vec<u32>,
        ) -> protocol::Result<VerificationResult> {
            let n = self.forwards.fetch_add(1, Ordering::Relaxed) + 1;
            let tok = if n <= 2 { self.token_id } else { self.stop_id };
            Ok(VerificationResult {
                accepted_count: 0,
                batch_size: draft_tokens.len() as u32,
                correction_token: Some(tok),
                output_activations: None,
            })
        }
        async fn evict_kv_cache(&mut self, _: SessionId, _: u32) -> protocol::Result<()> {
            Ok(())
        }
        fn kv_memory_stats(&self) -> KvMemoryStats {
            KvMemoryStats {
                stored_bytes: self.kv_stored,
                fp16_equivalent_bytes: self.kv_fp16,
            }
        }
    }

    let tok_path = chatml_tokenizer_file();
    let forwards = Arc::new(AtomicUsize::new(0));
    let worker_cfg = Config {
        mode: NodeMode::SwarmNode,
        layers: Some((0, 8)),
        total_layers: Some(8),
        tokenizer_path: Some(tok_path.clone()),
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        probe_environment: false,
        generate_tokens: 0,
        kv_quant: KvQuantMode::TurboQuant,
        ..Config::default()
    };
    let worker = Orchestrator::start_with_engine(
        worker_cfg,
        Box::new(RecordingSliceWorker {
            forwards: forwards.clone(),
            stop_id: 151645,
            token_id: 14,
            kv_stored: 1000,
            kv_fp16: 4800,
        }),
        EngineKind::WholeModel,
    )
    .await
    .expect("start worker");

    let gw = Orchestrator::start(Config {
        mode: NodeMode::Client,
        serve_http: true,
        http_listen_addr: "127.0.0.1:0".into(),
        listen_addr: "127.0.0.1:0".into(),
        bootstrap_peers: vec![format!(
            "{}@{}",
            worker.peer_id(),
            worker.local_addr().unwrap()
        )],
        total_layers: Some(8),
        tokenizer_path: Some(tok_path.clone()),
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("start gateway");
    gw.client()
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("target ready");

    let listen_addr = free_addr();
    let base_url = format!("http://{listen_addr}");
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let http_task = spawn_http_api(gw.http_api_state(), listen_addr, shutdown_rx);
    wait_for_http(&base_url).await;

    let resp: Value = reqwest::Client::new()
        .post(format!("{base_url}/v1/research/deep"))
        .json(&json!({ "query": "Explain Hydrogen", "max_iterations": 2, "stream": false }))
        .send()
        .await
        .expect("deep research")
        .json()
        .await
        .expect("deep research json");

    assert!(
        forwards.load(Ordering::Relaxed) > 0,
        "model-less ChatML gateway must dispatch deep research over real worker pipeline"
    );
    let ans = resp["answer"].as_str().unwrap_or_default();
    assert!(
        !ans.contains("[[["),
        "unexpected Mock echo prefix in {ans:?}"
    );
    assert!(
        !ans.contains("Using only these notes, answer:"),
        "unexpected prompt echo in {ans:?}"
    );

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), http_task).await;
    gw.shutdown().await;
    worker.shutdown().await;
    let _ = std::fs::remove_file(tok_path);
}
#[tokio::test]
async fn test_modelless_gateway_status_aggregates_worker_turboquant_kv_stage_forwards_and_governance(
) {
    use async_trait::async_trait;
    use protocol::{KvMemoryStats, KvQuantMode, TensorPayload, VerificationResult};

    struct KvReportingSlice {
        stored: u64,
        fp16: u64,
    }

    #[async_trait]
    impl InferenceEngine for KvReportingSlice {
        async fn load_layer_slice(&mut self, _start: u16, _end: u16) -> protocol::Result<()> {
            Ok(())
        }
        async fn forward_activations(
            &mut self,
            activations: TensorPayload,
            _sequence_id: SessionId,
        ) -> protocol::Result<TensorPayload> {
            Ok(activations)
        }
        async fn verify_speculative_batch(
            &self,
            draft_tokens: Vec<u32>,
            _activations: TensorPayload,
        ) -> protocol::Result<VerificationResult> {
            Ok(VerificationResult {
                accepted_count: draft_tokens.len() as u32,
                batch_size: draft_tokens.len() as u32,
                correction_token: Some(b'!' as u32),
                output_activations: None,
            })
        }
        async fn evict_kv_cache(&mut self, _: SessionId, _: u32) -> protocol::Result<()> {
            Ok(())
        }
        fn kv_memory_stats(&self) -> KvMemoryStats {
            KvMemoryStats {
                stored_bytes: self.stored,
                fp16_equivalent_bytes: self.fp16,
            }
        }
    }

    let mut w0_cfg = node_config(NodeMode::SwarmNode, Some((0, 14)));
    w0_cfg.total_layers = Some(28);
    w0_cfg.cluster_secret = Some("cluster-sec".to_string().into());
    w0_cfg.kv_quant = KvQuantMode::TurboQuant;
    let w0 = Orchestrator::start_with_engine(
        w0_cfg,
        Box::new(KvReportingSlice {
            stored: 1000,
            fp16: 4800,
        }),
        EngineKind::Mock,
    )
    .await
    .expect("w0");

    let mut w1_cfg = node_config(NodeMode::SwarmNode, Some((14, 28)));
    w1_cfg.total_layers = Some(28);
    w1_cfg.cluster_secret = Some("cluster-sec".to_string().into());
    w1_cfg.kv_quant = KvQuantMode::TurboQuant;
    w1_cfg.bootstrap_peers = vec![format!("{}@{}", w0.peer_id(), w0.local_addr().unwrap())];
    let w1 = Orchestrator::start_with_engine(
        w1_cfg,
        Box::new(KvReportingSlice {
            stored: 1500,
            fp16: 7200,
        }),
        EngineKind::Mock,
    )
    .await
    .expect("w1");

    let mut gw_cfg = node_config(NodeMode::Client, None);
    gw_cfg.total_layers = Some(28);
    gw_cfg.serve_http = true;
    gw_cfg.api_key = Some("gw-key".to_string().into());
    gw_cfg.cluster_secret = Some("cluster-sec".to_string().into());
    gw_cfg.bootstrap_peers = vec![format!("{}@{}", w0.peer_id(), w0.local_addr().unwrap())];
    let gw = Orchestrator::start(gw_cfg).await.expect("gw");

    gw.client()
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("pipeline ready");

    let listen_addr = free_addr();
    let base_url = format!("http://{listen_addr}");
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let http_task = spawn_http_api(gw.http_api_state(), listen_addr, shutdown_rx);
    wait_for_http(&base_url).await;

    let client = reqwest::Client::new();
    let chat_resp = client
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth("gw-key")
        .json(&json!({
            "model": "swarm-auto",
            "stream": false,
            "max_tokens": 4,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .expect("chat completions");
    assert_eq!(chat_resp.status(), reqwest::StatusCode::OK);

    let status: Value = client
        .get(format!("{base_url}/v1/swarm/status?format=json"))
        .bearer_auth("gw-key")
        .send()
        .await
        .expect("status json")
        .json()
        .await
        .expect("parse status");

    assert!(
        status["kv_compression_ratio"].as_f64().unwrap_or(1.0) > 4.0,
        "expected cluster-aggregated TurboQuant ratio > 4.0, got {status}"
    );
    assert!(
        status["kv_saved_bytes"].as_u64().unwrap_or(0) > 0,
        "expected positive cluster kv_saved_bytes: {status}"
    );
    let stages = status["stages"].as_array().expect("stages array");
    assert_eq!(stages.len(), 2, "expected 2 pipeline stages: {status}");
    assert!(
        stages[0]["forward_steps"].as_u64().unwrap_or(0) >= 1,
        "Stage 0 must show forward_steps >= 1: {status}"
    );
    assert!(
        stages[1]["forward_steps"].as_u64().unwrap_or(0) >= 1,
        "Stage 1 must show forward_steps >= 1: {status}"
    );
    assert_eq!(status["cluster_auth_enabled"].as_bool(), Some(true));
    assert_eq!(status["api_auth_enabled"].as_bool(), Some(true));
    assert_eq!(status["rag_route_top_peers"].as_u64(), Some(3));
    assert_eq!(status["rag_max_context_tokens"].as_u64(), Some(1500));

    let metrics_text = client
        .get(format!("{base_url}/metrics?format=prom"))
        .bearer_auth("gw-key")
        .send()
        .await
        .expect("metrics")
        .text()
        .await
        .expect("metrics text");
    assert!(metrics_text.contains("harmony_stage_forward_steps_total"));
    assert!(metrics_text.contains("harmony_rag_silos"));
    assert!(metrics_text.contains("harmony_rag_indexed_documents"));
    assert!(metrics_text.contains("harmony_rag_indexed_chunks"));

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), http_task).await;
    gw.shutdown().await;
    w1.shutdown().await;
    w0.shutdown().await;
}

#[tokio::test]
async fn test_bundled_typescript_web_ui_and_dashboard_assets_scroll_rules_and_cluster_telemetry() {
    use knowledge_plane::{DeterministicHashEmbedder, EmbeddingProvider, LocalVectorStore};
    use node_daemon::rag::{KnowledgeState, HASH_EMBEDDING_DIM};
    use protocol::{KvMemoryStats, KvQuantMode, TensorPayload, VerificationResult};
    use std::sync::Arc;

    struct KvReportingSlice {
        stored: u64,
        fp16: u64,
    }

    #[async_trait::async_trait]
    impl InferenceEngine for KvReportingSlice {
        async fn load_layer_slice(&mut self, _start: u16, _end: u16) -> protocol::Result<()> {
            Ok(())
        }
        async fn forward_activations(
            &mut self,
            activations: TensorPayload,
            _sequence_id: SessionId,
        ) -> protocol::Result<TensorPayload> {
            Ok(activations)
        }
        async fn verify_speculative_batch(
            &self,
            draft_tokens: Vec<u32>,
            _activations: TensorPayload,
        ) -> protocol::Result<VerificationResult> {
            Ok(VerificationResult {
                accepted_count: 0,
                batch_size: draft_tokens.len() as u32,
                correction_token: Some(151645),
                output_activations: None,
            })
        }
        async fn evict_kv_cache(&mut self, _: SessionId, _: u32) -> protocol::Result<()> {
            Ok(())
        }
        fn kv_memory_stats(&self) -> KvMemoryStats {
            KvMemoryStats {
                stored_bytes: self.stored,
                fp16_equivalent_bytes: self.fp16,
            }
        }
    }

    let mut w0_cfg = node_config(NodeMode::SwarmNode, Some((0, 14)));
    w0_cfg.total_layers = Some(28);
    w0_cfg.kv_quant = KvQuantMode::TurboQuant;
    let w0 = Orchestrator::start_with_engine(
        w0_cfg,
        Box::new(KvReportingSlice {
            stored: 1000,
            fp16: 4800,
        }),
        EngineKind::Mock,
    )
    .await
    .expect("w0");

    let mut w1_cfg = node_config(NodeMode::SwarmNode, Some((14, 28)));
    w1_cfg.total_layers = Some(28);
    w1_cfg.kv_quant = KvQuantMode::TurboQuant;
    w1_cfg.bootstrap_peers = vec![format!("{}@{}", w0.peer_id(), w0.local_addr().unwrap())];
    let w1 = Orchestrator::start_with_engine(
        w1_cfg,
        Box::new(KvReportingSlice {
            stored: 1500,
            fp16: 7200,
        }),
        EngineKind::Mock,
    )
    .await
    .expect("w1");

    let mut gw_cfg = node_config(NodeMode::Client, None);
    gw_cfg.total_layers = Some(28);
    gw_cfg.serve_http = true;
    gw_cfg.bootstrap_peers = vec![format!("{}@{}", w0.peer_id(), w0.local_addr().unwrap())];
    let gw = Orchestrator::start(gw_cfg).await.expect("gw");
    gw.client()
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("pipeline ready");

    let embedder = Arc::new(DeterministicHashEmbedder::new(HASH_EMBEDDING_DIM));
    let store = LocalVectorStore::new_turboquant(embedder.id(), HASH_EMBEDDING_DIM);
    let knowledge = Arc::new(KnowledgeState::new(store));
    let state = gw
        .http_api_state()
        .with_knowledge_engine(embedder, Some(knowledge));
    let listen_addr = free_addr();
    let base_url = format!("http://{listen_addr}");
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let http_task = spawn_http_api(state, listen_addr, shutdown_rx);
    wait_for_http(&base_url).await;

    let client = reqwest::Client::new();
    let chat_html = client
        .get(format!("{base_url}/"))
        .send()
        .await
        .expect("GET /")
        .text()
        .await
        .unwrap();
    let dash_html = client
        .get(format!("{base_url}/dashboard"))
        .send()
        .await
        .expect("GET /dashboard")
        .text()
        .await
        .unwrap();
    for html in [&chat_html, &dash_html] {
        for part in html.split("/assets/").skip(1) {
            let asset_path = part.split('"').next().unwrap_or_default();
            if asset_path.is_empty() {
                continue;
            }
            let resp = client
                .get(format!("{base_url}/assets/{asset_path}"))
                .send()
                .await
                .expect("GET asset");
            assert_eq!(resp.status(), reqwest::StatusCode::OK, "{asset_path}");
            assert_eq!(
                resp.headers()
                    .get("x-content-type-options")
                    .and_then(|v| v.to_str().ok()),
                Some("nosniff")
            );
        }
    }
    let chat_js = client
        .get(format!("{base_url}/assets/chat.js"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        chat_js.contains("ContextDrawerController")
            && chat_js.contains("document_ids")
            && chat_js.contains("/v1/rag/documents")
    );
    let dash_css = client
        .get(format!("{base_url}/assets/dashboard/dashboard.css"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(dash_css.contains("overflow-y: auto"));

    let _doc = client
        .post(format!("{base_url}/v1/rag/documents"))
        .json(&json!({"filename": "topo.md", "content": "Cluster stage topology test document."}))
        .send()
        .await
        .unwrap();
    let _chat = client.post(format!("{base_url}/v1/chat/completions")).json(&json!({"model": "swarm-auto", "stream": false, "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]})).send().await.unwrap();

    let status: Value = client
        .get(format!("{base_url}/v1/swarm/status?format=json"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(status["kv_compression_ratio"].as_f64().unwrap_or(1.0) > 4.0);
    assert!(status["kv_saved_bytes"].as_u64().unwrap_or(0) > 0);
    assert_eq!(status["indexed_documents"].as_u64(), Some(1));
    assert!(status["indexed_chunks"].as_u64().unwrap_or(0) >= 1);
    assert!(status["cache_hits_total"]["none"].as_u64().unwrap_or(0) >= 1);
    assert!(status["early_exits_total"].is_u64());
    assert!(status["available_adapters"].is_array());
    assert_eq!(status["stages"][0]["status"], "HEALTHY");
    assert!(status["stages"][0]["forward_steps"].as_u64().unwrap_or(0) >= 1);
    assert!(status["stages"][1]["forward_steps"].as_u64().unwrap_or(0) >= 1);

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), http_task).await;
    gw.shutdown().await;
    w1.shutdown().await;
    w0.shutdown().await;
}

#[tokio::test]
async fn test_http_deep_research_12_chunks_coalesces_batches_and_avoids_1_replica_stampede() {
    use knowledge_plane::{DeterministicHashEmbedder, EmbeddingProvider, LocalVectorStore};
    use node_daemon::rag::{KnowledgeState, HASH_EMBEDDING_DIM};
    use protocol::{ProtocolError, QueryAnswerer};
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;

    struct StampedeGuardAnswerer {
        in_flight: AtomicUsize,
        max_in_flight: AtomicUsize,
        calls: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl QueryAnswerer for StampedeGuardAnswerer {
        async fn answer(
            &self,
            _prompt: &str,
            _context: &str,
            _max_tokens: u32,
        ) -> std::result::Result<(String, u32), ProtocolError> {
            let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_in_flight.fetch_max(now, Ordering::SeqCst);
            self.calls.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(20)).await;
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            Ok(("Bounded research synthesis.".to_string(), 12))
        }
    }

    let swarm = HttpSwarm::spawn().await;
    let embedder = Arc::new(DeterministicHashEmbedder::new(HASH_EMBEDDING_DIM));
    let store = LocalVectorStore::new_turboquant(embedder.id(), HASH_EMBEDDING_DIM);
    let knowledge = Arc::new(KnowledgeState::new(store));

    let answerer = Arc::new(StampedeGuardAnswerer {
        in_flight: AtomicUsize::new(0),
        max_in_flight: AtomicUsize::new(0),
        calls: AtomicUsize::new(0),
    });

    let state = swarm
        .api_state()
        .with_knowledge_engine(embedder, Some(knowledge))
        .with_research_answerer(Some(answerer.clone()));
    let listen_addr = free_addr();
    let base_url = format!("http://{listen_addr}");
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let http_task = spawn_http_api(state, listen_addr, shutdown_rx);
    wait_for_http(&base_url).await;

    let client = reqwest::Client::new();
    let mut doc_ids = Vec::new();
    for i in 0..12 {
        let up: Value = client
            .post(format!("{base_url}/v1/rag/documents"))
            .json(&json!({
                "filename": format!("part_{i}.md"),
                "content": format!("Part {i}: Hydrogen QUIC speculative pipeline verifies batch {i} cleanly.")
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        doc_ids.push(up["document_id"].as_str().unwrap().to_string());
    }

    let resp: Value = client
        .post(format!("{base_url}/v1/research/deep"))
        .json(&json!({
            "query": "Summarize all 12 parts of the Hydrogen QUIC speculative pipeline",
            "document_ids": doc_ids,
            "top_k": 12,
            "stream": false
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    assert_eq!(answerer.max_in_flight.load(Ordering::SeqCst), 1);
    assert_eq!(
        answerer.calls.load(Ordering::SeqCst),
        1,
        "12 short chunks fitting inside rag_max_context_tokens must run 1 direct synthesis pass: {resp}"
    );

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), http_task).await;
    swarm.shutdown().await;
}

#[tokio::test]
async fn test_http_swarm_recommend_and_profile_persistence_round_trip() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let temp_dir = std::env::temp_dir().join(format!(
        "harmony-http-recommend-{}-{}",
        std::process::id(),
        nanos
    ));
    let _ = std::fs::remove_dir_all(&temp_dir);
    std::fs::create_dir_all(&temp_dir).expect("create temp data_dir");

    let swarm = HttpSwarm::spawn().await;
    let listen_addr = free_addr();
    let base_url = format!("http://{listen_addr}");
    let state = swarm.api_state().with_onboarding_options(
        temp_dir.clone(),
        vec!["huggingface".to_string()],
        listen_addr.to_string(),
    );
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let http_task = spawn_http_api(state, listen_addr, shutdown_rx);
    wait_for_http(&base_url).await;

    let client = reqwest::Client::new();
    let initial: Value = client
        .get(format!(
            "{base_url}/v1/swarm/recommend?workload=coding&preset=balanced"
        ))
        .send()
        .await
        .expect("GET /v1/swarm/recommend")
        .json()
        .await
        .expect("recommend json");
    assert_eq!(initial["is_configured"], false, "{initial}");
    assert_eq!(initial["workload"], "coding", "{initial}");
    assert_eq!(initial["preset"], "balanced", "{initial}");
    let top_repo = initial["recommended_models"][0]["repo_id"]
        .as_str()
        .unwrap_or_default();
    assert!(
        top_repo.starts_with("Qwen/Qwen2.5-Coder-"),
        "expected Qwen2.5-Coder top pick, got {top_repo} ({initial})"
    );
    assert_eq!(
        initial["recommended_models"][0]["provider_id"].as_str(),
        Some("huggingface")
    );
    let selected_model_id = initial["recommended_models"][0]["model_id"]
        .as_str()
        .expect("model_id")
        .to_string();

    let saved: Value = client
        .post(format!("{base_url}/v1/swarm/profile"))
        .json(&json!({
            "workload": "coding",
            "preset": "balanced",
            "selected_model_id": selected_model_id,
            "contribute_ram_gb": 6.5,
            "contribute_vram_gb": 0.0,
            "rayon_num_threads": 4,
            "layers": "0-14",
            "rag_max_context_tokens": 2560,
            "max_knowledge_gb": 5.0,
            "trusted_providers": ["huggingface"]
        }))
        .send()
        .await
        .expect("POST /v1/swarm/profile")
        .json()
        .await
        .expect("saved json");

    assert_eq!(saved["is_configured"], true, "{saved}");
    assert_eq!(
        saved["active_profile"]["selected_model_id"].as_str(),
        Some(selected_model_id.as_str())
    );
    assert_eq!(saved["active_profile"]["layers"].as_str(), Some("0-14"));
    assert!(
        temp_dir.join("node-profile.json").exists(),
        "node-profile.json must exist on disk"
    );

    let reloaded: Value = client
        .get(format!("{base_url}/v1/swarm/recommend"))
        .send()
        .await
        .expect("GET /v1/swarm/recommend after save")
        .json()
        .await
        .expect("reloaded json");
    assert_eq!(reloaded["is_configured"], true, "{reloaded}");
    assert_eq!(
        reloaded["active_profile"]["selected_model_id"].as_str(),
        Some(selected_model_id.as_str())
    );
    assert_eq!(reloaded["contribute_ram_gb"].as_f64(), Some(6.5));
    assert_eq!(reloaded["suggested_layers"].as_str(), Some("0-14"));

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), http_task).await;
    swarm.shutdown().await;
    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[tokio::test]
async fn test_http_swarm_recommend_enforces_bearer_auth_and_rejects_invalid_profile_bounds() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let temp_dir = std::env::temp_dir().join(format!(
        "harmony-http-recommend-auth-{}-{}",
        std::process::id(),
        nanos
    ));
    let _ = std::fs::remove_dir_all(&temp_dir);
    std::fs::create_dir_all(&temp_dir).expect("create temp data_dir");

    let swarm = HttpSwarm::spawn().await;
    let listen_addr = free_addr();
    let base_url = format!("http://{listen_addr}");
    let state = swarm
        .api_state_with_limits(Some("wizard-secret".to_string()), None)
        .with_onboarding_options(
            temp_dir.clone(),
            vec!["huggingface".to_string()],
            listen_addr.to_string(),
        );
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let http_task = spawn_http_api(state, listen_addr, shutdown_rx);
    wait_for_http(&base_url).await;

    let client = reqwest::Client::new();

    let unauth_get = client
        .get(format!("{base_url}/v1/swarm/recommend"))
        .send()
        .await
        .expect("unauth recommend");
    assert_eq!(unauth_get.status(), reqwest::StatusCode::UNAUTHORIZED);

    let unauth_post = client
        .post(format!("{base_url}/v1/swarm/profile"))
        .json(&json!({}))
        .send()
        .await
        .expect("unauth profile");
    assert_eq!(unauth_post.status(), reqwest::StatusCode::UNAUTHORIZED);

    let bad_query = client
        .get(format!("{base_url}/v1/swarm/recommend?workload=astrology"))
        .bearer_auth("wizard-secret")
        .send()
        .await
        .expect("bad workload query");
    assert_eq!(bad_query.status(), reqwest::StatusCode::BAD_REQUEST);

    let bad_provider = client
        .post(format!("{base_url}/v1/swarm/profile"))
        .bearer_auth("wizard-secret")
        .json(&json!({
            "workload": "coding",
            "preset": "balanced",
            "selected_model_id": "ollama-qwen2.5-coder-7b",
            "contribute_ram_gb": 8.0,
            "contribute_vram_gb": 0.0,
            "rag_max_context_tokens": 2048,
            "trusted_providers": ["huggingface"]
        }))
        .send()
        .await
        .expect("untrusted provider");
    assert_eq!(bad_provider.status(), reqwest::StatusCode::BAD_REQUEST);

    let bad_layers = client
        .post(format!("{base_url}/v1/swarm/profile"))
        .bearer_auth("wizard-secret")
        .json(&json!({
            "workload": "coding",
            "preset": "balanced",
            "selected_model_id": "qwen2.5-coder-7b",
            "contribute_ram_gb": 8.0,
            "contribute_vram_gb": 0.0,
            "layers": "not-a-layer-spec",
            "rag_max_context_tokens": 2048
        }))
        .send()
        .await
        .expect("bad layers");
    assert_eq!(bad_layers.status(), reqwest::StatusCode::BAD_REQUEST);

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), http_task).await;
    swarm.shutdown().await;
    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[tokio::test]
async fn test_dashboard_setup_wizard_assets_and_zero_gradients() {
    let swarm = HttpSwarm::spawn().await;
    let state = swarm.api_state();
    let listen_addr = free_addr();
    let base_url = format!("http://{listen_addr}");
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let http_task = spawn_http_api(state, listen_addr, shutdown_rx);
    wait_for_http(&base_url).await;

    let client = reqwest::Client::new();
    let dash_html = client
        .get(format!("{base_url}/dashboard"))
        .send()
        .await
        .expect("GET /dashboard")
        .text()
        .await
        .expect("dashboard html");
    assert!(dash_html.contains("open-setup-wizard"));
    assert!(dash_html.contains("setup-wizard-overlay"));

    let dash_js = client
        .get(format!("{base_url}/assets/dashboard.js"))
        .send()
        .await
        .expect("GET /assets/dashboard.js")
        .text()
        .await
        .expect("dashboard.js");
    assert!(dash_js.contains("SetupWizardController"));
    assert!(dash_js.contains("/v1/swarm/recommend"));
    assert!(dash_js.contains("/v1/swarm/profile"));

    let dash_css = client
        .get(format!("{base_url}/assets/dashboard/dashboard.css"))
        .send()
        .await
        .expect("GET /assets/dashboard/dashboard.css")
        .text()
        .await
        .expect("dashboard.css");
    assert!(dash_css.contains("overflow-y: auto"));
    assert!(!dash_css.contains("radial-gradient"));
    // Flat dark palette: the only gradient left is the repeating hatch that marks
    // overlapping layer coverage on the pipeline bar — never a decorative fill.
    for (idx, _) in dash_css.match_indices("linear-gradient") {
        assert!(
            dash_css[..idx].ends_with("repeating-"),
            "dashboard.css may only use repeating-linear-gradient for the overlap hatch"
        );
    }

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), http_task).await;
    swarm.shutdown().await;
}

#[tokio::test]
async fn test_serve_auto_generates_256_bit_token_and_rotates_cleanly() {
    use node_daemon::orchestrator::scanner::{load_api_token_from_profile, rotate_api_token};

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let temp_dir =
        std::env::temp_dir().join(format!("harmony_auto_token_{}_{nanos}", std::process::id()));

    let http_addr_1 = free_addr();
    let gw_cfg_1 = Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        total_layers: Some(TOTAL_LAYERS),
        serve_http: true,
        http_listen_addr: http_addr_1.to_string(),
        data_dir: Some(temp_dir.clone()),
        probe_environment: true,
        generate_tokens: 0,
        ..Config::default()
    };
    let gw_1 = Orchestrator::start(gw_cfg_1).await.expect("start gw 1");
    let token_1 = gw_1
        .api_key()
        .expect("auto-generated 256-bit token must be active")
        .to_string();
    assert_eq!(token_1.len(), 64);
    assert!(token_1.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(
        load_api_token_from_profile(&temp_dir)
            .expect("read node-profile.json")
            .as_deref(),
        Some(token_1.as_str())
    );

    let base_url_1 = format!("http://{http_addr_1}");
    wait_for_http(&base_url_1).await;
    let client = reqwest::Client::new();

    let unauth = client
        .get(format!("{base_url_1}/v1/swarm/status?format=json"))
        .send()
        .await
        .expect("unauth status");
    assert_eq!(unauth.status(), reqwest::StatusCode::UNAUTHORIZED);

    let auth_ok = client
        .get(format!("{base_url_1}/v1/swarm/status?format=json"))
        .bearer_auth(&token_1)
        .send()
        .await
        .expect("auth status");
    assert_eq!(auth_ok.status(), reqwest::StatusCode::OK);
    let status_json: Value = auth_ok.json().await.expect("status json");
    assert_eq!(status_json["api_auth_enabled"].as_bool(), Some(true));

    // Before onboarding, is_configured remains false even though api_token is persisted.
    let rec_resp: Value = client
        .get(format!("{base_url_1}/v1/swarm/recommend"))
        .bearer_auth(&token_1)
        .send()
        .await
        .expect("recommend")
        .json()
        .await
        .expect("recommend json");
    assert_eq!(rec_resp["is_configured"].as_bool(), Some(false));

    gw_1.shutdown().await;

    // Rotate token and restart: old token fails with 401, new token succeeds with 200.
    let (_, token_2) = rotate_api_token(&temp_dir).expect("rotate token");
    assert_ne!(token_1, token_2);

    let http_addr_2 = free_addr();
    let gw_cfg_2 = Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        total_layers: Some(TOTAL_LAYERS),
        serve_http: true,
        http_listen_addr: http_addr_2.to_string(),
        data_dir: Some(temp_dir.clone()),
        probe_environment: true,
        generate_tokens: 0,
        ..Config::default()
    };
    let gw_2 = Orchestrator::start(gw_cfg_2).await.expect("start gw 2");
    assert_eq!(gw_2.api_key(), Some(token_2.as_str()));
    let base_url_2 = format!("http://{http_addr_2}");
    wait_for_http(&base_url_2).await;

    let stale_resp = client
        .get(format!("{base_url_2}/v1/swarm/status?format=json"))
        .bearer_auth(&token_1)
        .send()
        .await
        .expect("stale token status");
    assert_eq!(stale_resp.status(), reqwest::StatusCode::UNAUTHORIZED);

    let fresh_resp = client
        .get(format!("{base_url_2}/v1/swarm/status?format=json"))
        .bearer_auth(&token_2)
        .send()
        .await
        .expect("fresh token status");
    assert_eq!(fresh_resp.status(), reqwest::StatusCode::OK);

    gw_2.shutdown().await;
    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[tokio::test]
async fn test_placeholder_secrets_ignored_and_one_time_reveal_enforced_across_restarts_and_rotation(
) {
    use node_daemon::orchestrator::scanner::{
        load_api_token_from_profile, load_credentials_revealed, mark_credentials_revealed,
    };

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let temp_dir = std::env::temp_dir().join(format!(
        "harmony_one_time_reveal_{}_{nanos}",
        std::process::id()
    ));

    // Boot 1: Placeholder API key & cluster secret must be ignored and replaced by 256-bit CSPRNG keys.
    let http_addr_1 = free_addr();
    let gw_1 = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        total_layers: Some(TOTAL_LAYERS),
        serve_http: true,
        http_listen_addr: http_addr_1.to_string(),
        api_key: Some("your_api_key_here".to_string().into()),
        cluster_secret: Some("change-me-in-production".to_string().into()),
        data_dir: Some(temp_dir.clone()),
        probe_environment: true,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("start gw 1");

    let token_1 = gw_1.api_key().expect("CSPRNG api token").to_string();
    assert_ne!(token_1, "your_api_key_here");
    assert_eq!(token_1.len(), 64);
    let cs_1 = gw_1
        .cluster_secret()
        .expect("CSPRNG cluster secret")
        .to_string();
    assert_ne!(cs_1, "change-me-in-production");
    assert_eq!(cs_1.len(), 64);
    assert!(gw_1.initial_credentials_reveal());
    assert_eq!(
        load_api_token_from_profile(&temp_dir).unwrap().as_deref(),
        Some(token_1.as_str())
    );

    let base_url_1 = format!("http://{http_addr_1}");
    wait_for_http(&base_url_1).await;
    let client = reqwest::Client::new();

    // GET /v1/swarm/status must NEVER expose plaintext api_key or join_uri (?token=).
    let status_1: Value = client
        .get(format!("{base_url_1}/v1/swarm/status?format=json"))
        .bearer_auth(&token_1)
        .send()
        .await
        .expect("status 1")
        .json()
        .await
        .expect("status 1 json");
    let status_str = serde_json::to_string(&status_1).unwrap();
    assert!(!status_str.contains(&token_1));
    assert!(!status_str.contains(&cs_1));
    assert_eq!(
        status_1["credentials"]["pending_ui_reveal"].as_bool(),
        Some(true)
    );
    let last4 = &token_1[token_1.len() - 4..];
    assert_eq!(
        status_1["credentials"]["masked_token"].as_str(),
        Some(format!("••••••••{last4}").as_str())
    );

    // One-time reveal POST returns plaintext once with Cache-Control: no-store.
    let reveal_resp = client
        .post(format!("{base_url_1}/v1/swarm/credentials/reveal"))
        .bearer_auth(&token_1)
        .send()
        .await
        .expect("reveal");
    assert_eq!(reveal_resp.status(), reqwest::StatusCode::OK);
    assert!(reveal_resp
        .headers()
        .get(reqwest::header::CACHE_CONTROL)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.contains("no-store")));
    let reveal_json: Value = reveal_resp.json().await.expect("reveal json");
    assert_eq!(reveal_json["api_key"].as_str(), Some(token_1.as_str()));
    assert!(reveal_json["join_uri"]
        .as_str()
        .is_some_and(|u| u.starts_with("swarm://") && u.contains(&cs_1)));

    // Acknowledge permanently clears reveal window and persists credentials_revealed = true.
    let ack_resp = client
        .post(format!("{base_url_1}/v1/swarm/credentials/ack"))
        .bearer_auth(&token_1)
        .send()
        .await
        .expect("ack");
    assert_eq!(ack_resp.status(), reqwest::StatusCode::OK);
    assert!(load_credentials_revealed(&temp_dir).unwrap());

    // Subsequent reveal call must be rejected (410 Gone).
    let second_reveal = client
        .post(format!("{base_url_1}/v1/swarm/credentials/reveal"))
        .bearer_auth(&token_1)
        .send()
        .await
        .expect("second reveal");
    assert_eq!(second_reveal.status(), reqwest::StatusCode::GONE);

    // UI rotation via POST /v1/swarm/token/rotate updates node-profile.json and immediately invalidates token_1.
    let rotate_resp = client
        .post(format!("{base_url_1}/v1/swarm/token/rotate"))
        .bearer_auth(&token_1)
        .header("x-harmony-action", "rotate-token")
        .send()
        .await
        .expect("rotate");
    assert_eq!(rotate_resp.status(), reqwest::StatusCode::OK);
    assert!(rotate_resp
        .headers()
        .get(reqwest::header::CACHE_CONTROL)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.contains("no-store")));
    let rotate_json: Value = rotate_resp.json().await.expect("rotate json");
    assert!(rotate_json["cluster_secret"].is_null());
    assert!(rotate_json["join_uri"].is_null());
    let token_2 = rotate_json["api_key"]
        .as_str()
        .expect("new api_key")
        .to_string();
    assert_ne!(token_2, token_1);
    assert_eq!(token_2.len(), 64);
    assert_eq!(
        load_api_token_from_profile(&temp_dir).unwrap().as_deref(),
        Some(token_2.as_str())
    );

    // Old token_1 is immediately rejected (401), new token_2 succeeds (200).
    let stale_status = client
        .get(format!("{base_url_1}/v1/swarm/status?format=json"))
        .bearer_auth(&token_1)
        .send()
        .await
        .expect("stale status");
    assert_eq!(stale_status.status(), reqwest::StatusCode::UNAUTHORIZED);

    let fresh_status = client
        .get(format!("{base_url_1}/v1/swarm/status?format=json"))
        .bearer_auth(&token_2)
        .send()
        .await
        .expect("fresh status");
    assert_eq!(fresh_status.status(), reqwest::StatusCode::OK);

    // Ack rotation before shutdown, then simulate Boot 2 and confirm one-time reveal stays off.
    let _ = mark_credentials_revealed(&temp_dir);
    gw_1.shutdown().await;

    let http_addr_2 = free_addr();
    let gw_2 = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        total_layers: Some(TOTAL_LAYERS),
        serve_http: true,
        http_listen_addr: http_addr_2.to_string(),
        data_dir: Some(temp_dir.clone()),
        probe_environment: true,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("start gw 2");
    assert_eq!(gw_2.api_key(), Some(token_2.as_str()));
    assert!(!gw_2.initial_credentials_reveal());

    let base_url_2 = format!("http://{http_addr_2}");
    wait_for_http(&base_url_2).await;
    let boot2_reveal = client
        .post(format!("{base_url_2}/v1/swarm/credentials/reveal"))
        .bearer_auth(&token_2)
        .send()
        .await
        .expect("boot 2 reveal");
    assert_eq!(boot2_reveal.status(), reqwest::StatusCode::GONE);

    gw_2.shutdown().await;
    let _ = std::fs::remove_dir_all(&temp_dir);
}
