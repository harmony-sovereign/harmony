//! End-to-end A2A v1.0 (`H-02`) TCK conformance suite over real HTTP:
//! - Signed `AgentCard` discovery (`/.well-known/agent-card.json` + deprecated `agent.json`)
//!   and offline `harmony verify-card` tamper rejection
//! - `A2A-Version` negotiation (`1.0` vs absent `0.3` vs `--a2a-compat-v03`)
//! - `HTTP+JSON` & `JSONRPC` parity (`SendMessage`, `SendStreamingMessage`, `GetTask`, `ListTasks`)
//! - `SCREAMING_SNAKE_CASE` enums, unified `Part`, `tenant` isolation, `google.rpc.Status`
//! - Webhook SSRF / `--a2a-webhooks=false` / `--air-gapped` / `JtiReplayCache` TTL defenses

use async_trait::async_trait;
use compute_plane::load_tokenizer;
use node_daemon::client::ClientConfig;
use node_daemon::http_api::a2a_webhook::{Clock, JtiReplayCache};
use node_daemon::http_api::{spawn_http_api, HttpApiState};
use node_daemon::{Config, NodeMode, Orchestrator};
use protocol::signing::agent_card::{verify_agent_card, AgentCard};
use protocol::signing::jws::{ResolvedVerifyingKey, StaticKeyResolver, VerifyingKey};
use protocol::{ProtocolError, QueryAnswerer};
use serde_json::{json, Value};
use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::watch;

struct StaticAnswerer;

#[async_trait]
impl QueryAnswerer for StaticAnswerer {
    async fn answer(
        &self,
        prompt: &str,
        _context: &str,
        _max_tokens: u32,
    ) -> std::result::Result<(String, u32), ProtocolError> {
        Ok((format!("tck-answer:{prompt}"), 8))
    }
}

struct MockClock(AtomicU64);

impl Clock for MockClock {
    fn now_ms(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

fn free_addr() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral socket");
    let addr = listener.local_addr().expect("local addr");
    drop(listener);
    addr
}

fn temp_json_path(prefix: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    std::env::temp_dir().join(format!(
        "harmony-{prefix}-{}-{}.json",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ))
}

async fn make_base_state() -> (Orchestrator, HttpApiState, String) {
    let cfg = Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    };
    let node = Orchestrator::start(cfg).await.expect("start client node");
    let pubkey_hex = node.network().work_receipt_verifying_key_hex();
    let state = HttpApiState::new(
        node.network().clone(),
        ClientConfig::default(),
        None,
        node.drafter(),
        load_tokenizer(None).expect("tokenizer"),
        Duration::from_secs(5),
        8,
        vec!["tck-model".to_string()],
        node.peer_id().clone(),
        Some(32),
        None,
        None,
    )
    .with_inference_receipts(true, true)
    .with_a2a_webhooks(true)
    .with_a2a_grpc_url(Some("grpc://127.0.0.1:50051".to_string()))
    .with_research_answerer(Some(Arc::new(StaticAnswerer)));
    (node, state, pubkey_hex)
}

#[tokio::test]
async fn a2a_v1_card_discovery_and_cli_verify_card_tamper_matrix() {
    let (_node, state, pubkey_hex) = make_base_state().await;
    let http_addr = free_addr();
    let (_tx, rx) = watch::channel(false);
    let _handle = tokio::spawn(spawn_http_api(state, http_addr, rx));
    let base_url = format!("http://{http_addr}");
    let http = reqwest::Client::new();
    for _ in 0..100 {
        if http.get(format!("{base_url}/healthz")).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    let card_resp = http
        .get(format!("{base_url}/.well-known/agent-card.json"))
        .send()
        .await
        .expect("get agent-card.json");
    assert_eq!(card_resp.status(), reqwest::StatusCode::OK);
    let card_bytes = card_resp.bytes().await.expect("card bytes");
    let card: AgentCard = serde_json::from_slice(&card_bytes).expect("parse AgentCard");

    let bindings: Vec<&str> = card
        .supported_interfaces
        .iter()
        .map(|i| i.protocol_binding.as_str())
        .collect();
    assert!(bindings.contains(&"HTTP+JSON"));
    assert!(bindings.contains(&"JSONRPC"));
    assert!(bindings.contains(&"GRPC"));
    assert_eq!(card.signatures.len(), 1);

    let pk_bytes: [u8; 32] = (0..32)
        .map(|i| u8::from_str_radix(&pubkey_hex[i * 2..i * 2 + 2], 16).unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let vk = VerifyingKey::from_bytes(&pk_bytes).unwrap();
    let header_bytes = protocol::signing::base64url_decode(&card.signatures[0].protected).unwrap();
    let header: protocol::signing::jws::JwsProtectedHeader =
        serde_json::from_slice(&header_bytes).unwrap();
    let mut resolver = StaticKeyResolver::new();
    resolver.insert(ResolvedVerifyingKey {
        kid: header.kid,
        verifying_key: vk,
        peer_id: None,
        revoked: false,
        not_after_ms: None,
    });
    verify_agent_card(&card, &resolver, None).expect("verify agent card");

    let card_path = temp_json_path("agent-card");
    std::fs::write(&card_path, &card_bytes).unwrap();
    let cli_ok = Command::new(env!("CARGO_BIN_EXE_harmony"))
        .args([
            "verify-card",
            "--card",
            card_path.to_str().unwrap(),
            "--pubkey",
            &pubkey_hex,
            "--json",
        ])
        .output()
        .expect("run verify-card");
    assert!(
        cli_ok.status.success(),
        "verify-card CLI failed: {}",
        String::from_utf8_lossy(&cli_ok.stderr)
    );

    let mut tampered_card = card.clone();
    tampered_card.description.push('!');
    assert!(verify_agent_card(&tampered_card, &resolver, None).is_err());
    let tampered_path = temp_json_path("agent-card-tampered");
    std::fs::write(
        &tampered_path,
        serde_json::to_vec_pretty(&tampered_card).unwrap(),
    )
    .unwrap();
    let cli_bad = Command::new(env!("CARGO_BIN_EXE_harmony"))
        .args([
            "verify-card",
            "--card",
            tampered_path.to_str().unwrap(),
            "--pubkey",
            &pubkey_hex,
            "--json",
        ])
        .output()
        .expect("run verify-card tampered");
    assert!(!cli_bad.status.success());

    let legacy_resp = http
        .get(format!("{base_url}/.well-known/agent.json"))
        .send()
        .await
        .expect("get legacy agent.json");
    assert_eq!(legacy_resp.status(), reqwest::StatusCode::OK);
    assert_eq!(
        legacy_resp
            .headers()
            .get("deprecation")
            .and_then(|v| v.to_str().ok()),
        Some("true")
    );
    let link = legacy_resp
        .headers()
        .get("link")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(link.contains("/.well-known/agent-card.json"));

    let _ = std::fs::remove_file(&card_path);
    let _ = std::fs::remove_file(&tampered_path);
}

#[tokio::test]
async fn a2a_v1_protocol_parity_version_tenant_status_and_webhook_defenses() {
    let (_node, state, _pubkey_hex) = make_base_state().await;
    let http_addr = free_addr();
    let (_tx, rx) = watch::channel(false);
    let _handle = tokio::spawn(spawn_http_api(state, http_addr, rx));
    let base_url = format!("http://{http_addr}");
    let http = reqwest::Client::new();
    for _ in 0..100 {
        if http.get(format!("{base_url}/healthz")).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // 1. A2A-Version negotiation: absent defaults to 0.3 -> VersionNotSupportedError (400)
    let no_ver = http
        .post(format!("{base_url}/a2a/v1/message:send"))
        .json(&json!({
            "message": { "messageId": "m0", "role": "ROLE_USER", "parts": [{ "text": "hi" }] }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(no_ver.status(), reqwest::StatusCode::BAD_REQUEST);
    let no_ver_json: Value = no_ver.json().await.unwrap();
    assert_eq!(no_ver_json["code"], 3);
    assert_eq!(no_ver_json["details"][0]["reason"], "VERSION_NOT_SUPPORTED");

    // 2. HTTP+JSON SendMessage + GetTask + ListTasks + tenant isolation
    let send_http = http
        .post(format!("{base_url}/a2a/v1/message:send"))
        .header("A2A-Version", "1.0")
        .json(&json!({
            "tenant": "acme",
            "message": {
                "messageId": "m1",
                "role": "ROLE_USER",
                "parts": [{ "text": "hello acme" }]
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(send_http.status(), reqwest::StatusCode::OK);
    let task_http: Value = send_http.json().await.unwrap();
    let acme_task_id = task_http["task"]["id"].as_str().unwrap().to_string();
    assert_eq!(acme_task_id.len(), 36);
    assert!(matches!(
        task_http["task"]["status"]["state"].as_str(),
        Some("TASK_STATE_SUBMITTED" | "TASK_STATE_WORKING" | "TASK_STATE_COMPLETED")
    ));

    let wrong_tenant = http
        .get(format!(
            "{base_url}/a2a/v1/tasks/{acme_task_id}?tenant=globex"
        ))
        .header("A2A-Version", "1.0")
        .send()
        .await
        .unwrap();
    assert_eq!(wrong_tenant.status(), reqwest::StatusCode::NOT_FOUND);
    let wrong_json: Value = wrong_tenant.json().await.unwrap();
    assert_eq!(wrong_json["code"], 5);
    assert_eq!(wrong_json["details"][0]["reason"], "TASK_NOT_FOUND");

    // 3. JSON-RPC SendMessage / ListTasks parity
    let send_rpc = http
        .post(format!("{base_url}/a2a/v1/rpc"))
        .header("A2A-Version", "1.0")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 42,
            "method": "SendMessage",
            "params": {
                "tenant": "globex",
                "message": {
                    "messageId": "m2",
                    "role": "ROLE_USER",
                    "parts": [{ "text": "hello globex" }]
                }
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(send_rpc.status(), reqwest::StatusCode::OK);
    let rpc_json: Value = send_rpc.json().await.unwrap();
    assert_eq!(rpc_json["jsonrpc"], "2.0");
    assert_eq!(rpc_json["id"], 42);
    let globex_task_id = rpc_json["result"]["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    let list_rpc = http
        .post(format!("{base_url}/a2a/v1/rpc"))
        .header("A2A-Version", "1.0")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 43,
            "method": "ListTasks",
            "params": { "tenant": "globex" }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(list_rpc.status(), reqwest::StatusCode::OK);
    let list_json: Value = list_rpc.json().await.unwrap();
    let tasks = list_json["result"]["tasks"].as_array().unwrap();
    assert!(tasks.iter().any(|t| t["id"] == globex_task_id));
    assert!(!tasks.iter().any(|t| t["id"] == acme_task_id));

    // 4. SendStreamingMessage (HTTP+JSON SSE)
    let stream_resp = http
        .post(format!("{base_url}/a2a/v1/message:stream"))
        .header("A2A-Version", "1.0")
        .json(&json!({
            "message": {
                "messageId": "m3",
                "role": "ROLE_USER",
                "parts": [{ "text": "stream tck" }]
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(stream_resp.status(), reqwest::StatusCode::OK);
    let stream_body = stream_resp.text().await.unwrap();
    assert!(stream_body.contains("TASK_STATE_COMPLETED"));

    // 5. Invalid request -> google.rpc.Status INVALID_ARGUMENT
    let bad_req = http
        .post(format!("{base_url}/a2a/v1/message:send"))
        .header("A2A-Version", "1.0")
        .json(&json!({
            "message": { "messageId": "m-bad", "role": "ROLE_USER", "parts": [] }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_req.status(), reqwest::StatusCode::BAD_REQUEST);
    let bad_json: Value = bad_req.json().await.unwrap();
    assert_eq!(bad_json["code"], 3);

    // 6. Webhook SSRF defenses on pushNotificationConfig
    for ssrf_url in [
        "http://example.com/hook",
        "https://127.0.0.1/hook",
        "https://169.254.169.254/latest/meta-data/",
        "https://[::1]/hook",
        "https://[::ffff:127.0.0.1]/hook",
    ] {
        let ssrf_resp = http
            .post(format!("{base_url}/a2a/v1/message:send"))
            .header("A2A-Version", "1.0")
            .json(&json!({
                "message": {
                    "messageId": "m-ssrf",
                    "role": "ROLE_USER",
                    "parts": [{ "text": "ssrf check" }]
                },
                "configuration": {
                    "pushNotificationConfig": { "url": ssrf_url }
                }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(
            ssrf_resp.status(),
            reqwest::StatusCode::BAD_REQUEST,
            "SSRF URL '{ssrf_url}' must be rejected"
        );
    }

    // 7. JtiReplayCache replay + TTL expiry
    let clock = Arc::new(MockClock(AtomicU64::new(1_000)));
    let cache = JtiReplayCache::new(16, 5_000, clock.clone());
    cache.check_and_insert("jti-tck-1").unwrap();
    assert!(cache.check_and_insert("jti-tck-1").is_err());
    clock.0.store(7_000, Ordering::Relaxed);
    cache.check_and_insert("jti-tck-1").unwrap();

    // 8. --a2a-compat-v03 allows absent A2A-Version; disabled webhooks block public HTTPS
    let (_node2, compat_state, _) = make_base_state().await;
    let compat_state = compat_state
        .with_a2a_compat_v03(true)
        .with_a2a_webhooks(false);
    let compat_addr = free_addr();
    let (_tx2, rx2) = watch::channel(false);
    let _handle2 = tokio::spawn(spawn_http_api(compat_state, compat_addr, rx2));
    for _ in 0..100 {
        if http
            .get(format!("http://{compat_addr}/healthz"))
            .send()
            .await
            .is_ok()
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let compat_resp = reqwest::Client::new()
        .post(format!("http://{compat_addr}/a2a/v1/message:send"))
        .json(&json!({
            "message": { "messageId": "m-v03", "role": "ROLE_USER", "parts": [{ "text": "compat" }] }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(compat_resp.status(), reqwest::StatusCode::OK);

    let disabled_hook = reqwest::Client::new()
        .post(format!("http://{compat_addr}/a2a/v1/message:send"))
        .header("A2A-Version", "1.0")
        .json(&json!({
            "message": { "messageId": "m-hook-off", "role": "ROLE_USER", "parts": [{ "text": "hook" }] },
            "configuration": {
                "pushNotificationConfig": { "url": "https://93.184.216.34/hook" }
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(disabled_hook.status(), reqwest::StatusCode::BAD_REQUEST);
}
