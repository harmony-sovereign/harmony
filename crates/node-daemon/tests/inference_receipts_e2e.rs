//! End-to-end conformance tests for `H-03` Inference Receipts across 2-stage
//! swarm chat completions (JSON + SSE), federated RAG, deep research (JSON + SSE),
//! A2A v1.0 task artifacts, CLI `harmony verify-receipt`, and 1-byte tamper matrix.

use async_trait::async_trait;
use compute_plane::{load_tokenizer, MockBackend};
use ed25519_dalek::SigningKey;
use knowledge_plane::{
    ingest_document, DeterministicHashEmbedder, EmbeddingProvider, LocalVectorStore,
};
use node_daemon::client::ClientConfig;
use node_daemon::http_api::{spawn_http_api, HttpApiState};
use node_daemon::orchestrator::EngineKind;
use node_daemon::rag::{KnowledgeState, HASH_EMBEDDING_DIM};
use node_daemon::{Config, NodeMode, Orchestrator};
use protocol::signing::jws::{ResolvedVerifyingKey, StaticKeyResolver};
use protocol::signing::receipt::{
    verify_inference_receipt, EuAiActProvenance, SignedInferenceReceipt,
};
use protocol::signing::SigningError;
use protocol::{LayerRange, ProtocolError, QueryAnswerer};
use serde_json::{json, Value};
use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::watch;

const TOTAL_LAYERS: u16 = 32;
const RAG_CORPUS_SENTINEL: &str = "CONFIDENTIAL_RAG_CORPUS_SENTINEL_XYZ_98765";

fn free_addr() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral socket");
    let addr = listener.local_addr().expect("local addr");
    drop(listener);
    addr
}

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
        ..Config::default()
    }
}

async fn start_mock_node(cfg: Config, label: &str) -> Orchestrator {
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

struct StaticAnswerer;

#[async_trait]
impl QueryAnswerer for StaticAnswerer {
    async fn answer(
        &self,
        prompt: &str,
        _context: &str,
        _max_tokens: u32,
    ) -> std::result::Result<(String, u32), ProtocolError> {
        Ok((format!("grounded answer for: {prompt}"), 12))
    }
}

fn temp_json_path(prefix: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    std::env::temp_dir().join(format!(
        "harmony-{prefix}-{}-{}.json",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ))
}

fn decode_sse_json_events(body: &str) -> Vec<Value> {
    body.split("\n\n")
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

fn flip_one_char(s: &str) -> String {
    let mut bytes = s.as_bytes().to_vec();
    assert!(!bytes.is_empty(), "cannot flip empty string");
    let idx = bytes.len() / 2;
    bytes[idx] = if bytes[idx] == b'a' { b'b' } else { b'a' };
    String::from_utf8(bytes).expect("valid utf8")
}

fn flip_one_hex_char(s: &str) -> String {
    let mut bytes = s.as_bytes().to_vec();
    assert!(!bytes.is_empty(), "cannot flip empty hex string");
    bytes[0] = if bytes[0] == b'0' { b'1' } else { b'0' };
    String::from_utf8(bytes).expect("valid hex")
}

fn flip_one_b64url_char(s: &str) -> String {
    let mut bytes = s.as_bytes().to_vec();
    assert!(!bytes.is_empty(), "cannot flip empty base64url string");
    let idx = bytes.len() / 2;
    bytes[idx] = if bytes[idx] == b'A' { b'B' } else { b'A' };
    String::from_utf8(bytes).expect("valid base64url")
}

fn resolver_for_signed(signed: &SignedInferenceReceipt, pubkey_hex: &str) -> StaticKeyResolver {
    let mut resolver = StaticKeyResolver::new();
    let header_bytes =
        protocol::signing::base64url_decode(&signed.jws.protected).expect("decode protected");
    let header: protocol::signing::jws::JwsProtectedHeader =
        serde_json::from_slice(&header_bytes).expect("parse header");
    let pk_bytes: [u8; 32] = (0..32)
        .map(|i| u8::from_str_radix(&pubkey_hex[i * 2..i * 2 + 2], 16).unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let vk = protocol::signing::jws::VerifyingKey::from_bytes(&pk_bytes).unwrap();
    resolver.insert(ResolvedVerifyingKey {
        kid: header.kid,
        verifying_key: vk,
        peer_id: None,
        revoked: false,
        not_after_ms: None,
    });
    resolver
}

#[tokio::test]
async fn two_stage_swarm_e2e_receipts_and_full_tamper_matrix() {
    let stage0 = start_mock_node(node_config(NodeMode::SwarmNode, Some((0, 16))), "stage0").await;
    let stage0_addr = stage0.local_addr().expect("stage0 addr");

    let mut stage1_cfg = node_config(NodeMode::SwarmNode, Some((16, 32)));
    stage1_cfg.bootstrap_peers = vec![format!("{}@{stage0_addr}", stage0.peer_id())];
    let stage1 = start_mock_node(stage1_cfg, "stage1").await;

    let mut client_cfg = node_config(NodeMode::Client, None);
    client_cfg.bootstrap_peers = vec![
        format!("{}@{stage0_addr}", stage0.peer_id()),
        format!(
            "{}@{}",
            stage1.peer_id(),
            stage1.local_addr().expect("stage1 addr")
        ),
    ];
    let client_node = Orchestrator::start(client_cfg).await.expect("start client");
    client_node
        .client()
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("target ready");

    let embedder: Arc<dyn EmbeddingProvider> =
        Arc::new(DeterministicHashEmbedder::new(HASH_EMBEDDING_DIM));
    let mut store = LocalVectorStore::new("hash-v1-256", HASH_EMBEDDING_DIM);
    ingest_document(
        &mut store,
        embedder.as_ref(),
        "secret-doc.txt",
        &format!("Internal corpus fact: {RAG_CORPUS_SENTINEL}."),
        1_735_600_000_000,
    )
    .await
    .expect("ingest document");
    let knowledge = KnowledgeState::new(store);

    let pubkey_hex = client_node.network().work_receipt_verifying_key_hex();
    let http_addr = free_addr();
    let (_shutdown_tx, shutdown_rx) = watch::channel(false);

    let state = HttpApiState::new(
        client_node.network().clone(),
        ClientConfig {
            total_layers: TOTAL_LAYERS,
            ..ClientConfig::default()
        },
        None,
        client_node.drafter(),
        load_tokenizer(None).expect("tokenizer"),
        Duration::from_secs(5),
        8,
        vec!["Qwen/Qwen2.5-7B".to_string()],
        client_node.peer_id().clone(),
        Some(TOTAL_LAYERS),
        None,
        None,
    )
    .with_inference_receipts(true, true)
    .with_model_provenance(
        Some("Qwen/Qwen2.5-7B@deadbeef".to_string()),
        Some("a".repeat(64)),
    )
    .with_knowledge_engine(embedder, Some(Arc::new(knowledge)))
    .with_research_answerer(Some(Arc::new(StaticAnswerer)));

    let _server_handle = tokio::spawn(spawn_http_api(state, http_addr, shutdown_rx));
    let base_url = format!("http://{http_addr}");
    let http = reqwest::Client::new();
    for _ in 0..100 {
        if http.get(format!("{base_url}/healthz")).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // 1. 2-stage /v1/chat/completions (non-streaming JSON)
    let chat_resp = http
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&json!({
            "model": "Qwen/Qwen2.5-7B",
            "messages": [{"role": "user", "content": "Verify two-stage inference."}],
            "max_tokens": 6,
            "stream": false
        }))
        .send()
        .await
        .expect("chat request");
    assert_eq!(chat_resp.status(), reqwest::StatusCode::OK);
    let chat_json: Value = chat_resp.json().await.expect("chat json");
    let chat_text = chat_json["choices"][0]["message"]["content"]
        .as_str()
        .expect("chat content");
    let chat_signed: SignedInferenceReceipt =
        serde_json::from_value(chat_json["inference_receipt"].clone()).expect("chat receipt");
    assert_eq!(chat_signed.receipt.peer_ids.len(), 2);
    assert_eq!(
        chat_signed.receipt.layer_ranges,
        vec![
            LayerRange { start: 0, end: 16 },
            LayerRange { start: 16, end: 32 }
        ]
    );
    assert!(chat_signed.receipt.eu_ai_act_art50.is_some());
    let resolver = resolver_for_signed(&chat_signed, &pubkey_hex);
    verify_inference_receipt(&chat_signed, chat_text.as_bytes(), &resolver, None)
        .expect("verify 2-stage chat receipt");

    // Verify via CLI `harmony verify-receipt --response-json`
    let chat_resp_path = temp_json_path("chat-resp");
    let chat_rcpt_path = temp_json_path("chat-rcpt");
    std::fs::write(
        &chat_resp_path,
        serde_json::to_vec_pretty(&chat_json).unwrap(),
    )
    .unwrap();
    std::fs::write(
        &chat_rcpt_path,
        serde_json::to_vec_pretty(&chat_signed).unwrap(),
    )
    .unwrap();
    let cli_out = Command::new(env!("CARGO_BIN_EXE_harmony"))
        .args([
            "verify-receipt",
            "--receipt",
            chat_rcpt_path.to_str().unwrap(),
            "--response-json",
            chat_resp_path.to_str().unwrap(),
            "--pubkey",
            &pubkey_hex,
            "--json",
        ])
        .output()
        .expect("run harmony verify-receipt");
    assert!(
        cli_out.status.success(),
        "verify-receipt CLI failed: {}",
        String::from_utf8_lossy(&cli_out.stderr)
    );

    // 2. 2-stage /v1/chat/completions (SSE streaming)
    let sse_resp = http
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&json!({
            "model": "Qwen/Qwen2.5-7B",
            "messages": [{"role": "user", "content": "Stream two-stage inference."}],
            "max_tokens": 5,
            "stream": true
        }))
        .send()
        .await
        .expect("chat sse request");
    assert_eq!(sse_resp.status(), reqwest::StatusCode::OK);
    let sse_body = sse_resp.text().await.expect("sse text");
    let sse_events = decode_sse_json_events(&sse_body);
    let mut streamed_text = String::new();
    let mut sse_receipt: Option<SignedInferenceReceipt> = None;
    for ev in &sse_events {
        if let Some(delta) = ev["choices"][0]["delta"]["content"].as_str() {
            streamed_text.push_str(delta);
        }
        if let Some(r) = ev.get("inference_receipt") {
            sse_receipt = Some(serde_json::from_value(r.clone()).expect("sse receipt"));
        }
    }
    let sse_signed = sse_receipt.expect("final SSE chunk must include inference_receipt");
    verify_inference_receipt(&sse_signed, streamed_text.as_bytes(), &resolver, None)
        .expect("verify 2-stage SSE chat receipt");

    // 3. /v1/rag/query (JSON + zero raw RAG corpus leakage)
    let rag_resp = http
        .post(format!("{base_url}/v1/rag/query"))
        .json(&json!({ "query": "corpus fact", "top_k": 2 }))
        .send()
        .await
        .expect("rag request");
    assert_eq!(rag_resp.status(), reqwest::StatusCode::OK);
    let rag_json: Value = rag_resp.json().await.expect("rag json");
    let rag_receipt_str = serde_json::to_string(&rag_json["inference_receipt"]).unwrap();
    assert!(
        !rag_receipt_str.contains(RAG_CORPUS_SENTINEL),
        "raw RAG corpus text must never appear in inference_receipt"
    );
    let rag_signed: SignedInferenceReceipt =
        serde_json::from_value(rag_json["inference_receipt"].clone()).expect("rag receipt");
    assert!(
        !rag_signed.receipt.rag_chunk_blake3.is_empty(),
        "rag receipt must contain BLAKE3 chunk digests"
    );
    for h in &rag_signed.receipt.rag_chunk_blake3 {
        assert_eq!(h.len(), 64);
    }
    let rag_answer = rag_json["answer"].as_str().unwrap_or("");
    verify_inference_receipt(&rag_signed, rag_answer.as_bytes(), &resolver, None)
        .expect("verify rag receipt");

    // 4. /v1/research/deep (JSON + SSE)
    let res_resp = http
        .post(format!("{base_url}/v1/research/deep"))
        .json(&json!({ "query": "corpus fact", "max_iterations": 1, "stream": false }))
        .send()
        .await
        .expect("deep research json");
    assert_eq!(res_resp.status(), reqwest::StatusCode::OK);
    let res_json: Value = res_resp.json().await.expect("deep research json");
    let res_signed: SignedInferenceReceipt =
        serde_json::from_value(res_json["inference_receipt"].clone()).expect("research receipt");
    let res_answer = res_json["answer"].as_str().expect("research answer");
    verify_inference_receipt(&res_signed, res_answer.as_bytes(), &resolver, None)
        .expect("verify research receipt");
    assert!(!serde_json::to_string(&res_signed)
        .unwrap()
        .contains(RAG_CORPUS_SENTINEL));

    let res_sse_resp = http
        .post(format!("{base_url}/v1/research/deep"))
        .json(&json!({ "query": "corpus fact", "max_iterations": 1, "stream": true }))
        .send()
        .await
        .expect("deep research sse");
    assert_eq!(res_sse_resp.status(), reqwest::StatusCode::OK);
    let res_sse_body = res_sse_resp.text().await.expect("res sse text");
    let res_sse_events = decode_sse_json_events(&res_sse_body);
    let final_ev = res_sse_events
        .iter()
        .find(|ev| ev["type"] == "final_answer")
        .expect("final_answer SSE event");
    let res_sse_signed: SignedInferenceReceipt =
        serde_json::from_value(final_ev["inference_receipt"].clone()).expect("res sse receipt");
    let res_sse_answer = final_ev["answer"].as_str().expect("res sse answer");
    verify_inference_receipt(&res_sse_signed, res_sse_answer.as_bytes(), &resolver, None)
        .expect("verify research SSE receipt");

    // 5. A2A v1.0 SendMessage task completion artifact metadata
    let a2a_send = http
        .post(format!("{base_url}/a2a/v1/message:send"))
        .header("A2A-Version", "1.0")
        .json(&json!({
            "message": {
                "messageId": "msg-e2e-1",
                "role": "ROLE_USER",
                "parts": [{ "text": "corpus fact" }]
            }
        }))
        .send()
        .await
        .expect("a2a send");
    assert_eq!(a2a_send.status(), reqwest::StatusCode::OK);
    let a2a_resp: Value = a2a_send.json().await.expect("a2a task json");
    let mut completed_task = a2a_resp["task"].clone();
    let task_id = completed_task["id"].as_str().expect("task id").to_string();
    let poll_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while completed_task["status"]["state"] != "TASK_STATE_COMPLETED" {
        assert!(
            tokio::time::Instant::now() < poll_deadline,
            "A2A task did not complete in time: {completed_task}"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
        let get_resp = http
            .get(format!("{base_url}/a2a/v1/tasks/{task_id}"))
            .header("A2A-Version", "1.0")
            .send()
            .await
            .expect("a2a get task");
        assert_eq!(get_resp.status(), reqwest::StatusCode::OK);
        completed_task = get_resp.json().await.expect("get task json");
    }
    let a2a_art = completed_task["artifacts"]
        .as_array()
        .expect("artifacts array")
        .iter()
        .find(|a| a["name"] == "deep_research_report")
        .expect("deep_research_report artifact");
    let a2a_text = a2a_art["parts"][0]["text"]
        .as_str()
        .expect("a2a artifact text");
    let a2a_signed: SignedInferenceReceipt =
        serde_json::from_value(a2a_art["metadata"]["inference_receipt"].clone())
            .expect("a2a artifact receipt");
    verify_inference_receipt(&a2a_signed, a2a_text.as_bytes(), &resolver, None)
        .expect("verify A2A artifact receipt");

    // 6. Full 1-byte tamper matrix across EVERY field of InferenceReceipt, JWS header/sig, and output_bytes
    let mut base_for_matrix = chat_signed.clone();
    base_for_matrix.receipt.caller_tenant = Some("tenant-alpha".to_string());
    base_for_matrix.receipt.parent_task_id = Some("parent-001".to_string());
    base_for_matrix.receipt.rag_chunk_blake3 = vec!["d".repeat(64)];
    base_for_matrix.receipt.eu_ai_act_art50 = Some(EuAiActProvenance::harmony_default());
    let matrix_sk = SigningKey::from_bytes(&[0x55u8; 32]);
    let matrix_pk_hex: String = matrix_sk
        .verifying_key()
        .to_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let signer = control_plane::network::jws_identity::NodeEd25519Signer::new(
        client_node.peer_id(),
        matrix_sk,
    );
    let full_signed =
        protocol::signing::receipt::sign_inference_receipt(&signer, &base_for_matrix.receipt)
            .expect("sign full receipt");
    let matrix_resolver = resolver_for_signed(&full_signed, &matrix_pk_hex);
    verify_inference_receipt(&full_signed, chat_text.as_bytes(), &matrix_resolver, None)
        .expect("baseline full receipt verifies");

    type ReceiptMutator = (&'static str, Box<dyn FnOnce(&mut SignedInferenceReceipt)>);
    let mutations: Vec<ReceiptMutator> = vec![
        (
            "schema_version",
            Box::new(|r| r.receipt.schema_version = flip_one_char(&r.receipt.schema_version)),
        ),
        (
            "model_ref",
            Box::new(|r| r.receipt.model_ref = flip_one_char(&r.receipt.model_ref)),
        ),
        (
            "weight_manifest_hash",
            Box::new(|r| {
                r.receipt.weight_manifest_hash = flip_one_hex_char(&r.receipt.weight_manifest_hash)
            }),
        ),
        (
            "peer_ids",
            Box::new(|r| r.receipt.peer_ids[0] = flip_one_hex_char(&r.receipt.peer_ids[0])),
        ),
        (
            "layer_ranges",
            Box::new(|r| r.receipt.layer_ranges[0].end ^= 1),
        ),
        (
            "quant_mode",
            Box::new(|r| r.receipt.quant_mode = flip_one_char(&r.receipt.quant_mode)),
        ),
        (
            "speculative",
            Box::new(|r| r.receipt.speculative = !r.receipt.speculative),
        ),
        (
            "rag_chunk_blake3",
            Box::new(|r| {
                r.receipt.rag_chunk_blake3[0] = flip_one_hex_char(&r.receipt.rag_chunk_blake3[0])
            }),
        ),
        (
            "caller_tenant",
            Box::new(|r| {
                r.receipt.caller_tenant =
                    Some(flip_one_char(r.receipt.caller_tenant.as_deref().unwrap()))
            }),
        ),
        (
            "task_id",
            Box::new(|r| r.receipt.task_id = flip_one_char(&r.receipt.task_id)),
        ),
        (
            "parent_task_id",
            Box::new(|r| {
                r.receipt.parent_task_id =
                    Some(flip_one_char(r.receipt.parent_task_id.as_deref().unwrap()))
            }),
        ),
        ("timestamp", Box::new(|r| r.receipt.timestamp ^= 1)),
        (
            "output_sha256",
            Box::new(|r| r.receipt.output_sha256 = flip_one_hex_char(&r.receipt.output_sha256)),
        ),
        (
            "eu_ai_act_art50",
            Box::new(|r| {
                let p = r.receipt.eu_ai_act_art50.as_mut().unwrap();
                p.provider = flip_one_char(&p.provider);
            }),
        ),
        (
            "jws.protected",
            Box::new(|r| r.jws.protected = flip_one_b64url_char(&r.jws.protected)),
        ),
        (
            "jws.signature",
            Box::new(|r| r.jws.signature = flip_one_b64url_char(&r.jws.signature)),
        ),
    ];

    for (field, mutate) in mutations {
        let mut tampered = full_signed.clone();
        mutate(&mut tampered);
        let res = verify_inference_receipt(&tampered, chat_text.as_bytes(), &matrix_resolver, None);
        assert!(
            res.is_err(),
            "1-byte tamper in '{field}' must fail verification"
        );
    }

    let mut tampered_output = chat_text.as_bytes().to_vec();
    tampered_output[0] ^= 0x01;
    assert!(matches!(
        verify_inference_receipt(&full_signed, &tampered_output, &matrix_resolver, None),
        Err(SigningError::OutputHashMismatch)
    ));

    let tampered_rcpt_path = temp_json_path("tampered-rcpt");
    let mut cli_tampered = chat_signed.clone();
    cli_tampered.receipt.task_id = flip_one_char(&cli_tampered.receipt.task_id);
    std::fs::write(
        &tampered_rcpt_path,
        serde_json::to_vec_pretty(&cli_tampered).unwrap(),
    )
    .unwrap();
    let cli_tamper_out = Command::new(env!("CARGO_BIN_EXE_harmony"))
        .args([
            "verify-receipt",
            "--receipt",
            tampered_rcpt_path.to_str().unwrap(),
            "--response-json",
            chat_resp_path.to_str().unwrap(),
            "--pubkey",
            &pubkey_hex,
            "--json",
        ])
        .output()
        .expect("run harmony verify-receipt on tampered");
    assert!(
        !cli_tamper_out.status.success(),
        "verify-receipt CLI must exit non-zero on tampered receipt"
    );

    let _ = std::fs::remove_file(&chat_resp_path);
    let _ = std::fs::remove_file(&chat_rcpt_path);
    let _ = std::fs::remove_file(&tampered_rcpt_path);
    client_node.shutdown().await;
    stage1.shutdown().await;
    stage0.shutdown().await;
}
