//! TDD contract tests for SDK gateway endpoints (`/v1/rag/query`, `/v1/research/deep`)
//! and cross-language Ed25519 `WorkReceipt` golden test vectors.

use async_trait::async_trait;
use compute_plane::{load_tokenizer, MockBackend};
use ed25519_dalek::{SigningKey, VerifyingKey};
use knowledge_plane::{
    ingest_document, DeterministicHashEmbedder, EmbeddingProvider, LocalVectorStore,
};
use node_daemon::audit_log::format_receipt_line;
use node_daemon::client::ClientConfig;
use node_daemon::http_api::{spawn_http_api, HttpApiState};
use node_daemon::orchestrator::EngineKind;
use node_daemon::rag::{KnowledgeState, HASH_EMBEDDING_DIM};
use node_daemon::{Config, NodeMode, Orchestrator};
use protocol::{InferenceEngine, LayerRange, ProtocolError, QueryAnswerer, SessionId, WorkReceipt};
use serde_json::{json, Value};
use std::net::{SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::watch;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn free_addr() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral socket");
    let addr = listener.local_addr().expect("local addr");
    drop(listener);
    addr
}

struct DeterministicAnswerer;

#[async_trait]
impl QueryAnswerer for DeterministicAnswerer {
    async fn answer(
        &self,
        prompt: &str,
        context: &str,
        _max_tokens: u32,
    ) -> std::result::Result<(String, u32), ProtocolError> {
        let snippet: String = context.chars().take(48).collect();
        Ok((format!("synthesized[{prompt}]: {snippet}"), 24))
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = if chunk.len() > 1 { chunk[1] } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] } else { 0 };
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(b2 & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[test]
fn test_generate_and_verify_work_receipt_golden_vectors() {
    let signing_key = SigningKey::from_bytes(&[0x42u8; 32]);
    let verifying_key: VerifyingKey = signing_key.verifying_key();
    let wrong_signing_key = SigningKey::from_bytes(&[0x99u8; 32]);
    let wrong_verifying_key: VerifyingKey = wrong_signing_key.verifying_key();

    let vk_hex = hex_encode(&verifying_key.to_bytes());
    let vk_b64 = base64_encode(&verifying_key.to_bytes());
    let wrong_vk_hex = hex_encode(&wrong_verifying_key.to_bytes());
    let wrong_vk_b64 = base64_encode(&wrong_verifying_key.to_bytes());

    let mut r1 = WorkReceipt::unsigned(
        "peer-stage-alpha".to_string(),
        SessionId(1001),
        LayerRange { start: 0, end: 14 },
        12,
        1_730_000_100_000,
    );
    r1.sign(&signing_key);

    let mut r2 = WorkReceipt::unsigned(
        "peer-stage-alpha".to_string(),
        SessionId(1002),
        LayerRange { start: 0, end: 14 },
        6,
        1_730_000_200_000,
    );
    r2.sign(&signing_key);

    let mut r3 = WorkReceipt::unsigned(
        "peer-stage-beta".to_string(),
        SessionId(1001),
        LayerRange { start: 14, end: 28 },
        7,
        1_730_000_150_000,
    );
    r3.sign(&signing_key);

    assert!(r1.verify(&verifying_key));
    assert!(r2.verify(&verifying_key));
    assert!(r3.verify(&verifying_key));
    assert!(!r1.verify(&wrong_verifying_key));

    let line1 = format_receipt_line(&r1, &vk_hex).expect("format r1");
    let line2 = format_receipt_line(&r2, &vk_hex).expect("format r2");
    let line3 = format_receipt_line(&r3, &vk_hex).expect("format r3");

    // Tampered token count (12 -> 999) keeping original signature
    let mut tampered = r1.clone();
    tampered.verified_tokens = 999;
    assert!(!tampered.verify(&verifying_key));
    let tampered_line = format_receipt_line(&tampered, &vk_hex).expect("format tampered");

    // Malformed signature cases
    let mut bad_hex_val: Value = serde_json::from_str(&line1).unwrap();
    bad_hex_val["signature_hex"] = json!("zz_not_hex_at_all");
    let bad_hex_line = serde_json::to_string(&bad_hex_val).unwrap();

    let mut short_sig_val: Value = serde_json::from_str(&line1).unwrap();
    short_sig_val["signature_hex"] = json!("deadbeef");
    let short_sig_line = serde_json::to_string(&short_sig_val).unwrap();

    let fixture = json!({
        "schema_version": 1,
        "signer_public_key_hex": vk_hex,
        "signer_public_key_base64": vk_b64,
        "wrong_public_key_hex": wrong_vk_hex,
        "wrong_public_key_base64": wrong_vk_b64,
        "expected_totals": {
            "total_verified_tokens": 25,
            "by_peer": {
                "peer-stage-alpha": 18,
                "peer-stage-beta": 7
            }
        },
        "valid_receipts": [
            {
                "jsonl": line1,
                "signing_payload_hex": hex_encode(&r1.signing_payload()),
                "peer_id": "peer-stage-alpha",
                "session_id": 1001,
                "layer_start": 0,
                "layer_end": 14,
                "verified_tokens": 12,
                "timestamp_ms": 1_730_000_100_000u64
            },
            {
                "jsonl": line2,
                "signing_payload_hex": hex_encode(&r2.signing_payload()),
                "peer_id": "peer-stage-alpha",
                "session_id": 1002,
                "layer_start": 0,
                "layer_end": 14,
                "verified_tokens": 6,
                "timestamp_ms": 1_730_000_200_000u64
            },
            {
                "jsonl": line3,
                "signing_payload_hex": hex_encode(&r3.signing_payload()),
                "peer_id": "peer-stage-beta",
                "session_id": 1001,
                "layer_start": 14,
                "layer_end": 28,
                "verified_tokens": 7,
                "timestamp_ms": 1_730_000_150_000u64
            }
        ],
        "tampered_field_receipt": {
            "description": "verified_tokens modified from 12 to 999 after signing",
            "jsonl": tampered_line
        },
        "wrong_public_key_receipt": {
            "description": "valid signature verified against wrong_public_key_hex",
            "jsonl": line1,
            "public_key_hex": wrong_vk_hex,
            "public_key_base64": wrong_vk_b64
        },
        "malformed_signature_cases": [
            {
                "name": "non_hex_signature",
                "jsonl": bad_hex_line
            },
            {
                "name": "wrong_length_signature",
                "jsonl": short_sig_line
            },
            {
                "name": "invalid_json",
                "jsonl": "{not-valid-json"
            }
        ]
    });

    let vectors_dir = workspace_root().join("sdks/test-vectors");
    std::fs::create_dir_all(&vectors_dir).expect("create sdks/test-vectors");
    let vectors_file = vectors_dir.join("work_receipt_vectors.json");
    let serialized = serde_json::to_string_pretty(&fixture).expect("serialize fixture") + "\n";
    std::fs::write(&vectors_file, &serialized).expect("write work_receipt_vectors.json");

    let reloaded: Value =
        serde_json::from_str(&std::fs::read_to_string(&vectors_file).unwrap()).unwrap();
    assert_eq!(reloaded["valid_receipts"].as_array().unwrap().len(), 3);
    assert_eq!(reloaded["expected_totals"]["total_verified_tokens"], 25);
}

#[tokio::test]
async fn test_gateway_rag_and_deep_research_http_endpoints() {
    let worker_cfg = Config {
        mode: NodeMode::SwarmNode,
        layers: Some((0, 8)),
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        quic_timeout_ms: 2000,
        probe_environment: false,
        total_layers: Some(8),
        generate_tokens: 0,
        ..Config::default()
    };
    let engine: Box<dyn InferenceEngine> = Box::new(MockBackend::new().with_reference_target());
    let node = Orchestrator::start_with_engine(worker_cfg, engine, EngineKind::Mock)
        .await
        .expect("start node");

    let embedder = Arc::new(DeterministicHashEmbedder::new(HASH_EMBEDDING_DIM));
    let mut store = LocalVectorStore::new(embedder.id(), HASH_EMBEDDING_DIM);
    ingest_document(
        &mut store,
        embedder.as_ref(),
        "architecture.md",
        "QUIC mTLS failover reconstructs KV cache state on warm standby nodes under 1.5 seconds.\n\n\
         Speculative decoding drafts K candidate tokens locally and verifies them in one pipeline hop.",
        120,
    )
    .await
    .expect("ingest doc");
    let knowledge = Arc::new(KnowledgeState::new(store));

    let state = HttpApiState::new(
        node.network().clone(),
        ClientConfig {
            total_layers: 8,
            ..ClientConfig::default()
        },
        None,
        node.drafter(),
        load_tokenizer(None).expect("tokenizer"),
        Duration::from_secs(2),
        16,
        vec!["swarm-auto".to_string()],
        node.peer_id().clone(),
        Some(8),
        Some("test-api-secret".to_string()),
        None,
    )
    .with_knowledge_engine(embedder, Some(knowledge))
    .with_research_answerer(Some(Arc::new(DeterministicAnswerer)));

    let addr = free_addr();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server = spawn_http_api(state, addr, shutdown_rx);
    let base_url = format!("http://{addr}");
    let http = reqwest::Client::new();

    // Wait for HTTP listener
    for _ in 0..40 {
        if http
            .get(format!("{base_url}/v1/models"))
            .bearer_auth("test-api-secret")
            .send()
            .await
            .is_ok()
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    // 1. Unauthorized RAG call must return 401
    let unauth = http
        .post(format!("{base_url}/v1/rag/query"))
        .json(&json!({"query": "QUIC failover", "top_k": 2}))
        .send()
        .await
        .expect("unauth rag call");
    assert_eq!(unauth.status().as_u16(), 401);

    // 2. Authorized RAG query returns chunks with peer_id, hamming_distance, score, latency_ms
    let rag_resp = http
        .post(format!("{base_url}/v1/rag/query"))
        .bearer_auth("test-api-secret")
        .json(&json!({"query": "QUIC failover KV cache", "top_k": 2}))
        .send()
        .await
        .expect("rag call");
    assert_eq!(rag_resp.status().as_u16(), 200);
    let rag_body: Value = rag_resp.json().await.expect("rag json");
    let chunks = rag_body["chunks"].as_array().expect("chunks array");
    assert!(!chunks.is_empty(), "expected retrieved chunks");
    assert_eq!(chunks[0]["peer_id"], *node.peer_id());
    assert!(chunks[0]["hamming_distance"].as_u64().unwrap() <= 64);
    assert!(rag_body["latency_ms"].as_f64().is_some());

    // 3. Non-streaming Deep Research returns synthesized answer + iteration/sub-query telemetry
    let research_resp = http
        .post(format!("{base_url}/v1/research/deep"))
        .bearer_auth("test-api-secret")
        .json(&json!({
            "query": "How does failover recover KV state?",
            "max_iterations": 2,
            "stream": false
        }))
        .send()
        .await
        .expect("deep research call");
    assert_eq!(research_resp.status().as_u16(), 200);
    let research_body: Value = research_resp.json().await.expect("research json");
    assert!(research_body["answer"]
        .as_str()
        .unwrap_or_default()
        .contains("synthesized"));
    assert!(!research_body["iterations"].as_array().unwrap().is_empty());
    assert!(!research_body["sub_answers"].as_array().unwrap().is_empty());

    // 4. Streaming Deep Research emits iteration_start, sub_query_dispatched, sub_query_completed, final_answer, [DONE]
    let stream_resp = http
        .post(format!("{base_url}/v1/research/deep"))
        .bearer_auth("test-api-secret")
        .json(&json!({
            "query": "How does speculative decoding verify tokens?",
            "max_iterations": 2,
            "stream": true
        }))
        .send()
        .await
        .expect("deep research stream call");
    assert_eq!(stream_resp.status().as_u16(), 200);
    let sse_text = stream_resp.text().await.expect("sse text");
    for event_kind in [
        "\"type\":\"iteration_start\"",
        "\"type\":\"sub_query_dispatched\"",
        "\"type\":\"sub_query_completed\"",
        "\"type\":\"final_answer\"",
        "data: [DONE]",
    ] {
        assert!(
            sse_text.contains(event_kind),
            "SSE stream missing `{event_kind}` in:\n{sse_text}"
        );
    }

    let _ = shutdown_tx.send(true);
    let _ = server.await;
    node.shutdown().await;
}

#[tokio::test]
async fn test_status_metrics_rag_and_research_expose_phase6_telemetry_fields() {
    let worker_cfg = Config {
        mode: NodeMode::SwarmNode,
        layers: Some((0, 8)),
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        quic_timeout_ms: 2000,
        probe_environment: false,
        total_layers: Some(8),
        generate_tokens: 0,
        ..Config::default()
    };
    let engine: Box<dyn InferenceEngine> = Box::new(MockBackend::new().with_reference_target());
    let node = Orchestrator::start_with_engine(worker_cfg, engine, EngineKind::Mock)
        .await
        .expect("start node");

    let embedder = Arc::new(DeterministicHashEmbedder::new(HASH_EMBEDDING_DIM));
    let mut store = LocalVectorStore::new(embedder.id(), HASH_EMBEDDING_DIM);
    ingest_document(
        &mut store,
        embedder.as_ref(),
        "governance.md",
        "Tit-for-tat priority queues prioritize verified contributors under contention.",
        120,
    )
    .await
    .expect("ingest doc");
    let knowledge = Arc::new(KnowledgeState::new(store));

    let state = HttpApiState::new(
        node.network().clone(),
        ClientConfig {
            total_layers: 8,
            ..ClientConfig::default()
        },
        None,
        node.drafter(),
        load_tokenizer(None).expect("tokenizer"),
        Duration::from_secs(2),
        16,
        vec!["swarm-auto".to_string()],
        node.peer_id().clone(),
        Some(8),
        None,
        None,
    )
    .with_knowledge_engine(embedder, Some(knowledge))
    .with_research_answerer(Some(Arc::new(DeterministicAnswerer)));

    let addr = free_addr();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server = spawn_http_api(state, addr, shutdown_rx);
    let base_url = format!("http://{addr}");
    let http = reqwest::Client::new();

    for _ in 0..40 {
        if http
            .get(format!("{base_url}/v1/models"))
            .send()
            .await
            .is_ok()
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    // Spoofed X-Swarm-Peer-Id must resolve to consumer; valid registered contributor resolves to contributor.
    let rag_consumer = http
        .post(format!("{base_url}/v1/rag/query"))
        .header("x-swarm-peer-id", "untrusted-spoof")
        .json(&json!({"query": "priority queues", "top_k": 2}))
        .send()
        .await
        .expect("rag consumer call");
    assert_eq!(rag_consumer.status().as_u16(), 200);
    let rag_body: Value = rag_consumer.json().await.expect("rag json");
    assert_eq!(rag_body["cache_hit"], "none");
    assert!(rag_body.get("early_exit_layer").is_some());
    assert!(rag_body.get("active_adapter").is_some());
    assert!(rag_body["rag_route_peers"].is_array());
    assert_eq!(rag_body["queue_tier"], "consumer");

    let research_resp = http
        .post(format!("{base_url}/v1/research/deep"))
        .header("x-swarm-peer-id", node.peer_id())
        .json(&json!({"query": "How does priority scheduling work?", "max_iterations": 1, "stream": false}))
        .send()
        .await
        .expect("deep research call");
    assert_eq!(research_resp.status().as_u16(), 200);
    let research_body: Value = research_resp.json().await.expect("research json");
    assert_eq!(research_body["cache_hit"], "none");
    assert!(research_body.get("early_exit_layer").is_some());
    assert!(research_body.get("active_adapter").is_some());
    assert!(research_body["rag_route_peers"].is_array());
    assert_eq!(research_body["queue_tier"], "contributor");

    let status_resp = http
        .get(format!("{base_url}/v1/swarm/status?format=json"))
        .send()
        .await
        .expect("status call");
    assert_eq!(status_resp.status().as_u16(), 200);
    let status_body: Value = status_resp.json().await.expect("status json");
    assert!(status_body["cache_hit"].is_string());
    assert!(status_body.get("early_exit_layer").is_some());
    assert!(status_body.get("active_adapter").is_some());
    assert!(status_body["rag_route_peers"].is_array());
    assert!(status_body["queue_tier"].is_string());

    let metrics_text = http
        .get(format!("{base_url}/metrics?format=prom"))
        .send()
        .await
        .expect("metrics call")
        .text()
        .await
        .expect("metrics text");
    for expected in [
        "harmony_cache_hits_total{tier=\"exact\"}",
        "harmony_cache_hits_total{tier=\"semantic\"}",
        "harmony_cache_hits_total{tier=\"none\"}",
        "harmony_early_exits_total",
        "harmony_last_early_exit_layer",
        "harmony_rag_route_peers_count",
        "harmony_queue_requests_total{queue_tier=\"contributor\"}",
        "harmony_queue_requests_total{queue_tier=\"consumer\"}",
    ] {
        assert!(
            metrics_text.contains(expected),
            "Prometheus output missing `{expected}`:\n{metrics_text}"
        );
    }

    let _ = shutdown_tx.send(true);
    let _ = server.await;
    node.shutdown().await;
}

#[tokio::test]
async fn test_http_rag_documents_json_multipart_dedup_list_and_delete_refreshes_rag_route() {
    let gateway = Orchestrator::start(Config {
        mode: NodeMode::Hybrid,
        listen_addr: "127.0.0.1:0".into(),
        probe_environment: false,
        total_layers: Some(8),
        ..Config::default()
    })
    .await
    .expect("start gateway");

    let embedder = Arc::new(DeterministicHashEmbedder::new(HASH_EMBEDDING_DIM));
    let store = LocalVectorStore::new_turboquant(embedder.id(), HASH_EMBEDDING_DIM);
    let knowledge = Arc::new(KnowledgeState::new(store));
    let state = HttpApiState::new(
        gateway.network().clone(),
        ClientConfig {
            total_layers: 8,
            ..ClientConfig::default()
        },
        None,
        gateway.drafter(),
        load_tokenizer(None).expect("tokenizer"),
        Duration::from_secs(2),
        16,
        vec!["swarm-auto".to_string()],
        gateway.peer_id().clone(),
        Some(8),
        None,
        None,
    )
    .with_knowledge_engine(embedder, Some(knowledge));

    let addr = free_addr();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server = spawn_http_api(state, addr, shutdown_rx);
    let base_url = format!("http://{addr}");
    let http = reqwest::Client::new();

    for _ in 0..40 {
        if http
            .get(format!("{base_url}/v1/models"))
            .send()
            .await
            .is_ok()
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let doc_text = "ERR_QUIC_9911 triggers deterministic KV replay across standby replicas.\n\n\
                    Multi-party deduplication shares BLAKE3 content across tenant tags.";
    let post_json = http
        .post(format!("{base_url}/v1/rag/documents"))
        .json(&json!({
            "filename": "runbook.md",
            "content": doc_text,
            "tags": ["tenant:alpha"],
        }))
        .send()
        .await
        .expect("post json document");
    assert_eq!(post_json.status().as_u16(), 200);
    let body1: Value = post_json.json().await.expect("post json body");
    let doc_id = body1["document_id"].as_str().unwrap().to_string();
    assert_eq!(doc_id.len(), 16);
    assert_eq!(body1["blake3"].as_str().unwrap().len(), 64);
    assert_eq!(body1["deduplicated"], false);
    assert_eq!(body1["filename"], "runbook.md");
    assert!(body1["chunks_indexed"].as_u64().unwrap() >= 1);
    assert_eq!(body1["total_documents"], 1);

    let rag_hit = http
        .post(format!("{base_url}/v1/rag/query"))
        .json(&json!({"query": "ERR_QUIC_9911", "top_k": 3}))
        .send()
        .await
        .expect("rag query after upload");
    assert_eq!(rag_hit.status().as_u16(), 200);
    let rag_hit_body: Value = rag_hit.json().await.unwrap();
    assert!(!rag_hit_body["chunks"].as_array().unwrap().is_empty());

    let boundary = "----HarmonyBoundary7MA4YWxkTrZu0gW";
    let crlf_doc = doc_text.replace('\n', "\r\n");
    let multipart_body = format!(
        "--{boundary}\r\n\
         Content-Disposition: form-data; name=\"tags\"\r\n\r\n\
         [\"tenant:beta\"]\r\n\
         --{boundary}\r\n\
         Content-Disposition: form-data; name=\"file\"; filename=\"duplicate.md\"\r\n\
         Content-Type: text/markdown\r\n\r\n\
         {crlf_doc}\r\n\
         --{boundary}--\r\n"
    );
    let post_mp = http
        .post(format!("{base_url}/v1/rag/documents"))
        .header(
            reqwest::header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(multipart_body)
        .send()
        .await
        .expect("post multipart duplicate");
    assert_eq!(post_mp.status().as_u16(), 200);
    let body2: Value = post_mp.json().await.unwrap();
    assert_eq!(body2["document_id"], doc_id);
    assert_eq!(body2["deduplicated"], true);
    assert_eq!(body2["chunks_indexed"], 0);
    assert_eq!(body2["total_documents"], 1);

    let list_body: Value = http
        .get(format!("{base_url}/v1/rag/documents"))
        .send()
        .await
        .expect("list documents")
        .json()
        .await
        .unwrap();
    assert_eq!(list_body["total_documents"], 1);
    let docs = list_body["documents"].as_array().unwrap();
    assert_eq!(docs.len(), 1);
    assert!(docs[0]["compressed_bytes"].as_u64().unwrap() > 0);
    assert_eq!(docs[0]["source_peer"], *gateway.peer_id());

    let del_resp = http
        .delete(format!("{base_url}/v1/rag/documents/{doc_id}"))
        .send()
        .await
        .expect("delete document");
    assert_eq!(del_resp.status().as_u16(), 200);
    let del_body: Value = del_resp.json().await.unwrap();
    assert_eq!(del_body["deleted"], true);
    assert_eq!(del_body["total_documents"], 0);

    let rag_after: Value = http
        .post(format!("{base_url}/v1/rag/query"))
        .json(&json!({"query": "ERR_QUIC_9911", "top_k": 3}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(rag_after["chunks"].as_array().unwrap().is_empty());

    let list_after: Value = http
        .get(format!("{base_url}/v1/rag/documents"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(list_after["total_documents"], 0);

    let _ = shutdown_tx.send(true);
    let _ = server.await;
    gateway.shutdown().await;
}

struct RecordingWholeModelEngine {
    penalties: Arc<std::sync::Mutex<Vec<f32>>>,
    stop_id: u32,
    vocab_token_ids: Vec<u32>,
}

#[async_trait]
impl InferenceEngine for RecordingWholeModelEngine {
    async fn load_layer_slice(&mut self, _start: u16, _end: u16) -> protocol::Result<()> {
        Ok(())
    }

    async fn forward_activations(
        &mut self,
        activations: protocol::TensorPayload,
        _sequence_id: SessionId,
    ) -> protocol::Result<protocol::TensorPayload> {
        Ok(activations)
    }

    async fn verify_speculative_batch(
        &self,
        draft_tokens: Vec<u32>,
        activations: protocol::TensorPayload,
    ) -> protocol::Result<protocol::VerificationResult> {
        self.verify_speculative_batch_with_penalty(draft_tokens, activations, 1.0, Vec::new())
            .await
    }

    async fn verify_speculative_batch_with_penalty(
        &self,
        _draft_tokens: Vec<u32>,
        activations: protocol::TensorPayload,
        repetition_penalty: f32,
        _penalty_tokens: Vec<u32>,
    ) -> protocol::Result<protocol::VerificationResult> {
        self.penalties.lock().unwrap().push(repetition_penalty);
        let prompt_len = activations.data.len() / 4;
        let emitted = prompt_len.saturating_sub(activations.sequence_offset as usize);
        let next_tok = match emitted % 3 {
            1 => self.vocab_token_ids[0],
            2 => self.vocab_token_ids[1],
            _ => self.stop_id,
        };
        Ok(protocol::VerificationResult {
            accepted_count: 0,
            batch_size: 1,
            correction_token: Some(next_tok),
            output_activations: None,
        })
    }

    async fn evict_kv_cache(
        &mut self,
        _session_id: SessionId,
        _before_offset: u32,
    ) -> protocol::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn test_deep_research_http_zero_chunks_succeeds_with_parametric_synthesis_json_and_sse() {
    use compute_plane::load_tokenizer;
    use std::collections::HashMap;
    use std::sync::Mutex;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;
    use tokenizers::AddedToken;

    let mut vocab: HashMap<String, u32> = HashMap::new();
    for (idx, word) in [
        "[UNK]",
        "user",
        "system",
        "assistant",
        "parametric",
        "synthesis",
        "\n",
    ]
    .iter()
    .enumerate()
    {
        vocab.insert((*word).to_string(), idx as u32);
    }
    vocab.insert("<|im_start|>".to_string(), 7);
    vocab.insert("<|im_end|>".to_string(), 8);
    let model = WordLevel::builder()
        .vocab(vocab.into_iter().collect())
        .unk_token("[UNK]".into())
        .build()
        .expect("word-level model");
    let mut tk = tokenizers::Tokenizer::new(model);
    tk.with_pre_tokenizer(Some(Whitespace {}));
    tk.add_special_tokens(&[
        AddedToken::from("<|im_start|>", true),
        AddedToken::from("<|im_end|>", true),
    ]);
    let tok_path =
        std::env::temp_dir().join(format!("harmony-phase3-chatml-{}.json", std::process::id()));
    tk.save(&tok_path, false).expect("save chatml tokenizer");
    let tokenizer = load_tokenizer(Some(&tok_path)).expect("load chatml tokenizer");

    let penalties = Arc::new(Mutex::new(Vec::new()));
    let worker_engine: Box<dyn InferenceEngine> = Box::new(RecordingWholeModelEngine {
        penalties: penalties.clone(),
        stop_id: 8,
        vocab_token_ids: vec![4, 5],
    });
    let worker = Orchestrator::start_with_engine(
        Config {
            mode: NodeMode::SwarmNode,
            layers: Some((0, 8)),
            listen_addr: "127.0.0.1:0".into(),
            total_layers: Some(8),
            tokenizer_path: Some(tok_path.clone()),
            probe_environment: false,
            generate_tokens: 0,
            ..Config::default()
        },
        worker_engine,
        EngineKind::WholeModel,
    )
    .await
    .expect("start whole-model worker");

    let gateway = Orchestrator::start(Config {
        mode: NodeMode::Client,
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
    gateway
        .client()
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("whole-model target ready");

    let embedder = Arc::new(DeterministicHashEmbedder::new(HASH_EMBEDDING_DIM));
    let empty_store = LocalVectorStore::new_turboquant(embedder.id(), HASH_EMBEDDING_DIM);
    let empty_knowledge = Arc::new(KnowledgeState::new(empty_store));
    let state = HttpApiState::new(
        gateway.network().clone(),
        ClientConfig {
            total_layers: 8,
            draft_k: 1,
            adaptive_draft: false,
            specu_progressive: false,
            repetition_penalty: 1.1,
            stop_tokens: tokenizer.stop_token_ids(),
            ..ClientConfig::default()
        },
        None,
        gateway.drafter(),
        tokenizer,
        Duration::from_secs(2),
        16,
        vec!["swarm-auto".to_string()],
        gateway.peer_id().clone(),
        Some(8),
        None,
        None,
    )
    .with_knowledge_engine(embedder, Some(empty_knowledge));

    let addr = free_addr();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server = spawn_http_api(state, addr, shutdown_rx);
    let base_url = format!("http://{addr}");
    let http = reqwest::Client::new();

    for _ in 0..40 {
        if http
            .get(format!("{base_url}/v1/models"))
            .send()
            .await
            .is_ok()
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let json_resp = http
        .post(format!("{base_url}/v1/research/deep"))
        .json(&json!({
            "query": "Explain distributed consensus from first principles",
            "max_iterations": 2,
            "stream": false
        }))
        .send()
        .await
        .expect("non-streaming deep research");
    assert_eq!(json_resp.status().as_u16(), 200);
    let body: Value = json_resp.json().await.expect("deep research json");
    assert_eq!(body["parametric_fallback"], true);
    assert_eq!(
        body["timeline_notice"],
        "0 matching knowledge chunks — running parametric synthesis"
    );
    let answer = body["answer"].as_str().unwrap_or_default();
    assert!(!answer.is_empty());
    assert!(!answer.contains("<|im_end|>"));

    let sse_resp = http
        .post(format!("{base_url}/v1/research/deep"))
        .json(&json!({
            "query": "Explain distributed consensus from first principles",
            "max_iterations": 2,
            "stream": true
        }))
        .send()
        .await
        .expect("streaming deep research");
    assert_eq!(sse_resp.status().as_u16(), 200);
    let sse_text = sse_resp.text().await.expect("sse text");
    assert!(
        sse_text.contains("0 matching knowledge chunks — running parametric synthesis"),
        "{sse_text}"
    );
    assert!(sse_text.contains("\"type\":\"final_answer\""), "{sse_text}");
    assert!(
        sse_text.contains("\"parametric_fallback\":true"),
        "{sse_text}"
    );
    assert!(sse_text.contains("data: [DONE]"), "{sse_text}");
    assert!(!sse_text.contains("<|im_end|>"), "{sse_text}");

    {
        let recorded_penalties = penalties.lock().unwrap();
        assert!(!recorded_penalties.is_empty());
        assert!(recorded_penalties.iter().all(|&p| (p - 1.1).abs() < 1e-6));
    }

    let _ = shutdown_tx.send(true);
    let _ = server.await;
    gateway.shutdown().await;
    worker.shutdown().await;
    let _ = std::fs::remove_file(tok_path);
}

#[tokio::test]
async fn test_chat_completions_response_format_json_schema_and_openai_tool_calls_streaming_and_json(
) {
    let worker_cfg = Config {
        mode: NodeMode::SwarmNode,
        layers: Some((0, 8)),
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        quic_timeout_ms: 2000,
        probe_environment: false,
        total_layers: Some(8),
        generate_tokens: 0,
        ..Config::default()
    };
    let engine: Box<dyn InferenceEngine> = Box::new(MockBackend::new().with_reference_target());
    let worker = Orchestrator::start_with_engine(worker_cfg, engine, EngineKind::Mock)
        .await
        .expect("start worker");

    let gateway = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        bootstrap_peers: vec![format!(
            "{}@{}",
            worker.peer_id(),
            worker.local_addr().unwrap()
        )],
        total_layers: Some(8),
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("start gateway");
    gateway
        .client()
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("target ready");

    let tokenizer = load_tokenizer(None).expect("tokenizer");
    let state = HttpApiState::new(
        gateway.network().clone(),
        ClientConfig {
            total_layers: 8,
            draft_k: 4,
            ..ClientConfig::default()
        },
        None,
        gateway.drafter(),
        tokenizer,
        Duration::from_secs(2),
        128,
        vec!["swarm-auto".to_string()],
        gateway.peer_id().clone(),
        Some(8),
        None,
        None,
    );

    let addr = free_addr();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server = spawn_http_api(state, addr, shutdown_rx);
    let base_url = format!("http://{addr}");
    let http = reqwest::Client::new();

    for _ in 0..40 {
        if http
            .get(format!("{base_url}/v1/models"))
            .send()
            .await
            .is_ok()
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let schema_resp = http
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&json!({
            "model": "swarm-auto",
            "messages": [{"role": "user", "content": "Return cluster metrics"}],
            "max_tokens": 128,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "metrics",
                    "schema": {
                        "type": "object",
                        "required": ["status", "count"],
                        "properties": {
                            "status": {"type": "string"},
                            "count": {"type": "integer"}
                        }
                    }
                }
            }
        }))
        .send()
        .await
        .expect("json_schema chat completion");
    assert_eq!(schema_resp.status().as_u16(), 200);
    let schema_body: Value = schema_resp.json().await.expect("schema body");
    let raw_content = schema_body["choices"][0]["message"]["content"]
        .as_str()
        .expect("string content");
    let parsed_content: Value = serde_json::from_str(raw_content).expect("valid schema JSON");
    assert!(parsed_content["status"].is_string(), "{parsed_content}");
    assert!(parsed_content["count"].is_i64(), "{parsed_content}");

    let tools = json!([{
        "type": "function",
        "function": {
            "name": "get_cluster_health",
            "description": "Inspect live swarm cluster health",
            "parameters": {
                "type": "object",
                "required": ["include_peers"],
                "properties": {
                    "include_peers": {"type": "boolean"}
                }
            }
        }
    }]);
    let tool_json_resp = http
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&json!({
            "model": "swarm-auto",
            "messages": [{"role": "user", "content": "Check cluster health"}],
            "max_tokens": 128,
            "tools": tools,
            "tool_choice": "required"
        }))
        .send()
        .await
        .expect("tool_call json");
    assert_eq!(tool_json_resp.status().as_u16(), 200);
    let tool_body: Value = tool_json_resp.json().await.expect("tool body");
    assert_eq!(tool_body["choices"][0]["finish_reason"], "tool_calls");
    assert!(tool_body["choices"][0]["message"]["content"].is_null());
    let tool_calls = tool_body["choices"][0]["message"]["tool_calls"]
        .as_array()
        .expect("tool_calls array");
    assert_eq!(tool_calls.len(), 1);
    assert_eq!(tool_calls[0]["type"], "function");
    assert_eq!(tool_calls[0]["function"]["name"], "get_cluster_health");
    let args_str = tool_calls[0]["function"]["arguments"]
        .as_str()
        .expect("arguments string");
    let parsed_args: Value = serde_json::from_str(args_str).expect("valid args JSON");
    assert!(parsed_args["include_peers"].is_boolean(), "{parsed_args}");

    let tool_sse_resp = http
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&json!({
            "model": "swarm-auto",
            "messages": [{"role": "user", "content": "Check cluster health streaming"}],
            "max_tokens": 128,
            "stream": true,
            "tools": tools,
            "tool_choice": "required"
        }))
        .send()
        .await
        .expect("tool_call sse");
    assert_eq!(tool_sse_resp.status().as_u16(), 200);
    let sse_text = tool_sse_resp.text().await.expect("sse text");
    assert!(sse_text.contains("\"tool_calls\""), "{sse_text}");
    assert!(sse_text.contains("get_cluster_health"), "{sse_text}");
    assert!(
        sse_text.contains("\"finish_reason\":\"tool_calls\""),
        "{sse_text}"
    );
    assert!(sse_text.contains("data: [DONE]"), "{sse_text}");

    let _ = shutdown_tx.send(true);
    let _ = server.await;
    gateway.shutdown().await;
    worker.shutdown().await;
}

#[tokio::test]
async fn test_a2a_agent_card_and_async_task_lifecycle_submitted_working_completed_with_sse() {
    let worker_cfg = Config {
        mode: NodeMode::SwarmNode,
        layers: Some((0, 8)),
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        quic_timeout_ms: 2000,
        probe_environment: false,
        total_layers: Some(8),
        generate_tokens: 0,
        ..Config::default()
    };
    let engine: Box<dyn InferenceEngine> = Box::new(MockBackend::new().with_reference_target());
    let node = Orchestrator::start_with_engine(worker_cfg, engine, EngineKind::Mock)
        .await
        .expect("start node");

    let embedder = Arc::new(DeterministicHashEmbedder::new(HASH_EMBEDDING_DIM));
    let mut store = LocalVectorStore::new(embedder.id(), HASH_EMBEDDING_DIM);
    ingest_document(
        &mut store,
        embedder.as_ref(),
        "a2a_spec.md",
        "Harmony Sovereign supports A2A Agent Cards and asynchronous SSE task artifact streaming.",
        120,
    )
    .await
    .expect("ingest doc");
    let knowledge = Arc::new(KnowledgeState::new(store));

    let state = HttpApiState::new(
        node.network().clone(),
        ClientConfig {
            total_layers: 8,
            ..ClientConfig::default()
        },
        None,
        node.drafter(),
        load_tokenizer(None).expect("tokenizer"),
        Duration::from_secs(2),
        16,
        vec!["swarm-auto".to_string()],
        node.peer_id().clone(),
        Some(8),
        None,
        None,
    )
    .with_knowledge_engine(embedder, Some(knowledge))
    .with_research_answerer(Some(Arc::new(DeterministicAnswerer)));

    let addr = free_addr();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server = spawn_http_api(state, addr, shutdown_rx);
    let base_url = format!("http://{addr}");
    let http = reqwest::Client::new();

    for _ in 0..40 {
        if http
            .get(format!("{base_url}/v1/models"))
            .send()
            .await
            .is_ok()
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let card_resp = http
        .get(format!("{base_url}/.well-known/agent.json"))
        .send()
        .await
        .expect("agent card");
    assert_eq!(card_resp.status().as_u16(), 200);
    let card: Value = card_resp.json().await.expect("card json");
    assert_eq!(card["name"], "Harmony Sovereign Gateway");
    assert_eq!(card["capabilities"]["streaming"], true);
    assert_eq!(card["capabilities"]["stateTransitionHistory"], true);
    let skills: Vec<&str> = card["skills"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|s| s["id"].as_str())
        .collect();
    assert!(skills.contains(&"federated-rag"));
    assert!(skills.contains(&"deep-research"));
    assert!(skills.contains(&"openai-chat-tools"));

    let create_resp = http
        .post(format!("{base_url}/v1/a2a/tasks"))
        .json(&json!({
            "message": {
                "role": "user",
                "parts": [{"type": "text", "text": "How does Harmony Sovereign support A2A tasks?"}]
            },
            "max_iterations": 2
        }))
        .send()
        .await
        .expect("create a2a task");
    assert_eq!(create_resp.status().as_u16(), 202);
    let created: Value = create_resp.json().await.expect("created snapshot");
    let task_id = created["id"].as_str().expect("task id").to_string();

    let sse_resp = http
        .get(format!("{base_url}/v1/a2a/tasks/{task_id}?stream=true"))
        .send()
        .await
        .expect("stream a2a task");
    assert_eq!(sse_resp.status().as_u16(), 200);
    let sse_text = sse_resp.text().await.expect("sse text");
    assert!(sse_text.contains("\"submitted\""), "{sse_text}");
    assert!(sse_text.contains("\"working\""), "{sse_text}");
    assert!(sse_text.contains("\"completed\""), "{sse_text}");
    assert!(sse_text.contains("\"artifact_update\""), "{sse_text}");
    assert!(sse_text.contains("data: [DONE]"), "{sse_text}");

    let get_resp = http
        .get(format!("{base_url}/v1/a2a/tasks/{task_id}"))
        .send()
        .await
        .expect("get a2a task");
    assert_eq!(get_resp.status().as_u16(), 200);
    let snapshot: Value = get_resp.json().await.expect("snapshot");
    assert_eq!(snapshot["status"]["state"], "completed");
    assert_eq!(
        snapshot["state_history"],
        json!(["submitted", "working", "completed"])
    );
    assert!(!snapshot["artifacts"].as_array().unwrap().is_empty());

    let _ = shutdown_tx.send(true);
    let _ = server.await;
    node.shutdown().await;
}

#[tokio::test]
async fn test_gateway_payloads_align_with_ts_and_python_sdk_phase9_schemas() {
    let worker_cfg = Config {
        mode: NodeMode::SwarmNode,
        layers: Some((0, 8)),
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        quic_timeout_ms: 2000,
        probe_environment: false,
        total_layers: Some(8),
        generate_tokens: 0,
        ..Config::default()
    };
    let engine: Box<dyn InferenceEngine> = Box::new(MockBackend::new().with_reference_target());
    let node = Orchestrator::start_with_engine(worker_cfg, engine, EngineKind::Mock)
        .await
        .expect("start node");

    let embedder = Arc::new(DeterministicHashEmbedder::new(HASH_EMBEDDING_DIM));
    let store = LocalVectorStore::new_turboquant(embedder.id(), HASH_EMBEDDING_DIM);
    let knowledge = Arc::new(KnowledgeState::new(store));

    let state = HttpApiState::new(
        node.network().clone(),
        ClientConfig {
            total_layers: 8,
            ..ClientConfig::default()
        },
        None,
        node.drafter(),
        load_tokenizer(None).expect("tokenizer"),
        Duration::from_secs(2),
        16,
        vec!["swarm-auto".to_string()],
        node.peer_id().clone(),
        Some(8),
        None,
        None,
    )
    .with_knowledge_engine(embedder, Some(knowledge))
    .with_research_answerer(Some(Arc::new(DeterministicAnswerer)));

    let addr = free_addr();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server = spawn_http_api(state, addr, shutdown_rx);
    let base_url = format!("http://{addr}");
    let http = reqwest::Client::new();

    for _ in 0..40 {
        if http
            .get(format!("{base_url}/v1/models"))
            .send()
            .await
            .is_ok()
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let doc_up: Value = http
        .post(format!("{base_url}/v1/rag/documents"))
        .json(&json!({"filename": "sdk.md", "content": "SDK parity test content", "tags": ["sdk"]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let doc_id = doc_up["document_id"].as_str().unwrap().to_string();

    let listed: Value = http
        .get(format!("{base_url}/v1/rag/documents?tag=sdk"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        listed["documents"][0]["vectors_ready"].as_bool(),
        Some(true)
    );

    let rag: Value = http
        .post(format!("{base_url}/v1/rag/query"))
        .json(&json!({"query": "SDK parity", "document_ids": [doc_id]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(!rag["chunks"].as_array().unwrap().is_empty());

    let status: Value = http
        .get(format!("{base_url}/v1/swarm/status?format=json"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(status["stages"].is_array());
    assert!(status["cache_hits_total"].is_object());
    assert!(status["available_adapters"].is_array());
    assert_eq!(status["indexed_documents"].as_u64(), Some(1));

    let metrics_text = http
        .get(format!("{base_url}/metrics?format=prom"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(metrics_text.contains("harmony_stage_forward_steps_total"));
    assert!(metrics_text.contains("harmony_rag_indexed_documents"));

    let _ = http
        .delete(format!("{base_url}/v1/rag/documents/{doc_id}"))
        .send()
        .await
        .unwrap();

    let _ = shutdown_tx.send(true);
    let _ = server.await;
    node.shutdown().await;
}

#[tokio::test]
async fn test_readyz_reports_warming_up_then_ready_without_auth_or_sensitive_metadata() {
    use protocol::{ExecutionMode, LoadMetrics, NodeRole, PeerCapability, PeerRegister};

    let gateway = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        quic_timeout_ms: 2000,
        probe_environment: false,
        total_layers: Some(8),
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("start client gateway");

    let tok = load_tokenizer(None).expect("tokenizer");
    let swarm_vocab_fp = tok.vocab_fingerprint();
    let state = HttpApiState::new(
        gateway.network().clone(),
        ClientConfig {
            total_layers: 8,
            ..ClientConfig::default()
        },
        None,
        gateway.drafter(),
        tok,
        Duration::from_secs(2),
        16,
        vec!["swarm-auto".to_string()],
        gateway.peer_id().clone(),
        Some(8),
        Some("strict-readyz-secret".to_string()),
        None,
    )
    .with_credentials_context(Some("cluster-secret-must-not-leak".to_string()), false);

    let addr = free_addr();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server = spawn_http_api(state, addr, shutdown_rx);
    let base_url = format!("http://{addr}");
    let http = reqwest::Client::new();

    for _ in 0..40 {
        if http.get(format!("{base_url}/healthz")).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let unauth_models = http
        .get(format!("{base_url}/v1/models"))
        .send()
        .await
        .expect("unauth models");
    assert_eq!(unauth_models.status().as_u16(), 401);

    let warming = http
        .get(format!("{base_url}/readyz"))
        .send()
        .await
        .expect("warming readyz");
    assert_eq!(warming.status().as_u16(), 503);
    assert_eq!(
        warming.json::<Value>().await.expect("warming json"),
        json!({"status": "warming_up", "ready": false})
    );

    let make_worker = |peer_id: &str, start: u16, end: u16| PeerRegister {
        capability: PeerCapability {
            peer_id: peer_id.to_string(),
            available_ram_mb: 1024,
            available_vram_mb: 0,
            compute_score: 1.0,
            rtt_bucket_ms: 1,
            layer_range: LayerRange { start, end },
            quantization_capable: true,
            uptime_pct: 100.0,
            execution_mode: ExecutionMode::TensorSlice,
            listen_addr: "127.0.0.1:7777".to_string(),
            vocab_fingerprint: swarm_vocab_fp,
            answers_subqueries: false,
            token_input: start == 0,
            total_layers: Some(8),
            advertised_models: vec!["swarm-auto".to_string()],
            specialization: protocol::ComputeSpecialization::default(),
            advertised_adapters: Vec::new(),
            activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
            build_sha: None,
            compiled_backends: Vec::new(),
        },
        role: NodeRole::ComputeWorker,
        load: LoadMetrics::default(),
        knowledge: None,
        admission: None,
        kv_prefix_bloom: Vec::new(),
        kv_block_tokens: 0,
        allocation_request: protocol::AllocationRequest::Auto,
        hardware: None,
        link_rtt_ms: None,
        wire_quant: None,
    };

    gateway
        .network()
        .registry()
        .register("worker-stage-0", make_worker("worker-stage-0", 0, 4))
        .expect("register stage 0");
    let partial = http
        .get(format!("{base_url}/readyz"))
        .send()
        .await
        .expect("partial readyz");
    assert_eq!(partial.status().as_u16(), 503);
    assert_eq!(
        partial.json::<Value>().await.expect("partial json"),
        json!({"status": "warming_up", "ready": false})
    );

    gateway
        .network()
        .registry()
        .register("worker-stage-1", make_worker("worker-stage-1", 4, 8))
        .expect("register stage 1");
    let ready = http
        .get(format!("{base_url}/readyz"))
        .send()
        .await
        .expect("ready readyz");
    assert_eq!(ready.status().as_u16(), 200);
    assert_eq!(
        ready.json::<Value>().await.expect("ready json"),
        json!({"status": "ready", "ready": true})
    );

    let _ = shutdown_tx.send(true);
    let _ = server.await;
    gateway.shutdown().await;
}

#[tokio::test]
async fn test_token_rotate_http_auth_csrf_and_secret_stripping_contract() {
    let temp_dir = std::env::temp_dir().join(format!(
        "harmony-token-rotate-contract-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&temp_dir).unwrap();

    let gateway = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        quic_timeout_ms: 2000,
        probe_environment: false,
        total_layers: Some(8),
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("start gateway");

    let tok = load_tokenizer(None).expect("tokenizer");
    let http = reqwest::Client::new();

    // Part A: !state.has_api_key() must return 403 Forbidden.
    let addr1 = free_addr();
    let s1 = HttpApiState::new(
        gateway.network().clone(),
        ClientConfig {
            total_layers: 8,
            ..ClientConfig::default()
        },
        None,
        gateway.drafter(),
        tok.clone(),
        Duration::from_secs(2),
        16,
        vec!["swarm-auto".to_string()],
        gateway.peer_id().clone(),
        Some(8),
        None,
        None,
    )
    .with_onboarding_options(
        temp_dir.clone(),
        vec!["huggingface".into()],
        addr1.to_string(),
    )
    .with_credentials_context(Some("cluster-secret-never-exposed".into()), false);
    let (tx1, rx1) = watch::channel(false);
    let srv1 = spawn_http_api(s1, addr1, rx1);
    let url1 = format!("http://{addr1}");
    for _ in 0..40 {
        if http.get(format!("{url1}/healthz")).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let resp1 = http
        .post(format!("{url1}/v1/swarm/token/rotate"))
        .header("x-harmony-action", "rotate-token")
        .send()
        .await
        .expect("rotate without api_key");
    assert_eq!(resp1.status().as_u16(), 403);
    let _ = tx1.send(true);
    let _ = srv1.await;

    // Part B: api_key set enforces Bearer auth, CSRF headers, and strips cluster_secret/join_uri.
    let addr2 = free_addr();
    let initial_key = "a".repeat(64);
    let s2 = HttpApiState::new(
        gateway.network().clone(),
        ClientConfig {
            total_layers: 8,
            ..ClientConfig::default()
        },
        None,
        gateway.drafter(),
        tok,
        Duration::from_secs(2),
        16,
        vec!["swarm-auto".to_string()],
        gateway.peer_id().clone(),
        Some(8),
        Some(initial_key.clone()),
        None,
    )
    .with_onboarding_options(
        temp_dir.clone(),
        vec!["huggingface".into()],
        addr2.to_string(),
    )
    .with_credentials_context(Some("cluster-secret-never-exposed".into()), false);
    let (tx2, rx2) = watch::channel(false);
    let srv2 = spawn_http_api(s2, addr2, rx2);
    let url2 = format!("http://{addr2}");
    for _ in 0..40 {
        if http.get(format!("{url2}/healthz")).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    assert_eq!(
        http.post(format!("{url2}/v1/swarm/token/rotate"))
            .header("x-harmony-action", "rotate-token")
            .send()
            .await
            .unwrap()
            .status()
            .as_u16(),
        401
    );
    assert_eq!(
        http.post(format!("{url2}/v1/swarm/token/rotate"))
            .bearer_auth(&initial_key)
            .send()
            .await
            .unwrap()
            .status()
            .as_u16(),
        403
    );
    assert_eq!(
        http.post(format!("{url2}/v1/swarm/token/rotate"))
            .bearer_auth(&initial_key)
            .header("x-harmony-action", "rotate-token")
            .header("origin", "https://attacker.example")
            .send()
            .await
            .unwrap()
            .status()
            .as_u16(),
        403
    );
    assert_eq!(
        http.post(format!("{url2}/v1/swarm/token/rotate"))
            .bearer_auth(&initial_key)
            .header("x-harmony-action", "rotate-token")
            .header("sec-fetch-site", "cross-site")
            .send()
            .await
            .unwrap()
            .status()
            .as_u16(),
        403
    );

    let ok = http
        .post(format!("{url2}/v1/swarm/token/rotate"))
        .bearer_auth(&initial_key)
        .header("x-harmony-action", "rotate-token")
        .header("origin", &url2)
        .header("sec-fetch-site", "same-origin")
        .send()
        .await
        .expect("valid rotate");
    assert_eq!(ok.status().as_u16(), 200);
    let body: Value = ok.json().await.expect("rotate json");
    assert!(body["cluster_secret"].is_null(), "{body}");
    assert!(body["join_uri"].is_null(), "{body}");
    let new_key = body["api_key"].as_str().expect("new api_key").to_string();
    assert_ne!(new_key, initial_key);

    assert_eq!(
        http.get(format!("{url2}/v1/models"))
            .bearer_auth(&initial_key)
            .send()
            .await
            .unwrap()
            .status()
            .as_u16(),
        401
    );
    assert_eq!(
        http.get(format!("{url2}/v1/models"))
            .bearer_auth(&new_key)
            .send()
            .await
            .unwrap()
            .status()
            .as_u16(),
        200
    );

    let _ = tx2.send(true);
    let _ = srv2.await;
    gateway.shutdown().await;
    let _ = std::fs::remove_dir_all(&temp_dir);
}

async fn send_raw_https_request(
    addr: SocketAddr,
    cert_der: rustls::pki_types::CertificateDer<'static>,
    method: &str,
    path: &str,
    bearer: Option<&str>,
) -> (u16, String) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let mut roots = rustls::RootCertStore::empty();
    roots.add(cert_der).expect("add test root cert");
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let client_cfg = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .expect("tls versions")
        .with_root_certificates(roots)
        .with_no_client_auth();
    let connector = tokio_rustls::TlsConnector::from(Arc::new(client_cfg));
    let server_name = rustls::pki_types::ServerName::try_from("localhost").expect("server name");
    let tcp = tokio::net::TcpStream::connect(addr)
        .await
        .expect("connect tcp");
    let mut tls = connector
        .connect(server_name, tcp)
        .await
        .expect("tls handshake");

    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost:{}\r\nConnection: close\r\n",
        addr.port()
    );
    if let Some(tok) = bearer {
        req.push_str(&format!("Authorization: Bearer {tok}\r\n"));
    }
    req.push_str("\r\n");

    tls.write_all(req.as_bytes()).await.expect("write http");
    tls.flush().await.expect("flush http");

    let mut raw = Vec::new();
    tls.read_to_end(&mut raw)
        .await
        .expect("read https response");
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, body) = text
        .split_once("\r\n\r\n")
        .expect("valid HTTP response headers");
    let status_line = head.lines().next().expect("status line");
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .expect("status code")
        .parse()
        .expect("u16 status");
    (status_code, body.to_string())
}
#[tokio::test]
async fn test_gateway_native_https_tls_listener_serves_healthz_models_and_credentials_reveal() {
    let temp_dir = std::env::temp_dir().join(format!(
        "harmony-gateway-https-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&temp_dir).unwrap();

    let generated =
        rcgen::generate_simple_self_signed(vec!["localhost".to_string(), "127.0.0.1".to_string()])
            .expect("generate self-signed gateway cert");
    let cert_der = generated.cert.der().clone();
    let cert_path = temp_dir.join("gateway.crt");
    let key_path = temp_dir.join("gateway.key");
    std::fs::write(&cert_path, generated.cert.pem()).unwrap();
    std::fs::write(&key_path, generated.key_pair.serialize_pem()).unwrap();

    // Mismatched cert without key must fail startup validation immediately.
    let bad_start = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        serve_http: true,
        http_tls_cert: Some(cert_path.clone()),
        http_tls_key: None,
        probe_environment: false,
        ..Config::default()
    })
    .await;
    assert!(
        bad_start.is_err(),
        "mismatched --http-tls-cert without --http-tls-key must fail"
    );

    let https_addr = free_addr();
    let gateway = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        total_layers: Some(8),
        serve_http: true,
        http_listen_addr: https_addr.to_string(),
        http_tls_cert: Some(cert_path),
        http_tls_key: Some(key_path),
        data_dir: Some(temp_dir.clone()),
        probe_environment: true,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("start TLS-enabled gateway");
    assert!(gateway.http_tls_enabled());
    let api_key = gateway
        .api_key()
        .expect("auto-generated api_key")
        .to_string();

    for _ in 0..40 {
        if tokio::net::TcpStream::connect(https_addr).await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let (health_status, health_body) =
        send_raw_https_request(https_addr, cert_der.clone(), "GET", "/healthz", None).await;
    assert_eq!(health_status, 200);
    let health_json: Value = serde_json::from_str(&health_body).expect("healthz json");
    assert_eq!(health_json["status"], "ok");

    let (unauth_status, _) =
        send_raw_https_request(https_addr, cert_der.clone(), "GET", "/v1/models", None).await;
    assert_eq!(unauth_status, 401);

    let (models_status, models_body) = send_raw_https_request(
        https_addr,
        cert_der.clone(),
        "GET",
        "/v1/models",
        Some(&api_key),
    )
    .await;
    assert_eq!(models_status, 200);
    let models_json: Value = serde_json::from_str(&models_body).expect("models json");
    assert_eq!(models_json["object"], "list");

    let (status_code, status_body) = send_raw_https_request(
        https_addr,
        cert_der.clone(),
        "GET",
        "/v1/swarm/status?format=json",
        Some(&api_key),
    )
    .await;
    assert_eq!(status_code, 200);
    let status_json: Value = serde_json::from_str(&status_body).expect("status json");
    assert_eq!(status_json["http_tls_enabled"].as_bool(), Some(true));
    assert!(status_json["credentials"]["gateway_url"]
        .as_str()
        .is_some_and(|u| u.starts_with("https://")));

    let (reveal_status, reveal_body) = send_raw_https_request(
        https_addr,
        cert_der,
        "POST",
        "/v1/swarm/credentials/reveal",
        Some(&api_key),
    )
    .await;
    assert_eq!(reveal_status, 200);
    let reveal_json: Value = serde_json::from_str(&reveal_body).expect("reveal json");
    assert_eq!(reveal_json["api_key"].as_str(), Some(api_key.as_str()));
    assert!(reveal_json["gateway_url"]
        .as_str()
        .is_some_and(|u| u.starts_with("https://")));

    gateway.shutdown().await;
    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[tokio::test]
async fn test_spoofed_xff_does_not_bypass_rate_limit_and_failed_auth_throttles() {
    let gateway = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        probe_environment: false,
        total_layers: Some(8),
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("start gateway");

    let tok = load_tokenizer(None).expect("tokenizer");
    let http = reqwest::Client::new();

    // 1. Spoofed X-Forwarded-For / X-Real-IP cannot bypass real socket-IP rate limits.
    let state1 = HttpApiState::new(
        gateway.network().clone(),
        ClientConfig {
            total_layers: 8,
            ..ClientConfig::default()
        },
        None,
        gateway.drafter(),
        tok.clone(),
        Duration::from_secs(2),
        16,
        vec!["swarm-auto".to_string()],
        gateway.peer_id().clone(),
        Some(8),
        None,
        Some(2),
    );
    let addr1 = free_addr();
    let (tx1, rx1) = watch::channel(false);
    let srv1 = spawn_http_api(state1, addr1, rx1);
    let url1 = format!("http://{addr1}");
    for _ in 0..40 {
        if http.get(format!("{url1}/healthz")).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    for spoof in ["1.1.1.1", "2.2.2.2"] {
        let r = http
            .get(format!("{url1}/v1/models"))
            .header("x-forwarded-for", spoof)
            .header("x-real-ip", spoof)
            .send()
            .await
            .expect("models within rpm");
        assert_eq!(r.status().as_u16(), 200);
    }
    let blocked = http
        .get(format!("{url1}/v1/models"))
        .header("x-forwarded-for", "3.3.3.3")
        .header("x-real-ip", "4.4.4.4")
        .send()
        .await
        .expect("models over rpm");
    assert_eq!(blocked.status().as_u16(), 429);

    let _ = tx1.send(true);
    let _ = srv1.await;

    // 2. With --trusted-proxies, failed auth throttles per forwarded IP (30/min) without starving others.
    let trusted = node_daemon::http_api::parse_trusted_proxies(&["127.0.0.1/32".into()])
        .expect("parse trusted proxies");
    let secret = "contract-secret-token".to_string();
    let state2 = HttpApiState::new(
        gateway.network().clone(),
        ClientConfig {
            total_layers: 8,
            ..ClientConfig::default()
        },
        None,
        gateway.drafter(),
        tok,
        Duration::from_secs(2),
        16,
        vec!["swarm-auto".to_string()],
        gateway.peer_id().clone(),
        Some(8),
        Some(secret.clone()),
        None,
    )
    .with_trusted_proxies(trusted);
    let addr2 = free_addr();
    let (tx2, rx2) = watch::channel(false);
    let srv2 = spawn_http_api(state2, addr2, rx2);
    let url2 = format!("http://{addr2}");
    for _ in 0..40 {
        if http.get(format!("{url2}/healthz")).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    for _ in 0..30 {
        let r = http
            .get(format!("{url2}/v1/models"))
            .header("x-forwarded-for", "198.51.100.20")
            .bearer_auth("wrong-token")
            .send()
            .await
            .expect("failed auth");
        assert_eq!(r.status().as_u16(), 401);
    }
    let locked = http
        .get(format!("{url2}/v1/models"))
        .header("x-forwarded-for", "198.51.100.20")
        .bearer_auth(&secret)
        .send()
        .await
        .expect("locked ip");
    assert_eq!(locked.status().as_u16(), 429);

    let other_ok = http
        .get(format!("{url2}/v1/models"))
        .header("x-forwarded-for", "198.51.100.10")
        .bearer_auth(&secret)
        .send()
        .await
        .expect("other ip unaffected");
    assert_eq!(other_ok.status().as_u16(), 200);

    let _ = tx2.send(true);
    let _ = srv2.await;
    gateway.shutdown().await;
}

#[tokio::test]
async fn test_cors_denies_cross_origin_preflight_unless_allow_origins_opts_in() {
    let gateway = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        probe_environment: false,
        total_layers: Some(8),
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("start gateway");

    let tok = load_tokenizer(None).expect("tokenizer");
    let http = reqwest::Client::new();

    // 1. Default CORS (empty allowlist) denies cross-origin preflight and emits no ACAO header.
    let state1 = HttpApiState::new(
        gateway.network().clone(),
        ClientConfig {
            total_layers: 8,
            ..ClientConfig::default()
        },
        None,
        gateway.drafter(),
        tok.clone(),
        Duration::from_secs(2),
        16,
        vec!["swarm-auto".to_string()],
        gateway.peer_id().clone(),
        Some(8),
        None,
        None,
    );
    let addr1 = free_addr();
    let (tx1, rx1) = watch::channel(false);
    let srv1 = spawn_http_api(state1, addr1, rx1);
    let url1 = format!("http://{addr1}");
    for _ in 0..40 {
        if http.get(format!("{url1}/healthz")).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let denied_preflight = http
        .request(
            reqwest::Method::OPTIONS,
            format!("{url1}/v1/chat/completions"),
        )
        .header("origin", "https://evil.example")
        .header("access-control-request-method", "POST")
        .send()
        .await
        .expect("denied preflight");
    assert_eq!(denied_preflight.status().as_u16(), 403);
    assert!(denied_preflight
        .headers()
        .get("access-control-allow-origin")
        .is_none());

    let simple_cross_origin = http
        .get(format!("{url1}/healthz"))
        .header("origin", "https://evil.example")
        .send()
        .await
        .expect("simple cross-origin");
    assert_eq!(simple_cross_origin.status().as_u16(), 200);
    assert!(simple_cross_origin
        .headers()
        .get("access-control-allow-origin")
        .is_none());

    let _ = tx1.send(true);
    let _ = srv1.await;

    // 2. Explicit --cors-allow-origins permits only the configured origin.
    let cors_origins =
        node_daemon::http_api::parse_cors_origins(&["https://console.example.com".into()])
            .expect("parse cors origins");
    let state2 = HttpApiState::new(
        gateway.network().clone(),
        ClientConfig {
            total_layers: 8,
            ..ClientConfig::default()
        },
        None,
        gateway.drafter(),
        tok,
        Duration::from_secs(2),
        16,
        vec!["swarm-auto".to_string()],
        gateway.peer_id().clone(),
        Some(8),
        None,
        None,
    )
    .with_cors_allow_origins(cors_origins);
    let addr2 = free_addr();
    let (tx2, rx2) = watch::channel(false);
    let srv2 = spawn_http_api(state2, addr2, rx2);
    let url2 = format!("http://{addr2}");
    for _ in 0..40 {
        if http.get(format!("{url2}/healthz")).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let ok_preflight = http
        .request(
            reqwest::Method::OPTIONS,
            format!("{url2}/v1/chat/completions"),
        )
        .header("origin", "https://console.example.com")
        .header("access-control-request-method", "POST")
        .send()
        .await
        .expect("allowed preflight");
    assert_eq!(ok_preflight.status().as_u16(), 204);
    assert_eq!(
        ok_preflight
            .headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("https://console.example.com")
    );

    let bad_preflight = http
        .request(
            reqwest::Method::OPTIONS,
            format!("{url2}/v1/chat/completions"),
        )
        .header("origin", "https://evil.example")
        .header("access-control-request-method", "POST")
        .send()
        .await
        .expect("disallowed preflight");
    assert_eq!(bad_preflight.status().as_u16(), 403);
    assert!(bad_preflight
        .headers()
        .get("access-control-allow-origin")
        .is_none());

    let ok_get = http
        .get(format!("{url2}/healthz"))
        .header("origin", "https://console.example.com")
        .send()
        .await
        .expect("allowed get");
    assert_eq!(ok_get.status().as_u16(), 200);
    assert_eq!(
        ok_get
            .headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("https://console.example.com")
    );

    let _ = tx2.send(true);
    let _ = srv2.await;
    gateway.shutdown().await;
}

#[tokio::test]
async fn test_revoke_peer_http_endpoint_enforces_auth_disconnects_and_persists_denylist() {
    let temp_dir = std::env::temp_dir().join(format!(
        "harmony-revoke-http-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&temp_dir).unwrap();

    let cluster_secret = "revoke-test-cluster-secret-256bit";
    let api_key = "r".repeat(64);
    let http_addr = free_addr();
    let gateway = Orchestrator::start(Config {
        mode: NodeMode::Hybrid,
        layers: Some((0, 8)),
        total_layers: Some(16),
        listen_addr: "127.0.0.1:0".into(),
        serve_http: true,
        http_listen_addr: http_addr.to_string(),
        api_key: Some(api_key.clone().into()),
        cluster_secret: Some(cluster_secret.to_string().into()),
        data_dir: Some(temp_dir.clone()),
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("start gateway");

    let worker_dir = temp_dir.join("worker");
    std::fs::create_dir_all(&worker_dir).unwrap();
    let worker = Orchestrator::start(Config {
        mode: NodeMode::SwarmNode,
        layers: Some((8, 16)),
        total_layers: Some(16),
        listen_addr: "127.0.0.1:0".into(),
        bootstrap_peers: vec![format!(
            "{}@{}",
            gateway.peer_id(),
            gateway.local_addr().unwrap()
        )],
        cluster_secret: Some(cluster_secret.to_string().into()),
        data_dir: Some(worker_dir),
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("start worker");
    let worker_id = worker.peer_id().clone();
    assert!(gateway.network().registry().contains(&worker_id));
    assert!(gateway.network().transport().is_connected(&worker_id));

    let http = reqwest::Client::new();
    let base_url = format!("http://{http_addr}");
    for _ in 0..40 {
        if http.get(format!("{base_url}/healthz")).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let unauth = http
        .post(format!("{base_url}/v1/swarm/peers/{worker_id}/revoke"))
        .send()
        .await
        .expect("unauth revoke");
    assert_eq!(unauth.status().as_u16(), 401);

    let bad_id = http
        .post(format!("{base_url}/v1/swarm/peers/not-a-peer-id/revoke"))
        .bearer_auth(&api_key)
        .send()
        .await
        .expect("bad peer id");
    assert_eq!(bad_id.status().as_u16(), 400);

    let self_revoke = http
        .post(format!(
            "{base_url}/v1/swarm/peers/{}/revoke",
            gateway.peer_id()
        ))
        .bearer_auth(&api_key)
        .send()
        .await
        .expect("self revoke");
    assert_eq!(self_revoke.status().as_u16(), 400);

    let ok = http
        .post(format!("{base_url}/v1/swarm/peers/{worker_id}/revoke"))
        .bearer_auth(&api_key)
        .send()
        .await
        .expect("revoke worker");
    assert_eq!(ok.status().as_u16(), 200);
    let body: Value = ok.json().await.expect("revoke json");
    assert_eq!(body["revoked"].as_bool(), Some(true));
    assert_eq!(body["already_revoked"].as_bool(), Some(false));
    assert_eq!(body["peer_id"].as_str(), Some(worker_id.as_str()));
    assert_eq!(body["revoked_peers_count"].as_u64(), Some(1));

    assert!(!gateway.network().registry().contains(&worker_id));
    assert!(!gateway.network().transport().is_connected(&worker_id));

    let revoked_path = temp_dir.join(control_plane::REVOKED_PEERS_FILENAME);
    assert!(revoked_path.is_file());
    let revoked_text = std::fs::read_to_string(&revoked_path).expect("read revoked-peers.txt");
    assert!(revoked_text.contains(&worker_id));

    let dial = worker
        .network()
        .transport()
        .connect(gateway.local_addr().unwrap(), Some(gateway.peer_id()))
        .await;
    if dial.is_ok() {
        assert!(worker
            .network()
            .transport()
            .request(
                gateway.peer_id(),
                &protocol::Message::Ping(protocol::Ping { nonce: 7 }),
            )
            .await
            .is_err());
    }
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!gateway.network().transport().is_connected(&worker_id));

    worker.shutdown().await;
    gateway.shutdown().await;
    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[tokio::test]
async fn test_air_gapped_gateway_exposes_status_flag_and_blocks_remote_recommend_providers() {
    let temp_dir = std::env::temp_dir().join(format!(
        "harmony-airgap-gw-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&temp_dir).unwrap();

    let http_addr = free_addr();
    let api_key = "g".repeat(64);
    let gateway = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        total_layers: Some(8),
        serve_http: true,
        http_listen_addr: http_addr.to_string(),
        api_key: Some(api_key.clone().into()),
        data_dir: Some(temp_dir.clone()),
        air_gapped: true,
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("start air-gapped gateway");

    let http = reqwest::Client::new();
    let base_url = format!("http://{http_addr}");
    for _ in 0..40 {
        if http.get(format!("{base_url}/healthz")).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let status_resp = http
        .get(format!("{base_url}/v1/swarm/status?format=json"))
        .bearer_auth(&api_key)
        .send()
        .await
        .expect("status");
    assert_eq!(status_resp.status().as_u16(), 200);
    let status: Value = status_resp.json().await.expect("status json");
    assert_eq!(status["air_gapped"].as_bool(), Some(true));

    let rec_resp = http
        .get(format!("{base_url}/v1/swarm/recommend?workload=coding"))
        .bearer_auth(&api_key)
        .send()
        .await
        .expect("recommend");
    assert_eq!(rec_resp.status().as_u16(), 200);
    let rec: Value = rec_resp.json().await.expect("recommend json");
    assert_eq!(
        rec["recommended_models"]
            .as_array()
            .map(Vec::len)
            .unwrap_or(99),
        0
    );

    let unauth_card = http
        .get(format!("{base_url}/.well-known/agent.json"))
        .send()
        .await
        .expect("airgap unauth agent card");
    assert_eq!(unauth_card.status().as_u16(), 401);

    gateway.shutdown().await;
    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[tokio::test]
async fn test_http_body_limits_tiered_and_agent_card_auth_gated() {
    let gateway = Orchestrator::start(Config {
        mode: NodeMode::Hybrid,
        listen_addr: "127.0.0.1:0".into(),
        probe_environment: false,
        total_layers: Some(8),
        ..Config::default()
    })
    .await
    .expect("start gateway");

    let embedder = Arc::new(DeterministicHashEmbedder::new(HASH_EMBEDDING_DIM));
    let store = LocalVectorStore::new_turboquant(embedder.id(), HASH_EMBEDDING_DIM);
    let knowledge = Arc::new(KnowledgeState::new(store));
    let api_key = "tiered-limit-secret-token".to_string();

    let state = HttpApiState::new(
        gateway.network().clone(),
        ClientConfig {
            total_layers: 8,
            ..ClientConfig::default()
        },
        None,
        gateway.drafter(),
        load_tokenizer(None).expect("tokenizer"),
        Duration::from_secs(2),
        16,
        vec!["swarm-auto".to_string()],
        gateway.peer_id().clone(),
        Some(8),
        Some(api_key.clone()),
        None,
    )
    .with_knowledge_engine(embedder, Some(knowledge))
    .with_require_auth_agent_card(true);

    let addr = free_addr();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server = spawn_http_api(state, addr, shutdown_rx);
    let base_url = format!("http://{addr}");
    let http = reqwest::Client::new();

    for _ in 0..40 {
        if http.get(format!("{base_url}/healthz")).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    // 1. /.well-known/agent.json rejects unauthenticated callers when require_auth_agent_card=true
    let unauth_card = http
        .get(format!("{base_url}/.well-known/agent.json"))
        .send()
        .await
        .expect("unauth agent card");
    assert_eq!(unauth_card.status().as_u16(), 401);

    let auth_card = http
        .get(format!("{base_url}/.well-known/agent.json"))
        .bearer_auth(&api_key)
        .send()
        .await
        .expect("auth agent card");
    assert_eq!(auth_card.status().as_u16(), 200);

    // 2. >2 MiB body on /v1/chat/completions and /v1/a2a/tasks returns 413 Payload Too Large
    let big_text = "x".repeat(2_500_000);
    let chat_oversized = http
        .post(format!("{base_url}/v1/chat/completions"))
        .bearer_auth(&api_key)
        .json(&json!({
            "model": "swarm-auto",
            "messages": [{"role": "user", "content": big_text}]
        }))
        .send()
        .await
        .expect("oversized chat");
    assert_eq!(chat_oversized.status().as_u16(), 413);

    let a2a_oversized = http
        .post(format!("{base_url}/v1/a2a/tasks"))
        .bearer_auth(&api_key)
        .json(&json!({
            "query": big_text
        }))
        .send()
        .await
        .expect("oversized a2a");
    assert_eq!(a2a_oversized.status().as_u16(), 413);

    // 3. >2 MiB (2.5 MiB) upload on POST /v1/rag/documents succeeds within the 32 MiB upload tier
    let rag_upload = http
        .post(format!("{base_url}/v1/rag/documents"))
        .bearer_auth(&api_key)
        .json(&json!({
            "filename": "large-doc.txt",
            "content": format!("Sovereign gateway RAG upload marker. {}", "token ".repeat(420_000)),
            "tags": ["limit-test"]
        }))
        .send()
        .await
        .expect("2.5 MiB rag upload");
    assert_eq!(rag_upload.status().as_u16(), 200);

    let _ = shutdown_tx.send(true);
    let _ = server.await;
    gateway.shutdown().await;
}

#[tokio::test]
async fn test_a2a_task_ids_are_128bit_random_hex_and_duplicate_id_returns_409_conflict() {
    let worker_cfg = Config {
        mode: NodeMode::SwarmNode,
        layers: Some((0, 8)),
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        quic_timeout_ms: 2000,
        probe_environment: false,
        total_layers: Some(8),
        generate_tokens: 0,
        ..Config::default()
    };
    let engine: Box<dyn InferenceEngine> = Box::new(MockBackend::new().with_reference_target());
    let node = Orchestrator::start_with_engine(worker_cfg, engine, EngineKind::Mock)
        .await
        .expect("start node");

    let embedder = Arc::new(DeterministicHashEmbedder::new(HASH_EMBEDDING_DIM));
    let store = LocalVectorStore::new(embedder.id(), HASH_EMBEDDING_DIM);
    let knowledge = Arc::new(KnowledgeState::new(store));

    let state = HttpApiState::new(
        node.network().clone(),
        ClientConfig {
            total_layers: 8,
            ..ClientConfig::default()
        },
        None,
        node.drafter(),
        load_tokenizer(None).expect("tokenizer"),
        Duration::from_secs(2),
        16,
        vec!["swarm-auto".to_string()],
        node.peer_id().clone(),
        Some(8),
        None,
        None,
    )
    .with_knowledge_engine(embedder, Some(knowledge))
    .with_research_answerer(Some(Arc::new(DeterministicAnswerer)));

    let addr = free_addr();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server = spawn_http_api(state, addr, shutdown_rx);
    let base_url = format!("http://{addr}");
    let http = reqwest::Client::new();

    for _ in 0..40 {
        if http
            .get(format!("{base_url}/v1/models"))
            .send()
            .await
            .is_ok()
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    // 1. Auto-generated task IDs use 128-bit CSPRNG hex ("a2a-" + 32 lowercase hex chars).
    let r1: Value = http
        .post(format!("{base_url}/v1/a2a/tasks"))
        .json(&json!({ "query": "First task", "max_iterations": 1 }))
        .send()
        .await
        .expect("auto id 1")
        .json()
        .await
        .unwrap();
    let r2: Value = http
        .post(format!("{base_url}/v1/a2a/tasks"))
        .json(&json!({ "query": "Second task", "max_iterations": 1 }))
        .send()
        .await
        .expect("auto id 2")
        .json()
        .await
        .unwrap();
    let id1 = r1["id"].as_str().unwrap();
    let id2 = r2["id"].as_str().unwrap();
    assert!(id1.starts_with("a2a-"));
    assert_eq!(id1.len(), 36);
    assert!(id1[4..]
        .bytes()
        .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
    assert_eq!(id2.len(), 36);
    assert_ne!(id1, id2);

    // 2. Caller-supplied req.id succeeds once, then returns 409 Conflict without overwriting.
    let first_custom = http
        .post(format!("{base_url}/v1/a2a/tasks"))
        .json(&json!({ "id": "caller-task-42", "query": "Original query", "max_iterations": 1 }))
        .send()
        .await
        .expect("first caller id");
    assert_eq!(first_custom.status().as_u16(), 202);

    let duplicate_custom = http
        .post(format!("{base_url}/v1/a2a/tasks"))
        .json(&json!({ "id": "caller-task-42", "query": "Overwrite attempt", "max_iterations": 1 }))
        .send()
        .await
        .expect("duplicate caller id");
    assert_eq!(duplicate_custom.status().as_u16(), 409);

    // 3. Path separators in caller-supplied req.id are rejected with 400 Bad Request.
    let bad_id = http
        .post(format!("{base_url}/v1/a2a/tasks"))
        .json(&json!({ "id": "../escape", "query": "Bad id", "max_iterations": 1 }))
        .send()
        .await
        .expect("invalid caller id");
    assert_eq!(bad_id.status().as_u16(), 400);

    let _ = shutdown_tx.send(true);
    let _ = server.await;
    node.shutdown().await;
}

#[tokio::test]
async fn test_web_ui_and_assets_return_csp_frame_and_referrer_headers_over_http() {
    let worker_cfg = Config {
        mode: NodeMode::SwarmNode,
        layers: Some((0, 8)),
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        quic_timeout_ms: 2000,
        probe_environment: false,
        total_layers: Some(8),
        generate_tokens: 0,
        ..Config::default()
    };
    let engine: Box<dyn InferenceEngine> = Box::new(MockBackend::new().with_reference_target());
    let node = Orchestrator::start_with_engine(worker_cfg, engine, EngineKind::Mock)
        .await
        .expect("start node");

    let state = HttpApiState::new(
        node.network().clone(),
        ClientConfig {
            total_layers: 8,
            ..ClientConfig::default()
        },
        None,
        node.drafter(),
        load_tokenizer(None).expect("tokenizer"),
        Duration::from_secs(2),
        16,
        vec!["swarm-auto".to_string()],
        node.peer_id().clone(),
        Some(8),
        Some("web-ui-secret".to_string()),
        None,
    );

    let addr = free_addr();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server = spawn_http_api(state, addr, shutdown_rx);
    let base_url = format!("http://{addr}");
    let http = reqwest::Client::new();

    for _ in 0..40 {
        if http.get(format!("{base_url}/readyz")).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let expected_csp = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'";

    for path in [
        "/",
        "/dashboard",
        "/assets/chat.js",
        "/assets/shared/theme.css",
    ] {
        let resp = http
            .get(format!("{base_url}{path}"))
            .send()
            .await
            .unwrap_or_else(|e| panic!("GET {path} failed: {e}"));
        assert_eq!(resp.status().as_u16(), 200, "path={path}");
        assert_eq!(
            resp.headers()
                .get(reqwest::header::CONTENT_SECURITY_POLICY)
                .and_then(|v| v.to_str().ok()),
            Some(expected_csp),
            "path={path}"
        );
        assert_eq!(
            resp.headers()
                .get("x-frame-options")
                .and_then(|v| v.to_str().ok()),
            Some("DENY"),
            "path={path}"
        );
        assert_eq!(
            resp.headers()
                .get("referrer-policy")
                .and_then(|v| v.to_str().ok()),
            Some("no-referrer"),
            "path={path}"
        );
        assert_eq!(
            resp.headers()
                .get("x-content-type-options")
                .and_then(|v| v.to_str().ok()),
            Some("nosniff"),
            "path={path}"
        );
    }

    let _ = shutdown_tx.send(true);
    let _ = server.await;
    node.shutdown().await;
}

#[tokio::test]
async fn test_rag_query_http_rejects_oversized_query_text_over_16kb() {
    let worker_cfg = Config {
        mode: NodeMode::SwarmNode,
        layers: Some((0, 8)),
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        quic_timeout_ms: 2000,
        probe_environment: false,
        total_layers: Some(8),
        generate_tokens: 0,
        ..Config::default()
    };
    let engine: Box<dyn InferenceEngine> = Box::new(MockBackend::new().with_reference_target());
    let node = Orchestrator::start_with_engine(worker_cfg, engine, EngineKind::Mock)
        .await
        .expect("start node");

    let embedder = Arc::new(DeterministicHashEmbedder::new(HASH_EMBEDDING_DIM));
    let store = LocalVectorStore::new(embedder.id(), HASH_EMBEDDING_DIM);
    let knowledge = Arc::new(KnowledgeState::new(store));

    let state = HttpApiState::new(
        node.network().clone(),
        ClientConfig {
            total_layers: 8,
            ..ClientConfig::default()
        },
        None,
        node.drafter(),
        load_tokenizer(None).expect("tokenizer"),
        Duration::from_secs(2),
        16,
        vec!["swarm-auto".to_string()],
        node.peer_id().clone(),
        Some(8),
        None,
        None,
    )
    .with_knowledge_engine(embedder, Some(knowledge));

    let addr = free_addr();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server = spawn_http_api(state, addr, shutdown_rx);
    let base_url = format!("http://{addr}");
    let http = reqwest::Client::new();

    for _ in 0..40 {
        if http.get(format!("{base_url}/healthz")).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let resp = http
        .post(format!("{base_url}/v1/rag/query"))
        .json(&json!({
            "query": "x".repeat(knowledge_plane::MAX_RAG_QUERY_TEXT_BYTES + 1),
            "top_k": 3
        }))
        .send()
        .await
        .expect("oversized rag query");
    assert_eq!(resp.status().as_u16(), 400);

    let _ = shutdown_tx.send(true);
    let _ = server.await;
    node.shutdown().await;
}
