//! End-to-end integration test for Phase 4:
//! - Hot-swappable LoRA adapter discovery, QUIC manifest/chunk streaming, and BLAKE3 verification
//! - Asymmetric Prefill / Decode (P/D) disaggregation with TurboQuant `KvSessionSnapshot` handoff

use compute_plane::{CandleConfig, CandleSliceBackend};
use node_daemon::cli::NodeRoleArg;
use node_daemon::http_api::{spawn_http_api, HttpApiState};
use node_daemon::orchestrator::EngineKind;
use node_daemon::{Config, NodeMode, Orchestrator};
use protocol::{ComputeSpecialization, KvQuantMode};
use serde_json::{json, Value};
use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tokio::sync::watch;

fn free_addr() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let addr = listener.local_addr().expect("addr");
    drop(listener);
    addr
}

fn pinned(node: &Orchestrator) -> String {
    format!("{}@{}", node.peer_id(), node.local_addr().expect("addr"))
}

fn build_safetensors(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for &(name, shape, values) in tensors {
        let start = data.len();
        for &v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        header.insert(
            name.to_string(),
            json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&data);
    out
}

fn create_temp_lora_dir(adapter_id: &str, hidden_size: usize, layers: u16) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "harmony-lora-test-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let adapter_dir = root.join(adapter_id);
    std::fs::create_dir_all(&adapter_dir).expect("create lora adapter dir");

    let rank = 2usize;
    let a_vals: Vec<f32> = vec![0.02f32; rank * hidden_size];
    let b_vals: Vec<f32> = vec![0.03f32; hidden_size * rank];
    let mut names = Vec::new();
    for i in 0..layers {
        names.push((
            format!("base_model.model.model.layers.{i}.self_attn.q_proj.lora_A.weight"),
            vec![rank, hidden_size],
            a_vals.clone(),
        ));
        names.push((
            format!("base_model.model.model.layers.{i}.self_attn.q_proj.lora_B.weight"),
            vec![hidden_size, rank],
            b_vals.clone(),
        ));
    }
    let refs: Vec<(&str, &[usize], &[f32])> = names
        .iter()
        .map(|(n, s, v)| (n.as_str(), s.as_slice(), v.as_slice()))
        .collect();
    let st_bytes = build_safetensors(&refs);
    std::fs::write(adapter_dir.join("adapter_model.safetensors"), &st_bytes)
        .expect("write adapter_model.safetensors");
    std::fs::write(
        adapter_dir.join("adapter_config.json"),
        serde_json::to_vec(&json!({
            "r": rank,
            "lora_alpha": 4.0,
            "base_model_name_or_path": "swarm-auto",
            "use_dora": false
        }))
        .unwrap(),
    )
    .expect("write adapter_config.json");
    root
}

#[tokio::test]
async fn test_hot_swap_lora_quic_streaming_and_pd_kv_handoff_end_to_end() {
    let mut cfg = CandleConfig::tiny();
    cfg.n_layers = 4;
    cfg.hidden_size = 64;
    cfg.intermediate_size = 128;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 16;

    let lora_dir = create_temp_lora_dir("sql-lora", cfg.hidden_size, cfg.n_layers);

    // 1. PrefillHeavy worker advertising `sql-lora`
    let prefill_worker = Orchestrator::start_with_engine(
        Config {
            mode: NodeMode::SwarmNode,
            layers: Some((0, 4)),
            listen_addr: "127.0.0.1:0".into(),
            total_layers: Some(4),
            kv_quant: KvQuantMode::TurboQuant,
            node_role: NodeRoleArg::Prefill,
            lora_dir: Some(lora_dir.clone()),
            lora_cache_mb: 64,
            probe_environment: false,
            generate_tokens: 0,
            // Prefill and Decode intentionally serve the same `0..4` stage (PD
            // disaggregation); overlapping manual `--layers` is an explicit opt-in.
            allow_layer_overlap: true,
            ..Config::default()
        },
        Box::new(
            CandleSliceBackend::from_tiny_config(cfg.clone(), 42)
                .unwrap()
                .with_kv_quant_mode(KvQuantMode::TurboQuant),
        ),
        EngineKind::Candle,
    )
    .await
    .expect("start PrefillHeavy worker");

    // 2. DecodeHeavy worker initially WITHOUT `sql-lora`
    let decode_worker = Orchestrator::start_with_engine(
        Config {
            mode: NodeMode::SwarmNode,
            layers: Some((0, 4)),
            listen_addr: "127.0.0.1:0".into(),
            bootstrap_peers: vec![pinned(&prefill_worker)],
            total_layers: Some(4),
            kv_quant: KvQuantMode::TurboQuant,
            node_role: NodeRoleArg::Decode,
            lora_dir: None,
            lora_cache_mb: 64,
            probe_environment: false,
            generate_tokens: 0,
            // Intentional PD replica of the `0..4` stage served by `prefill_worker`.
            allow_layer_overlap: true,
            ..Config::default()
        },
        Box::new(
            CandleSliceBackend::from_tiny_config(cfg.clone(), 42)
                .unwrap()
                .with_kv_quant_mode(KvQuantMode::TurboQuant),
        ),
        EngineKind::Candle,
    )
    .await
    .expect("start DecodeHeavy worker");

    assert!(
        !decode_worker.has_lora_adapter("sql-lora").await,
        "DecodeHeavy must start without sql-lora loaded"
    );

    // 3. Gateway client with `prefill_disagg_threshold = 128`
    let gateway = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        bootstrap_peers: vec![pinned(&prefill_worker), pinned(&decode_worker)],
        total_layers: Some(4),
        kv_quant: KvQuantMode::TurboQuant,
        prefill_disagg_threshold: 128,
        probe_environment: false,
        generate_tokens: 6,
        // The gateway must register both the Prefill and Decode replicas of the
        // `0..4` stage, so it opts in to overlapping manual slices as well.
        allow_layer_overlap: true,
        ..Config::default()
    })
    .await
    .expect("start gateway");

    assert!(
        gateway
            .network()
            .wait_for_discovery(Duration::from_secs(5))
            .await
    );
    let peers = gateway.network().registry().registered();
    assert!(
        peers.iter().any(|p| p.peer_id == *prefill_worker.peer_id()
            && p.specialization == ComputeSpecialization::PrefillHeavy
            && p.advertised_adapters
                .iter()
                .any(|a| a.adapter_id == "sql-lora")),
        "gateway must observe PrefillHeavy advertising sql-lora"
    );
    assert!(
        peers.iter().any(|p| p.peer_id == *decode_worker.peer_id()
            && p.specialization == ComputeSpecialization::DecodeHeavy
            && p.advertised_adapters.is_empty()),
        "gateway must observe DecodeHeavy without sql-lora"
    );

    let http_addr = free_addr();
    let (tx, rx) = watch::channel(false);
    let state = HttpApiState::new(
        gateway.network().clone(),
        gateway.client_config(),
        None,
        gateway.drafter(),
        gateway.tokenizer(),
        Duration::from_secs(5),
        6,
        vec!["swarm-auto".to_string()],
        gateway.peer_id().clone(),
        Some(4),
        None,
        None,
    );
    let http_task = spawn_http_api(state, http_addr, rx);
    tokio::time::sleep(Duration::from_millis(50)).await;

    // 300-token prompt (> prefill_disagg_threshold 128) targeting `swarm-auto:sql-lora`.
    let long_prompt = "SELECT col FROM table WHERE id = 1; ".repeat(12);
    assert!(
        gateway.tokenizer().encode(&long_prompt).unwrap().len() >= 250,
        "expected >= 250 tokens for disaggregated prefill trigger"
    );

    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{http_addr}/v1/chat/completions"))
        .json(&json!({
            "model": "swarm-auto:sql-lora",
            "messages": [{"role": "user", "content": long_prompt}],
            "max_tokens": 6,
            "stream": false
        }))
        .send()
        .await
        .expect("POST /v1/chat/completions");
    let status = resp.status();
    let body: Value = resp.json().await.expect("parse json");
    assert_eq!(status, 200, "unexpected error body: {body}");
    assert_eq!(body["model"], "swarm-auto:sql-lora");
    assert!(
        body["usage"]["completion_tokens"].as_u64().unwrap_or(0) >= 1,
        "expected generated tokens: {body}"
    );

    // DecodeHeavy must have streamed + BLAKE3-verified `sql-lora` over QUIC on demand!
    assert!(
        decode_worker.has_lora_adapter("sql-lora").await,
        "DecodeHeavy must fetch and BLAKE3-verify sql-lora over QUIC"
    );

    // PrefillHeavy executed prefill; DecodeHeavy received the migrated KV session and ran decode!
    let prefill_tokens = prefill_worker
        .handler_stats()
        .tokens_processed
        .load(Ordering::Relaxed);
    let decode_forwards = decode_worker
        .handler_stats()
        .forwards
        .load(Ordering::Relaxed);
    let decode_tokens = decode_worker
        .handler_stats()
        .tokens_processed
        .load(Ordering::Relaxed);
    assert!(
        prefill_tokens >= 250,
        "PrefillHeavy should process the 250+ prefill tokens, got {prefill_tokens}"
    );
    assert!(
        decode_forwards >= 1,
        "DecodeHeavy should execute decode rounds after KV handoff"
    );
    assert!(
        decode_tokens < prefill_tokens,
        "DecodeHeavy should only process decode tokens ({decode_tokens}), not the full prefill ({prefill_tokens})"
    );
    assert_eq!(
        decode_worker.active_sessions().await,
        1,
        "DecodeHeavy must hold the migrated KV session"
    );
    assert_eq!(
        prefill_worker.active_sessions().await,
        0,
        "PrefillHeavy should evict its prefill KV session after handoff"
    );

    let _ = tx.send(true);
    let _ = http_task.await;
    gateway.shutdown().await;
    decode_worker.shutdown().await;
    prefill_worker.shutdown().await;
    let _ = std::fs::remove_dir_all(&lora_dir);
}
