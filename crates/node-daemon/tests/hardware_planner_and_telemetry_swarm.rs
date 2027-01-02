//! End-to-end multi-node QUIC + HTTP SSE integration tests for T-10:
//! 1. 2-GPU co-located hot path (`[0, 12)` + `[12, 28)`) with CPU standby exclusion & failover
//! 2. 3-laptop low-memory multi-node split & `AllowCpuHotPath` override
//! 3. ASWT INT8 chained negotiation, `fp16` fallback on legacy peers, `X-Harmony-Cache` headers,
//!    and SSE stage compute vs. network telemetry contracts

use compute_plane::{load_tokenizer, CandleConfig, CandleSliceBackend, MockBackend};
use node_daemon::client::{ClientConfig, GenerationTarget};
use node_daemon::http_api::{spawn_http_api, HttpApiState};
use node_daemon::orchestrator::EngineKind;
use node_daemon::{Config, NodeMode, Orchestrator};
use protocol::{LayerRange, SpilloverPolicy, WireQuantMode};
use serde_json::{json, Value};
use std::net::{SocketAddr, TcpListener};
use std::time::Duration;
use tokio::sync::watch;

const QWEN_TOTAL_LAYERS: u16 = 28;
const SEED: u64 = 19;

fn free_addr() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral socket");
    let addr = listener.local_addr().expect("local addr");
    drop(listener);
    addr
}

fn pinned(node: &Orchestrator) -> String {
    format!("{}@{}", node.peer_id(), node.local_addr().expect("addr"))
}

fn base_node_cfg(mode: NodeMode, layers: Option<(u16, u16)>, total_layers: u16) -> Config {
    Config {
        mode,
        layers,
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        quic_timeout_ms: 3000,
        probe_environment: false,
        // 16 MB per layer: 1 GiB covers every simulated slice while keeping the
        // host-wide RAM-pledge ledger affordable for several concurrent swarms.
        contribute_ram_gb: Some(1.0),
        contribute_vram_gb: Some(0.0),
        layer_mem_mb: 16,
        total_layers: Some(total_layers),
        max_slice_layers: total_layers,
        max_slice_layers_explicit: false,
        generate_tokens: 0,
        audit_rate: 0.0,
        ..Config::default()
    }
}

async fn wait_for_http(base_url: &str) {
    let client = reqwest::Client::new();
    for _ in 0..100 {
        if let Ok(resp) = client.get(format!("{base_url}/healthz")).send().await {
            if resp.status().is_success() {
                return;
            }
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("HTTP API did not become ready at {base_url}");
}

fn parse_sse_events(body: &str) -> Vec<Value> {
    let mut out = Vec::new();
    for line in body.lines() {
        let trimmed = line.trim();
        if let Some(data) = trimmed.strip_prefix("data: ") {
            if data == "[DONE]" {
                continue;
            }
            if let Ok(val) = serde_json::from_str::<Value>(data) {
                out.push(val);
            }
        }
    }
    out
}

fn build_http_state(
    gateway: &Orchestrator,
    total_layers: u16,
    wire_quant_mode: WireQuantMode,
    spillover_policy: SpilloverPolicy,
    max_tokens: u32,
) -> HttpApiState {
    HttpApiState::new(
        gateway.network().clone(),
        ClientConfig {
            total_layers,
            fused_verify: false,
            wire_quant_mode,
            wire_quant_explicit: true,
            spillover_policy,
            ..ClientConfig::default()
        },
        None,
        gateway.drafter(),
        load_tokenizer(None).expect("tokenizer"),
        Duration::from_secs(5),
        max_tokens,
        vec!["Qwen/Qwen2.5-Coder-1.5B-Instruct".to_string()],
        gateway.peer_id().clone(),
        Some(total_layers),
        None,
        None,
    )
}

#[tokio::test]
async fn scenario_1_two_gpu_hot_path_excludes_cpu_standby_and_promotes_on_gpu_failure() {
    let mut cpu_cfg = base_node_cfg(NodeMode::SwarmNode, Some((0, 12)), QWEN_TOTAL_LAYERS);
    cpu_cfg.ping_interval_ms = 60_000;
    cpu_cfg.contribute_vram_gb = Some(0.0);
    cpu_cfg.contribute_ram_gb = Some(1.0);
    // `gpu0` takes over the same `0..12` stage from this CPU standby worker;
    // overlapping manual `--layers` is an explicit `--allow-layer-overlap` opt-in.
    cpu_cfg.allow_layer_overlap = true;
    let cpu_worker = Orchestrator::start_with_engine(
        cpu_cfg,
        Box::new(MockBackend::new().with_reference_target()),
        EngineKind::Mock,
    )
    .await
    .expect("start cpu standby worker");

    let mut gpu0_cfg = base_node_cfg(NodeMode::SwarmNode, Some((0, 12)), QWEN_TOTAL_LAYERS);
    gpu0_cfg.ping_interval_ms = 60_000;
    gpu0_cfg.contribute_vram_gb = Some(6.0);
    gpu0_cfg.bootstrap_peers = vec![pinned(&cpu_worker)];
    // Hot-path GPU replica of the CPU standby worker's `0..12` stage.
    gpu0_cfg.allow_layer_overlap = true;
    let gpu0 = Orchestrator::start_with_engine(
        gpu0_cfg,
        Box::new(MockBackend::new().with_reference_target()),
        EngineKind::Mock,
    )
    .await
    .expect("start gpu0");

    let mut gpu1_cfg = base_node_cfg(NodeMode::SwarmNode, Some((12, 28)), QWEN_TOTAL_LAYERS);
    gpu1_cfg.ping_interval_ms = 60_000;
    gpu1_cfg.contribute_vram_gb = Some(8.0);
    gpu1_cfg.bootstrap_peers = vec![pinned(&cpu_worker), pinned(&gpu0)];
    let gpu1 = Orchestrator::start_with_engine(
        gpu1_cfg,
        Box::new(MockBackend::new().with_reference_target()),
        EngineKind::Mock,
    )
    .await
    .expect("start gpu1");

    let mut gw_cfg = base_node_cfg(NodeMode::Client, None, QWEN_TOTAL_LAYERS);
    gw_cfg.ping_interval_ms = 60_000;
    gw_cfg.wire_quant_mode = WireQuantMode::Int8;
    gw_cfg.wire_quant_explicit = true;
    gw_cfg.spillover_policy = SpilloverPolicy::GpuPreferred;
    gw_cfg.bootstrap_peers = vec![pinned(&cpu_worker), pinned(&gpu0), pinned(&gpu1)];
    // The gateway must observe both the CPU standby and the GPU hot-path replica of
    // the `0..12` stage, so it accepts overlapping manual slices too.
    gw_cfg.allow_layer_overlap = true;
    let gateway = Orchestrator::start(gw_cfg).await.expect("start gateway");

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let peers = gateway.network().registry().healthy_infos();
        if peers.len() >= 3 {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for 3 healthy peers, got {}",
            peers.len()
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    // With probe_environment=false on test hosts without CUDA, set simulated GTX 1660 (6 GB)
    // and GTX 1070 (8 GB) VRAM capabilities on the gateway registry.
    let reg = gateway.network().registry();
    for peer in reg.healthy_infos() {
        let mut cap = peer.capability.clone();
        if cap.peer_id == *gpu0.peer_id() {
            cap.available_vram_mb = 6144;
        } else if cap.peer_id == *gpu1.peer_id() {
            cap.available_vram_mb = 8192;
        } else {
            continue;
        }
        let _ = reg.register(
            &cap.peer_id.clone(),
            protocol::PeerRegister {
                capability: cap,
                role: peer.role,
                load: peer.load.clone(),
                knowledge: None,
                admission: None,
                kv_prefix_bloom: Vec::new(),
                kv_block_tokens: 0,
                hardware: None,
                allocation_request: protocol::AllocationRequest::default(),
                link_rtt_ms: None,
                wire_quant: None,
            },
        );
    }

    let state = build_http_state(
        &gateway,
        QWEN_TOTAL_LAYERS,
        WireQuantMode::Int8,
        SpilloverPolicy::GpuPreferred,
        4,
    );
    let listen_addr = free_addr();
    let base_url = format!("http://{listen_addr}");
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let http_task = spawn_http_api(state, listen_addr, shutdown_rx);
    wait_for_http(&base_url).await;

    let http = reqwest::Client::new();
    let resp = http
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&json!({
            "model": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
            "stream": true
        }))
        .send()
        .await
        .expect("POST /v1/chat/completions");
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("x-harmony-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let body = resp.text().await.expect("sse body");
    let events = parse_sse_events(&body);
    let final_evt = events.last().expect("final sse chunk");
    let tel = &final_evt["swarm_telemetry"];
    assert_eq!(tel["stage_hops"].as_u64(), Some(2));
    assert_eq!(tel["cross_host_hops"].as_u64(), Some(0));
    assert_eq!(tel["wire_quant"].as_str(), Some("aswt-int8"));

    let cpu_id = cpu_worker.peer_id();
    assert_eq!(
        gateway.network().registry().forward_steps(cpu_id),
        0,
        "CPU standby worker should have 0 forward steps when GPUs cover [0, 28)"
    );
    assert!(
        gateway
            .network()
            .registry()
            .healthy_infos()
            .iter()
            .any(|p| p.capability.peer_id == *cpu_id),
        "CPU standby worker should remain registered and healthy"
    );

    let gpu0_id = gpu0.peer_id().clone();
    gpu0.shutdown().await;
    let fail_deadline = tokio::time::Instant::now() + Duration::from_secs(6);
    loop {
        let healthy = gateway.network().registry().healthy_infos();
        if !healthy.iter().any(|p| p.capability.peer_id == gpu0_id) {
            break;
        }
        if tokio::time::Instant::now() >= fail_deadline {
            gateway.network().registry().remove(&gpu0_id);
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    let resp2 = http
        .post(format!("{base_url}/v1/chat/completions"))
        .header("x-harmony-cache-bypass", "1")
        .json(&json!({
            "model": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "messages": [{"role": "user", "content": "failover test"}],
            "max_tokens": 4,
            "stream": true
        }))
        .send()
        .await
        .expect("POST failover request");
    assert_eq!(resp2.status(), reqwest::StatusCode::OK);
    let body2 = resp2.text().await.expect("failover sse body");
    let events2 = parse_sse_events(&body2);
    assert!(!events2.is_empty(), "failover should stream tokens");
    assert!(
        gateway.network().registry().forward_steps(cpu_id) > 0,
        "CPU standby worker should be promoted after GPU-0 failure"
    );

    let _ = shutdown_tx.send(true);
    let _ = http_task.await;
    gateway.shutdown().await;
    gpu1.shutdown().await;
    cpu_worker.shutdown().await;
}

#[tokio::test]
async fn scenario_2_three_low_memory_laptops_split_and_allow_cpu_override() {
    let mut l0_cfg = base_node_cfg(NodeMode::SwarmNode, None, QWEN_TOTAL_LAYERS);
    l0_cfg.auto_assign_layers = true;
    l0_cfg.contribute_ram_gb = Some(0.19);
    l0_cfg.contribute_vram_gb = Some(0.0);
    // FP16 KV: 0.19 GB of weights holds 12 layers of 16 MB without relying on
    // the TurboQuant KV-capacity multiplier, so three laptops split 28 layers.
    l0_cfg.kv_quant = protocol::KvQuantMode::Fp16;
    let l0 = Orchestrator::start_with_engine(
        l0_cfg,
        Box::new(MockBackend::new().with_reference_target()),
        EngineKind::Mock,
    )
    .await
    .expect("start laptop 0");

    let mut l1_cfg = base_node_cfg(NodeMode::SwarmNode, None, QWEN_TOTAL_LAYERS);
    l1_cfg.auto_assign_layers = true;
    l1_cfg.contribute_ram_gb = Some(0.19);
    l1_cfg.contribute_vram_gb = Some(0.0);
    // FP16 KV: 0.19 GB of weights holds 12 layers of 16 MB without relying on
    // the TurboQuant KV-capacity multiplier, so three laptops split 28 layers.
    l1_cfg.kv_quant = protocol::KvQuantMode::Fp16;
    l1_cfg.bootstrap_peers = vec![pinned(&l0)];
    let l1 = Orchestrator::start_with_engine(
        l1_cfg,
        Box::new(MockBackend::new().with_reference_target()),
        EngineKind::Mock,
    )
    .await
    .expect("start laptop 1");

    let mut l2_cfg = base_node_cfg(NodeMode::SwarmNode, None, QWEN_TOTAL_LAYERS);
    l2_cfg.auto_assign_layers = true;
    l2_cfg.contribute_ram_gb = Some(0.19);
    l2_cfg.contribute_vram_gb = Some(0.0);
    // FP16 KV: 0.19 GB of weights holds 12 layers of 16 MB without relying on
    // the TurboQuant KV-capacity multiplier, so three laptops split 28 layers.
    l2_cfg.kv_quant = protocol::KvQuantMode::Fp16;
    l2_cfg.bootstrap_peers = vec![pinned(&l0), pinned(&l1)];
    let l2 = Orchestrator::start_with_engine(
        l2_cfg,
        Box::new(MockBackend::new().with_reference_target()),
        EngineKind::Mock,
    )
    .await
    .expect("start laptop 2");

    let mut gw_cfg = base_node_cfg(NodeMode::Client, None, QWEN_TOTAL_LAYERS);
    gw_cfg.bootstrap_peers = vec![pinned(&l0), pinned(&l1), pinned(&l2)];
    let gateway = Orchestrator::start(gw_cfg).await.expect("start gateway");

    let cli = gateway.client();
    let GenerationTarget::Pipeline(route) = cli
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("3-laptop pipeline target")
    else {
        panic!("expected pipeline target across 3 laptops");
    };
    assert_eq!(route.len(), 3, "expected 3 contiguous laptop stages");
    assert_eq!(route[0].layer_range.start, 0);
    assert_eq!(route[0].layer_range.end, route[1].layer_range.start);
    assert_eq!(route[1].layer_range.end, route[2].layer_range.start);
    assert_eq!(route[2].layer_range.end, QWEN_TOTAL_LAYERS);

    let state = build_http_state(
        &gateway,
        QWEN_TOTAL_LAYERS,
        WireQuantMode::Int8,
        SpilloverPolicy::GpuPreferred,
        4,
    );
    let listen_addr = free_addr();
    let base_url = format!("http://{listen_addr}");
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let http_task = spawn_http_api(state, listen_addr, shutdown_rx);
    wait_for_http(&base_url).await;

    let resp = reqwest::Client::new()
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&json!({
            "model": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "messages": [{"role": "user", "content": "three laptops"}],
            "max_tokens": 4,
            "stream": true
        }))
        .send()
        .await
        .expect("POST 3-laptop chat");
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    let body = resp.text().await.expect("3-laptop sse");
    let events = parse_sse_events(&body);
    let final_evt = events.last().expect("final chunk");
    assert_eq!(final_evt["swarm_telemetry"]["stage_hops"].as_u64(), Some(3));

    let allow_cpu_cli = gateway.client_with(|c| {
        c.spillover_policy = SpilloverPolicy::AllowCpuHotPath;
    });
    let GenerationTarget::Pipeline(override_route) = allow_cpu_cli
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("AllowCpuHotPath route")
    else {
        panic!("expected pipeline under AllowCpuHotPath");
    };
    assert_eq!(override_route.len(), 3);

    let _ = shutdown_tx.send(true);
    let _ = http_task.await;
    gateway.shutdown().await;
    l2.shutdown().await;
    l1.shutdown().await;
    l0.shutdown().await;
}

#[tokio::test]
async fn scenario_3_aswt_int8_cache_telemetry_and_legacy_fp16_fallback_metrics() {
    let mut candle_cfg = CandleConfig::tiny();
    candle_cfg.n_layers = 8;
    let total_layers = candle_cfg.n_layers;

    let mut w0_cfg = base_node_cfg(NodeMode::SwarmNode, Some((0, 4)), total_layers);
    w0_cfg.contribute_vram_gb = Some(6.0);
    w0_cfg.ping_interval_ms = 60_000;
    let w0 = Orchestrator::start_with_engine(
        w0_cfg,
        Box::new(CandleSliceBackend::from_tiny_config(candle_cfg.clone(), SEED).expect("w0")),
        EngineKind::Candle,
    )
    .await
    .expect("start w0");

    let mut w1_cfg = base_node_cfg(NodeMode::SwarmNode, Some((4, 8)), total_layers);
    w1_cfg.contribute_vram_gb = Some(8.0);
    w1_cfg.ping_interval_ms = 60_000;
    w1_cfg.bootstrap_peers = vec![pinned(&w0)];
    let w1 = Orchestrator::start_with_engine(
        w1_cfg,
        Box::new(CandleSliceBackend::from_tiny_config(candle_cfg.clone(), SEED).expect("w1")),
        EngineKind::Candle,
    )
    .await
    .expect("start w1");

    let mut gw_cfg = base_node_cfg(NodeMode::Client, None, total_layers);
    gw_cfg.wire_quant_mode = WireQuantMode::Int8;
    gw_cfg.wire_quant_explicit = true;
    gw_cfg.ping_interval_ms = 60_000;
    gw_cfg.bootstrap_peers = vec![pinned(&w0), pinned(&w1)];
    let gateway = Orchestrator::start(gw_cfg).await.expect("start gateway");

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        if gateway.network().registry().healthy_infos().len() >= 2 {
            break;
        }
        assert!(tokio::time::Instant::now() < deadline, "peers not ready");
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let state = build_http_state(
        &gateway,
        total_layers,
        WireQuantMode::Int8,
        SpilloverPolicy::GpuPreferred,
        4,
    );
    let listen_addr = free_addr();
    let base_url = format!("http://{listen_addr}");
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let http_task = spawn_http_api(state, listen_addr, shutdown_rx);
    wait_for_http(&base_url).await;

    let http = reqwest::Client::new();
    let payload = json!({
        "model": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "messages": [{"role": "user", "content": "aswt int8 contract"}],
        "max_tokens": 4,
        "stream": true,
        "temperature": 0.2
    });

    let r1 = http
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&payload)
        .send()
        .await
        .expect("run 1");
    assert_eq!(r1.status(), reqwest::StatusCode::OK);
    assert_eq!(
        r1.headers()
            .get("x-harmony-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let b1 = r1.text().await.expect("b1");
    let e1 = parse_sse_events(&b1);
    let f1 = e1.last().expect("final 1");
    assert_eq!(f1["usage"]["completion_tokens"].as_u64(), Some(4));
    assert_eq!(
        f1["swarm_telemetry"]["wire_quant"].as_str(),
        Some("aswt-int8")
    );
    assert!(
        f1["swarm_telemetry"]["compute_latency_ms"]
            .as_f64()
            .unwrap_or(0.0)
            > 0.0
    );
    assert!(
        f1["swarm_telemetry"]["network_latency_ms"]
            .as_f64()
            .unwrap_or(-1.0)
            >= 0.0
    );

    let r2 = http
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&payload)
        .send()
        .await
        .expect("run 2");
    assert_eq!(r2.status(), reqwest::StatusCode::OK);
    assert_eq!(
        r2.headers()
            .get("x-harmony-cache")
            .and_then(|v| v.to_str().ok()),
        Some("HIT")
    );
    let _ = r2.text().await.expect("b2");

    let r3 = http
        .post(format!("{base_url}/v1/chat/completions"))
        .header("x-harmony-cache-bypass", "1")
        .json(&payload)
        .send()
        .await
        .expect("run 3");
    assert_eq!(r3.status(), reqwest::StatusCode::OK);
    assert_eq!(
        r3.headers()
            .get("x-harmony-cache")
            .and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    let _ = r3.text().await.expect("b3");

    for reg in [
        gateway.network().registry().clone(),
        w0.network().registry().clone(),
    ] {
        for peer in reg.healthy_infos() {
            let mut cap = peer.capability.clone();
            cap.activation_wire_version = 0;
            cap.quantization_capable = false;
            let mut reg_msg = protocol::PeerRegister {
                capability: cap,
                role: peer.role,
                load: peer.load.clone(),
                knowledge: None,
                admission: None,
                kv_prefix_bloom: Vec::new(),
                kv_block_tokens: 0,
                hardware: None,
                allocation_request: protocol::AllocationRequest::default(),
                link_rtt_ms: None,
                wire_quant: None,
            };
            reg_msg.capability.layer_range = LayerRange {
                start: peer.capability.layer_range.start,
                end: peer.capability.layer_range.end,
            };
            let _ = reg.register(&peer.capability.peer_id, reg_msg);
        }
    }

    let r4 = http
        .post(format!("{base_url}/v1/chat/completions"))
        .header("x-harmony-cache-bypass", "1")
        .json(&json!({
            "model": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "messages": [{"role": "user", "content": "legacy fallback"}],
            "max_tokens": 2,
            "stream": true
        }))
        .send()
        .await
        .expect("run 4 legacy fallback");
    assert_eq!(r4.status(), reqwest::StatusCode::OK);
    let _ = r4.text().await.expect("b4");

    let metrics = http
        .get(format!("{base_url}/metrics"))
        .send()
        .await
        .expect("GET /metrics")
        .text()
        .await
        .expect("metrics text");
    let fallbacks: u64 = metrics
        .lines()
        .find(|l| l.starts_with("harmony_aswt_fp16_fallbacks_total "))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    assert!(
        fallbacks >= 1,
        "expected harmony_aswt_fp16_fallbacks_total >= 1 on legacy peer downgrade, metrics:\n{metrics}"
    );

    let _ = shutdown_tx.send(true);
    let _ = http_task.await;
    gateway.shutdown().await;
    w1.shutdown().await;
    w0.shutdown().await;
}
