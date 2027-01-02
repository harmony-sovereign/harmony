//! TDD integration & benchmark suite for Tracks 3 & 4:
//! - `--layers auto` + `--kv-quant turboquant` ~5x slice capacity sizing
//! - HTTP 503 actionable missing-layer diagnostics (`[14..28]`)
//! - Upgraded `/` Web Chat UI, `/dashboard`, and `/metrics` KV compression gauges
//! - `TCP_NODELAY` real-time SSE streaming + `CancelSession` QUIC KV reclamation
//! - `0 ms` (LAN) vs `40 ms` (WAN) latency, wire-bytes/token, and KV memory benchmark harness

use clap::Parser;
use compute_plane::{load_tokenizer, CandleConfig, CandleDrafter, CandleSliceBackend, MockBackend};
use node_daemon::cli::CliArgs;
use node_daemon::client::{synthetic_prompt, ClientConfig};
use node_daemon::http_api::{spawn_http_api, HttpApiState};
use node_daemon::orchestrator::EngineKind;
use node_daemon::{Config, NodeMode, Orchestrator};
use protocol::{CancelSessionRequest, KvQuantMode, Message, SessionId};
use serde_json::{json, Value};
use std::net::{SocketAddr, TcpListener};
use std::sync::Arc;
use std::time::{Duration, Instant};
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

#[tokio::test]
async fn test_cli_layers_auto_and_turboquant_5x_slice_capacity() {
    let parsed = CliArgs::try_parse_from([
        "harmony",
        "contribute",
        "--layers",
        "auto",
        "--kv-quant",
        "turboquant",
    ])
    .expect("parse --layers auto --kv-quant turboquant");
    let cfg: Config = parsed.into();
    assert!(cfg.auto_assign_layers);
    assert_eq!(cfg.layers, None);
    assert_eq!(cfg.kv_quant, KvQuantMode::TurboQuant);

    // Tight RAM budget: 64 MB pledged, 32 MB per layer in FP16 -> fits only 2 layers in FP16,
    // whereas `--kv-quant turboquant` (~4.8x capacity multiplier) fits >= 8 layers!
    let base_seed_cfg = Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        probe_environment: false,
        total_layers: Some(16),
        layer_mem_mb: 32,
        max_slice_layers: 16,
        generate_tokens: 0,
        ..Config::default()
    };
    let seed = Orchestrator::start(base_seed_cfg).await.expect("seed");
    let boot = pinned(&seed);

    let fp16_worker = Orchestrator::start(Config {
        mode: NodeMode::SwarmNode,
        listen_addr: "127.0.0.1:0".into(),
        bootstrap_peers: vec![boot.clone()],
        auto_assign_layers: true,
        kv_quant: KvQuantMode::Fp16,
        contribute_ram_gb: Some(64.0 / 1024.0),
        layer_mem_mb: 32,
        max_slice_layers: 16,
        total_layers: Some(16),
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("fp16 worker");
    let fp16_slice = fp16_worker.assigned_layers().expect("fp16 slice");
    assert_eq!(
        fp16_slice.layer_count(),
        2,
        "64 MB / 32 MB = 2 layers in FP16"
    );

    let tq_worker = Orchestrator::start(Config {
        mode: NodeMode::SwarmNode,
        listen_addr: "127.0.0.1:0".into(),
        bootstrap_peers: vec![boot],
        auto_assign_layers: true,
        kv_quant: KvQuantMode::TurboQuant,
        contribute_ram_gb: Some(64.0 / 1024.0),
        layer_mem_mb: 32,
        max_slice_layers: 16,
        total_layers: Some(16),
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("turboquant worker");
    let tq_slice = tq_worker.assigned_layers().expect("tq slice");
    assert!(
        tq_slice.layer_count() >= 8,
        "expected TurboQuant worker to claim >= 8 layers with same 64 MB budget, got {:?}",
        tq_slice
    );

    tq_worker.shutdown().await;
    fp16_worker.shutdown().await;
    seed.shutdown().await;
}

#[tokio::test]
async fn test_http_503_missing_layer_diagnostics_and_web_ui_qol() {
    // Worker hosts only [0..14) of a 28-layer model -> [14..28) is missing!
    let worker = Orchestrator::start_with_engine(
        Config {
            mode: NodeMode::SwarmNode,
            layers: Some((0, 14)),
            listen_addr: "127.0.0.1:0".into(),
            total_layers: Some(28),
            layer_mem_mb: 16,
            probe_environment: false,
            generate_tokens: 0,
            ..Config::default()
        },
        Box::new(MockBackend::new().with_reference_target()),
        EngineKind::Mock,
    )
    .await
    .expect("partial worker");

    let gw = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        bootstrap_peers: vec![pinned(&worker)],
        total_layers: Some(28),
        swarm_wait_secs: 1,
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("gateway client");

    let state = HttpApiState::new(
        gw.network().clone(),
        ClientConfig {
            total_layers: 28,
            ..ClientConfig::default()
        },
        None,
        gw.drafter(),
        load_tokenizer(None).expect("tokenizer"),
        Duration::from_millis(250),
        8,
        vec!["swarm-auto".into()],
        gw.peer_id().clone(),
        Some(28),
        None,
        None,
    );
    let addr = free_addr();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server = spawn_http_api(state, addr, shutdown_rx);
    let base = format!("http://{addr}");
    let http = reqwest::Client::new();

    for _ in 0..30 {
        if http.get(format!("{base}/v1/models")).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // 1. Incomplete layer coverage returns HTTP 503 naming exact missing span [14..28]
    let resp = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}))
        .send()
        .await
        .expect("chat request");
    assert_eq!(resp.status().as_u16(), 503);
    let err_json: Value = resp.json().await.expect("error json");
    let msg = err_json["error"]["message"].as_str().unwrap_or_default();
    assert!(
        msg.contains("14..28"),
        "expected HTTP 503 message to pinpoint missing layers 14..28, got: {msg}"
    );

    // 2. Built-in `/` Web Chat Console has air-gap-safe Markdown, Stop button, mode switcher & telemetry strip
    let html = http
        .get(format!("{base}/"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        !html.contains("https://cdn."),
        "Web UI must remain air-gap safe"
    );
    for required_ui in [
        "AbortController",
        "Federated RAG",
        "Deep Research",
        "TurboQuant",
        "TTFT",
    ] {
        assert!(html.contains(required_ui), "Web UI missing `{required_ui}`");
    }

    // 3. `/metrics?format=prom` exposes KV compression gauges
    let prom = http
        .get(format!("{base}/metrics?format=prom"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(prom.contains("harmony_kv_compression_ratio"));
    assert!(prom.contains("harmony_kv_saved_bytes"));

    let _ = shutdown_tx.send(true);
    let _ = server.await;
    gw.shutdown().await;
    worker.shutdown().await;
}

#[tokio::test]
async fn test_cancel_session_reclaims_worker_kv_cache_immediately() {
    let mut cfg = CandleConfig::tiny();
    cfg.n_layers = 8;
    let engine = CandleSliceBackend::from_tiny_config(cfg, 99)
        .unwrap()
        .with_kv_quant_mode(KvQuantMode::TurboQuant);

    let worker = Orchestrator::start_with_engine(
        Config {
            mode: NodeMode::SwarmNode,
            layers: Some((0, 8)),
            listen_addr: "127.0.0.1:0".into(),
            total_layers: Some(8),
            kv_quant: KvQuantMode::TurboQuant,
            probe_environment: false,
            generate_tokens: 0,
            ..Config::default()
        },
        Box::new(engine),
        EngineKind::Candle,
    )
    .await
    .expect("candle worker");

    let client = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        bootstrap_peers: vec![pinned(&worker)],
        total_layers: Some(8),
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("client");

    let mut draft_cfg = CandleConfig::tiny();
    draft_cfg.n_layers = 8;
    let drafter = CandleDrafter::from_tiny_config(draft_cfg, 99).unwrap();
    let swarm_client = client.client();
    let target = swarm_client
        .wait_for_target(Duration::from_secs(5))
        .await
        .unwrap();
    let session = SessionId(777);
    let _ = swarm_client
        .generate(&target, session, &[10, 11, 12, 13], 4, &drafter)
        .await
        .unwrap();
    assert_eq!(worker.active_sessions().await, 1);

    // Broadcast CancelSession over QUIC -> worker evicts session KV state immediately!
    let ack = client
        .network()
        .transport()
        .request(
            worker.peer_id(),
            &Message::CancelSessionRequest(CancelSessionRequest {
                session_id: session,
            }),
        )
        .await
        .expect("CancelSession RPC");
    assert!(matches!(ack, Message::Ack(_)));
    assert_eq!(
        worker.active_sessions().await,
        0,
        "worker KV session must be reclaimed immediately on CancelSession"
    );

    client.shutdown().await;
    worker.shutdown().await;
}

#[tokio::test]
async fn test_wan_0ms_vs_40ms_benchmark_harness() {
    async fn run_scenario(
        rtt_ms: u64,
        kv_quant: KvQuantMode,
        adaptive_wan: bool,
    ) -> (f64, f64, u64, u64, u64, f64, u32) {
        let mut model_cfg = CandleConfig::tiny();
        model_cfg.n_layers = 8;
        model_cfg.hidden_size = 256;
        model_cfg.intermediate_size = 512;
        model_cfg.n_heads = 4;
        model_cfg.n_kv_heads = 4;
        model_cfg.head_dim = 64;
        let e1 = CandleSliceBackend::from_tiny_config(model_cfg.clone(), 17)
            .unwrap()
            .with_kv_quant_mode(kv_quant);
        let e2 = CandleSliceBackend::from_tiny_config(model_cfg.clone(), 17)
            .unwrap()
            .with_kv_quant_mode(kv_quant);

        let w1 = Orchestrator::start_with_engine(
            Config {
                mode: NodeMode::SwarmNode,
                layers: Some((0, 4)),
                listen_addr: "127.0.0.1:0".into(),
                total_layers: Some(8),
                kv_quant,
                simulate_wan_rtt_ms: rtt_ms,
                probe_environment: false,
                generate_tokens: 0,
                ..Config::default()
            },
            Box::new(e1),
            EngineKind::Candle,
        )
        .await
        .unwrap();

        let w2 = Orchestrator::start_with_engine(
            Config {
                mode: NodeMode::SwarmNode,
                layers: Some((4, 8)),
                listen_addr: "127.0.0.1:0".into(),
                bootstrap_peers: vec![pinned(&w1)],
                total_layers: Some(8),
                kv_quant,
                simulate_wan_rtt_ms: rtt_ms,
                probe_environment: false,
                generate_tokens: 0,
                ..Config::default()
            },
            Box::new(e2),
            EngineKind::Candle,
        )
        .await
        .unwrap();

        let client_node = Orchestrator::start(Config {
            mode: NodeMode::Client,
            listen_addr: "127.0.0.1:0".into(),
            bootstrap_peers: vec![pinned(&w1), pinned(&w2)],
            total_layers: Some(8),
            kv_quant,
            simulate_wan_rtt_ms: rtt_ms,
            specu_draft_k: if adaptive_wan && rtt_ms >= 25 {
                7
            } else if adaptive_wan {
                3
            } else {
                1
            },
            probe_environment: false,
            generate_tokens: 0,
            ..Config::default()
        })
        .await
        .unwrap();

        let drafter = Arc::new(CandleDrafter::from_tiny_config(model_cfg, 17).unwrap());
        let client = client_node.client_with(|c| {
            c.draft_k = if adaptive_wan && rtt_ms >= 25 {
                7
            } else if adaptive_wan {
                3
            } else {
                1
            };
            c.adaptive_draft = adaptive_wan;
            c.specu_progressive = adaptive_wan;
            c.repetition_penalty = 1.0;
        });
        let route = client
            .wait_for_coverage(Duration::from_secs(5))
            .await
            .unwrap();

        let prompt: Vec<u32> = synthetic_prompt(24).into_iter().map(|t| t % 250).collect();
        let started = Instant::now();
        let report = client
            .generate_pipeline(&route, SessionId(501), &prompt, 48, drafter.as_ref())
            .await
            .unwrap();
        let _elapsed = started.elapsed();

        let kv_bytes =
            w1.kv_memory_stats().await.stored_bytes + w2.kv_memory_stats().await.stored_bytes;
        let reused_streams = client_node.network().transport().reused_streams()
            + w1.network().transport().reused_streams();
        let total_wire =
            w1.network().transport().bytes_sent() + client_node.network().transport().bytes_sent();
        let wire_per_tok = total_wire / (report.tokens.len().max(1) as u64);

        client_node.shutdown().await;
        w2.shutdown().await;
        w1.shutdown().await;

        (
            report.ttft.as_secs_f64() * 1000.0,
            report.tokens_per_sec(),
            wire_per_tok,
            kv_bytes,
            reused_streams,
            report.acceptance_rate(),
            report.kv_rollbacks,
        )
    }

    let (lan_ttft, lan_tps, lan_bpt, lan_kv, lan_reused, lan_acc, lan_rb) =
        run_scenario(0, KvQuantMode::TurboQuant, true).await;
    let (wan_base_ttft, wan_base_tps, wan_base_bpt, wan_base_kv, _, wan_base_acc, wan_base_rb) =
        run_scenario(40, KvQuantMode::Fp16, false).await;
    let (wan_opt_ttft, wan_opt_tps, wan_opt_bpt, wan_opt_kv, wan_reused, wan_opt_acc, wan_opt_rb) =
        run_scenario(40, KvQuantMode::TurboQuant, true).await;

    println!("\n=== WAN Latency & TurboQuant Benchmark (0ms LAN vs 40ms WAN) ===");
    println!(
        "0ms  LAN (TurboQuant + BBR): TTFT={lan_ttft:.1}ms | {lan_tps:.1} tok/s | {lan_bpt} B/tok | KV={lan_kv} B | acc={lan_acc:.2} | rb={lan_rb} | reused={lan_reused}"
    );
    println!(
        "40ms WAN Baseline (FP16 K=1): TTFT={wan_base_ttft:.1}ms | {wan_base_tps:.1} tok/s | {wan_base_bpt} B/tok | KV={wan_base_kv} B | acc={wan_base_acc:.2} | rb={wan_base_rb}"
    );
    println!(
        "40ms WAN TurboQuant+Had4+Adapt: TTFT={wan_opt_ttft:.1}ms | {wan_opt_tps:.1} tok/s | {wan_opt_bpt} B/tok | KV={wan_opt_kv} B | acc={wan_opt_acc:.2} | rb={wan_opt_rb} | reused={wan_reused}"
    );

    assert!(
        lan_reused > 0 && wan_reused > 0,
        "pooled QUIC streams must be reused"
    );
    assert!(
        wan_opt_kv * 4 < wan_base_kv,
        "TurboQuant KV bytes ({wan_opt_kv}) must be >4x smaller than FP16 ({wan_base_kv})"
    );
    assert!(
        wan_opt_tps > wan_base_tps,
        "RTT-adaptive speculative lookahead + Hadamard-INT4 should improve 40ms WAN throughput ({wan_opt_tps:.2} vs {wan_base_tps:.2} tok/s)"
    );
}

#[tokio::test]
async fn test_turboquant_kv_snapshot_migration_and_wavefront_microbatch_prefill() {
    let mut cfg = CandleConfig::tiny();
    cfg.n_layers = 8;

    let w1 = Orchestrator::start_with_engine(
        Config {
            mode: NodeMode::SwarmNode,
            layers: Some((0, 4)),
            listen_addr: "127.0.0.1:0".into(),
            total_layers: Some(8),
            kv_quant: KvQuantMode::TurboQuant,
            probe_environment: false,
            // `standby_w2` intentionally replicates w2's `4..8` stage for KV migration;
            // overlapping manual `--layers` is an explicit opt-in.
            allow_layer_overlap: true,
            generate_tokens: 0,
            ..Config::default()
        },
        Box::new(
            CandleSliceBackend::from_tiny_config(cfg.clone(), 23)
                .unwrap()
                .with_kv_quant_mode(KvQuantMode::TurboQuant),
        ),
        EngineKind::Candle,
    )
    .await
    .unwrap();

    let w2 = Orchestrator::start_with_engine(
        Config {
            mode: NodeMode::SwarmNode,
            layers: Some((4, 8)),
            listen_addr: "127.0.0.1:0".into(),
            bootstrap_peers: vec![pinned(&w1)],
            total_layers: Some(8),
            kv_quant: KvQuantMode::TurboQuant,
            probe_environment: false,
            // `standby_w2` intentionally replicates w2's `4..8` stage for KV migration;
            // overlapping manual `--layers` is an explicit opt-in.
            allow_layer_overlap: true,
            generate_tokens: 0,
            ..Config::default()
        },
        Box::new(
            CandleSliceBackend::from_tiny_config(cfg.clone(), 23)
                .unwrap()
                .with_kv_quant_mode(KvQuantMode::TurboQuant),
        ),
        EngineKind::Candle,
    )
    .await
    .unwrap();

    // Standby replica for [4..8) to verify TurboQuant KV migration
    let standby_w2 = Orchestrator::start_with_engine(
        Config {
            mode: NodeMode::SwarmNode,
            layers: Some((4, 8)),
            listen_addr: "127.0.0.1:0".into(),
            bootstrap_peers: vec![pinned(&w1)],
            total_layers: Some(8),
            kv_quant: KvQuantMode::TurboQuant,
            probe_environment: false,
            // `standby_w2` intentionally replicates w2's `4..8` stage for KV migration;
            // overlapping manual `--layers` is an explicit opt-in.
            allow_layer_overlap: true,
            generate_tokens: 0,
            ..Config::default()
        },
        Box::new(
            CandleSliceBackend::from_tiny_config(cfg.clone(), 23)
                .unwrap()
                .with_kv_quant_mode(KvQuantMode::TurboQuant),
        ),
        EngineKind::Candle,
    )
    .await
    .unwrap();

    let client_node = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        bootstrap_peers: vec![pinned(&w1), pinned(&w2), pinned(&standby_w2)],
        total_layers: Some(8),
        kv_quant: KvQuantMode::TurboQuant,
        probe_environment: false,
        // `standby_w2` intentionally replicates w2's `4..8` stage for KV migration;
        // overlapping manual `--layers` is an explicit opt-in.
        allow_layer_overlap: true,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .unwrap();

    let drafter = CandleDrafter::from_tiny_config(cfg, 23).unwrap();
    let prompt: Vec<u32> = synthetic_prompt(24).into_iter().map(|t| t % 250).collect();

    // 1. Wavefront unchained micro-batch prefill (prefill_chunk=8 -> 3 chunks across 2 stages)
    let client_wave = client_node.client_with(|c| {
        c.direct_chaining = false;
        c.prefill_chunk = 8;
    });
    let route = client_wave
        .wait_for_coverage(Duration::from_secs(5))
        .await
        .unwrap();
    let wave_session = SessionId(801);
    let wave_report = client_wave
        .generate_pipeline(&route, wave_session, &prompt, 6, &drafter)
        .await
        .unwrap();
    assert_eq!(wave_report.prefill_chunks, 3);
    assert_eq!(wave_report.tokens.len(), 6);

    // Compare against sequential chunked prefill (same chunk=8) on a fresh session -> identical tokens!
    let client_seq = client_node.client_with(|c| {
        c.direct_chaining = true;
        c.prefill_chunk = 8;
    });
    let seq_report = client_seq
        .generate_pipeline(&route, SessionId(802), &prompt, 6, &drafter)
        .await
        .unwrap();
    assert_eq!(wave_report.tokens, seq_report.tokens);

    // 2. TurboQuant KV snapshot migration from active stage [4..8) to standby replica
    let source_stage = &route[1].peer_id;
    let target_standby = if source_stage == w2.peer_id() {
        standby_w2.peer_id().clone()
    } else {
        w2.peer_id().clone()
    };
    let standby_node = if target_standby == *standby_w2.peer_id() {
        &standby_w2
    } else {
        &w2
    };
    assert_eq!(standby_node.active_sessions().await, 0);
    let migrated = client_wave
        .migrate_kv_session(source_stage, &target_standby, wave_session)
        .await
        .unwrap();
    assert!(migrated, "expected TurboQuant KV snapshot to migrate");
    assert_eq!(standby_node.active_sessions().await, 1);

    // 3. AuditLane primes behind shadow via TurboQuant KV snapshot without token replay
    let snap_reply = client_node
        .network()
        .transport()
        .request(
            source_stage,
            &Message::ExportKvSnapshotRequest(protocol::ExportKvSnapshotRequest {
                session_id: wave_session,
            }),
        )
        .await
        .unwrap();
    let snap_len = match snap_reply {
        Message::ExportKvSnapshotResponse(r) => r.snapshot.expect("snapshot").seq_len,
        other => panic!("unexpected reply: {other:?}"),
    };
    let mut lane = node_daemon::audit::AuditLane::new(wave_session);
    let input_spec = node_daemon::client::InputSpec {
        quantizer: Arc::new(latency_engine::ActivationQuantizer::new(128)),
        quantize: false,
        wire_dtype: protocol::WireDType::F32,
        wire_dtype_explicit: false,
        hidden: 64,
    };
    let env = node_daemon::audit::AuditEnv {
        net: client_node.network(),
        local: None,
        input: &input_spec,
        token_input: true,
        prefill_chunk: 8,
    };
    let dummy_act = protocol::TensorPayload::from_f32(vec![1, 1, 64], &vec![0.0f32; 64]);
    let trace = vec![
        node_daemon::audit::StageTrace {
            peer: route[0].peer_id.clone(),
            range: route[0].layer_range,
            input: protocol::TensorPayload::from_token_ids(&[prompt[0]]),
            output: dummy_act.clone(),
            verify_tokens: None,
            verification: None,
            repetition_penalty: 1.0,
            penalty_tokens: Vec::new(),
        },
        node_daemon::audit::StageTrace {
            peer: source_stage.clone(),
            range: route[1].layer_range,
            input: dummy_act.clone(),
            output: dummy_act,
            verify_tokens: None,
            verification: None,
            repetition_penalty: 1.0,
            penalty_tokens: Vec::new(),
        },
    ];
    let mut full_ctx = prompt.clone();
    full_ctx.extend_from_slice(&wave_report.tokens);
    let _audits = lane.audit_round(&env, snap_len, &full_ctx, trace).await;
    assert_eq!(
        lane.primed_offset(&target_standby),
        Some(snap_len),
        "AuditLane must prime shadow directly to p={snap_len} via TurboQuant snapshot"
    );
    lane.release(&env).await;

    client_node.shutdown().await;
    standby_w2.shutdown().await;
    w2.shutdown().await;
    w1.shutdown().await;
}
