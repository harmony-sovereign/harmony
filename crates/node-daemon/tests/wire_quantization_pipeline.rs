//! Multi-stage `CandleSliceBackend` QUIC integration tests verifying `--wire-dtype`
//! (`f16`, `bf16`, `int8`, `f32`) across chained forward, wavefront prefill, and
//! hub-relayed forward pipelines.

use compute_plane::{CandleConfig, CandleDrafter, CandleSliceBackend};
use node_daemon::client::{synthetic_prompt, GenerationTarget};
use node_daemon::orchestrator::EngineKind;
use node_daemon::{Config, NodeMode, Orchestrator};
use protocol::{InferenceEngine, SessionId, TensorPayload, WireDType};
use std::time::Duration;

const SEED: u64 = 19;

fn tiny_cfg() -> CandleConfig {
    let mut cfg = CandleConfig::tiny();
    cfg.n_layers = 8;
    cfg
}

fn node_cfg(mode: NodeMode, layers: Option<(u16, u16)>, total_layers: u16) -> Config {
    Config {
        mode,
        layers,
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        quic_timeout_ms: 3000,
        probe_environment: false,
        contribute_ram_gb: Some(1.0),
        layer_mem_mb: 16,
        total_layers: Some(total_layers),
        generate_tokens: 0,
        audit_rate: 0.0,
        ..Config::default()
    }
}

fn pinned(node: &Orchestrator) -> String {
    format!("{}@{}", node.peer_id(), node.local_addr().expect("addr"))
}

async fn reference_tokens(cfg: &CandleConfig, prompt: &[u32], n: usize) -> Vec<u32> {
    let mut full = CandleSliceBackend::from_tiny_config(cfg.clone(), SEED).expect("model");
    full.load_layer_slice(0, cfg.n_layers).await.expect("load");
    let session = SessionId(1);
    let mut context = prompt.to_vec();
    let mut fed = 0usize;
    let mut out = Vec::new();
    while out.len() < n {
        let payload =
            TensorPayload::from_token_ids(&context[fed..]).with_sequence_offset(fed as u32);
        let logits = full
            .forward_activations(payload, session)
            .await
            .expect("forward");
        fed = context.len();
        let values = logits.to_f32().expect("logits");
        let row = &values[values.len() - cfg.vocab_size..];
        let next = row
            .iter()
            .enumerate()
            .fold(
                (0usize, f32::MIN),
                |best, (i, &v)| if v > best.1 { (i, v) } else { best },
            )
            .0 as u32;
        out.push(next);
        context.push(next);
    }
    out
}

#[tokio::test]
async fn candle_quic_pipeline_parity_and_wire_reduction_across_all_wire_dtypes() {
    let cfg = tiny_cfg();
    let prompt = synthetic_prompt(24);
    let target_tokens = 12usize;
    let want = reference_tokens(&cfg, &prompt, target_tokens).await;

    let mut workers = Vec::new();
    for (start, end) in [(0u16, 4u16), (4, 8)] {
        let mut wcfg = node_cfg(NodeMode::SwarmNode, Some((start, end)), cfg.n_layers);
        if let Some(seed) = workers.first() {
            wcfg.bootstrap_peers = vec![pinned(seed)];
        }
        let engine: Box<dyn InferenceEngine> =
            Box::new(CandleSliceBackend::from_tiny_config(cfg.clone(), SEED).expect("tiny"));
        workers.push(
            Orchestrator::start_with_engine(wcfg, engine, EngineKind::Candle)
                .await
                .expect("start worker"),
        );
    }

    let mut ccfg = node_cfg(NodeMode::Client, None, cfg.n_layers);
    ccfg.bootstrap_peers = vec![pinned(&workers[0])];
    let client_node = Orchestrator::start(ccfg).await.expect("start client");
    let drafter = CandleDrafter::from_tiny_config(cfg.clone(), SEED)
        .expect("drafter")
        .with_miss_every(3);

    for (idx, wire_dtype) in [
        WireDType::F32,
        WireDType::F16,
        WireDType::Bf16,
        WireDType::Int8PerToken,
    ]
    .into_iter()
    .enumerate()
    {
        let mut mode_tokens: Option<Vec<u32>> = None;
        for (mode_idx, (direct_chaining, prefill_chunk)) in
            [(true, 64usize), (false, 64usize), (false, 8usize)]
                .into_iter()
                .enumerate()
        {
            let cli = client_node.client_with(|c| {
                c.wire_dtype = wire_dtype;
                c.wire_dtype_explicit = true;
                c.direct_chaining = direct_chaining;
                c.prefill_chunk = prefill_chunk;
                c.repetition_penalty = 1.0;
                c.stop_tokens.clear();
                c.draft_k = 4;
            });
            let GenerationTarget::Pipeline(route) = cli
                .wait_for_target(Duration::from_secs(5))
                .await
                .expect("pipeline")
            else {
                panic!("expected tensor pipeline");
            };
            let session = SessionId(500 + (idx * 10 + mode_idx) as u64);
            let report = cli
                .generate_pipeline(&route, session, &prompt, target_tokens as u32, &drafter)
                .await
                .expect("generate");
            assert_eq!(report.tokens.len(), target_tokens);
            if let Some(prev) = &mode_tokens {
                assert_eq!(
                    &report.tokens, prev,
                    "deterministic parity mismatch across dispatch modes for {wire_dtype:?}"
                );
            } else {
                mode_tokens = Some(report.tokens.clone());
            }
            if matches!(
                wire_dtype,
                WireDType::F32 | WireDType::F16 | WireDType::Bf16
            ) {
                assert_eq!(
                    report.tokens, want,
                    "token mismatch vs FP32 whole-model for wire_dtype={wire_dtype:?} direct_chaining={direct_chaining} prefill_chunk={prefill_chunk}"
                );
            }

            // On hub-relayed rounds (direct_chaining=false), client observes every hidden-state hop.
            if !direct_chaining {
                let red = report.activation_reduction();
                match wire_dtype {
                    WireDType::F32 => assert!(red.abs() < 1e-6, "F32 reduction={red}"),
                    WireDType::F16 | WireDType::Bf16 => {
                        assert!((red - 0.50).abs() < 0.05, "{wire_dtype:?} reduction={red}")
                    }
                    WireDType::Int8PerToken => {
                        assert!(red > 0.70, "Int8PerToken reduction={red}")
                    }
                }
            }
        }
    }

    client_node.shutdown().await;
    for w in workers {
        w.shutdown().await;
    }
}

#[tokio::test]
async fn candle_quic_aswt_int8_direct_chaining_reports_stage_compute_and_wire_attribution() {
    let cfg = tiny_cfg();
    let prompt = synthetic_prompt(16);
    let target_tokens = 8usize;

    let mut workers = Vec::new();
    for (start, end) in [(0u16, 4u16), (4, 8)] {
        let mut wcfg = node_cfg(NodeMode::SwarmNode, Some((start, end)), cfg.n_layers);
        wcfg.wire_quant_mode = protocol::WireQuantMode::Int8;
        wcfg.wire_quant_explicit = true;
        if let Some(seed) = workers.first() {
            wcfg.bootstrap_peers = vec![pinned(seed)];
        }
        let engine: Box<dyn InferenceEngine> =
            Box::new(CandleSliceBackend::from_tiny_config(cfg.clone(), SEED).expect("tiny"));
        workers.push(
            Orchestrator::start_with_engine(wcfg, engine, EngineKind::Candle)
                .await
                .expect("start worker"),
        );
    }

    let mut ccfg = node_cfg(NodeMode::Client, None, cfg.n_layers);
    ccfg.wire_quant_mode = protocol::WireQuantMode::Int8;
    ccfg.wire_quant_explicit = true;
    ccfg.bootstrap_peers = vec![pinned(&workers[0]), pinned(&workers[1])];
    let client_node = Orchestrator::start(ccfg).await.expect("start client");
    let drafter = CandleDrafter::from_tiny_config(cfg.clone(), SEED).expect("drafter");

    let cli = client_node.client_with(|c| {
        c.wire_quant_mode = protocol::WireQuantMode::Int8;
        c.wire_quant_explicit = true;
        c.direct_chaining = true;
        c.repetition_penalty = 1.0;
        c.stop_tokens.clear();
        c.draft_k = 2;
    });
    let GenerationTarget::Pipeline(route) = cli
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("pipeline")
    else {
        panic!("expected tensor pipeline");
    };

    let report = cli
        .generate_pipeline(
            &route,
            SessionId(909),
            &prompt,
            target_tokens as u32,
            &drafter,
        )
        .await
        .expect("generate aswt-int8");
    assert_eq!(report.tokens.len(), target_tokens);
    assert_eq!(report.wire_quant_used, "aswt-int8");
    assert!(report.total_compute_ms > 0.0);
    assert_eq!(report.stage_metrics.len(), 2);

    client_node.shutdown().await;
    for w in workers {
        w.shutdown().await;
    }
}

#[tokio::test]
async fn aswt_int8_and_fp16_prefill_23_tokens_chained_and_relayed_succeed_without_deserialization_error(
) {
    let cfg = tiny_cfg();
    let prompt = synthetic_prompt(23);
    let target_tokens = 6usize;

    let mut workers = Vec::new();
    for (start, end) in [(0u16, 4u16), (4, 8)] {
        let mut wcfg = node_cfg(NodeMode::SwarmNode, Some((start, end)), cfg.n_layers);
        wcfg.wire_quant_mode = protocol::WireQuantMode::Int8;
        wcfg.wire_quant_explicit = true;
        wcfg.ping_interval_ms = 60_000;
        if let Some(seed) = workers.first() {
            wcfg.bootstrap_peers = vec![pinned(seed)];
        }
        let engine: Box<dyn InferenceEngine> =
            Box::new(CandleSliceBackend::from_tiny_config(cfg.clone(), SEED).expect("tiny"));
        workers.push(
            Orchestrator::start_with_engine(wcfg, engine, EngineKind::Candle)
                .await
                .expect("start worker"),
        );
    }

    let mut ccfg = node_cfg(NodeMode::Client, None, cfg.n_layers);
    ccfg.wire_quant_mode = protocol::WireQuantMode::Int8;
    ccfg.wire_quant_explicit = true;
    ccfg.ping_interval_ms = 60_000;
    ccfg.bootstrap_peers = vec![pinned(&workers[0]), pinned(&workers[1])];
    let client_node = Orchestrator::start(ccfg).await.expect("start client");
    let drafter = CandleDrafter::from_tiny_config(cfg.clone(), SEED).expect("drafter");

    for (idx, (mode, direct_chaining)) in [
        (protocol::WireQuantMode::Int8, true),
        (protocol::WireQuantMode::Int8, false),
        (protocol::WireQuantMode::Fp16, true),
        (protocol::WireQuantMode::Fp16, false),
    ]
    .into_iter()
    .enumerate()
    {
        let cli = client_node.client_with(|c| {
            c.wire_quant_mode = mode;
            c.wire_quant_explicit = true;
            c.direct_chaining = direct_chaining;
            c.prefill_chunk = 64;
            c.repetition_penalty = 1.0;
            c.stop_tokens.clear();
            c.draft_k = 2;
        });
        let GenerationTarget::Pipeline(route) = cli
            .wait_for_target(Duration::from_secs(5))
            .await
            .expect("pipeline")
        else {
            panic!("expected tensor pipeline");
        };
        let report = cli
            .generate_pipeline(
                &route,
                SessionId(1200 + idx as u64),
                &prompt,
                target_tokens as u32,
                &drafter,
            )
            .await
            .expect("prefill 0..23 + decode should succeed");
        assert_eq!(report.tokens.len(), target_tokens);
    }

    client_node.shutdown().await;
    for w in workers {
        w.shutdown().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gateway_fp16_policy_does_not_override_worker_to_worker_aswt_int8_hops() {
    let cfg = tiny_cfg();
    let total = cfg.n_layers;
    let split = total / 2;

    let mut w0_cfg = node_cfg(NodeMode::SwarmNode, Some((0, split)), total);
    w0_cfg.wire_quant_mode = protocol::WireQuantMode::Int8;
    w0_cfg.wire_quant_explicit = true;
    w0_cfg.ping_interval_ms = 60_000;
    let e0: Box<dyn InferenceEngine> =
        Box::new(CandleSliceBackend::from_tiny_config(cfg.clone(), SEED).expect("tiny"));
    let w0 = Orchestrator::start_with_engine(w0_cfg, e0, EngineKind::Candle)
        .await
        .expect("start w0");

    let mut w1_cfg = node_cfg(NodeMode::SwarmNode, Some((split, total)), total);
    w1_cfg.wire_quant_mode = protocol::WireQuantMode::Int8;
    w1_cfg.wire_quant_explicit = true;
    w1_cfg.ping_interval_ms = 60_000;
    w1_cfg.bootstrap_peers = vec![pinned(&w0)];
    let e1: Box<dyn InferenceEngine> =
        Box::new(CandleSliceBackend::from_tiny_config(cfg.clone(), SEED).expect("tiny"));
    let w1 = Orchestrator::start_with_engine(w1_cfg, e1, EngineKind::Candle)
        .await
        .expect("start w1");

    // Gateway configured with HARMONY_WIRE_QUANT=fp16 (wire_quant_explicit=true, wire_dtype_explicit=false).
    let mut gw_cfg = node_cfg(NodeMode::Client, None, total);
    gw_cfg.wire_quant_mode = protocol::WireQuantMode::Fp16;
    gw_cfg.wire_quant_explicit = true;
    gw_cfg.wire_dtype_explicit = false;
    gw_cfg.ping_interval_ms = 60_000;
    gw_cfg.bootstrap_peers = vec![pinned(&w0), pinned(&w1)];
    let gw = Orchestrator::start(gw_cfg).await.expect("start gateway");
    let drafter = CandleDrafter::from_tiny_config(cfg.clone(), SEED).expect("drafter");

    let cli = gw.client_with(|c| {
        c.wire_quant_mode = protocol::WireQuantMode::Fp16;
        c.wire_quant_explicit = true;
        c.wire_dtype_explicit = false;
        c.direct_chaining = true;
        c.prefill_chunk = 64;
        c.repetition_penalty = 1.0;
        c.stop_tokens.clear();
        c.draft_k = 2;
    });
    let GenerationTarget::Pipeline(route) = cli
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("pipeline")
    else {
        panic!("expected tensor pipeline");
    };
    let report = cli
        .generate_pipeline(&route, SessionId(5555), &[1, 2, 3, 4], 3, &drafter)
        .await
        .expect("generation with gateway fp16 + worker aswt-int8 succeeds");
    assert_eq!(report.tokens.len(), 3);
    // Worker 0 -> Worker 1 hop must use aswt-int8 (Int8PerToken), not Fp16!
    assert_eq!(
        report.stage_metrics[0].wire_dtype,
        Some(protocol::WireDType::Int8PerToken),
        "worker-to-worker hop must negotiate Int8PerToken despite gateway HARMONY_WIRE_QUANT=fp16"
    );

    gw.shutdown().await;
    w1.shutdown().await;
    w0.shutdown().await;
}
