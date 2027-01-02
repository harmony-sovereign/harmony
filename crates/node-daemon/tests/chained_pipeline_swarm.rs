//! Direct stage-to-stage chaining over real localhost QUIC.
//!
//! The client sits behind a simulated 50 ms WAN; the four workers sit close to
//! each other (simulated 10 ms between them). Relaying every stage through the
//! client costs five 50 ms round trips per decode round; chaining costs one
//! client hop in, three short worker-to-worker hops, and the verify hop.
//!
//! Chaining only wins when the links between stages are faster than the links
//! to the client. With equal latencies everywhere both paths cost the same.
//!
//! Run with `-- --nocapture` to see the numbers.

use compute_plane::{reference_token, MockBackend};
use control_plane::TransportError;
use node_daemon::client::{synthetic_prompt, GenerationReport, GenerationTarget};
use node_daemon::{Config, NodeMode, Orchestrator};
use protocol::{
    ForwardRequest, LayerRange, Message, PipelineHop, RpcErrorCode, SequenceOffset, SessionId,
    TensorPayload,
};
use std::sync::atomic::Ordering;
use std::time::Duration;

const PROMPT_LEN: usize = 16;
const TOKENS: u32 = 40;
const CLIENT_RTT_MS: u64 = 50;
const WORKER_RTT_MS: u64 = 10;

fn node_config(mode: NodeMode, rtt_ms: u64) -> Config {
    Config {
        mode,
        listen_addr: "127.0.0.1:0".into(),
        // The bandwidth assertions below measure INT8 block-scaled activations
        // against the FP32 reference; `--wire-quant aswt-int8` is an explicit
        // opt-in (the default policy keeps hops in `fp16`).
        wire_quant_mode: protocol::WireQuantMode::Int8,
        wire_quant_explicit: true,
        ping_interval_ms: 200,
        quic_timeout_ms: 4000,
        probe_environment: false,
        contribute_ram_gb: Some(1.0),
        layer_mem_mb: 16,
        total_layers: Some(32),
        generate_tokens: 0,
        audit_rate: 0.0,
        simulate_wan_rtt_ms: rtt_ms,
        ..Config::default()
    }
}

fn pinned(node: &Orchestrator) -> String {
    format!("{}@{}", node.peer_id(), node.local_addr().expect("addr"))
}

struct Swarm {
    workers: Vec<Orchestrator>,
    client: Orchestrator,
}

impl Swarm {
    async fn spawn() -> Swarm {
        let mut workers: Vec<Orchestrator> = Vec::new();
        for (i, (start, end)) in [(0, 8), (8, 16), (16, 24), (24, 32)]
            .into_iter()
            .enumerate()
        {
            let mut cfg = node_config(NodeMode::SwarmNode, WORKER_RTT_MS);
            cfg.layers = Some((start, end));
            if let Some(seed) = workers.first() {
                cfg.bootstrap_peers = vec![pinned(seed)];
            }
            let node = Orchestrator::start(cfg).await.expect("worker starts");
            assert_eq!(node.assigned_layers().map(|r| r.start), Some(start), "{i}");
            workers.push(node);
        }
        let mut client_cfg = node_config(NodeMode::Client, CLIENT_RTT_MS);
        client_cfg.bootstrap_peers = vec![pinned(&workers[0])];
        let client = Orchestrator::start(client_cfg).await.expect("client");
        Swarm { workers, client }
    }

    async fn run(&self, chain: bool, seed: u64) -> GenerationReport {
        self.run_with(chain, true, seed).await
    }

    async fn run_with(&self, chain: bool, fused: bool, seed: u64) -> GenerationReport {
        let client = self.client.client_with(|c| {
            c.draft_k = 8;
            c.direct_chaining = chain;
            c.fused_verify = fused;
        });
        let GenerationTarget::Pipeline(route) = client
            .wait_for_target(Duration::from_secs(15))
            .await
            .expect("pipeline")
        else {
            panic!("expected a tensor pipeline");
        };
        assert_eq!(route.len(), 4);
        client
            .generate_pipeline(
                &route,
                SessionId(seed),
                &synthetic_prompt(PROMPT_LEN),
                TOKENS,
                &MockBackend::new().with_draft_miss_every(4),
            )
            .await
            .expect("generation")
    }

    async fn shutdown(self) {
        self.client.shutdown().await;
        for w in self.workers {
            w.shutdown().await;
        }
    }
}

fn assert_exact_tokens(report: &GenerationReport) {
    assert_eq!(report.tokens.len(), TOKENS as usize);
    for (i, token) in report.tokens.iter().enumerate() {
        assert_eq!(*token, reference_token(PROMPT_LEN as u32 + i as u32), "{i}");
    }
}

#[tokio::test]
async fn chaining_removes_client_round_trips_when_workers_are_closer_than_the_client() {
    let swarm = Swarm::spawn().await;
    let relay = swarm.run(false, 11).await;
    let chained = swarm.run(true, 12).await;

    assert_exact_tokens(&relay);
    assert_exact_tokens(&chained);
    assert_eq!(relay.chained_rounds, 0);
    assert!(chained.chained_rounds >= chained.rounds);
    assert!(chained.activation_reduction() > 0.70);

    // Workers 0..2 forwarded on; the last stage never does.
    let forwarded: Vec<u64> = swarm
        .workers
        .iter()
        .map(|w| w.handler_stats().chained_forwards.load(Ordering::Relaxed))
        .collect();
    assert!(forwarded[..3].iter().all(|n| *n > 0), "{forwarded:?}");
    assert_eq!(forwarded[3], 0, "{forwarded:?}");

    let (r, c) = (relay.mean_round_latency(), chained.mean_round_latency());
    println!(
        "\n=== direct chaining: client RTT {CLIENT_RTT_MS} ms, worker-to-worker RTT {WORKER_RTT_MS} ms, \
         4 stages, K=8, INT8 ===\n\
         hub relay : {:>5.1} tok/s  TTFT {:>7.1?}  mean round {:>7.1?}\n\
         chained   : {:>5.1} tok/s  TTFT {:>7.1?}  mean round {:>7.1?}\n\
         saving    : {:.0}% per round ({:.1?} -> {:.1?})",
        relay.tokens_per_sec(),
        relay.ttft,
        r,
        chained.tokens_per_sec(),
        chained.ttft,
        c,
        (1.0 - c.as_secs_f64() / r.as_secs_f64()) * 100.0,
        r,
        c
    );
    assert!(
        c.as_secs_f64() < r.as_secs_f64() * 0.8,
        "chained {c:?} should clearly beat relay {r:?}"
    );
    assert!(chained.tokens_per_sec() > relay.tokens_per_sec());
    assert!(chained.ttft < Duration::from_secs(2));
    swarm.shutdown().await;
}

#[tokio::test]
async fn fused_verification_saves_a_round_trip_on_every_round() {
    let swarm = Swarm::spawn().await;
    let mut rows = Vec::new();
    for (i, (name, chain)) in [("hub relay", false), ("direct chaining", true)]
        .into_iter()
        .enumerate()
    {
        // A fresh session per run: stage caches are keyed by session id.
        let separate = swarm.run_with(chain, false, 21 + 2 * i as u64).await;
        let fused = swarm.run_with(chain, true, 22 + 2 * i as u64).await;
        assert!(separate.failovers.is_empty() && fused.failovers.is_empty());
        assert_exact_tokens(&separate);
        assert_exact_tokens(&fused);
        assert_eq!(
            (separate.fused_rounds, fused.fused_rounds),
            (0, fused.rounds)
        );
        let (s, f) = (separate.mean_round_latency(), fused.mean_round_latency());
        assert!(
            f.as_secs_f64() < s.as_secs_f64() * 0.92,
            "{name}: fused {f:?} should beat separate verify {s:?}"
        );
        rows.push(format!(
            "{name:<16} separate verify {:>5.1} tok/s, round {:>6.1?} | fused {:>5.1} tok/s, round {:>6.1?} | -{:.0}% per round",
            separate.tokens_per_sec(),
            s,
            fused.tokens_per_sec(),
            f,
            (1.0 - f.as_secs_f64() / s.as_secs_f64()) * 100.0
        ));
    }
    println!(
        "\n=== fused verification: client RTT {CLIENT_RTT_MS} ms, worker RTT {WORKER_RTT_MS} ms, K=8, INT8 ===\n{}",
        rows.join("\n")
    );
    swarm.shutdown().await;
}

#[tokio::test]
async fn stages_refuse_hops_they_cannot_vouch_for() {
    let swarm = Swarm::spawn().await;
    let net = swarm.client.network();
    let first = swarm.workers[0].peer_id().clone();
    let send = |session: u64, hops: Vec<PipelineHop>| {
        let request = Message::ForwardRequest(ForwardRequest {
            session_id: SessionId(session),
            sequence_offset: SequenceOffset(0),
            layer_range: LayerRange { start: 0, end: 8 },
            activations: TensorPayload::from_f32(vec![1, 1, 4], &[0.5; 4]),
            remaining_hops: hops,
            verify_draft_tokens: None,
            discard_output: false,
            repetition_penalty: 1.0,
            penalty_tokens: Vec::new(),
            draft_id: None,
            draft_probs: Vec::new(),
            adapter_id: None,
            early_exit_threshold: 1.0,
            grammar: None,
            prompt_token_len: 0,
            wire_dtype: None,
            terminal_sample: None,
        });
        let transport = net.transport();
        let first = first.clone();
        async move {
            match transport.request(&first, &request).await {
                Err(TransportError::Remote { code, .. }) => Some(code),
                other => {
                    assert!(other.is_ok(), "unexpected transport error: {other:?}");
                    None
                }
            }
        }
    };
    let hop = |id: &str, start: u16, end: u16| PipelineHop {
        peer_id: id.into(),
        // A reflector attempt: the hint points at an arbitrary address.
        listen_addr: "203.0.113.9:7777".into(),
        layer_range: LayerRange { start, end },
    };

    // Contiguous, but not a peer this worker has registered: never dialed.
    assert_eq!(
        send(1, vec![hop("not-a-registered-peer", 8, 16)]).await,
        Some(RpcErrorCode::RouteFailed)
    );
    // Skips layers.
    assert_eq!(
        send(2, vec![hop(swarm.workers[2].peer_id(), 16, 24)]).await,
        Some(RpcErrorCode::BadRequest)
    );
    // Loops back to the stage itself.
    assert_eq!(
        send(3, vec![hop(&first, 8, 16)]).await,
        Some(RpcErrorCode::BadRequest)
    );
    // An absurdly long chain is cut off before any work happens.
    let long: Vec<PipelineHop> = (0..40).map(|i| hop("x", 8 + i, 9 + i)).collect();
    assert_eq!(send(4, long).await, Some(RpcErrorCode::BadRequest));
    swarm.shutdown().await;
}

#[tokio::test]
async fn chained_233_prefill_rejected_draft_round1_keeps_chaining_and_zero_replays() {
    use compute_plane::{CandleConfig, CandleDrafter, CandleSliceBackend};
    use node_daemon::orchestrator::EngineKind;
    use protocol::KvQuantMode;

    let mut cfg = CandleConfig::tiny();
    cfg.n_layers = 8;
    cfg.max_positions = 512;

    let e0 = CandleSliceBackend::from_tiny_config(cfg.clone(), 77)
        .expect("stage0")
        .with_kv_quant_mode(KvQuantMode::TurboQuant);
    let e1 = CandleSliceBackend::from_tiny_config(cfg.clone(), 77)
        .expect("stage1")
        .with_kv_quant_mode(KvQuantMode::TurboQuant);
    let mut w0_cfg = node_config(NodeMode::SwarmNode, WORKER_RTT_MS);
    w0_cfg.layers = Some((0, 4));
    w0_cfg.total_layers = Some(8);
    w0_cfg.kv_quant = KvQuantMode::TurboQuant;
    let w0 = Orchestrator::start_with_engine(w0_cfg, Box::new(e0), EngineKind::Candle)
        .await
        .expect("worker 0");

    let mut w1_cfg = node_config(NodeMode::SwarmNode, WORKER_RTT_MS);
    w1_cfg.layers = Some((4, 8));
    w1_cfg.bootstrap_peers = vec![pinned(&w0)];
    w1_cfg.total_layers = Some(8);
    w1_cfg.kv_quant = KvQuantMode::TurboQuant;
    let w1 = Orchestrator::start_with_engine(w1_cfg, Box::new(e1), EngineKind::Candle)
        .await
        .expect("worker 1");

    let mut cli_cfg = node_config(NodeMode::Client, CLIENT_RTT_MS);
    cli_cfg.bootstrap_peers = vec![pinned(&w0)];
    cli_cfg.total_layers = Some(8);
    cli_cfg.kv_quant = KvQuantMode::TurboQuant;
    let client_node = Orchestrator::start(cli_cfg).await.expect("client");

    let prompt: Vec<u32> = synthetic_prompt(234)
        .into_iter()
        .map(|t| t % cfg.vocab_size as u32)
        .collect();

    let mut full = CandleSliceBackend::from_tiny_config(cfg.clone(), 77)
        .expect("full")
        .with_kv_quant_mode(KvQuantMode::TurboQuant);
    protocol::InferenceEngine::load_layer_slice(&mut full, 0, cfg.n_layers)
        .await
        .expect("load");
    let mut ctx = prompt.clone();
    let mut fed = 0usize;
    let mut full_turn1 = Vec::new();
    while full_turn1.len() < 6 {
        let logits = protocol::InferenceEngine::forward_activations(
            &mut full,
            TensorPayload::from_token_ids(&ctx[fed..]).with_sequence_offset(fed as u32),
            SessionId(900),
        )
        .await
        .expect("ref forward");
        fed = ctx.len();
        let vals = logits.to_f32().expect("f32");
        let row = &vals[vals.len() - cfg.vocab_size..];
        let next = row
            .iter()
            .enumerate()
            .fold(
                (0usize, f32::MIN),
                |best, (ix, &v)| if v > best.1 { (ix, v) } else { best },
            )
            .0 as u32;
        full_turn1.push(next);
        ctx.push(next);
    }

    // Use a mismatched drafter (different seed) with draft_k = 1 so speculative drafts
    // are genuinely rejected against the target model (just like MockBackend or a small SLM).
    let drafter = CandleDrafter::from_tiny_config(cfg, 99).expect("drafter");
    let adjust = |c: &mut node_daemon::client::ClientConfig| {
        c.draft_k = 1;
        c.adaptive_draft = false;
        c.specu_progressive = false;
        c.direct_chaining = true;
        c.fused_verify = true;
        c.repetition_penalty = 1.0;
        c.stop_tokens.clear();
        c.prefill_disagg_threshold = 0;
    };

    let cli1 = client_node.client_with(adjust);
    let GenerationTarget::Pipeline(route) = cli1
        .wait_for_target(Duration::from_secs(10))
        .await
        .expect("route")
    else {
        panic!("expected pipeline");
    };
    let session = SessionId(701);
    let r1 = cli1
        .generate_pipeline(&route, session, &prompt, 6, &drafter)
        .await
        .expect("turn 1");
    assert_eq!(r1.tokens, full_turn1);
    assert!(r1.kv_rollbacks > 0);
    assert!(r1.failovers.is_empty(), "{:?}", r1.failovers);
    assert!(r1.chained_rounds >= r1.rounds);

    let mut cached_prefix = prompt.clone();
    cached_prefix.extend(r1.tokens.iter().copied());
    cached_prefix.pop();
    let mut turn2_prompt = cached_prefix.clone();
    turn2_prompt.extend([11, 22]);

    let cli2 = client_node.client_with(adjust);
    let r2 = cli2
        .generate_with_cached_prefix(
            &GenerationTarget::Pipeline(route),
            session,
            &turn2_prompt,
            cached_prefix.len(),
            6,
            &drafter,
        )
        .await
        .expect("turn 2 reused session");
    assert!(
        r2.failovers.is_empty(),
        "expected zero OffsetMismatch/replay failovers on Round 1: {:?}",
        r2.failovers
    );
    assert!(r2.kv_rollbacks > 0);
    assert!(
        r2.chained_rounds >= r2.rounds,
        "direct chaining must remain enabled: chained={} rounds={}",
        r2.chained_rounds,
        r2.rounds
    );
    assert!(w0.handler_stats().chained_forwards.load(Ordering::Relaxed) > 0);

    client_node.shutdown().await;
    w1.shutdown().await;
    w0.shutdown().await;
}
