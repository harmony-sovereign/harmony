//! Real-network swarm test: four independent nodes on localhost UDP/QUIC
//! sockets (`127.0.0.1:0`).
//!
//! * Node 0 is the bootstrap + client coordinator. It also hosts layers
//!   `0..8` itself (run in-process), so it is part of the pipeline.
//! * Nodes 1-3 dial Node 0 with a pinned `peer_id@addr`, auto-claim the
//!   missing slices `8..16`, `16..24`, `24..32`, and register.
//! * A speculative-decoding session then runs over real QUIC streams with
//!   INT8 block-scaled activations. The same session is repeated with FP32
//!   so the bandwidth reduction is measured, not estimated.
//!
//! `simulated_50ms_wan_*` repeats the run with a pure client and four remote
//! workers behind a simulated 50 ms WAN (`--simulate-wan-rtt-ms 50`) and
//! checks the throughput / TTFT SLOs.
//!
//! Run with `-- --nocapture` to see the latency / bandwidth numbers.

use compute_plane::{reference_token, MockBackend};
use node_daemon::client::{synthetic_prompt, GenerationReport};
use node_daemon::{Config, NodeMode, Orchestrator};
use protocol::SessionId;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

const TOTAL_LAYERS: u16 = 32;
const TARGET_TOKENS: u32 = 40;
const PROMPT_LEN: usize = 16;
const PROMPT_LAST_POS: u32 = PROMPT_LEN as u32 - 1;

fn node_config(mode: NodeMode, quantize: bool) -> Config {
    Config {
        mode,
        listen_addr: "127.0.0.1:0".into(),
        enable_quantization: quantize,
        // INT8 block-scaled activations are an explicit `--wire-quant aswt-int8`
        // opt-in; the default policy keeps loopback hops in `fp16`, which caps the
        // bandwidth cut at 50% and cannot satisfy the >70% assertions below.
        wire_quant_mode: if quantize {
            protocol::WireQuantMode::Int8
        } else {
            protocol::WireQuantMode::Fp16
        },
        wire_quant_explicit: quantize,
        ping_interval_ms: 100,
        quic_timeout_ms: 2000,
        probe_environment: false,
        // 8 layers x 16 MB = 128 MB per stage. Several simulated nodes share this
        // host's RAM-pledge ledger, so ask for a slice-sized budget instead of 1 GiB
        // (which starves the later joiners when the tests run in parallel).
        contribute_ram_gb: Some(0.25),
        layer_mem_mb: 16,
        total_layers: Some(TOTAL_LAYERS),
        generate_tokens: 0,
        ..Config::default()
    }
}

struct Swarm {
    coordinator: Orchestrator,
    workers: Vec<Orchestrator>,
}

impl Swarm {
    async fn spawn(quantize: bool) -> Swarm {
        let mut coordinator_cfg = node_config(NodeMode::Hybrid, quantize);
        coordinator_cfg.layers = Some((0, 8));
        let coordinator = Orchestrator::start(coordinator_cfg)
            .await
            .expect("coordinator starts");
        let bootstrap = format!(
            "{}@{}",
            coordinator.peer_id(),
            coordinator.local_addr().expect("addr")
        );

        let mut workers = Vec::new();
        for _ in 0..3 {
            let mut cfg = node_config(NodeMode::SwarmNode, quantize);
            cfg.bootstrap_peers = vec![bootstrap.clone()];
            cfg.auto_assign_layers = true;
            workers.push(Orchestrator::start(cfg).await.expect("worker joins"));
        }
        Swarm {
            coordinator,
            workers,
        }
    }

    async fn run(&self) -> GenerationReport {
        // Activation bytes are counted at the client, so measure the relay path
        // (a chained run hides inter-stage traffic from the client).
        let client = self.coordinator.client_with(|c| c.direct_chaining = false);
        let route = client
            .wait_for_coverage(Duration::from_secs(5))
            .await
            .expect("full coverage");
        client
            .generate_pipeline(
                &route,
                SessionId(1),
                &synthetic_prompt(PROMPT_LEN),
                TARGET_TOKENS,
                &MockBackend::new().with_draft_miss_every(3),
            )
            .await
            .expect("generation succeeds")
    }

    async fn shutdown(self) {
        for worker in self.workers {
            worker.shutdown().await;
        }
        self.coordinator.shutdown().await;
    }
}

fn spans(layers: impl IntoIterator<Item = Option<protocol::LayerRange>>) -> Vec<(u16, u16)> {
    layers
        .into_iter()
        .flatten()
        .map(|r| (r.start, r.end))
        .collect()
}

#[tokio::test]
async fn four_node_swarm_speculative_decoding_over_real_quic() {
    let started = Instant::now();
    let swarm = Swarm::spawn(true).await;
    let join_time = started.elapsed();

    // Dynamic registration + auto-claim produced the expected partition.
    assert_eq!(
        spans(swarm.workers.iter().map(Orchestrator::assigned_layers)),
        vec![(8, 16), (16, 24), (24, 32)]
    );
    let route = swarm
        .coordinator
        .network()
        .route(TOTAL_LAYERS)
        .expect("route");
    assert_eq!(
        route
            .iter()
            .map(|c| (c.layer_range.start, c.layer_range.end))
            .collect::<Vec<_>>(),
        vec![(0, 8), (8, 16), (16, 24), (24, 32)]
    );
    let mut ids: Vec<_> = std::iter::once(swarm.coordinator.peer_id())
        .chain(swarm.workers.iter().map(Orchestrator::peer_id))
        .collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 4, "four distinct cryptographic identities");

    let report = swarm.run().await;

    // End-to-end correctness: every committed token is exactly what the
    // target model emits at that position, despite injected draft misses,
    // partial acceptance and KV rollbacks.
    assert_eq!(report.tokens.len(), TARGET_TOKENS as usize);
    for (i, token) in report.tokens.iter().enumerate() {
        assert_eq!(
            *token,
            reference_token(PROMPT_LAST_POS + 1 + i as u32),
            "token {i}"
        );
    }
    assert!(
        report.kv_rollbacks > 0,
        "drafter misses must trigger KV rollback"
    );
    assert!(
        report.accepted > 0 && report.accepted < report.drafted,
        "partial acceptance"
    );
    assert!(
        report.tokens.len() as f64 / f64::from(report.rounds) > 2.0,
        "speculation must commit >2 tokens per verify round, got {} rounds",
        report.rounds
    );

    // Every remote stage saw consistent traffic: one prefill + one forward
    // per round, one eviction per rollback; the last stage verified each round.
    let expected_forwards = u64::from(report.rounds) + 1;
    for (i, worker) in swarm.workers.iter().enumerate() {
        let stats = worker.handler_stats();
        assert_eq!(
            stats.forwards.load(Ordering::Relaxed),
            expected_forwards,
            "worker {i} forwards"
        );
        assert_eq!(
            stats.evicts.load(Ordering::Relaxed),
            u64::from(report.kv_rollbacks),
            "worker {i} evicts"
        );
    }
    assert_eq!(
        swarm.workers[2]
            .handler_stats()
            .verifies
            .load(Ordering::Relaxed),
        u64::from(report.rounds)
    );

    // INT8 block-scaled compression on the wire.
    assert!(
        report.activation_reduction() > 0.70,
        "reduction {:.3}",
        report.activation_reduction()
    );

    // Live RTT measurements exist for every worker.
    for worker in &swarm.workers {
        let (latest, _smoothed) = swarm
            .coordinator
            .network()
            .peer_rtt(worker.peer_id())
            .expect("rtt measured");
        assert!(
            latest < Duration::from_millis(250),
            "loopback rtt {latest:?}"
        );
    }

    // Loopback sanity bounds (the real WAN SLOs are Phase 2).
    assert!(
        report.ttft < Duration::from_secs(2),
        "TTFT {:?}",
        report.ttft
    );
    assert!(
        report.tokens_per_sec() > 15.0,
        "{:.1} tok/s",
        report.tokens_per_sec()
    );

    println!("\n=== INT8 swarm (4 nodes, real QUIC on 127.0.0.1) ===");
    println!("join + auto-claim for 4 nodes: {join_time:.1?}");
    println!("{}", report.summary());
    println!(
        "mean round latency {:.1?}, QUIC bytes (sent+received by coordinator) {}",
        report.mean_round_latency(),
        report.transport_bytes
    );

    // Clean shutdown: bounded, and nothing is left listening.
    let addr = swarm.workers[0].local_addr().expect("addr");
    let peer = swarm.workers[0].peer_id().clone();
    let t = Instant::now();
    tokio::time::timeout(Duration::from_secs(10), swarm.shutdown())
        .await
        .expect("shutdown completes");
    println!("shutdown: {:.1?}", t.elapsed());

    let mut late = node_config(NodeMode::Client, true);
    late.quic_timeout_ms = 500;
    late.bootstrap_peers = vec![format!("{peer}@{addr}")];
    let err = Orchestrator::start(late)
        .await
        .err()
        .expect("dead bootstrap must fail");
    assert!(err.to_string().contains("bootstrap"), "{err}");
}

#[tokio::test]
async fn int8_cuts_real_quic_bytes_versus_fp32_with_identical_output() {
    let int8_swarm = Swarm::spawn(true).await;
    let int8 = int8_swarm.run().await;
    int8_swarm.shutdown().await;

    let fp32_swarm = Swarm::spawn(false).await;
    let fp32 = fp32_swarm.run().await;
    fp32_swarm.shutdown().await;

    assert_eq!(
        int8.tokens, fp32.tokens,
        "quantization must not change accepted tokens"
    );
    assert_eq!((int8.rounds, int8.accepted), (fp32.rounds, fp32.accepted));
    assert_eq!(fp32.activation_reduction(), 0.0);

    let activation_cut =
        1.0 - int8.activation_bytes_wire as f64 / fp32.activation_bytes_wire as f64;
    let transport_cut = 1.0 - int8.transport_bytes as f64 / fp32.transport_bytes as f64;
    println!("\n=== bandwidth: INT8 vs FP32 over real QUIC ===");
    println!(
        "activation bytes: INT8 {} vs FP32 {} -> {:.1}% less",
        int8.activation_bytes_wire,
        fp32.activation_bytes_wire,
        activation_cut * 100.0
    );
    println!(
        "total QUIC bytes: INT8 {} vs FP32 {} -> {:.1}% less",
        int8.transport_bytes,
        fp32.transport_bytes,
        transport_cut * 100.0
    );
    println!("FP32 run: {}", fp32.summary());

    assert!(activation_cut > 0.70, "activation cut {activation_cut:.3}");
    assert!(
        transport_cut > 0.60,
        "measured transport cut {transport_cut:.3}"
    );
}

/// Decided swarm policy: disjoint active slices with `Standby(AllLayersCovered)`
/// redundancy is the default for `--layers auto`. Active overlapping replicas are an
/// explicit `--allow-layer-overlap` opt-in (covered by
/// `hardware_planner_and_telemetry_swarm::scenario_1_two_gpu_hot_path_excludes_cpu_standby_and_promotes_on_gpu_failure`,
/// where a CPU worker and a GPU worker both serve `[0, 12)`).
#[tokio::test]
async fn auto_assign_parks_late_joiner_in_standby_and_still_rejects_too_small_budgets() {
    let swarm = Swarm::spawn(true).await;
    let bootstrap = format!(
        "{}@{}",
        swarm.coordinator.peer_id(),
        swarm.coordinator.local_addr().expect("addr")
    );

    // The swarm already covers every layer. The coordinator owns the plan and keeps
    // stage slices disjoint, so a late `--layers auto` peer is accepted as a healthy
    // standby replica (promoted when an active stage fails) instead of being handed
    // a duplicate slice or refused outright.
    let mut late = node_config(NodeMode::SwarmNode, true);
    late.bootstrap_peers = vec![bootstrap.clone()];
    late.auto_assign_layers = true;
    late.rebalance_on_join = false;
    let late = Orchestrator::start(late)
        .await
        .expect("full swarm accepts a standby contributor");
    assert_eq!(
        late.assigned_layers(),
        None,
        "a converged swarm parks the late joiner in standby instead of double-serving a slice"
    );
    assert!(
        swarm
            .coordinator
            .network()
            .registry()
            .registered()
            .iter()
            .any(|p| p.peer_id == *late.peer_id()),
        "the standby contributor must stay registered with the coordinator"
    );
    late.shutdown().await;

    swarm.shutdown().await;

    // A tiny pledge cannot hold even one layer.
    let coordinator = Orchestrator::start(node_config(NodeMode::Client, true))
        .await
        .expect("starts");
    let mut tiny = node_config(NodeMode::SwarmNode, true);
    tiny.bootstrap_peers = vec![format!(
        "{}@{}",
        coordinator.peer_id(),
        coordinator.local_addr().expect("addr")
    )];
    tiny.auto_assign_layers = true;
    tiny.contribute_ram_gb = Some(0.001); // ~1 MB vs 16 MB per layer
    let err = Orchestrator::start(tiny).await.err().expect("too small");
    assert!(err.to_string().contains("could not auto-assign"), "{err}");
    coordinator.shutdown().await;
}

#[tokio::test]
async fn dead_stage_fails_within_the_hop_timeout_instead_of_hanging() {
    let mut swarm = Swarm::spawn(true).await;
    let client = swarm.coordinator.client();
    let route = client
        .wait_for_coverage(Duration::from_secs(5))
        .await
        .expect("coverage");

    // Kill the middle stage after the route was computed.
    swarm.workers.remove(1).shutdown().await;

    let started = Instant::now();
    let outcome = tokio::time::timeout(
        Duration::from_secs(10),
        client.generate_pipeline(
            &route,
            SessionId(7),
            &synthetic_prompt(PROMPT_LEN),
            10,
            &MockBackend::new(),
        ),
    )
    .await
    .expect("must not hang");
    let err = outcome.expect_err("generation through a dead stage fails");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "took {:?}",
        started.elapsed()
    );
    println!("dead stage surfaced as: {err:#}");

    swarm.shutdown().await;
}

/// A pure client (no local layers) plus `workers` remote nodes that
/// auto-claim 8-layer slices, all behind a simulated WAN on the client side.
struct WanSwarm {
    client: Orchestrator,
    workers: Vec<Orchestrator>,
}

impl WanSwarm {
    async fn spawn(rtt_ms: u64, jitter_ms: u64) -> WanSwarm {
        let mut cfg = node_config(NodeMode::Client, true);
        cfg.simulate_wan_rtt_ms = rtt_ms;
        cfg.simulate_wan_jitter_ms = jitter_ms;
        cfg.quic_timeout_ms = 5000;
        let client = Orchestrator::start(cfg).await.expect("client starts");
        let bootstrap = format!(
            "{}@{}",
            client.peer_id(),
            client.local_addr().expect("addr")
        );

        let mut workers = Vec::new();
        for _ in 0..4 {
            let mut cfg = node_config(NodeMode::SwarmNode, true);
            cfg.bootstrap_peers = vec![bootstrap.clone()];
            cfg.auto_assign_layers = true;
            workers.push(Orchestrator::start(cfg).await.expect("worker joins"));
        }
        WanSwarm { client, workers }
    }

    async fn run(&self, draft_k: u32, tokens: u32, session: u64) -> GenerationReport {
        // This benchmark measures the hub-relay path; chaining has its own test.
        let client = self.client.client_with(|c| {
            c.draft_k = draft_k;
            c.direct_chaining = false;
        });
        let route = client
            .wait_for_coverage(Duration::from_secs(10))
            .await
            .expect("coverage");
        assert_eq!(route.len(), 4);
        client
            .generate_pipeline(
                &route,
                SessionId(session),
                &synthetic_prompt(PROMPT_LEN),
                tokens,
                &MockBackend::new().with_draft_miss_every(4),
            )
            .await
            .expect("generation succeeds")
    }

    async fn shutdown(self) {
        for worker in self.workers {
            worker.shutdown().await;
        }
        self.client.shutdown().await;
    }
}

#[tokio::test]
async fn simulated_50ms_wan_meets_the_throughput_and_ttft_slos() {
    let swarm = WanSwarm::spawn(50, 10).await;

    // The simulator shows up in the measured RTT the router sees.
    tokio::time::sleep(Duration::from_millis(300)).await;
    for worker in &swarm.workers {
        let (_, smoothed) = swarm
            .client
            .network()
            .peer_rtt(worker.peer_id())
            .expect("rtt measured");
        assert!(
            smoothed >= Duration::from_millis(40) && smoothed < Duration::from_millis(100),
            "smoothed rtt {smoothed:?}"
        );
    }

    let baseline = swarm.run(1, 20, 101).await; // K = 1: no useful speculation
    let k5 = swarm.run(5, TARGET_TOKENS, 105).await;
    let k8 = swarm.run(8, TARGET_TOKENS, 108).await;

    // Correctness is unaffected by the delay.
    for (report, n) in [(&baseline, 20), (&k5, 40), (&k8, 40)] {
        assert_eq!(report.tokens.len(), n);
        for (i, token) in report.tokens.iter().enumerate() {
            assert_eq!(
                *token,
                reference_token(PROMPT_LAST_POS + 1 + i as u32),
                "token {i}"
            );
        }
        assert!(report.activation_reduction() > 0.70);
    }

    println!("\n=== simulated WAN: 50 ms RTT +/-10 ms jitter, 4 remote stages, INT8 ===");
    for (name, r) in [
        ("K=1 (no speculation)", &baseline),
        ("K=5", &k5),
        ("K=8", &k8),
    ] {
        println!(
            "{name:<22} {:>5.1} tok/s  TTFT {:>7.1?}  mean round {:>7.1?}  {} rounds, {:.0}% accepted, {} rollbacks",
            r.tokens_per_sec(),
            r.ttft,
            r.mean_round_latency(),
            r.rounds,
            r.acceptance_rate() * 100.0,
            r.kv_rollbacks
        );
    }
    println!(
        "speculation speedup over K=1: K=5 {:.1}x, K=8 {:.1}x",
        k5.tokens_per_sec() / baseline.tokens_per_sec(),
        k8.tokens_per_sec() / baseline.tokens_per_sec()
    );

    // SLOs from ARCHITECTURE.md: >= 15 tok/s and TTFT < 2.0 s over WAN. Each
    // round costs 5 sequential 50 ms hops (4 stages + verify) because the client
    // relays every stage, so K = 5 only just reaches 15 tok/s while K = 8 clears
    // it with room to spare. The hard SLO is asserted on K = 8; K = 5 only gets a
    // regression floor so a loaded CI machine cannot flake the test.
    assert!(
        k8.tokens_per_sec() >= 15.0,
        "K=8: {:.1} tok/s",
        k8.tokens_per_sec()
    );
    assert!(
        k5.tokens_per_sec() >= 12.0,
        "K=5: {:.1} tok/s",
        k5.tokens_per_sec()
    );
    for r in [&baseline, &k5, &k8] {
        assert!(r.ttft < Duration::from_secs(2), "TTFT {:?}", r.ttft);
    }
    // Without speculation the same network misses the target: that is the point of drafting.
    assert!(
        baseline.tokens_per_sec() < 15.0,
        "{:.1}",
        baseline.tokens_per_sec()
    );
    assert!(k5.tokens_per_sec() > baseline.tokens_per_sec() * 1.8);

    swarm.shutdown().await;
}
