//! Churn: losing a pipeline stage (or a whole-model peer) mid-generation must
//! not drop the session or corrupt a single token.
//!
//! Real localhost QUIC, five stage nodes: `0..8`, two peers for `8..16` (one
//! is a warm standby), `16..24`, `24..32`, plus a pure client. After the
//! client has committed a few rounds the peer it is *actually using* for
//! `8..16` is shut down (a graceful QUIC close, as on process exit; a silent
//! crash is only noticed after the idle timeout, which these tests do not
//! cover). The client must find the standby, rebuild its KV state by replaying
//! the committed context, and finish with exactly the tokens an uninterrupted
//! run would produce.
//!
//! Run with `-- --nocapture` to see the recovery numbers.

use async_trait::async_trait;
use compute_plane::{reference_token, MockBackend};
use node_daemon::client::{synthetic_prompt, GenerationReport, GenerationTarget};
use node_daemon::orchestrator::EngineKind;
use node_daemon::{Config, NodeMode, Orchestrator};
use protocol::{DraftGenerator, SessionId};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;
use tokio::sync::Mutex;

const PROMPT_LEN: usize = 16;
const TOKENS: u32 = 40;
/// ARCHITECTURE.md failover target.
const FAILOVER_BUDGET: Duration = Duration::from_millis(1500);

fn node_config(mode: NodeMode) -> Config {
    Config {
        mode,
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        quic_timeout_ms: 2000,
        quic_idle_timeout_ms: 1000,
        quic_keep_alive_ms: 200,
        probe_environment: false,
        contribute_ram_gb: Some(1.0),
        layer_mem_mb: 16,
        total_layers: Some(32),
        generate_tokens: 0,
        audit_rate: 0.0,
        // Warm standby/replica peers intentionally serve the same `8..16`
        // slice; overlapping manual `--layers` is an explicit opt-in
        // (`--allow-layer-overlap`), otherwise the coordinator fails closed.
        allow_layer_overlap: true,
        ..Config::default()
    }
}

fn pinned(node: &Orchestrator) -> String {
    format!("{}@{}", node.peer_id(), node.local_addr().expect("addr"))
}

async fn wait_until(what: &str, mut cond: impl FnMut() -> bool) {
    for _ in 0..200 {
        if cond() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("timed out waiting for: {what}");
}

/// Shuts one node down right before the n-th draft, i.e. between two rounds.
struct KillAtRound {
    inner: MockBackend,
    rounds: AtomicU32,
    at: u32,
    victim: Mutex<Option<Orchestrator>>,
}

#[async_trait]
impl DraftGenerator for KillAtRound {
    async fn draft(&self, context: &[u32], k: u32) -> protocol::Result<Vec<u32>> {
        let round = self.rounds.fetch_add(1, Ordering::Relaxed) + 1;
        if round == self.at {
            if let Some(victim) = self.victim.lock().await.take() {
                victim.shutdown().await;
            }
        }
        self.inner.draft(context, k).await
    }
}

struct StageSwarm {
    /// Every stage node; index 0 is the seed.
    nodes: Vec<Orchestrator>,
    client: Orchestrator,
}

impl StageSwarm {
    /// `middle` peers serve `8..16`; with two or more the extras are standbys.
    async fn spawn(middle: usize, chain: bool) -> StageSwarm {
        let mut seed_cfg = node_config(NodeMode::SwarmNode);
        seed_cfg.layers = Some((0, 8));
        let seed = Orchestrator::start(seed_cfg).await.expect("seed");
        let bootstrap = pinned(&seed);
        let mut nodes = vec![seed];

        let mut ranges = vec![(8, 16); middle];
        ranges.extend([(16, 24), (24, 32)]);
        for (start, end) in ranges {
            let mut cfg = node_config(NodeMode::SwarmNode);
            cfg.layers = Some((start, end));
            cfg.bootstrap_peers = vec![bootstrap.clone()];
            nodes.push(Orchestrator::start(cfg).await.expect("stage node"));
        }

        let mut client_cfg = node_config(NodeMode::Client);
        client_cfg.bootstrap_peers = vec![bootstrap];
        client_cfg.direct_chaining = chain;
        let client = Orchestrator::start(client_cfg).await.expect("client");

        // Wait for the whole mesh, standbys included, to be visible.
        let net = client.network().clone();
        wait_until("client sees every stage and standby", || {
            net.route_with_backups(32).is_ok_and(|stages| {
                stages
                    .iter()
                    .any(|s| s.backups.len() + 1 >= middle && s.primary.layer_range.start == 8)
            })
        })
        .await;
        StageSwarm { nodes, client }
    }

    async fn shutdown(self) {
        self.client.shutdown().await;
        for node in self.nodes {
            node.shutdown().await;
        }
    }
}

fn assert_exact_tokens(report: &GenerationReport) {
    assert_eq!(report.tokens.len(), TOKENS as usize);
    for (i, token) in report.tokens.iter().enumerate() {
        assert_eq!(
            *token,
            reference_token(PROMPT_LEN as u32 + i as u32),
            "token {i} differs from an uninterrupted run"
        );
    }
}

async fn kill_a_stage_mid_generation(chain: bool) {
    let mut swarm = StageSwarm::spawn(2, chain).await;
    let client = swarm.client.client_with(|c| c.draft_k = 5);

    let GenerationTarget::Pipeline(route) = client
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("target")
    else {
        panic!("expected a tensor pipeline");
    };
    let victim_id = route[1].peer_id.clone();
    let standby_id = swarm.nodes[1..3]
        .iter()
        .map(|n| n.peer_id().clone())
        .find(|id| *id != victim_id)
        .expect("standby node");
    let victim_at = swarm
        .nodes
        .iter()
        .position(|n| *n.peer_id() == victim_id)
        .expect("the routed middle stage is one of ours");
    let victim = swarm.nodes.remove(victim_at);
    let standby_forwards = swarm
        .nodes
        .iter()
        .find(|n| *n.peer_id() == standby_id)
        .expect("standby")
        .handler_stats();

    let drafter = KillAtRound {
        inner: MockBackend::new().with_draft_miss_every(4),
        rounds: AtomicU32::new(0),
        at: 4,
        victim: Mutex::new(Some(victim)),
    };
    let report = client
        .generate_pipeline(
            &route,
            SessionId(7),
            &synthetic_prompt(PROMPT_LEN),
            TOKENS,
            &drafter,
        )
        .await
        .expect("the session survives the loss of a stage");

    assert_exact_tokens(&report);
    assert_eq!(report.failovers.len(), 1, "{}", report.summary());
    let event = &report.failovers[0];
    assert_eq!(event.failed, vec![victim_id.clone()]);
    assert_eq!(event.replacements, vec![standby_id.clone()]);
    assert!(event.replayed_tokens >= 10, "{event:?}");
    assert!(
        event.recovered_in < FAILOVER_BUDGET,
        "recovery took {:?}",
        event.recovered_in
    );
    assert!(
        standby_forwards.forwards.load(Ordering::Relaxed) > 0,
        "the standby served the rest of the session"
    );
    assert!(
        report.kv_rollbacks > 0,
        "rollbacks still work after failover"
    );

    println!(
        "\n=== churn ({}): stage {} dropped after round 3 ===\n\
         recovered in {:.1?} (budget {:?}), {} committed tokens replayed through the standby\n{}",
        if chain {
            "direct chaining"
        } else {
            "hub relay"
        },
        &victim_id[..8],
        event.recovered_in,
        FAILOVER_BUDGET,
        event.replayed_tokens,
        report.summary()
    );
    swarm.shutdown().await;
}

#[tokio::test]
async fn losing_a_stage_mid_generation_fails_over_with_direct_chaining() {
    kill_a_stage_mid_generation(true).await;
}

#[tokio::test]
async fn losing_a_stage_mid_generation_fails_over_through_the_relay() {
    kill_a_stage_mid_generation(false).await;
}

#[tokio::test]
async fn generation_fails_cleanly_when_no_standby_exists() {
    let mut swarm = StageSwarm::spawn(1, true).await;
    let client = swarm
        .client
        .client_with(|c| c.recovery_wait = Duration::from_millis(400));
    let GenerationTarget::Pipeline(route) = client
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("target")
    else {
        panic!("expected a tensor pipeline");
    };
    let victim = swarm.nodes.remove(1);
    assert_eq!(*victim.peer_id(), route[1].peer_id);
    let drafter = KillAtRound {
        inner: MockBackend::new(),
        rounds: AtomicU32::new(0),
        at: 2,
        victim: Mutex::new(Some(victim)),
    };

    let started = std::time::Instant::now();
    let err = client
        .generate_pipeline(
            &route,
            SessionId(8),
            &synthetic_prompt(PROMPT_LEN),
            TOKENS,
            &drafter,
        )
        .await
        .expect_err("nothing can host layers 8..16 any more");
    let text = format!("{err:#}");
    assert!(text.contains("failover impossible"), "{text}");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "gave up promptly, took {:?}",
        started.elapsed()
    );
    swarm.shutdown().await;
}

#[tokio::test]
async fn whole_model_peer_loss_switches_to_another_peer() {
    // Seed + two whole-model token workers + a client.
    let mut seed_cfg = node_config(NodeMode::SwarmNode);
    seed_cfg.layers = Some((0, 32));
    let seed = Orchestrator::start_with_engine(
        seed_cfg,
        Box::new(MockBackend::new().with_reference_target()),
        EngineKind::WholeModel,
    )
    .await
    .expect("seed");
    let bootstrap = pinned(&seed);

    let mut nodes = vec![seed];
    for _ in 0..2 {
        let mut cfg = node_config(NodeMode::SwarmNode);
        cfg.bootstrap_peers = vec![bootstrap.clone()];
        nodes.push(
            Orchestrator::start_with_engine(
                cfg,
                Box::new(MockBackend::new().with_reference_target()),
                EngineKind::WholeModel,
            )
            .await
            .expect("whole-model worker"),
        );
    }
    let mut client_cfg = node_config(NodeMode::Client);
    client_cfg.bootstrap_peers = vec![bootstrap];
    let client_node = Orchestrator::start(client_cfg).await.expect("client");
    let net = client_node.network().clone();
    wait_until("client sees three whole-model peers", || {
        net.registry()
            .registered()
            .iter()
            .filter(|c| c.layer_range.end == 32)
            .count()
            == 3
    })
    .await;

    let client = client_node.client();
    let GenerationTarget::WholeModel(peer) = client
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("target")
    else {
        panic!("expected a whole-model peer");
    };
    let at = nodes
        .iter()
        .position(|n| *n.peer_id() == peer.peer_id)
        .expect("chosen peer is ours");
    let victim = nodes.remove(at);
    let drafter = KillAtRound {
        inner: MockBackend::new().with_draft_miss_every(4),
        rounds: AtomicU32::new(0),
        at: 4,
        victim: Mutex::new(Some(victim)),
    };
    let report = client
        .generate_whole_model(
            &peer,
            SessionId(9),
            &synthetic_prompt(PROMPT_LEN),
            TOKENS,
            &drafter,
        )
        .await
        .expect("the session survives the loss of its verifier");

    assert_exact_tokens(&report);
    assert_eq!(report.failovers.len(), 1, "{}", report.summary());
    let event = &report.failovers[0];
    assert_eq!(event.failed, vec![peer.peer_id.clone()]);
    assert_ne!(event.replacements[0], peer.peer_id);
    assert!(
        event.recovered_in < FAILOVER_BUDGET,
        "{:?}",
        event.recovered_in
    );
    println!(
        "\n=== churn (whole-model): verifier dropped after round 3 ===\nrecovered in {:.1?}\n{}",
        event.recovered_in,
        report.summary()
    );

    client_node.shutdown().await;
    for node in nodes {
        node.shutdown().await;
    }
}

/// Draft model that kills a node silently right before round `at`, and notes
/// when decoding resumes (the first draft request after the crash).
struct CrashAtRound {
    inner: compute_plane::CandleDrafter,
    rounds: AtomicU32,
    at: u32,
    victim: Mutex<Option<Orchestrator>>,
    crashed_at: Mutex<Option<std::time::Instant>>,
    resumed_at: Mutex<Option<std::time::Instant>>,
}

#[async_trait]
impl DraftGenerator for CrashAtRound {
    async fn draft(&self, context: &[u32], k: u32) -> protocol::Result<Vec<u32>> {
        let round = self.rounds.fetch_add(1, Ordering::Relaxed) + 1;
        if round == self.at {
            if let Some(victim) = self.victim.lock().await.take() {
                *self.crashed_at.lock().await = Some(std::time::Instant::now());
                victim.simulate_crash();
            }
        } else if self.crashed_at.lock().await.is_some() {
            let mut resumed = self.resumed_at.lock().await;
            if resumed.is_none() {
                *resumed = Some(std::time::Instant::now());
            }
        }
        self.inner.draft(context, k).await
    }
}

fn candle_engine() -> Box<dyn protocol::InferenceEngine> {
    Box::new(
        compute_plane::CandleSliceBackend::from_tiny_config(compute_plane::CandleConfig::tiny(), 7)
            .expect("tiny model"),
    )
}

/// A real transformer pipeline (real per-stage KV caches) with two replicas of
/// layers 8..16; the replica in use is killed *silently* mid-generation.
async fn silent_crash_mid_generation(chain: bool) {
    let mut nodes = Vec::new();
    let mut ranges = vec![(0u16, 8u16), (8, 16), (8, 16), (16, 24), (24, 32)];
    for (start, end) in ranges.drain(..) {
        let mut cfg = node_config(NodeMode::SwarmNode);
        cfg.layers = Some((start, end));
        if let Some(seed) = nodes.first() {
            cfg.bootstrap_peers = vec![pinned(seed)];
        }
        nodes.push(
            Orchestrator::start_with_engine(cfg, candle_engine(), EngineKind::Candle)
                .await
                .expect("stage"),
        );
    }
    let mut client_cfg = node_config(NodeMode::Client);
    client_cfg.bootstrap_peers = vec![pinned(&nodes[0])];
    client_cfg.direct_chaining = chain;
    let client_node = Orchestrator::start(client_cfg).await.expect("client");
    let net = client_node.network().clone();
    wait_until("client sees both replicas of 8..16", || {
        net.route_with_backups(32).is_ok_and(|stages| {
            stages
                .iter()
                .any(|s| s.primary.layer_range.start == 8 && !s.backups.is_empty())
        })
    })
    .await;

    let client = client_node.client();
    let GenerationTarget::Pipeline(route) = client
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("target")
    else {
        panic!("expected a tensor pipeline");
    };
    let drafter = |at: u32, victim: Option<Orchestrator>| CrashAtRound {
        inner: compute_plane::CandleDrafter::from_tiny_config(
            compute_plane::CandleConfig::tiny(),
            7,
        )
        .expect("drafter")
        .with_miss_every(4),
        rounds: AtomicU32::new(0),
        at,
        victim: Mutex::new(victim),
        crashed_at: Mutex::new(None),
        resumed_at: Mutex::new(None),
    };

    // Uninterrupted run: the tokens a crash must not change.
    let baseline = client
        .generate_pipeline(
            &route,
            SessionId(60),
            &synthetic_prompt(PROMPT_LEN),
            TOKENS,
            &drafter(u32::MAX, None),
        )
        .await
        .expect("baseline run");

    let victim_id = route[1].peer_id.clone();
    let standby_id = nodes[1..3]
        .iter()
        .map(|n| n.peer_id().clone())
        .find(|id| *id != victim_id)
        .expect("standby");
    let at = nodes
        .iter()
        .position(|n| *n.peer_id() == victim_id)
        .expect("the routed middle stage is one of ours");
    let crash = drafter(4, Some(nodes.remove(at)));
    let report = client
        .generate_pipeline(
            &route,
            SessionId(61),
            &synthetic_prompt(PROMPT_LEN),
            TOKENS,
            &crash,
        )
        .await
        .expect("the session survives a silent crash");

    assert_eq!(report.tokens, baseline.tokens, "no token changed");
    assert_eq!(report.failovers.len(), 1, "{}", report.summary());
    let event = &report.failovers[0];
    assert_eq!(event.failed, vec![victim_id.clone()]);
    assert_eq!(event.replacements, vec![standby_id]);

    let crashed = crash.crashed_at.lock().await.expect("crash happened");
    let resumed = crash.resumed_at.lock().await.expect("decoding resumed");
    let stall = resumed.duration_since(crashed);
    assert!(
        stall < FAILOVER_BUDGET,
        "crash to resumed decoding took {stall:?}"
    );
    assert!(
        stall > Duration::from_millis(500),
        "no CONNECTION_CLOSE was sent, so detection must have waited for the idle timeout ({stall:?})"
    );
    println!(
        "\n=== silent crash ({}): node {} blackholed after round 3 ===\n\
         crash -> decoding resumed in {} ms (budget {:?}); error surfaced -> pipeline rebuilt in {:.0?}, \
         {} committed tokens replayed into the standby's real KV cache\n{}",
        if chain { "direct chaining" } else { "hub relay" },
        &victim_id[..8],
        stall.as_millis(),
        FAILOVER_BUDGET,
        event.recovered_in,
        event.replayed_tokens,
        report.summary()
    );

    client_node.shutdown().await;
    for node in nodes {
        node.shutdown().await;
    }
}

#[tokio::test]
async fn silent_crash_fails_over_within_budget_with_direct_chaining() {
    silent_crash_mid_generation(true).await;
}

#[tokio::test]
async fn silent_crash_fails_over_within_budget_through_the_relay() {
    silent_crash_mid_generation(false).await;
}
