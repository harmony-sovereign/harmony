//! Optimistic execution audits over real localhost QUIC.
//!
//! Three peers serve layers `8..16`. With `--audit-rate 1.0` every decode round
//! is replayed on the two peers the client is *not* using, and a peer whose
//! activations the others cannot reproduce is quarantined:
//!
//! * a lying **primary** is banned, the round is discarded, and the session
//!   continues on an honest peer with no corrupted token;
//! * a lying **shadow** is banned without disturbing the route;
//! * with nobody lying, audits pass and quarantine nobody.
//!
//! The liar is a [`MockBackend`] wrapper that negates every other element of
//! its output. The mock verifier ignores activation values, so committed
//! tokens would be unaffected either way; what the audit protects (and the
//! test checks) is the integrity of the activations and the banning of the
//! peer that produced them.

use async_trait::async_trait;
use compute_plane::{reference_token, MockBackend};
use node_daemon::client::{synthetic_prompt, GenerationReport, GenerationTarget};
use node_daemon::orchestrator::EngineKind;
use node_daemon::{Config, NodeMode, Orchestrator};
use protocol::{InferenceEngine, SessionId, TensorPayload, VerificationResult};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

const PROMPT_LEN: usize = 16;
const TOKENS: u32 = 30;

/// Honest until its flag is set, then flips the sign of alternate outputs.
struct Liar {
    inner: MockBackend,
    lie: Arc<AtomicBool>,
}

#[async_trait]
impl InferenceEngine for Liar {
    async fn load_layer_slice(&mut self, start: u16, end: u16) -> protocol::Result<()> {
        self.inner.load_layer_slice(start, end).await
    }

    async fn forward_activations(
        &mut self,
        activations: TensorPayload,
        session: SessionId,
    ) -> protocol::Result<TensorPayload> {
        let honest = self.inner.forward_activations(activations, session).await?;
        if !self.lie.load(Ordering::Relaxed) {
            return Ok(honest);
        }
        let mut values = honest.to_f32()?;
        for v in values.iter_mut().step_by(2) {
            *v = -*v;
        }
        Ok(TensorPayload::from_f32(honest.shape.clone(), &values)
            .with_sequence_offset(honest.sequence_offset))
    }

    async fn verify_speculative_batch(
        &self,
        draft_tokens: Vec<u32>,
        activations: TensorPayload,
    ) -> protocol::Result<VerificationResult> {
        self.inner
            .verify_speculative_batch(draft_tokens, activations)
            .await
    }

    async fn evict_kv_cache(
        &mut self,
        session: SessionId,
        before_offset: u32,
    ) -> protocol::Result<()> {
        self.inner.evict_kv_cache(session, before_offset).await
    }
}

fn node_config(mode: NodeMode, layers: Option<(u16, u16)>) -> Config {
    Config {
        mode,
        layers,
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        quic_timeout_ms: 2000,
        probe_environment: false,
        contribute_ram_gb: Some(1.0),
        layer_mem_mb: 16,
        total_layers: Some(32),
        generate_tokens: 0,
        // Three intentional replicas of stage `8..16` are required so that the
        // client can audit a primary against two shadows. Overlapping manual
        // `--layers` is an explicit opt-in (`--allow-layer-overlap`); without it
        // the coordinator fails closed on the collision by design.
        allow_layer_overlap: true,
        ..Config::default()
    }
}

fn pinned(node: &Orchestrator) -> String {
    format!("{}@{}", node.peer_id(), node.local_addr().expect("addr"))
}

struct AuditSwarm {
    /// `8..16` peers, each with the switch that makes it lie.
    middle: Vec<(Orchestrator, Arc<AtomicBool>)>,
    others: Vec<Orchestrator>,
    client: Orchestrator,
}

impl AuditSwarm {
    async fn spawn(audit_rate: f64) -> AuditSwarm {
        let seed = Orchestrator::start(node_config(NodeMode::SwarmNode, Some((0, 8))))
            .await
            .expect("seed");
        let bootstrap = pinned(&seed);
        let mut others = vec![seed];

        let mut middle = Vec::new();
        for _ in 0..3 {
            let lie = Arc::new(AtomicBool::new(false));
            let mut cfg = node_config(NodeMode::SwarmNode, Some((8, 16)));
            cfg.bootstrap_peers = vec![bootstrap.clone()];
            let engine = Liar {
                inner: MockBackend::new(),
                lie: lie.clone(),
            };
            let node = Orchestrator::start_with_engine(cfg, Box::new(engine), EngineKind::Custom)
                .await
                .expect("middle peer");
            middle.push((node, lie));
        }
        for range in [(16, 24), (24, 32)] {
            let mut cfg = node_config(NodeMode::SwarmNode, Some(range));
            cfg.bootstrap_peers = vec![bootstrap.clone()];
            others.push(Orchestrator::start(cfg).await.expect("stage"));
        }

        let mut client_cfg = node_config(NodeMode::Client, None);
        client_cfg.bootstrap_peers = vec![bootstrap];
        client_cfg.audit_rate = audit_rate;
        let client = Orchestrator::start(client_cfg).await.expect("client");

        let net = client.network().clone();
        for _ in 0..200 {
            let ready = net.route_with_backups(32).is_ok_and(|stages| {
                stages
                    .iter()
                    .any(|s| s.primary.layer_range.start == 8 && s.backups.len() == 2)
            });
            if ready {
                return AuditSwarm {
                    middle,
                    others,
                    client,
                };
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        panic!("client never saw all three 8..16 peers");
    }

    /// Generate and return the route that was used for the first attempt.
    async fn generate(&self) -> (GenerationReport, Vec<String>) {
        let client = self.client.client();
        let GenerationTarget::Pipeline(route) = client
            .wait_for_target(Duration::from_secs(5))
            .await
            .expect("target")
        else {
            panic!("expected a tensor pipeline");
        };
        let ids = route.iter().map(|p| p.peer_id.clone()).collect();
        let report = client
            .generate_pipeline(
                &route,
                SessionId(21),
                &synthetic_prompt(PROMPT_LEN),
                TOKENS,
                &MockBackend::new().with_draft_miss_every(4),
            )
            .await
            .expect("generation survives a lying peer");
        (report, ids)
    }

    fn lie_switch(&self, peer: &str) -> &Arc<AtomicBool> {
        &self
            .middle
            .iter()
            .find(|(n, _)| n.peer_id() == peer)
            .expect("peer is one of the middle nodes")
            .1
    }

    async fn shutdown(self) {
        self.client.shutdown().await;
        for (node, _) in self.middle {
            node.shutdown().await;
        }
        for node in self.others {
            node.shutdown().await;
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
async fn a_lying_primary_is_quarantined_and_the_session_continues() {
    let swarm = AuditSwarm::spawn(1.0).await;
    let probe = swarm.client.client();
    let GenerationTarget::Pipeline(route) = probe
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("target")
    else {
        panic!("expected a tensor pipeline");
    };
    let liar = route[1].peer_id.clone();
    swarm.lie_switch(&liar).store(true, Ordering::Relaxed);

    let (report, _) = swarm.generate().await;
    assert_exact_tokens(&report);

    assert_eq!(report.audit_faults.len(), 1, "{}", report.summary());
    assert_eq!(report.audit_faults[0].peer, liar);
    assert!(swarm.client.network().registry().is_quarantined(&liar));
    assert_eq!(report.failovers.len(), 1);
    assert!(report.failovers[0].cause.contains("audit failed"));
    assert_eq!(report.failovers[0].replacements.len(), 1);
    assert_ne!(report.failovers[0].replacements[0], liar);
    assert!(
        swarm
            .client
            .network()
            .route(32)
            .is_ok_and(|r| r.iter().all(|p| p.peer_id != liar)),
        "the liar is out of every future route"
    );
    // After the ban every remaining round was audited and came back clean.
    assert!(report.audits >= report.rounds, "{}", report.summary());
    println!(
        "\n=== audit: lying primary {} ===\nfault: {}\n{}",
        &liar[..8],
        report.audit_faults[0].reason,
        report.summary()
    );
    swarm.shutdown().await;
}

#[tokio::test]
async fn a_lying_shadow_is_quarantined_without_disturbing_the_route() {
    let swarm = AuditSwarm::spawn(1.0).await;
    let probe = swarm.client.client();
    let GenerationTarget::Pipeline(route) = probe
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("target")
    else {
        panic!("expected a tensor pipeline");
    };
    let primary = route[1].peer_id.clone();
    let shadow = swarm
        .middle
        .iter()
        .map(|(n, _)| n.peer_id().clone())
        .find(|id| *id != primary)
        .expect("a shadow");
    swarm.lie_switch(&shadow).store(true, Ordering::Relaxed);

    let (report, _) = swarm.generate().await;
    assert_exact_tokens(&report);
    assert_eq!(report.audit_faults.len(), 1, "{}", report.summary());
    assert_eq!(report.audit_faults[0].peer, shadow);
    assert!(report.failovers.is_empty(), "no recovery was needed");
    assert!(swarm.client.network().registry().is_quarantined(&shadow));
    assert!(!swarm.client.network().registry().is_quarantined(&primary));
    swarm.shutdown().await;
}

#[tokio::test]
async fn honest_peers_pass_audits_and_audits_can_be_switched_off() {
    let audited = AuditSwarm::spawn(1.0).await;
    let (report, _) = audited.generate().await;
    assert_exact_tokens(&report);
    assert!(report.audit_faults.is_empty() && report.failovers.is_empty());
    assert_eq!(report.audits, report.rounds, "{}", report.summary());
    assert_eq!(report.chained_rounds, report.prefill_chunks);
    audited.shutdown().await;

    let unaudited = AuditSwarm::spawn(0.0).await;
    let (report, _) = unaudited.generate().await;
    assert_exact_tokens(&report);
    assert_eq!(report.audits, 0);
    unaudited.shutdown().await;
}
