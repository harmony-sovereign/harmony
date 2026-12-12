//! Integration test for Phase 5 confidence-gated early exit across a
//! two-stage WAN pipeline with downstream KV catch-up synchronization.

use compute_plane::MockBackend;
use node_daemon::client::{synthetic_prompt, ClientConfig, GenerationTarget};
use node_daemon::orchestrator::EngineKind;
use node_daemon::{Config, NodeMode, Orchestrator};
use protocol::SessionId;
use std::sync::atomic::Ordering;
use std::time::Duration;

fn pinned(node: &Orchestrator) -> String {
    format!("{}@{}", node.peer_id(), node.local_addr().expect("addr"))
}

#[tokio::test]
async fn test_early_exit_skips_downstream_wan_stage_and_syncs_kv_on_catchup() {
    let stage0_engine = MockBackend::new()
        .with_reference_target()
        .with_mock_early_exit_alternating(0.95, 0.20);
    let stage0 = Orchestrator::start_with_engine(
        Config {
            mode: NodeMode::SwarmNode,
            layers: Some((0, 16)),
            listen_addr: "127.0.0.1:0".into(),
            total_layers: Some(32),
            layer_mem_mb: 16,
            probe_environment: false,
            generate_tokens: 0,
            ..Config::default()
        },
        Box::new(stage0_engine),
        EngineKind::Mock,
    )
    .await
    .expect("stage0");

    let stage1_engine = MockBackend::new().with_reference_target();
    let stage1 = Orchestrator::start_with_engine(
        Config {
            mode: NodeMode::SwarmNode,
            layers: Some((16, 32)),
            listen_addr: "127.0.0.1:0".into(),
            bootstrap_peers: vec![pinned(&stage0)],
            total_layers: Some(32),
            layer_mem_mb: 16,
            simulate_wan_rtt_ms: 60,
            quic_timeout_ms: 5000,
            probe_environment: false,
            generate_tokens: 0,
            ..Config::default()
        },
        Box::new(stage1_engine),
        EngineKind::Mock,
    )
    .await
    .expect("stage1");

    let client_node = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        bootstrap_peers: vec![pinned(&stage0)],
        total_layers: Some(32),
        simulate_wan_rtt_ms: 60,
        quic_timeout_ms: 5000,
        early_exit_threshold: 0.85,
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("client");

    let client = client_node.client_with(|c: &mut ClientConfig| {
        c.early_exit_threshold = 0.85;
        c.draft_k = 3;
        c.adaptive_draft = false;
    });
    let target = client
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("pipeline route");
    assert!(matches!(target, GenerationTarget::Pipeline(_)));

    let drafter = MockBackend::new();
    let prompt = synthetic_prompt(4);
    let report = client
        .generate(&target, SessionId(55), &prompt, 20, &drafter)
        .await
        .expect("early-exit generation succeeds");

    assert_eq!(report.tokens.len(), 20);
    assert!(
        report.failovers.is_empty(),
        "expected zero OffsetMismatch or failover errors, got {:?}",
        report.failovers
    );
    let s0_forwards = stage0.handler_stats().forwards.load(Ordering::Relaxed);
    let s1_forwards = stage1.handler_stats().forwards.load(Ordering::Relaxed);
    assert!(
        s1_forwards < s0_forwards,
        "expected stage1 forwards ({s1_forwards}) < stage0 forwards ({s0_forwards})"
    );
    let s1_tokens = stage1
        .handler_stats()
        .tokens_processed
        .load(Ordering::Relaxed);
    assert!(
        s1_tokens >= 18,
        "expected stage1 tokens_processed ({s1_tokens}) to catch up cleanly on full-depth rounds"
    );
    assert!(
        report.early_exits > 0,
        "expected report.early_exits > 0, got {}",
        report.early_exits
    );
    assert_eq!(report.last_early_exit_layer, Some(16));

    client_node.shutdown().await;
    stage1.shutdown().await;
    stage0.shutdown().await;
}
