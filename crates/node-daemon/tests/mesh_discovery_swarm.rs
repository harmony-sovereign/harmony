//! Mesh discovery and execution-mode isolation over real localhost QUIC.
//!
//! * A client that dials *only* a seed discovers every other stage through
//!   peer exchange, connects to it directly, and completes a full `0..32`
//!   forward/verify cycle over QUIC.
//! * Whole-model token workers and tensor-slice stages share a swarm without
//!   ever being mixed into each other's routes.

use compute_plane::{reference_token, MockBackend};
use node_daemon::client::{synthetic_prompt, GenerationTarget};
use node_daemon::orchestrator::EngineKind;
use node_daemon::{Config, NodeMode, Orchestrator};
use protocol::{ExecutionMode, SessionId};
use std::sync::atomic::Ordering;
use std::time::Duration;

const PROMPT_LEN: usize = 16;

fn node_config(mode: NodeMode) -> Config {
    Config {
        mode,
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        quic_timeout_ms: 2000,
        probe_environment: false,
        contribute_ram_gb: Some(1.0),
        layer_mem_mb: 16,
        total_layers: Some(32),
        generate_tokens: 0,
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

#[tokio::test]
async fn client_discovers_every_stage_through_one_seed_and_runs_a_full_cycle() {
    // Node A (0..16) is the seed.
    let mut a_cfg = node_config(NodeMode::SwarmNode);
    a_cfg.layers = Some((0, 16));
    let a = Orchestrator::start(a_cfg).await.expect("A starts");

    // Node B (16..32) dials A.
    let mut b_cfg = node_config(NodeMode::SwarmNode);
    b_cfg.layers = Some((16, 32));
    b_cfg.bootstrap_peers = vec![pinned(&a)];
    let b = Orchestrator::start(b_cfg).await.expect("B starts");

    // Node C (client) is told about A and *only* A.
    let mut c_cfg = node_config(NodeMode::Client);
    c_cfg.bootstrap_peers = vec![pinned(&a)];
    let c = Orchestrator::start(c_cfg).await.expect("C starts");
    assert_eq!(c.network().bootstrap_peers().len(), 1);

    let client = c.client_with(|cfg| {
        cfg.draft_k = 5;
        cfg.adaptive_draft = true;
    });
    let route = client
        .wait_for_coverage(Duration::from_secs(10))
        .await
        .expect("C discovers B and covers 0..32");
    assert_eq!(
        route
            .iter()
            .map(|p| (p.layer_range.start, p.layer_range.end))
            .collect::<Vec<_>>(),
        vec![(0, 16), (16, 32)]
    );
    assert_eq!(&route[0].peer_id, a.peer_id());
    assert_eq!(&route[1].peer_id, b.peer_id());

    // B was never in C's bootstrap list, yet C holds a direct QUIC link to it.
    assert!(!c.network().bootstrap_peers().contains(b.peer_id()));
    assert!(c.network().transport().is_connected(b.peer_id()));
    assert!(c.network().mesh_peers().contains(b.peer_id()));
    // The discovered record is authoritative: it carries B's real dialable address.
    assert_eq!(
        route[1].listen_addr,
        b.local_addr().expect("addr").to_string()
    );
    assert!(
        c.network().peer_rtt(b.peer_id()).is_some(),
        "RTT to the discovered peer is measured"
    );

    // Full forward/verify cycle across both stages, directly over QUIC.
    let report = client
        .generate_pipeline(
            &route,
            SessionId(1),
            &synthetic_prompt(PROMPT_LEN),
            24,
            &MockBackend::new().with_draft_miss_every(3),
        )
        .await
        .expect("generation across discovered peers");
    for (i, token) in report.tokens.iter().enumerate() {
        assert_eq!(
            *token,
            reference_token(PROMPT_LEN as u32 + i as u32),
            "token {i}"
        );
    }
    assert!(report.kv_rollbacks > 0 && report.accepted > 0);
    let expected_forwards = u64::from(report.rounds) + 1;
    assert_eq!(
        a.handler_stats().forwards.load(Ordering::Relaxed),
        expected_forwards
    );
    assert_eq!(
        b.handler_stats().forwards.load(Ordering::Relaxed),
        expected_forwards
    );
    assert_eq!(
        b.handler_stats().verifies.load(Ordering::Relaxed),
        u64::from(report.rounds)
    );
    assert_eq!(
        a.handler_stats().verifies.load(Ordering::Relaxed),
        0,
        "only the last stage verifies"
    );

    println!(
        "\n=== mesh: C -> seed A only, discovered B ===\n{}",
        report.summary()
    );

    for node in [c, b, a] {
        node.shutdown().await;
    }
}

#[tokio::test]
async fn token_and_tensor_peers_share_a_swarm_without_mixing() {
    // Seed + tensor stage hosting the whole 32 layers.
    let mut tensor_cfg = node_config(NodeMode::SwarmNode);
    tensor_cfg.layers = Some((0, 32));
    let tensor = Orchestrator::start(tensor_cfg).await.expect("tensor node");

    // A whole-model token worker (what an llama-server / GGUF node is).
    let mut token_cfg = node_config(NodeMode::SwarmNode);
    token_cfg.bootstrap_peers = vec![pinned(&tensor)];
    token_cfg.auto_assign_layers = true; // must NOT consume a tensor slice
    let token = Orchestrator::start_with_engine(
        token_cfg,
        Box::new(MockBackend::new().with_reference_target()),
        EngineKind::WholeModel,
    )
    .await
    .expect("token node");
    assert_eq!(
        token.engine_kind().execution_mode(),
        ExecutionMode::WholeModelToken
    );
    assert_eq!(
        token.assigned_layers().map(|r| (r.start, r.end)),
        Some((0, 32))
    );

    let mut client_cfg = node_config(NodeMode::Client);
    client_cfg.bootstrap_peers = vec![pinned(&tensor)];
    let c = Orchestrator::start(client_cfg).await.expect("client");
    wait_until("client sees both peers", || {
        c.network().registry().contains(token.peer_id())
            && c.network().registry().contains(tensor.peer_id())
    })
    .await;

    // The tensor route contains only the tensor stage, never the (full-range) token worker.
    let route = c.network().route(32).expect("tensor route");
    assert_eq!(route.len(), 1);
    assert_eq!(&route[0].peer_id, tensor.peer_id());
    assert_eq!(
        &c.network()
            .select_whole_model_peer()
            .expect("verifier")
            .peer_id,
        token.peer_id()
    );

    let client = c.client();
    let prompt = synthetic_prompt(PROMPT_LEN);
    let drafter = MockBackend::new().with_draft_miss_every(3);

    // Default target preference: the tensor pipeline.
    let target = client
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("target");
    assert!(matches!(&target, GenerationTarget::Pipeline(r) if r.len() == 1));
    let tensor_report = client
        .generate(&target, SessionId(1), &prompt, 20, &drafter)
        .await
        .expect("tensor generation");
    assert_eq!(
        token.handler_stats().forwards.load(Ordering::Relaxed),
        0,
        "no tensors reach the token node"
    );
    assert!(tensor.handler_stats().forwards.load(Ordering::Relaxed) > 0);

    // Token-level path against the whole-model peer.
    let peer = c.network().select_whole_model_peer().expect("verifier");
    let token_report = client
        .generate(
            &GenerationTarget::WholeModel(peer),
            SessionId(2),
            &prompt,
            20,
            &drafter,
        )
        .await
        .expect("token generation");
    assert!(token.handler_stats().verifies.load(Ordering::Relaxed) > 0);
    assert_eq!(token.handler_stats().forwards.load(Ordering::Relaxed), 0);
    assert_eq!(
        token_report.kv_rollbacks, 0,
        "token peers own their KV state"
    );
    for (i, (a, b)) in tensor_report
        .tokens
        .iter()
        .zip(&token_report.tokens)
        .enumerate()
    {
        assert_eq!(
            a, b,
            "both paths emit the same reference tokens (token {i})"
        );
        assert_eq!(*a, reference_token(PROMPT_LEN as u32 + i as u32));
    }

    // With the tensor stage gone, the client falls back to the token worker.
    tensor.shutdown().await;
    wait_until("tensor stage is evicted from the client's routes", || {
        c.network().route(32).is_err()
    })
    .await;
    let target = client
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("fallback target");
    assert!(matches!(&target, GenerationTarget::WholeModel(p) if &p.peer_id == token.peer_id()));

    println!(
        "\n=== mixed swarm ===\ntensor: {}\ntoken:  {}",
        tensor_report.summary(),
        token_report.summary()
    );
    c.shutdown().await;
    token.shutdown().await;
}
