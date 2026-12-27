//! End-to-end M5 Prompt Lookup Decoding tests over 1-stage, 3-stage, and
//! 4-stage direct-chained QUIC pipelines:
//! - Bit-exact greedy equivalence (PLD OFF vs PLD ON)
//! - Direct stage chaining (`direct_hops == (N - 1) * rounds`, `relayed_hops == 0`)
//! - Adaptive auto-throttling (`draft_bypassed_steps > 0` on non-repeating streams)
//! - Telemetry (`proposed_draft_tokens`, `accepted_draft_tokens`, `hop_amortization_ratio`)
//! - CLI & env var parsing (`--prompt-lookup` / `HARMONY_PROMPT_LOOKUP`, `--pld-*`)

use clap::Parser;
use compute_plane::{reference_token, PromptLookupConfig};
use node_daemon::cli::CliArgs;
use node_daemon::client::{synthetic_prompt, GenerationTarget};
use node_daemon::{Config, NodeMode, Orchestrator};
use protocol::SessionId;
use std::time::Duration;

fn node_config(mode: NodeMode, rtt_ms: u64) -> Config {
    Config {
        mode,
        listen_addr: "127.0.0.1:0".into(),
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

async fn spawn_n_stage_swarm(ranges: &[(u16, u16)]) -> (Vec<Orchestrator>, Orchestrator) {
    let mut workers: Vec<Orchestrator> = Vec::new();
    for &(start, end) in ranges {
        let mut cfg = node_config(NodeMode::SwarmNode, 5);
        cfg.layers = Some((start, end));
        if let Some(seed) = workers.first() {
            cfg.bootstrap_peers = vec![pinned(seed)];
        }
        let node = Orchestrator::start(cfg).await.expect("worker starts");
        workers.push(node);
    }
    let mut client_cfg = node_config(NodeMode::Client, 20);
    client_cfg.bootstrap_peers = vec![pinned(&workers[0])];
    let client = Orchestrator::start(client_cfg).await.expect("client");
    (workers, client)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pld_greedy_equivalence_and_direct_chaining_across_1_3_and_4_stages() {
    let topologies: Vec<Vec<(u16, u16)>> = vec![
        vec![(0, 32)],
        vec![(0, 10), (10, 21), (21, 32)],
        vec![(0, 8), (8, 16), (16, 24), (24, 32)],
    ];

    let prompt_len = 16usize;
    let target_tokens = 24u32;

    let mut repetitive_prompt = synthetic_prompt(prompt_len);
    let tail_start = (prompt_len - 1) as u32;
    repetitive_prompt[2] = reference_token(tail_start - 1);
    repetitive_prompt[3] = reference_token(tail_start);
    for j in 0..5 {
        repetitive_prompt[4 + j] = reference_token(tail_start + 1 + j as u32);
    }
    repetitive_prompt[prompt_len - 2] = reference_token(tail_start - 1);
    repetitive_prompt[prompt_len - 1] = reference_token(tail_start);

    for (topo_idx, ranges) in topologies.iter().enumerate() {
        let (_workers, orch) = spawn_n_stage_swarm(ranges).await;
        let num_stages = ranges.len();

        let base_client = orch.client_with(|c| {
            c.draft_k = 4;
            c.direct_chaining = true;
            c.fused_verify = true;
            c.prompt_lookup.enabled = false;
        });
        let GenerationTarget::Pipeline(route) = base_client
            .wait_for_target(Duration::from_secs(15))
            .await
            .expect("pipeline")
        else {
            panic!("expected pipeline");
        };
        assert_eq!(route.len(), num_stages);

        let baseline = base_client
            .generate_pipeline(
                &route,
                SessionId(100 + topo_idx as u64),
                &repetitive_prompt,
                target_tokens,
                orch.drafter().as_ref(),
            )
            .await
            .expect("baseline");
        assert!(
            (baseline.hop_amortization_ratio() - 1.0).abs() < 1e-9
                || baseline.accepted_draft_tokens == 0
        );

        let pld_client = orch.client_with(|c| {
            c.direct_chaining = true;
            c.fused_verify = true;
            c.prompt_lookup = PromptLookupConfig {
                enabled: true,
                min_ngram: 1,
                max_ngram: 3,
                max_draft_tokens: 4,
                max_lookup_window: 1024,
                min_accept_rate: 0.1,
            };
        });
        let pld_report = pld_client
            .generate_pipeline(
                &route,
                SessionId(200 + topo_idx as u64),
                &repetitive_prompt,
                target_tokens,
                orch.drafter().as_ref(),
            )
            .await
            .expect("pld");

        assert_eq!(pld_report.tokens, baseline.tokens);
        assert_eq!(pld_report.tokens.len(), target_tokens as usize);
        assert_eq!(pld_report.relayed_hops, 0);
        if num_stages > 1 {
            assert_eq!(
                pld_report.direct_hops,
                (num_stages - 1) * pld_report.rounds as usize
            );
        }
        assert!(pld_report.proposed_draft_tokens > 0);
        assert!(pld_report.accepted_draft_tokens > 0);
        assert!(pld_report.draft_steps > 0);
        assert!(pld_report.hop_amortization_ratio() > 1.0);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pld_auto_throttle_bypasses_non_matching_streams() {
    let (_workers, orch) = spawn_n_stage_swarm(&[(0, 16), (16, 32)]).await;
    let client = orch.client_with(|c| {
        c.direct_chaining = true;
        c.fused_verify = true;
        c.prompt_lookup = PromptLookupConfig {
            enabled: true,
            min_ngram: 2,
            max_ngram: 3,
            max_draft_tokens: 4,
            max_lookup_window: 512,
            min_accept_rate: 0.5,
        };
    });
    let GenerationTarget::Pipeline(route) = client
        .wait_for_target(Duration::from_secs(15))
        .await
        .expect("pipeline")
    else {
        panic!("expected pipeline");
    };

    let unique_prompt: Vec<u32> = (10_000..10_016).collect();
    let report = client
        .generate_pipeline(
            &route,
            SessionId(999),
            &unique_prompt,
            12,
            orch.drafter().as_ref(),
        )
        .await
        .expect("auto-throttle run");
    assert_eq!(report.tokens.len(), 12);
    assert!(report.draft_bypassed_steps > 0);
}

#[test]
fn cli_prompt_lookup_flags_default_off_and_validate_bounds() {
    let default_args = CliArgs::try_parse_from(["harmony"]).expect("default parse");
    let default_cfg = Config::from(default_args);
    assert!(!default_cfg.prompt_lookup.enabled);
    assert_eq!(default_cfg.prompt_lookup.min_ngram, 1);
    assert_eq!(default_cfg.prompt_lookup.max_ngram, 3);
    assert_eq!(default_cfg.prompt_lookup.max_draft_tokens, 6);
    assert_eq!(default_cfg.prompt_lookup.max_lookup_window, 4096);

    let enabled_args = CliArgs::try_parse_from([
        "harmony",
        "--prompt-lookup",
        "--pld-min-ngram",
        "2",
        "--pld-max-ngram",
        "5",
        "--pld-max-draft-tokens",
        "8",
        "--pld-min-accept-rate",
        "0.4",
        "--pld-max-lookup-window",
        "2048",
    ])
    .expect("enabled parse");
    let enabled_cfg = Config::from(enabled_args);
    assert!(enabled_cfg.prompt_lookup.enabled);
    assert_eq!(enabled_cfg.prompt_lookup.min_ngram, 2);
    assert_eq!(enabled_cfg.prompt_lookup.max_ngram, 5);
    assert_eq!(enabled_cfg.prompt_lookup.max_draft_tokens, 8);
    assert!((enabled_cfg.prompt_lookup.min_accept_rate - 0.4).abs() < 1e-12);
    assert_eq!(enabled_cfg.prompt_lookup.max_lookup_window, 2048);

    assert!(CliArgs::try_parse_from(["harmony", "--pld-max-ngram", "0"]).is_err());
    assert!(CliArgs::try_parse_from(["harmony", "--pld-max-draft-tokens", "99"]).is_err());
    assert!(CliArgs::try_parse_from(["harmony", "--pld-min-accept-rate", "1.5"]).is_err());
    assert!(CliArgs::try_parse_from(["harmony", "--pld-max-lookup-window", "0"]).is_err());
}
