use super::membership::node_role;
use super::*;
use crate::cli::NodeMode;
use compute_plane::{ChatPromptFormat, MockBackend};

#[test]
fn roles_reflect_mode_engine_and_knowledge() {
    use protocol::NodeRole::*;
    assert_eq!(
        node_role(NodeMode::SwarmNode, EngineKind::Mock, false),
        ComputeWorker
    );
    assert_eq!(
        node_role(NodeMode::SwarmNode, EngineKind::Mock, true),
        Hybrid
    );
    assert_eq!(
        node_role(NodeMode::Client, EngineKind::Mock, false),
        ClientEdge
    );
    assert_eq!(
        node_role(NodeMode::Client, EngineKind::Mock, true),
        KnowledgeContributor
    );
    assert_eq!(node_role(NodeMode::Hybrid, EngineKind::Mock, true), Hybrid);
    // A text-only runtime hosts no inference whatever the mode says.
    assert_eq!(
        node_role(NodeMode::SwarmNode, EngineKind::TextOnly, false),
        ClientEdge
    );
    assert_eq!(
        node_role(NodeMode::SwarmNode, EngineKind::TextOnly, true),
        KnowledgeContributor
    );
}

#[test]
fn run_plan_keeps_knowledge_contributors_alive() {
    let plan = |mode, query, knowledge, tokens| run_plan(mode, query, knowledge, tokens);
    // Plain client: demo, then exit.
    assert_eq!(
        plan(NodeMode::Client, false, false, 32),
        RunPlan {
            demo: true,
            serve: false
        }
    );
    assert_eq!(
        plan(NodeMode::Client, false, false, 0),
        RunPlan {
            demo: false,
            serve: false
        }
    );
    // One-shot query: no demo, exit afterwards.
    assert_eq!(
        plan(NodeMode::Client, true, false, 32),
        RunPlan {
            demo: false,
            serve: false
        }
    );
    assert_eq!(
        plan(NodeMode::Client, true, true, 32),
        RunPlan {
            demo: false,
            serve: false
        }
    );
    // A client that holds knowledge must keep serving it (and skips the demo).
    assert_eq!(
        plan(NodeMode::Client, false, true, 32),
        RunPlan {
            demo: false,
            serve: true
        }
    );
    // Workers and hybrids serve; only drivers run the demo.
    assert_eq!(
        plan(NodeMode::SwarmNode, false, false, 32),
        RunPlan {
            demo: false,
            serve: true
        }
    );
    assert_eq!(
        plan(NodeMode::Hybrid, false, false, 32),
        RunPlan {
            demo: true,
            serve: true
        }
    );
    assert_eq!(
        plan(NodeMode::Hybrid, true, true, 32),
        RunPlan {
            demo: false,
            serve: true
        }
    );
}

#[test]
fn engine_kinds_map_to_execution_modes() {
    assert!(EngineKind::Mock.hosts_slices() && EngineKind::Custom.hosts_slices());
    assert!(!EngineKind::WholeModel.hosts_slices() && !EngineKind::TextOnly.hosts_slices());
    assert_eq!(
        EngineKind::WholeModel.execution_mode(),
        ExecutionMode::WholeModelToken
    );
    assert_eq!(
        EngineKind::Mock.execution_mode(),
        ExecutionMode::TensorSlice
    );
}

#[tokio::test]
async fn query_requires_a_query_driving_mode() {
    let cfg = Config {
        mode: NodeMode::SwarmNode,
        query: Some("hello".into()),
        probe_environment: false,
        ..Config::default()
    };
    let err = Orchestrator::start(cfg).await.err().expect("must refuse");
    assert!(err.to_string().contains("--query"), "{err}");
}

fn write_test_chatml_tokenizer(name: &str) -> std::path::PathBuf {
    use std::collections::HashMap;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;
    use tokenizers::AddedToken;

    let words = [
        "[UNK]",
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "user",
        "assistant",
        "hello",
        "Context:",
        "Question:",
    ];
    let vocab: HashMap<String, u32> = words
        .iter()
        .enumerate()
        .map(|(i, w)| ((*w).to_string(), i as u32))
        .collect();
    let model = WordLevel::builder()
        .vocab(vocab.into_iter().collect())
        .unk_token("[UNK]".into())
        .build()
        .unwrap();
    let mut tk = tokenizers::Tokenizer::new(model);
    tk.with_pre_tokenizer(Some(Whitespace {}));
    tk.add_special_tokens(&[
        AddedToken::from("<|im_start|>", true),
        AddedToken::from("<|im_end|>", true),
        AddedToken::from("<|endoftext|>", true),
    ]);
    let dir = std::env::temp_dir().join(format!("harmony-orch-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tokenizer.json");
    tk.save(&path, false).unwrap();
    path
}

#[tokio::test]
async fn load_tokenizer_discovers_beside_candle_draft_model() {
    let tok_path = write_test_chatml_tokenizer("draft_tok");
    let draft_dir = tok_path.parent().unwrap();
    let draft_file = draft_dir.join("draft.safetensors");
    std::fs::write(&draft_file, b"stub").unwrap();

    let cfg = Config {
        candle_draft_model: Some(draft_file),
        ..Config::default()
    };
    let tk = Orchestrator::load_tokenizer(&cfg).await.unwrap();
    assert_eq!(tk.chat_prompt_format(), ChatPromptFormat::ChatMl);
    let _ = std::fs::remove_dir_all(draft_dir);
}

#[tokio::test]
async fn answer_query_formats_chatml_without_context_when_empty() {
    let tok_path = write_test_chatml_tokenizer("chatml_query");
    let dir = tok_path.parent().unwrap().to_path_buf();
    let engine = MockBackend::new().with_reference_target();
    let node = Orchestrator::start_with_engine(
        Config {
            mode: NodeMode::Hybrid,
            layers: Some((0, 4)),
            total_layers: Some(4),
            listen_addr: "127.0.0.1:0".into(),
            tokenizer_path: Some(tok_path),
            probe_environment: false,
            generate_tokens: 4,
            ..Config::default()
        },
        Box::new(engine),
        EngineKind::Mock,
    )
    .await
    .unwrap();

    let report = node.answer_query("hello").await.unwrap();
    assert!(report.chunks.is_empty());
    let expected_plan = crate::http_api::build_rag_prompt_plan(
        node.tokenizer(),
        "hello",
        Vec::new(),
        MAX_CONTEXT_TOKENS,
        None,
    )
    .await
    .unwrap();
    assert_eq!(report.prompt_tokens, expected_plan.prompt_tokens.len());
    node.shutdown().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_infer_total_layers_from_sibling_config_parses_qwen_28_layers() {
    let dir = std::env::temp_dir().join(format!("harmony-cfg-infer-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let tok_path = dir.join("tokenizer.json");
    std::fs::write(&tok_path, "{}").unwrap();
    std::fs::write(
        dir.join("config.json"),
        r#"{"model_type":"qwen2","num_hidden_layers":28}"#,
    )
    .unwrap();

    assert_eq!(infer_total_layers_from_sibling_config(&tok_path), Some(28));

    let serve_cfg = Config {
        serve_http: true,
        tokenizer_path: Some(tok_path),
        probe_environment: false,
        ..Config::default()
    };
    assert_eq!(fallback_total_layers(&serve_cfg), 28);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_modelless_serve_adopts_first_peer_total_layers_and_rejects_conflicting_third_peer() {
    let gateway = Orchestrator::start(Config {
        mode: NodeMode::Hybrid,
        serve_http: true,
        http_listen_addr: "127.0.0.1:0".into(),
        listen_addr: "127.0.0.1:0".into(),
        probe_environment: false,
        ..Config::default()
    })
    .await
    .unwrap();
    assert_eq!(gateway.total_layers(), 0);
    let boot_spec = format!("{}@{}", gateway.peer_id(), gateway.local_addr().unwrap());

    let worker = Orchestrator::start(Config {
        mode: NodeMode::SwarmNode,
        layers: Some((0, 28)),
        total_layers: Some(28),
        listen_addr: "127.0.0.1:0".into(),
        bootstrap_peers: vec![boot_spec.clone()],
        probe_environment: false,
        ..Config::default()
    })
    .await
    .unwrap();

    assert_eq!(gateway.total_layers(), 28);
    assert_eq!(gateway.network().registry().plan().total_layers, 28);

    let conflicting = Orchestrator::start(Config {
        mode: NodeMode::SwarmNode,
        layers: Some((0, 32)),
        total_layers: Some(32),
        listen_addr: "127.0.0.1:0".into(),
        bootstrap_peers: vec![boot_spec],
        probe_environment: false,
        ..Config::default()
    })
    .await;
    assert!(
        conflicting.is_err(),
        "conflicting 32-layer worker must be rejected"
    );
    if let Ok(node) = conflicting {
        node.shutdown().await;
    }

    worker.shutdown().await;
    gateway.shutdown().await;
}

#[test]
fn test_auto_layer_gap_diagnostic_reports_exact_uncovered_slice_and_min_memory() {
    let reg = control_plane::PeerRegistry::new(LayerPlan {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 8,
        vocab_fingerprint: 0,
    });
    let _ = reg.claim_layers("peer-a", 14 * 512, ExecutionMode::TensorSlice);
    let claim_a = reg.claim_layers("peer-a2", 6 * 512, ExecutionMode::TensorSlice);
    let _ = claim_a;
    // Simulate peer covering 0..14 and worker claiming 14..22 directly on a fresh registry.
    let reg2 = control_plane::PeerRegistry::new(LayerPlan {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 14,
        vocab_fingerprint: 0,
    });
    let first = reg2.claim_layers("p1", 14 * 512, ExecutionMode::TensorSlice);
    assert_eq!(first.range, Some(LayerRange { start: 0, end: 14 }));
    let second = reg2.claim_layers("p2", 8 * 512, ExecutionMode::TensorSlice);
    assert_eq!(second.range, Some(LayerRange { start: 14, end: 22 }));
    assert_eq!(
        second.remaining_uncovered,
        vec![LayerRange { start: 22, end: 28 }]
    );

    let diag = compute_auto_layer_gap_diagnostic(
        LayerRange { start: 14, end: 22 },
        second.remaining_uncovered,
        second.layer_mem_mb,
    )
    .expect("remaining gap must yield diagnostic");
    assert_eq!(
        diag.uncovered_ranges,
        vec![LayerRange { start: 22, end: 28 }]
    );
    assert_eq!(diag.uncovered_layers, 6);
    assert_eq!(diag.min_vram_mb_fp16, 3072);
    assert_eq!(diag.min_ram_mb_turboquant, 640);

    let warning = format_auto_layer_gap_warning(&diag);
    assert!(warning.contains("[22..28]"), "{warning}");
    assert!(warning.contains("3072 MB"), "{warning}");
    assert!(warning.contains("640 MB"), "{warning}");
}

#[tokio::test]
async fn test_modelless_mock_gateway_clamps_draft_k_to_one_while_candle_retains_speculation() {
    let gateway = Orchestrator::start(Config {
        mode: NodeMode::Hybrid,
        serve_http: true,
        http_listen_addr: "127.0.0.1:0".into(),
        listen_addr: "127.0.0.1:0".into(),
        probe_environment: false,
        ..Config::default()
    })
    .await
    .unwrap();
    let gw_cfg = gateway.client_config();
    assert_eq!(gw_cfg.draft_k, 1);
    assert!(!gw_cfg.adaptive_draft);
    assert!(!gw_cfg.specu_progressive);

    let candle_node = Orchestrator::start_with_engine(
        Config {
            mode: NodeMode::Hybrid,
            serve_http: true,
            http_listen_addr: "127.0.0.1:0".into(),
            layers: Some((0, 4)),
            total_layers: Some(4),
            listen_addr: "127.0.0.1:0".into(),
            probe_environment: false,
            ..Config::default()
        },
        Box::new(MockBackend::new().with_reference_target()),
        EngineKind::Candle,
    )
    .await
    .unwrap();
    let candle_cfg = candle_node.client_config();
    assert_eq!(candle_cfg.draft_k, 5);
    assert!(candle_cfg.adaptive_draft);
    assert!(candle_cfg.specu_progressive);

    candle_node.shutdown().await;
    gateway.shutdown().await;
}

#[tokio::test]
async fn test_modelless_mock_gateway_clamps_draft_k_to_1_without_draft_model() {
    let gateway = Orchestrator::start(Config {
        mode: NodeMode::Hybrid,
        serve_http: true,
        http_listen_addr: "127.0.0.1:0".into(),
        listen_addr: "127.0.0.1:0".into(),
        probe_environment: false,
        ..Config::default()
    })
    .await
    .unwrap();
    assert!(gateway.should_clamp_synthetic_speculation());
    let gw_cfg = gateway.client_config();
    assert_eq!(gw_cfg.draft_k, 1);
    assert!(!gw_cfg.adaptive_draft);
    assert!(!gw_cfg.specu_progressive);

    // TextOnly (e.g. Ollama local runtime falling back to MockBackend drafter) also clamps.
    let ollama_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let ollama_addr = ollama_listener.local_addr().unwrap();
    let ollama_router = axum::Router::new().route(
        "/api/tags",
        axum::routing::get(|| async {
            axum::Json(serde_json::json!({"models": [{"name": "qwen2.5:0.5b"}]}))
        }),
    );
    let ollama_task = tokio::spawn(async move {
        let _ = axum::serve(ollama_listener, ollama_router).await;
    });
    let text_only_gateway = Orchestrator::start(Config {
        mode: NodeMode::Hybrid,
        serve_http: true,
        http_listen_addr: "127.0.0.1:0".into(),
        listen_addr: "127.0.0.1:0".into(),
        local_runtime_url: Some(format!("http://{ollama_addr}")),
        probe_environment: false,
        ..Config::default()
    })
    .await
    .unwrap();
    assert!(text_only_gateway.should_clamp_synthetic_speculation());
    let to_cfg = text_only_gateway.client_config();
    assert_eq!(to_cfg.draft_k, 1);
    assert!(!to_cfg.adaptive_draft);
    assert!(!to_cfg.specu_progressive);
    ollama_task.abort();

    // Non-serve_http model-less Client node connecting via bootstrap_peers also clamps.
    let client_node = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        bootstrap_peers: vec![format!(
            "{}@{}",
            gateway.peer_id(),
            gateway.local_addr().unwrap()
        )],
        total_layers: Some(4),
        probe_environment: false,
        ..Config::default()
    })
    .await
    .unwrap();
    assert!(client_node.should_clamp_synthetic_speculation());
    let c_cfg = client_node.client_config();
    assert_eq!(c_cfg.draft_k, 1);
    assert!(!c_cfg.adaptive_draft);
    assert!(!c_cfg.specu_progressive);

    client_node.shutdown().await;
    text_only_gateway.shutdown().await;
    gateway.shutdown().await;
}

#[tokio::test]
async fn test_modelless_chatml_gateway_uses_pipeline_answerer_instead_of_mock_echo_stub() {
    let gateway = Orchestrator::start(Config {
        mode: NodeMode::Hybrid,
        serve_http: true,
        http_listen_addr: "127.0.0.1:0".into(),
        listen_addr: "127.0.0.1:0".into(),
        probe_environment: false,
        ..Config::default()
    })
    .await
    .unwrap();

    assert!(
        gateway.answerer.is_none(),
        "model-less serve_http gateway must leave answerer as None so PipelineFallbackAnswerer dispatches real swarm inference instead of MockBackend echo"
    );
    gateway.shutdown().await;
}

#[tokio::test]
async fn cluster_secret_file_loading_trims_and_rejects_empty_or_missing() {
    let dir = std::env::temp_dir().join(format!("harmony-secret-file-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let valid = dir.join("cluster-secret");
    std::fs::write(&valid, "  my-cluster-secret\n\r\n").unwrap();
    let loaded = builders::read_cluster_secret_from_file(&valid)
        .await
        .expect("valid secret file");
    assert_eq!(loaded, "my-cluster-secret");

    let empty = dir.join("empty-secret");
    std::fs::write(&empty, "   \n\t  ").unwrap();
    assert!(
        builders::read_cluster_secret_from_file(&empty)
            .await
            .is_err(),
        "empty secret file must be rejected"
    );

    let missing = dir.join("does-not-exist");
    assert!(
        builders::read_cluster_secret_from_file(&missing)
            .await
            .is_err(),
        "missing secret file must fail"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_standalone_seed_auto_layers_claims_local_slice_without_bootstrap_peers() {
    let seed = Orchestrator::start(Config {
        mode: NodeMode::SwarmNode,
        listen_addr: "127.0.0.1:0".into(),
        bootstrap_peers: Vec::new(),
        auto_assign_layers: true,
        total_layers: Some(28),
        layer_mem_mb: 16,
        contribute_ram_gb: Some(1.0),
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("standalone seed with --layers auto must start without bootstrap peers");

    assert_eq!(
        seed.assigned_layers(),
        Some(LayerRange { start: 0, end: 28 })
    );
    seed.shutdown().await;
}

#[tokio::test]
async fn test_gateway_with_candle_tokenizer_kind_and_no_assigned_layers_clamps_synthetic_speculation(
) {
    let gateway = Orchestrator::start_with_engine(
        Config {
            mode: NodeMode::Hybrid,
            serve_http: true,
            http_listen_addr: "127.0.0.1:0".into(),
            listen_addr: "127.0.0.1:0".into(),
            total_layers: Some(28),
            probe_environment: false,
            generate_tokens: 0,
            ..Config::default()
        },
        Box::new(MockBackend::new().with_reference_target()),
        EngineKind::Candle,
    )
    .await
    .unwrap();

    assert_eq!(gateway.assigned_layers(), None);
    assert!(gateway.should_clamp_synthetic_speculation());
    let cfg = gateway.client_config();
    assert_eq!(cfg.draft_k, 1);
    assert!(!cfg.adaptive_draft);
    assert!(!cfg.specu_progressive);
    gateway.shutdown().await;
}

#[tokio::test]
async fn non_loopback_auto_generates_and_persists_cluster_secret() {
    let dir_probe =
        std::env::temp_dir().join(format!("harmony-nonloopback-probe-{}", std::process::id()));
    let dir_noprobing = std::env::temp_dir().join(format!(
        "harmony-nonloopback-noprobing-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir_probe);
    let _ = std::fs::remove_dir_all(&dir_noprobing);

    let node_probe = Orchestrator::start(Config {
        mode: NodeMode::SwarmNode,
        layers: Some((0, 4)),
        total_layers: Some(4),
        listen_addr: "0.0.0.0:0".into(),
        data_dir: Some(dir_probe.clone()),
        probe_environment: true,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("non-loopback seed with probe_environment=true must auto-generate cluster.secret");
    let secret_probe = node_probe
        .cluster_secret()
        .expect("cluster secret must be populated")
        .to_string();
    assert_eq!(secret_probe.len(), 64);
    assert!(dir_probe.join("cluster.secret").is_file());
    assert!(node_probe
        .join_uri()
        .is_some_and(|u| u.starts_with("swarm://") && u.contains(&secret_probe)));
    assert!(node_probe.network().has_admission_control());
    node_probe.shutdown().await;

    let node_noprobing = Orchestrator::start(Config {
        mode: NodeMode::SwarmNode,
        layers: Some((0, 4)),
        total_layers: Some(4),
        listen_addr: "0.0.0.0:0".into(),
        data_dir: Some(dir_noprobing.clone()),
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("non-loopback seed with data_dir must auto-generate cluster.secret even when probe_environment=false");
    let secret_noprobing = node_noprobing
        .cluster_secret()
        .expect("cluster secret must be populated")
        .to_string();
    assert_eq!(secret_noprobing.len(), 64);
    assert!(dir_noprobing.join("cluster.secret").is_file());
    assert!(node_noprobing.network().has_admission_control());
    node_noprobing.shutdown().await;

    let node_ephemeral = Orchestrator::start(Config {
        mode: NodeMode::SwarmNode,
        layers: Some((0, 4)),
        total_layers: Some(4),
        listen_addr: "0.0.0.0:0".into(),
        data_dir: None,
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("non-loopback seed without data_dir must generate ephemeral CSPRNG secret");
    assert_eq!(node_ephemeral.cluster_secret().map(str::len), Some(64));
    assert!(node_ephemeral.network().has_admission_control());
    node_ephemeral.shutdown().await;

    let _ = std::fs::remove_dir_all(&dir_probe);
    let _ = std::fs::remove_dir_all(&dir_noprobing);
}

#[tokio::test]
async fn non_loopback_allows_unauthenticated_when_opt_in_flag_set() {
    let dir =
        std::env::temp_dir().join(format!("harmony-nonloopback-optin-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    let node = Orchestrator::start(Config {
        mode: NodeMode::SwarmNode,
        layers: Some((0, 4)),
        total_layers: Some(4),
        listen_addr: "0.0.0.0:0".into(),
        data_dir: Some(dir.clone()),
        allow_unauthenticated_cluster: true,
        probe_environment: true,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("explicit --allow-unauthenticated-cluster must allow starting without cluster.secret");

    assert_eq!(node.cluster_secret(), None);
    assert!(!node.network().has_admission_control());
    assert!(!dir.join("cluster.secret").exists());

    node.shutdown().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn non_loopback_rejects_public_default_cluster_secret_unless_opted_in() {
    for public_secret in ["harmony-dev-cluster-secret", "dev-swarm-cluster-secret"] {
        let err = Orchestrator::start(Config {
            mode: NodeMode::SwarmNode,
            layers: Some((0, 4)),
            total_layers: Some(4),
            listen_addr: "0.0.0.0:0".into(),
            cluster_secret: Some(zeroize::Zeroizing::new(public_secret.into())),
            probe_environment: false,
            generate_tokens: 0,
            ..Config::default()
        })
        .await
        .err()
        .expect("public default cluster secret must be rejected on non-loopback");
        assert!(
            err.to_string().contains("public default cluster secret"),
            "unexpected error for {public_secret}: {err}"
        );

        let opt_in = Orchestrator::start(Config {
            mode: NodeMode::SwarmNode,
            layers: Some((0, 4)),
            total_layers: Some(4),
            listen_addr: "0.0.0.0:0".into(),
            cluster_secret: Some(zeroize::Zeroizing::new(public_secret.into())),
            allow_unauthenticated_cluster: true,
            probe_environment: false,
            generate_tokens: 0,
            ..Config::default()
        })
        .await
        .expect("--allow-unauthenticated-cluster opt-in must permit public default secret");
        opt_in.shutdown().await;

        let loopback = Orchestrator::start(Config {
            mode: NodeMode::SwarmNode,
            layers: Some((0, 4)),
            total_layers: Some(4),
            listen_addr: "127.0.0.1:0".into(),
            cluster_secret: Some(zeroize::Zeroizing::new(public_secret.into())),
            probe_environment: false,
            generate_tokens: 0,
            ..Config::default()
        })
        .await
        .expect("loopback test harness may still use explicit dev secret");
        loopback.shutdown().await;
    }
}

#[tokio::test]
async fn air_gapped_mode_rejects_hf_model_and_external_dns_seeds_and_disables_lan_discovery() {
    let dir = std::env::temp_dir().join(format!("harmony-airgap-orch-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. External --dns-seed is rejected immediately in --air-gapped mode.
    let dns_err = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        dns_seed: vec!["seed.example.com:7777".into()],
        air_gapped: true,
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .err()
    .expect("external dns seed must be rejected in air-gapped mode");
    assert!(
        dns_err.to_string().contains("--air-gapped"),
        "unexpected error: {dns_err}"
    );

    // 2. Uncached --hf-model fails immediately offline in --air-gapped mode.
    let hf_err = Orchestrator::start(Config {
        mode: NodeMode::SwarmNode,
        listen_addr: "127.0.0.1:0".into(),
        hf_model: Some("Qwen/Qwen2.5-1.5B-Instruct".into()),
        hf_cache_dir: Some(dir.join("hf-cache")),
        air_gapped: true,
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .err()
    .expect("uncached hf_model must be rejected in air-gapped mode");
    assert!(
        format!("{hf_err:#}").contains("--air-gapped"),
        "unexpected hf error: {hf_err:#}"
    );

    // 3. Valid air-gapped node starts cleanly with LAN discovery forced off and empty remote providers.
    let node = Orchestrator::start(Config {
        mode: NodeMode::SwarmNode,
        layers: Some((0, 4)),
        total_layers: Some(4),
        listen_addr: "127.0.0.1:0".into(),
        lan_discovery: true,
        air_gapped: true,
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("valid air-gapped node must start");
    assert!(!node.config.lan_discovery);
    assert!(node.config.trusted_providers.is_empty());
    node.shutdown().await;

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn api_key_file_loading_trims_rejects_empty_placeholder_and_wires_orchestrator() {
    let dir = std::env::temp_dir().join(format!(
        "harmony-api-key-file-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let valid = dir.join("api.key");
    let expected_token = "a".repeat(64);
    std::fs::write(&valid, format!("  {expected_token}\r\n")).unwrap();
    assert_eq!(
        builders::read_api_key_file_sync(&valid).expect("valid api key file"),
        expected_token
    );

    let empty = dir.join("empty.key");
    std::fs::write(&empty, "  \n\t ").unwrap();
    assert!(builders::read_api_key_file_sync(&empty).is_err());

    let placeholder = dir.join("placeholder.key");
    std::fs::write(&placeholder, "your_api_key_here\n").unwrap();
    assert!(builders::read_api_key_file_sync(&placeholder).is_err());

    let missing = dir.join("missing.key");
    assert!(builders::read_api_key_file_sync(&missing).is_err());

    let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let http_addr = probe.local_addr().unwrap();
    drop(probe);

    let node = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        serve_http: true,
        http_listen_addr: http_addr.to_string(),
        api_key_file: Some(valid),
        data_dir: Some(dir.clone()),
        total_layers: Some(8),
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("orchestrator with --api-key-file must start");
    assert_eq!(node.api_key(), Some(expected_token.as_str()));
    node.shutdown().await;

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn draft_model_load_security_enforces_canonical_containment_root() {
    let dir = std::path::PathBuf::from("/tmp/harmony-draft-sec");
    let draft_file = dir.join("draft.gguf");
    let cfg = Config {
        allow_model_symlinks: false,
        require_model_checksums: true,
        ..Config::default()
    };
    let sec = builders::draft_model_load_security(&cfg, &draft_file);
    assert_eq!(sec.containment_root.as_deref(), Some(dir.as_path()));
    assert!(!sec.allow_symlinks);
    assert!(sec.require_checksums);
}

#[test]
fn derive_max_kv_cache_bytes_with_budget_subtracts_weights_workspace_and_staging() {
    let pledge = ResourcePledge {
        vram_mb: 6144,
        ram_mb: 16384,
    };
    let mut cfg = Config::default();

    // 4000 MiB weights + 128 MiB workspace + 300 MiB staging = 4428 MiB overhead -> 1716 MiB left
    let kv = builders::derive_max_kv_cache_bytes_with_budget(
        &pledge,
        &cfg,
        4000 * 1024 * 1024,
        128 * 1024 * 1024,
        300 * 1024 * 1024,
    );
    assert_eq!(kv, 1716 * 1024 * 1024);

    // --kv-vram-reserve-mb caps KV budget below remaining VRAM.
    cfg.kv_vram_reserve_mb = Some(512);
    let capped = builders::derive_max_kv_cache_bytes_with_budget(
        &pledge,
        &cfg,
        4000 * 1024 * 1024,
        128 * 1024 * 1024,
        300 * 1024 * 1024,
    );
    assert_eq!(capped, 512 * 1024 * 1024);

    // --vram-budget-mb overrides pledged VRAM; if weights exhaust it, KV budget is 0 (no OOM).
    cfg.vram_budget_mb = Some(4096);
    cfg.kv_vram_reserve_mb = None;
    let exhausted = builders::derive_max_kv_cache_bytes_with_budget(
        &pledge,
        &cfg,
        4000 * 1024 * 1024,
        128 * 1024 * 1024,
        300 * 1024 * 1024,
    );
    assert_eq!(exhausted, 0);
}
