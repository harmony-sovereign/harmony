use super::*;

pub(crate) static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

const TRACKED_ENV_VARS: &[&str] = &[
    "HARMONY_API_KEY",
    "HARMONY_API_KEY_FILE",
    "HARMONY_CLUSTER_SECRET",
    "HARMONY_CLUSTER_SECRET_FILE",
    "HARMONY_ALLOWED_PEERS_FILE",
    "HARMONY_DNS_SEEDS",
    "HARMONY_WIRE_DTYPE",
    "HARMONY_WIRE_QUANT",
    "HARMONY_UDP_BUSY_POLL_US",
    "HARMONY_STAGE_TIMEOUT_SECS",
    "HARMONY_ALLOW_UNAUTHENTICATED_SWARM",
    "HARMONY_HTTP_TLS_CERT",
    "HARMONY_HTTP_TLS_KEY",
    "HARMONY_AIR_GAPPED",
    "HARMONY_LOCAL_MIRROR",
    "HARMONY_HF_REVISION",
    "HARMONY_ALLOW_MODEL_SYMLINKS",
    "HARMONY_REQUIRE_MODEL_CHECKSUMS",
    "HARMONY_ALLOW_REMOTE_RAG_WRITE",
    "HARMONY_RAG_PRIVATE",
    "HARMONY_RAG_ALLOWED_PEERS",
    "AI_SWARM_API_KEY",
    "AI_SWARM_CLUSTER_SECRET",
];

pub(crate) struct EnvGuard<'a> {
    _lock: std::sync::MutexGuard<'a, ()>,
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
}

impl<'a> EnvGuard<'a> {
    pub(crate) fn acquire() -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut saved = Vec::with_capacity(TRACKED_ENV_VARS.len());
        for &key in TRACKED_ENV_VARS {
            saved.push((key, std::env::var_os(key)));
            std::env::remove_var(key);
        }
        Self { _lock: lock, saved }
    }
}

impl Drop for EnvGuard<'_> {
    fn drop(&mut self) {
        for (key, val) in self.saved.drain(..) {
            match val {
                Some(v) => std::env::set_var(key, v),
                None => std::env::remove_var(key),
            }
        }
    }
}

fn parse(args: &[&str]) -> Result<CliArgs, clap::Error> {
    CliArgs::try_parse_from(std::iter::once("harmony").chain(args.iter().copied()))
}

#[test]
fn layer_range_parsing() {
    let _env = EnvGuard::acquire();
    assert_eq!(parse_layer_range("0-8"), Ok((0, 8)));
    assert_eq!(parse_layer_range(" 8 - 16 "), Ok((8, 16)));
    for bad in ["8", "8-8", "9-3", "a-b", "-1-4", "0-"] {
        assert!(parse_layer_range(bad).is_err(), "{bad}");
    }
}

#[test]
fn defaults_match_documented_values() {
    let _env = EnvGuard::acquire();
    let c: Config = parse(&[]).unwrap().into();
    assert_eq!(c.mode, NodeMode::Hybrid);
    assert_eq!(c.listen_addr, "0.0.0.0:7777");
    assert!(c.enable_quantization && !c.auto_assign_layers);
    assert!(c.contribute_ram_gb.is_none() && c.contribute_vram_gb.is_none());
    assert_eq!(c.total_layers, None);
    assert_eq!(c.max_slice_layers, 8);
    assert!(!c.serve_http);
    assert_eq!(c.http_listen_addr, "127.0.0.1:8787");
    assert_eq!(
        (
            c.quic_timeout_ms,
            c.quic_idle_timeout_ms,
            c.quic_keep_alive_ms,
            c.session_ttl_secs
        ),
        (5000, 5000, 1000, 600)
    );
    assert_eq!(c.stage_timeout_secs, None);

    let custom: Config = parse(&["--stage-timeout-secs", "90"]).unwrap().into();
    assert_eq!(custom.stage_timeout_secs, Some(90));
}

#[test]
fn contributor_flags_parse() {
    let _env = EnvGuard::acquire();
    let a = parse(&[
        "--mode",
        "swarm-node",
        "--bootstrap-peers",
        "10.0.0.1:7777,abc@10.0.0.2:7777",
        "--contribute-ram-gb",
        "6.5",
        "--contribute-vram-gb",
        "4",
        "--local-runtime-url",
        "http://127.0.0.1:11434",
        "--auto-layers",
    ])
    .unwrap();
    assert_eq!(a.mode, NodeMode::SwarmNode);
    assert_eq!(
        a.bootstrap_peers,
        vec!["10.0.0.1:7777", "abc@10.0.0.2:7777"]
    );
    assert_eq!(
        (a.contribute_ram_gb, a.contribute_vram_gb),
        (Some(6.5), Some(4.0))
    );
    assert_eq!(
        a.local_runtime_url.as_deref(),
        Some("http://127.0.0.1:11434")
    );
    assert!(a.auto_assign_layers);
}

#[test]
fn phase_two_and_three_flags_parse() {
    let _env = EnvGuard::acquire();
    let a = parse(&[
        "--simulate-wan-rtt-ms",
        "50",
        "--simulate-wan-jitter-ms",
        "8",
        "--knowledge-dir",
        "./notes",
        "--query",
        "how does failover work?",
        "--rag-top-k",
        "5",
        "--local-runtime-url",
        "http://127.0.0.1:11434",
        "--embedding-model",
        "nomic-embed-text",
        "--draft-model",
        "qwen2.5-coder:1.5b",
    ])
    .unwrap();
    let c: Config = a.into();
    assert_eq!((c.simulate_wan_rtt_ms, c.simulate_wan_jitter_ms), (50, 8));
    assert_eq!(
        c.knowledge_dir.as_deref(),
        Some(std::path::Path::new("./notes"))
    );
    assert_eq!(c.query.as_deref(), Some("how does failover work?"));
    assert_eq!(c.rag_top_k, 5);
    assert_eq!(c.embedding_model.as_deref(), Some("nomic-embed-text"));
    assert_eq!(c.draft_model.as_deref(), Some("qwen2.5-coder:1.5b"));

    let defaults: Config = parse(&[]).unwrap().into();
    assert_eq!((defaults.simulate_wan_rtt_ms, defaults.rag_top_k), (0, 3));
    assert!(parse(&["--simulate-wan-rtt-ms", "-5"]).is_err());
    assert!(
        parse(&["--embedding-model", "m"]).is_err(),
        "needs a runtime URL"
    );
}

#[test]
fn phase_four_flags_parse() {
    let _env = EnvGuard::acquire();
    let c: Config = parse(&[
        "--tokenizer-path",
        "tok.json",
        "--audit-rate",
        "0.25",
        "--direct-chaining=false",
        "--deep-research",
        "--rlm-context-threshold-chars",
        "4000",
        "--max-sub-queries",
        "8",
        "--rlm-script",
        "plan.star",
    ])
    .unwrap()
    .into();
    assert_eq!(
        c.tokenizer_path.as_deref(),
        Some(std::path::Path::new("tok.json"))
    );
    assert_eq!(c.audit_rate, 0.25);
    assert!(!c.direct_chaining && c.deep_research);
    assert_eq!(
        (c.rlm_context_threshold_chars, c.max_sub_queries),
        (4000, 8)
    );
    assert!(c.rlm_script.is_some());

    let d: Config = parse(&[]).unwrap().into();
    assert_eq!(d.audit_rate, 0.05);
    assert!(d.direct_chaining && !d.deep_research);
    assert!(parse(&["--audit-rate", "1.5"]).is_err());
    assert!(parse(&["--audit-rate", "-0.1"]).is_err());
}
#[test]
fn phase_five_flags_parse() {
    let _env = EnvGuard::acquire();
    let c: Config = parse(&[
        "--candle-model",
        "m.gguf",
        "--candle-draft-model",
        "d.safetensors",
        "--max-rlm-iterations",
        "4",
        "--fused-verify=false",
    ])
    .unwrap()
    .into();
    assert_eq!(
        c.candle_model.as_deref(),
        Some(std::path::Path::new("m.gguf"))
    );
    assert!(c.candle_draft_model.is_some() && !c.fused_verify);
    assert_eq!(c.max_rlm_iterations, 4);

    let d: Config = parse(&[]).unwrap().into();
    assert!(d.fused_verify && d.candle_model.is_none());
    assert_eq!(d.max_rlm_iterations, 3);
    assert!(parse(&["--max-rlm-iterations", "0"]).is_err());
    assert!(parse(&["--candle-model", "m", "--model-path", "g"]).is_err());
    assert!(parse(&[
        "--candle-model",
        "m",
        "--local-runtime-url",
        "http://127.0.0.1:1"
    ])
    .is_err());
    assert!(parse(&[
        "--hf-model",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "--candle-model",
        "m"
    ])
    .is_err());
}

#[test]
fn quantization_can_be_disabled() {
    let _env = EnvGuard::acquire();
    assert!(
        !parse(&["--enable-quantization=false"])
            .unwrap()
            .enable_quantization
    );
    assert!(
        !parse(&["--enable-quantization", "false"])
            .unwrap()
            .enable_quantization
    );
    assert!(
        parse(&["--enable-quantization", "true"])
            .unwrap()
            .enable_quantization
    );
}

#[test]
fn invalid_input_is_rejected() {
    let _env = EnvGuard::acquire();
    assert!(parse(&["--mode", "bogus"]).is_err());
    assert!(parse(&["--layers", "8-8"]).is_err());
    assert!(parse(&["--contribute-ram-gb", "-2"]).is_err());
    assert!(parse(&["--contribute-ram-gb", "nan"]).is_err());
    assert!(parse(&["--layers", "0-8", "--auto-layers"]).is_err());
    assert!(parse(&[
        "--local-runtime-url",
        "http://127.0.0.1:1",
        "--model-path",
        "m.gguf"
    ])
    .is_err());
}

#[test]
fn mode_capabilities() {
    let _env = EnvGuard::acquire();
    assert!(NodeMode::SwarmNode.hosts_layers() && !NodeMode::SwarmNode.drives_queries());
    assert!(!NodeMode::Client.hosts_layers() && NodeMode::Client.drives_queries());
    assert!(NodeMode::Hybrid.hosts_layers() && NodeMode::Hybrid.drives_queries());
}

#[test]
fn subcommands_map_to_config() {
    let _env = EnvGuard::acquire();
    let contribute: Config = parse(&["contribute"]).unwrap().into();
    assert_eq!(contribute.mode, NodeMode::SwarmNode);

    let contribute_candle: Config = parse(&["--candle-model", "m.gguf", "contribute"])
        .unwrap()
        .into();
    assert!(contribute_candle.auto_assign_layers);

    let contribute_hf: Config = parse(&["--hf-model", "Qwen/Qwen2.5-1.5B-Instruct", "contribute"])
        .unwrap()
        .into();
    assert!(contribute_hf.auto_assign_layers);

    let chat: Config = parse(&["chat", "what is failover?"]).unwrap().into();
    assert_eq!(chat.mode, NodeMode::Client);
    assert_eq!(chat.query.as_deref(), Some("what is failover?"));

    let serve: Config = parse(&["serve", "--http-listen-addr", "127.0.0.1:9999"])
        .unwrap()
        .into();
    assert!(serve.serve_http);
    assert_eq!(serve.http_listen_addr, "127.0.0.1:9999");

    let mode_contribute: Config = parse(&["--mode", "swarm-node", "--candle-model", "m.gguf"])
        .unwrap()
        .into();
    assert!(mode_contribute.auto_assign_layers);
}

#[test]
fn hf_model_flags_parse() {
    let _env = EnvGuard::acquire();
    let cfg: Config = parse(&[
        "--hf-model",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "--hf-cache-dir",
        "./hf-cache",
    ])
    .unwrap()
    .into();
    assert_eq!(cfg.hf_model.as_deref(), Some("Qwen/Qwen2.5-1.5B-Instruct"));
    assert_eq!(
        cfg.hf_cache_dir.as_deref(),
        Some(std::path::Path::new("./hf-cache"))
    );
    assert!(parse(&["--hf-cache-dir", "./hf-cache"]).is_err());
}

#[test]
fn serve_security_and_lan_flags_parse() {
    let _env = EnvGuard::acquire();
    let cfg: Config = parse(&[
        "serve",
        "--api-key",
        "secret",
        "--rate-limit-rpm",
        "120",
        "--no-lan-discovery",
    ])
    .unwrap()
    .into();
    assert_eq!(cfg.api_key.as_deref().map(String::as_str), Some("secret"));
    assert_eq!(cfg.rate_limit_rpm, Some(120));
    assert!(!cfg.lan_discovery);

    let lan_cfg: Config = parse(&["--listen-addr", "127.0.0.1:7777", "serve"])
        .unwrap()
        .into();
    assert!(lan_cfg.lan_discovery);
}

#[test]
fn bench_subcommand_maps_to_client_benchmark_mode() {
    let _env = EnvGuard::acquire();
    let cfg: Config = parse(&["bench", "--prompts", "5", "--max-tokens", "80"])
        .unwrap()
        .into();
    assert_eq!(cfg.mode, NodeMode::Client);
    assert!(cfg.run_bench);
    assert_eq!((cfg.bench_prompts, cfg.bench_max_tokens), (5, 80));
}

#[test]
fn audit_log_path_is_global_and_parsed() {
    let _env = EnvGuard::acquire();
    let cfg: Config = parse(&[
        "serve",
        "--audit-log-path",
        "./receipts.jsonl",
        "--api-key",
        "secret",
    ])
    .unwrap()
    .into();
    assert_eq!(
        cfg.audit_log_path.as_deref(),
        Some(std::path::Path::new("./receipts.jsonl"))
    );
}

#[test]
fn cluster_admission_and_dns_seed_flags_parse() {
    let _env = EnvGuard::acquire();
    let cfg: Config = parse(&[
        "serve",
        "--cluster-secret",
        "topsecret",
        "--allowed-peers",
        "peer-a,peer-b",
        "--allowed-peers-file",
        "./allowed.txt",
        "--dns-seed",
        "harmony-headless.default.svc.cluster.local",
        "--dns-seed",
        "_quic._udp.harmony-headless.default.svc.cluster.local",
    ])
    .unwrap()
    .into();

    assert_eq!(
        cfg.cluster_secret.as_deref().map(String::as_str),
        Some("topsecret")
    );
    assert_eq!(cfg.allowed_peers, vec!["peer-a", "peer-b"]);
    assert_eq!(
        cfg.allowed_peers_file.as_deref(),
        Some(std::path::Path::new("./allowed.txt"))
    );
    assert_eq!(cfg.dns_seed.len(), 2);
}

#[test]
fn test_api_key_falls_back_to_env_var_when_flag_omitted() {
    let _env = EnvGuard::acquire();
    std::env::set_var("HARMONY_API_KEY", "  env-bearer-key  ");
    let from_env: Config = parse(&["serve"]).unwrap().into();
    let explicit_override: Config = parse(&["serve", "--api-key", "flag-key"]).unwrap().into();
    std::env::remove_var("HARMONY_API_KEY");

    assert_eq!(
        from_env.api_key.as_deref().map(String::as_str),
        Some("env-bearer-key")
    );
    assert_eq!(
        explicit_override.api_key.as_deref().map(String::as_str),
        Some("flag-key")
    );
}

#[test]
fn disco_speculation_flags_parse_with_defaults_and_bounds() {
    let _env = EnvGuard::acquire();
    let defaults: Config = parse(&[]).unwrap().into();
    assert!(defaults.specu_progressive);
    assert_eq!(defaults.specu_max_lookahead, 8);
    assert!((defaults.specu_min_draft_prob - 0.25).abs() < 1e-6);

    let custom: Config = parse(&[
        "--specu-progressive=false",
        "--specu-max-lookahead",
        "12",
        "--specu-min-draft-prob",
        "0.4",
    ])
    .unwrap()
    .into();
    assert!(!custom.specu_progressive);
    assert_eq!(custom.specu_max_lookahead, 12);
    assert!((custom.specu_min_draft_prob - 0.4).abs() < 1e-6);

    assert!(parse(&["--specu-max-lookahead", "0"]).is_err());
    assert!(parse(&["--specu-max-lookahead", "17"]).is_err());
}

#[test]
fn gateway_cache_flags_parse_with_defaults_and_bounds() {
    let _env = EnvGuard::acquire();
    let defaults: Config = parse(&[]).unwrap().into();
    assert_eq!(defaults.response_cache_entries, 256);
    assert_eq!(defaults.semantic_cache_threshold, None);

    let custom: Config = parse(&[
        "--response-cache-entries",
        "0",
        "--semantic-cache-threshold",
        "0.85",
    ])
    .unwrap()
    .into();
    assert_eq!(custom.response_cache_entries, 0);
    assert_eq!(custom.semantic_cache_threshold, Some(0.85));

    assert!(parse(&["--semantic-cache-threshold", "0.0"]).is_err());
    assert!(parse(&["--semantic-cache-threshold", "1.05"]).is_err());
}

#[test]
fn lora_and_pd_flags_parse_with_defaults() {
    let _env = EnvGuard::acquire();
    let defaults: Config = parse(&[]).unwrap().into();
    assert_eq!(defaults.node_role, NodeRoleArg::Auto);
    assert_eq!(defaults.prefill_disagg_threshold, 256);
    assert_eq!(defaults.lora_dir, None);
    assert_eq!(defaults.lora_cache_mb, 512);

    let custom: Config = parse(&[
        "--node-role",
        "prefill",
        "--prefill-disagg-threshold",
        "512",
        "--lora-dir",
        "./loras",
        "--lora-cache-mb",
        "1024",
    ])
    .unwrap()
    .into();
    assert_eq!(custom.node_role, NodeRoleArg::Prefill);
    assert_eq!(custom.prefill_disagg_threshold, 512);
    assert_eq!(
        custom.lora_dir.as_deref(),
        Some(std::path::Path::new("./loras"))
    );
    assert_eq!(custom.lora_cache_mb, 1024);
}

#[test]
fn early_exit_threshold_flag_parses_with_default_and_bounds() {
    let _env = EnvGuard::acquire();
    let defaults: Config = parse(&[]).unwrap().into();
    assert!((defaults.early_exit_threshold - 1.0).abs() < 1e-6);

    let custom: Config = parse(&["--early-exit-threshold", "0.85"]).unwrap().into();
    assert!((custom.early_exit_threshold - 0.85).abs() < 1e-6);

    let zero: Config = parse(&["--early-exit-threshold", "0.0"]).unwrap().into();
    assert!((zero.early_exit_threshold - 0.0).abs() < 1e-6);

    assert!(parse(&["--early-exit-threshold", "-0.1"]).is_err());
    assert!(parse(&["--early-exit-threshold", "1.05"]).is_err());
}

#[test]
fn phase_six_governance_and_p2p_weights_flags_parse() {
    let _env = EnvGuard::acquire();
    let defaults: Config = parse(&[]).unwrap().into();
    assert!((defaults.audit_min_sample_rate - 0.05).abs() < 1e-9);
    assert!(defaults.contributor_priority);
    assert_eq!(defaults.max_concurrent_generations, 4);
    assert!(!defaults.p2p_weights);

    let p6: Config = parse(&[
        "--audit-min-sample-rate",
        "0.02",
        "--contributor-priority=false",
        "--max-concurrent-generations",
        "8",
        "--p2p-weights",
        "serve",
    ])
    .unwrap()
    .into();
    assert!((p6.audit_min_sample_rate - 0.02).abs() < 1e-9);
    assert!(!p6.contributor_priority);
    assert_eq!(p6.max_concurrent_generations, 8);
    assert!(p6.p2p_weights);
    assert!(parse(&["--max-concurrent-generations", "0"]).is_err());
    assert!(parse(&["--audit-min-sample-rate", "1.5"]).is_err());
}

#[test]
fn test_rag_max_context_tokens_cli_flag_defaults_to_1500_and_overrides() {
    let _env = EnvGuard::acquire();
    let defaults: Config = parse(&[]).unwrap().into();
    assert_eq!(defaults.rag_max_context_tokens, 1500);

    let custom: Config = parse(&["--rag-max-context-tokens", "900"]).unwrap().into();
    assert_eq!(custom.rag_max_context_tokens, 900);
    assert!(parse(&["--rag-max-context-tokens", "0"]).is_err());
}

#[test]
fn test_rlm_max_concurrency_flag_defaults_to_none_and_overrides() {
    let _env = EnvGuard::acquire();
    let defaults: Config = parse(&[]).unwrap().into();
    assert_eq!(defaults.rlm_max_concurrency, None);

    let custom: Config = parse(&["--rlm-max-concurrency", "2"]).unwrap().into();
    assert_eq!(custom.rlm_max_concurrency, Some(2));
    assert!(parse(&["--rlm-max-concurrency", "0"]).is_err());
}

#[test]
fn test_cli_scan_and_setup_subcommands_parse_all_flags() {
    use crate::orchestrator::model_catalog::WorkloadKind;
    use crate::orchestrator::scanner::ResourcePreset;

    let _env = EnvGuard::acquire();
    let scan = parse(&[
        "scan",
        "--workload",
        "security",
        "--preset",
        "dedicated",
        "--trusted-providers",
        "huggingface,ollama",
        "--json",
        "--apply",
    ])
    .unwrap();
    assert_eq!(
        scan.trusted_providers,
        vec!["huggingface".to_string(), "ollama".to_string()]
    );
    match scan.command {
        Some(CliCommand::Scan {
            workload,
            preset,
            json,
            apply,
        }) => {
            assert_eq!(workload, WorkloadKind::Security);
            assert_eq!(preset, ResourcePreset::Dedicated);
            assert!(json);
            assert!(apply);
        }
        other => panic!("expected Scan subcommand, got {other:?}"),
    }

    let setup = parse(&["setup", "--detailed", "--start"]).unwrap();
    match setup.command {
        Some(CliCommand::Setup { detailed, start }) => {
            assert!(detailed);
            assert!(start);
        }
        other => panic!("expected Setup subcommand, got {other:?}"),
    }
}

#[test]
fn test_cli_rag_max_context_tokens_tracks_explicit_override() {
    let _env = EnvGuard::acquire();
    let defaults: Config = parse(&[]).unwrap().into();
    assert_eq!(defaults.rag_max_context_tokens, 1500);
    assert!(!defaults.rag_max_context_tokens_explicit);

    let explicit_same: Config = parse(&["--rag-max-context-tokens", "1500"]).unwrap().into();
    assert_eq!(explicit_same.rag_max_context_tokens, 1500);
    assert!(explicit_same.rag_max_context_tokens_explicit);
}

#[test]
fn test_k8s_env_fallbacks_for_dns_seeds_and_auth_files() {
    let _env = EnvGuard::acquire();
    std::env::set_var(
        "HARMONY_DNS_SEEDS",
        "harmony-headless.default.svc.cluster.local:7777, peer-seed.local:7778 ",
    );
    std::env::set_var(
        "HARMONY_CLUSTER_SECRET_FILE",
        "  /var/run/secrets/harmony/cluster-secret  ",
    );
    std::env::set_var(
        "HARMONY_ALLOWED_PEERS_FILE",
        "/etc/harmony/allowed-peers.txt",
    );

    let from_env: Config = parse(&["serve"]).unwrap().into();
    let explicit_override: Config = parse(&[
        "--dns-seed",
        "override.local:7777",
        "--cluster-secret-file",
        "./secret.txt",
        "--allowed-peers-file",
        "./peers.txt",
        "serve",
    ])
    .unwrap()
    .into();

    std::env::remove_var("HARMONY_DNS_SEEDS");
    std::env::remove_var("HARMONY_CLUSTER_SECRET_FILE");
    std::env::remove_var("HARMONY_ALLOWED_PEERS_FILE");

    assert_eq!(
        from_env.dns_seed,
        vec![
            "harmony-headless.default.svc.cluster.local:7777".to_string(),
            "peer-seed.local:7778".to_string()
        ]
    );
    assert_eq!(
        from_env.cluster_secret_file.as_deref(),
        Some(std::path::Path::new(
            "/var/run/secrets/harmony/cluster-secret"
        ))
    );
    assert_eq!(
        from_env.allowed_peers_file.as_deref(),
        Some(std::path::Path::new("/etc/harmony/allowed-peers.txt"))
    );

    assert_eq!(
        explicit_override.dns_seed,
        vec!["override.local:7777".to_string()]
    );
    assert_eq!(
        explicit_override.cluster_secret_file.as_deref(),
        Some(std::path::Path::new("./secret.txt"))
    );
    assert_eq!(
        explicit_override.allowed_peers_file.as_deref(),
        Some(std::path::Path::new("./peers.txt"))
    );
}

#[test]
fn wire_dtype_and_udp_busy_poll_flags_and_env_fallbacks() {
    use protocol::WireDType;

    let _env = EnvGuard::acquire();
    // Ensure clean env before testing defaults
    std::env::remove_var("HARMONY_WIRE_DTYPE");
    std::env::remove_var("HARMONY_UDP_BUSY_POLL_US");

    let defaults: Config = parse(&[]).unwrap().into();
    assert_eq!(defaults.wire_dtype, WireDType::F16);
    assert!(!defaults.wire_dtype_explicit);
    assert_eq!(defaults.effective_wire_dtype(), WireDType::F16);
    assert_eq!(defaults.udp_busy_poll_us, 50);

    // --enable-quantization=false falls back to F32 when --wire-dtype is omitted
    let no_quant: Config = parse(&["--enable-quantization=false"]).unwrap().into();
    assert_eq!(no_quant.wire_dtype, WireDType::F32);
    assert_eq!(no_quant.effective_wire_dtype(), WireDType::F32);

    // Explicit --wire-dtype overrides
    for (arg, expected) in [
        ("f16", WireDType::F16),
        ("bf16", WireDType::Bf16),
        ("int8", WireDType::Int8PerToken),
        ("f32", WireDType::F32),
    ] {
        let cfg: Config = parse(&["--wire-dtype", arg]).unwrap().into();
        assert_eq!(cfg.wire_dtype, expected);
        assert!(cfg.wire_dtype_explicit);
    }

    // Env fallbacks
    std::env::set_var("HARMONY_WIRE_DTYPE", "bf16");
    std::env::set_var("HARMONY_UDP_BUSY_POLL_US", "25");
    let from_env: Config = parse(&[]).unwrap().into();
    let cli_overrides_env: Config = parse(&["--wire-dtype", "int8", "--udp-busy-poll-us", "0"])
        .unwrap()
        .into();
    std::env::remove_var("HARMONY_WIRE_DTYPE");
    std::env::remove_var("HARMONY_UDP_BUSY_POLL_US");

    assert_eq!(from_env.wire_dtype, WireDType::Bf16);
    assert!(from_env.wire_dtype_explicit);
    assert_eq!(from_env.udp_busy_poll_us, 25);

    assert_eq!(cli_overrides_env.wire_dtype, WireDType::Int8PerToken);
    assert_eq!(cli_overrides_env.udp_busy_poll_us, 0);
}

#[test]
fn bare_invocation_and_open_flag_behavior() {
    let _env = EnvGuard::acquire();
    let bare = parse(&[]).unwrap();
    assert!(bare.is_bare_invocation());
    assert!(!bare.open);

    let bare_open = parse(&["--open", "--data-dir", "./tmp-swarm"]).unwrap();
    assert!(bare_open.is_bare_invocation());
    assert!(bare_open.open);
    let cfg: Config = bare_open.into();
    assert!(cfg.open_dashboard);

    for non_bare in [
        &["serve"][..],
        &["contribute"][..],
        &["scan"][..],
        &["--query", "hello"][..],
        &["--hf-model", "Qwen/Qwen2.5-1.5B-Instruct"][..],
        &["--layers", "auto"][..],
        &["--bootstrap-peers", "127.0.0.1:7777"][..],
    ] {
        let parsed = parse(non_bare).unwrap();
        assert!(
            !parsed.is_bare_invocation(),
            "expected non-bare for {non_bare:?}"
        );
    }
}

#[test]
fn print_and_rotate_token_flags_parse_and_disable_bare_wizard() {
    let _env = EnvGuard::acquire();
    let print_only = parse(&["--print-token"]).unwrap();
    assert!(print_only.print_token);
    assert!(!print_only.rotate_token);
    assert!(!print_only.is_bare_invocation());

    let rotate_only = parse(&["--rotate-token", "--data-dir", "./tmp-swarm"]).unwrap();
    assert!(rotate_only.rotate_token);
    assert!(!rotate_only.print_token);
    assert!(!rotate_only.is_bare_invocation());

    let serve_rotate = parse(&["serve", "--rotate-token"]).unwrap();
    assert!(serve_rotate.rotate_token);
    let cfg: Config = serve_rotate.into();
    assert!(cfg.serve_http);
    assert!(cfg.rotate_token);
}

#[test]
fn placeholder_secrets_are_rejected_and_export_and_rotate_all_flags_parse() {
    let _env = EnvGuard::acquire();
    for placeholder in [
        "your_api_key_here",
        "YOUR-API-KEY-HERE",
        "replace_me",
        "replace-me",
        "placeholder",
        "TODO",
        "change-me-in-production",
        "ChangeMe123",
        "   ",
    ] {
        let cfg: Config = parse(&[
            "--api-key",
            placeholder,
            "--cluster-secret",
            placeholder,
            "serve",
        ])
        .unwrap()
        .into();
        assert_eq!(
            cfg.api_key, None,
            "placeholder '{placeholder}' must be unset"
        );
        assert_eq!(
            cfg.cluster_secret, None,
            "placeholder '{placeholder}' must be unset"
        );
    }

    std::env::set_var("HARMONY_API_KEY", "your_api_key_here");
    std::env::set_var("HARMONY_CLUSTER_SECRET", "change-me-dev");
    let from_env: Config = parse(&["serve"]).unwrap().into();
    std::env::remove_var("HARMONY_API_KEY");
    std::env::remove_var("HARMONY_CLUSTER_SECRET");
    assert_eq!(from_env.api_key, None);
    assert!(from_env.api_key_was_placeholder);
    assert_eq!(from_env.cluster_secret, None);
    assert!(from_env.cluster_secret_was_placeholder);

    let default_export = parse(&["--rotate-token", "--export-credentials"]).unwrap();
    assert!(!default_export.is_bare_invocation());
    assert_eq!(
        default_export.export_credentials.as_deref(),
        Some(std::path::Path::new("harmony-credentials.env"))
    );

    let json_export = parse(&[
        "--rotate-all-secrets",
        "--export-credentials",
        "./out/creds.json",
    ])
    .unwrap();
    assert!(json_export.rotate_all_secrets);
    assert!(!json_export.is_bare_invocation());
    assert_eq!(
        json_export.export_credentials.as_deref(),
        Some(std::path::Path::new("./out/creds.json"))
    );
}

#[test]
fn join_uri_and_no_anim_flags_parse_correctly() {
    let _env = EnvGuard::acquire();
    let peer = "a".repeat(64);
    let uri = format!("swarm://{peer}@192.168.1.10:7777?token=secret256bitkey");
    let joined = parse(&["--join", &uri, "contribute"]).unwrap();
    assert!(!joined.is_bare_invocation());
    let cfg: Config = joined.into();
    assert_eq!(
        cfg.bootstrap_peers,
        vec![format!("{peer}@192.168.1.10:7777")]
    );
    assert_eq!(
        cfg.cluster_secret.as_deref().map(String::as_str),
        Some("secret256bitkey")
    );
    assert_eq!(cfg.join_uri_parse_error, None);

    let bad_join: Config = parse(&["--join", "http://bad-uri", "contribute"])
        .unwrap()
        .into();
    assert!(bad_join.join_uri_parse_error.is_some());

    let bare_no_anim = parse(&["--no-anim"]).unwrap();
    assert!(bare_no_anim.no_anim);
    assert!(bare_no_anim.is_bare_invocation());

    let default_cfg: Config = parse(&[]).unwrap().into();
    assert!(!default_cfg.allow_unauthenticated_cluster);

    let unauth_args = parse(&["--allow-unauthenticated-cluster"]).unwrap();
    assert!(unauth_args.allow_unauthenticated_cluster);
    assert!(!unauth_args.is_bare_invocation());
    let unauth_cfg: Config = unauth_args.into();
    assert!(unauth_cfg.allow_unauthenticated_cluster);
}

#[test]
fn http_tls_and_remote_reveal_flags_require_paired_pem_paths() {
    let _env = EnvGuard::acquire();
    let defaults: Config = parse(&["serve"]).unwrap().into();
    assert_eq!(defaults.http_tls_cert, None);
    assert_eq!(defaults.http_tls_key, None);
    assert!(!defaults.allow_remote_credential_reveal);

    assert!(
        parse(&["serve", "--http-tls-cert", "cert.pem"]).is_err(),
        "--http-tls-cert without --http-tls-key must be rejected"
    );
    assert!(
        parse(&["serve", "--http-tls-key", "key.pem"]).is_err(),
        "--http-tls-key without --http-tls-cert must be rejected"
    );

    let paired: Config = parse(&[
        "serve",
        "--http-tls-cert",
        "./tls/cert.pem",
        "--http-tls-key",
        "./tls/key.pem",
        "--allow-remote-credential-reveal",
    ])
    .unwrap()
    .into();
    assert_eq!(
        paired.http_tls_cert.as_deref(),
        Some(std::path::Path::new("./tls/cert.pem"))
    );
    assert_eq!(
        paired.http_tls_key.as_deref(),
        Some(std::path::Path::new("./tls/key.pem"))
    );
    assert!(paired.allow_remote_credential_reveal);

    std::env::set_var("HARMONY_HTTP_TLS_CERT", "/etc/harmony/tls.crt");
    std::env::set_var("HARMONY_HTTP_TLS_KEY", "/etc/harmony/tls.key");
    let from_env: Config = parse(&["serve"]).unwrap().into();
    std::env::remove_var("HARMONY_HTTP_TLS_CERT");
    std::env::remove_var("HARMONY_HTTP_TLS_KEY");
    assert_eq!(
        from_env.http_tls_cert.as_deref(),
        Some(std::path::Path::new("/etc/harmony/tls.crt"))
    );
    assert_eq!(
        from_env.http_tls_key.as_deref(),
        Some(std::path::Path::new("/etc/harmony/tls.key"))
    );
}

#[test]
fn trusted_proxies_and_cors_allow_origins_parse_from_cli_and_env() {
    let _env = EnvGuard::acquire();
    let defaults: Config = parse(&["serve"]).unwrap().into();
    assert!(defaults.trusted_proxies.is_empty());
    assert!(defaults.cors_allow_origins.is_empty());

    let from_cli: Config = parse(&[
        "serve",
        "--trusted-proxies",
        "127.0.0.1/32,10.0.0.0/8",
        "--cors-allow-origins",
        "https://console.example.com,http://localhost:3000",
    ])
    .unwrap()
    .into();
    assert_eq!(
        from_cli.trusted_proxies,
        vec!["127.0.0.1/32".to_string(), "10.0.0.0/8".to_string()]
    );
    assert_eq!(
        from_cli.cors_allow_origins,
        vec![
            "https://console.example.com".to_string(),
            "http://localhost:3000".to_string()
        ]
    );

    std::env::set_var("HARMONY_TRUSTED_PROXIES", "192.168.1.0/24, ::1");
    std::env::set_var("HARMONY_CORS_ORIGINS", "https://ui.example.com");
    let from_env: Config = parse(&["serve"]).unwrap().into();
    std::env::remove_var("HARMONY_TRUSTED_PROXIES");
    std::env::remove_var("HARMONY_CORS_ORIGINS");
    assert_eq!(
        from_env.trusted_proxies,
        vec!["192.168.1.0/24".to_string(), "::1".to_string()]
    );
    assert_eq!(
        from_env.cors_allow_origins,
        vec!["https://ui.example.com".to_string()]
    );
}

#[test]
fn invite_subcommand_and_expiring_join_uri_parse_cleanly() {
    let _env = EnvGuard::acquire();
    let invite = parse(&[
        "invite", "--ttl", "1h", "--host", "10.0.0.5", "--port", "7779",
    ])
    .unwrap();
    assert!(!invite.is_bare_invocation());
    match invite.command {
        Some(CliCommand::Invite { ttl, host, port }) => {
            assert_eq!(ttl, "1h");
            assert_eq!(host.as_deref(), Some("10.0.0.5"));
            assert_eq!(port, Some(7779));
        }
        other => panic!("expected Invite command, got {other:?}"),
    }

    let peer = "e".repeat(64);
    let invite_uri = crate::cli::swarm_config::build_expiring_invite_uri(
        &peer,
        "10.0.0.5",
        7779,
        "master-secret-value",
        3600,
    )
    .unwrap();
    let joined_cfg: Config = parse(&["--join", &invite_uri.format_swarm_uri(), "contribute"])
        .unwrap()
        .into();
    assert_eq!(joined_cfg.join_uri_parse_error, None);
    assert_eq!(joined_cfg.cluster_secret, None);
    assert_eq!(joined_cfg.invite_exp_sec, invite_uri.exp);
    assert_eq!(
        joined_cfg.invite_sig.as_deref().map(String::as_str),
        invite_uri.sig.as_deref()
    );
    assert_eq!(
        joined_cfg.bootstrap_peers,
        vec![format!("{peer}@10.0.0.5:7779")]
    );
}

#[test]
fn air_gapped_flag_and_env_disable_lan_and_remote_providers() {
    let _env = EnvGuard::acquire();
    let defaults: Config = parse(&["serve"]).unwrap().into();
    assert!(!defaults.air_gapped);
    assert_eq!(defaults.trusted_providers, vec!["huggingface".to_string()]);

    let cli_air: Config = parse(&["--air-gapped", "serve"]).unwrap().into();
    assert!(cli_air.air_gapped);
    assert!(!cli_air.lan_discovery);
    assert!(cli_air.trusted_providers.is_empty());

    assert!(
        parse(&["--air-gapped", "--lan-discovery", "serve"]).is_err(),
        "--air-gapped must conflict with --lan-discovery"
    );

    let local_mirror_cfg: Config = parse(&[
        "--air-gapped",
        "--trusted-providers",
        "huggingface,local-mirror,ollama",
        "serve",
    ])
    .unwrap()
    .into();
    assert_eq!(
        local_mirror_cfg.trusted_providers,
        vec!["local-mirror".to_string()]
    );

    std::env::set_var("HARMONY_LOCAL_MIRROR", "https://mirror.corp/models");
    let http_mirror_stripped: Config = parse(&[
        "--air-gapped",
        "--trusted-providers",
        "local-mirror",
        "serve",
    ])
    .unwrap()
    .into();
    std::env::remove_var("HARMONY_LOCAL_MIRROR");
    assert!(http_mirror_stripped.trusted_providers.is_empty());

    std::env::set_var("HARMONY_AIR_GAPPED", "1");
    let env_air: Config = parse(&["serve"]).unwrap().into();
    std::env::remove_var("HARMONY_AIR_GAPPED");
    assert!(env_air.air_gapped);
    assert!(!env_air.lan_discovery);
    assert!(env_air.trusted_providers.is_empty());
}

#[test]
fn model_security_and_hf_revision_flags_parse_from_cli_and_env() {
    let _env = EnvGuard::acquire();
    let defaults: Config = parse(&[]).unwrap().into();
    assert_eq!(defaults.hf_revision, None);
    assert!(!defaults.allow_model_symlinks);
    assert!(!defaults.require_model_checksums);

    assert!(
        parse(&["--hf-revision", "abc123"]).is_err(),
        "--hf-revision without --hf-model must be rejected"
    );

    let sha = "0123456789abcdef0123456789abcdef01234567";
    let cli_cfg: Config = parse(&[
        "--hf-model",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "--hf-revision",
        sha,
        "--allow-model-symlinks",
        "--require-model-checksums",
        "serve",
    ])
    .unwrap()
    .into();
    assert_eq!(cli_cfg.hf_revision.as_deref(), Some(sha));
    assert!(cli_cfg.allow_model_symlinks);
    assert!(cli_cfg.require_model_checksums);

    std::env::set_var("HARMONY_HF_REVISION", sha);
    std::env::set_var("HARMONY_ALLOW_MODEL_SYMLINKS", "1");
    std::env::set_var("HARMONY_REQUIRE_MODEL_CHECKSUMS", "true");
    let env_cfg: Config = parse(&["--hf-model", "Qwen/Qwen2.5-1.5B-Instruct", "contribute"])
        .unwrap()
        .into();
    std::env::remove_var("HARMONY_HF_REVISION");
    std::env::remove_var("HARMONY_ALLOW_MODEL_SYMLINKS");
    std::env::remove_var("HARMONY_REQUIRE_MODEL_CHECKSUMS");
    assert_eq!(env_cfg.hf_revision.as_deref(), Some(sha));
    assert!(env_cfg.allow_model_symlinks);
    assert!(env_cfg.require_model_checksums);
}

#[test]
fn rag_access_control_flags_and_defaults_parse_correctly() {
    let _env = EnvGuard::acquire();

    // Federated default: writes denied, read privacy false.
    let federated: Config = parse(&["--knowledge-dir", "./notes"]).unwrap().into();
    assert!(!federated.allow_remote_rag_write);
    assert!(!federated.rag_private);
    assert!(!federated.rag_private_explicit);
    assert!(federated.rag_allowed_peers.is_empty());

    // Gateway-only local corpus (`serve` without `--knowledge-dir`): rag_private defaults to true.
    let gw_only: Config = parse(&["serve"]).unwrap().into();
    assert!(!gw_only.allow_remote_rag_write);
    assert!(gw_only.rag_private);
    assert!(!gw_only.rag_private_explicit);

    // Gateway with explicit `--knowledge-dir`: federated by default unless `--rag-private` or `--air-gapped`.
    let gw_fed: Config = parse(&["--knowledge-dir", "./notes", "serve"])
        .unwrap()
        .into();
    assert!(!gw_fed.rag_private);

    // Air-gapped mode defaults rag_private to true even with `--knowledge-dir`.
    let air_fed: Config = parse(&["--air-gapped", "--knowledge-dir", "./notes"])
        .unwrap()
        .into();
    assert!(air_fed.rag_private);
    assert!(!air_fed.rag_private_explicit);

    // Explicit `--rag-private` and `--rag-private=false` work across subcommand orderings.
    let explicit_priv: Config = parse(&["--rag-private", "--knowledge-dir", "./notes", "serve"])
        .unwrap()
        .into();
    assert!(explicit_priv.rag_private);
    assert!(explicit_priv.rag_private_explicit);

    let explicit_pub: Config = parse(&[
        "serve",
        "--rag-private=false",
        "--allow-remote-rag-write",
        "--rag-allowed-peers",
        "peer-a,peer-b",
    ])
    .unwrap()
    .into();
    assert!(!explicit_pub.rag_private);
    assert!(explicit_pub.rag_private_explicit);
    assert!(explicit_pub.allow_remote_rag_write);
    assert_eq!(
        explicit_pub.rag_allowed_peers,
        vec!["peer-a".to_string(), "peer-b".to_string()]
    );

    // Env fallbacks.
    std::env::set_var("HARMONY_ALLOW_REMOTE_RAG_WRITE", "1");
    std::env::set_var("HARMONY_RAG_PRIVATE", "true");
    std::env::set_var("HARMONY_RAG_ALLOWED_PEERS", "p1, p2");
    let from_env: Config = parse(&["--knowledge-dir", "./notes"]).unwrap().into();
    std::env::remove_var("HARMONY_ALLOW_REMOTE_RAG_WRITE");
    std::env::remove_var("HARMONY_RAG_PRIVATE");
    std::env::remove_var("HARMONY_RAG_ALLOWED_PEERS");
    assert!(from_env.allow_remote_rag_write);
    assert!(from_env.rag_private);
    assert!(from_env.rag_private_explicit);
    assert_eq!(
        from_env.rag_allowed_peers,
        vec!["p1".to_string(), "p2".to_string()]
    );
}

#[test]
fn require_auth_agent_card_flag_and_env_parse_correctly() {
    let _env = EnvGuard::acquire();
    std::env::remove_var("HARMONY_REQUIRE_AUTH_AGENT_CARD");

    let defaults: Config = parse(&[]).unwrap().into();
    assert!(!defaults.require_auth_agent_card);

    let cli_cfg: Config = parse(&["--require-auth-agent-card", "serve"])
        .unwrap()
        .into();
    assert!(cli_cfg.require_auth_agent_card);

    std::env::set_var("HARMONY_REQUIRE_AUTH_AGENT_CARD", "1");
    let env_cfg: Config = parse(&["serve"]).unwrap().into();
    std::env::remove_var("HARMONY_REQUIRE_AUTH_AGENT_CARD");
    assert!(env_cfg.require_auth_agent_card);
}

#[test]
fn api_key_file_flag_env_and_cli_secret_argv_detection() {
    let _env = EnvGuard::acquire();

    let defaults: Config = parse(&["serve"]).unwrap().into();
    assert_eq!(defaults.api_key_file, None);

    let cli_args = parse(&["--api-key-file", "/var/run/secrets/api-key", "serve"]).unwrap();
    assert!(!cli_args.is_bare_invocation());
    let cli_cfg: Config = cli_args.into();
    assert_eq!(
        cli_cfg.api_key_file.as_deref(),
        Some(std::path::Path::new("/var/run/secrets/api-key"))
    );

    std::env::set_var("HARMONY_API_KEY_FILE", "  /etc/harmony/api.key  ");
    let env_cfg: Config = parse(&["serve"]).unwrap().into();
    std::env::remove_var("HARMONY_API_KEY_FILE");
    assert_eq!(
        env_cfg.api_key_file.as_deref(),
        Some(std::path::Path::new("/etc/harmony/api.key"))
    );

    assert_eq!(
        detect_cli_secret_flags(&["harmony".into(), "serve".into()]),
        (false, false)
    );
    assert_eq!(
        detect_cli_secret_flags(&[
            "harmony".into(),
            "--api-key-file".into(),
            "/etc/harmony/api.key".into(),
            "--cluster-secret-file".into(),
            "/etc/harmony/cluster.secret".into(),
        ]),
        (false, false)
    );
    assert_eq!(
        detect_cli_secret_flags(&["harmony".into(), "--api-key".into(), "s".into()]),
        (true, false)
    );
    assert_eq!(
        detect_cli_secret_flags(&["harmony".into(), "--cluster-secret=s".into()]),
        (false, true)
    );
    assert_eq!(
        detect_cli_secret_flags(&[
            "harmony".into(),
            "--".into(),
            "--api-key".into(),
            "--cluster-secret".into(),
        ]),
        (false, false)
    );
}

#[test]
fn test_wire_quant_cli_and_env_parsing() {
    use protocol::{WireDType, WireQuantMode, DEFAULT_WIRE_QUANT};

    let _env = EnvGuard::acquire();
    std::env::remove_var("HARMONY_WIRE_QUANT");
    std::env::remove_var("HARMONY_WIRE_DTYPE");

    let defaults: Config = parse(&[]).unwrap().into();
    assert_eq!(defaults.wire_quant_mode, DEFAULT_WIRE_QUANT);
    assert!(!defaults.wire_quant_explicit);

    for (flag, expected_mode, expected_wd) in [
        ("fp16", WireQuantMode::Fp16, WireDType::F16),
        ("INT8", WireQuantMode::Int8, WireDType::Int8PerToken),
        ("auto", WireQuantMode::Auto, WireDType::F16),
    ] {
        let cfg: Config = parse(&["--wire-quant", flag, "serve"]).unwrap().into();
        assert_eq!(cfg.wire_quant_mode, expected_mode);
        assert!(cfg.wire_quant_explicit);
        assert_eq!(cfg.effective_wire_dtype(), expected_wd);
    }

    assert!(parse(&["--wire-quant", "bogus"]).is_err());

    std::env::set_var("HARMONY_WIRE_QUANT", "int8");
    let from_env: Config = parse(&["serve"]).unwrap().into();
    assert_eq!(from_env.wire_quant_mode, WireQuantMode::Int8);
    assert!(from_env.wire_quant_explicit);
    assert_eq!(from_env.effective_wire_dtype(), WireDType::Int8PerToken);

    // Invalid HARMONY_WIRE_QUANT logs warning and falls back to DEFAULT_WIRE_QUANT
    std::env::set_var("HARMONY_WIRE_QUANT", "not-valid");
    let invalid_env: Config = parse(&[]).unwrap().into();
    assert_eq!(invalid_env.wire_quant_mode, DEFAULT_WIRE_QUANT);
    assert!(!invalid_env.wire_quant_explicit);

    // Explicit --wire-dtype overrides --wire-quant
    let override_cfg: Config = parse(&["--wire-quant", "int8", "--wire-dtype", "bf16"])
        .unwrap()
        .into();
    assert_eq!(override_cfg.wire_dtype, WireDType::Bf16);
    assert!(override_cfg.wire_dtype_explicit);
    assert_eq!(override_cfg.effective_wire_dtype(), WireDType::Bf16);

    // --enable-quantization=false still falls back to F32 when neither wire_dtype nor wire_quant is explicit
    let no_quant: Config = parse(&["--enable-quantization=false"]).unwrap().into();
    assert_eq!(no_quant.effective_wire_dtype(), WireDType::F32);
}

#[test]
fn cli_and_env_accept_harmony_wire_quant_aswt_int8_and_fp16() {
    use protocol::{WireDType, WireQuantMode};

    let _env = EnvGuard::acquire();
    std::env::remove_var("HARMONY_WIRE_QUANT");
    std::env::remove_var("HARMONY_WIRE_DTYPE");

    let aswt_cli: Config = parse(&["--wire-quant", "aswt-int8", "serve"])
        .unwrap()
        .into();
    assert_eq!(aswt_cli.wire_quant_mode, WireQuantMode::Int8);
    assert!(aswt_cli.wire_quant_explicit);
    assert_eq!(aswt_cli.wire_quant_mode.canonical_wire_label(), "aswt-int8");
    assert_eq!(aswt_cli.effective_wire_dtype(), WireDType::Int8PerToken);

    std::env::set_var("HARMONY_WIRE_QUANT", "aswt-int8");
    let aswt_env: Config = parse(&["serve"]).unwrap().into();
    std::env::remove_var("HARMONY_WIRE_QUANT");
    assert_eq!(aswt_env.wire_quant_mode, WireQuantMode::Int8);
    assert!(aswt_env.wire_quant_explicit);
    assert_eq!(aswt_env.effective_wire_dtype(), WireDType::Int8PerToken);

    std::env::set_var("HARMONY_WIRE_QUANT", "fp16");
    let fp16_env: Config = parse(&["contribute"]).unwrap().into();
    std::env::remove_var("HARMONY_WIRE_QUANT");
    assert_eq!(fp16_env.wire_quant_mode, WireQuantMode::Fp16);
    assert!(fp16_env.wire_quant_explicit);
    assert_eq!(fp16_env.effective_wire_dtype(), WireDType::F16);
}

#[test]
fn cli_and_env_parse_spillover_policy_and_force_pipeline_stages_overrides() {
    use protocol::SpilloverPolicy;

    let _env = EnvGuard::acquire();
    std::env::remove_var("HARMONY_SPILLOVER_POLICY");
    std::env::remove_var("HARMONY_ALLOW_CPU_HOT_PATH");
    std::env::remove_var("HARMONY_FORCE_PIPELINE_STAGES");

    let defaults: Config = parse(&[]).unwrap().into();
    assert_eq!(defaults.spillover_policy, SpilloverPolicy::GpuPreferred);
    assert!(!defaults.spillover_policy_explicit);
    assert_eq!(defaults.force_pipeline_stages, None);

    let gpu_only: Config = parse(&["--spillover-policy", "gpu-only", "serve"])
        .unwrap()
        .into();
    assert_eq!(gpu_only.spillover_policy, SpilloverPolicy::GpuOnly);
    assert!(gpu_only.spillover_policy_explicit);

    let allow_cpu_flag: Config = parse(&["--allow-cpu-hot-path", "serve"]).unwrap().into();
    assert_eq!(
        allow_cpu_flag.spillover_policy,
        SpilloverPolicy::AllowCpuHotPath
    );
    assert!(allow_cpu_flag.spillover_policy_explicit);

    let forced_stages: Config = parse(&["--force-pipeline-stages", "3", "contribute"])
        .unwrap()
        .into();
    assert_eq!(forced_stages.force_pipeline_stages, Some(3));

    std::env::set_var("HARMONY_SPILLOVER_POLICY", "allow-cpu");
    std::env::set_var("HARMONY_FORCE_PIPELINE_STAGES", "2");
    let from_env: Config = parse(&["serve"]).unwrap().into();
    assert_eq!(from_env.spillover_policy, SpilloverPolicy::AllowCpuHotPath);
    assert!(from_env.spillover_policy_explicit);
    assert_eq!(from_env.force_pipeline_stages, Some(2));

    std::env::remove_var("HARMONY_SPILLOVER_POLICY");
    std::env::set_var("HARMONY_ALLOW_CPU_HOT_PATH", "1");
    let from_allow_env: Config = parse(&["serve"]).unwrap().into();
    assert_eq!(
        from_allow_env.spillover_policy,
        SpilloverPolicy::AllowCpuHotPath
    );
    assert!(from_allow_env.spillover_policy_explicit);

    // Invalid env values log warning and fall back cleanly
    std::env::remove_var("HARMONY_ALLOW_CPU_HOT_PATH");
    std::env::set_var("HARMONY_SPILLOVER_POLICY", "bogus-policy");
    std::env::set_var("HARMONY_FORCE_PIPELINE_STAGES", "0");
    let invalid_env: Config = parse(&[]).unwrap().into();
    std::env::set_var("HARMONY_FORCE_PIPELINE_STAGES", "   ");
    let empty_stages_env: Config = parse(&[]).unwrap().into();
    std::env::remove_var("HARMONY_SPILLOVER_POLICY");
    std::env::remove_var("HARMONY_FORCE_PIPELINE_STAGES");
    assert_eq!(invalid_env.spillover_policy, SpilloverPolicy::GpuPreferred);
    assert!(!invalid_env.spillover_policy_explicit);
    assert_eq!(invalid_env.force_pipeline_stages, None);
    assert_eq!(empty_stages_env.force_pipeline_stages, None);
}

#[test]
fn test_cli_mtu_upper_bound_defaults_to_1452() {
    let _env = EnvGuard::acquire();
    std::env::remove_var("HARMONY_MTU_UPPER_BOUND");

    let defaults: Config = parse(&[]).unwrap().into();
    assert_eq!(defaults.mtu_upper_bound, 1452);
    assert_eq!(Config::default().mtu_upper_bound, 1452);
}

#[test]
fn test_cli_mtu_upper_bound_zero_disables_dplpmtud() {
    let _env = EnvGuard::acquire();
    std::env::remove_var("HARMONY_MTU_UPPER_BOUND");

    let cfg: Config = parse(&["--mtu-upper-bound", "0", "contribute"])
        .unwrap()
        .into();
    assert_eq!(cfg.mtu_upper_bound, 0);

    std::env::set_var("HARMONY_MTU_UPPER_BOUND", "0");
    let env_cfg: Config = parse(&["contribute"]).unwrap().into();
    std::env::remove_var("HARMONY_MTU_UPPER_BOUND");
    assert_eq!(env_cfg.mtu_upper_bound, 0);
}

#[test]
fn test_cli_mtu_upper_bound_rejects_sub_1200() {
    let _env = EnvGuard::acquire();
    std::env::remove_var("HARMONY_MTU_UPPER_BOUND");

    for bad in ["1", "576", "1199", "65528"] {
        let err = parse(&["--mtu-upper-bound", bad, "serve"]).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("0") && msg.contains("1200"),
            "rejection for '{bad}' must mention 0 and 1200, got: {msg}"
        );
    }

    // Invalid env value falls back to safe default 1452.
    std::env::set_var("HARMONY_MTU_UPPER_BOUND", "1199");
    let env_fallback: Config = parse(&["serve"]).unwrap().into();
    std::env::remove_var("HARMONY_MTU_UPPER_BOUND");
    assert_eq!(env_fallback.mtu_upper_bound, 1452);
}

#[test]
fn test_cli_mtu_upper_bound_accepts_9000_jumbo() {
    let _env = EnvGuard::acquire();
    std::env::remove_var("HARMONY_MTU_UPPER_BOUND");

    let cfg: Config = parse(&["--mtu-upper-bound", "9000", "contribute"])
        .unwrap()
        .into();
    assert_eq!(cfg.mtu_upper_bound, 9000);

    std::env::set_var("HARMONY_MTU_UPPER_BOUND", "9000");
    let env_cfg: Config = parse(&["contribute"]).unwrap().into();
    assert_eq!(env_cfg.mtu_upper_bound, 9000);

    // Explicit CLI flag overrides env var.
    let cli_override: Config = parse(&["--mtu-upper-bound", "1452", "contribute"])
        .unwrap()
        .into();
    std::env::remove_var("HARMONY_MTU_UPPER_BOUND");
    assert_eq!(cli_override.mtu_upper_bound, 1452);
}

#[test]
fn test_multi_gpu_cli_flags_and_env_parsing() {
    let _env = EnvGuard::acquire();
    std::env::remove_var("HARMONY_GPU_INDEX");
    std::env::remove_var("HARMONY_NO_MULTI_GPU");
    std::env::remove_var("HARMONY_VRAM_HEADROOM_MB");

    let defaults: Config = parse(&["contribute"]).unwrap().into();
    assert_eq!(defaults.gpu_index, None);
    assert!(!defaults.no_multi_gpu);
    assert_eq!(defaults.vram_headroom_mb, None);
    assert!(!defaults.supervisor_child);

    let explicit: Config = parse(&[
        "--gpu-index",
        "0,1",
        "--no-multi-gpu",
        "--vram-headroom-mb",
        "1024",
        "--supervisor-child",
        "contribute",
    ])
    .unwrap()
    .into();
    assert_eq!(explicit.gpu_index, Some(vec![0, 1]));
    assert!(explicit.no_multi_gpu);
    assert_eq!(explicit.vram_headroom_mb, Some(1024));
    assert!(explicit.supervisor_child);

    std::env::set_var("HARMONY_GPU_INDEX", "1");
    std::env::set_var("HARMONY_NO_MULTI_GPU", "1");
    std::env::set_var("HARMONY_VRAM_HEADROOM_MB", "768");
    let from_env: Config = parse(&["contribute"]).unwrap().into();
    std::env::remove_var("HARMONY_GPU_INDEX");
    std::env::remove_var("HARMONY_NO_MULTI_GPU");
    std::env::remove_var("HARMONY_VRAM_HEADROOM_MB");
    assert_eq!(from_env.gpu_index, Some(vec![1]));
    assert!(from_env.no_multi_gpu);
    assert_eq!(from_env.vram_headroom_mb, Some(768));
}

#[test]
fn test_vram_ram_offload_cli_flags_and_env_parsing() {
    let _env = EnvGuard::acquire();
    std::env::remove_var("HARMONY_VRAM_BUDGET_MB");
    std::env::remove_var("HARMONY_RAM_OFFLOAD_MB");
    std::env::remove_var("HARMONY_KV_VRAM_RESERVE_MB");

    let defaults: Config = parse(&["contribute"]).unwrap().into();
    assert_eq!(defaults.vram_budget_mb, None);
    assert_eq!(defaults.ram_offload_mb, 0);
    assert_eq!(defaults.kv_vram_reserve_mb, None);

    let explicit: Config = parse(&[
        "--vram-budget-mb",
        "4096",
        "--ram-offload-mb",
        "8192",
        "--kv-vram-reserve-mb",
        "512",
        "contribute",
    ])
    .unwrap()
    .into();
    assert_eq!(explicit.vram_budget_mb, Some(4096));
    assert_eq!(explicit.ram_offload_mb, 8192);
    assert_eq!(explicit.kv_vram_reserve_mb, Some(512));

    std::env::set_var("HARMONY_VRAM_BUDGET_MB", "3500");
    std::env::set_var("HARMONY_RAM_OFFLOAD_MB", "4096");
    std::env::set_var("HARMONY_KV_VRAM_RESERVE_MB", "256");
    let from_env: Config = parse(&["contribute"]).unwrap().into();
    std::env::remove_var("HARMONY_VRAM_BUDGET_MB");
    std::env::remove_var("HARMONY_RAM_OFFLOAD_MB");
    std::env::remove_var("HARMONY_KV_VRAM_RESERVE_MB");
    assert_eq!(from_env.vram_budget_mb, Some(3500));
    assert_eq!(from_env.ram_offload_mb, 4096);
    assert_eq!(from_env.kv_vram_reserve_mb, Some(256));

    // M6 phase-aware offload flags & env overrides.
    std::env::remove_var("HARMONY_OFFLOAD_MODE");
    std::env::remove_var("HARMONY_OFFLOAD_RING_SLOTS");
    std::env::remove_var("HARMONY_OFFLOAD_MAX_STAGING_MB");
    std::env::remove_var("HARMONY_PCIE_H2D_GBPS");

    let m6_default: Config = parse(&["contribute"]).unwrap().into();
    assert_eq!(
        m6_default.offload_mode,
        compute_plane::offload::OffloadMode::Auto
    );
    assert_eq!(m6_default.offload_ring_slots, 2);
    assert_eq!(m6_default.offload_max_staging_mb, None);
    assert_eq!(m6_default.pcie_h2d_gbps, None);

    let m6_cli: Config = parse(&[
        "--offload-mode",
        "always-cpu-ram",
        "--offload-ring-slots",
        "4",
        "--offload-max-staging-mb",
        "1024",
        "--pcie-h2d-gbps",
        "12.0",
        "contribute",
    ])
    .unwrap()
    .into();
    assert_eq!(
        m6_cli.offload_mode,
        compute_plane::offload::OffloadMode::AlwaysCpuRam
    );
    assert_eq!(m6_cli.offload_ring_slots, 4);
    assert_eq!(m6_cli.offload_max_staging_mb, Some(1024));
    assert_eq!(m6_cli.pcie_h2d_gbps, Some(12.0));

    std::env::set_var("HARMONY_OFFLOAD_MODE", "always-gpu-prefetch");
    std::env::set_var("HARMONY_OFFLOAD_RING_SLOTS", "3");
    std::env::set_var("HARMONY_OFFLOAD_MAX_STAGING_MB", "512");
    std::env::set_var("HARMONY_PCIE_H2D_GBPS", "6.5");
    let m6_env: Config = parse(&["contribute"]).unwrap().into();
    std::env::remove_var("HARMONY_OFFLOAD_MODE");
    std::env::remove_var("HARMONY_OFFLOAD_RING_SLOTS");
    std::env::remove_var("HARMONY_OFFLOAD_MAX_STAGING_MB");
    std::env::remove_var("HARMONY_PCIE_H2D_GBPS");
    assert_eq!(
        m6_env.offload_mode,
        compute_plane::offload::OffloadMode::AlwaysGpuPrefetch
    );
    assert_eq!(m6_env.offload_ring_slots, 3);
    assert_eq!(m6_env.offload_max_staging_mb, Some(512));
    assert_eq!(m6_env.pcie_h2d_gbps, Some(6.5));
}

#[test]
fn mtu_profile_flag_and_env_resolve_overlay_safe_bounds() {
    let _env = EnvGuard::acquire();
    std::env::remove_var("HARMONY_MTU_PROFILE");
    std::env::remove_var("HARMONY_MTU_UPPER_BOUND");

    let wifi_cfg: Config = parse(&["--mtu-profile", "wifi", "contribute"])
        .unwrap()
        .into();
    assert_eq!(wifi_cfg.mtu_profile, control_plane::MtuProfile::Wifi);
    assert_eq!(wifi_cfg.mtu_upper_bound, 1360);

    let vpn_cfg: Config = parse(&["--mtu-profile", "vpn-overlay", "contribute"])
        .unwrap()
        .into();
    assert_eq!(vpn_cfg.mtu_profile, control_plane::MtuProfile::VpnOverlay);
    assert_eq!(vpn_cfg.mtu_upper_bound, 1280);

    std::env::set_var("HARMONY_MTU_PROFILE", "vpn-overlay");
    let env_cfg: Config = parse(&["contribute"]).unwrap().into();
    assert_eq!(env_cfg.mtu_profile, control_plane::MtuProfile::VpnOverlay);
    assert_eq!(env_cfg.mtu_upper_bound, 1280);

    // Explicit --mtu-upper-bound overrides --mtu-profile.
    let explicit_cfg: Config = parse(&["--mtu-upper-bound", "1400", "contribute"])
        .unwrap()
        .into();
    assert_eq!(explicit_cfg.mtu_upper_bound, 1400);
    std::env::remove_var("HARMONY_MTU_PROFILE");
    std::env::remove_var("HARMONY_MTU_UPPER_BOUND");
}

#[test]
fn cli_honors_harmony_airgap_alias_no_mmap_and_redacts_secrets_in_debug() {
    let _env = EnvGuard::acquire();
    std::env::remove_var("HARMONY_AIR_GAPPED");
    std::env::remove_var("HARMONY_AIRGAP");
    std::env::remove_var("HARMONY_NO_MMAP");

    std::env::set_var("HARMONY_AIRGAP", "1");
    std::env::set_var("HARMONY_NO_MMAP", "true");
    let cfg: Config = parse(&[
        "--api-key",
        "super-secret-api-key",
        "--cluster-secret",
        "super-secret-cluster-key",
        "serve",
    ])
    .unwrap()
    .into();
    std::env::remove_var("HARMONY_AIRGAP");
    std::env::remove_var("HARMONY_NO_MMAP");

    assert!(cfg.air_gapped);
    assert!(cfg.require_model_checksums);
    assert!(cfg.no_mmap);

    let dbg = format!("{cfg:?}");
    assert!(!dbg.contains("super-secret-api-key"), "{dbg}");
    assert!(!dbg.contains("super-secret-cluster-key"), "{dbg}");
    assert!(dbg.contains("[REDACTED]"), "{dbg}");
}

#[test]
fn cli_resolves_independent_kv_cache_dtypes_from_flags_and_env() {
    let _env = EnvGuard::acquire();
    std::env::remove_var("HARMONY_KV_CACHE_TYPE");
    std::env::remove_var("HARMONY_KV_CACHE_TYPE_K");
    std::env::remove_var("HARMONY_KV_CACHE_TYPE_V");

    // 1. Default is F16/F16.
    let def: Config = parse(&["serve"]).unwrap().into();
    assert_eq!(def.cache_type_k, protocol::KvCacheDType::F16);
    assert_eq!(def.cache_type_v, protocol::KvCacheDType::F16);

    // 2. Shared HARMONY_KV_CACHE_TYPE sets both; HARMONY_KV_CACHE_TYPE_V overrides V.
    std::env::set_var("HARMONY_KV_CACHE_TYPE", "q8_0");
    std::env::set_var("HARMONY_KV_CACHE_TYPE_V", "q4_0");
    let env_cfg: Config = parse(&["serve"]).unwrap().into();
    assert_eq!(env_cfg.cache_type_k, protocol::KvCacheDType::Q8_0);
    assert_eq!(env_cfg.cache_type_v, protocol::KvCacheDType::Q4_0);

    // 3. Explicit CLI flags override env vars.
    let cli_cfg: Config = parse(&["--cache-type-k", "q4_0", "--cache-type-v", "f16", "serve"])
        .unwrap()
        .into();
    std::env::remove_var("HARMONY_KV_CACHE_TYPE");
    std::env::remove_var("HARMONY_KV_CACHE_TYPE_K");
    std::env::remove_var("HARMONY_KV_CACHE_TYPE_V");
    assert_eq!(cli_cfg.cache_type_k, protocol::KvCacheDType::Q4_0);
    assert_eq!(cli_cfg.cache_type_v, protocol::KvCacheDType::F16);
}

#[test]
fn planner_objective_cli_and_env_parsing() {
    let _env = EnvGuard::acquire();
    std::env::remove_var("HARMONY_PLANNER_OBJECTIVE");

    let defaults: Config = parse(&["serve"]).unwrap().into();
    assert_eq!(
        defaults.planner_objective,
        protocol::AllocationObjective::Latency
    );

    for (raw, expected) in [
        ("latency", protocol::AllocationObjective::Latency),
        ("throughput", protocol::AllocationObjective::Throughput),
        ("capacity", protocol::AllocationObjective::Capacity),
    ] {
        let cfg: Config = parse(&["--planner-objective", raw, "serve"])
            .unwrap()
            .into();
        assert_eq!(cfg.planner_objective, expected);
    }
    assert!(parse(&["--planner-objective", "bogus", "serve"]).is_err());

    std::env::set_var("HARMONY_PLANNER_OBJECTIVE", "capacity");
    let from_env: Config = parse(&["serve"]).unwrap().into();
    assert_eq!(
        from_env.planner_objective,
        protocol::AllocationObjective::Capacity
    );

    // Invalid env falls back to Latency cleanly.
    std::env::set_var("HARMONY_PLANNER_OBJECTIVE", "not-an-objective");
    let fallback: Config = parse(&["serve"]).unwrap().into();
    std::env::remove_var("HARMONY_PLANNER_OBJECTIVE");
    assert_eq!(
        fallback.planner_objective,
        protocol::AllocationObjective::Latency
    );
}

#[test]
fn inference_receipts_and_eu_ai_act_provenance_precedence_and_print_config() {
    let _env = EnvGuard::acquire();
    std::env::remove_var("HARMONY_INFERENCE_RECEIPTS");
    std::env::remove_var("HARMONY_EU_AI_ACT_PROVENANCE");

    let defaults: Config = parse(&["serve"]).unwrap().into();
    assert!(!defaults.inference_receipts);
    assert!(!defaults.eu_ai_act_provenance);
    let printed_default = super::print_config::format_effective_config(&defaults);
    assert!(printed_default.contains("inference_receipts:    false"));
    assert!(printed_default.contains("eu_ai_act_provenance:  false"));

    // worker.toml enables both when CLI and env are unset
    let dir = std::env::temp_dir().join(format!("harmony-cli-receipts-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let toml_path = dir.join("worker.toml");
    std::fs::write(
        &toml_path,
        "inference_receipts = true\neu_ai_act_provenance = true\n",
    )
    .unwrap();
    let table = super::worker_toml::parse_worker_toml(
        &std::fs::read_to_string(&toml_path).unwrap(),
        &toml_path,
    )
    .unwrap();
    let args_bare = parse(&["serve"]).unwrap();
    let mut cfg_toml: Config = args_bare.clone().into();
    super::worker_toml::apply_worker_toml_table(&mut cfg_toml, &args_bare, &table).unwrap();
    assert!(cfg_toml.inference_receipts);
    assert!(cfg_toml.eu_ai_act_provenance);

    // env overrides worker.toml (HARMONY_INFERENCE_RECEIPTS=0 beats worker.toml true)
    std::env::set_var("HARMONY_INFERENCE_RECEIPTS", "0");
    std::env::set_var("HARMONY_EU_AI_ACT_PROVENANCE", "1");
    let mut cfg_env: Config = args_bare.clone().into();
    super::worker_toml::apply_worker_toml_table(&mut cfg_env, &args_bare, &table).unwrap();
    assert!(!cfg_env.inference_receipts);
    assert!(cfg_env.eu_ai_act_provenance);

    // CLI overrides env=0
    let cli_cfg: Config = parse(&["--inference-receipts", "--eu-ai-act-provenance", "serve"])
        .unwrap()
        .into();
    assert!(cli_cfg.inference_receipts);
    assert!(cli_cfg.eu_ai_act_provenance);
    let printed_on = super::print_config::format_effective_config(&cli_cfg);
    assert!(printed_on.contains("inference_receipts:    true"));
    assert!(printed_on.contains("eu_ai_act_provenance:  true"));

    std::env::remove_var("HARMONY_INFERENCE_RECEIPTS");
    std::env::remove_var("HARMONY_EU_AI_ACT_PROVENANCE");
}

#[test]
fn a2a_grpc_url_precedence_and_print_config() {
    let _env = EnvGuard::acquire();
    std::env::remove_var("HARMONY_A2A_GRPC_URL");

    let defaults: Config = parse(&["serve"]).unwrap().into();
    assert_eq!(defaults.a2a_grpc_url, None);
    let printed_default = super::print_config::format_effective_config(&defaults);
    assert!(printed_default.contains("a2a_grpc_url:          (none)"));

    let dir = std::env::temp_dir().join(format!("harmony-cli-grpc-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let toml_path = dir.join("worker.toml");
    std::fs::write(&toml_path, "a2a_grpc_url = \"https://toml.local:9090\"\n").unwrap();
    let table = super::worker_toml::parse_worker_toml(
        &std::fs::read_to_string(&toml_path).unwrap(),
        &toml_path,
    )
    .unwrap();
    let args_bare = parse(&["serve"]).unwrap();
    let mut cfg_toml: Config = args_bare.clone().into();
    super::worker_toml::apply_worker_toml_table(&mut cfg_toml, &args_bare, &table).unwrap();
    assert_eq!(
        cfg_toml.a2a_grpc_url.as_deref(),
        Some("https://toml.local:9090")
    );

    std::env::set_var("HARMONY_A2A_GRPC_URL", "https://env.local:9090");
    let mut cfg_env: Config = args_bare.clone().into();
    super::worker_toml::apply_worker_toml_table(&mut cfg_env, &args_bare, &table).unwrap();
    assert_eq!(
        cfg_env.a2a_grpc_url.as_deref(),
        Some("https://env.local:9090")
    );

    let cli_cfg: Config = parse(&["--a2a-grpc-url", "https://cli.local:9090", "serve"])
        .unwrap()
        .into();
    assert_eq!(
        cli_cfg.a2a_grpc_url.as_deref(),
        Some("https://cli.local:9090")
    );
    let printed_on = super::print_config::format_effective_config(&cli_cfg);
    assert!(printed_on.contains("a2a_grpc_url:          https://cli.local:9090"));

    std::env::remove_var("HARMONY_A2A_GRPC_URL");
    let _ = std::fs::remove_dir_all(&dir);
}
