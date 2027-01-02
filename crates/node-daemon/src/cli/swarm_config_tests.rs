use super::*;
use crate::cli::{CliArgs, NodeMode};
use clap::Parser;
use std::net::{IpAddr, Ipv4Addr, UdpSocket};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_test_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "harmony_cfg_{tag}_{}_{}",
        std::process::id(),
        nanos
    ));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

#[test]
fn swarm_uri_round_trips_and_rejects_malformed_inputs() {
    let peer_id = "a".repeat(64);
    let uri = SwarmJoinUri {
        peer_id: peer_id.clone(),
        host: "192.168.1.42".to_string(),
        port: 7777,
        token: "deadbeef01234567".to_string(),
        exp: None,
        sig: None,
    };
    let encoded = uri.format_swarm_uri();
    assert_eq!(
        encoded,
        format!("swarm://{peer_id}@192.168.1.42:7777?token=deadbeef01234567")
    );
    let decoded = parse_swarm_uri(&encoded).unwrap();
    assert_eq!(decoded, uri);
    assert_eq!(
        decoded.to_bootstrap_peer(),
        format!("{peer_id}@192.168.1.42:7777")
    );

    // Legacy ?secret= query parameter remains supported.
    let legacy_secret_uri = format!("swarm://{peer_id}@192.168.1.42:7777?secret=deadbeef01234567");
    assert_eq!(parse_swarm_uri(&legacy_secret_uri).unwrap(), uri);

    for bad in [
        "",
        "http://abc@127.0.0.1:7777?token=123",
        "swarm://127.0.0.1:7777?token=123",
        &format!("swarm://{peer_id}@127.0.0.1?token=123"),
        &format!("swarm://{peer_id}@127.0.0.1:7777"),
        &format!("swarm://{peer_id}@127.0.0.1:7777?token="),
        "swarm://shortpeer@127.0.0.1:7777?token=123",
        &format!("swarm://{peer_id}@127.0.0.1:7777?exp=9999999999"),
        &format!("swarm://{peer_id}@127.0.0.1:7777?sig={}", "b".repeat(64)),
        &format!(
            "swarm://{peer_id}@127.0.0.1:7777?token=abc&exp=9999999999&sig={}",
            "b".repeat(64)
        ),
    ] {
        assert!(parse_swarm_uri(bad).is_err(), "expected err for {bad}");
    }
}

#[test]
fn invite_ttl_and_expiring_swarm_uri_round_trip_and_reject_expired() {
    assert_eq!(parse_invite_ttl("30s").unwrap(), 30);
    assert_eq!(parse_invite_ttl("15m").unwrap(), 900);
    assert_eq!(parse_invite_ttl("1h").unwrap(), 3600);
    assert_eq!(parse_invite_ttl("2d").unwrap(), 172_800);
    assert_eq!(parse_invite_ttl("120").unwrap(), 120);
    for bad_ttl in ["", "0", "0h", "-5m", "1w", "abc"] {
        assert!(
            parse_invite_ttl(bad_ttl).is_err(),
            "expected err for {bad_ttl}"
        );
    }

    let peer_id = "d".repeat(64);
    let invite = build_expiring_invite_uri(
        &peer_id,
        "192.168.1.99",
        7777,
        "cluster-secret-256-bit-material",
        3600,
    )
    .unwrap();
    assert!(invite.token.is_empty());
    let exp = invite.exp.expect("exp set");
    let sig = invite.sig.as_deref().expect("sig set");
    assert_eq!(sig.len(), 64);

    let encoded = invite.format_swarm_uri();
    assert!(encoded.contains(&format!("?exp={exp}&sig={sig}")));
    assert!(!encoded.contains("cluster-secret-256-bit-material"));

    let decoded = parse_swarm_uri(&encoded).unwrap();
    assert_eq!(decoded, invite);

    let expired_uri = format!("swarm://{peer_id}@192.168.1.99:7777?exp=1000&sig={sig}");
    let expired_err = parse_swarm_uri(&expired_uri).unwrap_err();
    assert!(expired_err.to_string().contains("expired"), "{expired_err}");
}

#[test]
fn select_lan_ip_falls_back_to_loopback_when_offline_or_unspecified() {
    assert_eq!(
        select_lan_ip(Some(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 55)))),
        IpAddr::V4(Ipv4Addr::new(192, 168, 1, 55))
    );
    assert_eq!(
        select_lan_ip(Some(IpAddr::V4(Ipv4Addr::UNSPECIFIED))),
        IpAddr::V4(Ipv4Addr::LOCALHOST)
    );
    assert_eq!(select_lan_ip(None), IpAddr::V4(Ipv4Addr::LOCALHOST));
}

#[test]
fn probe_available_udp_port_increments_past_bound_port() {
    let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
    let busy_port = sock.local_addr().unwrap().port();
    let picked = probe_available_udp_port(IpAddr::V4(Ipv4Addr::LOCALHOST), busy_port, 16).unwrap();
    assert!(
        picked > busy_port,
        "expected port > {busy_port}, got {picked}"
    );
    drop(sock);
}

#[test]
fn ensure_cluster_secret_and_port_identity_persist_deterministically() {
    let dir = temp_test_dir("secret_id");

    let (secret_path, secret1) = ensure_cluster_secret(&dir).unwrap();
    assert_eq!(secret_path, dir.join("cluster.secret"));
    assert_eq!(secret1.len(), 64);
    let (_, secret2) = ensure_cluster_secret(&dir).unwrap();
    assert_eq!(secret1, secret2);

    let (id_path_7777, peer_7777) = resolve_identity_for_port(&dir, 7777).unwrap();
    assert_eq!(id_path_7777, dir.join("identity.key"));
    assert_eq!(peer_7777.len(), 64);

    let (id_path_7778, peer_7778) = resolve_identity_for_port(&dir, 7778).unwrap();
    assert_eq!(id_path_7778, dir.join("identity-7778.key"));
    assert_ne!(peer_7777, peer_7778);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn saved_swarm_config_toml_round_trips_and_maps_all_runtime_flags() {
    let _env = crate::cli::tests::EnvGuard::acquire();
    let dir = temp_test_dir("toml_cfg");
    let model_dir = dir.join("qwen-local");
    std::fs::create_dir_all(&model_dir).unwrap();
    let tok_path = model_dir.join("tokenizer.json");
    std::fs::write(&tok_path, "{}").unwrap();

    let saved = SavedSwarmConfig {
        schema_version: 1,
        role: SwarmRole::GatewayWorker,
        listen_addr: "0.0.0.0:7778".to_string(),
        http_listen_addr: "127.0.0.1:8787".to_string(),
        identity_file: dir.join("identity-7778.key"),
        cluster_secret_file: dir.join("cluster.secret"),
        bootstrap_peers: vec![format!("{}@192.168.1.10:7777", "b".repeat(64))],
        model_source: ModelSourceConfig::Local {
            candle_model: model_dir.clone(),
            tokenizer_path: tok_path.clone(),
        },
        layers: "14-28".to_string(),
        resource_preset: WizardResourcePreset::Balanced,
        contribute_ram_gb: 8.5,
        contribute_vram_gb: 6.0,
        air_gapped: false,
        wire_quant: Some(protocol::WireQuantMode::Auto),
        mtu_upper_bound: None,
        spillover_policy: None,
        kv_quant: None,
        vram_budget_mb: None,
        moe_cpu_repack: None,
        gpu_keepalive: None,
        updated_at_unix_ms: 1_700_000_000_000,
    };

    let toml_path = save_swarm_config(&dir, &saved).unwrap();
    assert_eq!(toml_path, dir.join("config.toml"));
    assert!(!dir.join("config.toml.part").exists());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&toml_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "config.toml must have 0600 permissions");
    }
    let loaded = load_swarm_config(&dir).unwrap().unwrap();
    assert_eq!(loaded, saved);

    let base_args = CliArgs::try_parse_from(["harmony"]).unwrap();
    let runtime = build_runtime_config(&loaded, &base_args).unwrap();
    assert_eq!(runtime.mode, NodeMode::Hybrid);
    assert!(runtime.serve_http);
    assert_eq!(runtime.http_listen_addr, "127.0.0.1:8787");
    assert_eq!(runtime.listen_addr, "0.0.0.0:7778");
    assert!(
        !runtime.lan_discovery,
        "port 7778 disables UDP 7778 LAN beacon to avoid self-collision"
    );
    assert_eq!(
        runtime.identity_file.as_deref(),
        Some(saved.identity_file.as_path())
    );
    assert_eq!(
        runtime.cluster_secret_file.as_deref(),
        Some(saved.cluster_secret_file.as_path())
    );
    assert_eq!(runtime.bootstrap_peers, saved.bootstrap_peers);
    assert_eq!(runtime.candle_model.as_deref(), Some(model_dir.as_path()));
    assert_eq!(runtime.tokenizer_path.as_deref(), Some(tok_path.as_path()));
    assert_eq!(runtime.layers, Some((14, 28)));
    assert!(!runtime.auto_assign_layers);
    assert_eq!(runtime.contribute_ram_gb, Some(8.5));
    assert_eq!(runtime.contribute_vram_gb, Some(6.0));
    assert!(!runtime.air_gapped);
    assert_eq!(runtime.wire_quant_mode, protocol::WireQuantMode::Auto);
    assert!(runtime.wire_quant_explicit);

    // Explicit CLI --wire-quant overrides saved config.toml wire_quant
    let cli_override = CliArgs::try_parse_from(["harmony", "--wire-quant", "int8"]).unwrap();
    let overridden_rt = build_runtime_config(&loaded, &cli_override).unwrap();
    assert_eq!(overridden_rt.wire_quant_mode, protocol::WireQuantMode::Int8);
    assert_eq!(
        overridden_rt.effective_wire_dtype(),
        protocol::WireDType::Int8PerToken
    );

    let mut air_gapped_saved = saved.clone();
    air_gapped_saved.listen_addr = "0.0.0.0:7777".to_string();
    air_gapped_saved.air_gapped = true;
    let air_gapped_rt = build_runtime_config(&air_gapped_saved, &base_args).unwrap();
    assert!(air_gapped_rt.air_gapped);
    assert!(!air_gapped_rt.lan_discovery);
    assert!(air_gapped_rt.trusted_providers.is_empty());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_saved_swarm_config_roundtrips_mtu_upper_bound() {
    let _env = crate::cli::tests::EnvGuard::acquire();
    std::env::remove_var("HARMONY_MTU_UPPER_BOUND");
    let dir = temp_test_dir("toml_mtu_cfg");
    let model_dir = dir.join("qwen-local");
    std::fs::create_dir_all(&model_dir).unwrap();
    let tok_path = model_dir.join("tokenizer.json");
    std::fs::write(&tok_path, "{}").unwrap();

    let saved = SavedSwarmConfig {
        schema_version: 1,
        role: SwarmRole::GatewayWorker,
        listen_addr: "0.0.0.0:7777".to_string(),
        http_listen_addr: "127.0.0.1:8787".to_string(),
        identity_file: dir.join("identity.key"),
        cluster_secret_file: dir.join("cluster.secret"),
        bootstrap_peers: vec![format!("{}@192.168.1.10:7777", "b".repeat(64))],
        model_source: ModelSourceConfig::Local {
            candle_model: model_dir,
            tokenizer_path: tok_path,
        },
        layers: "auto".to_string(),
        resource_preset: WizardResourcePreset::Balanced,
        contribute_ram_gb: 8.0,
        contribute_vram_gb: 6.0,
        air_gapped: false,
        wire_quant: None,
        mtu_upper_bound: Some(9000),
        spillover_policy: None,
        kv_quant: None,
        vram_budget_mb: None,
        moe_cpu_repack: None,
        gpu_keepalive: None,
        updated_at_unix_ms: 1_700_000_000_000,
    };

    save_swarm_config(&dir, &saved).unwrap();
    let loaded = load_swarm_config(&dir).unwrap().unwrap();
    assert_eq!(loaded.mtu_upper_bound, Some(9000));

    let base_args = CliArgs::try_parse_from(["harmony"]).unwrap();
    let runtime = build_runtime_config(&loaded, &base_args).unwrap();
    assert_eq!(runtime.mtu_upper_bound, 9000);

    // Explicit CLI --mtu-upper-bound overrides saved config.toml value.
    let cli_override = CliArgs::try_parse_from(["harmony", "--mtu-upper-bound", "0"]).unwrap();
    let overridden = build_runtime_config(&loaded, &cli_override).unwrap();
    assert_eq!(overridden.mtu_upper_bound, 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn saved_swarm_config_round_trips_wire_quant_aswt_int8_and_spillover_policy() {
    let dir = temp_test_dir("toml_aswt_spillover_cfg");
    let model_dir = dir.join("qwen-local");
    std::fs::create_dir_all(&model_dir).unwrap();
    let tok_path = model_dir.join("tokenizer.json");
    std::fs::write(&tok_path, "{}").unwrap();

    let saved = SavedSwarmConfig {
        schema_version: 1,
        role: SwarmRole::GatewayWorker,
        listen_addr: "0.0.0.0:7777".to_string(),
        http_listen_addr: "127.0.0.1:8787".to_string(),
        identity_file: dir.join("identity.key"),
        cluster_secret_file: dir.join("cluster.secret"),
        bootstrap_peers: Vec::new(),
        model_source: ModelSourceConfig::Local {
            candle_model: model_dir,
            tokenizer_path: tok_path,
        },
        layers: "auto".to_string(),
        resource_preset: WizardResourcePreset::Balanced,
        contribute_ram_gb: 8.0,
        contribute_vram_gb: 6.0,
        air_gapped: false,
        wire_quant: Some(protocol::WireQuantMode::Int8),
        mtu_upper_bound: None,
        spillover_policy: Some(protocol::SpilloverPolicy::AllowCpuHotPath),
        kv_quant: None,
        vram_budget_mb: None,
        moe_cpu_repack: None,
        gpu_keepalive: None,
        updated_at_unix_ms: 1_700_000_000_000,
    };

    save_swarm_config(&dir, &saved).unwrap();
    let loaded = load_swarm_config(&dir).unwrap().unwrap();
    assert_eq!(loaded.wire_quant, Some(protocol::WireQuantMode::Int8));
    assert_eq!(
        loaded.spillover_policy,
        Some(protocol::SpilloverPolicy::AllowCpuHotPath)
    );

    let base_args = CliArgs::try_parse_from(["harmony"]).unwrap();
    let runtime = build_runtime_config(&loaded, &base_args).unwrap();
    assert_eq!(runtime.wire_quant_mode, protocol::WireQuantMode::Int8);
    assert!(runtime.wire_quant_explicit);
    assert_eq!(
        runtime.effective_wire_dtype(),
        protocol::WireDType::Int8PerToken
    );
    assert_eq!(
        runtime.spillover_policy,
        protocol::SpilloverPolicy::AllowCpuHotPath
    );
    assert!(runtime.spillover_policy_explicit);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn resolve_unified_enforces_cli_env_worker_toml_config_toml_node_profile_defaults() {
    let _env = crate::cli::tests::EnvGuard::acquire();
    let dir = temp_test_dir("u04_precedence");
    let worker_toml_path = dir.join("worker.toml");
    std::fs::write(
        &worker_toml_path,
        "hf_model = \"Qwen/FromWorkerToml\"\nvram_budget_mb = 4096\nmoe_cpu_repack = \"off\"\n",
    )
    .unwrap();

    let saved = SavedSwarmConfig {
        schema_version: 1,
        role: SwarmRole::GatewayWorker,
        listen_addr: "0.0.0.0:7777".into(),
        http_listen_addr: "127.0.0.1:8787".into(),
        identity_file: dir.join("node-identity.key"),
        cluster_secret_file: dir.join("cluster.secret"),
        bootstrap_peers: vec![],
        model_source: ModelSourceConfig::HuggingFace {
            repo_id: "Qwen/FromConfigToml".into(),
        },
        layers: "auto".into(),
        resource_preset: WizardResourcePreset::Balanced,
        contribute_ram_gb: 8.0,
        contribute_vram_gb: 4.0,
        air_gapped: false,
        wire_quant: Some(protocol::WireQuantMode::Int8),
        mtu_upper_bound: None,
        spillover_policy: None,
        kv_quant: None,
        vram_budget_mb: Some(2048),
        moe_cpu_repack: Some(protocol::moe::CpuRepackMode::Force),
        gpu_keepalive: None,
        updated_at_unix_ms: 1_700_000_000_000,
    };

    let legacy_profile = crate::orchestrator::scanner::NodeProfile {
        schema_version: 1,
        updated_at_unix_ms: 1_700_000_000_000,
        workload: crate::orchestrator::model_catalog::WorkloadKind::AllRounder,
        preset: crate::orchestrator::scanner::ResourcePreset::Balanced,
        selected_model_id: "Qwen/FromLegacyProfile".into(),
        provider_id: "huggingface".into(),
        repo_id: "Qwen/FromLegacyProfile".into(),
        contribute_ram_gb: 2.0,
        contribute_vram_gb: 1.0,
        rayon_num_threads: 4,
        layers: Some("0-4".into()),
        rag_max_context_tokens: 2048,
        max_knowledge_gb: 1.0,
        trusted_providers: vec![],
        advanced_tuning: None,
        api_token: None,
        cluster_secret: None,
        credentials_revealed: None,
    };

    // 1. Defaults check when nothing overrides them.
    let bare = CliArgs::try_parse_from(["harmony"]).unwrap();
    let defaults_cfg = Config::resolve_unified(bare, None, None).unwrap();
    assert_eq!(
        defaults_cfg.moe.cpu_repack,
        protocol::moe::CpuRepackMode::Auto
    );
    assert_eq!(
        defaults_cfg.moe_vram_policy,
        compute_plane::moe::placement_policy::MoeVramPolicyKind::Adaptive
    );
    assert_eq!(defaults_cfg.kv_quant, protocol::KvQuantMode::Auto);
    assert!(defaults_cfg.calibrate_startup);
    assert_eq!(
        defaults_cfg.gpu_keepalive,
        crate::gpu_power::GpuKeepaliveMode::Off
    );

    // 2. worker.toml > config.toml > node-profile.json
    let args_wt =
        CliArgs::try_parse_from(["harmony", "--config", worker_toml_path.to_str().unwrap()])
            .unwrap();
    let cfg_wt = Config::resolve_unified(args_wt, Some(&saved), Some(&legacy_profile)).unwrap();
    assert_eq!(cfg_wt.hf_model.as_deref(), Some("Qwen/FromWorkerToml"));
    assert_eq!(cfg_wt.vram_budget_mb, Some(4096));
    assert_eq!(cfg_wt.moe.cpu_repack, protocol::moe::CpuRepackMode::Off);
    // Field only in config.toml beats node-profile.json:
    assert_eq!(cfg_wt.contribute_ram_gb, Some(8.0));
    assert_eq!(cfg_wt.wire_quant_mode, protocol::WireQuantMode::Int8);
    // Field only in node-profile.json is used as legacy fallback:
    assert_eq!(cfg_wt.rag_max_context_tokens, 2048);

    // 3. env > worker.toml > config.toml
    std::env::set_var("HARMONY_VRAM_BUDGET_MB", "6144");
    let args_env =
        CliArgs::try_parse_from(["harmony", "--config", worker_toml_path.to_str().unwrap()])
            .unwrap();
    let cfg_env = Config::resolve_unified(args_env, Some(&saved), Some(&legacy_profile)).unwrap();
    assert_eq!(cfg_env.vram_budget_mb, Some(6144));

    // 4. CLI > env > worker.toml > config.toml
    let args_cli = CliArgs::try_parse_from([
        "harmony",
        "--config",
        worker_toml_path.to_str().unwrap(),
        "--vram-budget-mb",
        "8192",
    ])
    .unwrap();
    let cfg_cli = Config::resolve_unified(args_cli, Some(&saved), Some(&legacy_profile)).unwrap();
    std::env::remove_var("HARMONY_VRAM_BUDGET_MB");
    assert_eq!(cfg_cli.vram_budget_mb, Some(8192));

    let _ = std::fs::remove_dir_all(&dir);
}
