use super::*;
use crate::cli::swarm_config::{load_swarm_config, save_swarm_config, SwarmJoinUri};
use crate::cli::{CliArgs, NodeMode};
use clap::Parser;
use std::io::Cursor;
use std::net::{IpAddr, Ipv4Addr, UdpSocket};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_test_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "harmony_wiz_{tag}_{}_{}",
        std::process::id(),
        nanos
    ));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn sample_hw() -> WizardHardwareSummary {
    WizardHardwareSummary {
        physical_cores: 8,
        available_ram_mb: 16_384,
        total_ram_mb: 32_768,
        gpu_names: vec!["RTX 4070 (7842 MB usable)".to_string()],
        usable_vram_mb: 7842,
        gpu_backend_compiled: true,
        nvidia_gpu_detected: true,
    }
}

fn sample_opts(dir: PathBuf, base_port: u16) -> WizardRunOpts {
    WizardRunOpts {
        data_dir: dir,
        base_port,
        http_listen_addr: "127.0.0.1:8787".to_string(),
        lan_ip: IpAddr::V4(Ipv4Addr::new(192, 168, 1, 50)),
        hardware: sample_hw(),
    }
}

#[test]
fn gateway_worker_local_model_retries_bad_path_and_populates_all_flags() {
    let _env = crate::cli::tests::EnvGuard::acquire();
    let dir = temp_test_dir("gw_local");
    let model_dir = dir.join("my-qwen");
    std::fs::create_dir_all(&model_dir).unwrap();
    std::fs::write(model_dir.join("config.json"), "{}").unwrap();
    std::fs::write(model_dir.join("model.safetensors"), "stub").unwrap();
    std::fs::write(model_dir.join("tokenizer.json"), "{}").unwrap();

    let bad_path = dir.join("does-not-exist");
    let transcript = format!(
        "1\n1\n{}\n{}\n2\n0-14\n1\n",
        bad_path.display(),
        model_dir.display()
    );
    let mut input = Cursor::new(transcript.into_bytes());
    let mut output = Vec::new();
    let base_args = CliArgs::try_parse_from(["harmony"]).unwrap();

    let sock = UdpSocket::bind("0.0.0.0:0").unwrap();
    let port = sock.local_addr().unwrap().port();
    drop(sock);

    let res = run_wizard_with_opts(
        &base_args,
        sample_opts(dir.clone(), port),
        &mut input,
        &mut output,
    )
    .unwrap();

    let out_text = String::from_utf8(output).unwrap();
    assert!(out_text.contains("not found") || out_text.contains("invalid"));
    assert!(res.newly_configured);
    assert_eq!(res.saved.role, SwarmRole::GatewayWorker);
    assert_eq!(res.runtime.mode, NodeMode::Hybrid);
    assert!(res.runtime.serve_http);
    assert_eq!(
        res.runtime.candle_model.as_deref(),
        Some(model_dir.as_path())
    );
    assert_eq!(
        res.runtime.tokenizer_path.as_deref(),
        Some(model_dir.join("tokenizer.json").as_path())
    );
    assert_eq!(res.runtime.layers, Some((0, 14)));
    assert!(!res.runtime.auto_assign_layers);
    assert!(res
        .runtime
        .cluster_secret_file
        .as_ref()
        .is_some_and(|p| p.is_file()));
    assert!(res
        .runtime
        .identity_file
        .as_ref()
        .is_some_and(|p| p.is_file()));
    assert_eq!(res.runtime.contribute_ram_gb, Some(8.0));
    assert_eq!(res.runtime.contribute_vram_gb, Some(6.1));

    let join_uri = res.join_uri.expect("gateway+worker emits join URI");
    let parsed_uri = crate::cli::swarm_config::parse_swarm_uri(&join_uri).unwrap();
    assert_eq!(parsed_uri.host, "192.168.1.50");
    assert_eq!(parsed_uri.port, port);

    assert!(load_swarm_config(&dir).unwrap().is_some());
    assert!(dir.join("node-profile.json").is_file());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn worker_join_swarm_uri_retries_malformed_and_increments_busy_port() {
    let _env = crate::cli::tests::EnvGuard::acquire();
    let dir = temp_test_dir("worker_join");
    let occupied = UdpSocket::bind("0.0.0.0:0").unwrap();
    let busy_port = occupied.local_addr().unwrap().port();

    let seed_peer = "c".repeat(64);
    let uri = SwarmJoinUri {
        peer_id: seed_peer.clone(),
        host: "192.168.1.10".to_string(),
        port: 7777,
        token: "abcd1234secret".to_string(),
        exp: None,
        sig: None,
    }
    .format_swarm_uri();

    let transcript = format!("2\nswarm://bad\n{uri}\n2\n1\n1\n2\n");
    let mut input = Cursor::new(transcript.into_bytes());
    let mut output = Vec::new();
    let base_args = CliArgs::try_parse_from(["harmony"]).unwrap();

    let res = run_wizard_with_opts(
        &base_args,
        sample_opts(dir.clone(), busy_port),
        &mut input,
        &mut output,
    )
    .unwrap();
    drop(occupied);

    assert_eq!(res.saved.role, SwarmRole::WorkerOnly);
    assert_eq!(res.runtime.mode, NodeMode::SwarmNode);
    assert!(!res.runtime.serve_http);
    assert!(res.join_uri.is_none());
    assert_eq!(
        res.runtime.bootstrap_peers,
        vec![format!("{seed_peer}@192.168.1.10:7777")]
    );
    let secret = std::fs::read_to_string(dir.join("cluster.secret")).unwrap();
    assert_eq!(secret.trim(), "abcd1234secret");
    assert_eq!(
        res.runtime.hf_model.as_deref(),
        Some("Qwen/Qwen2.5-1.5B-Instruct")
    );
    assert!(res.runtime.auto_assign_layers);
    assert_eq!(res.runtime.contribute_ram_gb, Some(12.0));
    assert_eq!(res.runtime.contribute_vram_gb, Some(6.9));
    let bound_port: u16 = res
        .runtime
        .listen_addr
        .rsplit_once(':')
        .unwrap()
        .1
        .parse()
        .unwrap();
    assert!(bound_port > busy_port);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn saved_config_prompts_for_one_key_reload_or_reconfigure() {
    let _env = crate::cli::tests::EnvGuard::acquire();
    let dir = temp_test_dir("reload_cfg");
    let _ = crate::cli::swarm_config::ensure_cluster_secret(&dir).unwrap();
    let (id_path, _) = crate::cli::swarm_config::resolve_identity_for_port(&dir, 7777).unwrap();

    let sock = UdpSocket::bind("0.0.0.0:0").unwrap();
    let free_initial_port = sock.local_addr().unwrap().port();
    drop(sock);

    let saved = SavedSwarmConfig {
        schema_version: 1,
        role: SwarmRole::GatewayWorker,
        listen_addr: format!("0.0.0.0:{free_initial_port}"),
        http_listen_addr: "127.0.0.1:8787".to_string(),
        identity_file: id_path,
        cluster_secret_file: dir.join("cluster.secret"),
        bootstrap_peers: Vec::new(),
        model_source: ModelSourceConfig::HuggingFace {
            repo_id: "Qwen/Qwen2.5-7B-Instruct".to_string(),
        },
        layers: "auto".to_string(),
        resource_preset: WizardResourcePreset::Custom,
        contribute_ram_gb: 10.5,
        contribute_vram_gb: 4.0,
        air_gapped: false,
        wire_quant: None,
        mtu_upper_bound: None,
        spillover_policy: None,
        kv_quant: None,
        vram_budget_mb: None,
        moe_cpu_repack: None,
        gpu_keepalive: None,
        updated_at_unix_ms: 1_700_000_000_000,
    };
    save_swarm_config(&dir, &saved).unwrap();

    let base_args = CliArgs::try_parse_from(["harmony"]).unwrap();

    let mut enter_in = Cursor::new(b"\n".to_vec());
    let mut enter_out = Vec::new();
    let reloaded = run_wizard_with_opts(
        &base_args,
        sample_opts(dir.clone(), free_initial_port),
        &mut enter_in,
        &mut enter_out,
    )
    .unwrap();
    assert!(!reloaded.newly_configured);
    assert_eq!(reloaded.saved, saved);
    assert_eq!(reloaded.runtime.contribute_ram_gb, Some(10.5));
    assert!(reloaded.join_uri.is_some());

    let sock = UdpSocket::bind("0.0.0.0:0").unwrap();
    let free_port = sock.local_addr().unwrap().port();
    drop(sock);
    let transcript = "r\n1\n2\n2\n1\n3\n14.5\n5.5\n";
    let mut reconf_in = Cursor::new(transcript.as_bytes().to_vec());
    let mut reconf_out = Vec::new();
    let reconfigured = run_wizard_with_opts(
        &base_args,
        sample_opts(dir.clone(), free_port),
        &mut reconf_in,
        &mut reconf_out,
    )
    .unwrap();
    assert!(reconfigured.newly_configured);
    assert_eq!(
        reconfigured.runtime.hf_model.as_deref(),
        Some("Qwen/Qwen2.5-7B-Instruct")
    );
    assert_eq!(reconfigured.runtime.contribute_ram_gb, Some(14.5));
    assert_eq!(reconfigured.runtime.contribute_vram_gb, Some(5.5));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn occupied_saved_port_prompts_to_join_local_swarm_with_isolated_data_dir() {
    let _env = crate::cli::tests::EnvGuard::acquire();
    let dir = temp_test_dir("occupied_join");
    let (secret_path, _) = crate::cli::swarm_config::ensure_cluster_secret(&dir).unwrap();
    let (id_path, seed_peer_id) =
        crate::cli::swarm_config::resolve_identity_for_port(&dir, 7777).unwrap();

    let occupied = UdpSocket::bind("0.0.0.0:0").unwrap();
    let busy_port = occupied.local_addr().unwrap().port();

    let saved = SavedSwarmConfig {
        schema_version: 1,
        role: SwarmRole::GatewayWorker,
        listen_addr: format!("0.0.0.0:{busy_port}"),
        http_listen_addr: "127.0.0.1:8787".to_string(),
        identity_file: id_path,
        cluster_secret_file: secret_path.clone(),
        bootstrap_peers: Vec::new(),
        model_source: ModelSourceConfig::HuggingFace {
            repo_id: "Qwen/Qwen2.5-1.5B-Instruct".to_string(),
        },
        layers: "0-14".to_string(),
        resource_preset: WizardResourcePreset::Balanced,
        contribute_ram_gb: 8.0,
        contribute_vram_gb: 4.0,
        air_gapped: false,
        wire_quant: None,
        mtu_upper_bound: None,
        spillover_policy: None,
        kv_quant: None,
        vram_budget_mb: None,
        moe_cpu_repack: None,
        gpu_keepalive: None,
        updated_at_unix_ms: 1_700_000_000_000,
    };
    save_swarm_config(&dir, &saved).unwrap();

    let base_args = CliArgs::try_parse_from(["harmony"]).unwrap();
    let mut input = Cursor::new(b"\n".to_vec());
    let mut output = Vec::new();
    let joined = run_wizard_with_opts(
        &base_args,
        sample_opts(dir.clone(), busy_port),
        &mut input,
        &mut output,
    )
    .unwrap();
    drop(occupied);

    let out_text = String::from_utf8(output).unwrap();
    assert!(
        out_text.contains(&format!(
            "Detected an active swarm node already listening on port {busy_port}."
        )),
        "expected notice in output: {out_text}"
    );
    assert!(
        out_text.contains("[1] Join the local swarm as an additional worker (isolated data dir)"),
        "expected join prompt in output: {out_text}"
    );

    assert_eq!(joined.saved.role, SwarmRole::WorkerOnly);
    assert_eq!(joined.runtime.mode, NodeMode::SwarmNode);
    assert!(!joined.runtime.serve_http);
    assert!(joined.join_uri.is_none());
    assert_eq!(
        joined.runtime.bootstrap_peers,
        vec![format!("{seed_peer_id}@127.0.0.1:{busy_port}")]
    );
    assert_eq!(
        joined.runtime.cluster_secret_file.as_deref(),
        Some(secret_path.as_path())
    );
    assert!(joined.runtime.auto_assign_layers);
    assert_eq!(joined.runtime.layers, None);

    let secondary_port: u16 = joined
        .runtime
        .listen_addr
        .rsplit_once(':')
        .unwrap()
        .1
        .parse()
        .unwrap();
    assert!(secondary_port > busy_port);
    let expected_isolated = dir.join("nodes").join(format!("port-{secondary_port}"));
    assert_eq!(
        joined.runtime.data_dir.as_deref(),
        Some(expected_isolated.as_path())
    );
    assert!(joined.saved.identity_file.starts_with(&expected_isolated));
    assert!(expected_isolated.join("config.toml").is_file());
    assert!(expected_isolated.join("node-profile.json").is_file());

    // Primary ~/.harmony/config.toml must remain untouched as GatewayWorker on busy_port.
    let primary_after = load_swarm_config(&dir).unwrap().unwrap();
    assert_eq!(primary_after, saved);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn occupied_saved_port_allows_reconfigure_branch() {
    let _env = crate::cli::tests::EnvGuard::acquire();
    let dir = temp_test_dir("occupied_reconf");
    let (secret_path, _) = crate::cli::swarm_config::ensure_cluster_secret(&dir).unwrap();
    let (id_path, _) = crate::cli::swarm_config::resolve_identity_for_port(&dir, 7777).unwrap();

    let occupied = UdpSocket::bind("0.0.0.0:0").unwrap();
    let busy_port = occupied.local_addr().unwrap().port();

    let saved = SavedSwarmConfig {
        schema_version: 1,
        role: SwarmRole::GatewayWorker,
        listen_addr: format!("0.0.0.0:{busy_port}"),
        http_listen_addr: "127.0.0.1:8787".to_string(),
        identity_file: id_path,
        cluster_secret_file: secret_path,
        bootstrap_peers: Vec::new(),
        model_source: ModelSourceConfig::HuggingFace {
            repo_id: "Qwen/Qwen2.5-1.5B-Instruct".to_string(),
        },
        layers: "auto".to_string(),
        resource_preset: WizardResourcePreset::Balanced,
        contribute_ram_gb: 8.0,
        contribute_vram_gb: 0.0,
        air_gapped: false,
        wire_quant: None,
        mtu_upper_bound: None,
        spillover_policy: None,
        kv_quant: None,
        vram_budget_mb: None,
        moe_cpu_repack: None,
        gpu_keepalive: None,
        updated_at_unix_ms: 1_700_000_000_000,
    };
    save_swarm_config(&dir, &saved).unwrap();

    let base_args = CliArgs::try_parse_from(["harmony"]).unwrap();
    let mut input = Cursor::new(b"2\n1\n2\n1\n1\n1\n".to_vec());
    let mut output = Vec::new();
    let reconf = run_wizard_with_opts(
        &base_args,
        sample_opts(dir.clone(), busy_port),
        &mut input,
        &mut output,
    )
    .unwrap();
    drop(occupied);

    assert!(reconf.newly_configured);
    let port: u16 = reconf
        .runtime
        .listen_addr
        .rsplit_once(':')
        .unwrap()
        .1
        .parse()
        .unwrap();
    assert!(port > busy_port);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wizard_from_args_keeps_http_loopback_even_when_quic_is_lan_wildcard() {
    let _env = crate::cli::tests::EnvGuard::acquire();
    let dir = temp_test_dir("wizard_loopback_http");
    let args = CliArgs::try_parse_from(["harmony", "--listen-addr", "0.0.0.0:7777"]).unwrap();
    let opts = WizardRunOpts::from_args(&args, sample_hw());
    assert_eq!(opts.http_listen_addr, "127.0.0.1:8787");

    let sock = UdpSocket::bind("0.0.0.0:0").unwrap();
    let port = sock.local_addr().unwrap().port();
    drop(sock);

    let mut opts = opts;
    opts.data_dir = dir.clone();
    opts.base_port = port;
    let mut input = Cursor::new(b"1\n2\n1\n1\n1\n".to_vec());
    let mut output = Vec::new();
    let res = run_wizard_with_opts(&args, opts, &mut input, &mut output).unwrap();

    assert!(res.saved.listen_addr.starts_with("0.0.0.0:"));
    assert_eq!(res.saved.http_listen_addr, "127.0.0.1:8787");
    assert_eq!(res.runtime.http_listen_addr, "127.0.0.1:8787");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cpu_only_build_gates_vram_pledge_and_prints_cuda_hint() {
    let _env = crate::cli::tests::EnvGuard::acquire();
    let profile = crate::profiler::HardwareProfile {
        total_ram_mb: 32_768,
        available_ram_mb: 16_384,
        cpu_cores: 8,
        gpus: vec![crate::profiler::GpuInfo {
            vendor: crate::profiler::GpuVendor::Nvidia,
            name: "NVIDIA GeForce RTX 4070".to_string(),
            vram_total_mb: 12_288,
            vram_free_mb: 11_000,
            unified_memory: false,
        }],
        runtimes: vec![],
    };

    let cpu_hw = WizardHardwareSummary::from_hardware_profile_with_backend(&profile, false);
    assert!(!cpu_hw.gpu_backend_compiled);
    assert!(cpu_hw.nvidia_gpu_detected);
    assert_eq!(cpu_hw.usable_vram_mb, 0);
    assert!(cpu_hw.gpu_names[0].contains("CPU-only build"));

    let gpu_hw = WizardHardwareSummary::from_hardware_profile_with_backend(&profile, true);
    assert!(gpu_hw.gpu_backend_compiled);
    assert_eq!(gpu_hw.usable_vram_mb, 11_000 - GPU_DISPLAY_RESERVE_MB);

    let dir = temp_test_dir("wizard_cpu_only_nvidia");
    let sock = UdpSocket::bind("0.0.0.0:0").unwrap();
    let port = sock.local_addr().unwrap().port();
    drop(sock);
    let args = CliArgs::try_parse_from(["harmony"]).unwrap();
    let opts = WizardRunOpts {
        data_dir: dir.clone(),
        base_port: port,
        http_listen_addr: "127.0.0.1:8787".to_string(),
        lan_ip: IpAddr::V4(Ipv4Addr::new(192, 168, 1, 50)),
        hardware: cpu_hw,
    };
    let mut input = Cursor::new(b"1\n2\n1\n1\n1\n".to_vec());
    let mut output = Vec::new();
    let res = run_wizard_with_opts(&args, opts, &mut input, &mut output).unwrap();
    let out_text = String::from_utf8(output).unwrap();

    assert!(
        out_text.contains("-cuda"),
        "expected -cuda hint in:\n{out_text}"
    );
    assert!(
        !out_text.contains("GB VRAM"),
        "must not promise VRAM on CPU-only build:\n{out_text}"
    );
    assert_eq!(res.saved.contribute_vram_gb, 0.0);
    assert_eq!(res.runtime.contribute_vram_gb, Some(0.0));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wizard_optional_advanced_performance_branch_persists_and_applies_all_fields() {
    let _env = crate::cli::tests::EnvGuard::acquire();
    let dir = temp_test_dir("wizard_adv_perf");
    let sock = UdpSocket::bind("0.0.0.0:0").unwrap();
    let port = sock.local_addr().unwrap().port();
    drop(sock);
    let args = CliArgs::try_parse_from(["harmony"]).unwrap();

    // Transcript: Role=1, Model=HF(2), Repo=1, Layers=1, Resources=1, Advanced=y,
    // kv_quant=turboquant, wire_quant=aswt-int8, spillover=allow-cpu-hot-path,
    // vram_budget_mb=4096, moe_cpu_repack=force, gpu_keepalive=on.
    let transcript =
        "1\n2\n1\n1\n1\ny\nturboquant\naswt-int8\nallow-cpu-hot-path\n4096\nforce\non\n";
    let mut input = Cursor::new(transcript.as_bytes().to_vec());
    let mut output = Vec::new();
    let res = run_wizard_with_opts(
        &args,
        sample_opts(dir.clone(), port),
        &mut input,
        &mut output,
    )
    .unwrap();

    assert_eq!(res.saved.kv_quant, Some(protocol::KvQuantMode::TurboQuant));
    assert_eq!(res.saved.wire_quant, Some(protocol::WireQuantMode::Int8));
    assert_eq!(
        res.saved.spillover_policy,
        Some(protocol::SpilloverPolicy::AllowCpuHotPath)
    );
    assert_eq!(res.saved.vram_budget_mb, Some(4096));
    assert_eq!(
        res.saved.moe_cpu_repack,
        Some(protocol::moe::CpuRepackMode::Force)
    );
    assert_eq!(
        res.saved.gpu_keepalive,
        Some(crate::gpu_power::GpuKeepaliveMode::On)
    );

    assert_eq!(res.runtime.kv_quant, protocol::KvQuantMode::TurboQuant);
    assert_eq!(res.runtime.wire_quant_mode, protocol::WireQuantMode::Int8);
    assert_eq!(
        res.runtime.spillover_policy,
        protocol::SpilloverPolicy::AllowCpuHotPath
    );
    assert_eq!(res.runtime.vram_budget_mb, Some(4096));
    assert_eq!(
        res.runtime.moe.cpu_repack,
        protocol::moe::CpuRepackMode::Force
    );
    assert_eq!(
        res.runtime.gpu_keepalive,
        crate::gpu_power::GpuKeepaliveMode::On
    );

    // Default 'N' keeps 3-prompt fast path clean with None advanced overrides.
    let dir_n = temp_test_dir("wizard_adv_default_n");
    let mut input_n = Cursor::new(b"1\n2\n1\n1\n1\nN\n".to_vec());
    let mut output_n = Vec::new();
    let res_n = run_wizard_with_opts(
        &args,
        sample_opts(dir_n.clone(), port),
        &mut input_n,
        &mut output_n,
    )
    .unwrap();
    assert_eq!(res_n.saved.kv_quant, None);
    assert_eq!(res_n.saved.vram_budget_mb, None);
    assert_eq!(res_n.saved.moe_cpu_repack, None);
    assert_eq!(res_n.saved.gpu_keepalive, None);

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&dir_n);
}
