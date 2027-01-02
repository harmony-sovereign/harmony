use super::*;
use std::time::{SystemTime, UNIX_EPOCH};

fn synthetic_host(
    physical_cores: u32,
    logical_cores: u32,
    available_ram_mb: u32,
    gpus: Vec<ScannedGpu>,
    colocated_swarm_processes: u32,
) -> LocalHostScan {
    LocalHostScan {
        physical_cores,
        logical_cores,
        total_ram_mb: available_ram_mb,
        available_ram_mb,
        free_disk_gb: 120.0,
        data_dir: PathBuf::from("./.harmony"),
        gpus,
        local_runtimes: Vec::new(),
        colocated_swarm_processes,
    }
}

fn synthetic_peer(
    idx: usize,
    available_ram_mb: u32,
    layer_range: LayerRange,
    total_layers: Option<u16>,
) -> ScannedPeer {
    ScannedPeer {
        peer_id: format!("peer-{idx}"),
        listen_addr: format!("192.168.1.{}:7777", 10 + idx),
        host_ip: format!("192.168.1.{}", 10 + idx),
        available_ram_mb,
        available_vram_mb: 0,
        rtt_ms: Some(1.5),
        layer_range,
        total_layers,
        advertised_models: vec!["Qwen/Qwen2.5-Coder-7B-Instruct".into()],
    }
}

#[test]
fn test_replica_tiers_across_1_node_16gb_4_node_32gb_and_12_node_96gb_pools() {
    let registry = ProviderRegistry::default();

    // 1-node 16 GB host (Balanced = 8 GB pledged) -> 1 Replica of Qwen2.5-Coder-7B.
    let scan_1 = EnvironmentScan {
        local_host: synthetic_host(8, 16, 16_384, Vec::new(), 0),
        mesh: MeshScan::default(),
    };
    let rec_1 = propose_setup(
        &scan_1,
        &registry,
        WorkloadKind::Coding,
        ResourcePreset::Balanced,
        None,
        "127.0.0.1:8787",
    );
    let coder7b_1 = rec_1
        .recommended_models
        .iter()
        .find(|m| m.model_id == "qwen2.5-coder-7b")
        .expect("qwen2.5-coder-7b present");
    assert_eq!(coder7b_1.available_replicas, 1);
    assert_eq!(coder7b_1.replica_tier_label, "1 Replica (Single Pipeline)");

    // 4-node 32 GB pool (local 8 GB host -> 4 GB Balanced + 3 peers x 4096 MB = 16 GB usable) -> 2 Replicas.
    let peers_4 = (0..3)
        .map(|i| synthetic_peer(i, 4096, LayerRange { start: 0, end: 0 }, None))
        .collect();
    let scan_4 = EnvironmentScan {
        local_host: synthetic_host(4, 8, 8_192, Vec::new(), 0),
        mesh: MeshScan {
            peers: peers_4,
            ..MeshScan::default()
        },
    };
    let rec_4 = propose_setup(
        &scan_4,
        &registry,
        WorkloadKind::Coding,
        ResourcePreset::Balanced,
        None,
        "127.0.0.1:8787",
    );
    let coder7b_4 = rec_4
        .recommended_models
        .iter()
        .find(|m| m.model_id == "qwen2.5-coder-7b")
        .expect("qwen2.5-coder-7b present");
    assert_eq!(coder7b_4.available_replicas, 2);
    assert_eq!(
        coder7b_4.replica_tier_label,
        "2 Replicas (HA + 2x Concurrency)"
    );

    // 12-node 96 GB pool (local 8 GB host -> 4 GB Balanced + 11 peers x 4096 MB = 48 GB usable) -> 3+ Replicas.
    let peers_12 = (0..11)
        .map(|i| synthetic_peer(i, 4096, LayerRange { start: 0, end: 0 }, None))
        .collect();
    let scan_12 = EnvironmentScan {
        local_host: synthetic_host(4, 8, 8_192, Vec::new(), 0),
        mesh: MeshScan {
            peers: peers_12,
            ..MeshScan::default()
        },
    };
    let rec_12 = propose_setup(
        &scan_12,
        &registry,
        WorkloadKind::Coding,
        ResourcePreset::Balanced,
        None,
        "127.0.0.1:8787",
    );
    let coder7b_12 = rec_12
        .recommended_models
        .iter()
        .find(|m| m.model_id == "qwen2.5-coder-7b")
        .expect("qwen2.5-coder-7b present");
    assert!(coder7b_12.available_replicas >= 3);
    assert!(coder7b_12
        .replica_tier_label
        .contains("High Throughput + Dedicated RAG"));
}

#[test]
fn test_gpu_primary_350mb_display_reserve_and_multi_worker_rayon_split() {
    let primary = build_scanned_gpu("Nvidia", "RTX 4070", 12_288, 8_192, false, true);
    assert_eq!(primary.display_reserve_mb, GPU_DISPLAY_RESERVE_MB);
    assert_eq!(primary.usable_vram_mb, 8_192 - 350);

    let tiny = build_scanned_gpu("Nvidia", "GT 1030", 2_048, 200, false, true);
    assert_eq!(tiny.usable_vram_mb, 0);

    let scan = EnvironmentScan {
        local_host: synthetic_host(16, 32, 32_768, vec![primary], 3),
        mesh: MeshScan::default(),
    };
    let rec = propose_setup(
        &scan,
        &ProviderRegistry::default(),
        WorkloadKind::AllRounder,
        ResourcePreset::Balanced,
        None,
        "127.0.0.1:8787",
    );
    // 16 physical cores / (3 colocated + 1 self = 4 workers) = 4 threads per worker.
    assert_eq!(rec.rayon_num_threads, 4);
    assert!(rec.contribute_vram_gb > 0.0 && rec.contribute_vram_gb <= 7.8);
}

#[test]
fn test_role_detection_gap_worker_vs_replica_worker_vs_seed() {
    let registry = ProviderRegistry::default();

    let empty_scan = EnvironmentScan {
        local_host: synthetic_host(8, 16, 16_384, Vec::new(), 0),
        mesh: MeshScan::default(),
    };
    let rec_seed = propose_setup(
        &empty_scan,
        &registry,
        WorkloadKind::Coding,
        ResourcePreset::Balanced,
        None,
        "127.0.0.1:8787",
    );
    assert_eq!(rec_seed.recommended_role, "seed-and-gateway");

    let gap_scan = EnvironmentScan {
        local_host: synthetic_host(8, 16, 16_384, Vec::new(), 0),
        mesh: MeshScan {
            peers: vec![synthetic_peer(
                0,
                8192,
                LayerRange { start: 0, end: 14 },
                Some(28),
            )],
            active_total_layers: Some(28),
            active_layer_mem_mb: Some(256),
            uncovered_gaps: vec![LayerRange { start: 14, end: 28 }],
            active_replicas: 0,
        },
    };
    let rec_gap = propose_setup(
        &gap_scan,
        &registry,
        WorkloadKind::Coding,
        ResourcePreset::Balanced,
        None,
        "127.0.0.1:8787",
    );
    assert_eq!(rec_gap.recommended_role, "gap-worker");
    assert_eq!(rec_gap.suggested_layers, "14-28");

    let covered_scan = EnvironmentScan {
        local_host: synthetic_host(8, 16, 16_384, Vec::new(), 0),
        mesh: MeshScan {
            peers: vec![synthetic_peer(
                0,
                16384,
                LayerRange { start: 0, end: 28 },
                Some(28),
            )],
            active_total_layers: Some(28),
            active_layer_mem_mb: Some(256),
            uncovered_gaps: Vec::new(),
            active_replicas: 1,
        },
    };
    let rec_replica = propose_setup(
        &covered_scan,
        &registry,
        WorkloadKind::Coding,
        ResourcePreset::Balanced,
        None,
        "127.0.0.1:8787",
    );
    assert_eq!(rec_replica.recommended_role, "replica-worker");

    let tiny_scan = EnvironmentScan {
        local_host: synthetic_host(2, 4, 2_048, Vec::new(), 0),
        mesh: MeshScan::default(),
    };
    let rec_rag = propose_setup(
        &tiny_scan,
        &registry,
        WorkloadKind::General,
        ResourcePreset::Balanced,
        None,
        "127.0.0.1:8787",
    );
    assert_eq!(rec_rag.recommended_role, "rag-contributor");
}

#[test]
fn test_node_profile_atomic_save_and_load_round_trip() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(1);
    let temp_dir = std::env::temp_dir().join(format!("harmony_profile_test_{unique}"));

    assert!(load_node_profile(&temp_dir)
        .expect("missing dir returns Ok(None)")
        .is_none());

    let profile = NodeProfile {
        schema_version: 1,
        updated_at_unix_ms: 1_700_000_000_000,
        workload: WorkloadKind::Security,
        preset: ResourcePreset::Dedicated,
        selected_model_id: "foundation-sec-8b".to_string(),
        provider_id: "huggingface".to_string(),
        repo_id: "fdtn-ai/Foundation-Sec-8B-Instruct".to_string(),
        contribute_ram_gb: 12.0,
        contribute_vram_gb: 6.5,
        rayon_num_threads: 8,
        layers: Some("0-16".to_string()),
        rag_max_context_tokens: 3072,
        max_knowledge_gb: 10.0,
        trusted_providers: vec!["huggingface".to_string()],
        advanced_tuning: None,
        api_token: None,
        cluster_secret: None,
        credentials_revealed: None,
    };

    let saved_path = save_node_profile(&temp_dir, &profile).expect("save succeeds");
    assert!(saved_path.ends_with(NODE_PROFILE_FILENAME));
    let loaded = load_node_profile(&temp_dir)
        .expect("load succeeds")
        .expect("profile present");
    assert_eq!(loaded, profile);

    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_generated_cli_commands_use_contribute_before_flags_distinct_ports_and_os_env() {
    use crate::cli::{CliArgs, CliCommand};
    use clap::Parser;

    let registry = ProviderRegistry::default();
    let scan = EnvironmentScan {
        local_host: synthetic_host(8, 16, 16_384, Vec::new(), 0),
        mesh: MeshScan::default(),
    };

    for windows in [true, false] {
        let cmds = build_node_commands_for_target(
            &registry,
            "huggingface",
            "Qwen/Qwen2.5-Coder-7B-Instruct",
            8.0,
            0.0,
            2,
            2560,
            "0-14",
            &scan,
            "127.0.0.1:8787",
            windows,
        );
        assert_eq!(cmds.len(), 3);
        let w1 = &cmds[0].command;
        let w2 = &cmds[1].command;
        let gw = &cmds[2].command;

        assert_eq!(cmds[0].label, "Worker 1 (Seed)");
        assert!(w1.contains("--listen-addr 127.0.0.1:7777"));
        assert!(w2.contains("--listen-addr 127.0.0.1:7778"));
        assert!(gw.contains("--listen-addr 127.0.0.1:7779"));
        assert!(
            w1.ends_with(" contribute"),
            "worker 1 must use contribute: {w1}"
        );
        assert!(
            w2.ends_with(" contribute"),
            "worker 2 must use contribute: {w2}"
        );
        assert!(gw.contains(" serve --http-listen-addr 127.0.0.1:8787"));

        if windows {
            assert!(
                w1.starts_with(r#"$env:RAYON_NUM_THREADS = "2"; .\target\release\harmony.exe "#)
            );
            assert!(gw.starts_with(r#".\target\release\harmony.exe "#));
        } else {
            assert!(w1.starts_with("RAYON_NUM_THREADS=2 harmony "));
            assert!(gw.starts_with("harmony "));
        }

        // Verify clap parses the POSIX tokens without invalid flag placement errors.
        if !windows {
            for (idx, cmd) in cmds.iter().enumerate() {
                let tail = cmd
                    .command
                    .split_once("harmony ")
                    .map(|(_, r)| r)
                    .expect("harmony binary");
                let argv: Vec<&str> = std::iter::once("harmony")
                    .chain(tail.split_whitespace())
                    .collect();
                let parsed = CliArgs::try_parse_from(argv).expect("generated command must parse");
                if idx < 2 {
                    assert!(matches!(parsed.command, Some(CliCommand::Contribute)));
                } else {
                    assert!(matches!(parsed.command, Some(CliCommand::Serve { .. })));
                }
            }
        }
    }
}

#[test]
fn test_cgroup_v2_cpu_max_and_v1_quota_parsing() {
    assert_eq!(parse_cgroup_v2_cpu_max("100000 100000", 8), 1);
    assert_eq!(parse_cgroup_v2_cpu_max("250000 100000", 8), 3);
    assert_eq!(parse_cgroup_v2_cpu_max("max 100000", 8), 8);
    assert_eq!(parse_cgroup_v2_cpu_max("1600000 100000", 8), 8);
    assert_eq!(parse_cgroup_v2_cpu_max("", 8), 8);

    assert_eq!(parse_cgroup_v1_cpu_quota("100000", "100000", 8), 1);
    assert_eq!(parse_cgroup_v1_cpu_quota("250000", "100000", 8), 3);
    assert_eq!(parse_cgroup_v1_cpu_quota("-1", "100000", 8), 8);
}

#[test]
fn test_resolve_physical_cores_fallback_and_clamping() {
    assert_eq!(resolve_physical_cores(None, 16), 8);
    assert_eq!(resolve_physical_cores(None, 1), 1);
    assert_eq!(resolve_physical_cores(Some(0), 12), 6);
    assert_eq!(resolve_physical_cores(Some(16), 8), 8);
    assert_eq!(resolve_physical_cores(Some(8), 16), 8);
}

#[test]
fn test_dedicated_preset_uses_physical_cores_not_logical_hyperthreads() {
    let registry = ProviderRegistry::default();
    let scan = EnvironmentScan {
        local_host: synthetic_host(8, 16, 32_768, Vec::new(), 0),
        mesh: MeshScan::default(),
    };

    let light = propose_setup(
        &scan,
        &registry,
        WorkloadKind::Coding,
        ResourcePreset::Light,
        None,
        "127.0.0.1:8787",
    );
    let balanced = propose_setup(
        &scan,
        &registry,
        WorkloadKind::Coding,
        ResourcePreset::Balanced,
        None,
        "127.0.0.1:8787",
    );
    let dedicated = propose_setup(
        &scan,
        &registry,
        WorkloadKind::Coding,
        ResourcePreset::Dedicated,
        None,
        "127.0.0.1:8787",
    );

    assert_eq!(light.rayon_num_threads, 4);
    assert_eq!(balanced.rayon_num_threads, 8);
    assert_eq!(dedicated.rayon_num_threads, 8);
}

#[test]
fn test_single_node_fit_emits_two_primary_commands_and_optional_replica_commands() {
    let registry = ProviderRegistry::default();
    let scan = EnvironmentScan {
        local_host: synthetic_host(8, 16, 16_384, Vec::new(), 0),
        mesh: MeshScan::default(),
    };
    let rec = propose_setup(
        &scan,
        &registry,
        WorkloadKind::Coding,
        ResourcePreset::Balanced,
        None,
        "127.0.0.1:8787",
    );
    let coder7b = rec
        .recommended_models
        .iter()
        .find(|m| m.model_id == "qwen2.5-coder-7b")
        .expect("qwen2.5-coder-7b present");
    assert_eq!(coder7b.node_commands.len(), 2);
    assert_eq!(coder7b.node_commands[0].label, "Worker 1 (Seed)");
    assert_eq!(coder7b.node_commands[1].label, "HTTP Gateway Only");
    assert!(coder7b.node_commands[0].command.contains("--layers auto"));
    assert!(
        coder7b.node_commands[0]
            .command
            .contains("RAYON_NUM_THREADS=8")
            || coder7b.node_commands[0]
                .command
                .contains(r#"$env:RAYON_NUM_THREADS = "8""#)
    );

    assert_eq!(coder7b.replica_node_commands.len(), 3);
    assert!(coder7b.replica_node_commands[0]
        .command
        .contains("--layers auto"));
    assert!(coder7b.replica_node_commands[1]
        .command
        .contains("--layers auto"));
    assert!(!coder7b.replica_node_commands[1]
        .command
        .contains("--layers 14-28"));
    assert!(
        coder7b.replica_node_commands[0]
            .command
            .contains("RAYON_NUM_THREADS=4")
            || coder7b.replica_node_commands[0]
                .command
                .contains(r#"$env:RAYON_NUM_THREADS = "4""#)
    );
    assert!(
        coder7b.replica_node_commands[1]
            .command
            .contains("RAYON_NUM_THREADS=4")
            || coder7b.replica_node_commands[1]
                .command
                .contains(r#"$env:RAYON_NUM_THREADS = "4""#)
    );
}

#[test]
fn test_split_pipeline_mode_emits_contiguous_non_overlapping_slices_with_half_threads() {
    let registry = ProviderRegistry::default();
    let scan = EnvironmentScan {
        local_host: synthetic_host(8, 16, 8_192, Vec::new(), 0),
        mesh: MeshScan {
            peers: vec![synthetic_peer(
                0,
                8192,
                LayerRange { start: 0, end: 0 },
                None,
            )],
            ..MeshScan::default()
        },
    };
    let rec = propose_setup(
        &scan,
        &registry,
        WorkloadKind::Coding,
        ResourcePreset::Balanced,
        None,
        "127.0.0.1:8787",
    );
    let coder7b = rec
        .recommended_models
        .iter()
        .find(|m| m.model_id == "qwen2.5-coder-7b")
        .expect("qwen2.5-coder-7b present");
    // 4.0 GB local < 5.2 * 1.20 = 6.24 GB -> split-pipeline mode (0-14 and 14-28)
    assert_eq!(coder7b.node_commands.len(), 3);
    assert!(coder7b.node_commands[0].command.contains("--layers 0-14"));
    assert!(coder7b.node_commands[1].command.contains("--layers 14-28"));
    assert!(
        coder7b.node_commands[0]
            .command
            .contains("RAYON_NUM_THREADS=4")
            || coder7b.node_commands[0]
                .command
                .contains(r#"$env:RAYON_NUM_THREADS = "4""#)
    );
    assert!(
        coder7b.node_commands[1]
            .command
            .contains("RAYON_NUM_THREADS=4")
            || coder7b.node_commands[1]
                .command
                .contains(r#"$env:RAYON_NUM_THREADS = "4""#)
    );
    assert!(coder7b.replica_node_commands.is_empty());
}

#[test]
fn test_http_gateway_emits_tokenizer_or_hf_model_flags_before_serve_and_parses_with_clap() {
    use crate::cli::{CliArgs, CliCommand};
    use clap::Parser;

    let registry =
        ProviderRegistry::with_trusted_providers(["huggingface", "local-mirror", "ollama"])
            .unwrap();
    let scan = EnvironmentScan {
        local_host: synthetic_host(8, 16, 16_384, Vec::new(), 0),
        mesh: MeshScan::default(),
    };

    let hf_cmds = build_node_commands_for_target(
        &registry,
        "huggingface",
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        8.0,
        0.0,
        8,
        2560,
        "auto",
        &scan,
        "127.0.0.1:8787",
        false,
    );
    let hf_gw = &hf_cmds
        .iter()
        .find(|c| c.role == "gateway")
        .unwrap()
        .command;
    assert!(hf_gw.contains("--hf-model Qwen/Qwen2.5-Coder-7B-Instruct"));
    let hf_tail = hf_gw.split_once("harmony ").unwrap().1;
    let hf_parsed =
        CliArgs::try_parse_from(std::iter::once("harmony").chain(hf_tail.split_whitespace()))
            .expect("hf gateway command must parse");
    assert_eq!(
        hf_parsed.hf_model.as_deref(),
        Some("Qwen/Qwen2.5-Coder-7B-Instruct")
    );
    assert!(matches!(hf_parsed.command, Some(CliCommand::Serve { .. })));

    let mirror_cmds = build_node_commands_for_target(
        &registry,
        "local-mirror",
        "qwen2.5/model.safetensors",
        8.0,
        0.0,
        8,
        2560,
        "auto",
        &scan,
        "127.0.0.1:8787",
        false,
    );
    let mirror_gw = &mirror_cmds
        .iter()
        .find(|c| c.role == "gateway")
        .unwrap()
        .command;
    assert!(mirror_gw.contains("--tokenizer-path ./models/qwen2.5/tokenizer.json"));
    let mirror_tail = mirror_gw.split_once("harmony ").unwrap().1;
    let mirror_parsed =
        CliArgs::try_parse_from(std::iter::once("harmony").chain(mirror_tail.split_whitespace()))
            .expect("mirror gateway command must parse");
    assert_eq!(
        mirror_parsed.tokenizer_path.as_deref(),
        Some(Path::new("./models/qwen2.5/tokenizer.json"))
    );

    let ollama_cmds = build_node_commands_for_target(
        &registry,
        "ollama",
        "qwen2.5-coder:7b",
        8.0,
        0.0,
        8,
        2560,
        "auto",
        &scan,
        "127.0.0.1:8787",
        false,
    );
    let ollama_gw = &ollama_cmds
        .iter()
        .find(|c| c.role == "gateway")
        .unwrap()
        .command;
    assert!(ollama_gw.contains("--local-runtime-url http://127.0.0.1:11434"));
    let ollama_tail = ollama_gw.split_once("harmony ").unwrap().1;
    let ollama_parsed =
        CliArgs::try_parse_from(std::iter::once("harmony").chain(ollama_tail.split_whitespace()))
            .expect("ollama gateway command must parse");
    assert_eq!(
        ollama_parsed.local_runtime_url.as_deref(),
        Some("http://127.0.0.1:11434")
    );
}

#[test]
fn test_seed_bootstrap_resolver_strictly_prefers_port_7777_over_7778_and_7779() {
    let registry = ProviderRegistry::default();

    let mut peer_7778 = synthetic_peer(0, 8192, LayerRange { start: 0, end: 14 }, Some(28));
    peer_7778.peer_id = "aaa-worker2".into();
    peer_7778.listen_addr = "127.0.0.1:7778".into();
    peer_7778.host_ip = "127.0.0.1".into();

    let mut peer_7779 = synthetic_peer(1, 0, LayerRange { start: 0, end: 0 }, None);
    peer_7779.peer_id = "bbb-gateway".into();
    peer_7779.listen_addr = "127.0.0.1:7779".into();
    peer_7779.host_ip = "127.0.0.1".into();

    let scan_no_seed = EnvironmentScan {
        local_host: synthetic_host(8, 16, 16_384, Vec::new(), 0),
        mesh: MeshScan {
            peers: vec![peer_7778.clone(), peer_7779.clone()],
            ..MeshScan::default()
        },
    };
    let cmds = build_node_commands_for_target(
        &registry,
        "huggingface",
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        8.0,
        0.0,
        8,
        2560,
        "0-14",
        &scan_no_seed,
        "127.0.0.1:8787",
        false,
    );
    assert!(cmds[1]
        .command
        .contains("--bootstrap-peers <WORKER_1_PEER_ID>@127.0.0.1:7777"));
    assert!(cmds[2]
        .command
        .contains("--bootstrap-peers <WORKER_1_PEER_ID>@127.0.0.1:7777"));
    assert!(!cmds[1]
        .command
        .contains("--bootstrap-peers aaa-worker2@127.0.0.1:7778"));
    assert!(!cmds[2].command.contains("127.0.0.1:7778"));

    let mut peer_7777 = synthetic_peer(2, 8192, LayerRange { start: 0, end: 14 }, Some(28));
    peer_7777.peer_id = "zzz-seed".into();
    peer_7777.listen_addr = "127.0.0.1:7777".into();
    peer_7777.host_ip = "127.0.0.1".into();

    let scan_with_seed = EnvironmentScan {
        local_host: synthetic_host(8, 16, 16_384, Vec::new(), 0),
        mesh: MeshScan {
            peers: vec![peer_7778, peer_7777, peer_7779],
            ..MeshScan::default()
        },
    };
    let cmds_seed = build_node_commands_for_target(
        &registry,
        "huggingface",
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        8.0,
        0.0,
        8,
        2560,
        "0-14",
        &scan_with_seed,
        "127.0.0.1:8787",
        false,
    );
    assert!(cmds_seed[1]
        .command
        .contains("--bootstrap-peers zzz-seed@127.0.0.1:7777"));
    assert!(cmds_seed[2]
        .command
        .contains("--bootstrap-peers zzz-seed@127.0.0.1:7777"));

    let mut lan_worker = synthetic_peer(3, 8192, LayerRange { start: 0, end: 14 }, Some(28));
    lan_worker.listen_addr = "10.0.0.22:7778".into();
    lan_worker.host_ip = "10.0.0.22".into();
    let scan_lan = EnvironmentScan {
        local_host: synthetic_host(8, 16, 16_384, Vec::new(), 0),
        mesh: MeshScan {
            peers: vec![lan_worker],
            ..MeshScan::default()
        },
    };
    let cmds_lan = build_node_commands_for_target(
        &registry,
        "huggingface",
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        8.0,
        0.0,
        8,
        2560,
        "0-14",
        &scan_lan,
        "127.0.0.1:8787",
        false,
    );
    assert!(cmds_lan[2]
        .command
        .contains("--bootstrap-peers <WORKER_1_PEER_ID>@<SEED_IP>:7777"));
    for cmd in &cmds_lan {
        assert!(
            cmd.command.contains("--cluster-secret <CLUSTER_SECRET>"),
            "expected --cluster-secret placeholder on non-loopback 0.0.0.0 command: {}",
            cmd.command
        );
    }
    assert!(cmds_lan[1].command.contains("--listen-addr 0.0.0.0:7778"));

    let plan_lan = crate::orchestrator::advisor_commands::build_advisor_command_plan(
        &registry,
        "huggingface",
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        12.0,
        0.0,
        8,
        4,
        2560,
        "auto",
        28,
        5.2,
        &scan_lan,
        "127.0.0.1:8787",
        false,
    );
    assert_eq!(plan_lan.replica_node_commands.len(), 3);
    assert!(plan_lan.replica_node_commands[0]
        .command
        .contains("--listen-addr 0.0.0.0:7777"));
    assert!(plan_lan.replica_node_commands[1]
        .command
        .contains("--listen-addr 0.0.0.0:7778"));
    for cmd in &plan_lan.replica_node_commands {
        assert!(
            cmd.command.contains("--cluster-secret <CLUSTER_SECRET>"),
            "expected --cluster-secret on replica command: {}",
            cmd.command
        );
    }
}

#[test]
fn test_propose_setup_all_emitted_commands_parse_and_cover_layers_without_mixed_auto_slices() {
    use crate::cli::CliArgs;
    use clap::Parser;

    let registry = ProviderRegistry::with_trusted_providers([
        "huggingface",
        "local-mirror",
        "nvidia-ngc",
        "ollama",
    ])
    .unwrap();
    let scan = EnvironmentScan {
        local_host: synthetic_host(8, 16, 16_384, Vec::new(), 0),
        mesh: MeshScan::default(),
    };
    let rec = propose_setup(
        &scan,
        &registry,
        WorkloadKind::Coding,
        ResourcePreset::Balanced,
        None,
        "127.0.0.1:8787",
    );
    for model in &rec.recommended_models {
        for spec in model
            .node_commands
            .iter()
            .chain(model.replica_node_commands.iter())
        {
            if let Some((_, tail)) = spec.command.split_once("harmony ") {
                CliArgs::try_parse_from(std::iter::once("harmony").chain(tail.split_whitespace()))
                    .unwrap_or_else(|e| panic!("failed to parse '{}': {e}", spec.command));
            }
        }
        // Never mix `--layers auto` on Worker 1 with explicit `START-END` on Worker 2
        if model.node_commands.len() == 3 {
            let w1 = &model.node_commands[0].command;
            let w2 = &model.node_commands[1].command;
            let w1_auto = w1.contains("--layers auto");
            let w2_auto = w2.contains("--layers auto");
            assert_eq!(w1_auto, w2_auto, "mixed layers in {}", model.model_id);
        }
    }

    // Verify directory-based local-mirror & .gguf stripping
    let dir_cmds = build_node_commands_for_target(
        &registry,
        "local-mirror",
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        8.0,
        0.0,
        8,
        2560,
        "auto",
        &scan,
        "127.0.0.1:8787",
        false,
    );
    let dir_gw = &dir_cmds
        .iter()
        .find(|c| c.role == "gateway")
        .unwrap()
        .command;
    assert!(
        dir_gw.contains("--tokenizer-path ./models/Qwen/Qwen2.5-Coder-7B-Instruct/tokenizer.json")
    );

    let gguf_cmds = build_node_commands_for_target(
        &registry,
        "nvidia-ngc",
        "nemotron/model.gguf",
        8.0,
        0.0,
        8,
        2560,
        "auto",
        &scan,
        "127.0.0.1:8787",
        false,
    );
    let gguf_gw = &gguf_cmds
        .iter()
        .find(|c| c.role == "gateway")
        .unwrap()
        .command;
    assert!(gguf_gw.contains("--tokenizer-path nemotron/tokenizer.json"));
}

#[test]
fn test_api_token_csprng_persistence_and_rotation() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(1);
    let temp_dir = std::env::temp_dir().join(format!(
        "harmony_token_test_{}_{unique}",
        std::process::id()
    ));

    let tok1 = generate_api_token().expect("generate token 1");
    let tok2 = generate_api_token().expect("generate token 2");
    assert_eq!(tok1.len(), 64);
    assert_eq!(tok2.len(), 64);
    assert!(tok1.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_ne!(tok1, tok2);

    let (path, created_tok, created) =
        load_or_create_api_token(&temp_dir).expect("create persisted token");
    assert!(created);
    assert_eq!(created_tok.len(), 64);
    assert!(path.ends_with(NODE_PROFILE_FILENAME));
    // Token-only node-profile.json must NOT mark workload setup as configured.
    assert!(load_node_profile(&temp_dir)
        .expect("load profile")
        .is_none());

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "node-profile.json must have 0600 permissions");
    }

    let (_, reloaded_tok, created_again) =
        load_or_create_api_token(&temp_dir).expect("reload persisted token");
    assert!(!created_again);
    assert_eq!(reloaded_tok, created_tok);

    // Saving a full NodeProfile must preserve the existing api_token.
    let profile = NodeProfile {
        schema_version: 1,
        updated_at_unix_ms: 1_700_000_000_000,
        workload: WorkloadKind::Coding,
        preset: ResourcePreset::Balanced,
        selected_model_id: "qwen2.5-coder-7b".to_string(),
        provider_id: "huggingface".to_string(),
        repo_id: "Qwen/Qwen2.5-Coder-7B-Instruct".to_string(),
        contribute_ram_gb: 8.0,
        contribute_vram_gb: 0.0,
        rayon_num_threads: 4,
        layers: Some("auto".to_string()),
        rag_max_context_tokens: 1500,
        max_knowledge_gb: 5.0,
        trusted_providers: vec!["huggingface".to_string()],
        advanced_tuning: None,
        api_token: None,
        cluster_secret: None,
        credentials_revealed: None,
    };
    save_node_profile(&temp_dir, &profile).expect("save full profile");
    let loaded_profile = load_node_profile(&temp_dir)
        .expect("load full profile")
        .expect("configured profile");
    assert_eq!(loaded_profile.selected_model_id, "qwen2.5-coder-7b");
    assert_eq!(
        load_api_token_from_profile(&temp_dir)
            .expect("load api_token")
            .as_deref(),
        Some(created_tok.as_str())
    );

    // Rotating updates the token while keeping workload configuration intact.
    let (_, rotated_tok) = rotate_api_token(&temp_dir).expect("rotate token");
    assert_eq!(rotated_tok.len(), 64);
    assert_ne!(rotated_tok, created_tok);
    let after_rotate = load_node_profile(&temp_dir)
        .expect("reload profile after rotate")
        .expect("profile still configured");
    assert_eq!(after_rotate.selected_model_id, "qwen2.5-coder-7b");
    assert_eq!(
        after_rotate.api_token.as_deref(),
        Some(rotated_tok.as_str())
    );

    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_placeholder_detection_and_credentials_revealed_lifecycle() {
    assert!(is_placeholder_secret("your_api_key_here"));
    assert!(is_placeholder_secret("Change-Me-Now"));
    assert!(is_placeholder_secret("changeme"));
    assert!(is_placeholder_secret("replace_me"));
    assert!(is_placeholder_secret("TODO"));
    assert!(!is_placeholder_secret(
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    ));

    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(1);
    let dir = std::env::temp_dir().join(format!("harmony_reveal_flag_{unique}"));
    let state = load_or_create_api_token_state(&dir).expect("create state");
    assert!(state.created);
    assert!(!state.credentials_revealed);
    assert!(!load_credentials_revealed(&dir).unwrap());

    mark_credentials_revealed(&dir).unwrap();
    assert!(load_credentials_revealed(&dir).unwrap());

    let (_, rotated) = rotate_api_token(&dir).unwrap();
    assert_ne!(rotated, state.token);
    assert!(!load_credentials_revealed(&dir).unwrap());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_cluster_secret_csprng_persistence_rotation_and_constant_time_eq() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(1);
    let dir = std::env::temp_dir().join(format!(
        "harmony_cluster_secret_test_{}_{unique}",
        std::process::id()
    ));

    let state = load_or_create_cluster_secret_state(&dir).expect("create cluster secret");
    assert!(state.created);
    assert!(!state.credentials_revealed);
    assert_eq!(state.token.len(), 64);
    assert!(state.token.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(
        load_cluster_secret_from_profile(&dir).unwrap().as_deref(),
        Some(state.token.as_str())
    );
    assert!(constant_time_secret_eq(&state.token, &state.token));
    assert!(!constant_time_secret_eq("wrong", &state.token));

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&state.path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "node-profile.json must have 0600 permissions");
    }

    let reloaded = load_or_create_cluster_secret_state(&dir).expect("reload cluster secret");
    assert!(!reloaded.created);
    assert_eq!(reloaded.token, state.token);

    mark_credentials_revealed(&dir).unwrap();
    assert!(load_credentials_revealed(&dir).unwrap());

    let (_, rotated) = rotate_cluster_secret_in_profile(&dir).unwrap();
    assert_ne!(rotated, state.token);
    assert_eq!(rotated.len(), 64);
    assert!(!load_credentials_revealed(&dir).unwrap());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_node_profile_validation_backward_compat_and_corrupt_json() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(1);
    let dir = std::env::temp_dir().join(format!(
        "harmony_profile_val_{}_{unique}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");

    // Backward-compatible deserialization without `advanced_tuning` field
    let legacy_json = r#"{
      "schema_version": 1,
      "updated_at_unix_ms": 1700000000000,
      "workload": "coding",
      "preset": "balanced",
      "selected_model_id": "qwen2.5-coder-7b",
      "provider_id": "huggingface",
      "repo_id": "Qwen/Qwen2.5-Coder-7B-Instruct",
      "contribute_ram_gb": 8.0,
      "contribute_vram_gb": 0.0,
      "rayon_num_threads": 4,
      "layers": "auto",
      "rag_max_context_tokens": 2560,
      "max_knowledge_gb": 5.0,
      "trusted_providers": ["huggingface"]
    }"#;
    std::fs::write(dir.join(NODE_PROFILE_FILENAME), legacy_json).unwrap();
    let mut loaded = load_node_profile(&dir).unwrap().unwrap();
    assert!(loaded.advanced_tuning.is_none());

    // Round-trip with `advanced_tuning`
    loaded.advanced_tuning = Some(AdvancedTuning {
        moe: Some("auto".into()),
        kv_quant: Some("turbo".into()),
        performance_policy: Some("gpu-preferred".into()),
    });
    save_node_profile(&dir, &loaded).unwrap();
    let reloaded = load_node_profile(&dir).unwrap().unwrap();
    assert_eq!(reloaded.advanced_tuning, loaded.advanced_tuning);

    // Invalid profile must fail validation WITHOUT overwriting the existing valid file
    let mut bad = reloaded.clone();
    bad.schema_version = 0;
    assert!(save_node_profile(&dir, &bad).is_err());
    bad.schema_version = 1;
    bad.selected_model_id = "  ".into();
    assert!(save_node_profile(&dir, &bad).is_err());
    bad.selected_model_id = "qwen2.5-coder-7b".into();
    bad.provider_id = "".into();
    assert!(save_node_profile(&dir, &bad).is_err());
    bad.provider_id = "huggingface".into();
    bad.contribute_ram_gb = 0.1;
    assert!(save_node_profile(&dir, &bad).is_err());
    bad.contribute_ram_gb = 8.0;
    bad.contribute_vram_gb = -1.0;
    assert!(save_node_profile(&dir, &bad).is_err());
    bad.contribute_vram_gb = 0.0;
    bad.rayon_num_threads = 0;
    assert!(save_node_profile(&dir, &bad).is_err());
    bad.rayon_num_threads = 4;
    bad.layers = Some("not-a-layer-spec".into());
    assert!(save_node_profile(&dir, &bad).is_err());

    // Existing valid file must still be intact
    let still_valid = load_node_profile(&dir).unwrap().unwrap();
    assert_eq!(still_valid.selected_model_id, "qwen2.5-coder-7b");

    // Corrupt JSON produces a clear error
    std::fs::write(dir.join(NODE_PROFILE_FILENAME), b"{not valid json").unwrap();
    assert!(load_node_profile(&dir).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_scanner_live_probe_and_helper_utilities() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(1);
    let dir = std::env::temp_dir().join(format!(
        "harmony_scan_probe_{}_{unique}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let scan = SwarmScanner::scan_environment(&ScanOptions {
        data_dir: dir.clone(),
        lan_discovery_timeout: Duration::ZERO,
        lan_discovery_port: 7778,
        bootstrap_peers: Vec::new(),
        cluster_secret: None,
        http_listen_addr: "127.0.0.1:8787".into(),
        quic_listen_addr: "0.0.0.0:7777".into(),
        probe_hardware: true,
    })
    .await;
    assert!(scan.local_host.logical_cores >= 1);
    assert!(scan.local_host.physical_cores >= 1);
    assert!(scan.local_host.total_ram_mb >= 1);

    assert_eq!(resolve_data_dir(Some(&dir)), dir);
    assert!(is_public_default_cluster_secret(
        "harmony-dev-cluster-secret"
    ));
    assert!(!is_public_default_cluster_secret("custom-secret"));
    assert_eq!(sanitize_secret_option(None), (None, false));
    assert_eq!(sanitize_secret_option(Some("   ".into())), (None, false));
    assert_eq!(
        sanitize_secret_option(Some("replace_me".into())),
        (None, true)
    );
    assert_eq!(
        sanitize_secret_option(Some(" real-secret ".into())),
        (Some("real-secret".into()), false)
    );
    assert_eq!(mask_secret_last4("ab"), ("••••••••ab".into(), "ab".into()));
    assert_eq!(
        mask_secret_last4("0123456789abcdef"),
        ("••••••••cdef".into(), "cdef".into())
    );

    // Test scan_environment with cluster_secret
    let secret_scan = SwarmScanner::scan_environment(&ScanOptions {
        data_dir: dir.clone(),
        lan_discovery_timeout: Duration::ZERO,
        lan_discovery_port: 7778,
        bootstrap_peers: Vec::new(),
        cluster_secret: Some("test-cluster-secret".into()),
        http_listen_addr: "127.0.0.1:8787".into(),
        quic_listen_addr: "0.0.0.0:7777".into(),
        probe_hardware: false,
    })
    .await;
    assert!(secret_scan.mesh.peers.is_empty());

    // Vendor names & non-primary GPU
    assert_eq!(gpu_vendor_name(GpuVendor::Nvidia), "NVIDIA");
    assert_eq!(gpu_vendor_name(GpuVendor::Amd), "AMD");
    assert_eq!(gpu_vendor_name(GpuVendor::Apple), "Apple");

    let secondary = build_scanned_gpu("AMD", "RX 7900", 24_000, 20_000, false, false);
    assert_eq!(secondary.display_reserve_mb, 0);
    assert_eq!(secondary.usable_vram_mb, 20_000);

    let _ = std::fs::remove_dir_all(&dir);
}
