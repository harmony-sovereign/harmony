//! Unit tests for `TASK-10`: `ResourceLedger` wiring, page-cache reserve,
//! unified clamped VRAM budgeting, and lease release on `Drop` / `shutdown`.

use super::builders::{
    build_worker_hardware_telemetry_with_topology, candle_device_preference_with_visible_ordinal,
    detect_environment_with_ledger, effective_usable_vram_mb, resolve_gpu_target_from_topology,
    OwnedResourceLease,
};
use crate::cli::Config;
use crate::profiler::{GpuInfo, HardwareProfile, ResourcePledge};
use crate::resource_ledger::{
    HostMemoryProbe, HostMemorySample, OsPidLivenessChecker, PidLivenessChecker, ResourceLedger,
    ResourceLedgerConfig, SysinfoHostMemoryProbe,
};
use std::path::PathBuf;
use std::sync::Arc;

struct FakeMemoryProbe {
    total_mb: u64,
    available_mb: u64,
}

impl HostMemoryProbe for FakeMemoryProbe {
    fn sample_host_memory(&self) -> HostMemorySample {
        HostMemorySample {
            total_mb: self.total_mb,
            available_mb: self.available_mb,
        }
    }
}

struct FakePidLiveness {
    pid: u32,
}

impl PidLivenessChecker for FakePidLiveness {
    fn current_pid(&self) -> u32 {
        self.pid
    }

    fn is_alive(&self, pid: u32) -> bool {
        pid == self.pid
    }
}

fn temp_ledger_path(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "harmony-task10-{name}-{}-{}",
        std::process::id(),
        super::session_seed()
    ));
    let _ = std::fs::create_dir_all(&dir);
    dir.join("host-resource-ledger-v1.json")
}

fn t2_gpu_profile(free_mb: u32, total_mb: u32) -> HardwareProfile {
    HardwareProfile {
        total_ram_mb: 36_330,
        available_ram_mb: 36_330,
        cpu_cores: 16,
        gpus: vec![GpuInfo {
            vendor: crate::profiler::GpuVendor::Nvidia,
            name: "NVIDIA GeForce GTX 1660".to_string(),
            vram_total_mb: total_mb,
            vram_free_mb: free_mb,
            unified_memory: false,
        }],
        runtimes: Vec::new(),
    }
}

fn with_info_subscriber<F: FnOnce()>(f: F) {
    let sub = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_writer(std::io::sink)
        .finish();
    tracing::subscriber::with_default(sub, f);
}

#[test]
fn builder_with_fake_probe_and_temp_ledger_unifies_pledge_and_usable_vram() {
    with_info_subscriber(|| {
        let ledger_path = temp_ledger_path("unify-vram");
        let ledger = Arc::new(ResourceLedger::new(
            ResourceLedgerConfig {
                ledger_path: ledger_path.clone(),
                default_os_reserve_mb: 2048,
            },
            Box::new(FakePidLiveness { pid: 1001 }),
        ));
        let probe = FakeMemoryProbe {
            total_mb: 36_330,
            available_mb: 36_330,
        };
        let profile = t2_gpu_profile(5024, 6144);
        let cfg = Config {
            vram_budget_mb: Some(5120),
            no_mmap: false,
            ..Default::default()
        };

        let (pledge, lease) =
            detect_environment_with_ledger(&profile, &cfg, true, &probe, &ledger, 0);

        // 5024 free - 350 reserve = 4674 MiB (clamped down from 5120, not floored to 4096)
        assert_eq!(pledge.vram_mb, 4674);
        assert_eq!(effective_usable_vram_mb(&pledge, &cfg), pledge.vram_mb);
        assert!(lease.is_some(), "expected ledger lease to be acquired");

        let active = ledger.active_leases().expect("read active leases");
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].vram_mb, 4674);
        assert_eq!(active[0].ram_mb, u64::from(pledge.ram_mb));

        drop(lease);
        let _ = std::fs::remove_dir_all(ledger_path.parent().unwrap());
    });
}

#[test]
fn dropping_owned_resource_lease_releases_lease_on_disk_immediately() {
    let ledger_path = temp_ledger_path("drop-release");
    let ledger = Arc::new(ResourceLedger::new(
        ResourceLedgerConfig {
            ledger_path: ledger_path.clone(),
            default_os_reserve_mb: 2048,
        },
        Box::new(FakePidLiveness { pid: 2002 }),
    ));
    let probe = FakeMemoryProbe {
        total_mb: 32_768,
        available_mb: 32_768,
    };
    let profile = t2_gpu_profile(8192, 8192);
    let cfg = Config::default();

    let (_pledge, lease) = detect_environment_with_ledger(&profile, &cfg, true, &probe, &ledger, 0);
    let lease: OwnedResourceLease = lease.expect("lease acquired");
    assert_eq!(ledger.active_leases().unwrap().len(), 1);

    drop(lease);
    assert!(
        ledger.active_leases().unwrap().is_empty(),
        "dropping OwnedResourceLease must release lease on disk immediately"
    );

    let _ = std::fs::remove_dir_all(ledger_path.parent().unwrap());
}

#[test]
fn no_mmap_false_applies_page_cache_reserve_while_no_mmap_true_skips_it() {
    let ledger_path_mmap = temp_ledger_path("mmap-reserve");
    let ledger_mmap = Arc::new(ResourceLedger::new(
        ResourceLedgerConfig {
            ledger_path: ledger_path_mmap.clone(),
            default_os_reserve_mb: 2048,
        },
        Box::new(FakePidLiveness { pid: 3001 }),
    ));
    let ledger_path_nommap = temp_ledger_path("nommap-skip");
    let ledger_nommap = Arc::new(ResourceLedger::new(
        ResourceLedgerConfig {
            ledger_path: ledger_path_nommap.clone(),
            default_os_reserve_mb: 2048,
        },
        Box::new(FakePidLiveness { pid: 3002 }),
    ));
    let probe = FakeMemoryProbe {
        total_mb: 36_330,
        available_mb: 32_768,
    };
    let profile = t2_gpu_profile(0, 0);

    let cfg_mmap = Config {
        no_mmap: false,
        ..Default::default()
    };
    let (pledge_mmap, lease_mmap) =
        detect_environment_with_ledger(&profile, &cfg_mmap, false, &probe, &ledger_mmap, 16_384);

    let cfg_nommap = Config {
        no_mmap: true,
        ..Default::default()
    };
    let (pledge_nommap, lease_nommap) = detect_environment_with_ledger(
        &profile,
        &cfg_nommap,
        false,
        &probe,
        &ledger_nommap,
        16_384,
    );

    assert!(
        pledge_nommap.ram_mb > pledge_mmap.ram_mb,
        "no_mmap=true ({}) must pledge more RAM than no_mmap=false ({}) due to page-cache reserve",
        pledge_nommap.ram_mb,
        pledge_mmap.ram_mb
    );

    drop(lease_mmap);
    drop(lease_nommap);
    let _ = std::fs::remove_dir_all(ledger_path_mmap.parent().unwrap());
    let _ = std::fs::remove_dir_all(ledger_path_nommap.parent().unwrap());
}

#[test]
fn insufficient_free_vram_falls_back_gracefully_to_zero_vram_pledge() {
    with_info_subscriber(|| {
        let ledger_path = temp_ledger_path("low-vram");
        let ledger = Arc::new(ResourceLedger::new(
            ResourceLedgerConfig {
                ledger_path: ledger_path.clone(),
                default_os_reserve_mb: 2048,
            },
            Box::new(FakePidLiveness { pid: 4001 }),
        ));
        let probe = FakeMemoryProbe {
            total_mb: 16_384,
            available_mb: 16_384,
        };
        let profile = t2_gpu_profile(200, 2048);
        let cfg = Config {
            contribute_vram_gb: Some(1.0),
            ..Default::default()
        };

        let (pledge, lease) =
            detect_environment_with_ledger(&profile, &cfg, true, &probe, &ledger, 0);
        assert_eq!(pledge.vram_mb, 0);
        assert!(lease.is_some());

        drop(lease);
        let _ = std::fs::remove_dir_all(ledger_path.parent().unwrap());
    });
}

#[test]
fn ledger_io_error_degrades_gracefully_without_panicking() {
    with_info_subscriber(|| {
        let dir = temp_ledger_path("symlink-err")
            .parent()
            .unwrap()
            .to_path_buf();
        let ledger_path = dir.join("host-resource-ledger-v1.json");
        let target = dir.join("target.json");
        std::fs::write(&target, "{}").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&target, &ledger_path).unwrap();

        let ledger = Arc::new(ResourceLedger::new(
            ResourceLedgerConfig {
                ledger_path: ledger_path.clone(),
                default_os_reserve_mb: 2048,
            },
            Box::new(FakePidLiveness { pid: 5001 }),
        ));
        let probe = FakeMemoryProbe {
            total_mb: 16_384,
            available_mb: 16_384,
        };
        let mut profile = t2_gpu_profile(0, 0);
        profile.total_ram_mb = 16_384;
        profile.available_ram_mb = 16_384;
        let cfg = Config::default();

        let (pledge, lease) =
            detect_environment_with_ledger(&profile, &cfg, false, &probe, &ledger, 0);
        #[cfg(unix)]
        assert!(
            lease.is_none(),
            "symlinked ledger must degrade to None lease"
        );
        assert!(pledge.ram_mb > 0, "fallback RAM pledge should still be > 0");

        let _ = std::fs::remove_dir_all(&dir);
    });
}

#[test]
fn estimate_model_file_mb_handles_file_dir_and_missing_paths() {
    let dir = temp_ledger_path("model-size")
        .parent()
        .unwrap()
        .to_path_buf();
    let gguf_file = dir.join("shard-00001.gguf");
    let f = std::fs::File::create(&gguf_file).unwrap();
    f.set_len(12 * 1024 * 1024).unwrap();
    drop(f);
    std::fs::write(dir.join("README.txt"), b"ignore me").unwrap();

    let mut cfg = Config::default();
    assert_eq!(super::builders::estimate_model_file_mb(&cfg), 0);

    cfg.candle_model = Some(gguf_file.clone());
    assert_eq!(super::builders::estimate_model_file_mb(&cfg), 12);

    cfg.candle_model = Some(dir.clone());
    assert_eq!(super::builders::estimate_model_file_mb(&cfg), 12);

    cfg.candle_model = Some(dir.join("does-not-exist.gguf"));
    assert_eq!(super::builders::estimate_model_file_mb(&cfg), 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn select_gpu_index_and_no_gpu_or_no_backend_branches_degrade_cleanly() {
    with_info_subscriber(|| {
        let ledger_path = temp_ledger_path("gpu-branches");
        let ledger = Arc::new(ResourceLedger::new(
            ResourceLedgerConfig {
                ledger_path: ledger_path.clone(),
                default_os_reserve_mb: 2048,
            },
            Box::new(FakePidLiveness { pid: 6001 }),
        ));
        let probe = FakeMemoryProbe {
            total_mb: 16_384,
            available_mb: 16_384,
        };
        let mut profile = t2_gpu_profile(4096, 4096);
        profile.gpus.push(GpuInfo {
            vendor: crate::profiler::GpuVendor::Nvidia,
            name: "GTX 1070".to_string(),
            vram_total_mb: 8192,
            vram_free_mb: 7000,
            unified_memory: false,
        });

        // Explicit --gpu-index 1 selects the second GPU (7000 - 350 = 6650).
        let mut cfg = Config {
            gpu_index: Some(vec![1]),
            vram_budget_mb: Some(8000),
            ..Default::default()
        };
        let (pledge, lease) =
            detect_environment_with_ledger(&profile, &cfg, true, &probe, &ledger, 0);
        assert_eq!(pledge.vram_mb, 6650);
        drop(lease);

        // Out-of-range --gpu-index 99 -> no discrete GPU found -> vram_mb == 0.
        cfg.gpu_index = Some(vec![99]);
        let (pledge_oob, lease_oob) =
            detect_environment_with_ledger(&profile, &cfg, true, &probe, &ledger, 0);
        assert_eq!(pledge_oob.vram_mb, 0);
        assert_eq!(effective_usable_vram_mb(&pledge_oob, &cfg), 8000);
        drop(lease_oob);

        // gpu_backend_compiled == false with requested VRAM -> vram_mb == 0.
        cfg.gpu_index = None;
        let (pledge_cpu, lease_cpu) =
            detect_environment_with_ledger(&profile, &cfg, false, &probe, &ledger, 0);
        assert_eq!(pledge_cpu.vram_mb, 0);
        drop(lease_cpu);

        let _ = std::fs::remove_dir_all(ledger_path.parent().unwrap());
    });
}

#[test]
fn dropping_lease_logs_warning_gracefully_when_ledger_becomes_symlink() {
    with_info_subscriber(|| {
        let dir = temp_ledger_path("drop-symlink-warn")
            .parent()
            .unwrap()
            .to_path_buf();
        let ledger_path = dir.join("host-resource-ledger-v1.json");
        let ledger = Arc::new(ResourceLedger::new(
            ResourceLedgerConfig {
                ledger_path: ledger_path.clone(),
                default_os_reserve_mb: 2048,
            },
            Box::new(FakePidLiveness { pid: 7001 }),
        ));
        let probe = FakeMemoryProbe {
            total_mb: 16_384,
            available_mb: 16_384,
        };
        let profile = t2_gpu_profile(0, 0);
        let cfg = Config::default();

        let (_pledge, lease) =
            detect_environment_with_ledger(&profile, &cfg, false, &probe, &ledger, 0);
        assert!(lease.is_some());

        #[cfg(unix)]
        {
            let _ = std::fs::remove_file(&ledger_path);
            let target = dir.join("evil.json");
            std::fs::write(&target, "{}").unwrap();
            std::os::unix::fs::symlink(&target, &ledger_path).unwrap();
        }
        drop(lease);
        let _ = std::fs::remove_dir_all(&dir);
    });
}

#[test]
fn os_shim_probe_and_liveness_smoke_check() {
    let mem = SysinfoHostMemoryProbe.sample_host_memory();
    assert!(mem.total_mb > 0, "host total_mb should be > 0");
    let liveness = OsPidLivenessChecker;
    let pid = liveness.current_pid();
    assert!(pid > 0);
    assert!(liveness.is_alive(pid));
    assert!(!liveness.is_alive(0));
}

#[test]
fn topology_resolution_separates_pci_and_visible_cuda_ordinals_and_enriches_telemetry() {
    with_info_subscriber(|| {
        let raw_gpus = vec![
            crate::gpu_topology::RawGpuDevice {
                pci_ordinal: 0,
                pci_bus_id: "0000:01:00.0".to_string(),
                uuid: "GPU-1660-aaaa-1111".to_string(),
                name: "NVIDIA GeForce GTX 1660".to_string(),
                sm_arch: 75,
                total_vram_mb: 6144,
                free_vram_mb: 5024,
            },
            crate::gpu_topology::RawGpuDevice {
                pci_ordinal: 1,
                pci_bus_id: "0000:02:00.0".to_string(),
                uuid: "GPU-1070-bbbb-2222".to_string(),
                name: "NVIDIA GeForce GTX 1070".to_string(),
                sm_arch: 61,
                total_vram_mb: 8192,
                free_vram_mb: 7900,
            },
        ];
        let profile = HardwareProfile {
            total_ram_mb: 36_330,
            available_ram_mb: 32_000,
            cpu_cores: 12,
            gpus: vec![],
            runtimes: vec![],
        };
        let cfg = Config {
            gpu_index: Some(vec![1]),
            ..Default::default()
        };

        // CUDA_VISIBLE_DEVICES=1,0 maps PCI 1 -> visible CUDA ordinal 0.
        let swapped_env = crate::gpu_topology::CudaEnvConfig {
            cuda_visible_devices: Some("1,0".to_string()),
            cuda_device_order: Some("PCI_BUS_ID".to_string()),
        };
        let resolved = resolve_gpu_target_from_topology(&profile, &raw_gpus, &cfg, &swapped_env)
            .expect("PCI GPU 1 should resolve when CUDA_VISIBLE_DEVICES=1,0");
        assert_eq!(resolved.pci_ordinal, 1);
        assert_eq!(resolved.visible_cuda_ordinal, 0);

        let pledge = ResourcePledge {
            ram_mb: 14_000,
            vram_mb: 7_550,
        };
        let pref = candle_device_preference_with_visible_ordinal(
            &pledge,
            &cfg,
            Some(resolved.visible_cuda_ordinal),
        );
        assert!(matches!(
            pref,
            compute_plane::CandleDevicePreference::CudaOrdinal {
                ordinal: 0,
                max_vram_mb: 7_550
            }
        ));

        let cal = crate::gpu_topology::CalibrationMetrics {
            gemv_gflops: 420.5,
            mem_bw_gbps: 224.0,
            router_ms: 0.4,
            best_cpu_repack: true,
            p_state_tag: "P2".to_string(),
        };
        let hw = build_worker_hardware_telemetry_with_topology(
            &profile,
            &pledge,
            &cfg,
            Some(&resolved),
            Some(&cal),
        );
        assert_eq!(hw.gpu_ordinal, Some(1));
        assert_eq!(hw.visible_cuda_ordinal, Some(0));
        assert_eq!(hw.gpu_uuid.as_deref(), Some("GPU-1070-bbbb-2222"));
        assert_eq!(hw.pci_bus_id.as_deref(), Some("0000:02:00.0"));
        assert_eq!(hw.sm_arch, Some(61));
        assert_eq!(hw.calibrated_mem_bw_gbps, Some(224.0));
        assert_eq!(hw.calibrated_gemv_gflops, Some(420.5));
        assert_eq!(hw.p_state_tag.as_deref(), Some("P2"));

        // Hidden GPU under CUDA_VISIBLE_DEVICES=0 returns None cleanly.
        let hidden_env = crate::gpu_topology::CudaEnvConfig {
            cuda_visible_devices: Some("0".to_string()),
            cuda_device_order: None,
        };
        assert!(resolve_gpu_target_from_topology(&profile, &raw_gpus, &cfg, &hidden_env).is_none());

        // Auto-selection without --gpu-index picks highest free VRAM (PCI 1).
        let auto_cfg = Config {
            gpu_index: None,
            ..Default::default()
        };
        let auto_resolved =
            resolve_gpu_target_from_topology(&profile, &raw_gpus, &auto_cfg, &swapped_env)
                .expect("auto selection should succeed");
        assert_eq!(auto_resolved.pci_ordinal, 1);
        assert_eq!(auto_resolved.visible_cuda_ordinal, 0);
    });
}

#[test]
fn worker_hardware_telemetry_json_deserializes_legacy_peer_without_new_fields() {
    let legacy_json = r#"{
        "backend": "cuda",
        "gpu_name": "NVIDIA GeForce GTX 1660",
        "gpu_ordinal": 1,
        "gpu_count": 2,
        "vram_total_mb": 6144,
        "vram_free_mb": 5024,
        "vram_usable_mb": 4674,
        "ram_total_mb": 36330,
        "ram_free_mb": 32000,
        "ram_usable_mb": 14000,
        "cpu_cores": 12,
        "pcie_h2d_gbps": 6.5,
        "spillover_override": null,
        "ram_offload_override_mb": null
    }"#;
    let decoded: protocol::WorkerHardwareTelemetry =
        serde_json::from_str(legacy_json).expect("legacy peer JSON must deserialize");
    assert_eq!(decoded.backend, "cuda");
    assert_eq!(decoded.gpu_ordinal, Some(1));
    assert_eq!(decoded.gpu_uuid, None);
    assert_eq!(decoded.visible_cuda_ordinal, None);
    assert_eq!(decoded.calibrated_mem_bw_gbps, None);
    assert_eq!(decoded.p_state_tag, None);
}

#[test]
fn ram_page_cache_reserve_mb_flows_from_cli_env_and_toml_to_resource_ledger() {
    use clap::Parser;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());
    let _guard = ENV_LOCK.lock().unwrap();

    with_info_subscriber(|| {
        let dir = temp_ledger_path("page-cache-override")
            .parent()
            .unwrap()
            .to_path_buf();
        let toml_path = dir.join("worker.toml");
        std::fs::write(&toml_path, "ram_page_cache_reserve_mb = 512\n").unwrap();

        let probe = FakeMemoryProbe {
            total_mb: 32_768,
            available_mb: 16_384,
        };
        let profile = t2_gpu_profile(0, 0);

        // 1. worker.toml value (512 MiB) reaches ResourceLedger unchanged:
        //    avail_capped = 16384 - 512/2 = 16128 -> pledged = 16128 / 2 = 8064 MiB.
        std::env::remove_var("HARMONY_RAM_PAGE_CACHE_RESERVE_MB");
        let args_toml = crate::cli::CliArgs::try_parse_from([
            "harmony",
            "--config",
            toml_path.to_str().unwrap(),
            "contribute",
        ])
        .unwrap();
        let cfg_toml = Config::from_cli_with_worker_toml(args_toml).unwrap();
        assert_eq!(cfg_toml.ram_page_cache_reserve_mb, Some(512));
        let ledger_toml = Arc::new(ResourceLedger::new(
            ResourceLedgerConfig {
                ledger_path: dir.join("ledger-toml.json"),
                default_os_reserve_mb: 2048,
            },
            Box::new(FakePidLiveness { pid: 8101 }),
        ));
        let (pledge_toml, lease_toml) =
            detect_environment_with_ledger(&profile, &cfg_toml, false, &probe, &ledger_toml, 4096);
        assert_eq!(pledge_toml.ram_mb, 8_064);
        drop(lease_toml);

        // 2. Env overrides worker.toml (1024 MiB):
        //    avail_capped = 16384 - 1024/2 = 15872 -> pledged = 15872 / 2 = 7936 MiB.
        std::env::set_var("HARMONY_RAM_PAGE_CACHE_RESERVE_MB", "1024");
        let args_env = crate::cli::CliArgs::try_parse_from([
            "harmony",
            "--config",
            toml_path.to_str().unwrap(),
            "contribute",
        ])
        .unwrap();
        let cfg_env = Config::from_cli_with_worker_toml(args_env).unwrap();
        assert_eq!(cfg_env.ram_page_cache_reserve_mb, Some(1024));
        let ledger_env = Arc::new(ResourceLedger::new(
            ResourceLedgerConfig {
                ledger_path: dir.join("ledger-env.json"),
                default_os_reserve_mb: 2048,
            },
            Box::new(FakePidLiveness { pid: 8102 }),
        ));
        let (pledge_env, lease_env) =
            detect_environment_with_ledger(&profile, &cfg_env, false, &probe, &ledger_env, 4096);
        assert_eq!(pledge_env.ram_mb, 7_936);
        drop(lease_env);

        // 3. CLI overrides env and worker.toml (2048 MiB):
        //    avail_capped = 16384 - 2048/2 = 15360 -> pledged = 15360 / 2 = 7680 MiB.
        let args_cli = crate::cli::CliArgs::try_parse_from([
            "harmony",
            "--config",
            toml_path.to_str().unwrap(),
            "--ram-page-cache-reserve-mb",
            "2048",
            "contribute",
        ])
        .unwrap();
        let cfg_cli = Config::from_cli_with_worker_toml(args_cli).unwrap();
        std::env::remove_var("HARMONY_RAM_PAGE_CACHE_RESERVE_MB");
        assert_eq!(cfg_cli.ram_page_cache_reserve_mb, Some(2048));
        let ledger_cli = Arc::new(ResourceLedger::new(
            ResourceLedgerConfig {
                ledger_path: dir.join("ledger-cli.json"),
                default_os_reserve_mb: 2048,
            },
            Box::new(FakePidLiveness { pid: 8103 }),
        ));
        let (pledge_cli, lease_cli) =
            detect_environment_with_ledger(&profile, &cfg_cli, false, &probe, &ledger_cli, 4096);
        assert_eq!(pledge_cli.ram_mb, 7_680);
        drop(lease_cli);

        let _ = std::fs::remove_dir_all(&dir);
    });
}

#[test]
fn choose_layers_sends_resolved_gpu_uuid_and_ordinal_for_second_gpu() {
    let raw_gpus = vec![
        crate::gpu_topology::RawGpuDevice {
            pci_ordinal: 0,
            pci_bus_id: "0000:01:00.0".to_string(),
            uuid: "GPU-1660-aaaa-1111".to_string(),
            name: "NVIDIA GeForce GTX 1660".to_string(),
            sm_arch: 75,
            total_vram_mb: 6144,
            free_vram_mb: 5024,
        },
        crate::gpu_topology::RawGpuDevice {
            pci_ordinal: 1,
            pci_bus_id: "0000:02:00.0".to_string(),
            uuid: "GPU-1070-bbbb-2222".to_string(),
            name: "NVIDIA GeForce GTX 1070".to_string(),
            sm_arch: 61,
            total_vram_mb: 8192,
            free_vram_mb: 7900,
        },
    ];
    let profile = HardwareProfile {
        cpu_cores: 12,
        total_ram_mb: 36_330,
        available_ram_mb: 32_000,
        gpus: vec![],
        runtimes: vec![],
    };
    let cuda_env = crate::gpu_topology::CudaEnvConfig {
        cuda_visible_devices: None,
        cuda_device_order: Some("PCI_BUS_ID".to_string()),
    };

    let cfg0 = Config {
        gpu_index: Some(vec![0]),
        ..Default::default()
    };
    let cfg1 = Config {
        gpu_index: Some(vec![1]),
        ..Default::default()
    };
    let target0 = resolve_gpu_target_from_topology(&profile, &raw_gpus, &cfg0, &cuda_env)
        .expect("GPU 0 should resolve");
    let target1 = resolve_gpu_target_from_topology(&profile, &raw_gpus, &cfg1, &cuda_env)
        .expect("GPU 1 should resolve");

    let pledge0 = ResourcePledge {
        ram_mb: 14_000,
        vram_mb: 4_674,
    };
    let pledge1 = ResourcePledge {
        ram_mb: 14_000,
        vram_mb: 7_550,
    };

    let req0 = super::membership::build_cluster_assignment_request(
        "peer-gpu0",
        protocol::AllocationRequest::Manual { start: 0, end: 31 },
        &profile,
        &pledge0,
        &cfg0,
        Some(&target0),
        None,
        Some(48),
        Some("qwen3-30b".to_string()),
        None,
        None,
    );
    let req1 = super::membership::build_cluster_assignment_request(
        "peer-gpu1",
        protocol::AllocationRequest::Manual { start: 31, end: 48 },
        &profile,
        &pledge1,
        &cfg1,
        Some(&target1),
        None,
        Some(48),
        Some("qwen3-30b".to_string()),
        None,
        None,
    );

    assert_eq!(
        req0.hardware.gpu_name.as_deref(),
        Some("NVIDIA GeForce GTX 1660")
    );
    assert_eq!(req0.hardware.gpu_ordinal, Some(0));
    assert_eq!(
        req0.hardware.gpu_uuid.as_deref(),
        Some("GPU-1660-aaaa-1111")
    );

    assert_eq!(
        req1.hardware.gpu_name.as_deref(),
        Some("NVIDIA GeForce GTX 1070")
    );
    assert_eq!(req1.hardware.gpu_ordinal, Some(1));
    assert_eq!(
        req1.hardware.gpu_uuid.as_deref(),
        Some("GPU-1070-bbbb-2222")
    );
}
