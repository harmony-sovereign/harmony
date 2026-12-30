//! Unit tests for `TASK-10`: `ResourceLedger` wiring, page-cache reserve,
//! unified clamped VRAM budgeting, and lease release on `Drop` / `shutdown`.

use super::builders::{
    detect_environment_with_ledger, effective_usable_vram_mb, OwnedResourceLease,
};
use crate::cli::Config;
use crate::profiler::{GpuInfo, HardwareProfile};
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
        let mut cfg = Config::default();
        cfg.vram_budget_mb = Some(5120);
        cfg.no_mmap = false;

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

    let mut cfg_mmap = Config::default();
    cfg_mmap.no_mmap = false;
    let (pledge_mmap, lease_mmap) =
        detect_environment_with_ledger(&profile, &cfg_mmap, false, &probe, &ledger_mmap, 16_384);

    let mut cfg_nommap = Config::default();
    cfg_nommap.no_mmap = true;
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
        let mut cfg = Config::default();
        cfg.contribute_vram_gb = Some(1.0);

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
        let mut cfg = Config::default();
        cfg.gpu_index = Some(vec![1]);
        cfg.vram_budget_mb = Some(8000);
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
