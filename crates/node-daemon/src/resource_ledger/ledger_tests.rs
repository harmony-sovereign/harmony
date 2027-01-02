use super::*;
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("harmony-test-{prefix}-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct FakeHostProbe {
    sample: Mutex<HostMemorySample>,
}

impl FakeHostProbe {
    fn new(total_mb: u64, available_mb: u64) -> Self {
        Self {
            sample: Mutex::new(HostMemorySample {
                total_mb,
                available_mb,
            }),
        }
    }

    fn set_available(&self, available_mb: u64) {
        self.sample.lock().unwrap().available_mb = available_mb;
    }
}

impl HostMemoryProbe for FakeHostProbe {
    fn sample_host_memory(&self) -> HostMemorySample {
        *self.sample.lock().unwrap()
    }
}

struct FakePidChecker {
    current: u32,
    alive: Mutex<HashSet<u32>>,
}

impl FakePidChecker {
    fn new(current: u32, alive_pids: &[u32]) -> Self {
        Self {
            current,
            alive: Mutex::new(alive_pids.iter().copied().collect()),
        }
    }
}

impl PidLivenessChecker for FakePidChecker {
    fn current_pid(&self) -> u32 {
        self.current
    }

    fn is_alive(&self, pid: u32) -> bool {
        self.alive.lock().unwrap().contains(&pid)
    }
}

struct SharedPidChecker {
    current: u32,
    alive: Arc<Mutex<HashSet<u32>>>,
}

impl PidLivenessChecker for SharedPidChecker {
    fn current_pid(&self) -> u32 {
        self.current
    }

    fn is_alive(&self, pid: u32) -> bool {
        self.alive.lock().unwrap().contains(&pid)
    }
}

#[test]
fn two_sequential_workers_share_pool_without_double_pledging() {
    let tmp = TempDir::new("seq");
    let ledger_path = tmp.path().join("host-ledger.json");
    let alive = Arc::new(Mutex::new(HashSet::from([1001u32, 1002u32])));

    // Incident baseline: ~36,330 MB available before T1, ~35,641 MB available before T2,
    // with 18 GiB Q4_K_M GGUF (no_mmap: false).
    let probe = FakeHostProbe::new(65536, 36330);
    let ram_cfg = RamPledgeConfig {
        no_mmap: false,
        model_file_mb: 18432, // 18 GiB -> page-cache reserve = 4608 MiB
        os_reserve_mb: 2048,
        mmap_page_cache_reserve_mb_override: None,
        requested_ram_mb: None,
    };

    let ledger_t1 = ResourceLedger::new(
        ResourceLedgerConfig {
            ledger_path: ledger_path.clone(),
            default_os_reserve_mb: 2048,
        },
        Box::new(SharedPidChecker {
            current: 1001,
            alive: Arc::clone(&alive),
        }),
    );
    let (lease_t1, plan_t1) = ledger_t1
        .acquire_pledged_ram_lease(&probe, ram_cfg, 4096, Some("GPU-T1".into()))
        .unwrap();

    assert_eq!(plan_t1.mmap_page_cache_reserve_mb, 4608);
    assert!(plan_t1.pledged_ram_mb > 0);
    assert!(
        plan_t1.pledged_ram_mb <= plan_t1.host_pledgeable_pool_mb,
        "T1 pledge {} exceeded pool {}",
        plan_t1.pledged_ram_mb,
        plan_t1.host_pledgeable_pool_mb
    );

    // T2 starts after T1 has pledged; available RAM is 35641 MB.
    probe.set_available(35641);
    let ledger_t2 = ResourceLedger::new(
        ResourceLedgerConfig {
            ledger_path,
            default_os_reserve_mb: 2048,
        },
        Box::new(SharedPidChecker {
            current: 1002,
            alive,
        }),
    );
    let (lease_t2, plan_t2) = ledger_t2
        .acquire_pledged_ram_lease(&probe, ram_cfg, 4096, Some("GPU-T2".into()))
        .unwrap();

    assert_eq!(plan_t2.active_sibling_ram_mb, lease_t1.ram_mb);
    let combined = lease_t1.ram_mb + lease_t2.ram_mb;
    assert!(
        combined <= plan_t2.host_pledgeable_pool_mb,
        "combined T1+T2 pledge ({combined} MiB) exceeded pool ({} MiB)",
        plan_t2.host_pledgeable_pool_mb
    );
    assert!(
        36330u64.saturating_sub(combined) >= plan_t2.mmap_page_cache_reserve_mb / 2,
        "page-cache reserve was violated: combined={combined}"
    );
}

#[test]
fn dead_pid_lease_is_reaped_and_live_pid_is_protected() {
    let tmp = TempDir::new("reap");
    let ledger_path = tmp.path().join("host-ledger.json");
    let alive = Arc::new(Mutex::new(HashSet::from([2001u32, 2002u32])));

    let ledger = ResourceLedger::new(
        ResourceLedgerConfig {
            ledger_path: ledger_path.clone(),
            default_os_reserve_mb: 2048,
        },
        Box::new(SharedPidChecker {
            current: 2001,
            alive: Arc::clone(&alive),
        }),
    );

    let l1 = ledger
        .acquire_lease(2001, 10_000, 4096, Some("GPU-0".into()))
        .unwrap();
    let l2 = ledger
        .acquire_lease(2002, 12_000, 4096, Some("GPU-1".into()))
        .unwrap();
    assert_eq!(ledger.active_leases().unwrap().len(), 2);

    // Simulate PID 2001 crashing without releasing its lease.
    alive.lock().unwrap().remove(&2001);

    let reaped = ledger.reap_stale_pids().unwrap();
    assert_eq!(reaped.len(), 1);
    assert_eq!(reaped[0].lease_id, l1.lease_id);

    let remaining = ledger.active_leases().unwrap();
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].lease_id, l2.lease_id);
}

#[test]
fn corrupt_or_empty_json_ledger_recovers_cleanly_without_panicking() {
    let tmp = TempDir::new("corrupt");
    let ledger_path = tmp.path().join("host-ledger.json");

    // Empty file case
    std::fs::write(&ledger_path, b"").unwrap();
    let ledger = ResourceLedger::new(
        ResourceLedgerConfig {
            ledger_path: ledger_path.clone(),
            default_os_reserve_mb: 2048,
        },
        Box::new(FakePidChecker::new(3001, &[3001])),
    );
    let lease = ledger.acquire_lease(3001, 4096, 2048, None).unwrap();
    assert_eq!(lease.pid, 3001);
    assert_eq!(ledger.active_leases().unwrap().len(), 1);

    // Corrupt JSON case
    std::fs::write(&ledger_path, b"{not valid json!!!").unwrap();
    let active = ledger.active_leases().unwrap();
    assert!(active.is_empty());

    // Verify corrupt file was quarantined rather than panicking
    let has_corrupt_backup = std::fs::read_dir(tmp.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .any(|e| e.file_name().to_string_lossy().contains(".corrupt-"));
    assert!(has_corrupt_backup);
}

#[test]
fn concurrent_multithread_acquire_release_preserves_invariants() {
    let tmp = TempDir::new("conc");
    let ledger_path = tmp.path().join("concurrent-ledger.json");
    let pids: Vec<u32> = (4000..4016).collect();
    let ledger = Arc::new(ResourceLedger::new(
        ResourceLedgerConfig {
            ledger_path,
            default_os_reserve_mb: 2048,
        },
        Box::new(FakePidChecker::new(4000, &pids)),
    ));

    let mut handles = Vec::new();
    for i in 0..16u32 {
        let l = Arc::clone(&ledger);
        handles.push(std::thread::spawn(move || {
            let pid = 4000 + i;
            let lease = l
                .acquire_lease(pid, 1024 + u64::from(i), 512, Some(format!("GPU-{i}")))
                .unwrap();
            assert_eq!(lease.pid, pid);
            l.release_lease(lease.lease_id).unwrap();
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    assert!(ledger.active_leases().unwrap().is_empty());
}

#[test]
fn raii_guard_releases_on_drop_and_no_mmap_skips_page_cache_reserve() {
    let tmp = TempDir::new("guard");
    let ledger_path = tmp.path().join("guard-ledger.json");
    let ledger = ResourceLedger::new(
        ResourceLedgerConfig {
            ledger_path,
            default_os_reserve_mb: 2048,
        },
        Box::new(FakePidChecker::new(5001, &[5001])),
    );

    {
        let guard = ledger.acquire_guard(5001, 2048, 1024, None).unwrap();
        assert_eq!(guard.lease().pid, 5001);
        assert_eq!(ledger.active_leases().unwrap().len(), 1);
    }
    assert!(ledger.active_leases().unwrap().is_empty());

    let plan_no_mmap = compute_ram_pledge(
        HostMemorySample {
            total_mb: 65536,
            available_mb: 36330,
        },
        0,
        RamPledgeConfig {
            no_mmap: true,
            model_file_mb: 18432,
            os_reserve_mb: 2048,
            mmap_page_cache_reserve_mb_override: None,
            requested_ram_mb: None,
        },
    );
    assert_eq!(plan_no_mmap.mmap_page_cache_reserve_mb, 0);
    assert_eq!(plan_no_mmap.host_pledgeable_pool_mb, 36330);
}

#[test]
fn defaults_overrides_explicit_release_and_error_paths_are_handled() {
    let default_cfg = ResourceLedgerConfig::default();
    assert_eq!(default_cfg.default_os_reserve_mb, 2048);
    assert!(default_cfg
        .ledger_path
        .ends_with("host-resource-ledger-v1.json"));

    let ram_default = RamPledgeConfig::default();
    assert!(!ram_default.no_mmap);
    assert_eq!(ram_default.os_reserve_mb, 2048);

    // Override + explicit requested_ram_mb + tiny remaining_pool_mb (<= 1)
    let plan_override = compute_ram_pledge(
        HostMemorySample {
            total_mb: 32768,
            available_mb: 16384,
        },
        0,
        RamPledgeConfig {
            no_mmap: false,
            model_file_mb: 4096,
            os_reserve_mb: 2048,
            mmap_page_cache_reserve_mb_override: Some(1024),
            requested_ram_mb: Some(5000),
        },
    );
    assert_eq!(plan_override.mmap_page_cache_reserve_mb, 1024);
    assert_eq!(plan_override.pledged_ram_mb, 5000);

    let plan_tiny = compute_ram_pledge(
        HostMemorySample {
            total_mb: 4096,
            available_mb: 3072,
        },
        2047,
        ram_default,
    );
    assert_eq!(plan_tiny.remaining_pool_mb, 1);
    assert_eq!(plan_tiny.pledged_ram_mb, 1);

    // Explicit ResourceLeaseGuard::release and path()
    let tmp = TempDir::new("edge");
    let ledger_path = tmp.path().join("edge-ledger.json");
    let ledger = ResourceLedger::new(
        ResourceLedgerConfig {
            ledger_path: ledger_path.clone(),
            default_os_reserve_mb: 2048,
        },
        Box::new(FakePidChecker::new(6001, &[6001])),
    );
    assert_eq!(ledger.path(), ledger_path.as_path());

    let guard = ledger.acquire_guard(6001, 1024, 512, None).unwrap();
    guard.release().unwrap();
    assert!(ledger.active_leases().unwrap().is_empty());

    // next_lease_id == 0 recovery
    std::fs::write(
        &ledger_path,
        br#"{"version":1,"next_lease_id":0,"leases":[{"lease_id":7,"pid":6001,"ram_mb":512,"vram_mb":256,"gpu_id":null,"acquired_at_unix_ms":1}]}"#,
    )
    .unwrap();
    let next_lease = ledger.acquire_lease(6001, 512, 256, None).unwrap();
    assert_eq!(next_lease.lease_id, 8);

    // Symlink rejection
    #[cfg(unix)]
    {
        let sym_path = tmp.path().join("sym-ledger.json");
        std::os::unix::fs::symlink(&ledger_path, &sym_path).unwrap();
        let sym_ledger = ResourceLedger::new(
            ResourceLedgerConfig {
                ledger_path: sym_path,
                default_os_reserve_mb: 2048,
            },
            Box::new(FakePidChecker::new(6001, &[6001])),
        );
        assert!(matches!(
            sym_ledger.active_leases(),
            Err(ResourceError::SymlinkRejected(_))
        ));
    }

    // Directory-as-ledger-path I/O error
    let dir_as_file = tmp.path().join("dir-ledger");
    std::fs::create_dir_all(&dir_as_file).unwrap();
    let err_ledger = ResourceLedger::new(
        ResourceLedgerConfig {
            ledger_path: dir_as_file,
            default_os_reserve_mb: 2048,
        },
        Box::new(FakePidChecker::new(6001, &[6001])),
    );
    assert!(matches!(
        err_ledger.active_leases(),
        Err(ResourceError::Io { .. })
    ));

    // resolve_ledger_path override + blank override
    assert_eq!(
        resolve_ledger_path(Some(" /tmp/custom-ledger.json ")),
        PathBuf::from("/tmp/custom-ledger.json")
    );
    assert!(resolve_ledger_path(Some("   ")).ends_with("host-resource-ledger-v1.json"));

    // Empty file recovery via active_leases() triggers dirty=true writeback
    let empty_path = tmp.path().join("empty-active.json");
    std::fs::write(&empty_path, b"   \n").unwrap();
    let empty_ledger = ResourceLedger::new(
        ResourceLedgerConfig {
            ledger_path: empty_path.clone(),
            default_os_reserve_mb: 2048,
        },
        Box::new(FakePidChecker::new(6001, &[6001])),
    );
    assert!(empty_ledger.active_leases().unwrap().is_empty());
    assert!(std::fs::read_to_string(&empty_path)
        .unwrap()
        .contains("\"version\": 1"));

    // Parent path is a regular file -> create_dir_all error
    let file_as_parent = tmp.path().join("not-a-dir");
    std::fs::write(&file_as_parent, b"x").unwrap();
    let bad_parent_ledger = ResourceLedger::new(
        ResourceLedgerConfig {
            ledger_path: file_as_parent.join("ledger.json"),
            default_os_reserve_mb: 2048,
        },
        Box::new(FakePidChecker::new(6001, &[6001])),
    );
    assert!(matches!(
        bad_parent_ledger.active_leases(),
        Err(ResourceError::Io { .. })
    ));

    // .part path is a directory -> write_state_atomic error
    let part_dir_ledger_path = tmp.path().join("part-err.json");
    std::fs::create_dir_all(tmp.path().join("part-err.json.part")).unwrap();
    let part_err_ledger = ResourceLedger::new(
        ResourceLedgerConfig {
            ledger_path: part_dir_ledger_path,
            default_os_reserve_mb: 2048,
        },
        Box::new(FakePidChecker::new(6001, &[6001])),
    );
    assert!(matches!(
        part_err_ledger.acquire_lease(6001, 512, 256, None),
        Err(ResourceError::Io { .. })
    ));

    // .lock path is a directory -> lock_file open error
    let lock_dir_ledger_path = tmp.path().join("lock-err.json");
    std::fs::create_dir_all(tmp.path().join("lock-err.json.lock")).unwrap();
    let lock_err_ledger = ResourceLedger::new(
        ResourceLedgerConfig {
            ledger_path: lock_dir_ledger_path,
            default_os_reserve_mb: 2048,
        },
        Box::new(FakePidChecker::new(6001, &[6001])),
    );
    assert!(matches!(
        lock_err_ledger.active_leases(),
        Err(ResourceError::Io { .. })
    ));
}
