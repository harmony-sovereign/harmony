use super::gpu_discovery::*;

fn sample_dual_gpus_stdout() -> &'static str {
    // Reversed PCI vs CUDA order:
    // index 0 is GTX 1660 on PCI bus 01:00.0 (sm_75, 6 GB)
    // index 1 is GTX 1070 on PCI bus 02:00.0 (sm_61, 8 GB)
    // Deliberately emitted out of PCI order to verify deterministic PCI Bus ID sorting.
    "1, 00000000:02:00.0, GPU-1070-aaaa, NVIDIA GeForce GTX 1070, 8192, 7900, 6.1\n\
     0, 00000000:01:00.0, GPU-1660-bbbb, NVIDIA GeForce GTX 1660, 6144, 5900, 7.5\n"
}

#[test]
fn test_parse_extended_nvidia_smi_orders_by_pci_bus_id() {
    let gpus = parse_extended_nvidia_smi(sample_dual_gpus_stdout());
    assert_eq!(gpus.len(), 2);

    assert_eq!(gpus[0].pci_ordinal, 0);
    assert_eq!(gpus[0].pci_bus_id, "00000000:01:00.0");
    assert_eq!(gpus[0].name, "NVIDIA GeForce GTX 1660");
    assert_eq!(gpus[0].compute_cap, 75);
    assert_eq!((gpus[0].vram_total_mb, gpus[0].vram_free_mb), (6144, 5900));

    assert_eq!(gpus[1].pci_ordinal, 1);
    assert_eq!(gpus[1].pci_bus_id, "00000000:02:00.0");
    assert_eq!(gpus[1].name, "NVIDIA GeForce GTX 1070");
    assert_eq!(gpus[1].compute_cap, 61);
    assert_eq!((gpus[1].vram_total_mb, gpus[1].vram_free_mb), (8192, 7900));
}

#[test]
fn test_filter_visible_gpus_respects_cuda_visible_devices_index_and_uuid() {
    let gpus = parse_extended_nvidia_smi(sample_dual_gpus_stdout());

    let only_1070 =
        filter_visible_gpus(&gpus, Some("1"), None).expect("filter CUDA_VISIBLE_DEVICES=1");
    assert_eq!(only_1070.len(), 1);
    assert_eq!(only_1070[0].name, "NVIDIA GeForce GTX 1070");

    let reordered =
        filter_visible_gpus(&gpus, Some("1,0"), None).expect("filter CUDA_VISIBLE_DEVICES=1,0");
    assert_eq!(reordered.len(), 2);
    assert_eq!(reordered[0].name, "NVIDIA GeForce GTX 1070");
    assert_eq!(reordered[1].name, "NVIDIA GeForce GTX 1660");

    let by_uuid = filter_visible_gpus(&gpus, Some("GPU-1660"), None)
        .expect("filter CUDA_VISIBLE_DEVICES by UUID prefix");
    assert_eq!(by_uuid.len(), 1);
    assert_eq!(by_uuid[0].name, "NVIDIA GeForce GTX 1660");
}

#[test]
fn test_filter_visible_gpus_respects_cuda_visible_devices_empty_and_minus_one() {
    let gpus = parse_extended_nvidia_smi(sample_dual_gpus_stdout());

    assert!(filter_visible_gpus(&gpus, Some(""), None)
        .expect("empty CUDA_VISIBLE_DEVICES")
        .is_empty());
    assert!(filter_visible_gpus(&gpus, Some("-1"), None)
        .expect("-1 CUDA_VISIBLE_DEVICES")
        .is_empty());
    assert!(filter_visible_gpus(&gpus, Some("NoDevFiles"), None)
        .expect("NoDevFiles CUDA_VISIBLE_DEVICES")
        .is_empty());
}

#[test]
fn test_filter_visible_gpus_respects_explicit_gpu_index_and_errors_on_out_of_range() {
    let gpus = parse_extended_nvidia_smi(sample_dual_gpus_stdout());

    let picked = filter_visible_gpus(&gpus, None, Some(&[1])).expect("explicit --gpu-index 1");
    assert_eq!(picked.len(), 1);
    assert_eq!(picked[0].name, "NVIDIA GeForce GTX 1070");

    let err = filter_visible_gpus(&gpus, None, Some(&[3]))
        .expect_err("out-of-range --gpu-index 3 must fail");
    assert!(
        err.to_string().contains("3"),
        "error should mention invalid index 3: {err}"
    );
}

#[test]
fn test_skips_maxwell_sm52_when_min_cc_is_61_and_keeps_sm61_sm75() {
    let mut gpus = parse_extended_nvidia_smi(sample_dual_gpus_stdout());
    gpus.push(DiscoveredGpu {
        pci_ordinal: 2,
        nvidia_smi_index: 2,
        pci_bus_id: "00000000:03:00.0".into(),
        uuid: "GPU-980-cccc".into(),
        name: "NVIDIA GeForce GTX 980".into(),
        vram_total_mb: 4096,
        vram_free_mb: 3800,
        compute_cap: 52,
    });

    let (supported, skipped) = partition_supported_gpus(gpus, Some(61));
    assert_eq!(supported.len(), 2);
    assert_eq!(supported[0].compute_cap, 75);
    assert_eq!(supported[1].compute_cap, 61);
    assert_eq!(skipped.len(), 1);
    assert_eq!(skipped[0].gpu.compute_cap, 52);
    assert!(skipped[0].reason.contains("HARMONY_CUDA_MIN_CC"));
}

#[test]
fn test_explicit_gpu_index_on_unsupported_cc_returns_actionable_error() {
    let gpus = vec![DiscoveredGpu {
        pci_ordinal: 0,
        nvidia_smi_index: 0,
        pci_bus_id: "00000000:01:00.0".into(),
        uuid: "GPU-980-cccc".into(),
        name: "NVIDIA GeForce GTX 980".into(),
        vram_total_mb: 4096,
        vram_free_mb: 3800,
        compute_cap: 52,
    }];
    let (_supported, skipped) = partition_supported_gpus(gpus, Some(61));
    let err = ensure_explicit_gpus_supported(&skipped, Some(&[0]), Some(61))
        .expect_err("explicit --gpu-index on sm_52 must fail");
    let msg = err.to_string();
    assert!(msg.contains("52") && msg.contains("61"), "got: {msg}");
}

#[test]
fn test_non_cuda_build_min_cc_none_does_not_claim_cuda_workers() {
    let gpus = parse_extended_nvidia_smi(sample_dual_gpus_stdout());
    let (supported, skipped) = partition_supported_gpus(gpus, None);
    assert!(supported.is_empty());
    assert_eq!(skipped.len(), 2);
}

#[test]
fn test_partition_explicit_span_8_to_28_across_6gb_1660_and_8gb_1070_with_wddm_headroom() {
    use super::partitioner::{plan_multi_gpu_slices, MultiGpuPartitionInput};
    use protocol::LayerRange;

    let gpus = vec![
        DiscoveredGpu {
            pci_ordinal: 0,
            nvidia_smi_index: 0,
            pci_bus_id: "00000000:01:00.0".into(),
            uuid: "GPU-1660".into(),
            name: "NVIDIA GeForce GTX 1660".into(),
            vram_total_mb: 6144,
            vram_free_mb: 6144,
            compute_cap: 75,
        },
        DiscoveredGpu {
            pci_ordinal: 1,
            nvidia_smi_index: 1,
            pci_bus_id: "00000000:02:00.0".into(),
            uuid: "GPU-1070".into(),
            name: "NVIDIA GeForce GTX 1070".into(),
            vram_total_mb: 8192,
            vram_free_mb: 8192,
            compute_cap: 61,
        },
    ];

    let assignments = plan_multi_gpu_slices(&MultiGpuPartitionInput {
        gpus,
        headroom_mb: 768,
        requested_range: Some(LayerRange { start: 8, end: 28 }),
        layer_mem_mb: Some(128),
        max_slice_layers: None,
    })
    .expect("8..28 fits");
    assert_eq!(assignments.len(), 2);
    let l0 = assignments[0].assigned_layers.expect("gpu 0 layers");
    let l1 = assignments[1].assigned_layers.expect("gpu 1 layers");
    assert_eq!(l0, LayerRange { start: 8, end: 16 });
    assert_eq!(l1, LayerRange { start: 16, end: 28 });
    assert_eq!(l0.end, l1.start);
    assert!(!assignments[0].sequential_stagger);
}

#[test]
fn test_partition_respects_max_slice_layers_cap() {
    use super::partitioner::{plan_multi_gpu_slices, MultiGpuPartitionInput};
    use protocol::LayerRange;

    let gpus = parse_extended_nvidia_smi(sample_dual_gpus_stdout());
    let assignments = plan_multi_gpu_slices(&MultiGpuPartitionInput {
        gpus,
        headroom_mb: 768,
        requested_range: Some(LayerRange { start: 0, end: 20 }),
        layer_mem_mb: None,
        max_slice_layers: Some(10),
    })
    .expect("0..20 fits with max_slice_layers=10");
    assert_eq!(assignments.len(), 2);
    for a in &assignments {
        let range = a.assigned_layers.expect("assigned layers");
        assert!(
            range.end - range.start <= 10,
            "exceeded max_slice_layers: {range:?}"
        );
    }
    assert_eq!(
        assignments[0].assigned_layers.unwrap().end,
        assignments[1].assigned_layers.unwrap().start
    );
}

#[test]
fn test_partition_drops_gpu_with_insufficient_usable_vram_for_one_layer() {
    use super::partitioner::{plan_multi_gpu_slices, MultiGpuPartitionInput};
    use protocol::LayerRange;

    let mut gpus = parse_extended_nvidia_smi(sample_dual_gpus_stdout());
    gpus[0].vram_free_mb = 800; // 800 - 768 = 32 MB < 128 MB layer_mem_mb
    let assignments = plan_multi_gpu_slices(&MultiGpuPartitionInput {
        gpus,
        headroom_mb: 768,
        requested_range: Some(LayerRange { start: 0, end: 10 }),
        layer_mem_mb: Some(128),
        max_slice_layers: None,
    })
    .expect("0..10 fits on gpu 1");
    assert_eq!(assignments.len(), 1);
    assert_eq!(assignments[0].gpu.pci_ordinal, 1);
    assert_eq!(
        assignments[0].assigned_layers,
        Some(LayerRange { start: 0, end: 10 })
    );
}

#[test]
fn test_partition_auto_layers_computes_per_gpu_vram_pledge_and_sequential_stagger() {
    use super::partitioner::{plan_multi_gpu_slices, MultiGpuPartitionInput};

    let gpus = parse_extended_nvidia_smi(sample_dual_gpus_stdout());
    let assignments = plan_multi_gpu_slices(&MultiGpuPartitionInput {
        gpus,
        headroom_mb: 768,
        requested_range: None,
        layer_mem_mb: None,
        max_slice_layers: None,
    })
    .expect("auto layers always succeeds when >= 1 gpu has usable VRAM");
    assert_eq!(assignments.len(), 2);
    assert!(assignments.iter().all(|a| a.assigned_layers.is_none()));
    assert!(assignments.iter().all(|a| a.sequential_stagger));
    assert!(assignments[0].vram_pledge_gb > 4.5 && assignments[0].vram_pledge_gb < 5.5);
    assert!(assignments[1].vram_pledge_gb > 6.5 && assignments[1].vram_pledge_gb < 7.5);
}

#[test]
fn test_port_allocator_assigns_distinct_ports_for_dual_gpu_workers() {
    use super::port_alloc::allocate_worker_listen_addrs;
    use std::collections::HashSet;
    use std::net::SocketAddr;

    let base: SocketAddr = "127.0.0.1:0".parse().unwrap();
    let addrs = allocate_worker_listen_addrs(base, 2).expect("allocate 2 ports");
    assert_eq!(addrs.len(), 2);
    let ports: HashSet<u16> = addrs.iter().map(SocketAddr::port).collect();
    assert_eq!(ports.len(), 2);
    assert!(ports.iter().all(|&p| p > 0));
}

#[test]
fn test_port_allocator_falls_back_cleanly_when_default_7777_is_occupied() {
    use super::port_alloc::allocate_worker_listen_addrs;
    use std::collections::HashSet;
    use std::net::UdpSocket;

    let occupied = UdpSocket::bind("127.0.0.1:0").expect("bind test socket");
    let occupied_addr = occupied.local_addr().unwrap();

    let addrs = allocate_worker_listen_addrs(occupied_addr, 2)
        .expect("must fall back cleanly without AddrInUse / 10048");
    assert_eq!(addrs.len(), 2);
    assert!(addrs.iter().all(|a| a.port() != occupied_addr.port()));
    let ports: HashSet<u16> = addrs.iter().map(|a| a.port()).collect();
    assert_eq!(ports.len(), 2);
}

#[test]
fn test_should_supervise_triggers_only_on_multi_gpu_contribute_and_never_in_supervisor_child() {
    use super::process::should_supervise_multi_gpu;
    use crate::cli::{Config, NodeMode};

    let mut cfg = Config {
        mode: NodeMode::SwarmNode,
        ..Config::default()
    };
    assert!(should_supervise_multi_gpu(&cfg, 2));
    assert!(!should_supervise_multi_gpu(&cfg, 1));
    assert!(!should_supervise_multi_gpu(&cfg, 0));

    cfg.mode = NodeMode::Hybrid;
    assert!(!should_supervise_multi_gpu(&cfg, 2));

    cfg.mode = NodeMode::SwarmNode;
    cfg.no_multi_gpu = true;
    assert!(!should_supervise_multi_gpu(&cfg, 2));

    cfg.no_multi_gpu = false;
    cfg.supervisor_child = true;
    assert!(!should_supervise_multi_gpu(&cfg, 2));
}

#[test]
fn test_build_child_command_isolates_data_dir_shares_hf_cache_and_sets_pci_bus_id_env() {
    use super::partitioner::{plan_multi_gpu_slices, MultiGpuPartitionInput};
    use super::process::build_child_command_spec;
    use crate::cli::{Config, NodeMode};
    use protocol::LayerRange;
    use std::path::PathBuf;

    let gpus = parse_extended_nvidia_smi(sample_dual_gpus_stdout());
    let assignments = plan_multi_gpu_slices(&MultiGpuPartitionInput {
        gpus,
        headroom_mb: 768,
        requested_range: Some(LayerRange { start: 8, end: 28 }),
        layer_mem_mb: Some(128),
        max_slice_layers: None,
    })
    .expect("8..28 fits");
    let cfg = Config {
        mode: NodeMode::SwarmNode,
        hf_model: Some("Qwen/Qwen2.5-1.5B-Instruct".into()),
        hf_cache_dir: Some(PathBuf::from("/tmp/shared-hf-cache")),
        bootstrap_peers: vec!["peer0@127.0.0.1:7777".into()],
        lan_discovery: true,
        ..Config::default()
    };
    let spec0 = build_child_command_spec(
        &cfg,
        &assignments[0],
        "0.0.0.0:7777".parse().unwrap(),
        PathBuf::from("/tmp/harmony-state").as_path(),
        false,
    );
    let spec1 = build_child_command_spec(
        &cfg,
        &assignments[1],
        "0.0.0.0:7778".parse().unwrap(),
        PathBuf::from("/tmp/harmony-state").as_path(),
        true,
    );

    assert_eq!(spec0.data_dir, PathBuf::from("/tmp/harmony-state/gpu-0"));
    assert_eq!(spec1.data_dir, PathBuf::from("/tmp/harmony-state/gpu-1"));
    assert!(spec0
        .env
        .contains(&("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into())));
    assert!(spec0
        .env
        .contains(&("CUDA_VISIBLE_DEVICES".into(), "0".into())));
    assert!(spec1
        .env
        .contains(&("CUDA_VISIBLE_DEVICES".into(), "1".into())));
    assert!(spec0.args.contains(&"--supervisor-child".into()));
    assert!(spec0.args.contains(&"/tmp/shared-hf-cache".into()));
    assert!(spec1.args.contains(&"--no-lan-discovery".into()));
}

#[tokio::test]
async fn test_supervisor_restarts_crashed_child_with_exponential_backoff_and_caps_crash_loop() {
    use super::process::{
        run_supervised_workers_with_policy, BackoffPolicy, ChildCommandSpec, ChildProcessSpawner,
        ManagedChild,
    };
    use async_trait::async_trait;
    use std::process::ExitStatus;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::sync::watch;

    struct CrashingChild;
    #[async_trait]
    impl ManagedChild for CrashingChild {
        fn id(&self) -> Option<u32> {
            Some(1234)
        }
        async fn wait(&mut self) -> anyhow::Result<ExitStatus> {
            #[cfg(unix)]
            {
                use std::os::unix::process::ExitStatusExt;
                Ok(ExitStatus::from_raw(1 << 8))
            }
            #[cfg(windows)]
            {
                use std::os::windows::process::ExitStatusExt;
                Ok(ExitStatus::from_raw(1))
            }
        }
        async fn kill(&mut self) -> anyhow::Result<()> {
            Ok(())
        }
    }

    struct CountingSpawner {
        spawns: Arc<AtomicUsize>,
    }
    #[async_trait]
    impl ChildProcessSpawner for CountingSpawner {
        async fn spawn(&self, _spec: &ChildCommandSpec) -> anyhow::Result<Box<dyn ManagedChild>> {
            self.spawns.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(CrashingChild))
        }
    }

    let spawns = Arc::new(AtomicUsize::new(0));
    let spawner: Arc<dyn ChildProcessSpawner> = Arc::new(CountingSpawner {
        spawns: spawns.clone(),
    });
    let (_tx, rx) = watch::channel(false);
    let specs = vec![ChildCommandSpec {
        gpu_ordinal: 0,
        gpu_name: "GTX 1660".into(),
        data_dir: "/tmp/gpu-0".into(),
        listen_addr: "127.0.0.1:7777".parse().unwrap(),
        args: vec![],
        env: vec![],
    }];

    let policy = BackoffPolicy {
        initial: std::time::Duration::from_millis(1),
        max: std::time::Duration::from_millis(4),
        healthy_uptime_reset: std::time::Duration::from_secs(60),
        max_consecutive_rapid_crashes: 5,
        graceful_shutdown_wait: std::time::Duration::from_millis(10),
    };
    let res = run_supervised_workers_with_policy(specs, spawner, rx, policy).await;
    assert!(
        res.is_ok(),
        "supervisor should return cleanly after capping crash loop: {res:?}"
    );
    assert_eq!(spawns.load(Ordering::SeqCst), 6);
}

#[tokio::test]
async fn test_supervisor_propagates_shutdown_signal_to_all_children() {
    use super::process::{
        run_supervised_workers, ChildCommandSpec, ChildProcessSpawner, ManagedChild,
    };
    use async_trait::async_trait;
    use std::process::ExitStatus;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::sync::watch;

    struct HangingChild {
        killed: Arc<AtomicUsize>,
        rx: watch::Receiver<bool>,
    }
    #[async_trait]
    impl ManagedChild for HangingChild {
        fn id(&self) -> Option<u32> {
            Some(999)
        }
        async fn wait(&mut self) -> anyhow::Result<ExitStatus> {
            let _ = self.rx.changed().await;
            #[cfg(unix)]
            {
                use std::os::unix::process::ExitStatusExt;
                Ok(ExitStatus::from_raw(0))
            }
            #[cfg(windows)]
            {
                use std::os::windows::process::ExitStatusExt;
                Ok(ExitStatus::from_raw(0))
            }
        }
        async fn kill(&mut self) -> anyhow::Result<()> {
            self.killed.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    struct HangingSpawner {
        killed: Arc<AtomicUsize>,
    }
    #[async_trait]
    impl ChildProcessSpawner for HangingSpawner {
        async fn spawn(&self, _spec: &ChildCommandSpec) -> anyhow::Result<Box<dyn ManagedChild>> {
            let (tx, rx) = watch::channel(false);
            std::mem::forget(tx);
            Ok(Box::new(HangingChild {
                killed: self.killed.clone(),
                rx,
            }))
        }
    }

    let killed = Arc::new(AtomicUsize::new(0));
    let spawner: Arc<dyn ChildProcessSpawner> = Arc::new(HangingSpawner {
        killed: killed.clone(),
    });
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let specs = vec![
        ChildCommandSpec {
            gpu_ordinal: 0,
            gpu_name: "GPU0".into(),
            data_dir: "/tmp/gpu-0".into(),
            listen_addr: "127.0.0.1:7777".parse().unwrap(),
            args: vec![],
            env: vec![],
        },
        ChildCommandSpec {
            gpu_ordinal: 1,
            gpu_name: "GPU1".into(),
            data_dir: "/tmp/gpu-1".into(),
            listen_addr: "127.0.0.1:7778".parse().unwrap(),
            args: vec![],
            env: vec![],
        },
    ];

    let handle =
        tokio::spawn(async move { run_supervised_workers(specs, spawner, shutdown_rx).await });
    tokio::task::yield_now().await;
    let _ = shutdown_tx.send(true);
    let res = handle.await.unwrap();
    assert!(res.is_ok());
    assert_eq!(killed.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn test_supervisor_identity_dir_matches_quic_transport_peer_id() {
    use control_plane::{QuicTransport, RequestHandler, TransportConfig};
    use protocol::{Message, PeerId};
    use std::sync::Arc;

    struct NoopHandler;
    #[async_trait::async_trait]
    impl RequestHandler for NoopHandler {
        async fn handle(&self, _from: &PeerId, request: Message) -> Message {
            request
        }
    }

    let unique = format!(
        "harmony-sup-id-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let root = std::env::temp_dir().join(unique);
    let gpu_dir = root.join("gpu-0");
    let banner_peer_id =
        control_plane::load_or_create_identity_dir(&gpu_dir).expect("load_or_create_identity_dir");

    let transport = QuicTransport::bind(
        "127.0.0.1:0".parse().unwrap(),
        TransportConfig {
            identity_dir: Some(gpu_dir.clone()),
            ..TransportConfig::default()
        },
        Arc::new(NoopHandler),
    )
    .expect("bind QuicTransport");

    assert_eq!(&banner_peer_id, transport.local_peer_id());
    assert!(gpu_dir.join("node-identity.cert.der").is_file());
    assert!(gpu_dir.join("node-identity.key.der").is_file());
    assert!(!gpu_dir.join("node-identity.key").exists());
    transport.shutdown().await;
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn test_build_child_command_passes_cluster_secret_via_env_not_argv() {
    use super::partitioner::{plan_multi_gpu_slices, MultiGpuPartitionInput};
    use super::process::build_child_command_spec;
    use crate::cli::{Config, NodeMode};
    use protocol::LayerRange;
    use std::path::PathBuf;

    let gpus = parse_extended_nvidia_smi(sample_dual_gpus_stdout());
    let assignments = plan_multi_gpu_slices(&MultiGpuPartitionInput {
        gpus,
        headroom_mb: 768,
        requested_range: Some(LayerRange { start: 8, end: 28 }),
        layer_mem_mb: Some(128),
        max_slice_layers: None,
    })
    .unwrap();
    let cfg = Config {
        mode: NodeMode::SwarmNode,
        cluster_secret: Some("super-secret-token".into()),
        ..Config::default()
    };
    let spec = build_child_command_spec(
        &cfg,
        &assignments[0],
        "0.0.0.0:7777".parse().unwrap(),
        PathBuf::from("/tmp/harmony-state").as_path(),
        false,
    );
    assert!(
        !spec
            .args
            .iter()
            .any(|a| a == "--cluster-secret" || a == "super-secret-token"),
        "cluster secret must not appear in child argv: {:?}",
        spec.args
    );
    assert!(
        spec.env
            .contains(&("HARMONY_CLUSTER_SECRET".into(), "super-secret-token".into())),
        "cluster secret must be passed via HARMONY_CLUSTER_SECRET env: {:?}",
        spec.env
    );
}

#[test]
fn test_partition_explicit_span_errors_loudly_when_max_slice_layers_insufficient() {
    use super::partitioner::{plan_multi_gpu_slices, MultiGpuPartitionInput};
    use protocol::LayerRange;

    let gpus = vec![
        DiscoveredGpu {
            pci_ordinal: 0,
            nvidia_smi_index: 0,
            pci_bus_id: "00000000:01:00.0".into(),
            uuid: "GPU-1660".into(),
            name: "NVIDIA GeForce GTX 1660".into(),
            vram_total_mb: 6144,
            vram_free_mb: 4776, // 4776 - 768 = 4008 MB
            compute_cap: 75,
        },
        DiscoveredGpu {
            pci_ordinal: 1,
            nvidia_smi_index: 1,
            pci_bus_id: "00000000:02:00.0".into(),
            uuid: "GPU-1070".into(),
            name: "NVIDIA GeForce GTX 1070".into(),
            vram_total_mb: 8192,
            vram_free_mb: 8067, // 8067 - 768 = 7299 MB
            compute_cap: 61,
        },
    ];

    let err = plan_multi_gpu_slices(&MultiGpuPartitionInput {
        gpus: gpus.clone(),
        headroom_mb: 768,
        requested_range: Some(LayerRange { start: 8, end: 28 }),
        layer_mem_mb: Some(512),
        max_slice_layers: Some(8),
    })
    .expect_err("must reject 8..28 when max_slice_layers=8 only allows 15 layers");
    let msg = err.to_string();
    assert!(
        msg.contains("8..28") && msg.contains("15") && msg.contains("--max-slice-layers"),
        "error should explain span, assignable capacity, and --max-slice-layers hint: {msg}"
    );

    for cap in [13u16, 16u16] {
        let assignments = plan_multi_gpu_slices(&MultiGpuPartitionInput {
            gpus: gpus.clone(),
            headroom_mb: 768,
            requested_range: Some(LayerRange { start: 8, end: 28 }),
            layer_mem_mb: Some(512),
            max_slice_layers: Some(cap),
        })
        .expect("full 8..28 must fit with cap >= 13");
        assert_eq!(assignments.len(), 2);
        let l0 = assignments[0].assigned_layers.unwrap();
        let l1 = assignments[1].assigned_layers.unwrap();
        assert_eq!(l0.start, 8);
        assert_eq!(l0.end, l1.start);
        assert_eq!(l1.end, 28);
    }
}

#[test]
fn test_partition_redistributes_remaining_layers_when_one_gpu_hits_cap() {
    use super::partitioner::{plan_multi_gpu_slices, MultiGpuPartitionInput};
    use protocol::LayerRange;

    let gpus = vec![
        DiscoveredGpu {
            pci_ordinal: 0,
            nvidia_smi_index: 0,
            pci_bus_id: "00000000:01:00.0".into(),
            uuid: "GPU-1660".into(),
            name: "NVIDIA GeForce GTX 1660".into(),
            vram_total_mb: 6144,
            vram_free_mb: 4776, // 4008 MB -> max 7 layers at 512 MB/layer
            compute_cap: 75,
        },
        DiscoveredGpu {
            pci_ordinal: 1,
            nvidia_smi_index: 1,
            pci_bus_id: "00000000:02:00.0".into(),
            uuid: "GPU-1070".into(),
            name: "NVIDIA GeForce GTX 1070".into(),
            vram_total_mb: 8192,
            vram_free_mb: 8067, // 7299 MB -> max 14 layers at 512 MB/layer
            compute_cap: 61,
        },
    ];

    let assignments = plan_multi_gpu_slices(&MultiGpuPartitionInput {
        gpus,
        headroom_mb: 768,
        requested_range: Some(LayerRange { start: 0, end: 19 }),
        layer_mem_mb: Some(512),
        max_slice_layers: Some(12),
    })
    .expect("0..19 should redistribute remaining layers across both GPUs");
    assert_eq!(assignments.len(), 2);
    assert_eq!(
        assignments[0].assigned_layers,
        Some(LayerRange { start: 0, end: 7 })
    );
    assert_eq!(
        assignments[1].assigned_layers,
        Some(LayerRange { start: 7, end: 19 })
    );
}
