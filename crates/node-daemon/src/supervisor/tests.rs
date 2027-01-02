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
        ..MultiGpuPartitionInput::default()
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
        ..MultiGpuPartitionInput::default()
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
        ..MultiGpuPartitionInput::default()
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
        ..MultiGpuPartitionInput::default()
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
    assert!(should_supervise_multi_gpu(&cfg, 2));

    cfg.mode = NodeMode::Client;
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
        ..MultiGpuPartitionInput::default()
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
        .iter()
        .any(|(k, v)| k == "CUDA_DEVICE_ORDER" && v.as_str() == "PCI_BUS_ID"));
    assert!(spec0
        .env
        .iter()
        .any(|(k, v)| k == "CUDA_VISIBLE_DEVICES" && v.as_str() == "0"));
    assert!(spec1
        .env
        .iter()
        .any(|(k, v)| k == "CUDA_VISIBLE_DEVICES" && v.as_str() == "1"));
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
        ..MultiGpuPartitionInput::default()
    })
    .unwrap();
    let cfg = Config {
        mode: NodeMode::SwarmNode,
        cluster_secret: Some(zeroize::Zeroizing::new("super-secret-token".into())),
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
            .iter()
            .any(|(k, v)| { k == "HARMONY_CLUSTER_SECRET" && v.as_str() == "super-secret-token" }),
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
        ..MultiGpuPartitionInput::default()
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
            ..MultiGpuPartitionInput::default()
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
        ..MultiGpuPartitionInput::default()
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

#[test]
fn auto_multi_gpu_partition_does_not_fail_on_default_8_max_slice_layers_when_not_explicit() {
    use super::partitioner::{plan_multi_gpu_slices, MultiGpuPartitionInput};
    use super::process::build_child_command_spec;
    use crate::cli::{Config, NodeMode};
    use std::path::PathBuf;

    let gpus = parse_extended_nvidia_smi(sample_dual_gpus_stdout());
    let cfg = Config {
        mode: NodeMode::SwarmNode,
        max_slice_layers: 8,
        max_slice_layers_explicit: false,
        ..Config::default()
    };
    let max_slice = cfg
        .max_slice_layers_explicit
        .then_some(cfg.max_slice_layers);
    let assignments = plan_multi_gpu_slices(&MultiGpuPartitionInput {
        gpus,
        headroom_mb: 768,
        requested_range: None,
        layer_mem_mb: Some(92),
        max_slice_layers: max_slice,
        inferred_total_layers: Some(28),
        stage0_overhead_mb: 446,
        standalone_or_full_model_fit: true,
        ..Default::default()
    })
    .expect("default max_slice_layers=8 must not block 28-layer 2-GPU partition");

    assert_eq!(assignments.len(), 2);
    let l0 = assignments[0].assigned_layers.expect("gpu 0 layers");
    let l1 = assignments[1].assigned_layers.expect("gpu 1 layers");
    assert_eq!(l0.start, 0);
    assert_eq!(l0.end, l1.start);
    assert_eq!(l1.end, 28);
    assert!(l1.end - l1.start > 8);

    let spec1 = build_child_command_spec(
        &cfg,
        &assignments[1],
        "0.0.0.0:7778".parse().unwrap(),
        PathBuf::from("/tmp/harmony-state").as_path(),
        true,
    );
    let max_slice_idx = spec1
        .args
        .iter()
        .position(|a| a == "--max-slice-layers")
        .expect("--max-slice-layers present");
    let child_cap: u16 = spec1.args[max_slice_idx + 1].parse().unwrap();
    assert!(
        child_cap >= l1.end - l1.start,
        "child --max-slice-layers ({child_cap}) must be >= assigned slice len ({})",
        l1.end - l1.start
    );
}

#[test]
fn build_child_command_spec_forwards_wire_quant_aswt_int8_and_allowed_peers_file() {
    use super::partitioner::{plan_multi_gpu_slices, MultiGpuPartitionInput};
    use super::process::build_child_command_spec;
    use crate::cli::{Config, NodeMode};
    use protocol::{KvQuantMode, LayerRange, WireDType, WireQuantMode};
    use std::path::PathBuf;

    let gpus = parse_extended_nvidia_smi(sample_dual_gpus_stdout());
    let assignments = plan_multi_gpu_slices(&MultiGpuPartitionInput {
        gpus,
        headroom_mb: 768,
        requested_range: Some(LayerRange { start: 0, end: 28 }),
        layer_mem_mb: Some(92),
        max_slice_layers: None,
        inferred_total_layers: Some(28),
        stage0_overhead_mb: 0,
        standalone_or_full_model_fit: true,
        ..Default::default()
    })
    .unwrap();

    let cfg = Config {
        mode: NodeMode::SwarmNode,
        wire_quant_mode: WireQuantMode::Int8,
        wire_quant_explicit: true,
        wire_dtype: WireDType::Int8PerToken,
        wire_dtype_explicit: true,
        kv_quant: KvQuantMode::TurboQuant,
        dns_seed: vec!["_harmony._udp.lan".into()],
        allowed_peers_file: Some(PathBuf::from("/etc/harmony/allowed-peers.txt")),
        max_slice_layers: 10,
        max_slice_layers_explicit: true,
        ..Config::default()
    };

    let spec = build_child_command_spec(
        &cfg,
        &assignments[0],
        "0.0.0.0:7777".parse().unwrap(),
        PathBuf::from("/tmp/harmony-state").as_path(),
        false,
    );

    assert!(spec
        .args
        .windows(2)
        .any(|w| w == ["--wire-quant", "aswt-int8"]));
    assert!(spec.args.windows(2).any(|w| w == ["--wire-dtype", "int8"]));
    assert!(spec
        .args
        .windows(2)
        .any(|w| w == ["--kv-quant", "turboquant"]));
    assert!(spec
        .args
        .windows(2)
        .any(|w| w == ["--dns-seed", "_harmony._udp.lan"]));
    assert!(spec
        .args
        .windows(2)
        .any(|w| w == ["--allowed-peers-file", "/etc/harmony/allowed-peers.txt"]));
}

#[test]
fn qwen_1_5b_28_layers_partitions_across_gtx_1660_6gb_and_gtx_1070_8gb_into_0_12_and_12_28() {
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
            vram_free_mb: 6144, // 6144 - 768 = 5376 MB usable
            compute_cap: 75,
        },
        DiscoveredGpu {
            pci_ordinal: 1,
            nvidia_smi_index: 1,
            pci_bus_id: "00000000:02:00.0".into(),
            uuid: "GPU-1070".into(),
            name: "NVIDIA GeForce GTX 1070".into(),
            vram_total_mb: 8192,
            vram_free_mb: 8192, // 8192 - 768 = 7424 MB usable
            compute_cap: 61,
        },
    ];

    let assignments = plan_multi_gpu_slices(&MultiGpuPartitionInput {
        gpus,
        headroom_mb: 768,
        requested_range: None,
        layer_mem_mb: Some(92),
        max_slice_layers: None,
        inferred_total_layers: Some(28),
        stage0_overhead_mb: 0,
        standalone_or_full_model_fit: true,
        ..Default::default()
    })
    .expect("28-layer Qwen2.5-Coder-1.5B must auto-partition across 2 GPUs");

    assert_eq!(assignments.len(), 2);
    assert_eq!(
        assignments[0].assigned_layers,
        Some(LayerRange { start: 0, end: 12 })
    );
    assert_eq!(
        assignments[1].assigned_layers,
        Some(LayerRange { start: 12, end: 28 })
    );
    assert!(!assignments[0].sequential_stagger);
    assert!(!assignments[1].sequential_stagger);
}

#[test]
fn partitioner_handles_full_model_overflow_fallback_and_vram_errors() {
    use super::partitioner::{plan_multi_gpu_slices, MultiGpuPartitionInput};
    use protocol::LayerRange;

    let gpus = parse_extended_nvidia_smi(sample_dual_gpus_stdout());

    // 1. 80-layer model exceeds 2x GPU VRAM -> falls back to swarm auto-assignment (None, stagger=true).
    let overflow = plan_multi_gpu_slices(&MultiGpuPartitionInput {
        gpus: gpus.clone(),
        headroom_mb: 768,
        requested_range: None,
        layer_mem_mb: Some(256),
        max_slice_layers: None,
        inferred_total_layers: Some(80),
        stage0_overhead_mb: 446,
        standalone_or_full_model_fit: true,
        ..Default::default()
    })
    .expect("overflow in auto mode should fall back to swarm assignment");
    assert_eq!(overflow.len(), 2);
    assert!(overflow.iter().all(|a| a.assigned_layers.is_none()));
    assert!(overflow.iter().all(|a| a.sequential_stagger));

    // 2. Explicit range exceeding VRAM returns actionable error.
    let err = plan_multi_gpu_slices(&MultiGpuPartitionInput {
        gpus: gpus.clone(),
        headroom_mb: 768,
        requested_range: Some(LayerRange { start: 0, end: 80 }),
        layer_mem_mb: Some(256),
        max_slice_layers: None,
        ..MultiGpuPartitionInput::default()
    })
    .expect_err("explicit range exceeding VRAM must error");
    assert!(err
        .to_string()
        .contains("exceeds multi-GPU assignable capacity"));

    // 3. No eligible GPUs after headroom -> empty for auto, error for explicit range.
    let tiny_gpus = vec![DiscoveredGpu {
        vram_free_mb: 500,
        ..gpus[0].clone()
    }];
    assert!(plan_multi_gpu_slices(&MultiGpuPartitionInput {
        gpus: tiny_gpus.clone(),
        headroom_mb: 768,
        ..MultiGpuPartitionInput::default()
    })
    .unwrap()
    .is_empty());
    assert!(plan_multi_gpu_slices(&MultiGpuPartitionInput {
        gpus: tiny_gpus,
        headroom_mb: 768,
        requested_range: Some(LayerRange { start: 0, end: 4 }),
        ..MultiGpuPartitionInput::default()
    })
    .is_err());

    // 4. default_vram_headroom_mb and 1-layer span across 2 GPUs (skips 0-layer GPU cleanly).
    assert!(super::partitioner::default_vram_headroom_mb() >= 512);
    let single_layer = plan_multi_gpu_slices(&MultiGpuPartitionInput {
        gpus,
        headroom_mb: 768,
        requested_range: Some(LayerRange { start: 0, end: 1 }),
        layer_mem_mb: Some(92),
        max_slice_layers: None,
        ..MultiGpuPartitionInput::default()
    })
    .unwrap();
    assert_eq!(single_layer.len(), 1);
    assert_eq!(
        single_layer[0].assigned_layers,
        Some(LayerRange { start: 0, end: 1 })
    );
}

#[tokio::test]
async fn resolve_supervisor_model_geometry_reads_candle_config_json_and_total_layers_fallback() {
    use super::resolve_supervisor_model_geometry;
    use crate::cli::Config;

    let dir = std::env::temp_dir().join(format!("harmony-sup-geom-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let cfg_json = r#"{
        "model_type": "qwen2",
        "vocab_size": 151936,
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "num_hidden_layers": 28,
        "num_attention_heads": 12,
        "num_key_value_heads": 2
    }"#;
    std::fs::write(dir.join("config.json"), cfg_json).unwrap();

    // Directory path
    let cfg_dir = Config {
        candle_model: Some(dir.clone()),
        ..Config::default()
    };
    let geom = resolve_supervisor_model_geometry(&cfg_dir).await;
    assert_eq!(geom.total_layers, Some(28));
    assert!(geom.layer_mem_mb.is_some_and(|m| (90..=110).contains(&m)));
    assert!((440..=460).contains(&geom.stage0_overhead_mb));

    // File path inside model directory
    let model_file = dir.join("model.safetensors");
    std::fs::write(&model_file, b"").unwrap();
    let cfg_file = Config {
        candle_model: Some(model_file),
        ..Config::default()
    };
    let geom_file = resolve_supervisor_model_geometry(&cfg_file).await;
    assert_eq!(geom_file.total_layers, Some(28));

    // Fallback to Config::total_layers when no model path is set
    let cfg_fallback = Config {
        total_layers: Some(32),
        ..Config::default()
    };
    let geom_fb = resolve_supervisor_model_geometry(&cfg_fallback).await;
    assert_eq!(geom_fb.total_layers, Some(32));
    assert_eq!(geom_fb.layer_mem_mb, None);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn resolve_supervisor_model_geometry_reads_gguf_quantized_layer_sizes() {
    use super::resolve_supervisor_model_geometry;
    use crate::cli::Config;
    use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
    use candle_core::{Device, Tensor};
    use std::fs::File;

    let dir = std::env::temp_dir().join(format!(
        "harmony-sup-geom-gguf-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("model-q4.gguf");

    let emb = Tensor::zeros((16, 32), candle_core::DType::F32, &Device::Cpu).unwrap();
    let q_emb = QTensor::quantize(&emb, GgmlDType::Q4_0).unwrap();
    let blk = Tensor::zeros((32, 32), candle_core::DType::F32, &Device::Cpu).unwrap();
    let q_blk = QTensor::quantize(&blk, GgmlDType::Q4_0).unwrap();
    let md = [
        (
            "general.architecture",
            gguf_file::Value::String("llama".into()),
        ),
        ("llama.block_count", gguf_file::Value::U32(4)),
        ("llama.embedding_length", gguf_file::Value::U32(32)),
        ("llama.feed_forward_length", gguf_file::Value::U32(64)),
        ("llama.attention.head_count", gguf_file::Value::U32(2)),
        ("llama.attention.head_count_kv", gguf_file::Value::U32(2)),
    ];
    let md_refs: Vec<(&str, &gguf_file::Value)> = md.iter().map(|(k, v)| (*k, v)).collect();
    gguf_file::write(
        &mut File::create(&gguf_path).unwrap(),
        &md_refs,
        &[
            ("token_embd.weight", &q_emb),
            ("blk.0.attn_q.weight", &q_blk),
        ],
    )
    .unwrap();

    let cfg = Config {
        candle_model: Some(gguf_path),
        ..Config::default()
    };
    let geom = resolve_supervisor_model_geometry(&cfg).await;
    assert_eq!(geom.total_layers, Some(4));
    assert_eq!(geom.layer_mem_mb, Some(1));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn qwen_1_5b_28_layers_with_higher_gpu0_free_ratio_partitions_into_0_13_and_13_28_half_open() {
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
            vram_free_mb: 6144, // 6144 - 512 = 5632 MB (~45.5% of 12362)
            compute_cap: 75,
        },
        DiscoveredGpu {
            pci_ordinal: 1,
            nvidia_smi_index: 1,
            pci_bus_id: "00000000:02:00.0".into(),
            uuid: "GPU-1070".into(),
            name: "NVIDIA GeForce GTX 1070".into(),
            vram_total_mb: 8192,
            vram_free_mb: 7242, // 7242 - 512 = 6730 MB (~54.5% of 12362)
            compute_cap: 61,
        },
    ];

    let assignments = plan_multi_gpu_slices(&MultiGpuPartitionInput {
        gpus,
        headroom_mb: 512,
        requested_range: None,
        layer_mem_mb: Some(92),
        max_slice_layers: None,
        inferred_total_layers: Some(28),
        stage0_overhead_mb: 0,
        standalone_or_full_model_fit: true,
        ..Default::default()
    })
    .expect("28-layer model must auto-partition cleanly");

    assert_eq!(assignments.len(), 2);
    assert_eq!(
        assignments[0].assigned_layers,
        Some(LayerRange { start: 0, end: 13 })
    );
    assert_eq!(
        assignments[1].assigned_layers,
        Some(LayerRange { start: 13, end: 28 })
    );
}

#[test]
fn partitioner_uses_exact_per_layer_weight_bytes_when_provided() {
    use super::partitioner::{plan_multi_gpu_slices_with_footprint, MultiGpuPartitionInput};
    use protocol::LayerRange;

    let gpus = parse_extended_nvidia_smi(sample_dual_gpus_stdout());
    let exact_bytes = vec![64 * 1024 * 1024u64; 28];
    let assignments = plan_multi_gpu_slices_with_footprint(
        &MultiGpuPartitionInput {
            gpus,
            headroom_mb: 512,
            requested_range: Some(LayerRange { start: 0, end: 28 }),
            layer_mem_mb: Some(64),
            max_slice_layers: None,
            inferred_total_layers: Some(28),
            stage0_overhead_mb: 0,
            standalone_or_full_model_fit: true,
            ..Default::default()
        },
        &exact_bytes,
    )
    .unwrap();
    assert_eq!(assignments.len(), 2);
    let r0 = assignments[0].assigned_layers.unwrap();
    let r1 = assignments[1].assigned_layers.unwrap();
    assert_eq!(r0.start, 0);
    assert_eq!(r0.end, r1.start);
    assert_eq!(r1.end, 28);
}

#[test]
fn partitioner_role_aware_pins_hot_trunks_across_n_gpus() {
    use super::gpu_discovery::DiscoveredGpu;
    use super::partitioner::{plan_multi_gpu_slices_with_footprint, MultiGpuPartitionInput};
    use protocol::moe::MoeSplitMode;
    use protocol::LayerRange;

    let make_gpu = |idx: usize, vram_free_mb: u32| DiscoveredGpu {
        pci_ordinal: idx,
        nvidia_smi_index: idx,
        pci_bus_id: format!("0000:{idx:02x}:00.0"),
        uuid: format!("gpu-uuid-{idx}"),
        name: format!("MockGPU-{idx}"),
        vram_total_mb: vram_free_mb + 512,
        vram_free_mb,
        compute_cap: 86,
    };

    for n_gpus in [1usize, 2, 4, 10] {
        let gpus: Vec<DiscoveredGpu> = (0..n_gpus).map(|i| make_gpu(i, 4096)).collect();
        let total_layers = 20u16;
        // Full MoE layers are 2000 MiB each (would NOT fit in N*4096 for N=1,2),
        // while hot trunks are only 64 MiB each (easily fit across all N GPUs!).
        let full_bytes = vec![2000 * 1024 * 1024u64; usize::from(total_layers)];
        let hot_trunk_bytes = vec![64 * 1024 * 1024u64; usize::from(total_layers)];

        let assignments = plan_multi_gpu_slices_with_footprint(
            &MultiGpuPartitionInput {
                gpus: gpus.clone(),
                headroom_mb: 512,
                requested_range: Some(LayerRange {
                    start: 0,
                    end: total_layers,
                }),
                layer_mem_mb: Some(64),
                max_slice_layers: None,
                inferred_total_layers: Some(total_layers),
                stage0_overhead_mb: 0,
                standalone_or_full_model_fit: true,
                moe_split_mode: MoeSplitMode::RoleAware,
                hot_trunk_layer_bytes: hot_trunk_bytes.clone(),
            },
            &full_bytes,
        )
        .unwrap();

        let total_assigned: u16 = assignments
            .iter()
            .filter_map(|a| a.assigned_layers.map(|r| r.layer_count()))
            .sum();
        assert_eq!(total_assigned, total_layers);

        // In Layer mode on N=1, 20*2000 MiB > 3584 MiB -> typed error.
        if n_gpus == 1 {
            assert!(plan_multi_gpu_slices_with_footprint(
                &MultiGpuPartitionInput {
                    gpus,
                    headroom_mb: 512,
                    requested_range: Some(LayerRange {
                        start: 0,
                        end: total_layers,
                    }),
                    layer_mem_mb: Some(2000),
                    max_slice_layers: None,
                    inferred_total_layers: Some(total_layers),
                    stage0_overhead_mb: 0,
                    standalone_or_full_model_fit: true,
                    moe_split_mode: MoeSplitMode::Layer,
                    hot_trunk_layer_bytes: hot_trunk_bytes,
                },
                &full_bytes,
            )
            .is_err());
        }
    }
}

#[test]
fn test_gate_cpu_only_multi_gpu_blocks_fan_out_without_compiled_backend() {
    let gpus = parse_extended_nvidia_smi(sample_dual_gpus_stdout());
    assert!(!super::gate_cpu_only_multi_gpu(&gpus, false));
    assert!(!super::gate_cpu_only_multi_gpu(&[], false));
    assert!(super::gate_cpu_only_multi_gpu(&gpus, true));
}

#[test]
fn test_hybrid_multi_gpu_attaches_serve_http_only_to_gpu0_and_worker_to_gpu1() {
    use super::partitioner::{plan_multi_gpu_slices, MultiGpuPartitionInput};
    use super::process::build_child_command_spec;
    use crate::cli::{Config, NodeMode};
    use protocol::LayerRange;
    use std::path::PathBuf;

    let gpus = parse_extended_nvidia_smi(sample_dual_gpus_stdout());
    let assignments = plan_multi_gpu_slices(&MultiGpuPartitionInput {
        gpus,
        headroom_mb: 768,
        requested_range: Some(LayerRange { start: 0, end: 28 }),
        layer_mem_mb: Some(128),
        max_slice_layers: None,
        ..MultiGpuPartitionInput::default()
    })
    .unwrap();
    let cfg = Config {
        mode: NodeMode::Hybrid,
        serve_http: true,
        http_listen_addr: "127.0.0.1:8787".to_string(),
        ..Config::default()
    };

    let spec0 = build_child_command_spec(
        &cfg,
        &assignments[0],
        "0.0.0.0:7777".parse().unwrap(),
        PathBuf::from("/tmp/harmony-hybrid").as_path(),
        false,
    );
    let spec1 = build_child_command_spec(
        &cfg,
        &assignments[1],
        "0.0.0.0:7778".parse().unwrap(),
        PathBuf::from("/tmp/harmony-hybrid").as_path(),
        true,
    );

    assert!(spec0.args.contains(&"serve".to_string()));
    assert!(spec0.args.contains(&"--http-listen-addr".to_string()));
    assert!(spec0.args.contains(&"127.0.0.1:8787".to_string()));
    assert!(!spec0.args.contains(&"contribute".to_string()));

    assert!(spec1.args.contains(&"contribute".to_string()));
    assert!(!spec1.args.contains(&"serve".to_string()));
    assert!(!spec1.args.contains(&"--http-listen-addr".to_string()));
}
