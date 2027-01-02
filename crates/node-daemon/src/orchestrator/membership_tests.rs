//! Unit tests for `--layers auto` tail-gap absorption and memory budget enforcement.

use super::*;
use control_plane::{LayerPlan, PeerRegistry};
use protocol::{ExecutionMode, LayerRange};

#[test]
fn test_auto_layers_absorbs_small_tail_for_full_28_layer_coverage_when_budget_fits() {
    // Reproduce a 28-layer model where Node 1 holds [0..18) and Node 2 joins with
    // 8.6 GB (8806 MB) pledged RAM and max_slice_layers = 8.
    let reg = PeerRegistry::new(LayerPlan {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 8,
        vocab_fingerprint: 0,
    });
    let mut cap1 = protocol::PeerCapability {
        peer_id: "node-1".to_string(),
        available_ram_mb: 16_384,
        available_vram_mb: 0,
        compute_score: 8.0,
        rtt_bucket_ms: 1,
        layer_range: LayerRange { start: 0, end: 18 },
        quantization_capable: true,
        uptime_pct: 100.0,
        execution_mode: ExecutionMode::TensorSlice,
        listen_addr: "127.0.0.1:7777".to_string(),
        vocab_fingerprint: 0,
        answers_subqueries: false,
        token_input: true,
        total_layers: Some(28),
        advertised_models: vec!["qwen".to_string()],
        specialization: protocol::ComputeSpecialization::Balanced,
        advertised_adapters: Vec::new(),
        activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
        build_sha: None,
        compiled_backends: Vec::new(),
    };
    reg.register(
        "node-1",
        protocol::PeerRegister {
            capability: cap1.clone(),
            role: protocol::NodeRole::Hybrid,
            load: protocol::LoadMetrics::default(),
            knowledge: None,
            kv_prefix_bloom: Vec::new(),
            kv_block_tokens: 0,
            admission: None,
            allocation_request: protocol::AllocationRequest::Auto,
            hardware: None,
            link_rtt_ms: None,
            wire_quant: None,
        },
    )
    .unwrap();
    let _ = &mut cap1;

    // 8.6 GB = 8806 MB raw RAM (even without TurboQuant multiplier, 8806 / 512 = 17 layers >= 10).
    let pledged_ram_mb: u32 = (8.6 * 1024.0) as u32;

    let claim =
        reg.claim_layers_with_rebalance("node-2", pledged_ram_mb, ExecutionMode::TensorSlice, true);
    assert_eq!(
        claim.range,
        Some(LayerRange { start: 18, end: 28 }),
        "expected Node 2 to absorb trailing 2 layers for 28/28 full coverage"
    );
    assert!(claim.remaining_uncovered.is_empty());
}

#[test]
fn test_auto_layers_does_not_extend_tail_when_memory_budget_exceeded() {
    let reg = PeerRegistry::new(LayerPlan {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 8,
        vocab_fingerprint: 0,
    });
    let cap1 = protocol::PeerCapability {
        peer_id: "node-1".to_string(),
        available_ram_mb: 16_384,
        available_vram_mb: 0,
        compute_score: 8.0,
        rtt_bucket_ms: 1,
        layer_range: LayerRange { start: 0, end: 18 },
        quantization_capable: true,
        uptime_pct: 100.0,
        execution_mode: ExecutionMode::TensorSlice,
        listen_addr: "127.0.0.1:7777".to_string(),
        vocab_fingerprint: 0,
        answers_subqueries: false,
        token_input: true,
        total_layers: Some(28),
        advertised_models: vec!["qwen".to_string()],
        specialization: protocol::ComputeSpecialization::Balanced,
        advertised_adapters: Vec::new(),
        activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
        build_sha: None,
        compiled_backends: Vec::new(),
    };
    reg.register(
        "node-1",
        protocol::PeerRegister {
            capability: cap1,
            role: protocol::NodeRole::Hybrid,
            load: protocol::LoadMetrics::default(),
            knowledge: None,
            kv_prefix_bloom: Vec::new(),
            kv_block_tokens: 0,
            admission: None,
            allocation_request: protocol::AllocationRequest::Auto,
            hardware: None,
            link_rtt_ms: None,
            wire_quant: None,
        },
    )
    .unwrap();

    // Budget only fits 8 layers (8 * 512 = 4096 MB); 10 layers (5120 MB) would exceed budget.
    let tight_budget_mb = 8 * 512;
    let claim = reg.claim_layers_with_rebalance(
        "node-2",
        tight_budget_mb,
        ExecutionMode::TensorSlice,
        true,
    );
    assert_eq!(claim.range, Some(LayerRange { start: 18, end: 26 }));
    assert_eq!(
        claim.remaining_uncovered,
        vec![LayerRange { start: 26, end: 28 }]
    );
}

#[test]
fn effective_auto_layer_budgets_apply_turboquant_capacity_multiplier() {
    let pledge = crate::profiler::ResourcePledge {
        ram_mb: 64,
        vram_mb: 0,
    };
    let (fp16_ram_mb, _) = effective_auto_layer_budgets(&pledge, protocol::KvQuantMode::Fp16);
    let (tq_ram_mb, _) = effective_auto_layer_budgets(&pledge, protocol::KvQuantMode::TurboQuant);

    let reg = PeerRegistry::new(LayerPlan {
        total_layers: 16,
        layer_mem_mb: 32,
        max_slice_layers: 16,
        vocab_fingerprint: 0,
    });

    let fp16 = reg.claim_layers_with_rebalance(
        "fp16-worker",
        fp16_ram_mb,
        ExecutionMode::TensorSlice,
        true,
    );
    assert_eq!(
        fp16.range.expect("fp16 range").layer_count(),
        2,
        "64 MB / 32 MB = 2 layers in FP16"
    );

    let tq = reg.claim_layers_with_rebalance(
        "turbo-worker",
        tq_ram_mb,
        ExecutionMode::TensorSlice,
        true,
    );
    assert!(
        tq.range.expect("turbo range").layer_count() >= 8,
        "TurboQuant should claim >= 8 layers with same 64 MB budget"
    );
}

#[test]
fn reconnect_backoff_doubles_caps_and_distinguishes_auth_rejections() {
    let mut backoff = ReconnectBackoff::new();
    assert_eq!(
        backoff.next_delay_with_jitter_pct(false, 0),
        Duration::from_millis(500)
    );
    assert_eq!(
        backoff.next_delay_with_jitter_pct(false, 0),
        Duration::from_millis(1_000)
    );
    assert_eq!(
        backoff.next_delay_with_jitter_pct(false, 0),
        Duration::from_millis(2_000)
    );
    assert_eq!(
        backoff.next_delay_with_jitter_pct(false, 0),
        Duration::from_millis(4_000)
    );
    assert_eq!(
        backoff.next_delay_with_jitter_pct(false, 0),
        Duration::from_millis(8_000)
    );
    // Transient cap is 15s (with ±20% jitter).
    assert_eq!(
        backoff.next_delay_with_jitter_pct(false, 0),
        Duration::from_millis(15_000)
    );
    let plus20 = backoff.next_delay_with_jitter_pct(false, 20);
    assert_eq!(plus20, Duration::from_millis(18_000));

    // Reset restores 500ms.
    backoff.reset();
    assert_eq!(backoff.attempts(), 0);
    assert_eq!(
        backoff.next_delay_with_jitter_pct(false, -20),
        Duration::from_millis(400)
    );

    // Auth rejections use the slower 60s cap.
    assert!(is_auth_rejection_error(
        "Join rejected: cluster key mismatch"
    ));
    assert!(is_auth_rejection_error("peer is not in the allowlist"));
    assert!(!is_auth_rejection_error("unknown peer, register first"));
    let mut auth_backoff = ReconnectBackoff::new();
    for _ in 0..8 {
        let _ = auth_backoff.next_delay_with_jitter_pct(true, 0);
    }
    assert_eq!(
        auth_backoff.next_delay_with_jitter_pct(true, 0),
        Duration::from_millis(60_000)
    );
}

#[test]
fn check_and_warn_peer_build_shas_emits_mismatch_and_reconnect_change_warnings() {
    let mut seen = HashMap::new();
    let p1 = protocol::PeerCapability {
        peer_id: "peer-worker-123456".to_string(),
        available_ram_mb: 8192,
        available_vram_mb: 0,
        compute_score: 1.0,
        rtt_bucket_ms: 1,
        layer_range: LayerRange { start: 0, end: 14 },
        quantization_capable: true,
        uptime_pct: 100.0,
        execution_mode: ExecutionMode::TensorSlice,
        listen_addr: "192.168.0.179:7777".to_string(),
        vocab_fingerprint: 1,
        answers_subqueries: false,
        token_input: true,
        total_layers: Some(28),
        advertised_models: Vec::new(),
        specialization: protocol::ComputeSpecialization::Balanced,
        advertised_adapters: Vec::new(),
        activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
        build_sha: Some("deadbeef1111".to_string()),
        compiled_backends: vec!["cuda".to_string(), "cpu".to_string()],
    };
    let warnings = check_and_warn_peer_build_shas(
        &mut seen,
        std::slice::from_ref(&p1),
        "gateway-local",
        "cafebabe2222",
    );
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("192.168.0.179"));
    assert!(warnings[0].contains("deadbeef1111"));
    assert!(warnings[0].contains("cafebabe2222"));

    // Same SHA on next tick emits zero duplicate warnings.
    let warnings2 = check_and_warn_peer_build_shas(
        &mut seen,
        std::slice::from_ref(&p1),
        "gateway-local",
        "cafebabe2222",
    );
    assert!(warnings2.is_empty());

    // Changed SHA on reconnect emits a warning.
    let mut p1_updated = p1;
    p1_updated.build_sha = Some("cafebabe2222".to_string());
    let warnings3 =
        check_and_warn_peer_build_shas(&mut seen, &[p1_updated], "gateway-local", "cafebabe2222");
    assert_eq!(warnings3.len(), 1);
    assert!(warnings3[0].contains("changed build_sha"));
}

#[tokio::test]
async fn worker_auto_reregisters_after_gateway_state_wipe_without_duplicates_and_stops_on_cancel() {
    use control_plane::{
        ControlPlaneNetwork, LayerPlan, NetworkConfig, RequestHandler, TransportConfig,
    };
    use protocol::Message;

    struct NoopHandler;
    #[async_trait::async_trait]
    impl RequestHandler for NoopHandler {
        async fn handle(&self, _from: &protocol::PeerId, _msg: Message) -> Message {
            Message::Ack(protocol::Ack)
        }
    }

    let gw_cfg = NetworkConfig {
        listen_addr: "127.0.0.1:0".parse().unwrap(),
        plan: LayerPlan {
            total_layers: 16,
            layer_mem_mb: 16,
            max_slice_layers: 16,
            vocab_fingerprint: 1,
        },
        lan_discovery: false,
        dns_seeds: Vec::new(),
        transport: TransportConfig {
            connect_timeout: Duration::from_secs(2),
            request_timeout: Duration::from_secs(2),
            ..TransportConfig::default()
        },
        ..NetworkConfig::default()
    };
    let gw = ControlPlaneNetwork::start(gw_cfg, Arc::new(NoopHandler))
        .await
        .unwrap();
    let gw_addr = gw.local_addr().unwrap();
    let gw_spec = format!("{}@{gw_addr}", gw.local_peer_id());

    let worker_cfg = NetworkConfig {
        listen_addr: "127.0.0.1:0".parse().unwrap(),
        plan: LayerPlan {
            total_layers: 16,
            layer_mem_mb: 16,
            max_slice_layers: 16,
            vocab_fingerprint: 1,
        },
        lan_discovery: false,
        dns_seeds: Vec::new(),
        transport: TransportConfig {
            connect_timeout: Duration::from_secs(2),
            request_timeout: Duration::from_secs(2),
            ..TransportConfig::default()
        },
        ..NetworkConfig::default()
    };
    let worker = ControlPlaneNetwork::start(worker_cfg, Arc::new(NoopHandler))
        .await
        .unwrap();
    worker.connect_bootstrap(&gw_spec).await.unwrap();
    let worker_cap = protocol::PeerCapability {
        peer_id: worker.local_peer_id().clone(),
        available_ram_mb: 4096,
        available_vram_mb: 0,
        compute_score: 1.0,
        rtt_bucket_ms: 1,
        layer_range: LayerRange { start: 0, end: 16 },
        quantization_capable: true,
        uptime_pct: 100.0,
        execution_mode: ExecutionMode::TensorSlice,
        listen_addr: String::new(),
        vocab_fingerprint: 1,
        answers_subqueries: false,
        token_input: true,
        total_layers: Some(16),
        advertised_models: vec!["test-model".to_string()],
        specialization: protocol::ComputeSpecialization::Balanced,
        advertised_adapters: Vec::new(),
        activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
        build_sha: Some("abc123def456".to_string()),
        compiled_backends: vec!["cpu".to_string()],
    };
    worker.set_local_capability(worker_cap);
    assert_eq!(worker.register_with_bootstrap().await.unwrap(), 1);
    assert_eq!(gw.registry().registered().len(), 1);

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let range = Arc::new(std::sync::RwLock::new(Some(LayerRange {
        start: 0,
        end: 16,
    })));
    let sup = spawn_membership_supervisor(
        worker.clone(),
        false,
        vec![gw_spec.clone()],
        Vec::new(),
        range,
        false,
        false,
        Duration::from_millis(500),
        None,
        shutdown_rx,
    );

    // Simulate gateway restart / state wipe: remove worker from gateway registry & disconnect.
    gw.registry().remove(worker.local_peer_id());
    gw.transport().disconnect(worker.local_peer_id());
    assert_eq!(gw.registry().registered().len(), 0);

    // Wait for supervisor to detect disconnect and re-register cleanly.
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if gw.registry().contains(worker.local_peer_id()) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(
        gw.registry().contains(worker.local_peer_id()),
        "worker must auto-re-register after gateway state wipe"
    );
    // Idempotent: no duplicate peer entries.
    assert_eq!(gw.registry().registered().len(), 1);

    // Explicit cancellation stops the retry loop promptly.
    let _ = shutdown_tx.send(true);
    tokio::time::timeout(Duration::from_secs(2), sup)
        .await
        .expect("supervisor must stop promptly on cancellation")
        .expect("supervisor task clean exit");

    worker.shutdown().await;
    gw.shutdown().await;
}

#[test]
fn serve_coordinator_with_empty_bootstrap_peers_skips_worker_reregistration() {
    assert!(!should_run_worker_reregister(
        true,
        &[],
        &["harmony-headless.default.svc.cluster.local:7777".to_string()],
    ));
    assert!(should_run_worker_reregister(
        false,
        &[],
        &["harmony-headless.default.svc.cluster.local:7777".to_string()],
    ));
    assert!(should_run_worker_reregister(
        true,
        &["peer@192.168.0.10:7777".to_string()],
        &[],
    ));
    assert!(!should_run_worker_reregister(false, &[], &[]));
}

#[test]
fn format_advertised_quic_addr_resolves_unspecified_to_lan_ip() {
    let lan: std::net::IpAddr = "192.168.0.10".parse().unwrap();
    assert_eq!(
        super::super::runner::format_advertised_quic_addr(
            "0.0.0.0:7777".parse().unwrap(),
            None,
            lan
        ),
        "192.168.0.10:7777"
    );
    assert_eq!(
        super::super::runner::format_advertised_quic_addr(
            "0.0.0.0:7777".parse().unwrap(),
            Some("10.0.0.5:7777"),
            lan
        ),
        "10.0.0.5:7777"
    );
    assert_eq!(
        super::super::runner::format_advertised_quic_addr(
            "127.0.0.1:7777".parse().unwrap(),
            None,
            lan
        ),
        "127.0.0.1:7777"
    );
}

#[tokio::test]
async fn dns_seed_only_worker_resolves_dns_seed_and_reregisters_without_no_bootstrap_peers_error() {
    use control_plane::{
        ControlPlaneNetwork, LayerPlan, NetworkConfig, RequestHandler, TransportConfig,
    };
    use protocol::Message;

    struct NoopHandler;
    #[async_trait::async_trait]
    impl RequestHandler for NoopHandler {
        async fn handle(&self, _from: &protocol::PeerId, _msg: Message) -> Message {
            Message::Ack(protocol::Ack)
        }
    }

    let gw_cfg = NetworkConfig {
        listen_addr: "127.0.0.1:0".parse().unwrap(),
        plan: LayerPlan {
            total_layers: 16,
            layer_mem_mb: 16,
            max_slice_layers: 16,
            vocab_fingerprint: 1,
        },
        lan_discovery: false,
        dns_seeds: Vec::new(),
        transport: TransportConfig {
            connect_timeout: Duration::from_secs(2),
            request_timeout: Duration::from_secs(2),
            ..TransportConfig::default()
        },
        ..NetworkConfig::default()
    };
    let gw = ControlPlaneNetwork::start(gw_cfg, Arc::new(NoopHandler))
        .await
        .unwrap();
    let gw_addr = gw.local_addr().unwrap();
    let dns_seed = gw_addr.to_string();

    let worker_cfg = NetworkConfig {
        listen_addr: "127.0.0.1:0".parse().unwrap(),
        plan: LayerPlan {
            total_layers: 16,
            layer_mem_mb: 16,
            max_slice_layers: 16,
            vocab_fingerprint: 1,
        },
        lan_discovery: false,
        dns_seeds: vec![dns_seed.clone()],
        transport: TransportConfig {
            connect_timeout: Duration::from_secs(2),
            request_timeout: Duration::from_secs(2),
            ..TransportConfig::default()
        },
        ..NetworkConfig::default()
    };
    let worker = ControlPlaneNetwork::start(worker_cfg, Arc::new(NoopHandler))
        .await
        .unwrap();
    worker.set_local_capability(protocol::PeerCapability {
        peer_id: worker.local_peer_id().clone(),
        available_ram_mb: 4096,
        available_vram_mb: 0,
        compute_score: 1.0,
        rtt_bucket_ms: 1,
        layer_range: LayerRange { start: 0, end: 16 },
        quantization_capable: true,
        uptime_pct: 100.0,
        execution_mode: ExecutionMode::TensorSlice,
        listen_addr: String::new(),
        vocab_fingerprint: 1,
        answers_subqueries: false,
        token_input: true,
        total_layers: Some(16),
        advertised_models: vec!["test-model".to_string()],
        specialization: protocol::ComputeSpecialization::Balanced,
        advertised_adapters: Vec::new(),
        activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
        build_sha: Some("abc123def456".to_string()),
        compiled_backends: vec!["cpu".to_string()],
    });
    assert!(worker.bootstrap_peers().is_empty());

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let range = Arc::new(std::sync::RwLock::new(Some(LayerRange {
        start: 0,
        end: 16,
    })));
    let sup = spawn_membership_supervisor(
        worker.clone(),
        false,
        Vec::new(),
        vec![dns_seed],
        range,
        false,
        false,
        Duration::from_millis(500),
        None,
        shutdown_rx,
    );

    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if gw.registry().contains(worker.local_peer_id()) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(
        gw.registry().contains(worker.local_peer_id()),
        "dns-seed-only worker must resolve --dns-seed and register with gateway"
    );

    let _ = shutdown_tx.send(true);
    tokio::time::timeout(Duration::from_secs(2), sup)
        .await
        .expect("supervisor must stop promptly")
        .expect("supervisor clean exit");

    worker.shutdown().await;
    gw.shutdown().await;
}

#[test]
fn test_accept_assignment_epoch_fencing_and_boot_id_reset() {
    let mut boot_id = None;
    let mut epoch = 0u64;

    assert!(accept_assignment_epoch(
        &mut boot_id,
        &mut epoch,
        "boot-a",
        1
    ));
    assert_eq!(epoch, 1);
    assert!(accept_assignment_epoch(
        &mut boot_id,
        &mut epoch,
        "boot-a",
        2
    ));
    assert_eq!(epoch, 2);
    assert!(!accept_assignment_epoch(
        &mut boot_id,
        &mut epoch,
        "boot-a",
        1
    ));
    assert_eq!(epoch, 2);
    assert!(accept_assignment_epoch(
        &mut boot_id,
        &mut epoch,
        "boot-a",
        2
    ));
    assert!(accept_assignment_epoch(
        &mut boot_id,
        &mut epoch,
        "boot-b",
        1
    ));
    assert_eq!(boot_id.as_deref(), Some("boot-b"));
    assert_eq!(epoch, 1);
}

#[test]
fn evaluate_manual_assignment_response_fails_closed_on_conflict_and_respects_standby() {
    use protocol::{
        AllocationObjective, AssignmentMode, ClusterAssignmentResponse, LayerOverlap,
        PeerLayerAssignment, PlannerState, SpilloverPolicy, StandbyReason,
    };

    let base_resp = |state: PlannerState,
                     overlaps: Vec<LayerOverlap>,
                     overlap_count: u16,
                     assign: Option<PeerLayerAssignment>,
                     reason: &str| ClusterAssignmentResponse {
        gateway_boot_id: "boot-1".into(),
        plan_epoch: 1,
        planner_state: state,
        total_layers: 48,
        model_hash: "qwen3".into(),
        assignment: assign,
        reason: reason.into(),
        retry_after_ms: 0,
        layer_overlaps: overlaps,
        overlapping_layer_count: overlap_count,
        objective: AllocationObjective::Latency,
        wire_quant: None,
        expected_shard_roots: Vec::new(),
    };

    // 1. Conflict with 28 overlapping layers fails closed when allow_layer_overlap = false.
    let conflict_resp = base_resp(
        PlannerState::Conflict,
        vec![LayerOverlap {
            start: 0,
            end: 28,
            peers: vec!["9b9b336f".into(), "7e2501be".into()],
            host_ips: vec!["192.168.1.10".into(), "192.168.1.11".into()],
        }],
        28,
        Some(PeerLayerAssignment {
            peer_id: "7e2501be".into(),
            mode: AssignmentMode::Manual,
            range: Some(LayerRange { start: 0, end: 28 }),
            recommended_spillover: SpilloverPolicy::GpuPreferred,
            recommended_ram_offload_mb: 0,
            standby_reason: None,
            standby_reason_code: None,
        }),
        "overlap conflict",
    );
    assert!(evaluate_manual_assignment_response(&conflict_resp, 0, 28, false).is_err());
    // With allow_layer_overlap = true, warns and proceeds.
    assert!(evaluate_manual_assignment_response(&conflict_resp, 0, 28, true).unwrap());

    // 2. Standby assignment returns Ok(false) (skip load).
    let standby_resp = base_resp(
        PlannerState::Converged,
        Vec::new(),
        0,
        Some(PeerLayerAssignment {
            peer_id: "7e2501be".into(),
            mode: AssignmentMode::Standby,
            range: None,
            recommended_spillover: SpilloverPolicy::GpuPreferred,
            recommended_ram_offload_mb: 0,
            standby_reason: Some("overlap_conflict".into()),
            standby_reason_code: Some(StandbyReason::OverlapConflict),
        }),
        "standby",
    );
    assert!(!evaluate_manual_assignment_response(&standby_resp, 0, 28, false).unwrap());

    // 3. Explicit rejection (assignment = None, non-empty reason) fails closed.
    let rejected_resp = base_resp(
        PlannerState::Converged,
        Vec::new(),
        0,
        None,
        "out of bounds",
    );
    assert!(evaluate_manual_assignment_response(&rejected_resp, 0, 28, false).is_err());

    // 4. Clean Manual assignment proceeds.
    let ok_resp = base_resp(
        PlannerState::Converged,
        Vec::new(),
        0,
        Some(PeerLayerAssignment {
            peer_id: "9b9b336f".into(),
            mode: AssignmentMode::Manual,
            range: Some(LayerRange { start: 0, end: 28 }),
            recommended_spillover: SpilloverPolicy::GpuPreferred,
            recommended_ram_offload_mb: 0,
            standby_reason: None,
            standby_reason_code: None,
        }),
        "converged",
    );
    assert!(evaluate_manual_assignment_response(&ok_resp, 0, 28, false).unwrap());

    // 5. Version-skewed coordinator reporting an overlap count without span detail
    //    must fail closed: the scoped sum cannot be trusted when there is nothing to sum.
    let count_only_resp = base_resp(
        PlannerState::Conflict,
        Vec::new(),
        28,
        Some(PeerLayerAssignment {
            peer_id: "9b9b336f".into(),
            mode: AssignmentMode::Manual,
            range: Some(LayerRange { start: 0, end: 28 }),
            recommended_spillover: SpilloverPolicy::GpuPreferred,
            recommended_ram_offload_mb: 0,
            standby_reason: None,
            standby_reason_code: None,
        }),
        "overlap conflict",
    );
    let err = evaluate_manual_assignment_response(&count_only_resp, 0, 28, false)
        .expect_err("an unverifiable overlap report must fail closed");
    assert!(err.to_string().contains("overlapping_layers=28"), "{err}");
    // An explicit `--allow-layer-overlap` opt-in still proceeds (and warns).
    assert!(evaluate_manual_assignment_response(&count_only_resp, 0, 28, true).unwrap());

    // 6. A reported overlap that does not touch this worker's claim is not a conflict.
    let elsewhere_resp = base_resp(
        PlannerState::Converged,
        vec![LayerOverlap {
            start: 0,
            end: 8,
            peers: vec!["a".into(), "b".into()],
            host_ips: vec!["10.0.0.1".into(), "10.0.0.2".into()],
        }],
        8,
        Some(PeerLayerAssignment {
            peer_id: "9b9b336f".into(),
            mode: AssignmentMode::Manual,
            range: Some(LayerRange { start: 28, end: 48 }),
            recommended_spillover: SpilloverPolicy::GpuPreferred,
            recommended_ram_offload_mb: 0,
            standby_reason: None,
            standby_reason_code: None,
        }),
        "converged",
    );
    assert!(evaluate_manual_assignment_response(&elsewhere_resp, 28, 48, false).unwrap());
}

#[test]
fn sample_memory_metrics_reports_process_rss_and_host_used_ram() {
    let mut sys = sysinfo::System::new();
    let pid = sysinfo::get_current_pid().ok();
    let (_cpu, rss_mb, commit_mb, host_used_mb) = sample_memory_metrics(&mut sys, pid);
    assert!(rss_mb > 0, "expected non-zero current process RSS");
    // Commit charge is only reported on Windows today; other platforms sample 0.
    #[cfg(windows)]
    assert!(commit_mb >= rss_mb, "expected commit >= rss");
    #[cfg(not(windows))]
    assert_eq!(
        commit_mb, 0,
        "non-Windows commit bytes are not reported yet"
    );
    assert!(host_used_mb > 0, "expected non-zero host used RAM");

    // Passing None pid returns 0 for process fields without panicking.
    let (_cpu2, rss_none, commit_none, _host2) = sample_memory_metrics(&mut sys, None);
    assert_eq!(rss_none, 0);
    assert_eq!(commit_none, 0);
}

#[test]
fn auto_poll_response_handles_resize_standby_and_promotion_across_epochs() {
    use protocol::{
        AllocationObjective, AssignmentMode, ClusterAssignmentResponse, PeerLayerAssignment,
        PlannerState, SpilloverPolicy, StandbyReason,
    };

    let mut boot_id = Some("boot-1".to_string());
    let mut last_epoch = 1u64;
    let mut current_range = Some(LayerRange { start: 0, end: 48 });

    let make_resp = |epoch: u64,
                     mode: AssignmentMode,
                     range: Option<LayerRange>,
                     reason_code: Option<StandbyReason>| {
        ClusterAssignmentResponse {
            gateway_boot_id: "boot-1".into(),
            plan_epoch: epoch,
            planner_state: PlannerState::Converged,
            total_layers: 48,
            model_hash: "qwen3-30b".into(),
            assignment: Some(PeerLayerAssignment {
                peer_id: "7e2501be".into(),
                mode,
                range,
                recommended_spillover: SpilloverPolicy::GpuPreferred,
                recommended_ram_offload_mb: 0,
                standby_reason: reason_code.map(|_| "all layers covered".to_string()),
                standby_reason_code: reason_code,
            }),
            reason: "converged".into(),
            retry_after_ms: 0,
            layer_overlaps: Vec::new(),
            overlapping_layer_count: 0,
            objective: AllocationObjective::Latency,
            wire_quant: None,
            expected_shard_roots: Vec::new(),
        }
    };

    // Stale epoch=1 with same range -> no-op.
    assert_eq!(
        evaluate_auto_poll_response(
            &mut boot_id,
            &mut last_epoch,
            current_range,
            &make_resp(
                1,
                AssignmentMode::Auto,
                Some(LayerRange { start: 0, end: 48 }),
                None
            ),
        ),
        None
    );

    // epoch=2: resized from [0..48) to [28..48).
    let update2 = evaluate_auto_poll_response(
        &mut boot_id,
        &mut last_epoch,
        current_range,
        &make_resp(
            2,
            AssignmentMode::Auto,
            Some(LayerRange { start: 28, end: 48 }),
            None,
        ),
    );
    assert_eq!(
        update2,
        Some(AutoPlanUpdate::Assign(LayerRange { start: 28, end: 48 }))
    );
    current_range = Some(LayerRange { start: 28, end: 48 });

    // epoch=3: demoted to Standby(AllLayersCovered).
    let update3 = evaluate_auto_poll_response(
        &mut boot_id,
        &mut last_epoch,
        current_range,
        &make_resp(
            3,
            AssignmentMode::Standby,
            None,
            Some(StandbyReason::AllLayersCovered),
        ),
    );
    assert_eq!(
        update3,
        Some(AutoPlanUpdate::Standby {
            reason_code: Some(StandbyReason::AllLayersCovered),
            reason: Some("all layers covered".to_string()),
        })
    );
    current_range = None;

    // epoch=4: still Standby while already Standby -> no-op (no error/update loop).
    assert_eq!(
        evaluate_auto_poll_response(
            &mut boot_id,
            &mut last_epoch,
            current_range,
            &make_resp(
                4,
                AssignmentMode::Standby,
                None,
                Some(StandbyReason::AllLayersCovered),
            ),
        ),
        None
    );

    // epoch=5: promoted back from Standby to [28..48).
    let update5 = evaluate_auto_poll_response(
        &mut boot_id,
        &mut last_epoch,
        current_range,
        &make_resp(
            5,
            AssignmentMode::Auto,
            Some(LayerRange { start: 28, end: 48 }),
            None,
        ),
    );
    assert_eq!(
        update5,
        Some(AutoPlanUpdate::Assign(LayerRange { start: 28, end: 48 }))
    );
}

#[test]
fn compute_join_model_hash_anchors_p2p_weights_on_the_architecture_digest() {
    let root = std::env::temp_dir().join(format!("harmony_p2p_hash_{}", std::process::id()));
    let dir_full = root.join("qwen-full");
    let dir_dest = root.join("qwen-p2p-dest");
    for dir in [&dir_full, &dir_dest] {
        let _ = std::fs::create_dir_all(dir);
    }
    let config = r#"{"num_hidden_layers":28}"#;
    let index =
        r#"{"weight_map":{"model.embed_tokens.weight":"model-00001-of-00002.safetensors"}}"#;
    for dir in [&dir_full, &dir_dest] {
        std::fs::write(dir.join("config.json"), config).unwrap();
        std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
    }
    // Only the complete node holds shards; the `--candle-model` name also differs, which
    // is exactly the live split shape (one donor directory per node).
    std::fs::write(
        dir_full.join("model-00001-of-00002.safetensors"),
        b"shard-1",
    )
    .unwrap();

    let full_cfg = crate::cli::Config {
        candle_model: Some(dir_full.clone()),
        ..Default::default()
    };
    let p2p_cfg = crate::cli::Config {
        candle_model: Some(dir_dest.clone()),
        p2p_weights: true,
        ..Default::default()
    };

    let full_hash = super::compute_join_model_hash(&full_cfg).unwrap();
    let p2p_hash = super::compute_join_model_hash(&p2p_cfg).unwrap();

    // `--p2p-weights` must not drop the identity to `None` (which let the coordinator
    // advertise `"swarm-auto"` and stopped authenticating local models).
    assert!(
        p2p_hash.starts_with("local:p2p:"),
        "p2p joiners must publish an anchored identity, got '{p2p_hash}'"
    );
    let full_anchor = full_hash
        .split(':')
        .nth(2)
        .expect("local:<name>:<anchor>:<inventory>");
    assert_eq!(
        p2p_hash,
        format!("local:p2p:{full_anchor}"),
        "the p2p anchor must be the architecture digest of the complete local identity"
    );

    // Streaming a shard into the p2p destination must not change its identity.
    std::fs::write(
        dir_dest.join("model-00001-of-00002.safetensors"),
        b"shard-1",
    )
    .unwrap();
    assert_eq!(
        super::compute_join_model_hash(&p2p_cfg).unwrap(),
        p2p_hash,
        "a p2p identity must survive shard streaming"
    );

    // A different architecture (different config.json) must yield a different anchor.
    std::fs::write(dir_dest.join("config.json"), r#"{"num_hidden_layers":32}"#).unwrap();
    assert_ne!(super::compute_join_model_hash(&p2p_cfg).unwrap(), p2p_hash);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn compute_join_model_hash_includes_hf_revision_and_local_weight_manifest_digest() {
    let mut hf_cfg = crate::cli::Config {
        hf_model: Some("Qwen/Qwen2.5-1.5B-Instruct".into()),
        hf_revision: Some("0123456789abcdef0123456789abcdef01234567".into()),
        ..Default::default()
    };
    let pinned = super::compute_join_model_hash(&hf_cfg).unwrap();
    assert_eq!(
        pinned,
        "Qwen/Qwen2.5-1.5B-Instruct@0123456789abcdef0123456789abcdef01234567"
    );

    hf_cfg.hf_revision = Some("fedcba9876543210fedcba9876543210fedcba98".into());
    let other_rev = super::compute_join_model_hash(&hf_cfg).unwrap();
    assert_ne!(pinned, other_rev);

    let dir = std::env::temp_dir().join(format!("harmony_hash_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    std::fs::write(dir.join("config.json"), r#"{"num_hidden_layers":28}"#).unwrap();
    std::fs::write(dir.join("model.safetensors"), b"weights-v1").unwrap();

    let local_cfg = crate::cli::Config {
        candle_model: Some(dir.clone()),
        ..Default::default()
    };
    let h1 = super::compute_join_model_hash(&local_cfg).unwrap();
    assert!(h1.starts_with("local:"));

    std::fs::write(dir.join("model.safetensors"), b"weights-v2-longer").unwrap();
    let h2 = super::compute_join_model_hash(&local_cfg).unwrap();
    assert_ne!(h1, h2);

    let _ = std::fs::remove_dir_all(&dir);
}
