//! Unit tests for [`EntropyAwareReplicaPlanner`] and [`select_expert_route`] (`M7.4`).

use crate::link_quality::{LinkHealthSample, LinkHysteresisConfig, LinkQualityEstimator};
use crate::moe_placement::{
    select_expert_route, EntropyAwareReplicaPlanner, ExpertPlacementError, ExpertPlacementPolicy,
    ExpertRouteTarget, LayerActivationSummary, MAX_EXPERT_REPLICA_SLOTS,
};
use crate::placement::{DeviceProfile, DeviceTier};
use protocol::moe::MoeLayerGeometry;

fn moe_geom(layer_idx: u16, num_experts: u16, single_expert_bytes: u64) -> MoeLayerGeometry {
    MoeLayerGeometry {
        layer_idx,
        num_experts,
        top_k: 2.min(num_experts),
        num_shared_experts: 1,
        expert_intermediate_size: 1024,
        hot_trunk_bytes: 16 * 1024 * 1024,
        router_gate_bytes: 1024 * 1024,
        shared_expert_bytes: 8 * 1024 * 1024,
        routed_experts_total_bytes: single_expert_bytes * (num_experts as u64),
        single_expert_bytes,
        packed_3d_experts: false,
    }
}

fn gpu_node(peer_id: &str, vram_mb: u64, bw_gbps: f64) -> DeviceProfile {
    DeviceProfile {
        peer_id: peer_id.to_string(),
        host_id: format!("host-{peer_id}"),
        tier: DeviceTier::GpuVram,
        free_vram_bytes: vram_mb * 1024 * 1024,
        memory_bw_gbps: bw_gbps,
        compute_tflops: 20.0,
        link_rtt_ms: 0.5,
        link_jitter_ms: 0.1,
        authenticated: true,
        healthy: true,
        ..DeviceProfile::default()
    }
}

#[test]
fn dense_model_bypass_returns_empty_plan() {
    let dense = MoeLayerGeometry {
        layer_idx: 0,
        num_experts: 0,
        top_k: 0,
        hot_trunk_bytes: 1024,
        ..MoeLayerGeometry::default()
    };
    let planner = EntropyAwareReplicaPlanner;
    let plan = planner
        .plan_layer(&[], None, &dense, None, &ExpertPlacementPolicy::default())
        .expect("dense bypass should succeed even with empty cluster");
    assert!(plan.expert_assignments.is_empty());
    assert!(plan.node_budgets.is_empty());
    assert_eq!(plan.total_replicas, 0);
}

#[test]
fn rejects_invalid_policies_empty_cluster_and_bad_metrics() {
    let geom = moe_geom(0, 4, 1024 * 1024);
    let planner = EntropyAwareReplicaPlanner;
    let devs = vec![gpu_node("p0", 64, 300.0)];

    for bad_rep in [0, MAX_EXPERT_REPLICA_SLOTS + 1] {
        let pol = ExpertPlacementPolicy {
            max_replicas: bad_rep,
            ..Default::default()
        };
        assert!(matches!(
            planner.plan_layer(&devs, None, &geom, None, &pol),
            Err(ExpertPlacementError::InvalidMaxReplicas { .. })
        ));
    }
    let bad_pol = ExpertPlacementPolicy {
        entropy_replication_threshold: f64::NAN,
        ..Default::default()
    };
    assert!(matches!(
        planner.plan_layer(&devs, None, &geom, None, &bad_pol),
        Err(ExpertPlacementError::InvalidPolicy(_))
    ));
    let bad_wifi = ExpertPlacementPolicy {
        wifi_rtt_penalty_threshold_ms: -1.0,
        ..Default::default()
    };
    assert!(matches!(
        planner.plan_layer(&devs, None, &geom, None, &bad_wifi),
        Err(ExpertPlacementError::InvalidPolicy(_))
    ));

    // Empty or unauthenticated/unhealthy-only cluster -> EmptyCluster
    let mut unauth = gpu_node("bad1", 64, 100.0);
    unauth.authenticated = false;
    let mut unavail = gpu_node("bad2", 64, 100.0);
    unavail.healthy = false;
    assert!(matches!(
        planner.plan_layer(&[unauth, unavail], None, &geom, None, &Default::default()),
        Err(ExpertPlacementError::EmptyCluster)
    ));

    // Bad activation summary
    let bad_act = LayerActivationSummary {
        layer_idx: 0,
        normalized_entropy: f64::INFINITY,
        expert_scores: vec![1.0; 4],
    };
    assert!(matches!(
        planner.plan_layer(&devs, None, &geom, Some(&bad_act), &Default::default()),
        Err(ExpertPlacementError::InvalidActivationSummary { .. })
    ));
    let wrong_len = LayerActivationSummary {
        layer_idx: 0,
        normalized_entropy: 0.5,
        expert_scores: vec![1.0; 2],
    };
    assert!(matches!(
        planner.plan_layer(&devs, None, &geom, Some(&wrong_len), &Default::default()),
        Err(ExpertPlacementError::InvalidActivationSummary { .. })
    ));
    let neg_score = LayerActivationSummary {
        layer_idx: 0,
        normalized_entropy: 0.5,
        expert_scores: vec![1.0, -0.1, 1.0, 1.0],
    };
    assert!(matches!(
        planner.plan_layer(&devs, None, &geom, Some(&neg_score), &Default::default()),
        Err(ExpertPlacementError::InvalidActivationSummary { .. })
    ));
}

#[test]
fn single_four_and_ten_heterogeneous_nodes_coverage_and_determinism() {
    let planner = EntropyAwareReplicaPlanner;
    let geom = moe_geom(1, 16, 4 * 1024 * 1024); // 64 MiB total primary

    // 1 node: covers all 0..16 experts
    let one = vec![gpu_node("solo", 128, 400.0)];
    let plan1 = planner
        .plan_layer(&one, None, &geom, None, &ExpertPlacementPolicy::default())
        .unwrap();
    assert_eq!(plan1.expert_assignments.len(), 16);
    assert!(plan1
        .expert_assignments
        .iter()
        .all(|a| a.replica_peer_ids == vec!["solo".to_string()]));

    // 4 heterogeneous nodes with shared_memory_pool_id deduplication and u64::MAX clamp
    let mut n0 = gpu_node("n0", 32, 800.0);
    n0.shared_memory_pool_id = Some("apu-pool".to_string());
    let mut n1 = DeviceProfile {
        peer_id: "n1".to_string(),
        host_id: "host-apu".to_string(),
        tier: DeviceTier::UnifiedOrHostRam,
        free_ram_bytes: 32 * 1024 * 1024,
        shared_memory_pool_id: Some("apu-pool".to_string()),
        ..DeviceProfile::default()
    };
    n1.authenticated = true;
    n1.healthy = true;
    let mut n2 = gpu_node("n2", 64, 500.0);
    n2.free_vram_bytes = u64::MAX; // clamped safely
    let n3 = DeviceProfile {
        peer_id: "n3".to_string(),
        host_id: "host-cpu".to_string(),
        tier: DeviceTier::CpuOnly,
        free_ram_bytes: 64 * 1024 * 1024,
        memory_bw_gbps: f64::NAN,
        link_rtt_ms: f64::INFINITY,
        ..DeviceProfile::default()
    };

    let act = LayerActivationSummary {
        layer_idx: 1,
        normalized_entropy: 0.4,
        expert_scores: (0..16).map(|i| if i < 4 { 10.0 } else { 0.1 }).collect(),
    };
    let forward = vec![n0.clone(), n1.clone(), n2.clone(), n3.clone()];
    let reversed = vec![n3, n2, n1, n0];
    let p_fwd = planner
        .plan_layer(
            &forward,
            None,
            &geom,
            Some(&act),
            &ExpertPlacementPolicy::default(),
        )
        .unwrap();
    let p_rev = planner
        .plan_layer(
            &reversed,
            None,
            &geom,
            Some(&act),
            &ExpertPlacementPolicy::default(),
        )
        .unwrap();
    assert_eq!(p_fwd, p_rev);
    for assign in p_fwd.expert_assignments.iter().take(16) {
        assert!(!assign.replica_peer_ids.is_empty());
    }
    assert_eq!(p_fwd.expert_assignments[0].replica_peer_ids.len(), 2);

    // Shared pool capacity check: 2 nodes sharing a 12 MiB pool cannot hold 4 * 4 MiB = 16 MiB
    let mut sp1 = gpu_node("sp1", 12, 300.0);
    sp1.shared_memory_pool_id = Some("shared".to_string());
    let mut sp2 = gpu_node("sp2", 12, 300.0);
    sp2.shared_memory_pool_id = Some("shared".to_string());
    let geom4 = moe_geom(0, 4, 4 * 1024 * 1024);
    assert!(matches!(
        planner.plan_layer(&[sp1, sp2], None, &geom4, None, &Default::default()),
        Err(ExpertPlacementError::InsufficientClusterCapacity { .. })
    ));

    // 10 heterogeneous nodes
    let ten: Vec<DeviceProfile> = (0..10)
        .map(|i| gpu_node(&format!("node-{i:02}"), 64, 200.0 + (i as f64) * 50.0))
        .collect();
    let plan10 = planner
        .plan_layer(&ten, None, &geom, Some(&act), &Default::default())
        .unwrap();
    assert_eq!(plan10.expert_assignments.len(), 16);
    assert!(plan10.total_replicas >= 16);
}

#[test]
fn wifi_guard_prefers_local_replica_and_local_fallback_over_flaky_links() {
    let policy = ExpertPlacementPolicy::default();
    let local = gpu_node("local", 64, 50.0);
    let fast_remote = gpu_node("fast-remote", 128, 900.0);
    let mut wifi_remote = gpu_node("wifi-remote", 128, 900.0);
    wifi_remote.link_rtt_ms = 45.0;
    wifi_remote.link_jitter_ms = 12.0;
    wifi_remote.relayed_hops = 1;

    let mut est = LinkQualityEstimator::with_hysteresis(
        4,
        LinkHysteresisConfig {
            min_dwell_samples: 1,
            ..Default::default()
        },
    );
    est.observe_with_hops(
        "wifi-remote",
        LinkHealthSample {
            rtt_ms: 80.0,
            jitter_ms: 20.0,
            loss_rate: 0.08,
            retransmit_rate: 0.05,
            current_mtu: 1200,
            estimated_bw_mbps: 20.0,
        },
        0,
        1,
    );

    let devs = vec![local, fast_remote, wifi_remote];
    // Case 1: Local replica exists -> ALWAYS Local even when fast-remote is much faster.
    let assign_local = crate::moe_placement::ExpertReplicaAssignment {
        layer_idx: 0,
        expert_idx: 0,
        replica_peer_ids: vec!["fast-remote".to_string(), "local".to_string()],
    };
    let d1 = select_expert_route(
        "local",
        &assign_local,
        &devs,
        Some(&est),
        4 * 1024 * 1024,
        Some(10.0),
        &policy,
    );
    assert_eq!(d1.target, ExpertRouteTarget::Local);
    assert_eq!(d1.reason, "local_replica");

    // Case 2: No local replica, only degraded Wi-Fi remote -> Local CPU fallback wins.
    let assign_wifi = crate::moe_placement::ExpertReplicaAssignment {
        layer_idx: 0,
        expert_idx: 1,
        replica_peer_ids: vec!["wifi-remote".to_string()],
    };
    let d2 = select_expert_route(
        "local",
        &assign_wifi,
        &devs,
        Some(&est),
        4 * 1024 * 1024,
        Some(8.0),
        &policy,
    );
    assert_eq!(d2.target, ExpertRouteTarget::Local);
    assert_eq!(d2.reason, "wifi_guard_local_fallback");

    // Case 3: No local replica, healthy low-RTT remote beats local CPU fallback -> RemotePeer.
    let assign_fast = crate::moe_placement::ExpertReplicaAssignment {
        layer_idx: 0,
        expert_idx: 2,
        replica_peer_ids: vec!["fast-remote".to_string()],
    };
    let d3 = select_expert_route(
        "local",
        &assign_fast,
        &devs,
        Some(&est),
        4 * 1024 * 1024,
        Some(10.0),
        &policy,
    );
    assert_eq!(
        d3.target,
        ExpertRouteTarget::RemotePeer {
            peer_id: "fast-remote".to_string()
        }
    );

    // Case 4: Unauthenticated/missing remote peer -> no_healthy_remote_peer Local fallback.
    let assign_ghost = crate::moe_placement::ExpertReplicaAssignment {
        layer_idx: 0,
        expert_idx: 3,
        replica_peer_ids: vec!["ghost-peer".to_string()],
    };
    let d4 = select_expert_route(
        "local",
        &assign_ghost,
        &devs,
        Some(&est),
        4 * 1024 * 1024,
        Some(10.0),
        &policy,
    );
    assert_eq!(d4.target, ExpertRouteTarget::Local);
    assert_eq!(d4.reason, "no_healthy_remote_peer");
}

#[test]
fn covers_policy_edge_cases_degraded_replication_skip_and_remote_tie_break() {
    let planner = EntropyAwareReplicaPlanner;
    let geom = moe_geom(0, 2, 4 * 1024 * 1024);
    let p0 = gpu_node("p0", 64, 500.0);
    let mut p1_wifi = gpu_node("p1-wifi", 64, 500.0);
    p1_wifi.relayed_hops = 1;
    let devs = vec![p0.clone(), p1_wifi.clone()];

    // Test every invalid policy threshold branch
    let invalid_policies = [
        ExpertPlacementPolicy {
            entropy_replication_threshold: 1.5,
            ..Default::default()
        },
        ExpertPlacementPolicy {
            wifi_rtt_penalty_threshold_ms: f64::NAN,
            ..Default::default()
        },
        ExpertPlacementPolicy {
            wifi_jitter_penalty_threshold_ms: -0.5,
            ..Default::default()
        },
        ExpertPlacementPolicy {
            wifi_jitter_penalty_threshold_ms: f64::INFINITY,
            ..Default::default()
        },
        ExpertPlacementPolicy {
            wifi_loss_penalty_threshold: 1.5,
            ..Default::default()
        },
        ExpertPlacementPolicy {
            wifi_loss_penalty_threshold: f32::NAN,
            ..Default::default()
        },
        ExpertPlacementPolicy {
            relayed_hop_penalty_ms: -1.0,
            ..Default::default()
        },
        ExpertPlacementPolicy {
            relayed_hop_penalty_ms: f64::NAN,
            ..Default::default()
        },
    ];
    for bad in &invalid_policies {
        assert!(matches!(
            planner.plan_layer(&devs, None, &geom, None, bad),
            Err(ExpertPlacementError::InvalidPolicy(_))
        ));
    }

    // max_replicas = 1 skips Pass 2
    let p_single = planner
        .plan_layer(
            &devs,
            None,
            &geom,
            None,
            &ExpertPlacementPolicy {
                max_replicas: 1,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(p_single.total_replicas, 2);

    // Degraded second node is skipped during Pass 2 replication
    let mut est = LinkQualityEstimator::with_hysteresis(
        4,
        LinkHysteresisConfig {
            min_dwell_samples: 1,
            ..Default::default()
        },
    );
    est.observe_with_hops(
        "p1-wifi",
        LinkHealthSample {
            rtt_ms: 80.0,
            jitter_ms: 20.0,
            loss_rate: 0.1,
            retransmit_rate: 0.05,
            current_mtu: 1200,
            estimated_bw_mbps: 10.0,
        },
        0,
        1,
    );
    let act = LayerActivationSummary {
        layer_idx: 0,
        normalized_entropy: 0.2,
        expert_scores: vec![10.0, 1.0],
    };
    let p_deg = planner
        .plan_layer(
            &devs,
            Some(&est),
            &geom,
            Some(&act),
            &ExpertPlacementPolicy::default(),
        )
        .unwrap();
    assert_eq!(p_deg.total_replicas, 2);

    // select_expert_route with 2 identical remote peers (tie-break) and None local fallback
    let r_a = gpu_node("r-a", 64, 500.0);
    let r_b = gpu_node("r-b", 64, 500.0);
    let assign_tie = crate::moe_placement::ExpertReplicaAssignment {
        layer_idx: 0,
        expert_idx: 0,
        replica_peer_ids: vec!["r-b".to_string(), "r-a".to_string()],
    };
    let d_tie = select_expert_route(
        "local",
        &assign_tie,
        &[r_b, r_a],
        None,
        4 * 1024 * 1024,
        None,
        &ExpertPlacementPolicy::default(),
    );
    assert_eq!(
        d_tie.target,
        ExpertRouteTarget::RemotePeer {
            peer_id: "r-a".to_string()
        }
    );

    // 2 small pools sum to 6 MiB >= 4 MiB, but neither fits a single 4 MiB expert -> Pass 1 None
    let geom_4m = moe_geom(0, 1, 4 * 1024 * 1024);
    assert!(matches!(
        planner.plan_layer(
            &[gpu_node("s1", 3, 200.0), gpu_node("s2", 3, 200.0)],
            None,
            &geom_4m,
            None,
            &ExpertPlacementPolicy::default(),
        ),
        Err(ExpertPlacementError::InsufficientClusterCapacity { .. })
    ));

    // normalized_entropy > 1.0 and NaN expert_scores
    let bad_ent = LayerActivationSummary {
        layer_idx: 0,
        normalized_entropy: 1.2,
        expert_scores: vec![1.0, 1.0],
    };
    assert!(matches!(
        planner.plan_layer(&devs, None, &geom, Some(&bad_ent), &Default::default()),
        Err(ExpertPlacementError::InvalidActivationSummary { .. })
    ));
    let nan_score = LayerActivationSummary {
        layer_idx: 0,
        normalized_entropy: 0.95,
        expert_scores: vec![f64::NAN, 1.0],
    };
    assert!(matches!(
        planner.plan_layer(&devs, None, &geom, Some(&nan_score), &Default::default()),
        Err(ExpertPlacementError::InvalidActivationSummary { .. })
    ));

    // High entropy (0.99 > 0.85) with activation Some still hits Pass 2 branch
    let high_ent = LayerActivationSummary {
        layer_idx: 0,
        normalized_entropy: 0.99,
        expert_scores: vec![1.0, 1.0],
    };
    let p_high = planner
        .plan_layer(
            &devs,
            None,
            &geom,
            Some(&high_ent),
            &ExpertPlacementPolicy::default(),
        )
        .unwrap();
    assert_eq!(p_high.total_replicas, 2);

    // select_expert_route: r-fast first, r-slow second (slower & high jitter)
    let mut r_slow = gpu_node("r-slow", 64, 100.0);
    r_slow.link_rtt_ms = 5.0;
    r_slow.link_jitter_ms = 20.0;
    let r_fast = gpu_node("r-fast", 64, 800.0);
    let assign_two = crate::moe_placement::ExpertReplicaAssignment {
        layer_idx: 0,
        expert_idx: 0,
        replica_peer_ids: vec!["r-fast".to_string(), "r-slow".to_string()],
    };
    let d_fast = select_expert_route(
        "local",
        &assign_two,
        &[r_slow, r_fast],
        None,
        4 * 1024 * 1024,
        Some(f64::NAN),
        &ExpertPlacementPolicy::default(),
    );
    assert_eq!(
        d_fast.target,
        ExpertRouteTarget::RemotePeer {
            peer_id: "r-fast".to_string()
        }
    );
}
