//! Unit, invariant, and adversarial tests for [`super::HaldaPlacementPlanner`].

use super::{
    DeviceProfile, DeviceTier, HaldaPlacementPlanner, ModelLayerFootprint, PlacementConfig,
    PlacementError, PlacementPlan,
};
use crate::link_quality::{
    LinkHealthSample, LinkHysteresisConfig, LinkQualityEstimator, LinkStabilityState,
};
use protocol::SpilloverPolicy;

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

fn uniform_model(
    total_layers: u16,
    layer_bytes: u64,
    kv_per_tok_layer: u64,
) -> ModelLayerFootprint {
    ModelLayerFootprint {
        total_layers,
        per_layer_weight_bytes: Vec::new(),
        default_layer_weight_bytes: layer_bytes,
        kv_bytes_per_token_per_layer: kv_per_tok_layer,
        target_kv_tokens: 1024,
        stage0_overhead_bytes: 0,
        tail_overhead_bytes: 0,
    }
}

fn assert_plan_invariants(plan: &PlacementPlan, total_layers: u16) {
    assert!(!plan.stages.is_empty());
    assert_eq!(plan.stages[0].layer_range.start, 0);
    assert_eq!(
        plan.stages.last().map(|s| s.layer_range.end),
        Some(total_layers)
    );
    for w in plan.stages.windows(2) {
        assert_eq!(w[0].layer_range.end, w[1].layer_range.start);
        assert!(w[0].layer_range.start < w[0].layer_range.end);
    }
    for s in &plan.stages {
        assert!(s.layer_range.start < s.layer_range.end);
        assert!(s.estimated_layer_ms.is_finite() && s.estimated_layer_ms > 0.0);
        assert!(s.link_cost_ms.is_finite() && s.link_cost_ms >= 0.0);
    }
}

#[test]
fn weak_node_pruning_2_4_and_10_node_heterogeneous_clusters() {
    let planner = HaldaPlacementPlanner;
    let model = uniform_model(32, 200 * MIB, 0);

    // 2-node: 1x fast 8GB GPU + 1x slow CPU-only node -> CPU gets 0 layers
    let two = vec![
        DeviceProfile {
            peer_id: "cpu-weak".into(),
            host_id: "h-cpu".into(),
            tier: DeviceTier::CpuOnly,
            free_ram_bytes: 32 * GIB,
            memory_bw_gbps: 25.0,
            compute_tflops: 0.5,
            ..Default::default()
        },
        DeviceProfile {
            peer_id: "gpu-fast".into(),
            host_id: "h-gpu".into(),
            tier: DeviceTier::GpuVram,
            free_vram_bytes: 8 * GIB,
            kv_headroom_bytes: 512 * MIB,
            memory_bw_gbps: 450.0,
            compute_tflops: 22.0,
            ..Default::default()
        },
    ];
    let p2 = planner
        .plan(&two, &model, &PlacementConfig::default(), None)
        .unwrap();
    assert_plan_invariants(&p2, 32);
    assert_eq!(p2.stages.len(), 1);
    assert_eq!(p2.stages[0].peer_id, "gpu-fast");
    assert_eq!(p2.pruned_peers, vec!["cpu-weak".to_string()]);
    assert!(!p2.used_spillover);

    // 4-node: 2x 6GB/8GB GPUs + 1x flaky Wi-Fi GPU + 1x CPU-only node
    let four = vec![
        DeviceProfile {
            peer_id: "gpu-0".into(),
            host_id: "host-a".into(),
            tier: DeviceTier::GpuVram,
            free_vram_bytes: 6 * GIB,
            kv_headroom_bytes: 512 * MIB,
            memory_bw_gbps: 336.0,
            compute_tflops: 12.0,
            ..Default::default()
        },
        DeviceProfile {
            peer_id: "gpu-1".into(),
            host_id: "host-a".into(),
            tier: DeviceTier::GpuVram,
            free_vram_bytes: 8 * GIB,
            kv_headroom_bytes: 512 * MIB,
            memory_bw_gbps: 448.0,
            compute_tflops: 18.0,
            ..Default::default()
        },
        DeviceProfile {
            peer_id: "wifi-gpu".into(),
            host_id: "host-wifi".into(),
            tier: DeviceTier::GpuVram,
            free_vram_bytes: 6 * GIB,
            kv_headroom_bytes: 512 * MIB,
            memory_bw_gbps: 150.0,
            compute_tflops: 6.0,
            link_rtt_ms: 85.0,
            link_jitter_ms: 40.0,
            link_loss_rate: 0.08,
            relayed_hops: 1,
            ..Default::default()
        },
        DeviceProfile {
            peer_id: "optiplex-cpu".into(),
            host_id: "host-cpu".into(),
            tier: DeviceTier::CpuOnly,
            free_ram_bytes: 16 * GIB,
            memory_bw_gbps: 20.0,
            compute_tflops: 0.4,
            ..Default::default()
        },
    ];
    let p4 = planner
        .plan(&four, &model, &PlacementConfig::default(), None)
        .unwrap();
    assert_plan_invariants(&p4, 32);
    assert!(!p4.stages.iter().any(|s| s.peer_id == "optiplex-cpu"));
    assert!(!p4.stages.iter().any(|s| s.peer_id == "wifi-gpu"));
}

#[test]
fn n_gpu_scaling_4_and_10_gpus_pack_before_ram_spillover() {
    let planner = HaldaPlacementPlanner;

    // 4 GPUs x 6GB (5.5GB usable) = 22GB; 40 layers x 500MB = 20GB -> fits in 4 GPUs, CPU pruned
    let mut devs4 = Vec::new();
    for i in 0..4 {
        devs4.push(DeviceProfile {
            peer_id: format!("gpu-{i}"),
            host_id: format!("host-{}", i / 2),
            tier: DeviceTier::GpuVram,
            free_vram_bytes: 6 * GIB,
            kv_headroom_bytes: 512 * MIB,
            memory_bw_gbps: 300.0 + f64::from(i) * 20.0,
            compute_tflops: 12.0,
            ..Default::default()
        });
    }
    devs4.push(DeviceProfile {
        peer_id: "cpu-spill".into(),
        host_id: "host-cpu".into(),
        tier: DeviceTier::CpuOnly,
        free_ram_bytes: 64 * GIB,
        memory_bw_gbps: 30.0,
        compute_tflops: 0.5,
        ..Default::default()
    });
    let model4 = uniform_model(40, 500 * MIB, 0);
    let plan4 = planner
        .plan(&devs4, &model4, &PlacementConfig::default(), None)
        .unwrap();
    assert_plan_invariants(&plan4, 40);
    assert!(!plan4.used_spillover);
    assert_eq!(plan4.stages.len(), 4);
    assert_eq!(plan4.pruned_peers, vec!["cpu-spill".to_string()]);

    // 10 GPUs x 4GB (3.5GB usable) = 35GB; 64 layers x 500MB = 32GB -> packs all 10 GPUs, no spillover
    let mut devs10 = Vec::new();
    for i in 0..10 {
        devs10.push(DeviceProfile {
            peer_id: format!("gpu-{i:02}"),
            host_id: format!("node-{}", i / 2),
            tier: DeviceTier::GpuVram,
            free_vram_bytes: 4 * GIB,
            kv_headroom_bytes: 512 * MIB,
            memory_bw_gbps: 250.0 + f64::from(i) * 10.0,
            compute_tflops: 10.0,
            ..Default::default()
        });
    }
    devs10.push(DeviceProfile {
        peer_id: "ram-node".into(),
        host_id: "node-ram".into(),
        tier: DeviceTier::UnifiedOrHostRam,
        free_ram_bytes: 128 * GIB,
        memory_bw_gbps: 50.0,
        compute_tflops: 1.0,
        ..Default::default()
    });
    let model10 = uniform_model(64, 500 * MIB, 0);
    let plan10 = planner
        .plan(&devs10, &model10, &PlacementConfig::default(), None)
        .unwrap();
    assert_plan_invariants(&plan10, 64);
    assert!(!plan10.used_spillover);
    assert_eq!(plan10.stages.len(), 10);
    assert_eq!(plan10.pruned_peers, vec!["ram-node".to_string()]);
}

#[test]
fn proportional_slicing_under_spillover_and_quantized_byte_accuracy() {
    let planner = HaldaPlacementPlanner;

    // 1x 12GB GPU (23 layers max) + 1x fast RAM worker + 1x slow CPU worker; 32 layers x 500MB = 16GB (exceeds GPU)
    let cluster = vec![
        DeviceProfile {
            peer_id: "gpu-0".into(),
            host_id: "h0".into(),
            tier: DeviceTier::GpuVram,
            free_vram_bytes: 12 * GIB,
            kv_headroom_bytes: 512 * MIB,
            memory_bw_gbps: 500.0,
            compute_tflops: 25.0,
            ..Default::default()
        },
        DeviceProfile {
            peer_id: "ram-fast".into(),
            host_id: "h1".into(),
            tier: DeviceTier::UnifiedOrHostRam,
            free_ram_bytes: 32 * GIB,
            memory_bw_gbps: 120.0,
            compute_tflops: 4.0,
            ..Default::default()
        },
        DeviceProfile {
            peer_id: "cpu-slow".into(),
            host_id: "h2".into(),
            tier: DeviceTier::CpuOnly,
            free_ram_bytes: 32 * GIB,
            memory_bw_gbps: 15.0,
            compute_tflops: 0.2,
            ..Default::default()
        },
    ];
    let model = uniform_model(32, 500 * MIB, 0);
    let plan = planner
        .plan(&cluster, &model, &PlacementConfig::default(), None)
        .unwrap();
    assert_plan_invariants(&plan, 32);
    assert!(plan.used_spillover);
    let gpu_layers = plan
        .stages
        .iter()
        .find(|s| s.peer_id == "gpu-0")
        .unwrap()
        .layer_range
        .layer_count();
    let ram_layers = plan
        .stages
        .iter()
        .find(|s| s.peer_id == "ram-fast")
        .unwrap()
        .layer_range
        .layer_count();
    // GPU gets more layers than RAM, and slow CPU is pruned because GPU + ram-fast suffice!
    assert!(gpu_layers > ram_layers);
    assert_eq!(plan.pruned_peers, vec!["cpu-slow".to_string()]);

    // Quantized byte accuracy: Q4_K_M 7B (~120MB/layer) fits on 8GB GPU; FP16 7B (~420MB/layer) spills
    let q4_model = ModelLayerFootprint {
        total_layers: 32,
        per_layer_weight_bytes: vec![120 * MIB; 32],
        default_layer_weight_bytes: 120 * MIB,
        kv_bytes_per_token_per_layer: 64 * 1024, // quantized Q8_0 KV
        target_kv_tokens: 1024,
        stage0_overhead_bytes: 256 * MIB,
        tail_overhead_bytes: 256 * MIB,
    };
    let fp16_model = ModelLayerFootprint {
        total_layers: 32,
        per_layer_weight_bytes: vec![420 * MIB; 32],
        default_layer_weight_bytes: 420 * MIB,
        kv_bytes_per_token_per_layer: 256 * 1024, // F16 KV
        target_kv_tokens: 1024,
        stage0_overhead_bytes: 512 * MIB,
        tail_overhead_bytes: 512 * MIB,
    };
    let q4_plan = planner
        .plan(&cluster, &q4_model, &PlacementConfig::default(), None)
        .unwrap();
    let fp16_plan = planner
        .plan(&cluster, &fp16_model, &PlacementConfig::default(), None)
        .unwrap();
    assert!(!q4_plan.used_spillover);
    assert!(fp16_plan.used_spillover);
}

#[test]
fn link_degradation_hysteresis_and_pruning() {
    let mut est = LinkQualityEstimator::with_hysteresis(
        4,
        LinkHysteresisConfig {
            enter_degraded_threshold: 0.55,
            exit_degraded_threshold: 0.72,
            min_dwell_samples: 3,
            relayed_hop_penalty_ms: 25.0,
        },
    );
    let clean = LinkHealthSample {
        rtt_ms: 1.5,
        jitter_ms: 0.2,
        loss_rate: 0.0,
        retransmit_rate: 0.0,
        current_mtu: 1452,
        estimated_bw_mbps: 1000.0,
    };
    let spike = LinkHealthSample {
        rtt_ms: 220.0,
        jitter_ms: 80.0,
        loss_rate: 0.20,
        retransmit_rate: 0.10,
        current_mtu: 1280,
        estimated_bw_mbps: 20.0,
    };

    for _ in 0..4 {
        assert_eq!(
            est.observe_with_hops("peer-b", clean, 1, 0).stability,
            LinkStabilityState::Healthy
        );
    }
    let after_one_spike = est.observe_with_hops("peer-b", spike, 1, 0);
    assert_eq!(after_one_spike.stability, LinkStabilityState::Healthy);

    for _ in 0..4 {
        est.observe_with_hops("peer-b", spike, 0, 1);
    }
    let degraded = est.snapshot("peer-b").unwrap();
    assert_eq!(degraded.stability, LinkStabilityState::Degraded);
    assert!(degraded.penalty_ms > 25.0);

    let planner = HaldaPlacementPlanner;
    let model = uniform_model(16, 200 * MIB, 0);
    let devs = vec![
        DeviceProfile {
            peer_id: "peer-a".into(),
            host_id: "h-a".into(),
            tier: DeviceTier::GpuVram,
            free_vram_bytes: 8 * GIB,
            memory_bw_gbps: 300.0,
            compute_tflops: 12.0,
            ..Default::default()
        },
        DeviceProfile {
            peer_id: "peer-b".into(),
            host_id: "h-b".into(),
            tier: DeviceTier::GpuVram,
            free_vram_bytes: 8 * GIB,
            memory_bw_gbps: 300.0,
            compute_tflops: 12.0,
            ..Default::default()
        },
    ];
    let plan = planner
        .plan(&devs, &model, &PlacementConfig::default(), Some(&est))
        .unwrap();
    assert_plan_invariants(&plan, 16);
    assert_eq!(plan.stages.len(), 1);
    assert_eq!(plan.stages[0].peer_id, "peer-a");
    assert_eq!(plan.pruned_peers, vec!["peer-b".to_string()]);

    for _ in 0..6 {
        est.observe_with_hops("peer-b", clean, 1, 0);
    }
    assert_eq!(
        est.snapshot("peer-b").unwrap().stability,
        LinkStabilityState::Healthy
    );
}

#[test]
fn adversarial_peer_metrics_overflow_and_determinism() {
    let planner = HaldaPlacementPlanner;
    let model = uniform_model(16, 256 * MIB, 0);

    assert_eq!(
        planner.plan(&[], &model, &PlacementConfig::default(), None),
        Err(PlacementError::EmptyCluster)
    );
    assert_eq!(
        planner.plan(
            &[DeviceProfile::default()],
            &uniform_model(0, 256 * MIB, 0),
            &PlacementConfig::default(),
            None
        ),
        Err(PlacementError::ZeroLayers)
    );

    let rogue_and_valid = vec![
        DeviceProfile {
            peer_id: "unauth-gpu".into(),
            tier: DeviceTier::GpuVram,
            free_vram_bytes: 24 * GIB,
            authenticated: false,
            ..Default::default()
        },
        DeviceProfile {
            peer_id: "dead-gpu".into(),
            tier: DeviceTier::GpuVram,
            free_vram_bytes: 24 * GIB,
            healthy: false,
            ..Default::default()
        },
        DeviceProfile {
            peer_id: "rogue-nan".into(),
            host_id: "h-rogue".into(),
            tier: DeviceTier::GpuVram,
            free_vram_bytes: u64::MAX,
            kv_headroom_bytes: 0,
            memory_bw_gbps: f64::NAN,
            compute_tflops: f64::INFINITY,
            link_rtt_ms: -5.0,
            link_jitter_ms: f64::NAN,
            link_loss_rate: f32::NAN,
            retransmit_rate: -1.0,
            ..Default::default()
        },
        DeviceProfile {
            peer_id: "zero-bw".into(),
            host_id: "h-zero".into(),
            tier: DeviceTier::GpuVram,
            free_vram_bytes: 8 * GIB,
            memory_bw_gbps: 0.0,
            compute_tflops: 0.0,
            ..Default::default()
        },
        DeviceProfile {
            peer_id: "honest-gpu".into(),
            host_id: "h-honest".into(),
            tier: DeviceTier::GpuVram,
            free_vram_bytes: 8 * GIB,
            kv_headroom_bytes: 512 * MIB,
            memory_bw_gbps: 400.0,
            compute_tflops: 20.0,
            is_local_loopback: true,
            ..Default::default()
        },
    ];
    let p_adv = planner
        .plan(&rogue_and_valid, &model, &PlacementConfig::default(), None)
        .unwrap();
    assert_plan_invariants(&p_adv, 16);
    assert!(!p_adv.stages.iter().any(|s| s.peer_id == "unauth-gpu"));
    assert!(!p_adv.stages.iter().any(|s| s.peer_id == "dead-gpu"));
    assert_eq!(p_adv.stages[0].peer_id, "honest-gpu");

    let shared_pool = vec![
        DeviceProfile {
            peer_id: "apu-a".into(),
            host_id: "h-apu".into(),
            tier: DeviceTier::UnifiedOrHostRam,
            free_ram_bytes: 4 * GIB,
            shared_memory_pool_id: Some("soc-pool-0".into()),
            ..Default::default()
        },
        DeviceProfile {
            peer_id: "apu-b".into(),
            host_id: "h-apu".into(),
            tier: DeviceTier::UnifiedOrHostRam,
            free_ram_bytes: 4 * GIB,
            shared_memory_pool_id: Some("soc-pool-0".into()),
            ..Default::default()
        },
    ];
    let big_model = uniform_model(24, 256 * MIB, 0);
    let err = planner
        .plan(&shared_pool, &big_model, &PlacementConfig::default(), None)
        .unwrap_err();
    assert!(matches!(
        err,
        PlacementError::InsufficientClusterCapacity { .. }
    ));

    let cpu_only = vec![DeviceProfile {
        peer_id: "cpu-only".into(),
        tier: DeviceTier::CpuOnly,
        free_ram_bytes: 16 * GIB,
        ..Default::default()
    }];
    let gpu_only_cfg = PlacementConfig {
        spillover_policy: SpilloverPolicy::GpuOnly,
        ..Default::default()
    };
    assert_eq!(
        planner.plan(&cpu_only, &model, &gpu_only_cfg, None),
        Err(PlacementError::GpuOnlySpilloverRejected)
    );

    let mut rev = rogue_and_valid.clone();
    rev.reverse();
    let p_rev = planner
        .plan(&rev, &model, &PlacementConfig::default(), None)
        .unwrap();
    assert_eq!(p_adv, p_rev);
}

#[test]
fn coverage_edge_cases_for_policies_errors_and_link_estimator() {
    let planner = HaldaPlacementPlanner;
    let model = uniform_model(16, 256 * MIB, 0);

    // NoEligibleDevices when all devices are unauthenticated/unhealthy/empty-id
    let ineligible = vec![DeviceProfile {
        peer_id: "   ".into(),
        tier: DeviceTier::GpuVram,
        free_vram_bytes: 8 * GIB,
        ..Default::default()
    }];
    assert_eq!(
        planner.plan(&ineligible, &model, &PlacementConfig::default(), None),
        Err(PlacementError::NoEligibleDevices)
    );

    // InsufficientClusterCapacity under GpuPreferred and AllowCpuHotPath
    let small_cluster = vec![
        DeviceProfile {
            peer_id: "g0".into(),
            tier: DeviceTier::GpuVram,
            free_vram_bytes: GIB,
            max_layers_cap: Some(2),
            ..Default::default()
        },
        DeviceProfile {
            peer_id: "c0".into(),
            tier: DeviceTier::CpuOnly,
            free_ram_bytes: GIB,
            max_layers_cap: Some(2),
            ..Default::default()
        },
    ];
    assert!(matches!(
        planner.plan(&small_cluster, &model, &PlacementConfig::default(), None),
        Err(PlacementError::InsufficientClusterCapacity { .. })
    ));
    let allow_cpu_cfg = PlacementConfig {
        spillover_policy: SpilloverPolicy::AllowCpuHotPath,
        ..Default::default()
    };
    assert!(matches!(
        planner.plan(&small_cluster, &model, &allow_cpu_cfg, None),
        Err(PlacementError::InsufficientClusterCapacity { .. })
    ));

    // AllowCpuHotPath success & GpuOnly with prefer_minimal_subset = false
    let ok_model = uniform_model(4, 256 * MIB, 0);
    let ok_cpu = planner
        .plan(&small_cluster, &ok_model, &allow_cpu_cfg, None)
        .unwrap();
    assert_plan_invariants(&ok_cpu, 4);

    let gpu_only_all = PlacementConfig {
        spillover_policy: SpilloverPolicy::GpuOnly,
        prefer_minimal_subset: false,
        ..Default::default()
    };
    let two_gpus = vec![
        DeviceProfile {
            peer_id: "g0".into(),
            host_id: "h0".into(),
            tier: DeviceTier::GpuVram,
            free_vram_bytes: 4 * GIB,
            ..Default::default()
        },
        DeviceProfile {
            peer_id: "g1".into(),
            host_id: "h0".into(),
            tier: DeviceTier::GpuVram,
            free_vram_bytes: 4 * GIB,
            ..Default::default()
        },
    ];
    let mut est = LinkQualityEstimator::default();
    let _ = est.observe_with_hops(
        "g0",
        LinkHealthSample {
            rtt_ms: 1.0,
            jitter_ms: 0.1,
            loss_rate: 0.0,
            retransmit_rate: 0.0,
            current_mtu: 1452,
            estimated_bw_mbps: 1000.0,
        },
        0,
        0,
    );
    assert!(est.score("unknown-peer").is_none());
    let g_plan = planner
        .plan(&two_gpus, &ok_model, &gpu_only_all, Some(&est))
        .unwrap();
    assert_plan_invariants(&g_plan, 4);
    assert_eq!(g_plan.stages.len(), 2);

    // Profile overflow & invalid slice errors
    assert!(matches!(
        ok_model.slice_total_bytes(4, 4),
        Err(PlacementError::PlanInvariantViolation(_))
    ));
    let overflow_model = ModelLayerFootprint {
        total_layers: 2,
        per_layer_weight_bytes: Vec::new(),
        default_layer_weight_bytes: 1024,
        kv_bytes_per_token_per_layer: u64::MAX,
        target_kv_tokens: 2,
        stage0_overhead_bytes: 0,
        tail_overhead_bytes: 0,
    };
    assert_eq!(
        overflow_model.layer_total_bytes(0),
        Err(PlacementError::ArithmeticOverflow)
    );
    assert_eq!(
        overflow_model.average_layer_bytes(),
        Err(PlacementError::ArithmeticOverflow)
    );
}
