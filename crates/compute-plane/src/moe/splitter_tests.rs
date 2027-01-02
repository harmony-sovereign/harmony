use super::splitter::{
    ExpertBranchSplitter, ExpertExecBranch, MoeDynamicPlacementPolicy, RooflineExpertSplitter,
};
use crate::moe::{LayerExpertSplit, MoeError};
use crate::offload::{
    AntiThrashCircuitBreaker, DynamicCachePolicyConfig, DynamicPlacementPolicy, InferencePhase,
    LayerHotnessHint, OffloadCostProfile, OffloadExecTarget, OffloadMode, OffloadTelemetry,
};
use protocol::moe::MoeLayerGeometry;

fn sample_moe_geometry(
    layer_idx: u16,
    num_experts: u16,
    single_expert_bytes: u64,
) -> MoeLayerGeometry {
    MoeLayerGeometry {
        layer_idx,
        num_experts,
        top_k: 8.min(num_experts),
        num_shared_experts: 1,
        expert_intermediate_size: 2048,
        hot_trunk_bytes: 32 * 1024 * 1024,
        router_gate_bytes: 1024 * 1024,
        shared_expert_bytes: single_expert_bytes,
        routed_experts_total_bytes: single_expert_bytes.saturating_mul(u64::from(num_experts)),
        single_expert_bytes,
        packed_3d_experts: false,
    }
}

fn sample_layer_split(layer_idx: u16, gpu_end: u16, num_experts: u16) -> LayerExpertSplit {
    LayerExpertSplit {
        layer_idx,
        hot_trunk_on_gpu: true,
        gpu_resident_experts: 0..gpu_end,
        cpu_ram_experts: gpu_end..num_experts,
        vram_bytes: 32 * 1024 * 1024,
        ram_bytes: 512 * 1024 * 1024,
    }
}

#[test]
fn roofline_sweep_across_decode_verify_prefill_beats_single_branch_baselines() {
    let geom = sample_moe_geometry(3, 64, 24 * 1024 * 1024);
    let split = sample_layer_split(3, 0, 64);
    let active = [1, 5, 9, 12, 20, 33, 44, 58];
    let profile = OffloadCostProfile::pcie_gen3_x8_default();

    let mut auto_splitter = RooflineExpertSplitter::new(profile, OffloadMode::Auto);
    let mut cpu_only_splitter = RooflineExpertSplitter::new(profile, OffloadMode::AlwaysCpuRam);
    let mut gpu_only_splitter =
        RooflineExpertSplitter::new(profile, OffloadMode::AlwaysGpuPrefetch);

    let decode_auto = auto_splitter
        .split_active_experts(&geom, &split, &active, InferencePhase::Decode, None)
        .unwrap();
    let decode_cpu = cpu_only_splitter
        .split_active_experts(&geom, &split, &active, InferencePhase::Decode, None)
        .unwrap();
    let decode_gpu = gpu_only_splitter
        .split_active_experts(&geom, &split, &active, InferencePhase::Decode, None)
        .unwrap();

    assert!(!decode_auto.cpu_ram_experts.is_empty());
    assert!(!decode_auto.gpu_pcie_prefetch_experts.is_empty());
    assert!(decode_auto.estimated_step_ms <= decode_cpu.estimated_step_ms);
    assert!(decode_auto.estimated_step_ms < decode_gpu.estimated_step_ms);
    assert!(decode_auto.remote_peer_experts.is_empty());
    assert_eq!(decode_auto.total_active_experts(), active.len());

    let mut verify_auto_splitter = RooflineExpertSplitter::new(profile, OffloadMode::Auto);
    let verify_auto = verify_auto_splitter
        .split_active_experts(
            &geom,
            &split,
            &active,
            InferencePhase::Verify { tokens: 16 },
            None,
        )
        .unwrap();
    let verify_cpu = cpu_only_splitter
        .split_active_experts(
            &geom,
            &split,
            &active,
            InferencePhase::Verify { tokens: 16 },
            None,
        )
        .unwrap();
    let verify_gpu = gpu_only_splitter
        .split_active_experts(
            &geom,
            &split,
            &active,
            InferencePhase::Verify { tokens: 16 },
            None,
        )
        .unwrap();
    assert!(!verify_auto.cpu_ram_experts.is_empty());
    assert!(!verify_auto.gpu_pcie_prefetch_experts.is_empty());
    assert!(verify_auto.estimated_step_ms < verify_cpu.estimated_step_ms);
    assert!(verify_auto.estimated_step_ms < verify_gpu.estimated_step_ms);

    let mut prefill_auto_splitter = RooflineExpertSplitter::new(profile, OffloadMode::Auto);
    let prefill_auto = prefill_auto_splitter
        .split_active_experts(
            &geom,
            &split,
            &active,
            InferencePhase::Prefill { tokens: 512 },
            None,
        )
        .unwrap();
    assert!(prefill_auto.cpu_ram_experts.is_empty());
    assert_eq!(prefill_auto.gpu_pcie_prefetch_experts.len(), active.len());
    assert_eq!(prefill_auto.estimated_cpu_branch_ms, 0.0);
    assert!((prefill_auto.branch_imbalance_ms - prefill_auto.estimated_gpu_branch_ms).abs() < 1e-9);
}

#[test]
fn resident_vram_experts_stay_resident_and_dense_layers_bypass_cleanly() {
    let profile = OffloadCostProfile::pcie_gen3_x8_default();
    let mut splitter = RooflineExpertSplitter::new(profile, OffloadMode::Auto);

    let geom = sample_moe_geometry(4, 32, 16 * 1024 * 1024);
    let split = sample_layer_split(4, 16, 32);
    let decision = splitter
        .split_active_experts(
            &geom,
            &split,
            &[31, 2, 20, 7],
            InferencePhase::Verify { tokens: 8 },
            None,
        )
        .unwrap();
    assert_eq!(decision.resident_gpu_experts, vec![2, 7]);
    assert_eq!(decision.branch_of(2), Some(ExpertExecBranch::ResidentGpu));
    assert_eq!(decision.branch_of(7), Some(ExpertExecBranch::ResidentGpu));
    assert_eq!(decision.branch_of(99), None);

    let dense_geom = MoeLayerGeometry {
        layer_idx: 0,
        num_experts: 0,
        top_k: 0,
        num_shared_experts: 0,
        expert_intermediate_size: 0,
        hot_trunk_bytes: 128 * 1024 * 1024,
        router_gate_bytes: 0,
        shared_expert_bytes: 0,
        routed_experts_total_bytes: 0,
        single_expert_bytes: 0,
        packed_3d_experts: false,
    };
    let dense_split = sample_layer_split(0, 0, 0);
    let dense_decision = splitter
        .split_active_experts(&dense_geom, &dense_split, &[], InferencePhase::Decode, None)
        .unwrap();
    assert_eq!(dense_decision.total_active_experts(), 0);
    assert_eq!(dense_decision.estimated_step_ms, 0.0);

    let err = splitter
        .split_active_experts(
            &dense_geom,
            &dense_split,
            &[0],
            InferencePhase::Decode,
            None,
        )
        .unwrap_err();
    assert!(matches!(err, MoeError::InvalidRouting { .. }));
}

#[test]
fn hysteresis_suppresses_borderline_flip_flopping() {
    let mut profile = OffloadCostProfile::pcie_gen3_x8_default();
    profile.hysteresis_margin_ms = 5.0;
    let mut splitter = RooflineExpertSplitter::new(profile, OffloadMode::Auto);
    let geom = sample_moe_geometry(1, 32, 24 * 1024 * 1024);
    let split = sample_layer_split(1, 0, 32);
    let active = [0, 1, 2, 3, 4, 5, 6, 7];

    // Decode (1) chooses c* = 7.
    let first = splitter
        .split_active_experts(&geom, &split, &active, InferencePhase::Decode, None)
        .unwrap();
    assert_eq!(first.cpu_ram_experts.len(), 7);

    // Verify (4) has c* = 6, but improvement (~1.6 ms) <= hysteresis_margin_ms (5.0 ms), so it holds c = 7.
    let second = splitter
        .split_active_experts(
            &geom,
            &split,
            &active,
            InferencePhase::Verify { tokens: 4 },
            None,
        )
        .unwrap();
    assert_eq!(second.cpu_ram_experts, first.cpu_ram_experts);
    assert_eq!(
        second.gpu_pcie_prefetch_experts,
        first.gpu_pcie_prefetch_experts
    );

    // Verify (16) has improvement >> 5.0 ms, so it switches to c* = 4.
    let third = splitter
        .split_active_experts(
            &geom,
            &split,
            &active,
            InferencePhase::Verify { tokens: 16 },
            None,
        )
        .unwrap();
    assert_ne!(third.cpu_ram_experts.len(), first.cpu_ram_experts.len());

    // Fewer active experts than prev_c (3 < 4) safely ignores prev_c.
    let fewer = splitter
        .split_active_experts(&geom, &split, &[0, 1, 2], InferencePhase::Decode, None)
        .unwrap();
    assert_eq!(fewer.total_active_experts(), 3);
}

#[test]
fn anti_thrash_circuit_breaker_trips_and_increments_moe_thrash_fallbacks() {
    let profile = OffloadCostProfile::pcie_gen3_x8_default();
    let geom = sample_moe_geometry(2, 64, 24 * 1024 * 1024);
    let split = sample_layer_split(2, 4, 64);
    let active = [1, 10, 20, 30, 40, 50];

    let cfg = DynamicCachePolicyConfig {
        min_viable_capacity_fraction: 0.25,
        min_cache_hit_rate: 0.50,
        warmup_samples: 100,
    };

    let mut healthy_breaker = AntiThrashCircuitBreaker::new(cfg, 0.50).unwrap();
    for i in 0..100 {
        healthy_breaker.record_lookup(i % 20 < 17);
    }
    assert!(!healthy_breaker.is_tripped());

    let mut splitter = RooflineExpertSplitter::new(profile, OffloadMode::AlwaysGpuPrefetch);
    let mut telemetry = OffloadTelemetry::default();
    let healthy_dec = splitter
        .split_active_experts(
            &geom,
            &split,
            &active,
            InferencePhase::Prefill { tokens: 256 },
            Some(&healthy_breaker),
        )
        .unwrap();
    RooflineExpertSplitter::record_telemetry(&healthy_dec, &mut telemetry);
    assert!(!healthy_dec.thrash_fallback_triggered);
    assert_eq!(telemetry.moe_thrash_fallbacks, 0);
    assert_eq!(healthy_dec.resident_gpu_experts, vec![1]);
    assert_eq!(
        healthy_dec.gpu_pcie_prefetch_experts,
        vec![10, 20, 30, 40, 50]
    );

    let mut thrashing_breaker = AntiThrashCircuitBreaker::new(cfg, 0.50).unwrap();
    thrashing_breaker.record_lookup(true);
    for _ in 1..1500 {
        thrashing_breaker.record_lookup(false);
    }
    assert!(thrashing_breaker.is_tripped());

    let fallback_dec = splitter
        .split_active_experts(
            &geom,
            &split,
            &active,
            InferencePhase::Prefill { tokens: 256 },
            Some(&thrashing_breaker),
        )
        .unwrap();
    RooflineExpertSplitter::record_telemetry(&fallback_dec, &mut telemetry);
    assert!(fallback_dec.thrash_fallback_triggered);
    assert_eq!(telemetry.moe_thrash_fallbacks, 1);
    assert_eq!(fallback_dec.resident_gpu_experts, vec![1]);
    assert_eq!(fallback_dec.cpu_ram_experts, vec![10, 20, 30, 40, 50]);
    assert!(fallback_dec.gpu_pcie_prefetch_experts.is_empty());
}

#[test]
fn adversarial_inputs_and_deterministic_tie_breaking_never_panic() {
    let adversarial_profile = OffloadCostProfile {
        pcie_h2d_gbps: f64::NAN,
        host_ram_bw_gbps: -5.0,
        gpu_compute_tflops: f64::INFINITY,
        cpu_compute_tflops: 0.0,
        activation_xfer_ms_per_token: f64::NEG_INFINITY,
        activation_bounce_base_ms: f64::NAN,
        hysteresis_margin_ms: -1.0,
        observed_cpu_expert_ms: Some(f64::NAN),
        observed_gpu_h2d_plus_exec_ms: Some(-2.0),
    };
    let mut splitter = RooflineExpertSplitter::new(adversarial_profile, OffloadMode::Auto);
    assert!(splitter.cost_profile().validate().is_ok());
    assert_eq!(splitter.mode(), OffloadMode::Auto);

    let overflow_geom = sample_moe_geometry(0, 16, u64::MAX);
    let split = sample_layer_split(0, 2, 16);
    let overflow_err = splitter
        .split_active_experts(&overflow_geom, &split, &[], InferencePhase::Decode, None)
        .unwrap_err();
    assert!(matches!(overflow_err, MoeError::Config(_)));

    let mut huge_geom = sample_moe_geometry(0, 16, u64::MAX);
    huge_geom.top_k = 1;
    huge_geom.hot_trunk_bytes = 0;
    huge_geom.routed_experts_total_bytes = 0;
    let empty = splitter
        .split_active_experts(&huge_geom, &split, &[], InferencePhase::Decode, None)
        .unwrap();
    assert_eq!(empty.total_active_experts(), 0);

    let dec_a = splitter
        .split_active_experts(
            &huge_geom,
            &split,
            &[9, 1, 5, 1, 9, 3],
            InferencePhase::Decode,
            None,
        )
        .unwrap();
    let mut splitter_b = RooflineExpertSplitter::new(adversarial_profile, OffloadMode::Auto);
    let dec_b = splitter_b
        .split_active_experts(
            &huge_geom,
            &split,
            &[3, 5, 9, 1],
            InferencePhase::Decode,
            None,
        )
        .unwrap();
    assert_eq!(dec_a, dec_b);
    assert_eq!(dec_a.resident_gpu_experts, vec![1]);
    assert_eq!(dec_a.total_active_experts(), 4);

    let bad_expert =
        splitter.split_active_experts(&huge_geom, &split, &[16], InferencePhase::Decode, None);
    assert!(matches!(bad_expert, Err(MoeError::InvalidRouting { .. })));

    let wrong_split = sample_layer_split(9, 2, 16);
    let mismatch =
        splitter.split_active_experts(&huge_geom, &wrong_split, &[1], InferencePhase::Decode, None);
    assert!(matches!(mismatch, Err(MoeError::Execution(_))));
}

#[test]
fn moe_dynamic_placement_policy_adjusts_offloaded_targets_safely() {
    let policy = MoeDynamicPlacementPolicy::default();
    assert_eq!(policy.name(), "moe-dynamic");

    let hot_hint = LayerHotnessHint {
        layer_idx: 2,
        hotness_score: 0.9,
        active_expert_fraction: 0.8,
    };
    assert_eq!(
        policy.adjust_target(
            2,
            InferencePhase::Decode,
            OffloadExecTarget::ResidentGpu,
            Some(&hot_hint)
        ),
        OffloadExecTarget::ResidentGpu
    );
    assert_eq!(
        policy.adjust_target(
            2,
            InferencePhase::Decode,
            OffloadExecTarget::PrefetchToGpuPinned,
            None
        ),
        OffloadExecTarget::PrefetchToGpuPinned
    );
    let nan_hint = LayerHotnessHint {
        layer_idx: 2,
        hotness_score: f32::NAN,
        active_expert_fraction: 0.1,
    };
    assert_eq!(
        policy.adjust_target(
            2,
            InferencePhase::Decode,
            OffloadExecTarget::PrefetchToGpuPinned,
            Some(&nan_hint)
        ),
        OffloadExecTarget::PrefetchToGpuPinned
    );
    let nan_frac_hint = LayerHotnessHint {
        layer_idx: 2,
        hotness_score: 0.5,
        active_expert_fraction: f32::NAN,
    };
    assert_eq!(
        policy.adjust_target(
            2,
            InferencePhase::Decode,
            OffloadExecTarget::PrefetchToGpuPinned,
            Some(&nan_frac_hint)
        ),
        OffloadExecTarget::PrefetchToGpuPinned
    );

    let sparse_cold = LayerHotnessHint {
        layer_idx: 2,
        hotness_score: 0.1,
        active_expert_fraction: 0.125,
    };
    assert_eq!(
        policy.adjust_target(
            2,
            InferencePhase::Decode,
            OffloadExecTarget::PrefetchToGpuPinned,
            Some(&sparse_cold)
        ),
        OffloadExecTarget::ExecuteOnCpuRam
    );
    assert_eq!(
        policy.adjust_target(
            2,
            InferencePhase::Decode,
            OffloadExecTarget::ExecuteOnCpuRam,
            Some(&hot_hint)
        ),
        OffloadExecTarget::ExecuteOnCpuRam
    );
    assert_eq!(
        policy.adjust_target(
            2,
            InferencePhase::Prefill { tokens: 256 },
            OffloadExecTarget::ExecuteOnCpuRam,
            Some(&hot_hint),
        ),
        OffloadExecTarget::PrefetchToGpuPinned
    );
    let hot_sparse_hint = LayerHotnessHint {
        layer_idx: 2,
        hotness_score: 0.9,
        active_expert_fraction: 0.1,
    };
    assert_eq!(
        policy.adjust_target(
            2,
            InferencePhase::Prefill { tokens: 256 },
            OffloadExecTarget::ExecuteOnCpuRam,
            Some(&hot_sparse_hint),
        ),
        OffloadExecTarget::ExecuteOnCpuRam
    );
    assert_eq!(
        policy.adjust_target(
            2,
            InferencePhase::Verify { tokens: 8 },
            OffloadExecTarget::ExecuteOnCpuRam,
            Some(&sparse_cold),
        ),
        OffloadExecTarget::ExecuteOnCpuRam
    );
}

#[test]
fn decision_branch_of_and_zero_byte_tie_break_cover_all_branches() {
    use super::splitter::ExpertSplitDecision;

    let synthetic = ExpertSplitDecision {
        layer_idx: 0,
        phase: InferencePhase::Decode,
        resident_gpu_experts: vec![1],
        gpu_pcie_prefetch_experts: vec![2],
        cpu_ram_experts: vec![3],
        remote_peer_experts: vec![4],
        estimated_cpu_branch_ms: 0.0,
        estimated_gpu_branch_ms: 0.0,
        estimated_step_ms: 0.0,
        branch_imbalance_ms: 0.0,
        thrash_fallback_triggered: false,
    };
    assert_eq!(synthetic.branch_of(1), Some(ExpertExecBranch::ResidentGpu));
    assert_eq!(
        synthetic.branch_of(2),
        Some(ExpertExecBranch::GpuPciePrefetch)
    );
    assert_eq!(synthetic.branch_of(3), Some(ExpertExecBranch::CpuRam));
    assert_eq!(synthetic.branch_of(4), Some(ExpertExecBranch::RemotePeer));
    assert_eq!(synthetic.branch_of(5), None);

    let mut zero_profile = OffloadCostProfile::pcie_gen3_x8_default();
    zero_profile.activation_bounce_base_ms = 0.0;
    zero_profile.activation_xfer_ms_per_token = 0.0;
    let mut splitter = RooflineExpertSplitter::new(zero_profile, OffloadMode::Auto);
    let zero_geom = sample_moe_geometry(0, 8, 0);
    let split = sample_layer_split(0, 0, 8);
    let dec = splitter
        .split_active_experts(&zero_geom, &split, &[0, 1], InferencePhase::Decode, None)
        .unwrap();
    assert_eq!(dec.cpu_ram_experts, vec![0, 1]);
    assert!(dec.gpu_pcie_prefetch_experts.is_empty());
}

#[test]
fn empirical_observed_latencies_shift_decode_from_cpu_to_gpu_and_sanitize() {
    let mut profile = OffloadCostProfile::pcie_gen3_x8_default();
    profile.observed_cpu_expert_ms = Some(1.85);
    profile.observed_gpu_h2d_plus_exec_ms = Some(0.42);
    assert!(profile.validate().is_ok());

    let geom = sample_moe_geometry(0, 64, 24 * 1024 * 1024);
    let split = sample_layer_split(0, 0, 64);
    let active = [1, 5, 9, 12, 20, 33, 44, 58];

    // Uncalibrated baseline routes most candidates to CPU.
    let mut uncalibrated = RooflineExpertSplitter::new(
        OffloadCostProfile::pcie_gen3_x8_default(),
        OffloadMode::Auto,
    );
    let baseline_dec = uncalibrated
        .split_active_experts(&geom, &split, &active, InferencePhase::Decode, None)
        .unwrap();
    assert!(baseline_dec.cpu_ram_experts.len() > baseline_dec.gpu_pcie_prefetch_experts.len());

    // Calibrated with T2 empirical values (CPU=1.85ms, GPU=0.42ms) prefers GPU execution.
    let mut calibrated = RooflineExpertSplitter::new(profile, OffloadMode::Auto);
    let calibrated_dec = calibrated
        .split_active_experts(&geom, &split, &active, InferencePhase::Decode, None)
        .unwrap();
    assert!(
        calibrated_dec.gpu_pcie_prefetch_experts.len() > calibrated_dec.cpu_ram_experts.len(),
        "expected GPU preference with empirical CPU=1.85ms vs GPU=0.42ms, got gpu={:?} cpu={:?}",
        calibrated_dec.gpu_pcie_prefetch_experts,
        calibrated_dec.cpu_ram_experts
    );

    // EWMA update & sanitization of adversarial observations.
    calibrated.observe_step_latencies(Some(f64::NAN), Some(-1.0));
    assert_eq!(calibrated.cost_profile().observed_cpu_expert_ms, Some(1.85));
    assert_eq!(
        calibrated.cost_profile().observed_gpu_h2d_plus_exec_ms,
        Some(0.42)
    );

    calibrated.observe_step_latencies(Some(2.25), Some(0.50));
    let updated_cpu = calibrated.cost_profile().observed_cpu_expert_ms.unwrap();
    let updated_gpu = calibrated
        .cost_profile()
        .observed_gpu_h2d_plus_exec_ms
        .unwrap();
    assert!(updated_cpu > 1.85 && updated_cpu < 2.25);
    assert!(updated_gpu > 0.42 && updated_gpu < 0.50);

    // Invalid profile validation rejects NaN/non-positive observed latencies.
    let mut bad_cpu = OffloadCostProfile::pcie_gen3_x8_default();
    bad_cpu.observed_cpu_expert_ms = Some(0.0);
    assert!(bad_cpu.validate().is_err());

    let mut bad_gpu = OffloadCostProfile::pcie_gen3_x8_default();
    bad_gpu.observed_gpu_h2d_plus_exec_ms = Some(f64::INFINITY);
    assert!(bad_gpu.validate().is_err());
}
