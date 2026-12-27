//! Unit tests for [`PhaseAwareOffloadScheduler`], offload-cliff cost model,
//! anti-thrashing circuit breaker, and dynamic placement extension seam.

use super::scheduler::{
    AntiThrashCircuitBreaker, DenseStaticPolicy, DynamicCachePolicyConfig, DynamicPlacementPolicy,
    InferencePhase, LayerHotnessHint, OffloadCostProfile, OffloadExecTarget, OffloadMode,
    PhaseAwareOffloadScheduler,
};

#[test]
fn offload_cliff_routes_decode_to_cpu_and_large_prefill_to_gpu_prefetch() {
    let profile = OffloadCostProfile::pcie_gen3_x8_default();
    let mut sched = PhaseAwareOffloadScheduler::new(profile, OffloadMode::Auto);
    let q4_layer_bytes = 200 * 1024 * 1024; // 200 MiB Q4_K_M layer

    // Resident GPU layer stays ResidentGpu across all phases.
    assert_eq!(
        sched.decide(
            0,
            true,
            InferencePhase::Prefill { tokens: 512 },
            q4_layer_bytes,
            None
        ),
        OffloadExecTarget::ResidentGpu
    );
    assert_eq!(
        sched.decide(
            0,
            true,
            InferencePhase::Verify { tokens: 4 },
            q4_layer_bytes,
            None
        ),
        OffloadExecTarget::ResidentGpu
    );
    assert_eq!(
        sched.decide(0, true, InferencePhase::Decode, q4_layer_bytes, None),
        OffloadExecTarget::ResidentGpu
    );

    // Offloaded layer: large prefill -> PrefetchToGpuPinned.
    assert_eq!(
        sched.decide(
            12,
            false,
            InferencePhase::Prefill { tokens: 512 },
            q4_layer_bytes,
            None
        ),
        OffloadExecTarget::PrefetchToGpuPinned
    );

    // Offloaded layer: decode (tokens == 1) -> ExecuteOnCpuRam (zero PCIe weight streaming).
    assert_eq!(
        sched.decide(12, false, InferencePhase::Decode, q4_layer_bytes, None),
        OffloadExecTarget::ExecuteOnCpuRam
    );
    assert_eq!(sched.phase_switches(), 1);

    // Offloaded layer: small Verify(4) -> ExecuteOnCpuRam; larger Verify(32) -> PrefetchToGpuPinned.
    assert_eq!(
        sched.decide(
            12,
            false,
            InferencePhase::Verify { tokens: 4 },
            q4_layer_bytes,
            None
        ),
        OffloadExecTarget::ExecuteOnCpuRam
    );
    assert_eq!(
        sched.decide(
            12,
            false,
            InferencePhase::Verify { tokens: 32 },
            q4_layer_bytes,
            None
        ),
        OffloadExecTarget::PrefetchToGpuPinned
    );
    assert_eq!(sched.phase_switches(), 2);
}

#[test]
fn hysteresis_prevents_ping_pong_at_exact_crossover() {
    let mut profile = OffloadCostProfile::pcie_gen3_x8_default();
    profile.hysteresis_margin_ms = 5.0;
    let layer_bytes = 200 * 1024 * 1024;

    let mut crossover_tok = None;
    for tok in 1..64 {
        let est = profile.estimate_costs(layer_bytes, tok);
        if (est.cpu_ram_ms - est.pcie_prefetch_ms).abs() < 4.0 {
            crossover_tok = Some(tok);
            break;
        }
    }
    let tok = crossover_tok.expect("crossover token exists within 1..64");

    let mut sched = PhaseAwareOffloadScheduler::new(profile, OffloadMode::Auto);
    assert_eq!(
        sched.decide(5, false, InferencePhase::Decode, layer_bytes, None),
        OffloadExecTarget::ExecuteOnCpuRam
    );
    assert_eq!(
        sched.decide(
            5,
            false,
            InferencePhase::Verify { tokens: tok },
            layer_bytes,
            None
        ),
        OffloadExecTarget::ExecuteOnCpuRam
    );
    assert_eq!(sched.phase_switches(), 0);
}

#[test]
fn offload_mode_overrides_and_parsing_work() {
    assert_eq!("auto".parse::<OffloadMode>().unwrap(), OffloadMode::Auto);
    assert_eq!(
        "always-cpu-ram".parse::<OffloadMode>().unwrap(),
        OffloadMode::AlwaysCpuRam
    );
    assert_eq!(
        "always_gpu_prefetch".parse::<OffloadMode>().unwrap(),
        OffloadMode::AlwaysGpuPrefetch
    );
    assert!("invalid-mode".parse::<OffloadMode>().is_err());
    assert_eq!(OffloadMode::Auto.to_string(), "auto");
    assert_eq!(OffloadMode::AlwaysCpuRam.to_string(), "always-cpu-ram");
    assert_eq!(
        OffloadMode::AlwaysGpuPrefetch.to_string(),
        "always-gpu-prefetch"
    );

    let profile = OffloadCostProfile::pcie_gen3_x8_default();
    let layer_bytes = 200 * 1024 * 1024;

    let mut cpu_sched = PhaseAwareOffloadScheduler::new(profile, OffloadMode::AlwaysCpuRam);
    assert_eq!(
        cpu_sched.decide(
            8,
            false,
            InferencePhase::Prefill { tokens: 512 },
            layer_bytes,
            None
        ),
        OffloadExecTarget::ExecuteOnCpuRam
    );

    let mut gpu_sched = PhaseAwareOffloadScheduler::new(profile, OffloadMode::AlwaysGpuPrefetch);
    assert_eq!(
        gpu_sched.decide(8, false, InferencePhase::Decode, layer_bytes, None),
        OffloadExecTarget::PrefetchToGpuPinned
    );
}

#[test]
fn cost_profile_rejects_and_sanitizes_adversarial_metrics() {
    let bad_values = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -5.0];
    for bad in bad_values {
        let mut p = OffloadCostProfile::pcie_gen3_x8_default();
        p.pcie_h2d_gbps = bad;
        assert!(p.validate().is_err());
        let sanitized = p.sanitize();
        assert!(sanitized.pcie_h2d_gbps.is_finite() && sanitized.pcie_h2d_gbps > 0.0);

        let mut p2 = OffloadCostProfile::pcie_gen3_x8_default();
        p2.host_ram_bw_gbps = bad;
        assert!(p2.validate().is_err());
        let s2 = p2.sanitize();
        assert!(s2.host_ram_bw_gbps.is_finite() && s2.host_ram_bw_gbps > 0.0);

        let mut p3 = OffloadCostProfile::pcie_gen3_x8_default();
        p3.gpu_compute_tflops = bad;
        assert!(p3.validate().is_err());

        let mut p4 = OffloadCostProfile::pcie_gen3_x8_default();
        p4.cpu_compute_tflops = bad;
        assert!(p4.validate().is_err());
    }

    let profile = OffloadCostProfile::pcie_gen3_x8_default();
    let est_zero = profile.estimate_costs(0, 0);
    assert!(est_zero.pcie_prefetch_ms.is_finite() && est_zero.cpu_ram_ms.is_finite());
    let est_max = profile.estimate_costs(u64::MAX, 1024);
    assert!(est_max.pcie_prefetch_ms.is_finite() && est_max.cpu_ram_ms.is_finite());
}

#[test]
fn anti_thrash_circuit_breaker_trips_on_undersized_cache_and_low_hit_rate() {
    let cfg = DynamicCachePolicyConfig::default();
    assert!(cfg.validate().is_ok());

    let small_breaker = AntiThrashCircuitBreaker::new(cfg, 0.05).unwrap();
    assert!(small_breaker.is_tripped());
    assert_eq!(small_breaker.thrash_fallbacks(), 1);

    let mut thrash_breaker = AntiThrashCircuitBreaker::new(cfg, 0.50).unwrap();
    assert!(!thrash_breaker.is_tripped());
    thrash_breaker.record_lookup(true);
    for _ in 0..1399 {
        thrash_breaker.record_lookup(false);
    }
    assert!(thrash_breaker.is_tripped());
    assert_eq!(thrash_breaker.thrash_fallbacks(), 1);

    let mut sched = PhaseAwareOffloadScheduler::new(
        OffloadCostProfile::pcie_gen3_x8_default(),
        OffloadMode::Auto,
    );
    assert_eq!(
        sched.decide_with_breaker(
            10,
            false,
            InferencePhase::Prefill { tokens: 512 },
            200 * 1024 * 1024,
            Some(&thrash_breaker),
            None,
        ),
        OffloadExecTarget::ExecuteOnCpuRam
    );

    let mut healthy_breaker = AntiThrashCircuitBreaker::new(cfg, 0.50).unwrap();
    for i in 0..100 {
        healthy_breaker.record_lookup(i % 10 != 0);
    }
    assert!(!healthy_breaker.is_tripped());
    assert_eq!(healthy_breaker.thrash_fallbacks(), 0);

    assert!(AntiThrashCircuitBreaker::new(cfg, f64::NAN).is_err());
    assert!(AntiThrashCircuitBreaker::new(cfg, -0.1).is_err());
    assert!(AntiThrashCircuitBreaker::new(cfg, 1.5).is_err());
}

#[test]
fn dynamic_placement_policy_extension_seam_works() {
    let policy = DenseStaticPolicy;
    assert_eq!(policy.name(), "dense-static");
    let hint = LayerHotnessHint {
        layer_idx: 4,
        hotness_score: 0.9,
        active_expert_fraction: 0.25,
    };
    assert_eq!(
        policy.adjust_target(
            4,
            InferencePhase::Decode,
            OffloadExecTarget::ExecuteOnCpuRam,
            Some(&hint),
        ),
        OffloadExecTarget::ExecuteOnCpuRam
    );

    struct AlwaysPrefetchHotPolicy;
    impl DynamicPlacementPolicy for AlwaysPrefetchHotPolicy {
        fn name(&self) -> &'static str {
            "hot-prefetch"
        }
        fn adjust_target(
            &self,
            _layer_idx: u16,
            _phase: InferencePhase,
            base_target: OffloadExecTarget,
            hint: Option<&LayerHotnessHint>,
        ) -> OffloadExecTarget {
            if hint.is_some_and(|h| h.hotness_score > 0.8)
                && base_target == OffloadExecTarget::ExecuteOnCpuRam
            {
                OffloadExecTarget::PrefetchToGpuPinned
            } else {
                base_target
            }
        }
    }

    let mut sched = PhaseAwareOffloadScheduler::new(
        OffloadCostProfile::pcie_gen3_x8_default(),
        OffloadMode::Auto,
    )
    .with_dynamic_policy(Box::new(AlwaysPrefetchHotPolicy));
    assert_eq!(
        sched.decide(
            4,
            false,
            InferencePhase::Decode,
            200 * 1024 * 1024,
            Some(&hint),
        ),
        OffloadExecTarget::PrefetchToGpuPinned
    );
}

#[test]
fn scheduler_validation_and_hysteresis_edge_branches() {
    let def_prof = OffloadCostProfile::default();
    assert!(def_prof.validate().is_ok());

    for bad in [f64::NAN, -0.5] {
        let mut p1 = def_prof;
        p1.activation_xfer_ms_per_token = bad;
        assert!(p1.validate().is_err());

        let mut p2 = def_prof;
        p2.activation_bounce_base_ms = bad;
        assert!(p2.validate().is_err());

        let mut p3 = def_prof;
        p3.hysteresis_margin_ms = bad;
        assert!(p3.validate().is_err());
    }

    for bad in [f64::NAN, -0.1, 1.5] {
        let c1 = DynamicCachePolicyConfig {
            min_viable_capacity_fraction: bad,
            ..DynamicCachePolicyConfig::default()
        };
        assert!(c1.validate().is_err());
        assert!(AntiThrashCircuitBreaker::new(c1, 0.5).is_err());

        let c2 = DynamicCachePolicyConfig {
            min_cache_hit_rate: bad,
            ..DynamicCachePolicyConfig::default()
        };
        assert!(c2.validate().is_err());
    }

    struct ForceResidentPolicy;
    impl DynamicPlacementPolicy for ForceResidentPolicy {
        fn name(&self) -> &'static str {
            "force-resident"
        }
        fn adjust_target(
            &self,
            _layer_idx: u16,
            _phase: InferencePhase,
            _base_target: OffloadExecTarget,
            _hint: Option<&LayerHotnessHint>,
        ) -> OffloadExecTarget {
            OffloadExecTarget::ResidentGpu
        }
    }
    let mut sched = PhaseAwareOffloadScheduler::new(def_prof, OffloadMode::Auto)
        .with_dynamic_policy(Box::new(ForceResidentPolicy));
    assert_eq!(sched.mode(), OffloadMode::Auto);
    assert_eq!(
        sched.decide(2, false, InferencePhase::Decode, 1024, None),
        OffloadExecTarget::ResidentGpu
    );
}
