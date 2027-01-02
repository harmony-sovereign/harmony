use super::placement_policy::{
    plan_prewarm_experts, ExpertPlacementPolicy, ExpertStepContext, LegacyStaticSplitPolicy,
    MoeVramPolicyKind, StepExpertBranch, VramFirstAdaptiveConfig, VramFirstAdaptivePolicy,
};
use super::vram_cache::{
    compute_expert_pool_budget, BoundedGpuExpertPool, ExpertCacheStore, ExpertCacheView,
};

const MIB: u64 = 1024 * 1024;

#[test]
fn policy_kind_parses_and_displays() {
    assert_eq!(
        "adaptive".parse::<MoeVramPolicyKind>(),
        Ok(MoeVramPolicyKind::Adaptive)
    );
    assert_eq!(
        "LEGACY".parse::<MoeVramPolicyKind>(),
        Ok(MoeVramPolicyKind::Legacy)
    );
    assert!("unknown".parse::<MoeVramPolicyKind>().is_err());
    assert_eq!(MoeVramPolicyKind::Adaptive.to_string(), "adaptive");
    assert_eq!(MoeVramPolicyKind::Legacy.to_string(), "legacy");
}

#[test]
fn t1_budget_replay_promotes_hot_high_index_experts_while_legacy_misses() {
    let pool_cap = compute_expert_pool_budget(7168 * MIB, 504 * MIB, 384 * MIB, 128 * MIB);
    assert_eq!(pool_cap, 6152 * MIB);
    let expert_bytes: u64 = 2_800_000;

    let mut adaptive_pool = BoundedGpuExpertPool::new(pool_cap);
    let mut adaptive = VramFirstAdaptivePolicy::new(VramFirstAdaptiveConfig::default());

    let mut legacy_pool = BoundedGpuExpertPool::new(pool_cap);
    let mut legacy = LegacyStaticSplitPolicy;

    let hot_experts: [u16; 8] = [90, 95, 100, 105, 110, 115, 120, 125];
    let mut adaptive_hits_after_warmup = 0usize;
    let mut legacy_hits_on_hot = 0usize;

    for step in 0..150usize {
        for layer_idx in 0..28u16 {
            let ctx = ExpertStepContext {
                layer_idx,
                num_experts: 128,
                seq_len: 1,
                routed_experts: &hot_experts,
                single_expert_bytes: expert_bytes,
                legacy_resident_cutoff: 87,
            };

            let a_plan = adaptive.decide_step(&ctx, &adaptive_pool);
            if step >= 10 {
                adaptive_hits_after_warmup += a_plan.resident_hits;
            }
            for &e in &a_plan.promote_experts {
                adaptive_pool.insert_gpu_within_budget(layer_idx, e, (), expert_bytes);
                adaptive_pool.set_resident_ewma(layer_idx, e, adaptive.ewma_score(layer_idx, e));
            }
            for &e in &hot_experts {
                if a_plan.branch_of(e) == Some(StepExpertBranch::GpuResident) {
                    let _ = adaptive_pool.get_gpu(layer_idx, e);
                }
            }
            assert!(adaptive_pool.used_bytes() <= pool_cap);

            let l_plan = legacy.decide_step(&ctx, &legacy_pool);
            legacy_hits_on_hot += l_plan.resident_hits;
            for &e in &l_plan.promote_experts {
                legacy_pool.insert_gpu_within_budget(layer_idx, e, (), expert_bytes);
            }
        }
    }

    assert_eq!(legacy_hits_on_hot, 0);
    let total_post_warmup = 140 * 28 * hot_experts.len();
    assert!(
        adaptive_hits_after_warmup * 100 / total_post_warmup >= 95,
        "expected >=95% GPU hit rate after warmup, got {adaptive_hits_after_warmup}/{total_post_warmup}"
    );
}

#[test]
fn t2_budget_replay_enforces_ceiling_hysteresis_and_cooldown() {
    let expert_bytes = 3 * MIB;
    let mut pool = BoundedGpuExpertPool::new(6 * MIB);
    let mut policy = VramFirstAdaptivePolicy::new(VramFirstAdaptiveConfig {
        max_promotions_per_layer_step: 2,
        hysteresis_ratio: 1.25,
        cooldown_steps: 16,
        ..VramFirstAdaptiveConfig::default()
    });

    for _ in 0..20 {
        let ctx = ExpertStepContext {
            layer_idx: 0,
            num_experts: 128,
            seq_len: 1,
            routed_experts: &[1, 2],
            single_expert_bytes: expert_bytes,
            legacy_resident_cutoff: 64,
        };
        let plan = policy.decide_step(&ctx, &pool);
        for &e in &plan.promote_experts {
            pool.insert_gpu_within_budget(0, e, (), expert_bytes);
        }
        for &e in &[1u16, 2] {
            let _ = pool.get_gpu(0, e);
            pool.set_resident_ewma(0, e, policy.ewma_score(0, e));
        }
    }
    assert_eq!(pool.entry_count(), 2);

    let cold_ctx = ExpertStepContext {
        layer_idx: 0,
        num_experts: 128,
        seq_len: 1,
        routed_experts: &[3],
        single_expert_bytes: expert_bytes,
        legacy_resident_cutoff: 64,
    };
    let cold_plan = policy.decide_step(&cold_ctx, &pool);
    assert!(cold_plan.promote_experts.is_empty());
    assert_eq!(cold_plan.branch_of(3), Some(StepExpertBranch::CpuRam));
    assert_eq!(pool.stats().evictions, 0);
}

#[test]
fn prefill_promotes_above_reserve_then_uses_transient_scratch_below_reserve() {
    let expert_bytes = 3 * MIB;
    let reserve = 6 * MIB;
    let mut pool = BoundedGpuExpertPool::new(12 * MIB);
    let mut policy = VramFirstAdaptivePolicy::new(VramFirstAdaptiveConfig {
        prefill_threshold: 2,
        prefill_scratch_reserve_bytes: reserve,
        max_promotions_per_layer_step: 2,
        ..VramFirstAdaptiveConfig::default()
    });

    let prefill_ctx = ExpertStepContext {
        layer_idx: 0,
        num_experts: 8,
        seq_len: 8,
        routed_experts: &[1, 2],
        single_expert_bytes: expert_bytes,
        legacy_resident_cutoff: 4,
    };
    let p1 = policy.decide_step(&prefill_ctx, &pool);
    assert_eq!(p1.branch_of(1), Some(StepExpertBranch::GpuPromote));
    assert_eq!(p1.branch_of(2), Some(StepExpertBranch::GpuPromote));
    for &e in &p1.promote_experts {
        pool.insert_gpu_within_budget(0, e, (), expert_bytes);
    }

    let prefill_ctx2 = ExpertStepContext {
        layer_idx: 0,
        num_experts: 8,
        seq_len: 8,
        routed_experts: &[3],
        single_expert_bytes: expert_bytes,
        legacy_resident_cutoff: 4,
    };
    let p2 = policy.decide_step(&prefill_ctx2, &pool);
    assert_eq!(p2.branch_of(3), Some(StepExpertBranch::GpuTransientScratch));
    assert!(p2.promote_experts.is_empty());
}

#[test]
fn adaptive_policy_decays_unrouted_and_deduplicates_routed_experts() {
    let mut policy = VramFirstAdaptivePolicy::new(VramFirstAdaptiveConfig {
        ewma_decay: 0.25,
        ..VramFirstAdaptiveConfig::default()
    });
    let pool: BoundedGpuExpertPool<()> = BoundedGpuExpertPool::new(64 * MIB);
    let ctx = ExpertStepContext {
        layer_idx: 1,
        num_experts: 8,
        seq_len: 1,
        routed_experts: &[4, 4, 4],
        single_expert_bytes: MIB,
        legacy_resident_cutoff: 2,
    };
    let _ = policy.decide_step(&ctx, &pool);
    assert!((policy.ewma_score(1, 4) - 0.25).abs() < 1e-9);

    let _ = policy.decide_step(
        &ExpertStepContext {
            routed_experts: &[5],
            ..ctx
        },
        &pool,
    );
    assert!((policy.ewma_score(1, 4) - 0.1875).abs() < 1e-9);
}

#[test]
fn hysteresis_cap_allows_replacement_after_victim_cools_from_deadlock_zone() {
    let expert_bytes = 3 * MIB;
    let mut pool = BoundedGpuExpertPool::new(6 * MIB);
    let mut policy = VramFirstAdaptivePolicy::new(VramFirstAdaptiveConfig {
        ewma_decay: 0.25,
        max_promotions_per_layer_step: 1,
        hysteresis_ratio: 1.25,
        cooldown_steps: 1,
        ..VramFirstAdaptiveConfig::default()
    });

    pool.insert_gpu_within_budget(0, 1, (), expert_bytes);
    pool.insert_gpu_within_budget(0, 2, (), expert_bytes);
    pool.set_resident_ewma(0, 1, 0.9);
    pool.set_resident_ewma(0, 2, 0.9);

    for _ in 0..12 {
        let _ = policy.decide_step(
            &ExpertStepContext {
                layer_idx: 0,
                num_experts: 8,
                seq_len: 1,
                routed_experts: &[3],
                single_expert_bytes: expert_bytes,
                legacy_resident_cutoff: 2,
            },
            &pool,
        );
    }
    let promote = policy.decide_step(
        &ExpertStepContext {
            layer_idx: 0,
            num_experts: 8,
            seq_len: 1,
            routed_experts: &[3],
            single_expert_bytes: expert_bytes,
            legacy_resident_cutoff: 2,
        },
        &pool,
    );
    assert_eq!(promote.branch_of(3), Some(StepExpertBranch::GpuPromote));
}

#[test]
fn prewarm_plan_respects_zero_default_and_distributes_evenly() {
    assert!(plan_prewarm_experts(28, 128, 3 * MIB, 0).is_empty());
    let plan = plan_prewarm_experts(4, 128, 10 * MIB, 65 * MIB);
    assert_eq!(plan.len(), 6);
    assert_eq!(plan[0].layer_idx, 0);
    assert_eq!(plan[1].layer_idx, 1);
    assert_eq!(plan[2].layer_idx, 2);
    assert_eq!(plan[3].layer_idx, 3);
    assert_eq!(plan[4].layer_idx, 0);
    assert_eq!(plan[5].layer_idx, 1);
}

#[test]
fn adaptive_hysteresis_evicts_cold_victim_for_hotter_candidate_and_legacy_promotes_below_cutoff() {
    let expert_bytes = 3 * MIB;
    let mut pool = BoundedGpuExpertPool::new(6 * MIB);
    let mut adaptive = VramFirstAdaptivePolicy::new(VramFirstAdaptiveConfig {
        max_promotions_per_layer_step: 2,
        min_promotion_ewma: 0.4,
        hysteresis_ratio: 1.25,
        cooldown_steps: 2,
        ewma_decay: f64::NAN,
        ..VramFirstAdaptiveConfig::default()
    });
    assert_eq!(adaptive.name(), "adaptive");

    let step1 = adaptive.decide_step(
        &ExpertStepContext {
            layer_idx: 0,
            num_experts: 128,
            seq_len: 1,
            routed_experts: &[1],
            single_expert_bytes: expert_bytes,
            legacy_resident_cutoff: 64,
        },
        &pool,
    );
    assert_eq!(step1.branch_of(1), Some(StepExpertBranch::CpuRam));

    pool.insert_gpu_within_budget(0, 1, (), expert_bytes);
    pool.set_resident_ewma(0, 1, 0.10);
    pool.insert_gpu_within_budget(0, 2, (), expert_bytes);
    pool.set_resident_ewma(0, 2, 0.10);

    for _ in 0..3 {
        let plan = adaptive.decide_step(
            &ExpertStepContext {
                layer_idx: 0,
                num_experts: 128,
                seq_len: 1,
                routed_experts: &[3],
                single_expert_bytes: expert_bytes,
                legacy_resident_cutoff: 64,
            },
            &pool,
        );
        if let Some(StepExpertBranch::GpuPromote) = plan.branch_of(3) {
            pool.insert_gpu_within_budget(0, 3, (), expert_bytes);
        }
    }
    assert!(pool.contains_gpu(0, 3));
    assert_eq!(pool.stats().evictions, 1);

    let mut legacy = LegacyStaticSplitPolicy;
    assert_eq!(legacy.name(), "legacy");
    let mut legacy_pool = BoundedGpuExpertPool::new(10 * MIB);
    let l1 = legacy.decide_step(
        &ExpertStepContext {
            layer_idx: 0,
            num_experts: 128,
            seq_len: 1,
            routed_experts: &[10, 90],
            single_expert_bytes: expert_bytes,
            legacy_resident_cutoff: 64,
        },
        &legacy_pool,
    );
    assert_eq!(l1.branch_of(10), Some(StepExpertBranch::GpuPromote));
    assert_eq!(l1.branch_of(90), Some(StepExpertBranch::CpuRam));
    legacy_pool.insert_gpu_within_budget(0, 10, (), expert_bytes);

    let l2 = legacy.decide_step(
        &ExpertStepContext {
            layer_idx: 0,
            num_experts: 128,
            seq_len: 1,
            routed_experts: &[10, 90],
            single_expert_bytes: expert_bytes,
            legacy_resident_cutoff: 64,
        },
        &legacy_pool,
    );
    assert_eq!(l2.branch_of(10), Some(StepExpertBranch::GpuResident));
    assert_eq!(l2.resident_hits, 1);
}
