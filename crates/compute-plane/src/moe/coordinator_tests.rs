//! TDD tests for `M7.3` deterministic routing-order merge, dual micro-batch
//! coordinator, per-device ring isolation, and `M2`/`M5` KV rollback compatibility.

use super::coordinator::{
    merge_expert_outputs, DualMicroBatchCoordinator, ExpertContribution, ExpertOutputAccumulator,
    DEFAULT_MAX_MERGE_SCRATCH_BYTES,
};
use super::{ExpertExecBranch, ExpertSplitDecision, MoeError};
use crate::kv_pool::KvCachePool;
use crate::offload::{InferencePhase, MAX_STAGING_RING_SLOTS};
use protocol::moe::MoeLayerGeometry;
use protocol::{KvCacheConfig, KvCacheDType};
use std::collections::HashSet;

fn test_moe_geometry(layer_idx: u16, num_experts: u16, top_k: u16) -> MoeLayerGeometry {
    MoeLayerGeometry {
        layer_idx,
        num_experts,
        top_k,
        num_shared_experts: 1,
        expert_intermediate_size: 128,
        hot_trunk_bytes: 1024 * 1024,
        router_gate_bytes: 64 * 1024,
        shared_expert_bytes: 256 * 1024,
        routed_experts_total_bytes: (num_experts as u64) * 512 * 1024,
        single_expert_bytes: 512 * 1024,
        packed_3d_experts: true,
    }
}

fn dense_geometry(layer_idx: u16) -> MoeLayerGeometry {
    MoeLayerGeometry {
        layer_idx,
        num_experts: 0,
        top_k: 0,
        num_shared_experts: 0,
        expert_intermediate_size: 0,
        hot_trunk_bytes: 1024 * 1024,
        router_gate_bytes: 0,
        shared_expert_bytes: 0,
        routed_experts_total_bytes: 0,
        single_expert_bytes: 0,
        packed_3d_experts: false,
    }
}

#[test]
fn placement_invariance_100_permutations_bit_exact() {
    let geom = test_moe_geometry(3, 16, 4);
    let num_tokens = 3;
    let hidden_dim = 8;

    let mut base_contributions = Vec::new();
    let branches = [
        ExpertExecBranch::ResidentGpu,
        ExpertExecBranch::GpuPciePrefetch,
        ExpertExecBranch::CpuRam,
        ExpertExecBranch::RemotePeer,
    ];
    for t in 0..num_tokens {
        for r in 0..4u16 {
            let expert_id = ((t as u16) * 3 + r * 2 + 1) % 16;
            let weight = 0.125 * ((r + 1) as f32) + 0.01 * (t as f32);
            let output: Vec<f32> = (0..hidden_dim)
                .map(|d| {
                    ((t + 1) as f32) * 0.37 - ((expert_id + 1) as f32) * 0.11
                        + ((d + 1) as f32) * 0.019
                })
                .collect();
            base_contributions.push(ExpertContribution {
                token_idx: t,
                router_rank: r,
                expert_id,
                branch: branches[(t + r as usize) % branches.len()],
                weight,
                output,
            });
        }
    }

    let baseline = merge_expert_outputs(
        &geom,
        num_tokens,
        hidden_dim,
        DEFAULT_MAX_MERGE_SCRATCH_BYTES,
        base_contributions.clone(),
    )
    .expect("baseline merge must succeed");
    let baseline_bits: Vec<u32> = baseline.iter().map(|v| v.to_bits()).collect();

    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    for perm in 0..100 {
        let mut shuffled = base_contributions.clone();
        for i in (1..shuffled.len()).rev() {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = (seed as usize) % (i + 1);
            shuffled.swap(i, j);
        }
        for (idx, item) in shuffled.iter_mut().enumerate() {
            item.branch = branches[(idx + perm) % branches.len()];
        }
        let merged = merge_expert_outputs(
            &geom,
            num_tokens,
            hidden_dim,
            DEFAULT_MAX_MERGE_SCRATCH_BYTES,
            shuffled,
        )
        .expect("permuted merge must succeed");
        let merged_bits: Vec<u32> = merged.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            merged_bits, baseline_bits,
            "permutation {perm} diverged from canonical bit-exact output"
        );
    }
}

#[test]
fn adversarial_merge_inputs_return_typed_errors() {
    let geom = test_moe_geometry(0, 8, 2);

    // Overflow & budget rejections
    assert!(matches!(
        ExpertOutputAccumulator::new(&geom, usize::MAX, 64, DEFAULT_MAX_MERGE_SCRATCH_BYTES),
        Err(MoeError::Budget(_))
    ));
    assert!(matches!(
        ExpertOutputAccumulator::new(&geom, 16, usize::MAX, DEFAULT_MAX_MERGE_SCRATCH_BYTES),
        Err(MoeError::Budget(_))
    ));
    assert!(matches!(
        ExpertOutputAccumulator::new(&geom, 4, 16, 16),
        Err(MoeError::Budget(_))
    ));

    // Zero tokens / zero hidden_dim
    assert!(matches!(
        ExpertOutputAccumulator::new(&geom, 0, 8, DEFAULT_MAX_MERGE_SCRATCH_BYTES),
        Err(MoeError::Execution(_))
    ));
    assert!(matches!(
        ExpertOutputAccumulator::new(&geom, 4, 0, DEFAULT_MAX_MERGE_SCRATCH_BYTES),
        Err(MoeError::Execution(_))
    ));

    // Empty contribution set
    assert!(matches!(
        merge_expert_outputs(&geom, 1, 4, DEFAULT_MAX_MERGE_SCRATCH_BYTES, Vec::new()),
        Err(MoeError::InvalidRouting { .. })
    ));

    // NaN, Inf, -Inf, negative weights
    for bad_w in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01] {
        let mut acc =
            ExpertOutputAccumulator::new(&geom, 1, 4, DEFAULT_MAX_MERGE_SCRATCH_BYTES).unwrap();
        let res = acc.push(ExpertContribution {
            token_idx: 0,
            router_rank: 0,
            expert_id: 0,
            branch: ExpertExecBranch::CpuRam,
            weight: bad_w,
            output: vec![1.0; 4],
        });
        assert!(matches!(res, Err(MoeError::InvalidRouting { .. })));
    }

    // Zero-sum top-k weights
    let zero_sum = vec![
        ExpertContribution {
            token_idx: 0,
            router_rank: 0,
            expert_id: 1,
            branch: ExpertExecBranch::ResidentGpu,
            weight: 0.0,
            output: vec![1.0; 4],
        },
        ExpertContribution {
            token_idx: 0,
            router_rank: 1,
            expert_id: 2,
            branch: ExpertExecBranch::CpuRam,
            weight: 0.0,
            output: vec![2.0; 4],
        },
    ];
    assert!(matches!(
        merge_expert_outputs(&geom, 1, 4, DEFAULT_MAX_MERGE_SCRATCH_BYTES, zero_sum),
        Err(MoeError::InvalidRouting { .. })
    ));

    // Mismatched hidden_dim
    let mut acc =
        ExpertOutputAccumulator::new(&geom, 2, 4, DEFAULT_MAX_MERGE_SCRATCH_BYTES).unwrap();
    assert!(matches!(
        acc.push(ExpertContribution {
            token_idx: 0,
            router_rank: 0,
            expert_id: 0,
            branch: ExpertExecBranch::ResidentGpu,
            weight: 0.5,
            output: vec![1.0; 3],
        }),
        Err(MoeError::InvalidRouting { .. })
    ));

    // Non-finite output element
    assert!(matches!(
        acc.push(ExpertContribution {
            token_idx: 0,
            router_rank: 0,
            expert_id: 0,
            branch: ExpertExecBranch::ResidentGpu,
            weight: 0.5,
            output: vec![1.0, f32::NAN, 0.0, 0.0],
        }),
        Err(MoeError::InvalidRouting { .. })
    ));

    // Out-of-range expert_id, router_rank, token_idx
    assert!(matches!(
        acc.push(ExpertContribution {
            token_idx: 0,
            router_rank: 0,
            expert_id: 8,
            branch: ExpertExecBranch::ResidentGpu,
            weight: 0.5,
            output: vec![1.0; 4],
        }),
        Err(MoeError::InvalidRouting { .. })
    ));
    assert!(matches!(
        acc.push(ExpertContribution {
            token_idx: 0,
            router_rank: 2,
            expert_id: 0,
            branch: ExpertExecBranch::ResidentGpu,
            weight: 0.5,
            output: vec![1.0; 4],
        }),
        Err(MoeError::InvalidRouting { .. })
    ));
    assert!(matches!(
        acc.push(ExpertContribution {
            token_idx: 2,
            router_rank: 0,
            expert_id: 0,
            branch: ExpertExecBranch::ResidentGpu,
            weight: 0.5,
            output: vec![1.0; 4],
        }),
        Err(MoeError::InvalidRouting { .. })
    ));

    // Duplicate (token_idx, expert_id) and duplicate (token_idx, router_rank)
    acc.push(ExpertContribution {
        token_idx: 0,
        router_rank: 0,
        expert_id: 3,
        branch: ExpertExecBranch::ResidentGpu,
        weight: 0.5,
        output: vec![1.0; 4],
    })
    .unwrap();
    assert!(matches!(
        acc.push(ExpertContribution {
            token_idx: 0,
            router_rank: 1,
            expert_id: 3,
            branch: ExpertExecBranch::CpuRam,
            weight: 0.5,
            output: vec![1.0; 4],
        }),
        Err(MoeError::InvalidRouting { .. })
    ));
    assert!(matches!(
        acc.push(ExpertContribution {
            token_idx: 0,
            router_rank: 0,
            expert_id: 4,
            branch: ExpertExecBranch::CpuRam,
            weight: 0.5,
            output: vec![1.0; 4],
        }),
        Err(MoeError::InvalidRouting { .. })
    ));
}

#[test]
fn zeroization_fixed_capacity_and_no_reallocation() {
    let geom = test_moe_geometry(1, 8, 2);
    let mut acc =
        ExpertOutputAccumulator::new(&geom, 4, 6, DEFAULT_MAX_MERGE_SCRATCH_BYTES).unwrap();
    let ptr_before = acc.scratch_buffer_ptr();
    assert!(acc.is_scratch_zeroed());

    for t in 0..3 {
        acc.push(ExpertContribution {
            token_idx: t,
            router_rank: 0,
            expert_id: 1,
            branch: ExpertExecBranch::ResidentGpu,
            weight: 0.75,
            output: vec![2.0; 6],
        })
        .unwrap();
        acc.push(ExpertContribution {
            token_idx: t,
            router_rank: 1,
            expert_id: 2,
            branch: ExpertExecBranch::CpuRam,
            weight: 0.25,
            output: vec![4.0; 6],
        })
        .unwrap();
    }
    let out = acc.finalize(3).unwrap();
    assert_eq!(out.len(), 18);
    assert!((out[0] - 2.5).abs() < 1e-6);
    assert_eq!(acc.scratch_buffer_ptr(), ptr_before);
    assert!(!acc.is_scratch_zeroed());

    // Truncate to token 1: tail [1..4) must be zeroized while [0..1) stays intact.
    acc.truncate_to(1);
    assert_eq!(acc.contribution_count(), 2);
    assert!(acc.scratch_slice()[6..].iter().all(|&v| v == 0.0));
    assert!(acc.scratch_slice()[..6].iter().any(|&v| v != 0.0));

    // Reset wipes all scratch bytes without reallocation.
    acc.reset();
    assert_eq!(acc.contribution_count(), 0);
    assert_eq!(acc.scratch_buffer_ptr(), ptr_before);
    assert!(acc.is_scratch_zeroed());

    // Drop inspection helper confirms zeroization on drop.
    acc.push(ExpertContribution {
        token_idx: 0,
        router_rank: 0,
        expert_id: 0,
        branch: ExpertExecBranch::ResidentGpu,
        weight: 1.0,
        output: vec![9.0; 6],
    })
    .unwrap();
    let _ = acc.finalize(1).unwrap();
    assert!(acc.drop_and_verify_zeroized());
}

#[test]
fn n_gpu_coordinator_isolation_and_micro_batch_splitting() {
    let geom = test_moe_geometry(2, 16, 4);

    for bad_slots in [0, 1, MAX_STAGING_RING_SLOTS + 1] {
        assert!(DualMicroBatchCoordinator::new(
            "gpu-bad",
            &geom,
            8,
            4,
            bad_slots,
            1024,
            32 * 1024,
            DEFAULT_MAX_MERGE_SCRATCH_BYTES,
        )
        .is_err());
    }

    assert_eq!(
        DualMicroBatchCoordinator::split_micro_batches(InferencePhase::Decode)
            .iter()
            .map(|r| (r.start_token, r.end_token))
            .collect::<Vec<_>>(),
        vec![(0, 1)]
    );
    assert_eq!(
        DualMicroBatchCoordinator::split_micro_batches(InferencePhase::Prefill { tokens: 1 })
            .iter()
            .map(|r| (r.start_token, r.end_token))
            .collect::<Vec<_>>(),
        vec![(0, 1)]
    );
    assert_eq!(
        DualMicroBatchCoordinator::split_micro_batches(InferencePhase::Prefill { tokens: 2 })
            .iter()
            .map(|r| (r.start_token, r.end_token))
            .collect::<Vec<_>>(),
        vec![(0, 1), (1, 2)]
    );
    assert_eq!(
        DualMicroBatchCoordinator::split_micro_batches(InferencePhase::Verify { tokens: 3 })
            .iter()
            .map(|r| (r.start_token, r.end_token))
            .collect::<Vec<_>>(),
        vec![(0, 2), (2, 3)]
    );
    assert_eq!(
        DualMicroBatchCoordinator::split_micro_batches(InferencePhase::Prefill { tokens: 7 })
            .iter()
            .map(|r| (r.start_token, r.end_token))
            .collect::<Vec<_>>(),
        vec![(0, 4), (4, 7)]
    );

    for device_count in [1usize, 4, 10] {
        let mut all_ptrs = HashSet::new();
        let mut coordinators = Vec::with_capacity(device_count);
        for d in 0..device_count {
            let ring_slots = 2 + (d % 3);
            let coord = DualMicroBatchCoordinator::new(
                format!("gpu-{d}"),
                &geom,
                8,
                4,
                ring_slots,
                1024,
                8192,
                DEFAULT_MAX_MERGE_SCRATCH_BYTES,
            )
            .unwrap();
            assert_eq!(coord.ring_slots(), ring_slots);
            for ptr in coord.slot_buffer_ptrs() {
                assert!(
                    all_ptrs.insert(ptr),
                    "cross-device pointer aliasing detected at device {d}"
                );
            }
            coordinators.push(coord);
        }

        let decision = ExpertSplitDecision {
            layer_idx: 2,
            phase: InferencePhase::Verify { tokens: 3 },
            resident_gpu_experts: vec![0],
            gpu_pcie_prefetch_experts: vec![3, 5],
            cpu_ram_experts: vec![7],
            remote_peer_experts: vec![11],
            estimated_cpu_branch_ms: 1.0,
            estimated_gpu_branch_ms: 1.0,
            estimated_step_ms: 1.0,
            branch_imbalance_ms: 0.0,
            thrash_fallback_triggered: false,
        };
        let out = coordinators[0]
            .execute_layer_step(
                &geom,
                &decision,
                &|exp_id, slot| {
                    slot.write_bounce_bytes(&[exp_id as u8; 16])
                        .map_err(|e| MoeError::Execution(e.to_string()))
                },
                |mb, branch, experts| {
                    let mut out = Vec::new();
                    for t in mb.start_token..mb.end_token {
                        for &eid in experts {
                            let rank = match eid {
                                0 => 0,
                                3 => 1,
                                5 => 2,
                                7 => 3,
                                _ => 0,
                            };
                            if eid == 11 {
                                continue;
                            }
                            out.push(ExpertContribution {
                                token_idx: t,
                                router_rank: rank,
                                expert_id: eid,
                                branch,
                                weight: 0.25,
                                output: vec![(eid + 1) as f32; 4],
                            });
                        }
                    }
                    Ok(out)
                },
            )
            .unwrap();
        assert_eq!(out.len(), 12);
        for &val in &out {
            assert!((val - 4.75).abs() < 1e-6);
        }
        assert!(coordinators[0].total_h2d_transfers() >= 4);
    }
}

#[test]
fn m2_m5_kv_rollback_across_f16_q8_0_q4_0_and_zeroized_tail() {
    let geom = test_moe_geometry(0, 8, 2);
    let num_layers = 2;
    let num_kv_heads = 2;
    let head_dim = 32;

    for (k_dt, v_dt) in [
        (KvCacheDType::F16, KvCacheDType::F16),
        (KvCacheDType::Q8_0, KvCacheDType::Q8_0),
        (KvCacheDType::Q4_0, KvCacheDType::Q4_0),
    ] {
        let cfg = KvCacheConfig {
            cache_type_k: k_dt,
            cache_type_v: v_dt,
            max_bytes: 4 * 1024 * 1024,
            max_tokens: 128,
        };
        let mut ref_pool =
            KvCachePool::new("gpu-0", num_layers, num_kv_heads, head_dim, cfg, 2).unwrap();
        let mut spec_pool =
            KvCachePool::new("gpu-0", num_layers, num_kv_heads, head_dim, cfg, 2).unwrap();

        let sid_ref = 100u64;
        let sid_spec = 200u64;
        let kv_len = num_kv_heads * head_dim;

        for pos in 0..35 {
            let k: Vec<f32> = (0..kv_len).map(|i| ((pos + i) % 17) as f32 * 0.1).collect();
            let v: Vec<f32> = (0..kv_len).map(|i| ((pos + i) % 13) as f32 * 0.2).collect();
            for l in 0..num_layers {
                ref_pool.append_token_kv(sid_ref, l, pos, &k, &v).unwrap();
                spec_pool.append_token_kv(sid_spec, l, pos, &k, &v).unwrap();
            }
        }
        ref_pool.commit_session_len(sid_ref, 35).unwrap();
        spec_pool.commit_session_len(sid_spec, 35).unwrap();

        for pos in 35..41 {
            let k: Vec<f32> = (0..kv_len)
                .map(|i| ((pos + i) % 19) as f32 * 0.15)
                .collect();
            let v: Vec<f32> = (0..kv_len)
                .map(|i| ((pos + i) % 11) as f32 * 0.25)
                .collect();
            for l in 0..num_layers {
                spec_pool.append_token_kv(sid_spec, l, pos, &k, &v).unwrap();
                if pos < 37 {
                    ref_pool.append_token_kv(sid_ref, l, pos, &k, &v).unwrap();
                }
            }
        }
        ref_pool.commit_session_len(sid_ref, 37).unwrap();
        spec_pool.commit_session_len(sid_spec, 41).unwrap();

        let mut coord = DualMicroBatchCoordinator::new(
            "gpu-0",
            &geom,
            8,
            4,
            2,
            1024,
            8192,
            DEFAULT_MAX_MERGE_SCRATCH_BYTES,
        )
        .unwrap();

        let decision = ExpertSplitDecision {
            layer_idx: 0,
            phase: InferencePhase::Verify { tokens: 6 },
            resident_gpu_experts: vec![0, 1],
            gpu_pcie_prefetch_experts: vec![],
            cpu_ram_experts: vec![],
            remote_peer_experts: vec![],
            estimated_cpu_branch_ms: 0.0,
            estimated_gpu_branch_ms: 1.0,
            estimated_step_ms: 1.0,
            branch_imbalance_ms: 1.0,
            thrash_fallback_triggered: false,
        };
        let _ = coord
            .execute_layer_step(&geom, &decision, &|_, _| Ok(()), |mb, branch, experts| {
                let mut out = Vec::new();
                for t in mb.start_token..mb.end_token {
                    for (r, &eid) in experts.iter().enumerate() {
                        out.push(ExpertContribution {
                            token_idx: t,
                            router_rank: r as u16,
                            expert_id: eid,
                            branch,
                            weight: 0.5,
                            output: vec![(t + 1) as f32; 4],
                        });
                    }
                }
                Ok(out)
            })
            .unwrap();

        coord
            .rollback_verify_step(&mut spec_pool, sid_spec, 37, 35)
            .unwrap();
        assert_eq!(spec_pool.session_len(sid_spec), 37);
        assert!(coord.accumulator().scratch_slice()[8..]
            .iter()
            .all(|&v| v == 0.0));

        let next_k: Vec<f32> = (0..kv_len).map(|i| (i % 7) as f32 * 0.3).collect();
        let next_v: Vec<f32> = (0..kv_len).map(|i| (i % 5) as f32 * 0.4).collect();
        for l in 0..num_layers {
            ref_pool
                .append_token_kv(sid_ref, l, 37, &next_k, &next_v)
                .unwrap();
            spec_pool
                .append_token_kv(sid_spec, l, 37, &next_k, &next_v)
                .unwrap();
        }
        ref_pool.commit_session_len(sid_ref, 38).unwrap();
        spec_pool.commit_session_len(sid_spec, 38).unwrap();

        for l in 0..num_layers {
            let mut k_ref = vec![0.0f32; 38 * kv_len];
            let mut v_ref = vec![0.0f32; 38 * kv_len];
            let mut k_spec = vec![0.0f32; 38 * kv_len];
            let mut v_spec = vec![0.0f32; 38 * kv_len];
            ref_pool
                .read_kv_range(sid_ref, l, 0, 38, &mut k_ref, &mut v_ref)
                .unwrap();
            spec_pool
                .read_kv_range(sid_spec, l, 0, 38, &mut k_spec, &mut v_spec)
                .unwrap();
            assert_eq!(k_ref, k_spec);
            assert_eq!(v_ref, v_spec);
        }
    }
}

#[test]
fn dense_layer_bypass_is_zero_overhead_noop() {
    let dense = dense_geometry(0);
    let moe = test_moe_geometry(0, 8, 2);
    let mut coord = DualMicroBatchCoordinator::new(
        "gpu-0",
        &moe,
        4,
        4,
        2,
        1024,
        8192,
        DEFAULT_MAX_MERGE_SCRATCH_BYTES,
    )
    .unwrap();
    let decision = ExpertSplitDecision {
        layer_idx: 0,
        phase: InferencePhase::Decode,
        resident_gpu_experts: vec![],
        gpu_pcie_prefetch_experts: vec![],
        cpu_ram_experts: vec![],
        remote_peer_experts: vec![],
        estimated_cpu_branch_ms: 0.0,
        estimated_gpu_branch_ms: 0.0,
        estimated_step_ms: 0.0,
        branch_imbalance_ms: 0.0,
        thrash_fallback_triggered: false,
    };
    let called = std::sync::atomic::AtomicBool::new(false);
    let out = coord
        .execute_layer_step(
            &dense,
            &decision,
            &|_, _| {
                called.store(true, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            },
            |_, _, _| {
                called.store(true, std::sync::atomic::Ordering::Relaxed);
                Ok(Vec::new())
            },
        )
        .unwrap();
    assert!(out.is_empty());
    assert!(!called.load(std::sync::atomic::Ordering::Relaxed));
}

#[test]
fn coordinator_edge_cases_and_accessors() {
    let geom = test_moe_geometry(4, 8, 2);
    let mut acc =
        ExpertOutputAccumulator::new(&geom, 2, 4, DEFAULT_MAX_MERGE_SCRATCH_BYTES).unwrap();
    assert_eq!(acc.layer_idx(), 4);
    assert_eq!(acc.max_tokens(), 2);
    assert_eq!(acc.hidden_dim(), 4);

    // Zero-valued outputs with positive weights: merged_scratch is 0, weight_sums is non-zero.
    acc.push(ExpertContribution {
        token_idx: 0,
        router_rank: 0,
        expert_id: 0,
        branch: ExpertExecBranch::ResidentGpu,
        weight: 1.0,
        output: vec![0.0; 4],
    })
    .unwrap();
    let _ = acc.finalize(1).unwrap();
    assert!(!acc.is_scratch_zeroed());

    // truncate_to beyond max_tokens is a safe no-op on scratch bounds.
    acc.truncate_to(10);
    acc.reset();

    // finalize with num_tokens == 0, num_tokens > max_tokens, and missing token
    assert!(matches!(
        acc.finalize(0),
        Err(MoeError::InvalidRouting { .. })
    ));
    assert!(matches!(
        acc.finalize(3),
        Err(MoeError::InvalidRouting { .. })
    ));

    acc.push(ExpertContribution {
        token_idx: 1,
        router_rank: 0,
        expert_id: 0,
        branch: ExpertExecBranch::ResidentGpu,
        weight: 1.0,
        output: vec![1.0; 4],
    })
    .unwrap();
    // Token 1 pushed, finalize(1) -> contribution token_idx >= num_tokens
    assert!(matches!(
        acc.finalize(1),
        Err(MoeError::InvalidRouting { .. })
    ));
    // Token 0 missing when finalize(2)
    assert!(matches!(
        acc.finalize(2),
        Err(MoeError::InvalidRouting { .. })
    ));

    // Finite weights that sum to f32::INFINITY
    acc.reset();
    acc.push(ExpertContribution {
        token_idx: 0,
        router_rank: 0,
        expert_id: 0,
        branch: ExpertExecBranch::ResidentGpu,
        weight: f32::MAX,
        output: vec![1.0; 4],
    })
    .unwrap();
    acc.push(ExpertContribution {
        token_idx: 0,
        router_rank: 1,
        expert_id: 1,
        branch: ExpertExecBranch::CpuRam,
        weight: f32::MAX,
        output: vec![1.0; 4],
    })
    .unwrap();
    assert!(matches!(
        acc.finalize(1),
        Err(MoeError::InvalidRouting { .. })
    ));

    // Exceed max_contributions (2 * 2 = 4)
    acc.reset();
    for t in 0..2 {
        for r in 0..2u16 {
            acc.push(ExpertContribution {
                token_idx: t,
                router_rank: r,
                expert_id: r,
                branch: ExpertExecBranch::CpuRam,
                weight: 0.5,
                output: vec![1.0; 4],
            })
            .unwrap();
        }
    }
    assert!(matches!(
        acc.push(ExpertContribution {
            token_idx: 0,
            router_rank: 0,
            expert_id: 5,
            branch: ExpertExecBranch::CpuRam,
            weight: 0.5,
            output: vec![1.0; 4],
        }),
        Err(MoeError::Budget(_))
    ));

    // MicroBatchRange helpers
    let mb = super::coordinator::MicroBatchRange {
        batch_idx: 0,
        start_token: 2,
        end_token: 2,
    };
    assert_eq!(mb.len(), 0);
    assert!(mb.is_empty());

    // DualMicroBatchCoordinator accessors & error paths
    let mut coord = DualMicroBatchCoordinator::new(
        "gpu-4",
        &geom,
        4,
        4,
        2,
        512,
        4096,
        DEFAULT_MAX_MERGE_SCRATCH_BYTES,
    )
    .unwrap();
    assert_eq!(coord.device_id(), "gpu-4");
    assert_eq!(coord.pool_allocations(), 2);
    coord.accumulator_mut().reset();

    // layer_idx mismatch
    let bad_decision = ExpertSplitDecision {
        layer_idx: 99,
        phase: InferencePhase::Decode,
        resident_gpu_experts: vec![0],
        gpu_pcie_prefetch_experts: vec![],
        cpu_ram_experts: vec![],
        remote_peer_experts: vec![],
        estimated_cpu_branch_ms: 0.0,
        estimated_gpu_branch_ms: 1.0,
        estimated_step_ms: 1.0,
        branch_imbalance_ms: 1.0,
        thrash_fallback_triggered: false,
    };
    assert!(matches!(
        coord.execute_layer_step(&geom, &bad_decision, &|_, _| Ok(()), |_, _, _| Ok(vec![])),
        Err(MoeError::Execution(_))
    ));

    // stage_expert_fn failure and run_branch_fn failure propagation
    let pcie_decision = ExpertSplitDecision {
        layer_idx: 4,
        phase: InferencePhase::Decode,
        resident_gpu_experts: vec![],
        gpu_pcie_prefetch_experts: vec![1],
        cpu_ram_experts: vec![],
        remote_peer_experts: vec![],
        estimated_cpu_branch_ms: 0.0,
        estimated_gpu_branch_ms: 1.0,
        estimated_step_ms: 1.0,
        branch_imbalance_ms: 1.0,
        thrash_fallback_triggered: false,
    };
    assert!(matches!(
        coord.execute_layer_step(
            &geom,
            &pcie_decision,
            &|_, _| Err(MoeError::Execution("stage failed".into())),
            |_, _, _| Ok(vec![]),
        ),
        Err(MoeError::Execution(_))
    ));
    assert!(matches!(
        coord.execute_layer_step(&geom, &pcie_decision, &|_, _| Ok(()), |_, _, _| Err(
            MoeError::Execution("branch failed".into())
        ),),
        Err(MoeError::Execution(_))
    ));
    let resident_decision = ExpertSplitDecision {
        layer_idx: 4,
        phase: InferencePhase::Decode,
        resident_gpu_experts: vec![0],
        gpu_pcie_prefetch_experts: vec![],
        cpu_ram_experts: vec![],
        remote_peer_experts: vec![],
        estimated_cpu_branch_ms: 0.0,
        estimated_gpu_branch_ms: 1.0,
        estimated_step_ms: 1.0,
        branch_imbalance_ms: 1.0,
        thrash_fallback_triggered: false,
    };
    assert!(matches!(
        coord.execute_layer_step(&geom, &resident_decision, &|_, _| Ok(()), |_, _, _| Err(
            MoeError::Execution("resident branch failed".into())
        ),),
        Err(MoeError::Execution(_))
    ));
}
