use super::cost_model::{DenseLayerCostEstimator, MoeLayerCostEstimator};
use super::overlap::DisjointValidator;
use super::strategy::{AllocationStrategy, CapacityStrategy, LatencyStrategy, ThroughputStrategy};
use super::types::*;
use protocol::{KvQuantMode, LayerRange, PlannerState};

fn qwen3_30b_moe() -> ModelLayerProfile {
    ModelLayerProfile {
        total_layers: 48,
        embed_bytes: 400 * 1024 * 1024,
        head_bytes: 400 * 1024 * 1024,
        tie_word_embeddings: true,
        per_layer_pinned_bytes: vec![40 * 1024 * 1024; 48],
        per_layer_expert_bytes: vec![340 * 1024 * 1024; 48],
        kv_bytes_per_token_per_layer_fp16: 32_768,
        target_ctx: 2048,
        is_moe: true,
    }
}

fn gpu_node(
    peer_id: &str,
    host_ip: &str,
    vram_mb: u64,
    ram_mb: u64,
    rtt_ms: f32,
) -> NodeCapacityProfile {
    NodeCapacityProfile {
        peer_id: peer_id.into(),
        host_ip: host_ip.into(),
        role: if ram_mb > 0 {
            NodeRoleClass::GpuWithRamOffload
        } else {
            NodeRoleClass::GpuPrimary
        },
        backend: "cuda".into(),
        vram_usable_mb: vram_mb,
        ram_usable_mb: ram_mb,
        link_rtt_ms: rtt_ms,
        measured_tok_s: None,
        est_bw_gbps: 256.0,
        pcie_h2d_gbps: 12.0,
        manual_range: None,
        healthy: true,
        kv_quant: KvQuantMode::Auto,
        max_slice_layers: None,
    }
}

fn cpu_node(
    peer_id: &str,
    host_ip: &str,
    role: NodeRoleClass,
    ram_mb: u64,
    rtt_ms: f32,
) -> NodeCapacityProfile {
    NodeCapacityProfile {
        peer_id: peer_id.into(),
        host_ip: host_ip.into(),
        role,
        backend: "cpu".into(),
        vram_usable_mb: 0,
        ram_usable_mb: ram_mb,
        link_rtt_ms: rtt_ms,
        measured_tok_s: None,
        est_bw_gbps: 30.0,
        pcie_h2d_gbps: 0.0,
        manual_range: None,
        healthy: true,
        kv_quant: KvQuantMode::Auto,
        max_slice_layers: None,
    }
}

#[test]
fn latency_strategy_parks_cpu_when_gpus_fit_and_is_disjoint() {
    let model = qwen3_30b_moe();
    let est = MoeLayerCostEstimator::default();
    let nodes = vec![
        cpu_node(
            "7e2501be",
            "192.168.1.10",
            NodeRoleClass::CpuInteriorOnly,
            16_384,
            0.9,
        ),
        gpu_node("9b9b336f", "192.168.1.50", 8_192, 16_384, 4.0),
        gpu_node("gpu2", "192.168.1.50", 8_192, 16_384, 4.0),
    ];

    let plan = LatencyStrategy.allocate(&model, &nodes, &est).unwrap();
    assert_eq!(plan.planner_state, PlannerState::Converged);
    assert_eq!(plan.overlap_report.overlapping_layer_count, 0);
    assert!(plan.overlap_report.gaps.is_empty());

    assert!(plan.decisions.iter().any(|d| matches!(
        d,
        NodeDecision::Standby {
            peer_id,
            reason: StandbyReason::HurtsSerialLatency
        } if peer_id == "7e2501be"
    )));

    let active_slices: Vec<(String, LayerRange)> = plan
        .decisions
        .iter()
        .filter_map(|d| match d {
            NodeDecision::Active(a) => Some((a.peer_id.clone(), a.range)),
            _ => None,
        })
        .collect();
    assert_eq!(active_slices.len(), 2);
    assert!(DisjointValidator::assert_disjoint(model.total_layers, &active_slices).is_ok());
}

#[test]
fn capacity_strategy_places_cpu_on_interior_slice_between_gpus() {
    let model = qwen3_30b_moe();
    let est = MoeLayerCostEstimator::default();
    let nodes = vec![
        cpu_node(
            "7e2501be",
            "192.168.1.10",
            NodeRoleClass::CpuInteriorOnly,
            24_576,
            0.9,
        ),
        gpu_node("9b9b336f", "192.168.1.50", 8_192, 16_384, 4.0),
        gpu_node("gpu2", "192.168.1.51", 8_192, 16_384, 4.5),
    ];

    let plan = CapacityStrategy.allocate(&model, &nodes, &est).unwrap();
    assert_eq!(plan.planner_state, PlannerState::Converged);
    let cpu_range = plan
        .decisions
        .iter()
        .find_map(|d| match d {
            NodeDecision::Active(a) if a.peer_id == "7e2501be" => Some(a.range),
            _ => None,
        })
        .expect("CPU should be active under CapacityStrategy");
    assert!(cpu_range.start > 0 && cpu_range.end < model.total_layers);
}

#[test]
fn throughput_strategy_and_error_paths() {
    let mut model = qwen3_30b_moe();
    let est = MoeLayerCostEstimator::default();
    let nodes = vec![
        gpu_node("g1", "10.0.0.1", 8_192, 16_384, 2.0),
        gpu_node("g2", "10.0.0.2", 8_192, 16_384, 2.0),
        cpu_node("c_zero", "10.0.0.3", NodeRoleClass::CpuFallback, 0, 1.0),
    ];
    let plan = ThroughputStrategy.allocate(&model, &nodes, &est).unwrap();
    assert_eq!(plan.planner_state, PlannerState::Degraded);
    assert!(plan.rejected_peers.iter().any(|(id, _)| id == "c_zero"));

    model.total_layers = 0;
    assert!(matches!(
        LatencyStrategy.allocate(&model, &nodes, &est),
        Err(AllocationError::InvalidModel(_))
    ));
}

#[test]
fn covers_unhealthy_oob_multigap_insufficient_mem_and_capacity_fallbacks() {
    let mut model = qwen3_30b_moe();
    model.total_layers = 8;
    model.per_layer_pinned_bytes = vec![500 * 1024 * 1024; 8];
    model.per_layer_expert_bytes = vec![0; 8];
    let est = DenseLayerCostEstimator::default();

    // Unhealthy, out-of-bounds manual, valid middle manual [3, 5) -> 2 gaps [0,3) & [5,8)
    let mut unhealthy = gpu_node("bad_h", "10.0.0.1", 8_192, 0, 1.0);
    unhealthy.healthy = false;
    let mut oob = gpu_node("bad_oob", "10.0.0.2", 8_192, 0, 1.0);
    oob.manual_range = Some(LayerRange { start: 6, end: 99 });
    let mut mid = gpu_node("mid", "10.0.0.3", 8_192, 8_192, 1.0);
    mid.manual_range = Some(LayerRange { start: 3, end: 5 });

    let small_gpu = gpu_node("small", "10.0.0.4", 512, 0, 2.0);
    let big_gpu = gpu_node("big", "10.0.0.5", 16_384, 16_384, 2.0);
    let extra_gpu = gpu_node("extra", "10.0.0.6", 16_384, 16_384, 3.0);

    let p = LatencyStrategy
        .allocate(
            &model,
            &[
                unhealthy.clone(),
                oob.clone(),
                mid.clone(),
                small_gpu,
                big_gpu,
                extra_gpu,
            ],
            &est,
        )
        .unwrap();
    assert_eq!(p.planner_state, PlannerState::Degraded);
    assert!(p.rejected_peers.iter().any(|(id, _)| id == "bad_h"));
    assert!(p.rejected_peers.iter().any(|(id, _)| id == "bad_oob"));
    assert!(p.rejected_peers.iter().any(|(id, _)| id == "small"));

    // All layers covered manually + unhealthy peer -> Degraded
    let mut cov1 = gpu_node("c1", "10.0.0.7", 16_384, 0, 1.0);
    cov1.manual_range = Some(LayerRange { start: 0, end: 8 });
    let cov_deg = LatencyStrategy
        .allocate(
            &model,
            &[
                cov1,
                unhealthy,
                gpu_node("auto_left", "10.0.0.8", 8_192, 0, 2.0),
            ],
            &est,
        )
        .unwrap();
    assert_eq!(cov_deg.planner_state, PlannerState::Degraded);

    // CapacityStrategy: 1 GPU + CpuInteriorOnly -> InteriorPlacementUnavailable
    let g1 = gpu_node("g1", "10.0.0.1", 16_384, 16_384, 1.0);
    let c_int = cpu_node(
        "c_int",
        "10.0.0.2",
        NodeRoleClass::CpuInteriorOnly,
        16_384,
        0.9,
    );
    let c_fb = cpu_node("c_fb", "10.0.0.3", NodeRoleClass::CpuFallback, 16_384, 0.9);
    let cap_1gpu = CapacityStrategy
        .allocate(&model, &[g1, c_int, c_fb.clone()], &est)
        .unwrap();
    assert!(cap_1gpu.decisions.iter().any(|d| matches!(
        d,
        NodeDecision::Standby {
            reason: StandbyReason::InteriorPlacementUnavailable,
            ..
        }
    )));

    // CapacityStrategy: CPU-only cluster (no GPUs)
    let cap_cpu_only = CapacityStrategy.allocate(&model, &[c_fb], &est).unwrap();
    assert_eq!(cap_cpu_only.planner_state, PlannerState::Converged);

    // More candidates than layers -> extra candidates get AllLayersCovered
    let many_gpus: Vec<NodeCapacityProfile> = (0..10)
        .map(|i| gpu_node(&format!("mg-{i}"), "10.0.0.1", 16_384, 16_384, 1.0))
        .collect();
    let p_many = ThroughputStrategy
        .allocate(&model, &many_gpus, &est)
        .unwrap();
    assert!(p_many.decisions.iter().any(|d| matches!(
        d,
        NodeDecision::Standby {
            reason: StandbyReason::AllLayersCovered,
            ..
        }
    )));
}

#[test]
fn manual_overlap_and_all_layers_covered() {
    let model = qwen3_30b_moe();
    let est = DenseLayerCostEstimator::default();

    let mut g1 = gpu_node("9b9b336f", "10.0.0.1", 16_384, 0, 1.0);
    g1.manual_range = Some(LayerRange { start: 0, end: 28 });
    let mut c1 = cpu_node(
        "7e2501be",
        "10.0.0.2",
        NodeRoleClass::CpuFallback,
        16_384,
        0.9,
    );
    c1.manual_range = Some(LayerRange { start: 0, end: 28 });
    let auto_g = gpu_node("g2", "10.0.0.3", 16_384, 0, 2.0);
    let conflict = LatencyStrategy
        .allocate(&model, &[g1.clone(), c1, auto_g.clone()], &est)
        .unwrap();
    assert_eq!(conflict.planner_state, PlannerState::Conflict);
    assert_eq!(conflict.overlap_report.overlapping_layer_count, 28);

    let mut g2 = gpu_node("g2_man", "10.0.0.4", 16_384, 0, 2.0);
    g2.manual_range = Some(LayerRange { start: 28, end: 48 });
    let covered = LatencyStrategy
        .allocate(&model, &[g1, g2, auto_g], &est)
        .unwrap();
    assert_eq!(covered.planner_state, PlannerState::Converged);
    assert!(covered.decisions.iter().any(|d| matches!(
        d,
        NodeDecision::Standby {
            reason: StandbyReason::AllLayersCovered,
            ..
        }
    )));
}

/// Dense 16-layer model whose every layer is 100 MiB, with symmetric embed/head so
/// two equal GPUs receive an equal proportional share.
fn dense_16_layer_model() -> ModelLayerProfile {
    ModelLayerProfile {
        total_layers: 16,
        embed_bytes: 100 * 1024 * 1024,
        head_bytes: 100 * 1024 * 1024,
        tie_word_embeddings: false,
        per_layer_pinned_bytes: vec![100 * 1024 * 1024; 16],
        per_layer_expert_bytes: vec![0; 16],
        kv_bytes_per_token_per_layer_fp16: 0,
        target_ctx: 2048,
        is_moe: false,
    }
}

fn active_slices(plan: &AllocationPlan) -> Vec<(String, LayerRange)> {
    plan.decisions
        .iter()
        .filter_map(|d| match d {
            NodeDecision::Active(a) => Some((a.peer_id.clone(), a.range)),
            _ => None,
        })
        .collect()
}

fn active_range(plan: &AllocationPlan, peer_id: &str) -> Option<LayerRange> {
    active_slices(plan)
        .into_iter()
        .find(|(id, _)| id == peer_id)
        .map(|(_, range)| range)
}

fn standby_reason(plan: &AllocationPlan, peer_id: &str) -> Option<StandbyReason> {
    plan.decisions.iter().find_map(|d| match d {
        NodeDecision::Standby {
            peer_id: id,
            reason,
        } if id == peer_id => Some(*reason),
        _ => None,
    })
}

#[test]
fn auto_share_trimmed_to_slice_cap_rolls_the_remainder_to_the_next_candidate() {
    let model = dense_16_layer_model();
    let est = DenseLayerCostEstimator::default();

    // Equal GPUs: the proportional split hands each an 8-layer share. `a-gpu` may
    // hold at most 4 layers, so its surplus must roll forward instead of opening a gap.
    let mut a_gpu = gpu_node("a-gpu", "10.0.0.1", 16_384, 16_384, 1.0);
    a_gpu.max_slice_layers = Some(4);
    let b_gpu = gpu_node("b-gpu", "10.0.0.2", 16_384, 16_384, 1.0);

    let plan = LatencyStrategy
        .allocate(&model, &[a_gpu, b_gpu], &est)
        .unwrap();

    assert_eq!(
        active_range(&plan, "a-gpu"),
        Some(LayerRange { start: 0, end: 4 }),
        "an oversized proportional share is trimmed to fit the node's capacity"
    );
    assert_eq!(
        active_range(&plan, "b-gpu"),
        Some(LayerRange { start: 4, end: 16 }),
        "layers dropped from the trimmed share roll forward to the next candidate"
    );
    assert!(
        plan.overlap_report.gaps.is_empty(),
        "rolling the remainder forward must leave no uncovered layers"
    );
    assert_eq!(plan.planner_state, PlannerState::Converged);
    assert!(
        DisjointValidator::assert_disjoint(model.total_layers, &active_slices(&plan)).is_ok(),
        "trimming must keep the stages disjoint"
    );
}

#[test]
fn candidate_that_fits_zero_layers_parks_insufficient_memory_and_gpu_primary_rejects_loudly() {
    let mut model = dense_16_layer_model();
    model.total_layers = 8;
    model.embed_bytes = 0;
    model.head_bytes = 0;
    model.per_layer_pinned_bytes = vec![500 * 1024 * 1024; 8];
    model.per_layer_expert_bytes = vec![0; 8];
    let est = DenseLayerCostEstimator::default();

    // `gpu-primary` is `gpu-only`: 256 MiB usable VRAM (512 MiB minus headroom) cannot
    // hold one 500 MiB layer, and trimming would silently downgrade the operator policy.
    let gpu_primary = gpu_node("gpu-primary", "10.0.0.1", 512, 0, 1.0);
    // `cpu-tiny` is trimmable, but not even a single layer fits its 100 MiB of RAM.
    let cpu_tiny = cpu_node("cpu-tiny", "10.0.0.2", NodeRoleClass::CpuFallback, 100, 1.0);

    let plan = LatencyStrategy
        .allocate(&model, &[gpu_primary, cpu_tiny], &est)
        .unwrap();

    assert_eq!(plan.planner_state, PlannerState::Degraded);
    assert!(
        active_slices(&plan).is_empty(),
        "no layer fits, so nobody may be activated"
    );
    assert_eq!(
        standby_reason(&plan, "gpu-primary"),
        Some(StandbyReason::InsufficientMemory),
        "a gpu-only node that fits zero layers is rejected, not silently trimmed"
    );
    assert_eq!(
        standby_reason(&plan, "cpu-tiny"),
        Some(StandbyReason::InsufficientMemory),
        "a trimmable node that fits zero layers still lands in standby"
    );
    for peer_id in ["gpu-primary", "cpu-tiny"] {
        assert!(
            plan.rejected_peers
                .iter()
                .any(|(id, msg)| id == peer_id && msg.contains("exceeding budget")),
            "{peer_id} must be reported as rejected with the budget it exceeded"
        );
    }
    assert_eq!(
        plan.overlap_report.gaps,
        vec![LayerRange { start: 0, end: 8 }],
        "the uncovered span must be reported so a later joiner can fill it"
    );
}
