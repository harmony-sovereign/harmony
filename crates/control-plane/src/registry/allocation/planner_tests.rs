use super::overlap::DisjointValidator;
use super::planner::{HeterogeneousPlanner, PlannerHysteresisConfig};
use super::types::*;
use protocol::{KvQuantMode, LayerRange, PlannerState};

fn qwen3_fixture_model() -> ModelLayerProfile {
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

fn make_node(
    peer_id: &str,
    host_ip: &str,
    role: NodeRoleClass,
    vram_mb: u64,
    ram_mb: u64,
    rtt_ms: f32,
) -> NodeCapacityProfile {
    NodeCapacityProfile {
        peer_id: peer_id.into(),
        host_ip: host_ip.into(),
        role,
        backend: if role.is_gpu() {
            "cuda".into()
        } else {
            "cpu".into()
        },
        vram_usable_mb: vram_mb,
        ram_usable_mb: ram_mb,
        link_rtt_ms: rtt_ms,
        measured_tok_s: Some(if role.is_gpu() { 24.0 } else { 3.5 }),
        est_bw_gbps: if role.is_gpu() { 256.0 } else { 30.0 },
        pcie_h2d_gbps: if role.is_gpu() { 12.0 } else { 0.0 },
        manual_range: None,
        healthy: true,
        kv_quant: KvQuantMode::Auto,
        max_slice_layers: None,
    }
}

fn fixture_nodes_3node() -> Vec<NodeCapacityProfile> {
    vec![
        make_node(
            "7e2501be",
            "192.168.1.10",
            NodeRoleClass::CpuInteriorOnly,
            0,
            24_576,
            0.9,
        ),
        make_node(
            "9b9b336f",
            "192.168.1.50",
            NodeRoleClass::GpuWithRamOffload,
            8_192,
            16_384,
            4.0,
        ),
        make_node(
            "dcc2c589ea89",
            "192.168.1.51",
            NodeRoleClass::GpuWithRamOffload,
            8_192,
            16_384,
            4.2,
        ),
    ]
}

#[test]
fn qwen3_3node_fixture_all_objectives_and_shuffled_determinism() {
    let model = qwen3_fixture_model();
    let nodes = fixture_nodes_3node();
    let mut rev = nodes.clone();
    rev.reverse();

    for objective in [
        AllocationObjective::Latency,
        AllocationObjective::Throughput,
        AllocationObjective::Capacity,
    ] {
        let mut p1 = HeterogeneousPlanner::default();
        let mut p2 = HeterogeneousPlanner::default();
        let plan1 = p1.plan(objective, &model, &nodes, 1_000).unwrap();
        let plan2 = p2.plan(objective, &model, &rev, 1_000).unwrap();
        assert_eq!(
            plan1, plan2,
            "shuffled input changed plan for {objective:?}"
        );
        assert_eq!(plan1.planner_state, PlannerState::Converged);
        assert_eq!(plan1.overlap_report.overlapping_layer_count, 0);
        assert!(plan1.overlap_report.gaps.is_empty());

        let slices: Vec<(String, LayerRange)> = plan1
            .decisions
            .iter()
            .filter_map(|d| match d {
                NodeDecision::Active(a) => Some((a.peer_id.clone(), a.range)),
                _ => None,
            })
            .collect();
        assert!(DisjointValidator::assert_disjoint(model.total_layers, &slices).is_ok());
    }
}

#[test]
fn hysteresis_with_manual_covered_plan() {
    let model = qwen3_fixture_model();
    let mut planner = HeterogeneousPlanner::new(PlannerHysteresisConfig::default());
    let mut man_nodes = fixture_nodes_3node();
    man_nodes[1].manual_range = Some(LayerRange { start: 0, end: 24 });
    man_nodes[2].manual_range = Some(LayerRange { start: 24, end: 48 });
    let _ = planner
        .plan(AllocationObjective::Latency, &model, &man_nodes, 30_000)
        .unwrap();
    let p_held_cov = planner
        .plan(AllocationObjective::Latency, &model, &man_nodes, 31_000)
        .unwrap();
    assert!(p_held_cov.decisions.iter().any(|d| matches!(
        d,
        NodeDecision::Standby {
            reason: StandbyReason::ConvergedNoRebalance,
            ..
        }
    )));

    // Post-cooldown with small RTT jitter within deadband -> still ConvergedNoRebalance
    man_nodes[1].link_rtt_ms += 0.2;
    let p_post_cd = planner
        .plan(AllocationObjective::Latency, &model, &man_nodes, 50_000)
        .unwrap();
    assert!(p_post_cd.decisions.iter().any(|d| matches!(
        d,
        NodeDecision::Standby {
            reason: StandbyReason::ConvergedNoRebalance,
            ..
        }
    )));
}

#[test]
fn hysteresis_prevents_rebalance_within_cooldown_and_deadband() {
    let model = qwen3_fixture_model();
    let mut nodes = fixture_nodes_3node();
    let mut planner = HeterogeneousPlanner::new(PlannerHysteresisConfig::default());

    let p1 = planner
        .plan(AllocationObjective::Latency, &model, &nodes, 10_000)
        .unwrap();
    assert_eq!(p1.planner_state, PlannerState::Converged);

    nodes[1].link_rtt_ms = 4.3;
    let p2 = planner
        .plan(AllocationObjective::Latency, &model, &nodes, 11_000)
        .unwrap();
    assert!(p2.decisions.iter().any(|d| matches!(
        d,
        NodeDecision::Standby {
            reason: StandbyReason::ConvergedNoRebalance,
            ..
        }
    )));

    planner.reset();
    let p3 = planner
        .plan(AllocationObjective::Latency, &model, &nodes, 20_000)
        .unwrap();
    assert_eq!(p3.planner_state, PlannerState::Converged);
}

#[test]
fn scales_from_zero_to_sixty_four_peers_without_panic() {
    let model = ModelLayerProfile {
        total_layers: 128,
        embed_bytes: 64 * 1024 * 1024,
        head_bytes: 64 * 1024 * 1024,
        tie_word_embeddings: false,
        per_layer_pinned_bytes: vec![16 * 1024 * 1024; 128],
        per_layer_expert_bytes: vec![0; 128],
        kv_bytes_per_token_per_layer_fp16: 4096,
        target_ctx: 1024,
        is_moe: false,
    };

    let mut planner = HeterogeneousPlanner::default();
    let p0 = planner
        .plan(AllocationObjective::Latency, &model, &[], 0)
        .unwrap();
    assert_eq!(p0.planner_state, PlannerState::Degraded);
    assert!(p0.decisions.is_empty());

    let nodes_64: Vec<NodeCapacityProfile> = (0..64)
        .map(|i| {
            make_node(
                &format!("peer-{i:02}"),
                &format!("10.0.0.{}", (i % 16) + 1),
                NodeRoleClass::GpuPrimary,
                8_192,
                8_192,
                1.0 + (i as f32) * 0.1,
            )
        })
        .collect();
    let p64 = planner
        .plan(AllocationObjective::Throughput, &model, &nodes_64, 1_000)
        .unwrap();
    assert_eq!(p64.planner_state, PlannerState::Converged);
    assert_eq!(p64.overlap_report.overlapping_layer_count, 0);
    assert!(p64.overlap_report.gaps.is_empty());
}
