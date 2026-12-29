use super::*;
use protocol::{LayerRange, WorkerHardwareTelemetry};

fn test_model(total_layers: u16) -> ClusterModelSpec {
    ClusterModelSpec {
        total_layers,
        tie_word_embeddings: false,
        embed_bytes: 100 * 1024 * 1024,
        head_bytes: 100 * 1024 * 1024,
        per_layer_pinned_bytes: vec![100 * 1024 * 1024; usize::from(total_layers)],
        per_layer_expert_bytes: vec![0; usize::from(total_layers)],
        kv_bytes_per_token_per_layer_fp16: 4096,
        model_hash: "test-model".into(),
    }
}

fn auto_req(id: &str, vram_mb: u32) -> GetClusterAssignmentRequest {
    GetClusterAssignmentRequest {
        peer_id: id.into(),
        allocation_request: AllocationRequest::Auto,
        hardware: WorkerHardwareTelemetry {
            backend: if vram_mb > 0 { "cuda" } else { "cpu" }.into(),
            gpu_name: None,
            gpu_ordinal: Some(0),
            gpu_count: if vram_mb > 0 { 1 } else { 0 },
            vram_total_mb: vram_mb,
            vram_free_mb: vram_mb,
            vram_usable_mb: vram_mb,
            ram_total_mb: 16384,
            ram_free_mb: 16384,
            ram_usable_mb: 16384,
            cpu_cores: 8,
            pcie_h2d_gbps: 6.5,
            spillover_override: None,
            ram_offload_override_mb: None,
        },
        link_rtt_ms: Some(0.5),
        total_layers_hint: Some(28),
        model_hash: Some("test-model".into()),
        currently_loaded_range: None,
    }
}

#[test]
fn debounce_batches_three_auto_nodes_into_single_epoch_and_expected_peers_finalizes_immediately() {
    let mut coord = ClusterPlanCoordinator::new(
        test_model(28),
        ClusterPlanOptions::default(),
        None,
        5000,
        false,
    );
    let t0 = Instant::now();
    let r1 = coord.handle_assignment_request(auto_req("p1", 8000), "10.0.0.1".into(), t0);
    assert_eq!(r1.planner_state, PlannerState::Debouncing);
    assert!(r1.assignment.is_none());
    assert_eq!(coord.plan_epoch, 0);

    let r2 = coord.handle_assignment_request(
        auto_req("p2", 8000),
        "10.0.0.2".into(),
        t0 + Duration::from_millis(500),
    );
    assert_eq!(r2.planner_state, PlannerState::Debouncing);
    assert_eq!(coord.plan_epoch, 0);

    let r3 = coord.handle_assignment_request(
        auto_req("p3", 8000),
        "10.0.0.3".into(),
        t0 + Duration::from_millis(1000),
    );
    assert_eq!(r3.planner_state, PlannerState::Debouncing);
    assert_eq!(coord.plan_epoch, 0);

    // After debounce expires, single plan_epoch = 1 is finalized.
    let after = t0 + Duration::from_millis(6500);
    let f1 = coord.handle_assignment_request(auto_req("p1", 8000), "10.0.0.1".into(), after);
    assert_eq!(f1.planner_state, PlannerState::Converged);
    assert_eq!(f1.plan_epoch, 1);
    assert!(f1.assignment.unwrap().range.is_some());

    // Now test --expected-peers 3 finalizes immediately without waiting.
    let mut fast = ClusterPlanCoordinator::new(
        test_model(28),
        ClusterPlanOptions::default(),
        Some(3),
        5000,
        false,
    );
    assert_eq!(
        fast.handle_assignment_request(auto_req("a1", 8000), "10.0.0.1".into(), t0)
            .planner_state,
        PlannerState::Debouncing
    );
    assert_eq!(
        fast.handle_assignment_request(auto_req("a2", 8000), "10.0.0.2".into(), t0)
            .planner_state,
        PlannerState::Debouncing
    );
    let third = fast.handle_assignment_request(auto_req("a3", 8000), "10.0.0.3".into(), t0);
    assert_eq!(third.planner_state, PlannerState::Converged);
    assert_eq!(third.plan_epoch, 1);
}

#[test]
fn fourth_auto_peer_enters_standby_when_rebalance_on_join_is_false_and_recovers_on_loss() {
    let mut coord = ClusterPlanCoordinator::new(
        test_model(28),
        ClusterPlanOptions::default(),
        Some(2),
        5000,
        false,
    );
    let t0 = Instant::now();
    let _ = coord.handle_assignment_request(auto_req("g1", 8000), "10.0.0.1".into(), t0);
    let g2 = coord.handle_assignment_request(auto_req("g2", 8000), "10.0.0.2".into(), t0);
    assert_eq!(g2.planner_state, PlannerState::Converged);

    // 3rd auto peer joins after convergence -> Standby.
    let g3 = coord.handle_assignment_request(auto_req("g3", 8000), "10.0.0.3".into(), t0);
    assert_eq!(g3.planner_state, PlannerState::Converged);
    let a3 = g3.assignment.unwrap();
    assert_eq!(a3.mode, AssignmentMode::Standby);
    assert_eq!(a3.range, None);

    // g2 disconnects -> coordinator recovers using g3!
    coord.on_peer_removed("g2");
    let snap = coord.snapshot();
    assert_eq!(snap.planner_state, PlannerState::Converged);
    let g3_after = snap.assignments.get("g3").unwrap();
    assert_eq!(g3_after.mode, AssignmentMode::Auto);
    assert_eq!(
        g3_after.range.map(|r| r.layer_count()).unwrap_or(0)
            + snap
                .assignments
                .get("g1")
                .and_then(|a| a.range)
                .map(|r| r.layer_count())
                .unwrap_or(0),
        28
    );
}
