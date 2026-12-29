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

    // Now test --expected-peers 3 waits past 1x debounce when fewer than 3 peers joined,
    // and finalizes immediately once the 3rd peer joins before the 3x cap.
    let mut fast = ClusterPlanCoordinator::new(
        test_model(28),
        ClusterPlanOptions::default(),
        Some(3),
        5000,
        false,
    );
    let a1 = fast.handle_assignment_request(auto_req("a1", 8000), "10.0.0.1".into(), t0);
    assert_eq!(a1.planner_state, PlannerState::Debouncing);
    assert!(a1.reason.contains("1/3"));

    // Past 1x debounce (6.5s > 5s), still only 2 peers -> must remain Debouncing,
    // and retry_after_ms must be computed against the 3x cap (clamped to 500ms, not 50ms).
    let past_1x = t0 + Duration::from_millis(6500);
    let a2 = fast.handle_assignment_request(auto_req("a2", 8000), "10.0.0.2".into(), past_1x);
    assert_eq!(a2.planner_state, PlannerState::Debouncing);
    assert_eq!(a2.retry_after_ms, 500);
    assert!(a2.reason.contains("2/3"));
    assert_eq!(fast.plan_epoch, 0);

    // 3rd peer joins before 3x cap (15s) -> finalizes immediately.
    let before_cap = t0 + Duration::from_millis(7000);
    let third = fast.handle_assignment_request(auto_req("a3", 8000), "10.0.0.3".into(), before_cap);
    assert_eq!(third.planner_state, PlannerState::Converged);
    assert_eq!(third.plan_epoch, 1);
}

#[test]
fn expected_peers_finalizes_after_3x_debounce_cap_even_if_fewer_peers_joined() {
    let mut coord = ClusterPlanCoordinator::new(
        test_model(28),
        ClusterPlanOptions::default(),
        Some(3),
        5000,
        false,
    );
    let t0 = Instant::now();
    let r1 = coord.handle_assignment_request(auto_req("p1", 8000), "10.0.0.1".into(), t0);
    assert_eq!(r1.planner_state, PlannerState::Debouncing);

    // Repeated poll past 1x debounce stays Debouncing.
    let r1_poll = coord.handle_assignment_request(
        auto_req("p1", 8000),
        "10.0.0.1".into(),
        t0 + Duration::from_millis(6000),
    );
    assert_eq!(r1_poll.planner_state, PlannerState::Debouncing);
    assert_eq!(r1_poll.retry_after_ms, 500);

    // Advancing past 3x cap (15000ms) finalizes even with only 1 peer.
    let past_cap = t0 + Duration::from_millis(15_001);
    let finalized =
        coord.handle_assignment_request(auto_req("p1", 8000), "10.0.0.1".into(), past_cap);
    assert_eq!(finalized.planner_state, PlannerState::Converged);
    assert_eq!(finalized.plan_epoch, 1);
    assert!(finalized.assignment.unwrap().range.is_some());
}

#[test]
fn second_peer_polling_after_3x_cap_convergence_receives_assignment_without_reverting_to_debouncing(
) {
    let mut coord = ClusterPlanCoordinator::new(
        test_model(28),
        ClusterPlanOptions::default(),
        Some(3),
        5000,
        false,
    );
    let t0 = Instant::now();

    // Register Peer A and Peer B (2/3 peers).
    let r_a = coord.handle_assignment_request(auto_req("peer-a", 8000), "10.0.0.1".into(), t0);
    assert_eq!(r_a.planner_state, PlannerState::Debouncing);
    let r_b = coord.handle_assignment_request(
        auto_req("peer-b", 4000),
        "10.0.0.2".into(),
        t0 + Duration::from_millis(100),
    );
    assert_eq!(r_b.planner_state, PlannerState::Debouncing);

    // Advance past 3x debounce_cap_deadline (15000ms) and poll Peer A -> converges.
    let past_cap = t0 + Duration::from_millis(15_001);
    let conv_a =
        coord.handle_assignment_request(auto_req("peer-a", 8000), "10.0.0.1".into(), past_cap);
    assert_eq!(conv_a.planner_state, PlannerState::Converged);
    assert_eq!(conv_a.plan_epoch, 1);
    let range_a = conv_a
        .assignment
        .expect("Peer A should have assignment")
        .range;
    assert!(range_a.is_some());

    // Poll Peer B right after (still 2/3 peers) -> must stay Converged and return Peer B's assignment.
    let conv_b = coord.handle_assignment_request(
        auto_req("peer-b", 4000),
        "10.0.0.2".into(),
        past_cap + Duration::from_millis(50),
    );
    assert_eq!(conv_b.planner_state, PlannerState::Converged);
    assert_eq!(conv_b.plan_epoch, 1);
    assert!(conv_b.layer_overlaps.is_empty());
    let range_b = conv_b
        .assignment
        .expect("Peer B should have assignment")
        .range;
    assert!(range_b.is_some());
    assert_eq!(
        range_a.unwrap().layer_count() + range_b.unwrap().layer_count(),
        28
    );
    assert!(coord.snapshot().layer_gaps.is_empty());
    assert!(coord.snapshot().layer_overlaps.is_empty());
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
