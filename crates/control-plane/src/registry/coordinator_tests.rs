use super::*;
use protocol::WorkerHardwareTelemetry;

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
        expected_shard_roots: Vec::new(),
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
            ..Default::default()
        },
        link_rtt_ms: Some(0.5),
        total_layers_hint: Some(28),
        model_hash: Some("test-model".into()),
        currently_loaded_range: None,
        model_spec_hint: None,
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

#[test]
fn set_objective_and_28_layer_overlap_surface_in_snapshot() {
    let mut coord = ClusterPlanCoordinator::new(
        test_model(28),
        ClusterPlanOptions::default(),
        None,
        0,
        false,
    );
    coord.set_objective(AllocationObjective::Throughput);
    let t0 = Instant::now();

    let mut m1 = auto_req("9b9b336f", 8041);
    m1.allocation_request = AllocationRequest::Manual { start: 0, end: 28 };
    let r1 = coord.handle_assignment_request(m1, "192.168.0.179".into(), t0);
    assert_eq!(r1.planner_state, PlannerState::Converged);

    let mut m2 = auto_req("7e2501be", 0);
    m2.allocation_request = AllocationRequest::Manual { start: 0, end: 28 };
    let r2 = coord.handle_assignment_request(m2, "192.168.0.235".into(), t0);
    assert_eq!(r2.planner_state, PlannerState::Conflict);

    let snap = coord.snapshot();
    assert_eq!(snap.objective, AllocationObjective::Throughput);
    assert_eq!(snap.overlapping_layer_count, 28);
    assert_eq!(snap.layer_overlaps.len(), 1);
}

#[test]
fn out_of_bounds_manual_and_unknown_total_layers_return_clean_responses() {
    let mut coord = ClusterPlanCoordinator::default();
    let t0 = Instant::now();
    let mut unknown_req = auto_req("p1", 8000);
    unknown_req.total_layers_hint = None;
    let r0 = coord.handle_assignment_request(unknown_req, "10.0.0.1".into(), t0);
    assert_eq!(r0.total_layers, 0);
    assert_eq!(r0.retry_after_ms, 500);

    coord.set_model_spec(test_model(28));
    let mut oob = auto_req("p1", 8000);
    oob.allocation_request = AllocationRequest::Manual { start: 10, end: 40 };
    let r1 = coord.handle_assignment_request(oob, "10.0.0.1".into(), t0);
    assert!(r1.assignment.is_none());
    assert!(r1.reason.contains("out of bounds"));

    // Removing unknown peer is a no-op; upserting new peer with hardware works.
    coord.on_peer_removed("nonexistent");
    coord.upsert_peer_telemetry(
        "p2",
        "10.0.0.2".into(),
        AllocationRequest::Auto,
        Some(auto_req("p2", 8000).hardware),
        Some(1.5),
    );
    // Updating existing peer telemetry overwrites host_ip, hardware, and rtt.
    coord.upsert_peer_telemetry(
        "p2",
        "10.0.0.99".into(),
        AllocationRequest::Auto,
        Some(auto_req("p2", 12000).hardware),
        Some(2.5),
    );
    assert_eq!(coord.snapshot().hardware["p2"].vram_usable_mb, 12000);
    assert_eq!(coord.snapshot().rtt_ms.get("p2").copied(), Some(2.5));
}

#[test]
fn total_layers_hint_bootstraps_model_and_peer_loss_without_standby_marks_degraded() {
    let mut coord = ClusterPlanCoordinator::new(
        ClusterModelSpec::default(),
        ClusterPlanOptions::default(),
        Some(2),
        0,
        false,
    );
    let t0 = Instant::now();
    // First peer provides total_layers_hint = 28 -> bootstraps model_spec (debounce=0 converges immediately).
    let r1 = coord.handle_assignment_request(auto_req("g1", 16000), "10.0.0.1".into(), t0);
    assert_eq!(r1.planner_state, PlannerState::Converged);
    assert_eq!(r1.total_layers, 28);

    // Second peer is CPU with small RAM that gets parked in Standby by Latency objective
    // (Wait: g1 covers all 28 layers, so CPU c1 is parked in Standby(HurtsSerialLatency)).
    let r2 = coord.handle_assignment_request(auto_req("c1", 0), "10.0.0.2".into(), t0);
    assert_eq!(r2.planner_state, PlannerState::Converged);

    // Re-polling g1 when already Converged returns cached assignment.
    let r1_again = coord.handle_assignment_request(auto_req("g1", 16000), "10.0.0.1".into(), t0);
    assert_eq!(r1_again.planner_state, PlannerState::Converged);
    assert!(r1_again.assignment.is_some());

    // Remove g1 -> c1 is CPU with 16GB RAM, wait: if we remove c1 first? No, remove g1:
    // if c1 has 0 RAM, or if we remove both: let's test removing the only active peer when no standby remains.
    coord.on_peer_removed("c1");
    coord.on_peer_removed("g1");
    assert_eq!(coord.snapshot().planner_state, PlannerState::Degraded);

    // Manual overlap with allow_layer_overlap=true in coordinator.
    coord.configure(None, 0, false, true);
    let mut m1 = auto_req("m1", 8000);
    m1.allocation_request = AllocationRequest::Manual { start: 0, end: 28 };
    let _ = coord.handle_assignment_request(m1, "10.0.0.3".into(), t0);
    assert_eq!(coord.snapshot().planner_state, PlannerState::Converged);

    // Peer with forced GpuOnly on CPU gets rejected; removing active peer leaves Degraded.
    let mut coord2 = ClusterPlanCoordinator::new(
        test_model(28),
        ClusterPlanOptions::default(),
        Some(2),
        0,
        true,
    );
    let _ = coord2.handle_assignment_request(auto_req("gpu1", 16000), "10.0.0.1".into(), t0);
    let mut cpu_gpu_only = auto_req("cpu-bad", 0);
    cpu_gpu_only.hardware.spillover_override = Some(SpilloverPolicy::GpuOnly);
    let r_bad = coord2.handle_assignment_request(cpu_gpu_only, "10.0.0.2".into(), t0);
    assert_eq!(r_bad.planner_state, PlannerState::Degraded);
    coord2.on_peer_removed("gpu1");
    assert_eq!(coord2.snapshot().planner_state, PlannerState::Degraded);
}

#[test]
fn coordinator_rejects_mismatched_model_hash_and_carries_wire_quant() {
    let t0 = Instant::now();
    let mut spec = test_model(28);
    spec.model_hash = "Qwen/Qwen2.5-1.5B@rev-aaa".to_string();
    let mut coord =
        ClusterPlanCoordinator::new(spec, ClusterPlanOptions::default(), Some(2), 0, true);
    coord.set_wire_quant(Some(protocol::WireQuantMode::Fp16));

    let mut bad_req = auto_req("worker-bad", 16000);
    bad_req.model_hash = Some("Qwen/Qwen2.5-1.5B@rev-bbb".to_string());
    let bad_resp = coord.handle_assignment_request(bad_req, "10.0.0.2".into(), t0);
    assert!(bad_resp.assignment.is_none());
    assert_eq!(bad_resp.retry_after_ms, 0);
    assert!(bad_resp.reason.contains("model_hash mismatch"));
    assert_eq!(bad_resp.wire_quant, Some(protocol::WireQuantMode::Fp16));

    let mut good_req = auto_req("worker-good", 16000);
    good_req.model_hash = Some("Qwen/Qwen2.5-1.5B@rev-aaa".to_string());
    let good_resp = coord.handle_assignment_request(good_req, "10.0.0.3".into(), t0);
    assert_eq!(good_resp.wire_quant, Some(protocol::WireQuantMode::Fp16));
    assert!(!good_resp.reason.contains("model_hash mismatch"));
}

#[test]
fn pinned_auto_slice_keeps_auto_provenance_so_a_manual_claim_can_preempt_it() {
    let mut coord = ClusterPlanCoordinator::new(
        test_model(48),
        ClusterPlanOptions::default(),
        None,
        0,
        false,
    );
    let t0 = Instant::now();

    let first = coord.handle_assignment_request(auto_req("cpu-auto", 0), "10.0.0.1".into(), t0);
    assert_eq!(first.planner_state, PlannerState::Converged);
    assert_eq!(
        first.assignment.unwrap().range,
        Some(LayerRange { start: 0, end: 48 })
    );

    // A second peer forces a re-plan: `cpu-auto` is pinned to the span it already holds.
    let second = coord.handle_assignment_request(auto_req("cpu-2", 0), "10.0.0.2".into(), t0);
    assert_eq!(second.planner_state, PlannerState::Converged);

    let pinned = coord
        .latest_assignments()
        .expect("plan finalized")
        .iter()
        .find(|a| a.peer_id == "cpu-auto")
        .cloned()
        .expect("cpu-auto assignment");
    assert_eq!(pinned.range, Some(LayerRange { start: 0, end: 48 }));
    assert_eq!(
        pinned.mode,
        AssignmentMode::Auto,
        "a pinned auto slice must not collapse into an indistinguishable user `--layers` claim"
    );
}

#[test]
fn persistent_peer_id_manual_reconnect_parks_the_pinned_auto_holder_instead_of_deadlocking() {
    let mut coord = ClusterPlanCoordinator::new(
        test_model(48),
        ClusterPlanOptions::default(),
        None,
        0,
        false,
    );
    let t0 = Instant::now();

    // A CPU auto peer covers the whole model.
    let cpu = coord.handle_assignment_request(auto_req("cpu-auto", 0), "10.0.0.1".into(), t0);
    assert_eq!(
        cpu.assignment.unwrap().range,
        Some(LayerRange { start: 0, end: 48 })
    );

    // The GPU worker's `PeerId` is `SHA-256(DER)`, so the coordinator still knows it
    // from an earlier auto join, where it was parked in standby.
    let parked =
        coord.handle_assignment_request(auto_req("gpu-manual", 8000), "10.0.0.2".into(), t0);
    assert_eq!(
        parked.assignment.expect("standby assignment").mode,
        AssignmentMode::Standby
    );

    // Reconnecting with an explicit `--layers 0-48` claim must re-plan. Replaying the
    // cached plan would hand the known peer no range at all and deadlock the join.
    let mut manual = auto_req("gpu-manual", 8000);
    manual.allocation_request = AllocationRequest::Manual { start: 0, end: 48 };
    let resp = coord.handle_assignment_request(manual, "10.0.0.2".into(), t0);

    assert_eq!(resp.planner_state, PlannerState::Converged);
    let assignment = resp.assignment.expect("manual GPU assignment");
    assert_eq!(assignment.mode, AssignmentMode::Manual);
    assert_eq!(assignment.range, Some(LayerRange { start: 0, end: 48 }));

    let cpu_after = coord
        .latest_assignments()
        .expect("plan finalized")
        .iter()
        .find(|a| a.peer_id == "cpu-auto")
        .cloned()
        .expect("cpu-auto assignment");
    assert_eq!(
        cpu_after.mode,
        AssignmentMode::Standby,
        "the pinned auto holder must be parked rather than left active on the preempted span"
    );
    assert_eq!(cpu_after.range, None);
    assert!(coord.snapshot().layer_gaps.is_empty());
}

#[test]
fn coordinator_accepts_a_p2p_architecture_anchor_against_a_complete_local_identity() {
    let t0 = Instant::now();
    let mut spec = test_model(28);
    spec.model_hash = "local:qwen3-30b:0123456789abcdef:fedcba9876543210".to_string();
    let mut coord =
        ClusterPlanCoordinator::new(spec, ClusterPlanOptions::default(), Some(2), 0, true);

    // A `--p2p-weights` joiner anchors on the architecture digest: same model.
    let mut p2p_req = auto_req("p2p-joiner", 16000);
    p2p_req.model_hash = Some("local:p2p:0123456789abcdef".to_string());
    let p2p_resp = coord.handle_assignment_request(p2p_req, "10.0.0.2".into(), t0);
    assert!(
        !p2p_resp.reason.contains("model_hash mismatch"),
        "a p2p joiner with the same architecture digest must be accepted: {}",
        p2p_resp.reason
    );

    // A different architecture digest is still refused.
    let mut other_p2p = auto_req("other-p2p", 16000);
    other_p2p.model_hash = Some("local:p2p:9999999999999999".to_string());
    let other_p2p_resp = coord.handle_assignment_request(other_p2p, "10.0.0.3".into(), t0);
    assert!(other_p2p_resp.reason.contains("model_hash mismatch"));

    // Two complete local models with different weight inventories still fail closed.
    let mut other_local = auto_req("other-local", 16000);
    other_local.model_hash = Some("local:qwen3-30b:0123456789abcdef:0000000000000000".to_string());
    let other_local_resp = coord.handle_assignment_request(other_local, "10.0.0.4".into(), t0);
    assert!(other_local_resp.reason.contains("model_hash mismatch"));
}
