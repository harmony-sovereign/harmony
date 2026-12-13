use super::*;
use protocol::LayerRange;

#[test]
fn test_min_latency_path_solver_prefers_colocated_and_low_jitter_route() {
    // Scenario 1: Greedy per-stage picks `wan-a0` (8ms, subnet 10.1.0.x) then must cross WAN
    // to `lan-b1` (14ms, subnet 10.2.0.x -> expensive cross-subnet hop), whereas co-located
    // `lan-b0` (12ms, 10.2.0.10) -> `lan-b1` (14ms, 10.2.0.11) stays inside 10.2.0.0/24!
    let candidates = vec![
        CandidateStageNode {
            peer_id: "wan-a0".into(),
            layer_range: LayerRange { start: 0, end: 14 },
            ewma_rtt_ms: 8.0,
            jitter_ms: 1.0,
            bandwidth_mbps: 100.0,
            active_sessions: 0,
            listen_addr: "10.1.0.10:7777".into(),
            queue_depth: 0,
            rolling_tok_per_sec: 0.0,
        },
        CandidateStageNode {
            peer_id: "lan-b0".into(),
            layer_range: LayerRange { start: 0, end: 14 },
            ewma_rtt_ms: 12.0,
            jitter_ms: 0.5,
            bandwidth_mbps: 1000.0,
            active_sessions: 0,
            listen_addr: "10.2.0.10:7777".into(),
            queue_depth: 0,
            rolling_tok_per_sec: 0.0,
        },
        CandidateStageNode {
            peer_id: "lan-b1".into(),
            layer_range: LayerRange { start: 14, end: 28 },
            ewma_rtt_ms: 14.0,
            jitter_ms: 0.5,
            bandwidth_mbps: 1000.0,
            active_sessions: 0,
            listen_addr: "10.2.0.11:7777".into(),
            queue_depth: 0,
            rolling_tok_per_sec: 0.0,
        },
        // High-jitter replica of 14..28 with slightly lower mean RTT (11ms) but 18ms jitter!
        CandidateStageNode {
            peer_id: "flaky-wan-b1".into(),
            layer_range: LayerRange { start: 14, end: 28 },
            ewma_rtt_ms: 11.0,
            jitter_ms: 18.0,
            bandwidth_mbps: 50.0,
            active_sessions: 0,
            listen_addr: "10.2.0.99:7777".into(),
            queue_depth: 0,
            rolling_tok_per_sec: 0.0,
        },
    ];

    let solved = solve_min_latency_pipeline(&candidates, 28).expect("valid route");
    assert_eq!(
        solved.peer_ids,
        vec!["lan-b0".to_string(), "lan-b1".to_string()],
        "DP solver must pick co-located low-jitter pair lan-b0 -> lan-b1"
    );

    // Verify JitterEstimator tracks both EWMA RTT and smoothed deviation
    let mut est = JitterEstimator::new();
    est.observe(20.0);
    est.observe(21.0);
    est.observe(19.5);
    let low_jitter = est.jitter_ms();
    est.observe(85.0);
    assert!(est.jitter_ms() > low_jitter + 5.0);
}

#[test]
fn test_queue_aware_solver_fans_out_to_idle_replica_when_primary_has_queue_depth() {
    assert!((queue_aware_replica_score_ms(2.0, 3, 40.0, DEFAULT_MS_PER_TOKEN) - 77.0).abs() < 1e-6);
    assert!((queue_aware_replica_score_ms(8.0, 0, 40.0, DEFAULT_MS_PER_TOKEN) - 8.0).abs() < 1e-6);
    assert!((queue_aware_replica_score_ms(8.0, 2, 0.0, DEFAULT_MS_PER_TOKEN) - 58.0).abs() < 1e-6);

    let mut candidates = vec![
        CandidateStageNode {
            peer_id: "replica-a".into(),
            layer_range: LayerRange { start: 0, end: 14 },
            ewma_rtt_ms: 2.0,
            jitter_ms: 0.0,
            bandwidth_mbps: 1000.0,
            active_sessions: 0,
            listen_addr: "10.2.0.10:7777".into(),
            queue_depth: 3,
            rolling_tok_per_sec: 40.0,
        },
        CandidateStageNode {
            peer_id: "replica-b".into(),
            layer_range: LayerRange { start: 0, end: 14 },
            ewma_rtt_ms: 8.0,
            jitter_ms: 0.0,
            bandwidth_mbps: 1000.0,
            active_sessions: 0,
            listen_addr: "10.2.0.11:7777".into(),
            queue_depth: 0,
            rolling_tok_per_sec: 40.0,
        },
        CandidateStageNode {
            peer_id: "stage-1".into(),
            layer_range: LayerRange { start: 14, end: 28 },
            ewma_rtt_ms: 4.0,
            jitter_ms: 0.0,
            bandwidth_mbps: 1000.0,
            active_sessions: 0,
            listen_addr: "10.2.0.12:7777".into(),
            queue_depth: 0,
            rolling_tok_per_sec: 40.0,
        },
    ];

    let solved_idle_b = solve_min_latency_pipeline(&candidates, 28).expect("valid route");
    assert_eq!(
        solved_idle_b.peer_ids,
        vec!["replica-b".to_string(), "stage-1".to_string()],
        "idle replica-b (8ms) must beat queued replica-a (77ms)"
    );

    // Once replica-b reaches queue_depth = 4 (8 + 4*25 = 108ms), routing shifts back to replica-a.
    candidates[1].queue_depth = 4;
    let solved_back_to_a = solve_min_latency_pipeline(&candidates, 28).expect("valid route");
    assert_eq!(
        solved_back_to_a.peer_ids,
        vec!["replica-a".to_string(), "stage-1".to_string()],
        "replica-a (77ms) must beat saturated replica-b (108ms)"
    );
}
