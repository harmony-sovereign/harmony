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
            available_vram_mb: 8192,
            available_ram_mb: 16384,
            compute_score: 1.0,
            loss_rate: 0.0,
            retransmit_rate: 0.0,
            effective_mtu: 1452,
            ram_offloaded_layers: 0,
            predicted_h2d_ms_per_step: 0.0,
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
            available_vram_mb: 8192,
            available_ram_mb: 16384,
            compute_score: 1.0,
            loss_rate: 0.0,
            retransmit_rate: 0.0,
            effective_mtu: 1452,
            ram_offloaded_layers: 0,
            predicted_h2d_ms_per_step: 0.0,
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
            available_vram_mb: 8192,
            available_ram_mb: 16384,
            compute_score: 1.0,
            loss_rate: 0.0,
            retransmit_rate: 0.0,
            effective_mtu: 1452,
            ram_offloaded_layers: 0,
            predicted_h2d_ms_per_step: 0.0,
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
            available_vram_mb: 8192,
            available_ram_mb: 16384,
            compute_score: 1.0,
            loss_rate: 0.0,
            retransmit_rate: 0.0,
            effective_mtu: 1452,
            ram_offloaded_layers: 0,
            predicted_h2d_ms_per_step: 0.0,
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
            available_vram_mb: 8192,
            available_ram_mb: 16384,
            compute_score: 1.0,
            loss_rate: 0.0,
            retransmit_rate: 0.0,
            effective_mtu: 1452,
            ram_offloaded_layers: 0,
            predicted_h2d_ms_per_step: 0.0,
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
            available_vram_mb: 8192,
            available_ram_mb: 16384,
            compute_score: 1.0,
            loss_rate: 0.0,
            retransmit_rate: 0.0,
            effective_mtu: 1452,
            ram_offloaded_layers: 0,
            predicted_h2d_ms_per_step: 0.0,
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
            available_vram_mb: 8192,
            available_ram_mb: 16384,
            compute_score: 1.0,
            loss_rate: 0.0,
            retransmit_rate: 0.0,
            effective_mtu: 1452,
            ram_offloaded_layers: 0,
            predicted_h2d_ms_per_step: 0.0,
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

fn make_candidate(
    peer_id: &str,
    start: u16,
    end: u16,
    ewma_rtt_ms: f64,
    listen_addr: &str,
    available_vram_mb: u32,
) -> CandidateStageNode {
    CandidateStageNode {
        peer_id: peer_id.into(),
        layer_range: LayerRange { start, end },
        ewma_rtt_ms,
        jitter_ms: 0.2,
        bandwidth_mbps: 1000.0,
        active_sessions: 0,
        listen_addr: listen_addr.into(),
        queue_depth: 0,
        rolling_tok_per_sec: 0.0,
        available_vram_mb,
        available_ram_mb: 14336,
        compute_score: 1.0,
        loss_rate: 0.0,
        retransmit_rate: 0.0,
        effective_mtu: 1452,
        ram_offloaded_layers: 0,
        predicted_h2d_ms_per_step: 0.0,
    }
}

#[test]
fn gpu_preferred_excludes_idle_low_rtt_cpu_worker_when_two_gpus_cover_0_to_28() {
    let candidates = vec![
        make_candidate("harmony-worker-0-cpu", 0, 12, 0.4, "192.168.0.50:7777", 0),
        make_candidate("gpu-1660", 0, 12, 1.5, "192.168.0.179:7777", 6144),
        make_candidate("gpu-1070", 12, 28, 1.5, "192.168.0.179:7778", 8192),
    ];

    let solved =
        solve_min_latency_pipeline_with_policy(&candidates, 28, PathSolverPolicy::default())
            .expect("two GPUs should cover [0, 28)");

    assert_eq!(solved.peer_ids, vec!["gpu-1660", "gpu-1070"]);
    assert!(!solved.used_cpu_spillover);
    assert_eq!(solved.cross_host_hops, 0);
}

#[test]
fn gpu_preferred_spills_over_to_cpu_when_gpu_covers_only_0_to_16_of_28() {
    let candidates = vec![
        make_candidate("gpu-1660", 0, 16, 1.5, "192.168.0.179:7777", 6144),
        make_candidate("optiplex-cpu", 16, 28, 0.8, "192.168.0.50:7777", 0),
    ];

    let solved =
        solve_min_latency_pipeline_with_policy(&candidates, 28, PathSolverPolicy::default())
            .expect("GPU + CPU spillover should cover [0, 28)");

    assert_eq!(solved.peer_ids, vec!["gpu-1660", "optiplex-cpu"]);
    assert!(solved.used_cpu_spillover);
    assert_eq!(solved.cross_host_hops, 1);
}

#[test]
fn three_cpu_laptops_form_optimal_contiguous_route_when_zero_gpus_exist() {
    let candidates = vec![
        make_candidate("laptop-a", 0, 9, 2.0, "192.168.0.101:7777", 0),
        make_candidate("laptop-b", 9, 18, 2.5, "192.168.0.102:7777", 0),
        make_candidate("laptop-c", 18, 28, 3.0, "192.168.0.103:7777", 0),
    ];

    let solved = solve_min_latency_pipeline(&candidates, 28).expect("3 CPU laptops cover [0, 28)");
    assert_eq!(solved.peer_ids, vec!["laptop-a", "laptop-b", "laptop-c"]);
    assert!(solved.used_cpu_spillover);
    assert_eq!(solved.cross_host_hops, 2);
}

#[test]
fn co_located_same_host_gpus_beat_cross_host_alternating_route_under_ping_jitter() {
    let mut gpu0_host_a = make_candidate("host-a-gpu0", 0, 12, 2.0, "192.168.0.179:7777", 6144);
    gpu0_host_a.jitter_ms = 1.2;
    let mut gpu1_host_a = make_candidate("host-a-gpu1", 12, 28, 2.0, "192.168.0.179:7778", 8192);
    gpu1_host_a.jitter_ms = 1.2;

    // Cross-host alternative has slightly lower RTT and 0 jitter, but crosses host boundary.
    let gpu1_host_b = make_candidate("host-b-gpu1", 12, 28, 0.9, "192.168.0.180:7777", 8192);

    let solved = solve_min_latency_pipeline(&[gpu0_host_a, gpu1_host_a, gpu1_host_b], 28)
        .expect("co-located route");

    assert_eq!(solved.peer_ids, vec!["host-a-gpu0", "host-a-gpu1"]);
    assert_eq!(solved.cross_host_hops, 0);
}

#[test]
fn path_solver_covers_ipv6_single_stage_allow_cpu_and_error_edges() {
    // JitterEstimator edge cases: negative / NaN ignored, ewma_rtt_ms & effective_rtt_ms
    let mut est = JitterEstimator::new();
    est.observe(-1.0);
    est.observe(f64::NAN);
    est.observe(10.0);
    est.observe(14.0);
    assert!(est.ewma_rtt_ms() > 10.0);
    assert!(est.effective_rtt_ms() > est.ewma_rtt_ms());

    // total_layers == 0 and empty/invalid candidates
    let empty_err = solve_min_latency_pipeline(&[], 0).expect_err("0 layers");
    assert!(empty_err.to_string().contains("total_layers"));

    let no_valid =
        solve_min_latency_pipeline(&[make_candidate("bad", 10, 5, 1.0, "invalid-addr", 0)], 28)
            .expect_err("invalid range");
    assert!(no_valid.to_string().contains("no valid"));

    // GpuOnly with zero GPU candidates
    let cpu_only = vec![make_candidate("cpu-0", 0, 28, 1.0, "[::1]:7777", 0)];
    let gpu_only_err = solve_min_latency_pipeline_with_policy(
        &cpu_only,
        28,
        PathSolverPolicy {
            spillover: protocol::SpilloverPolicy::GpuOnly,
            cross_host_hop_penalty_ms: 0.0,
        },
    )
    .expect_err("GpuOnly with no GPUs");
    assert!(gpu_only_err.to_string().contains("no GPU"));

    // Single-stage full-model GPU route (is_first && is_last) with zero compute_score & bandwidth
    let mut single = make_candidate("single-gpu", 0, 28, 2.0, "[::1]:7777", 8192);
    single.bandwidth_mbps = 0.0;
    single.compute_score = 0.0;
    let solved_single = solve_min_latency_pipeline_with_policy(
        &[single],
        28,
        PathSolverPolicy {
            spillover: protocol::SpilloverPolicy::AllowCpuHotPath,
            cross_host_hop_penalty_ms: 0.0,
        },
    )
    .expect("single stage");
    assert_eq!(solved_single.peer_ids, vec!["single-gpu"]);
    assert_eq!(solved_single.cross_host_hops, 0);

    // IPv6 same-host, same-/64, and cross-WAN hops + AllowCpuHotPath + equal-cost tie-breaking
    let v6_a = make_candidate("v6-a", 0, 14, 1.0, "[2001:db8:1::1]:7777", 4096);
    let v6_b_same_64 = make_candidate("v6-b", 14, 28, 1.0, "[2001:db8:1::2]:7777", 4096);
    let v6_c_wan = make_candidate("v6-c", 14, 28, 1.0, "[2001:db8:99::2]:7777", 4096);
    let solved_v6 =
        solve_min_latency_pipeline(&[v6_a, v6_b_same_64, v6_c_wan], 28).expect("IPv6 route");
    assert_eq!(solved_v6.peer_ids, vec!["v6-a", "v6-b"]);
    assert_eq!(solved_v6.cross_host_hops, 1);

    // Self-loop / duplicate peer_id across stages + zero cross-host penalty WAN hop
    let dup0 = make_candidate("dup-peer", 0, 14, 1.0, "bad-addr", 4096);
    let dup1 = make_candidate("dup-peer", 14, 28, 1.0, "bad-addr", 4096);
    let policy_dup = PathSolverPolicy {
        spillover: protocol::SpilloverPolicy::GpuPreferred,
        cross_host_hop_penalty_ms: 0.0,
    };
    let solved_dup = solve_min_latency_pipeline_with_policy(&[dup0.clone(), dup1], 28, policy_dup)
        .expect("same peer_id across stages");
    assert_eq!(solved_dup.cross_host_hops, 0);

    // Exercise Debug/Clone/PartialEq derives for coverage
    assert!(!format!("{:?}", est.clone()).is_empty());
    assert!(!format!("{:?}", dup0).is_empty());
    assert_eq!(policy_dup, policy_dup.clone());
    assert!(!format!("{:?}", policy_dup).is_empty());
    assert!(!format!("{:?}", solved_dup.clone()).is_empty());
}

#[test]
fn gpu_only_policy_rejects_cpu_spillover_with_clear_error() {
    let candidates = vec![
        make_candidate("gpu-1660", 0, 16, 1.5, "192.168.0.179:7777", 6144),
        make_candidate("optiplex-cpu", 16, 28, 0.8, "192.168.0.50:7777", 0),
    ];

    let policy = PathSolverPolicy {
        spillover: protocol::SpilloverPolicy::GpuOnly,
        ..PathSolverPolicy::default()
    };
    let err = solve_min_latency_pipeline_with_policy(&candidates, 28, policy)
        .expect_err("GpuOnly must reject partial GPU coverage requiring CPU");
    assert!(
        err.to_string().contains("GpuOnly") || err.to_string().contains("GPU"),
        "unexpected error: {err}"
    );
}

#[test]
fn link_loss_and_ram_offload_penalties_steer_planner_to_clean_vram_replica() {
    let mut lossy_wifi = make_candidate("wifi-lossy", 0, 14, 2.0, "192.168.0.10:7777", 8192);
    lossy_wifi.loss_rate = 0.12;
    lossy_wifi.retransmit_rate = 0.10;
    lossy_wifi.effective_mtu = 1280;

    let clean_lan = make_candidate("lan-clean", 0, 14, 5.0, "192.168.0.11:7777", 8192);
    let tail = make_candidate("tail", 14, 28, 2.0, "192.168.0.11:7778", 8192);

    let solved_link =
        solve_min_latency_pipeline(&[lossy_wifi, clean_lan, tail.clone()], 28).expect("valid");
    assert_eq!(solved_link.peer_ids, vec!["lan-clean", "tail"]);

    let mut ram_heavy = make_candidate("ram-offload", 0, 14, 2.0, "192.168.0.12:7777", 8192);
    ram_heavy.ram_offloaded_layers = 10;
    ram_heavy.predicted_h2d_ms_per_step = 20.0;
    ram_heavy.rolling_tok_per_sec = 40.0;

    let mut vram_only = make_candidate("vram-only", 0, 14, 4.0, "192.168.0.13:7777", 8192);
    vram_only.rolling_tok_per_sec = 40.0;

    let solved_offload =
        solve_min_latency_pipeline(&[ram_heavy, vram_only, tail], 28).expect("valid");
    assert_eq!(solved_offload.peer_ids, vec!["vram-only", "tail"]);
}
