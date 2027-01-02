//! Unit tests for [`super::route_pin`].

use super::route_pin::{PinnedRouteCache, RoutePinPolicy};
use control_plane::registry::PeerInfo;
use latency_engine::{
    solve_min_latency_pipeline_with_policy, CandidateStageNode, PathSolverPolicy, SolvedRoute,
};
use protocol::{ExecutionMode, LayerRange, LoadMetrics, PeerCapability, SpilloverPolicy};

#[allow(clippy::too_many_arguments)]
fn make_peer_info(
    id: &str,
    start: u16,
    end: u16,
    listen_addr: &str,
    vram_mb: u32,
    ewma_rtt_ms: f64,
    queue_depth: u32,
    rolling_tok_per_sec: f32,
) -> (PeerInfo, CandidateStageNode) {
    let cap = PeerCapability {
        peer_id: id.into(),
        available_ram_mb: 16384,
        available_vram_mb: vram_mb,
        compute_score: if vram_mb > 0 { 4.0 } else { 1.0 },
        rtt_bucket_ms: ewma_rtt_ms.round().max(1.0) as u16,
        layer_range: LayerRange { start, end },
        quantization_capable: true,
        uptime_pct: 100.0,
        execution_mode: ExecutionMode::TensorSlice,
        listen_addr: listen_addr.to_string(),
        vocab_fingerprint: 1,
        answers_subqueries: false,
        token_input: false,
        total_layers: Some(28),
        advertised_models: Vec::new(),
        specialization: Default::default(),
        advertised_adapters: Vec::new(),
        activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
        build_sha: None,
        compiled_backends: Vec::new(),
    };
    let info = PeerInfo {
        capability: cap,
        role: protocol::NodeRole::ComputeWorker,
        load: LoadMetrics {
            queue_depth,
            rolling_tok_per_sec,
            ..LoadMetrics::default()
        },
        knowledge: None,
        kv_prefix_bloom: Vec::new(),
        kv_block_tokens: 0,
        rtt_ms: Some(ewma_rtt_ms),
        provisional: false,
    };
    let cand = CandidateStageNode {
        peer_id: id.to_string(),
        layer_range: LayerRange { start, end },
        ewma_rtt_ms,
        jitter_ms: 0.0,
        bandwidth_mbps: 100.0,
        active_sessions: 0,
        listen_addr: listen_addr.to_string(),
        queue_depth,
        rolling_tok_per_sec,
        available_vram_mb: vram_mb,
        available_ram_mb: 16384,
        compute_score: if vram_mb > 0 { 4.0 } else { 1.0 },
        loss_rate: 0.0,
        retransmit_rate: 0.0,
        effective_mtu: 1452,
        ram_offloaded_layers: 0,
        predicted_h2d_ms_per_step: 0.0,
    };
    (info, cand)
}

#[test]
fn pinned_route_resists_sub_hysteresis_rtt_jitter_across_gossip_refreshes() {
    let mut cache = PinnedRouteCache::new(RoutePinPolicy::default());

    let (i_a0, c_a0) = make_peer_info("gpu-a0", 0, 12, "192.168.0.10:9000", 6144, 1.0, 0, 80.0);
    let (i_b0, c_b0) = make_peer_info("gpu-b0", 0, 12, "192.168.0.10:9001", 6144, 2.0, 0, 80.0);
    let (i_1, c_1) = make_peer_info("gpu-1", 12, 28, "192.168.0.10:9002", 8192, 1.0, 0, 80.0);

    let infos = vec![i_a0, i_b0, i_1];
    let cands = vec![c_a0, c_b0, c_1];
    let solved = solve_min_latency_pipeline_with_policy(&cands, 28, PathSolverPolicy::default())
        .expect("initial route");
    let first = cache.select_or_keep(&solved, &infos, &cands, 28);
    assert_eq!(first[0].peer_id.as_str(), "gpu-a0");
    assert_eq!(first[1].peer_id.as_str(), "gpu-1");

    for cycle in 0..50 {
        let jitter_delta = 1.5 + ((cycle % 5) as f64) * 0.5;
        let (i_a0, c_a0) = make_peer_info(
            "gpu-a0",
            0,
            12,
            "192.168.0.10:9000",
            6144,
            1.0 + jitter_delta,
            0,
            80.0,
        );
        let (i_b0, c_b0) = make_peer_info("gpu-b0", 0, 12, "192.168.0.10:9001", 6144, 1.0, 0, 80.0);
        let (i_1, c_1) = make_peer_info("gpu-1", 12, 28, "192.168.0.10:9002", 8192, 1.0, 0, 80.0);

        let infos = vec![i_a0, i_b0, i_1];
        let cands = vec![c_a0, c_b0, c_1];
        let challenger =
            solve_min_latency_pipeline_with_policy(&cands, 28, PathSolverPolicy::default())
                .expect("challenger");
        assert_eq!(challenger.peer_ids[0], "gpu-b0");

        let selected = cache.select_or_keep(&challenger, &infos, &cands, 28);
        assert_eq!(
            selected[0].peer_id.as_str(),
            "gpu-a0",
            "pinned route should resist sub-hysteresis jitter on cycle {cycle}"
        );
    }

    let (i_a0, c_a0) = make_peer_info("gpu-a0", 0, 12, "192.168.0.10:9000", 6144, 30.0, 0, 80.0);
    let (i_b0, c_b0) = make_peer_info("gpu-b0", 0, 12, "192.168.0.10:9001", 6144, 1.0, 0, 80.0);
    let (i_1, c_1) = make_peer_info("gpu-1", 12, 28, "192.168.0.10:9002", 8192, 1.0, 0, 80.0);
    let infos = vec![i_a0, i_b0, i_1];
    let cands = vec![c_a0, c_b0, c_1];
    let challenger =
        solve_min_latency_pipeline_with_policy(&cands, 28, PathSolverPolicy::default()).unwrap();
    // Within 10s dwell, even a 29ms RTT jump on healthy gpu-a0 does not flap the pinned route;
    // once dwell (>= 10s) elapses, the route switches cleanly to gpu-b0.
    let kept_during_dwell = cache.select_or_keep(&challenger, &infos, &cands, 28);
    assert_eq!(kept_during_dwell[0].peer_id.as_str(), "gpu-a0");
    let selected = cache.select_or_keep_at(
        &challenger,
        &infos,
        &cands,
        28,
        std::time::Instant::now() + std::time::Duration::from_secs(11),
    );
    assert_eq!(selected[0].peer_id.as_str(), "gpu-b0");
}

#[test]
fn pinned_route_immediately_upgrades_from_cpu_spillover_when_full_gpu_pipeline_registers() {
    let mut cache = PinnedRouteCache::new(RoutePinPolicy::default());

    let (i_g0, c_g0) = make_peer_info("gpu-0", 0, 12, "192.168.0.10:9000", 6144, 1.0, 0, 80.0);
    let (i_cpu, c_cpu) = make_peer_info("cpu-0", 12, 28, "192.168.0.20:9000", 0, 0.5, 0, 10.0);
    let infos = vec![i_g0.clone(), i_cpu.clone()];
    let cands = vec![c_g0.clone(), c_cpu.clone()];
    let initial =
        solve_min_latency_pipeline_with_policy(&cands, 28, PathSolverPolicy::default()).unwrap();
    assert!(initial.used_cpu_spillover);
    let pinned = cache.select_or_keep(&initial, &infos, &cands, 28);
    assert_eq!(pinned[1].peer_id.as_str(), "cpu-0");

    let (i_g1, c_g1) = make_peer_info("gpu-1", 12, 28, "192.168.0.10:9001", 8192, 1.5, 0, 80.0);
    let infos = vec![i_g0, i_cpu, i_g1];
    let cands = vec![c_g0, c_cpu, c_g1];
    let challenger =
        solve_min_latency_pipeline_with_policy(&cands, 28, PathSolverPolicy::default()).unwrap();
    assert!(!challenger.used_cpu_spillover);

    let upgraded = cache.select_or_keep(&challenger, &infos, &cands, 28);
    assert_eq!(upgraded[1].peer_id.as_str(), "gpu-1");
}

#[test]
fn pinned_route_switches_immediately_when_pinned_stage_becomes_unhealthy_or_splits_layers() {
    let mut cache = PinnedRouteCache::new(RoutePinPolicy::default());

    let (i_a0, c_a0) = make_peer_info("gpu-a0", 0, 12, "192.168.0.10:9000", 6144, 1.0, 0, 80.0);
    let (i_b0, c_b0) = make_peer_info("gpu-b0", 0, 12, "192.168.0.10:9001", 6144, 2.0, 0, 80.0);
    let (i_1, c_1) = make_peer_info("gpu-1", 12, 28, "192.168.0.10:9002", 8192, 1.0, 0, 80.0);

    let infos = vec![i_a0, i_b0.clone(), i_1.clone()];
    let cands = vec![c_a0, c_b0.clone(), c_1.clone()];
    let initial =
        solve_min_latency_pipeline_with_policy(&cands, 28, PathSolverPolicy::default()).unwrap();
    assert_eq!(
        cache.select_or_keep(&initial, &infos, &cands, 28)[0]
            .peer_id
            .as_str(),
        "gpu-a0"
    );

    let infos_unhealthy = vec![i_b0.clone(), i_1.clone()];
    let cands_unhealthy = vec![c_b0.clone(), c_1.clone()];
    let challenger =
        solve_min_latency_pipeline_with_policy(&cands_unhealthy, 28, PathSolverPolicy::default())
            .unwrap();
    let selected = cache.select_or_keep(&challenger, &infos_unhealthy, &cands_unhealthy, 28);
    assert_eq!(selected[0].peer_id.as_str(), "gpu-b0");

    let (i_b0_split, c_b0_split) =
        make_peer_info("gpu-b0", 0, 6, "192.168.0.10:9001", 6144, 2.0, 0, 80.0);
    let (i_c0, c_c0) = make_peer_info("gpu-c0", 0, 12, "192.168.0.10:9003", 6144, 2.5, 0, 80.0);
    let infos_split = vec![i_b0_split, i_c0, i_1];
    let cands_split = vec![c_b0_split, c_c0, c_1];
    let challenger_split =
        solve_min_latency_pipeline_with_policy(&cands_split, 28, PathSolverPolicy::default())
            .unwrap();
    let selected_split = cache.select_or_keep(&challenger_split, &infos_split, &cands_split, 28);
    assert_eq!(selected_split[0].peer_id.as_str(), "gpu-c0");
}

#[test]
fn pinned_route_switches_when_challenger_reduces_cross_host_hops() {
    let mut cache = PinnedRouteCache::new(RoutePinPolicy {
        latency_hysteresis_ms: 50.0,
        ..RoutePinPolicy::default()
    });

    let (i_g0, c_g0) = make_peer_info("gpu-0", 0, 12, "192.168.0.10:9000", 6144, 1.0, 0, 80.0);
    let (i_g1_remote, c_g1_remote) = make_peer_info(
        "gpu-1-remote",
        12,
        28,
        "192.168.0.20:9000",
        8192,
        1.0,
        0,
        80.0,
    );
    let infos = vec![i_g0.clone(), i_g1_remote.clone()];
    let cands = vec![c_g0.clone(), c_g1_remote.clone()];
    let initial =
        solve_min_latency_pipeline_with_policy(&cands, 28, PathSolverPolicy::default()).unwrap();
    assert_eq!(initial.cross_host_hops, 1);
    let pinned = cache.select_or_keep(&initial, &infos, &cands, 28);
    assert_eq!(pinned[1].peer_id.as_str(), "gpu-1-remote");

    let (i_g1_local, c_g1_local) = make_peer_info(
        "gpu-1-local",
        12,
        28,
        "192.168.0.10:9001",
        8192,
        1.5,
        0,
        80.0,
    );
    let infos = vec![i_g0, i_g1_remote, i_g1_local];
    let cands = vec![c_g0, c_g1_remote, c_g1_local];
    let challenger =
        solve_min_latency_pipeline_with_policy(&cands, 28, PathSolverPolicy::default()).unwrap();
    assert_eq!(challenger.cross_host_hops, 0);

    let selected = cache.select_or_keep(&challenger, &infos, &cands, 28);
    assert_eq!(selected[1].peer_id.as_str(), "gpu-1-local");
}

#[test]
fn pinned_route_switches_on_queue_overload_and_honors_allow_cpu_policy() {
    let mut cache = PinnedRouteCache::new(RoutePinPolicy {
        latency_hysteresis_ms: 100.0,
        overload_queue_threshold: 2,
        spillover: SpilloverPolicy::GpuPreferred,
        ..RoutePinPolicy::default()
    });

    let (i_a0, c_a0) = make_peer_info("gpu-a0", 0, 12, "192.168.0.10:9000", 6144, 1.0, 0, 80.0);
    let (i_b0, c_b0) = make_peer_info("gpu-b0", 0, 12, "192.168.0.10:9001", 6144, 2.0, 0, 80.0);
    let (i_1, c_1) = make_peer_info("gpu-1", 12, 28, "192.168.0.10:9002", 8192, 1.0, 0, 80.0);
    let infos = vec![i_a0, i_b0, i_1];
    let cands = vec![c_a0, c_b0, c_1];
    let initial =
        solve_min_latency_pipeline_with_policy(&cands, 28, PathSolverPolicy::default()).unwrap();
    assert_eq!(
        cache.select_or_keep(&initial, &infos, &cands, 28)[0]
            .peer_id
            .as_str(),
        "gpu-a0"
    );

    let (i_a0_busy, c_a0_busy) =
        make_peer_info("gpu-a0", 0, 12, "192.168.0.10:9000", 6144, 1.0, 3, 80.0);
    let (i_b0_idle, c_b0_idle) =
        make_peer_info("gpu-b0", 0, 12, "192.168.0.10:9001", 6144, 2.0, 0, 80.0);
    let (i_1_idle, c_1_idle) =
        make_peer_info("gpu-1", 12, 28, "192.168.0.10:9002", 8192, 1.0, 0, 80.0);
    let infos_busy = vec![i_a0_busy, i_b0_idle, i_1_idle];
    let cands_busy = vec![c_a0_busy, c_b0_idle, c_1_idle];
    let challenger_idle =
        solve_min_latency_pipeline_with_policy(&cands_busy, 28, PathSolverPolicy::default())
            .unwrap();
    let selected = cache.select_or_keep(&challenger_idle, &infos_busy, &cands_busy, 28);
    assert_eq!(selected[0].peer_id.as_str(), "gpu-b0");

    cache.clear();
    assert!(cache.pinned_route().is_none());
    assert_eq!(cache.policy().overload_queue_threshold, 2);

    let mut allow_cpu_cache = PinnedRouteCache::new(RoutePinPolicy {
        latency_hysteresis_ms: 50.0,
        overload_queue_threshold: 2,
        spillover: SpilloverPolicy::AllowCpuHotPath,
        ..RoutePinPolicy::default()
    });
    let (i_g0, c_g0) = make_peer_info("gpu-0", 0, 12, "192.168.0.10:9000", 6144, 1.0, 0, 80.0);
    let (i_cpu, c_cpu) = make_peer_info("cpu-0", 12, 28, "192.168.0.10:9001", 0, 1.0, 0, 80.0);
    let (i_g1, c_g1) = make_peer_info("gpu-1", 12, 28, "192.168.0.10:9002", 8192, 1.0, 0, 80.0);
    let infos_cpu = vec![i_g0.clone(), i_cpu.clone()];
    let cands_cpu = vec![c_g0.clone(), c_cpu.clone()];
    let cpu_route = SolvedRoute {
        peer_ids: vec!["gpu-0".into(), "cpu-0".into()],
        stages: vec![c_g0.clone(), c_cpu.clone()],
        estimated_latency_ms: 15.0,
        cross_host_hops: 0,
        used_cpu_spillover: true,
    };
    assert_eq!(
        allow_cpu_cache.select_or_keep(&cpu_route, &infos_cpu, &cands_cpu, 28)[1]
            .peer_id
            .as_str(),
        "cpu-0"
    );
    let gpu_challenger = SolvedRoute {
        peer_ids: vec!["gpu-0".into(), "gpu-1".into()],
        stages: vec![c_g0.clone(), c_g1.clone()],
        estimated_latency_ms: 12.0,
        cross_host_hops: 0,
        used_cpu_spillover: false,
    };
    let infos_both = vec![i_g0, i_cpu, i_g1];
    let cands_valid = vec![c_g0, c_cpu, c_g1];
    let kept = allow_cpu_cache.select_or_keep(&gpu_challenger, &infos_both, &cands_valid, 28);
    assert_eq!(kept[1].peer_id.as_str(), "cpu-0");
}

#[test]
fn should_keep_pinned_handles_empty_missing_candidate_gpu_only_and_uncovered_edges() {
    use super::route_pin::should_keep_pinned;

    let (i_g0, c_g0) = make_peer_info("gpu-0", 0, 12, "192.168.0.10:9000", 6144, 1.0, 0, 80.0);
    let (i_cpu, c_cpu) = make_peer_info("cpu-0", 12, 28, "192.168.0.10:9001", 0, 1.0, 0, 80.0);
    let challenger = SolvedRoute {
        peer_ids: vec!["gpu-0".into()],
        stages: vec![c_g0.clone()],
        estimated_latency_ms: 5.0,
        cross_host_hops: 0,
        used_cpu_spillover: false,
    };

    // Empty pinned or zero total_layers
    assert!(!should_keep_pinned(
        RoutePinPolicy::default(),
        &[],
        &challenger,
        std::slice::from_ref(&i_g0),
        std::slice::from_ref(&c_g0),
        28,
    ));
    assert!(!should_keep_pinned(
        RoutePinPolicy::default(),
        std::slice::from_ref(&i_g0.capability),
        &challenger,
        std::slice::from_ref(&i_g0),
        std::slice::from_ref(&c_g0),
        0,
    ));

    // Pinned peer missing from candidates
    assert!(!should_keep_pinned(
        RoutePinPolicy::default(),
        std::slice::from_ref(&i_g0.capability),
        &challenger,
        std::slice::from_ref(&i_g0),
        &[],
        28,
    ));

    // GpuOnly rejects CPU peer in pinned
    assert!(!should_keep_pinned(
        RoutePinPolicy {
            spillover: SpilloverPolicy::GpuOnly,
            ..RoutePinPolicy::default()
        },
        &[i_g0.capability.clone(), i_cpu.capability.clone()],
        &challenger,
        &[i_g0.clone(), i_cpu],
        &[c_g0.clone(), c_cpu],
        28,
    ));

    // Pinned route fails to cover total_layers (e.g. total_layers = 32, pinned covers 0..12)
    assert!(!should_keep_pinned(
        RoutePinPolicy::default(),
        std::slice::from_ref(&i_g0.capability),
        &challenger,
        std::slice::from_ref(&i_g0),
        std::slice::from_ref(&c_g0),
        32,
    ));

    // select_or_keep clears pinned when challenger peers are absent from healthy_infos
    let mut cache = PinnedRouteCache::new(RoutePinPolicy::default());
    let unresolved = cache.select_or_keep(&challenger, &[], &[], 28);
    assert!(unresolved.is_empty());
    assert!(cache.pinned_route().is_none());
}

#[test]
fn pinned_route_enforces_anti_flap_dwell_and_cooldown_on_wifi_jitter() {
    use std::time::{Duration, Instant};

    let policy = RoutePinPolicy {
        latency_hysteresis_ms: 5.0,
        min_dwell: Duration::from_secs(10),
        switch_cooldown: Duration::from_secs(12),
        ..RoutePinPolicy::default()
    };
    let mut cache = PinnedRouteCache::new(policy);
    let t0 = Instant::now();

    let (i_a0, c_a0) = make_peer_info("gpu-a0", 0, 12, "192.168.0.10:9000", 6144, 1.0, 0, 80.0);
    let (i_b0, c_b0) = make_peer_info("gpu-b0", 0, 12, "192.168.0.10:9001", 6144, 2.0, 0, 80.0);
    let (i_1, c_1) = make_peer_info("gpu-1", 12, 28, "192.168.0.10:9002", 8192, 1.0, 0, 80.0);
    let infos = vec![i_a0, i_b0, i_1];
    let cands = vec![c_a0, c_b0, c_1];
    let initial =
        solve_min_latency_pipeline_with_policy(&cands, 28, PathSolverPolicy::default()).unwrap();
    let p0 = cache.select_or_keep_at(&initial, &infos, &cands, 28, t0);
    assert_eq!(p0[0].peer_id.as_str(), "gpu-a0");

    // Transient Wi-Fi spike on gpu-a0 at t0 + 3s (< 10s dwell): must stay pinned to gpu-a0.
    let (i_a0_sp, c_a0_sp) =
        make_peer_info("gpu-a0", 0, 12, "192.168.0.10:9000", 6144, 40.0, 0, 80.0);
    let (i_b0_ok, c_b0_ok) =
        make_peer_info("gpu-b0", 0, 12, "192.168.0.10:9001", 6144, 1.0, 0, 80.0);
    let (i_1_ok, c_1_ok) = make_peer_info("gpu-1", 12, 28, "192.168.0.10:9002", 8192, 1.0, 0, 80.0);
    let infos_sp = vec![i_a0_sp, i_b0_ok, i_1_ok];
    let cands_sp = vec![c_a0_sp, c_b0_ok, c_1_ok];
    let chal =
        solve_min_latency_pipeline_with_policy(&cands_sp, 28, PathSolverPolicy::default()).unwrap();
    let p1 = cache.select_or_keep_at(&chal, &infos_sp, &cands_sp, 28, t0 + Duration::from_secs(3));
    assert_eq!(p1[0].peer_id.as_str(), "gpu-a0");

    // At t0 + 11s (>= 10s dwell): switches to gpu-b0 and arms 12s switch_cooldown.
    let p2 = cache.select_or_keep_at(
        &chal,
        &infos_sp,
        &cands_sp,
        28,
        t0 + Duration::from_secs(11),
    );
    assert_eq!(p2[0].peer_id.as_str(), "gpu-b0");

    // At t0 + 21s (10s since switch, < 12s cooldown): even if gpu-b0 spikes to 20ms, cooldown holds gpu-b0.
    let (i_b0_sp, c_b0_sp) =
        make_peer_info("gpu-b0", 0, 12, "192.168.0.10:9001", 6144, 20.0, 0, 80.0);
    let infos_rec = vec![infos[0].clone(), i_b0_sp, infos[2].clone()];
    let cands_rec = vec![cands[0].clone(), c_b0_sp, cands[2].clone()];
    let rec_chal =
        solve_min_latency_pipeline_with_policy(&cands_rec, 28, PathSolverPolicy::default())
            .unwrap();
    let p3 = cache.select_or_keep_at(
        &rec_chal,
        &infos_rec,
        &cands_rec,
        28,
        t0 + Duration::from_secs(21),
    );
    assert_eq!(p3[0].peer_id.as_str(), "gpu-b0");

    // At t0 + 24s (>= 12s cooldown): switches back to faster gpu-a0.
    let p4 = cache.select_or_keep_at(
        &rec_chal,
        &infos_rec,
        &cands_rec,
        28,
        t0 + Duration::from_secs(24),
    );
    assert_eq!(p4[0].peer_id.as_str(), "gpu-a0");
}
