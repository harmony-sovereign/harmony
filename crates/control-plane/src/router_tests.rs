use super::*;

fn peer(id: &str, start: u16, end: u16) -> PeerCapability {
    PeerCapability {
        peer_id: id.into(),
        available_ram_mb: 8192,
        available_vram_mb: 0,
        compute_score: 1.0,
        rtt_bucket_ms: 10,
        layer_range: LayerRange { start, end },
        quantization_capable: true,
        uptime_pct: 100.0,
        execution_mode: ExecutionMode::TensorSlice,
        listen_addr: String::new(),
        vocab_fingerprint: 0,
        answers_subqueries: false,
        token_input: false,
        total_layers: Some(32),
        advertised_models: Vec::new(),
        specialization: protocol::ComputeSpecialization::default(),
        advertised_adapters: Vec::new(),
        activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
        build_sha: None,
        compiled_backends: Vec::new(),
    }
}

#[test]
fn next_uncovered_starts_at_layer_zero() {
    let router = PipelineRouter::new(vec![]);
    let r = router.next_uncovered_range(32, 8192, 512, 8).unwrap();
    assert_eq!((r.start, r.end), (0, 8));
}

#[test]
fn next_uncovered_skips_covered_and_fills_gaps() {
    let router = PipelineRouter::new(vec![peer("a", 0, 8), peer("c", 16, 24)]);
    let r = router.next_uncovered_range(32, 8192, 512, 8).unwrap();
    assert_eq!((r.start, r.end), (8, 16));
}

#[test]
fn next_uncovered_respects_memory_budget_and_gap_size() {
    let router = PipelineRouter::new(vec![peer("a", 0, 6), peer("c", 8, 32)]);
    // Gap is 6..8 (2 layers) even though 8 would fit.
    let r = router.next_uncovered_range(32, 8192, 512, 8).unwrap();
    assert_eq!((r.start, r.end), (6, 8));
    // Budget for only 3 layers on an empty pipeline.
    let empty = PipelineRouter::new(vec![]);
    let r = empty.next_uncovered_range(32, 1600, 512, 8).unwrap();
    assert_eq!((r.start, r.end), (0, 3));
}

#[test]
fn next_uncovered_none_when_full_or_too_small() {
    let full = PipelineRouter::new(vec![peer("a", 0, 32)]);
    assert!(full.next_uncovered_range(32, 8192, 512, 8).is_none());
    let empty = PipelineRouter::new(vec![]);
    assert!(empty.next_uncovered_range(32, 100, 512, 8).is_none());
}

#[test]
fn tensor_pipeline_ignores_whole_model_peers() {
    let mut whole = peer("whole", 0, 32);
    whole.execution_mode = ExecutionMode::WholeModelToken;
    whole.rtt_bucket_ms = 1; // would win on RTT if it were eligible
    let router = PipelineRouter::new(vec![whole.clone(), peer("a", 0, 16), peer("b", 16, 32)]);
    let route = router.select_pipeline(32).unwrap();
    assert_eq!(
        route.iter().map(|p| p.peer_id.as_str()).collect::<Vec<_>>(),
        ["a", "b"]
    );

    // A lone whole-model peer is not a tensor pipeline.
    assert!(PipelineRouter::new(vec![whole])
        .select_pipeline(32)
        .is_err());
}

#[test]
fn whole_model_peers_do_not_count_as_covering_tensor_layers() {
    let mut whole = peer("whole", 0, 32);
    whole.execution_mode = ExecutionMode::WholeModelToken;
    let router = PipelineRouter::new(vec![whole]);
    let r = router.next_uncovered_range(32, 8192, 512, 8).unwrap();
    assert_eq!((r.start, r.end), (0, 8));
    assert!(router.add_standby_for_layer(3).is_none());
}

#[test]
fn select_whole_model_peer_picks_lowest_rtt_full_range_peer() {
    let whole = |id: &str, rtt: u16, start: u16, end: u16| {
        let mut p = peer(id, start, end);
        p.execution_mode = ExecutionMode::WholeModelToken;
        p.rtt_bucket_ms = rtt;
        p
    };
    let router = PipelineRouter::new(vec![
        peer("tensor", 0, 32),
        whole("slow", 50, 0, 32),
        whole("fast", 5, 0, 32),
        whole("partial", 1, 0, 16),
    ]);
    assert_eq!(router.select_whole_model_peer(32).unwrap().peer_id, "fast");
    assert!(PipelineRouter::new(vec![peer("t", 0, 32)])
        .select_whole_model_peer(32)
        .is_err());
}
#[test]
fn backups_share_the_exact_range_and_exclude_the_primary() {
    let mut slow = peer("b-slow", 16, 32);
    slow.rtt_bucket_ms = 30;
    let router = PipelineRouter::new(vec![
        peer("a", 0, 16),
        peer("b", 16, 32),
        slow,
        peer("overlap", 8, 32),
    ]);
    let stages = router.select_pipeline_with_backups(32).unwrap();
    assert_eq!(stages.len(), 2);
    assert!(stages[0].backups.is_empty());
    assert_eq!(stages[1].primary.peer_id, "b");
    assert_eq!(
        stages[1]
            .backups
            .iter()
            .map(|p| p.peer_id.as_str())
            .collect::<Vec<_>>(),
        ["b-slow"]
    );
}

#[test]
fn replacement_skips_excluded_and_mismatched_ranges() {
    let router = PipelineRouter::new(vec![peer("a", 0, 16), peer("b", 0, 16), peer("c", 0, 8)]);
    let range = LayerRange { start: 0, end: 16 };
    assert_eq!(router.replacement_for(range, &["a"]).unwrap().peer_id, "b");
    assert!(router.replacement_for(range, &["a", "b"]).is_none());
}

#[test]
fn next_uncovered_ignores_empty_ranges() {
    let router = PipelineRouter::new(vec![peer("client", 0, 0)]);
    let r = router.next_uncovered_range(32, 8192, 512, 8).unwrap();
    assert_eq!(r.start, 0);
}

#[test]
fn test_pipeline_router_select_basic() {
    let peers = vec![
        PeerCapability {
            peer_id: "peer-a".into(),
            available_ram_mb: 8192,
            available_vram_mb: 4096,
            compute_score: 100.0,
            rtt_bucket_ms: 10,
            layer_range: LayerRange { start: 0, end: 8 },
            quantization_capable: true,
            uptime_pct: 99.5,
            execution_mode: ExecutionMode::TensorSlice,
            listen_addr: String::new(),
            vocab_fingerprint: 0,
            answers_subqueries: false,
            token_input: false,
            total_layers: Some(16),
            advertised_models: Vec::new(),
            specialization: protocol::ComputeSpecialization::default(),
            advertised_adapters: Vec::new(),
            activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
            build_sha: None,
            compiled_backends: Vec::new(),
        },
        PeerCapability {
            peer_id: "peer-b".into(),
            available_ram_mb: 16384,
            available_vram_mb: 8192,
            compute_score: 200.0,
            rtt_bucket_ms: 20,
            layer_range: LayerRange { start: 8, end: 16 },
            quantization_capable: true,
            uptime_pct: 99.5,
            execution_mode: ExecutionMode::TensorSlice,
            listen_addr: String::new(),
            vocab_fingerprint: 0,
            answers_subqueries: false,
            token_input: false,
            total_layers: Some(16),
            advertised_models: Vec::new(),
            specialization: protocol::ComputeSpecialization::default(),
            advertised_adapters: Vec::new(),
            activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
            build_sha: None,
            compiled_backends: Vec::new(),
        },
    ];

    let router = PipelineRouter::new(peers);
    let route = router.select_pipeline(16).expect("route should succeed");

    assert_eq!(route.len(), 2);
    assert_eq!(route[0].peer_id, "peer-a");
    assert_eq!(route[1].peer_id, "peer-b");
}

#[test]
fn test_pipeline_router_incomplete_coverage() {
    let peers = vec![PeerCapability {
        peer_id: "peer-a".into(),
        available_ram_mb: 8192,
        available_vram_mb: 4096,
        compute_score: 100.0,
        rtt_bucket_ms: 10,
        layer_range: LayerRange { start: 0, end: 8 },
        quantization_capable: true,
        uptime_pct: 99.5,
        execution_mode: ExecutionMode::TensorSlice,
        listen_addr: String::new(),
        vocab_fingerprint: 0,
        answers_subqueries: false,
        token_input: false,
        total_layers: Some(16),
        advertised_models: Vec::new(),
        specialization: protocol::ComputeSpecialization::default(),
        advertised_adapters: Vec::new(),
        activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
        build_sha: None,
        compiled_backends: Vec::new(),
    }];

    let router = PipelineRouter::new(peers);
    let result = router.select_pipeline(32);

    assert!(result.is_err(), "should fail with incomplete coverage");
}

#[test]
fn gpu_preferred_retains_cpu_worker_in_stage_backups_and_promotes_on_gpu_failure() {
    let mut cpu_standby = peer("harmony-worker-0", 0, 12);
    cpu_standby.available_vram_mb = 0;
    cpu_standby.rtt_bucket_ms = 1;
    cpu_standby.listen_addr = "192.168.0.50:7777".into();

    let mut gpu0 = peer("gpu-1660", 0, 12);
    gpu0.available_vram_mb = 6144;
    gpu0.rtt_bucket_ms = 3;
    gpu0.listen_addr = "192.168.0.179:7777".into();

    let mut gpu1 = peer("gpu-1070", 12, 28);
    gpu1.available_vram_mb = 8192;
    gpu1.rtt_bucket_ms = 3;
    gpu1.listen_addr = "192.168.0.179:7778".into();

    let router = PipelineRouter::new(vec![cpu_standby.clone(), gpu0, gpu1.clone()]);
    let stages = router
        .select_pipeline_with_backups_and_policy(28, protocol::SpilloverPolicy::GpuPreferred)
        .expect("GPU hot path with CPU standby");

    assert_eq!(stages.len(), 2);
    assert_eq!(stages[0].primary.peer_id, "gpu-1660");
    assert_eq!(stages[1].primary.peer_id, "gpu-1070");
    assert_eq!(
        stages[0]
            .backups
            .iter()
            .map(|p| p.peer_id.as_str())
            .collect::<Vec<_>>(),
        vec!["harmony-worker-0"]
    );

    // Simulate gpu-1660 failure: CPU standby is promoted automatically.
    let failover_router = PipelineRouter::new(vec![cpu_standby, gpu1]);
    let failover = failover_router
        .select_pipeline_with_policy(28, protocol::SpilloverPolicy::GpuPreferred)
        .expect("CPU standby should promote when GPU fails");
    assert_eq!(failover[0].peer_id, "harmony-worker-0");
    assert_eq!(failover[1].peer_id, "gpu-1070");
}

#[test]
fn router_gpu_only_rejects_cpu_spillover_and_colocated_gpus_beat_cross_host() {
    let mut gpu0 = peer("gpu-host-a-0", 0, 12);
    gpu0.available_vram_mb = 6144;
    gpu0.rtt_bucket_ms = 2;
    gpu0.listen_addr = "192.168.0.179:7777".into();

    let mut gpu1_same_host = peer("gpu-host-a-1", 12, 28);
    gpu1_same_host.available_vram_mb = 8192;
    gpu1_same_host.rtt_bucket_ms = 4;
    gpu1_same_host.listen_addr = "192.168.0.179:7778".into();

    let mut gpu1_other_host = peer("gpu-host-b-1", 12, 28);
    gpu1_other_host.available_vram_mb = 8192;
    gpu1_other_host.rtt_bucket_ms = 1;
    gpu1_other_host.listen_addr = "192.168.0.180:7778".into();

    let router = PipelineRouter::new(vec![gpu0.clone(), gpu1_same_host, gpu1_other_host]);
    let route = router
        .select_pipeline_with_policy(28, protocol::SpilloverPolicy::GpuOnly)
        .expect("GPU-only co-located route");
    assert_eq!(
        route.iter().map(|p| p.peer_id.as_str()).collect::<Vec<_>>(),
        vec!["gpu-host-a-0", "gpu-host-a-1"]
    );

    let cpu_tail = peer("cpu-tail", 12, 28);
    let partial_router = PipelineRouter::new(vec![gpu0, cpu_tail]);
    assert!(partial_router
        .select_pipeline_with_policy(28, protocol::SpilloverPolicy::GpuOnly)
        .is_err());
}

#[test]
fn router_covers_greedy_overlap_allow_cpu_ipv6_and_zero_layers() {
    // total_layers == 0 returns error
    let empty_router = PipelineRouter::new(vec![]);
    assert!(empty_router.select_pipeline(0).is_err());

    // Non-aligned overlapping slices trigger greedy fallback
    let mut g0 = peer("overlap-gpu0", 0, 16);
    g0.available_vram_mb = 6144;
    g0.listen_addr = "bad-addr".into();
    let mut g1 = peer("overlap-gpu1", 8, 28);
    g1.available_vram_mb = 8192;
    g1.listen_addr = "10.0.0.1:7777".into();

    let overlap_router = PipelineRouter::new(vec![g0.clone(), g1]);
    let greedy = overlap_router
        .select_pipeline_with_policy(28, protocol::SpilloverPolicy::AllowCpuHotPath)
        .expect("greedy overlap fallback");
    assert_eq!(greedy.len(), 2);

    // IPv6 same-host and cross-subnet + AllowCpuHotPath + add_standby_for_layer
    let mut v6_0 = peer("v6-0", 0, 14);
    v6_0.available_vram_mb = 4096;
    v6_0.listen_addr = "[2001:db8::1]:7777".into();
    let mut v6_1_same = peer("v6-1-same", 14, 28);
    v6_1_same.available_vram_mb = 4096;
    v6_1_same.listen_addr = "[2001:db8::1]:7778".into();
    let mut v6_1_wan = peer("v6-1-wan", 14, 28);
    v6_1_wan.available_vram_mb = 4096;
    v6_1_wan.listen_addr = "10.99.0.1:7777".into();
    let mut gpu_bkp1 = peer("gpu-bkp-1", 14, 28);
    gpu_bkp1.available_vram_mb = 4096;
    gpu_bkp1.rtt_bucket_ms = 20;
    let mut cpu_backup = peer("cpu-bkp", 14, 28);
    cpu_backup.available_vram_mb = 0;

    let v6_router = PipelineRouter::new(vec![v6_0, v6_1_same, v6_1_wan, gpu_bkp1, cpu_backup]);
    let stages = v6_router
        .select_pipeline_with_backups_and_policy(28, protocol::SpilloverPolicy::GpuOnly)
        .expect("GpuOnly IPv6 route");
    assert_eq!(stages[1].primary.peer_id, "v6-1-same");
    // Under GpuOnly, CPU backup is excluded from StageAssignment::backups
    assert!(stages[1]
        .backups
        .iter()
        .all(|b| b.compute_class() == protocol::ComputeClass::Gpu));
    assert!(!format!("{:?}", stages[1].clone()).is_empty());
    assert!(v6_router.add_standby_for_layer(5).is_some());

    // IPv4 cross-subnet hop + invalid second listen_addr
    let mut v4_a = peer("v4-a", 0, 14);
    v4_a.available_vram_mb = 4096;
    v4_a.listen_addr = "10.1.0.1:7777".into();
    let mut v4_b = peer("v4-b", 14, 28);
    v4_b.available_vram_mb = 4096;
    v4_b.listen_addr = "10.2.0.1:7777".into();
    let mut v4_bad = peer("v4-bad", 14, 28);
    v4_bad.available_vram_mb = 4096;
    v4_bad.rtt_bucket_ms = 50;
    v4_bad.listen_addr = "not-an-addr".into();
    let v4_router = PipelineRouter::new(vec![v4_a, v4_b, v4_bad]);
    assert_eq!(v4_router.select_pipeline(28).unwrap().len(), 2);
}
