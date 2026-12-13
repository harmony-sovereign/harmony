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
    }];

    let router = PipelineRouter::new(peers);
    let result = router.select_pipeline(32);

    assert!(result.is_err(), "should fail with incomplete coverage");
}
