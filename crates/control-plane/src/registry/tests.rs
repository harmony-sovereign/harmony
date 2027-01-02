use super::*;
use std::sync::Arc;

const TENSOR: ExecutionMode = ExecutionMode::TensorSlice;
const WHOLE: ExecutionMode = ExecutionMode::WholeModelToken;

fn register_msg(id: &str, start: u16, end: u16) -> PeerRegister {
    PeerRegister {
        admission: None,
        capability: PeerCapability {
            peer_id: id.into(),
            available_ram_mb: 4096,
            available_vram_mb: 0,
            compute_score: 1.0,
            rtt_bucket_ms: 0,
            layer_range: LayerRange { start, end },
            quantization_capable: true,
            uptime_pct: 100.0,
            execution_mode: TENSOR,
            listen_addr: "127.0.0.1:9".into(),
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
        },
        role: NodeRole::ComputeWorker,
        load: LoadMetrics::default(),
        knowledge: None,
        kv_prefix_bloom: Vec::new(),
        kv_block_tokens: 0,
        allocation_request: protocol::AllocationRequest::Auto,
        hardware: None,
        link_rtt_ms: None,
        wire_quant: None,
    }
}

fn register_msg_total(id: &str, start: u16, end: u16, total: u16) -> PeerRegister {
    let mut msg = register_msg(id, start, end);
    msg.capability.total_layers = Some(total);
    msg
}

fn whole_msg(id: &str, sessions: u32) -> PeerRegister {
    let mut m = register_msg(id, 0, 32);
    m.capability.execution_mode = WHOLE;
    m.load.active_sessions = sessions;
    m
}

fn ad(chunks: u32) -> PublishCentroids {
    PublishCentroids {
        embedder_id: "e1".into(),
        bucket_keys: vec![1, 2],
        num_chunks: chunks,
        embedding_dim: 8,
        centroid_sketches: Vec::new(),
        token_bloom_filter: Vec::new(),
        num_documents: 0,
        corpus_epoch: 0,
    }
}

#[test]
fn claims_are_sequential_and_idempotent() {
    let reg = PeerRegistry::new(LayerPlan::default());
    let a = reg.claim_layers("a", 8192, TENSOR).range.unwrap();
    let b = reg.claim_layers("b", 8192, TENSOR).range.unwrap();
    assert_eq!((a.start, a.end), (0, 8));
    assert_eq!((b.start, b.end), (8, 16));
    assert_eq!(reg.claim_layers("a", 8192, TENSOR).range.unwrap(), a);
}

#[test]
fn concurrent_claims_never_overlap() {
    let reg = Arc::new(PeerRegistry::new(LayerPlan::default()));
    let handles: Vec<_> = (0..4)
        .map(|i| {
            let reg = reg.clone();
            std::thread::spawn(move || reg.claim_layers(&format!("p{i}"), 8192, TENSOR).range)
        })
        .collect();
    let mut ranges: Vec<LayerRange> = handles.into_iter().filter_map(|h| h.join().ok()?).collect();
    ranges.sort_by_key(|r| r.start);
    assert_eq!(ranges.len(), 4);
    for (i, r) in ranges.iter().enumerate() {
        assert_eq!((r.start, r.end), (i as u16 * 8, (i as u16 + 1) * 8));
    }
}

#[test]
fn claim_fails_when_budget_too_small_and_fills_redundancy_when_full() {
    let reg = PeerRegistry::new(LayerPlan::default());
    assert!(reg.claim_layers("tiny", 100, TENSOR).range.is_none());
    for i in 0..4 {
        assert!(reg
            .claim_layers(&format!("p{i}"), 8192, TENSOR)
            .range
            .is_some());
    }
    let late = reg.claim_layers("late", 8192, TENSOR).range.unwrap();
    assert_eq!((late.start, late.end), (0, 8));
}

#[test]
fn whole_model_claims_get_full_range_without_reserving_tensor_layers() {
    let reg = PeerRegistry::new(LayerPlan::default());
    let r = reg.claim_layers("w", 1, WHOLE).range.unwrap();
    assert_eq!((r.start, r.end), (0, 32));
    assert!(reg.infos().is_empty(), "no reservation is created");
    // Tensor claimants still start at layer 0, even after the whole-model claim.
    let t = reg.claim_layers("t", 8192, TENSOR).range.unwrap();
    assert_eq!((t.start, t.end), (0, 8));
}

#[test]
fn provisional_claims_are_not_routable_until_registered() {
    let reg = PeerRegistry::new(LayerPlan::default());
    reg.claim_layers("a", 8192, TENSOR);
    assert!(reg.registered().is_empty());
    reg.register("a", register_msg("a", 0, 8)).unwrap();
    assert_eq!(reg.registered().len(), 1);
    assert_eq!(reg.find_by_layer(0, 4).len(), 1);
    assert!(reg.find_by_layer(8, 16).is_empty());
}

#[test]
fn register_rejects_spoofed_identity_and_bad_ranges() {
    let reg = PeerRegistry::new(LayerPlan::default());
    assert!(reg.register("real", register_msg("fake", 0, 8)).is_err());
    assert!(reg.register("a", register_msg("a", 0, 33)).is_err());
    assert!(reg.register("a", register_msg("a", 9, 8)).is_err());
    // Empty range = client-only peer.
    assert!(reg.register("c", register_msg("c", 0, 0)).is_ok());
}

#[test]
fn whole_model_workers_must_register_the_full_range() {
    let reg = PeerRegistry::new(LayerPlan::default());
    let mut partial = register_msg("w", 0, 16);
    partial.capability.execution_mode = WHOLE;
    assert!(reg.register("w", partial).is_err());
    assert!(reg.register("w", whole_msg("w", 0)).is_ok());
}

#[test]
fn unknown_plan_accepts_peer_advertised_total_layers() {
    let reg = PeerRegistry::new(LayerPlan {
        total_layers: 0,
        ..LayerPlan::default()
    });
    let mut msg = register_msg("a", 0, 12);
    msg.capability.total_layers = Some(48);
    assert!(reg.register("a", msg).is_ok());
}

#[test]
fn known_plan_rejects_conflicting_peer_total_layers() {
    let reg = PeerRegistry::new(LayerPlan::default());
    let mut msg = register_msg("a", 0, 8);
    msg.capability.total_layers = Some(48);
    let err = reg.register("a", msg).unwrap_err();
    assert!(err.contains("total_layers"), "{err}");
}
#[test]
fn heartbeat_requires_registration_and_keeps_local_facts() {
    let reg = PeerRegistry::new(LayerPlan::default());
    let hb = |id: &str| {
        let mut cap = register_msg(id, 0, 8).capability;
        cap.listen_addr = "6.6.6.6:1".into();
        cap.execution_mode = WHOLE;
        cap.layer_range = LayerRange { start: 0, end: 4 };
        PeerHeartbeat {
            capability: cap,
            load: LoadMetrics::default(),
            kv_prefix_bloom: Vec::new(),
            kv_block_tokens: 0,
            hardware: None,
            link_rtt_ms: None,
        }
    };
    assert!(reg.heartbeat("a", hb("a")).is_err());
    reg.register("a", register_msg("a", 0, 8)).unwrap();
    reg.update_rtt("a", Duration::from_micros(300));
    reg.heartbeat("a", hb("a")).unwrap();
    let cap = &reg.registered()[0];
    assert_eq!(cap.rtt_bucket_ms, 1);
    assert_eq!(cap.listen_addr, "127.0.0.1:9", "address is not rewritten");
    assert_eq!(cap.execution_mode, TENSOR, "mode is not rewritten");
    assert_eq!(cap.layer_range.end, 8, "range is not rewritten");
}

#[test]
fn stale_peers_are_evicted_and_touch_keeps_them_alive() {
    let reg = PeerRegistry::new(LayerPlan::default());
    reg.register("a", register_msg("a", 0, 8)).unwrap();
    reg.register("b", register_msg("b", 8, 16)).unwrap();
    assert!(reg.evict_stale(Duration::from_secs(60)).is_empty());
    std::thread::sleep(Duration::from_millis(30));
    reg.touch("b");
    assert_eq!(
        reg.evict_stale(Duration::from_millis(15)),
        vec!["a".to_string()]
    );
    assert!(reg.contains("b") && !reg.contains("a"));
}

#[test]
fn records_expose_authoritative_peers_with_knowledge() {
    let reg = PeerRegistry::new(LayerPlan::default());
    reg.claim_layers("reserved", 8192, TENSOR);
    let mut m = register_msg("a", 0, 8);
    m.knowledge = Some(ad(3));
    reg.register("a", m).unwrap();
    let records = reg.records();
    assert_eq!(records.len(), 1, "reservations are not gossiped");
    assert_eq!(records[0].capability.listen_addr, "127.0.0.1:9");
    assert_eq!(records[0].knowledge, Some(ad(3)));
}

#[test]
fn knowledge_ads_filter_by_embedder_and_require_registration() {
    let reg = PeerRegistry::new(LayerPlan::default());
    assert!(reg.set_knowledge("ghost", ad(1)).is_err());
    reg.register("a", register_msg("a", 0, 0)).unwrap();
    reg.register("b", register_msg("b", 0, 0)).unwrap();
    reg.set_knowledge("a", ad(5)).unwrap();
    let mut other = ad(5);
    other.embedder_id = "e2".into();
    reg.set_knowledge("b", other).unwrap();

    let peers = reg.knowledge_peers("e1");
    assert_eq!(peers.len(), 1);
    assert_eq!(peers[0].0, "a");
    assert!(reg.knowledge_peers("nope").is_empty());
    // Empty stores are not worth querying.
    reg.set_knowledge("a", ad(0)).unwrap();
    assert!(reg.knowledge_peers("e1").is_empty());
}

#[test]
fn whole_model_selection_balances_by_sessions_then_rtt() {
    let reg = PeerRegistry::new(LayerPlan::default());
    assert!(reg.select_whole_model_peer().is_none());
    reg.register("tensor", register_msg("tensor", 0, 32))
        .unwrap();
    assert!(
        reg.select_whole_model_peer().is_none(),
        "tensor peers never qualify"
    );

    reg.register("busy", whole_msg("busy", 5)).unwrap();
    reg.register("idle_far", whole_msg("idle_far", 0)).unwrap();
    reg.register("idle_near", whole_msg("idle_near", 0))
        .unwrap();
    reg.update_rtt("idle_far", Duration::from_millis(80));
    reg.update_rtt("idle_near", Duration::from_millis(5));
    reg.update_rtt("busy", Duration::from_millis(1));
    assert_eq!(reg.select_whole_model_peer().unwrap().peer_id, "idle_near");
}

#[test]
fn resolve_pipeline_route_prefers_lower_rtt_for_same_slice() {
    let reg = PeerRegistry::new(LayerPlan::default());
    reg.configure_coordinator(None, 5000, false, true);
    let mut fast = register_msg("fast", 0, 8);
    fast.load.active_sessions = 3;
    reg.register("fast", fast).unwrap();

    let mut slow = register_msg("slow", 0, 8);
    slow.load.active_sessions = 0;
    reg.register("slow", slow).unwrap();

    reg.register("tail", register_msg("tail", 8, 32)).unwrap();
    reg.update_rtt("fast", Duration::from_millis(10));
    reg.update_rtt("slow", Duration::from_millis(250));
    reg.update_rtt("tail", Duration::from_millis(20));

    let route = reg.resolve_pipeline_route(32).unwrap();
    assert_eq!(route[0].peer_id, "fast");
    assert_eq!(route[1].peer_id, "tail");
}

#[test]
fn resolve_pipeline_route_falls_back_when_fast_peer_is_unhealthy() {
    let reg = PeerRegistry::new(LayerPlan::default());
    reg.configure_coordinator(None, 5000, false, true);
    reg.register("fast", register_msg("fast", 0, 8)).unwrap();
    reg.register("slow", register_msg("slow", 0, 8)).unwrap();
    reg.register("tail", register_msg("tail", 8, 32)).unwrap();

    reg.update_rtt("fast", Duration::from_millis(10));
    reg.update_rtt("slow", Duration::from_millis(250));
    reg.update_rtt("tail", Duration::from_millis(20));

    let route = reg.resolve_pipeline_route(32).unwrap();
    assert_eq!(route[0].peer_id, "fast");

    reg.mark_unhealthy("fast");
    let fallback = reg.resolve_pipeline_route(32).unwrap();
    assert_eq!(fallback[0].peer_id, "slow");
    assert_eq!(fallback[1].peer_id, "tail");
}

fn plan_with_vocab(vocab: u64) -> LayerPlan {
    LayerPlan {
        vocab_fingerprint: vocab,
        ..LayerPlan::default()
    }
}

#[test]
fn layer_hosts_must_share_the_swarm_vocabulary() {
    let reg = PeerRegistry::new(plan_with_vocab(0xABCD));
    let mut ok = register_msg("ok", 0, 16);
    ok.capability.vocab_fingerprint = 0xABCD;
    assert!(reg.register("ok", ok).is_ok());

    let mut wrong = register_msg("wrong", 16, 32);
    wrong.capability.vocab_fingerprint = 0x1234;
    let err = reg.register("wrong", wrong).unwrap_err();
    assert!(err.contains("vocabulary mismatch"), "{err}");
    assert!(!reg.contains("wrong"));

    // Layer hosts with no fingerprint are refused too...
    assert!(reg
        .register("blank", register_msg("blank", 16, 32))
        .is_err());
    // ...but text-only runtimes (no layers, no fingerprint) are exempt.
    assert!(reg.register("text", register_msg("text", 0, 0)).is_ok());
}

#[test]
fn unhealthy_peers_are_unroutable_until_they_register_again() {
    let reg = PeerRegistry::new(LayerPlan::default());
    reg.register("a", register_msg("a", 0, 32)).unwrap();
    reg.mark_unhealthy("a");
    assert!(reg.registered().is_empty());
    assert!(reg.records().is_empty());
    reg.register("a", register_msg("a", 0, 32)).unwrap();
    assert_eq!(reg.registered().len(), 1);

    reg.mark_unhealthy("a");
    let hb = PeerHeartbeat {
        capability: register_msg("a", 0, 32).capability,
        load: LoadMetrics::default(),
        kv_prefix_bloom: Vec::new(),
        kv_block_tokens: 0,
        hardware: None,
        link_rtt_ms: None,
    };
    reg.heartbeat("a", hb).unwrap();
    assert_eq!(reg.registered().len(), 1, "a heartbeat proves liveness");
}

#[test]
fn quarantined_peers_are_removed_and_cannot_return() {
    let reg = PeerRegistry::new(LayerPlan::default());
    reg.register("bad", register_msg("bad", 0, 32)).unwrap();
    reg.quarantine("bad");
    assert!(!reg.contains("bad"));
    assert!(reg.is_quarantined("bad"));
    assert!(reg.register("bad", register_msg("bad", 0, 32)).is_err());
    assert!(reg.claim_layers("bad", 8192, TENSOR).range.is_none());
    assert!(reg.claim_layers("bad", 8192, WHOLE).range.is_none());
}

#[test]
fn subquery_peers_are_ordered_by_load_then_rtt() {
    let reg = PeerRegistry::new(LayerPlan::default());
    for (id, sessions, rtt) in [("busy", 3, 1), ("far", 0, 90), ("near", 0, 4)] {
        let mut m = whole_msg(id, sessions);
        m.capability.answers_subqueries = true;
        reg.register(id, m).unwrap();
        reg.update_rtt(id, Duration::from_millis(rtt));
    }
    reg.register("quiet", whole_msg("quiet", 0)).unwrap();
    let ids: Vec<_> = reg
        .subquery_peers()
        .into_iter()
        .map(|c| c.peer_id)
        .collect();
    assert_eq!(ids, ["near", "far", "busy"]);
}

#[test]
fn recommend_layer_slice_initial_split_and_complementary_second() {
    let reg = PeerRegistry::new(LayerPlan {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 14,
        ..LayerPlan::default()
    });

    let first = reg.claim_layers("n1", 14 * 512, TENSOR).range.unwrap();
    assert_eq!((first.start, first.end), (0, 14));

    let second = reg.claim_layers("n2", 14 * 512, TENSOR).range.unwrap();
    assert_eq!((second.start, second.end), (14, 28));
}

#[test]
fn recommend_layer_slice_honors_memory_cap() {
    let reg = PeerRegistry::new(LayerPlan {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 14,
        ..LayerPlan::default()
    });

    let range = reg.recommend_layer_slice(28, 512, 6 * 512).unwrap();
    assert_eq!((range.start, range.end), (0, 6));
}

#[test]
fn recommend_layer_slice_third_node_fills_redundancy() {
    let reg = PeerRegistry::new(LayerPlan {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 14,
        ..LayerPlan::default()
    });

    reg.register("n1", register_msg_total("n1", 0, 14, 28))
        .unwrap();
    reg.register("n2", register_msg_total("n2", 14, 28, 28))
        .unwrap();

    let third = reg.recommend_layer_slice(28, 512, 14 * 512).unwrap();
    assert_eq!((third.start, third.end), (0, 14));
}

#[test]
fn verified_token_credits_accumulate_for_registered_peers() {
    let reg = PeerRegistry::new(LayerPlan::default());
    assert!(reg.credit_verified_tokens("ghost", 5).is_err());

    reg.register("a", register_msg("a", 0, 8)).unwrap();
    reg.credit_verified_tokens("a", 4).unwrap();
    reg.credit_verified_tokens("a", 7).unwrap();
    assert_eq!(reg.verified_tokens("a"), Some(11));
}

#[test]
fn heartbeat_propagates_and_sanitizes_kv_prefix_bloom() {
    let reg = PeerRegistry::new(LayerPlan::default());
    reg.register("a", register_msg("a", 0, 8)).unwrap();

    let bloom = vec![0xABCDu64; protocol::KV_COMPASS_BLOOM_WORDS];
    reg.heartbeat(
        "a",
        PeerHeartbeat {
            capability: register_msg("a", 0, 8).capability,
            load: LoadMetrics::default(),
            kv_prefix_bloom: bloom.clone(),
            kv_block_tokens: 16,
            hardware: None,
            link_rtt_ms: None,
        },
    )
    .unwrap();
    let info = reg.healthy_infos().into_iter().next().unwrap();
    assert_eq!(info.kv_prefix_bloom, bloom);
    assert_eq!(info.kv_block_tokens, 16);

    // Malformed bloom word length is dropped safely.
    reg.heartbeat(
        "a",
        PeerHeartbeat {
            capability: register_msg("a", 0, 8).capability,
            load: LoadMetrics::default(),
            kv_prefix_bloom: vec![1, 2, 3],
            kv_block_tokens: 16,
            hardware: None,
            link_rtt_ms: None,
        },
    )
    .unwrap();
    let sanitized = reg.healthy_infos().into_iter().next().unwrap();
    assert!(sanitized.kv_prefix_bloom.is_empty());
    assert_eq!(sanitized.kv_block_tokens, 0);
}

#[test]
fn test_risk_adaptive_audit_starts_at_100_pct_decays_to_min_rate_and_reverts_on_fault() {
    let reg = PeerRegistry::new(LayerPlan::default());
    reg.register("worker-a", register_msg("worker-a", 0, 8))
        .unwrap();

    // Brand-new peer (0 verified tokens) starts at 100% audit rate.
    let rep_new = reg.reputation_of("worker-a");
    assert_eq!(rep_new.verified_tokens, 0);
    assert!(!rep_new.faulted);
    assert!((rep_new.recommended_audit_rate(0.05, 1000) - 1.0).abs() < 1e-9);
    assert!(reg.is_verified_contributor("worker-a"));

    // Pure consumer (0..0 layers, no knowledge, no tokens) is not a verified contributor.
    reg.register("consumer-1", register_msg("consumer-1", 0, 0))
        .unwrap();
    assert!(!reg.is_verified_contributor("consumer-1"));

    // After 5000 verified tokens with half-life 1000, audit rate decays below 0.06.
    reg.credit_verified_tokens("worker-a", 5000).unwrap();
    reg.record_clean_audit("worker-a");
    let rep_mature = reg.reputation_of("worker-a");
    assert_eq!(rep_mature.verified_tokens, 5000);
    assert_eq!(rep_mature.clean_audits, 1);
    let decayed = rep_mature.recommended_audit_rate(0.05, 1000);
    assert!(
        (0.05..0.06).contains(&decayed),
        "unexpected decayed rate {decayed}"
    );

    // Recording an audit fault immediately reverts recommended rate to 1.0 and quarantines.
    reg.record_audit_fault("worker-a");
    assert!(reg.is_quarantined("worker-a"));
    assert!(!reg.is_verified_contributor("worker-a"));
    let rep_faulted = reg.reputation_of("worker-a");
    assert!(rep_faulted.faulted);
    assert!((rep_faulted.recommended_audit_rate(0.05, 1000) - 1.0).abs() < 1e-9);
}

#[test]
fn test_plan_overload_slice_split_halves_most_loaded_worker_when_cluster_100_pct_covered() {
    let reg = PeerRegistry::new(LayerPlan {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 14,
        ..LayerPlan::default()
    });

    let mut w1 = register_msg_total("worker-1", 0, 14, 28);
    w1.load.queue_depth = 0;
    w1.load.active_sessions = 1;
    reg.register("worker-1", w1).unwrap();

    let mut w2 = register_msg_total("worker-2", 14, 28, 28);
    w2.load.queue_depth = 4;
    w2.load.active_sessions = 5;
    reg.register("worker-2", w2).unwrap();

    // Legacy path (allow_rebalance_split = false) keeps standby replication without splitting.
    let legacy = reg.claim_layers_with_rebalance("worker-legacy", 14 * 512, TENSOR, false);
    assert_eq!(legacy.range, Some(LayerRange { start: 0, end: 14 }));
    assert_eq!(legacy.split_donor_peer, None);
    assert_eq!(legacy.split_donor_retained, None);
    reg.remove("worker-legacy");

    // Live rebalance split carves the upper half of worker-2 (14..28 -> 14..21 retained, 21..28 delegated).
    let split = reg.claim_layers_with_rebalance("worker-3", 14 * 512, TENSOR, true);
    assert_eq!(split.split_donor_peer.as_deref(), Some("worker-2"));
    assert_eq!(
        split.split_donor_retained,
        Some(LayerRange { start: 14, end: 21 })
    );
    assert_eq!(split.range, Some(LayerRange { start: 21, end: 28 }));

    // Effective queue depth takes max(heartbeat queue_depth, gateway_inflight) and decrements cleanly.
    assert_eq!(reg.effective_queue_depth("worker-1"), 0);
    reg.acquire_inflight(&["worker-1".to_string(), "worker-2".to_string()]);
    assert_eq!(reg.effective_queue_depth("worker-1"), 1);
    assert_eq!(reg.effective_queue_depth("worker-2"), 4);
    reg.release_inflight(&["worker-1".to_string(), "worker-2".to_string()]);
    assert_eq!(reg.effective_queue_depth("worker-1"), 0);
}

#[test]
fn test_stage_health_snapshot_tracks_forward_steps_and_health_states() {
    let reg = PeerRegistry::new(LayerPlan {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 14,
        ..LayerPlan::default()
    });
    reg.configure_coordinator(None, 5000, false, true);

    let mut r0 = register_msg_total("worker-0", 0, 14, 28);
    r0.capability.listen_addr = "192.168.1.10:7777".into();
    reg.register("worker-0", r0).unwrap();

    let mut r1 = register_msg_total("worker-1", 14, 28, 28);
    r1.capability.listen_addr = "192.168.1.11:7777".into();
    reg.register("worker-1", r1).unwrap();

    let r2 = register_msg_total("worker-2", 14, 28, 28);
    reg.register("worker-2", r2).unwrap();

    reg.record_stage_forward("worker-0", 5);
    reg.credit_forwarded_tokens("worker-0", 40);
    reg.credit_verified_tokens("worker-1", 40).unwrap();
    reg.mark_unhealthy("worker-1");
    reg.quarantine("worker-2");

    assert_eq!(reg.forward_steps("worker-0"), 5);
    assert_eq!(reg.peer_health_state("worker-0"), PeerHealthState::Healthy);
    assert_eq!(reg.peer_health_state("worker-1"), PeerHealthState::Degraded);
    assert_eq!(
        reg.peer_health_state("worker-2"),
        PeerHealthState::Quarantined
    );
    assert_eq!(reg.quarantined_peers(), vec!["worker-2".to_string()]);

    let stages = reg.stage_health_snapshot(28);
    assert_eq!(stages.len(), 2);
    assert_eq!(stages[0].stage_index, 0);
    assert_eq!(stages[0].peer_id, "worker-0");
    assert_eq!(stages[0].listen_addr, "192.168.1.10:7777");
    assert_eq!(stages[0].status, PeerHealthState::Healthy);
    assert_eq!(stages[0].forward_steps, 5);
    assert_eq!(stages[0].forwarded_tokens, 40);

    assert_eq!(stages[1].stage_index, 1);
    assert_eq!(stages[1].peer_id, "worker-1");
    assert_eq!(stages[1].status, PeerHealthState::Degraded);
    assert_eq!(stages[1].verified_tokens, 40);
}

#[test]
fn test_healthy_pipeline_replicas_counts_full_and_degraded_pipelines() {
    let reg = PeerRegistry::new(LayerPlan {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 14,
        ..LayerPlan::default()
    });
    reg.configure_coordinator(None, 5000, false, true);
    assert_eq!(reg.healthy_pipeline_replicas(28), 0);

    reg.register("w0-a", register_msg_total("w0-a", 0, 14, 28))
        .unwrap();
    assert_eq!(reg.healthy_pipeline_replicas(28), 0);

    reg.register("w1-a", register_msg_total("w1-a", 14, 28, 28))
        .unwrap();
    assert_eq!(reg.healthy_pipeline_replicas(28), 1);

    reg.register("w0-b", register_msg_total("w0-b", 0, 14, 28))
        .unwrap();
    reg.register("w1-b", register_msg_total("w1-b", 14, 28, 28))
        .unwrap();
    assert_eq!(reg.healthy_pipeline_replicas(28), 2);

    reg.mark_unhealthy("w1-b");
    assert_eq!(reg.healthy_pipeline_replicas(28), 1);
}

#[test]
fn recommend_layer_slice_absorbs_small_tail_only_within_memory_budget() {
    let reg = PeerRegistry::new(LayerPlan {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 8,
        ..LayerPlan::default()
    });
    reg.register("n1", register_msg_total("n1", 0, 18, 28))
        .unwrap();

    // Budget fits all 10 layers [18..28) -> absorbs the 2-layer tail past max_slice_layers (8).
    let full_tail = reg.recommend_layer_slice(28, 512, 10 * 512).unwrap();
    assert_eq!((full_tail.start, full_tail.end), (18, 28));

    // Budget only fits 8 layers -> stops at [18..26).
    let capped = reg.recommend_layer_slice(28, 512, 8 * 512).unwrap();
    assert_eq!((capped.start, capped.end), (18, 26));
}

#[test]
fn hardware_policy_and_rebalance_enforce_gpu_preferred_and_standby_rules() {
    let reg = PeerRegistry::new(LayerPlan {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 8,
        ..LayerPlan::default()
    });

    // CPU-only worker claims [0, 8) first.
    let cpu0 = reg.claim_layers_with_hardware_policy(
        "optiplex-cpu",
        7168,
        0,
        TENSOR,
        false,
        Some("192.168.0.50".parse().unwrap()),
    );
    assert_eq!(cpu0.range, Some(LayerRange { start: 0, end: 8 }));

    // GPU 0 supersedes CPU [0, 8) and lifts default 8-layer cap to claim [0, 12).
    let gpu0 = reg.claim_layers_with_hardware_policy(
        "gpu-0",
        16384,
        12 * 512,
        TENSOR,
        true,
        Some("192.168.0.179".parse().unwrap()),
    );
    assert_eq!(gpu0.range, Some(LayerRange { start: 0, end: 12 }));
    assert_eq!(gpu0.split_donor_peer, None);

    // Register GPU 0 & GPU 1 covering [0, 28).
    let mut g0_reg = register_msg_total("gpu-0", 0, 12, 28);
    g0_reg.capability.available_vram_mb = 6144;
    g0_reg.capability.listen_addr = "192.168.0.179:7778".into();
    reg.register("gpu-0", g0_reg).unwrap();

    let gpu1 = reg.claim_layers_with_hardware_policy(
        "gpu-1",
        16384,
        16 * 512,
        TENSOR,
        true,
        Some("192.168.0.179".parse().unwrap()),
    );
    assert_eq!(gpu1.range, Some(LayerRange { start: 12, end: 28 }));
    let mut g1_reg = register_msg_total("gpu-1", 12, 28, 28);
    g1_reg.capability.available_vram_mb = 8192;
    g1_reg.capability.listen_addr = "192.168.0.179:7779".into();
    g1_reg.load.queue_depth = 5;
    reg.register("gpu-1", g1_reg).unwrap();

    // Late CPU worker with allow_rebalance_split=true MUST NOT split GPU donor; gets standby shadow.
    let cpu_late = reg.claim_layers_with_hardware_policy(
        "cpu-late",
        7168,
        0,
        TENSOR,
        true,
        Some("192.168.0.51".parse().unwrap()),
    );
    assert_eq!(cpu_late.split_donor_peer, None);
    assert!(cpu_late.reason.contains("standby fallback"));

    // Direct rebalance helper coverage for edge cases & GPU donor splitting by another GPU.
    let infos = reg.infos();
    assert!(plan_overload_slice_split(0, 512, 4096, &infos).is_none());
    assert!(plan_overload_slice_split(28, 512, 100, &infos).is_none());
    assert!(plan_overload_slice_split_with_policy(
        28,
        512,
        4096,
        0,
        protocol::SpilloverPolicy::GpuOnly,
        &infos
    )
    .is_none());
    let gpu_split = plan_overload_slice_split_with_policy(
        28,
        512,
        16384,
        8192,
        protocol::SpilloverPolicy::GpuPreferred,
        &infos,
    )
    .unwrap();
    assert_eq!(gpu_split.donor_peer_id, "gpu-1");
    assert_eq!(gpu_split.delegated_range, LayerRange { start: 20, end: 28 });

    // Uncovered cluster returns None from overload split.
    let partial = vec![infos[0].clone()];
    assert!(plan_overload_slice_split(28, 512, 4096, &partial).is_none());

    // GpuPreferred + GPU claimant skips overload split when GPUs do not cover 0..total_layers.
    let mut cpu_tail = register_msg_total("cpu-tail", 12, 28, 28);
    cpu_tail.capability.available_vram_mb = 0;
    let mut cpu_tail_info = infos[1].clone();
    cpu_tail_info.capability = cpu_tail.capability;
    let mut invalid_info = infos[0].clone();
    invalid_info.provisional = false;
    invalid_info.capability.execution_mode = ExecutionMode::TensorSlice;
    invalid_info.capability.layer_range = LayerRange { start: 30, end: 32 };
    let mixed = vec![infos[0].clone(), cpu_tail_info, invalid_info];
    assert!(plan_overload_slice_split_with_policy(
        28,
        512,
        16384,
        4096,
        protocol::SpilloverPolicy::GpuPreferred,
        &mixed,
    )
    .is_none());

    // Equal-load donors break ties deterministically by peer_id.
    let mut donor_a = infos[0].clone();
    donor_a.provisional = false;
    donor_a.capability.peer_id = "donor-a".into();
    donor_a.capability.layer_range = LayerRange { start: 0, end: 14 };
    donor_a.load.queue_depth = 1;
    donor_a.load.active_sessions = 0;
    let mut donor_b = infos[0].clone();
    donor_b.provisional = false;
    donor_b.capability.peer_id = "donor-b".into();
    donor_b.capability.layer_range = LayerRange { start: 14, end: 28 };
    donor_b.load.queue_depth = 1;
    donor_b.load.active_sessions = 0;
    let tied = plan_overload_slice_split(28, 512, 8192, &[donor_b, donor_a]).unwrap();
    assert_eq!(tied.donor_peer_id, "donor-a");

    // HardwarePlanPolicy getter/setter round-trips cleanly.
    let custom_policy = HardwarePlanPolicy {
        max_slice_explicit: true,
        spillover_policy: protocol::SpilloverPolicy::AllowCpuHotPath,
        force_stages: Some(2),
    };
    reg.set_hardware_policy(custom_policy);
    assert_eq!(reg.hardware_policy(), custom_policy);
}

#[test]
fn register_rejects_overlapping_tensor_slice_when_allow_layer_overlap_false() {
    let reg = PeerRegistry::new(LayerPlan {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 28,
        ..LayerPlan::default()
    });
    // Default coordinator has allow_layer_overlap = false.
    let p1 = register_msg_total("9b9b336f", 0, 28, 28);
    reg.register("9b9b336f", p1).unwrap();

    // Overlapping TensorSlice peer must be rejected!
    let p2 = register_msg_total("7e2501be", 0, 28, 28);
    let err = reg.register("7e2501be", p2).unwrap_err();
    assert!(err.contains("overlaps active peer 9b9b336f"));
    assert!(err.contains("allow_layer_overlap=false"));
    assert!(!reg.contains("7e2501be"));

    // Re-registering the same peer_id is allowed.
    reg.register("9b9b336f", register_msg_total("9b9b336f", 0, 28, 28))
        .unwrap();

    // Standby / client-only (0..0) peer is allowed without overlap.
    reg.register("standby-1", register_msg_total("standby-1", 0, 0, 28))
        .unwrap();
    assert!(reg.contains("standby-1"));
}

#[test]
fn register_syncs_peer_telemetry_into_coordinator_snapshot() {
    let reg = PeerRegistry::new(LayerPlan::default());
    reg.set_coordinator_objective(crate::registry::allocation::AllocationObjective::Capacity);

    let mut msg = register_msg_total("gpu-worker", 0, 14, 32);
    msg.capability.listen_addr = "192.168.0.179:9001".into();
    msg.allocation_request = protocol::AllocationRequest::Manual { start: 0, end: 14 };
    msg.hardware = Some(protocol::WorkerHardwareTelemetry {
        backend: "cuda".into(),
        gpu_name: Some("GTX 1070".into()),
        gpu_ordinal: Some(0),
        gpu_count: 1,
        vram_total_mb: 8192,
        vram_free_mb: 8041,
        vram_usable_mb: 8041,
        ram_total_mb: 16384,
        ram_free_mb: 16384,
        ram_usable_mb: 16384,
        cpu_cores: 8,
        pcie_h2d_gbps: 6.5,
        spillover_override: None,
        ram_offload_override_mb: None,
        ..Default::default()
    });
    msg.link_rtt_ms = Some(3.8);
    reg.register("gpu-worker", msg).unwrap();

    let snap = reg.coordinator_snapshot();
    assert_eq!(
        snap.objective,
        crate::registry::allocation::AllocationObjective::Capacity
    );
    assert!(snap.hardware.contains_key("gpu-worker"));
    assert_eq!(snap.hardware["gpu-worker"].vram_usable_mb, 8041);
    assert_eq!(snap.rtt_ms.get("gpu-worker").copied(), Some(3.8));

    reg.sync_coordinator_host_ip("gpu-worker", "10.0.0.5".into());
    reg.sync_coordinator_host_ip("gpu-worker", String::new());
}

#[test]
fn manual_registration_preempts_stale_auto_range_from_newer_plan_epoch() {
    let reg = PeerRegistry::new(LayerPlan {
        total_layers: 48,
        ..LayerPlan::default()
    });
    reg.set_coordinator_model_spec(protocol::ClusterModelSpec {
        total_layers: 48,
        tie_word_embeddings: false,
        embed_bytes: 0,
        head_bytes: 0,
        per_layer_pinned_bytes: vec![128 * 1024 * 1024; 48],
        per_layer_expert_bytes: vec![0; 48],
        kv_bytes_per_token_per_layer_fp16: 0,
        model_hash: "qwen3-30b".into(),
        expected_shard_roots: Vec::new(),
    });
    reg.configure_coordinator(None, 0, false, false);

    let cpu_hw = protocol::WorkerHardwareTelemetry {
        backend: "cpu".into(),
        gpu_name: None,
        gpu_ordinal: None,
        gpu_count: 0,
        vram_total_mb: 0,
        vram_free_mb: 0,
        vram_usable_mb: 0,
        ram_total_mb: 32768,
        ram_free_mb: 24576,
        ram_usable_mb: 24576,
        cpu_cores: 16,
        pcie_h2d_gbps: 0.0,
        spillover_override: None,
        ram_offload_override_mb: None,
        ..Default::default()
    };
    let gpu_hw = |vram_mb: u32| protocol::WorkerHardwareTelemetry {
        backend: "cuda".into(),
        gpu_name: Some("GTX".into()),
        gpu_ordinal: Some(0),
        gpu_count: 1,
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
    };

    // 1. Auto CPU peer joins at epoch=1 and registers [0..48).
    let r1 = reg.handle_cluster_assignment(
        protocol::GetClusterAssignmentRequest {
            peer_id: "7e2501be".into(),
            allocation_request: protocol::AllocationRequest::Auto,
            hardware: cpu_hw,
            link_rtt_ms: Some(1.0),
            total_layers_hint: Some(48),
            model_hash: Some("qwen3-30b".into()),
            currently_loaded_range: None,
            model_spec_hint: None,
        },
        "10.0.0.1".into(),
    );
    assert_eq!(r1.plan_epoch, 1);
    assert_eq!(
        r1.assignment.as_ref().and_then(|a| a.range),
        Some(LayerRange { start: 0, end: 48 })
    );
    let mut cpu_reg = register_msg_total("7e2501be", 0, 48, 48);
    cpu_reg.allocation_request = protocol::AllocationRequest::Auto;
    reg.register("7e2501be", cpu_reg).unwrap();

    // 2. Manual GPU peer A ([0..28)) joins at epoch=2, moving 7e2501be to [28..48),
    //    and registers immediately before 7e2501be polls.
    let r2 = reg.handle_cluster_assignment(
        protocol::GetClusterAssignmentRequest {
            peer_id: "9b9b336f".into(),
            allocation_request: protocol::AllocationRequest::Manual { start: 0, end: 28 },
            hardware: gpu_hw(8192),
            link_rtt_ms: Some(4.0),
            total_layers_hint: Some(48),
            model_hash: Some("qwen3-30b".into()),
            currently_loaded_range: None,
            model_spec_hint: None,
        },
        "10.0.0.2".into(),
    );
    assert_eq!(r2.plan_epoch, 2);
    let mut gpu_a_reg = register_msg_total("9b9b336f", 0, 28, 48);
    gpu_a_reg.allocation_request = protocol::AllocationRequest::Manual { start: 0, end: 28 };
    reg.register("9b9b336f", gpu_a_reg).unwrap();

    let cpu_cap = reg
        .registered()
        .into_iter()
        .find(|c| c.peer_id == "7e2501be")
        .expect("cpu peer still registered");
    assert_eq!(cpu_cap.layer_range, LayerRange { start: 28, end: 48 });

    // 3. Manual GPU peer B ([28..48)) joins at epoch=3, demoting 7e2501be to Standby,
    //    and registers immediately before 7e2501be polls.
    let r3 = reg.handle_cluster_assignment(
        protocol::GetClusterAssignmentRequest {
            peer_id: "073229d3".into(),
            allocation_request: protocol::AllocationRequest::Manual { start: 28, end: 48 },
            hardware: gpu_hw(4096),
            link_rtt_ms: Some(4.0),
            total_layers_hint: Some(48),
            model_hash: Some("qwen3-30b".into()),
            currently_loaded_range: None,
            model_spec_hint: None,
        },
        "10.0.0.3".into(),
    );
    assert_eq!(r3.plan_epoch, 3);
    let mut gpu_b_reg = register_msg_total("073229d3", 28, 48, 48);
    gpu_b_reg.allocation_request = protocol::AllocationRequest::Manual { start: 28, end: 48 };
    reg.register("073229d3", gpu_b_reg).unwrap();

    let cpu_cap_after = reg
        .registered()
        .into_iter()
        .find(|c| c.peer_id == "7e2501be")
        .expect("cpu peer still registered in standby");
    assert_eq!(cpu_cap_after.layer_range, LayerRange { start: 0, end: 0 });

    // 5. Two overlapping manual peers ([0..28) vs [0..28)) are still rejected.
    let mut dup_manual = register_msg_total("manual-dup", 0, 28, 48);
    dup_manual.allocation_request = protocol::AllocationRequest::Manual { start: 0, end: 28 };
    let err = reg.register("manual-dup", dup_manual).unwrap_err();
    assert!(err.contains("overlaps active peer 9b9b336f"));
    assert!(err.contains("allow_layer_overlap=false"));
}

#[test]
fn standby_demotion_clears_local_slice_and_accepts_new_active_gossip() {
    let reg = PeerRegistry::new(LayerPlan {
        total_layers: 48,
        ..LayerPlan::default()
    });
    // Node A starts hosting [0, 48).
    reg.register("node-a", register_msg_total("node-a", 0, 48, 48))
        .unwrap();

    // Node A is demoted to Standby ([0, 0)).
    reg.set_local_standby("node-a");
    let a_cap = reg
        .registered()
        .into_iter()
        .find(|c| c.peer_id == "node-a")
        .expect("node-a still registered");
    assert_eq!(a_cap.layer_range, LayerRange { start: 0, end: 0 });
    assert!(!a_cap.token_input);
    assert_eq!(a_cap.total_layers, None);

    // Gossip PeerRecords for B [0, 31) and C [31, 48) arrive with allow_layer_overlap = false.
    reg.register("node-b", register_msg_total("node-b", 0, 31, 48))
        .expect("node-b [0, 31) must be accepted after node-a standby demotion");
    reg.register("node-c", register_msg_total("node-c", 31, 48, 48))
        .expect("node-c [31, 48) must be accepted after node-a standby demotion");
}

#[test]
fn manual_claim_preempts_a_pinned_auto_holder_without_hitting_the_overlap_guard() {
    use protocol::{AllocationRequest, AssignmentMode, ClusterModelSpec};

    let reg = PeerRegistry::new(LayerPlan {
        total_layers: 48,
        layer_mem_mb: 16,
        max_slice_layers: 0,
        ..LayerPlan::default()
    });
    // Disjoint default: `allow_layer_overlap = false`, no rebalance-on-join (so the
    // coordinator pins existing slices), zero debounce.
    reg.configure_coordinator(None, 0, false, false);
    reg.set_coordinator_model_spec(ClusterModelSpec {
        total_layers: 48,
        tie_word_embeddings: false,
        embed_bytes: 0,
        head_bytes: 0,
        per_layer_pinned_bytes: vec![16 * 1024 * 1024; 48],
        per_layer_expert_bytes: vec![0; 48],
        kv_bytes_per_token_per_layer_fp16: 0,
        model_hash: "test-model".into(),
        expected_shard_roots: Vec::new(),
    });

    let assignment_req =
        |peer_id: &str, vram_mb: u32, allocation_request| protocol::GetClusterAssignmentRequest {
            peer_id: peer_id.into(),
            allocation_request,
            hardware: protocol::WorkerHardwareTelemetry {
                backend: if vram_mb > 0 { "cuda" } else { "cpu" }.into(),
                vram_usable_mb: vram_mb,
                vram_total_mb: vram_mb,
                vram_free_mb: vram_mb,
                ram_usable_mb: 16_384,
                ram_total_mb: 16_384,
                ram_free_mb: 16_384,
                ..Default::default()
            },
            link_rtt_ms: Some(0.5),
            total_layers_hint: Some(48),
            model_hash: Some("test-model".into()),
            currently_loaded_range: None,
            model_spec_hint: None,
        };

    // A CPU `--layers auto` peer takes the whole model and registers it.
    let cpu = reg.handle_cluster_assignment(
        assignment_req("cpu-auto", 0, AllocationRequest::Auto),
        "10.0.0.1".into(),
    );
    assert_eq!(
        cpu.assignment.expect("cpu assignment").range,
        Some(LayerRange { start: 0, end: 48 })
    );
    let mut cpu_reg = register_msg_total("cpu-auto", 0, 48, 48);
    cpu_reg.capability.listen_addr = "10.0.0.1:7777".into();
    reg.register("cpu-auto", cpu_reg).unwrap();

    // A GPU worker holding `--layers 0-48` preempts the pinned auto holder.
    let manual = AllocationRequest::Manual { start: 0, end: 48 };
    let gpu = reg.handle_cluster_assignment(
        assignment_req("gpu-manual", 8000, manual),
        "10.0.0.2".into(),
    );
    let gpu_assignment = gpu.assignment.expect("gpu assignment");
    assert_eq!(gpu_assignment.mode, AssignmentMode::Manual);
    assert_eq!(gpu_assignment.range, Some(LayerRange { start: 0, end: 48 }));

    let mut gpu_reg = register_msg_total("gpu-manual", 0, 48, 48);
    gpu_reg.capability.available_vram_mb = 8000;
    gpu_reg.capability.listen_addr = "10.0.0.2:7777".into();
    gpu_reg.allocation_request = manual;
    reg.register("gpu-manual", gpu_reg)
        .expect("a manual claim must preempt a pinned auto holder instead of deadlocking");

    assert_eq!(
        reg.capability_of("cpu-auto")
            .expect("cpu-auto registered")
            .layer_range,
        LayerRange { start: 0, end: 0 },
        "the preempted auto holder must be shrunk/parked, not left active"
    );
    assert_eq!(
        reg.capability_of("gpu-manual")
            .expect("gpu registered")
            .layer_range,
        LayerRange { start: 0, end: 48 }
    );
}
