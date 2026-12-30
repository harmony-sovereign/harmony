//! Unit tests for C3 prefill chunk VRAM guard, `SessionLeaseTracker`, and `LogitsMode` routing.

use super::*;
use protocol::{ExecutionMode, LayerRange};

fn make_stage(peer: &str, start: u16, end: u16, available_vram_mb: u32) -> PeerCapability {
    PeerCapability {
        peer_id: peer.to_string(),
        available_ram_mb: 16384,
        available_vram_mb,
        compute_score: if available_vram_mb > 0 { 4.0 } else { 1.0 },
        rtt_bucket_ms: 1,
        layer_range: LayerRange { start, end },
        quantization_capable: true,
        uptime_pct: 100.0,
        execution_mode: ExecutionMode::TensorSlice,
        listen_addr: "127.0.0.1:0".to_string(),
        vocab_fingerprint: 1,
        answers_subqueries: false,
        token_input: start == 0,
        total_layers: Some(48),
        advertised_models: Vec::new(),
        specialization: Default::default(),
        advertised_adapters: Vec::new(),
        activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
        build_sha: None,
        compiled_backends: Vec::new(),
    }
}

#[test]
fn prefill_chunk_halves_under_low_vram_and_oom_retries_down_to_floor_8() {
    let cpu_route = vec![make_stage("t1", 0, 28, 0), make_stage("t2", 28, 48, 0)];
    assert_eq!(clamp_prefill_chunk_for_vram(128, &cpu_route, 0), 128);

    let healthy_route = vec![
        make_stage("t1", 0, 28, 8192),
        make_stage("t2", 28, 48, 8192),
    ];
    assert_eq!(clamp_prefill_chunk_for_vram(256, &healthy_route, 0), 256);

    let tight_6g = vec![
        make_stage("t1", 0, 28, 7168),
        make_stage("t2", 28, 48, 5024),
    ];
    assert_eq!(clamp_prefill_chunk_for_vram(256, &tight_6g, 0), 64);

    let tight_2g = vec![make_stage("t1", 0, 48, 1500)];
    assert_eq!(clamp_prefill_chunk_for_vram(256, &tight_2g, 0), 32);

    let tight_1g = vec![make_stage("t1", 0, 48, 800)];
    assert_eq!(clamp_prefill_chunk_for_vram(256, &tight_1g, 0), 16);

    let tight_512m = vec![make_stage("t1", 0, 48, 400)];
    assert_eq!(clamp_prefill_chunk_for_vram(256, &tight_512m, 0), 8);

    // OOM retries halve cleanly down to floor 8 without ever hitting 0.
    assert_eq!(clamp_prefill_chunk_for_vram(64, &tight_6g, 1), 32);
    assert_eq!(clamp_prefill_chunk_for_vram(64, &tight_6g, 2), 16);
    assert_eq!(clamp_prefill_chunk_for_vram(64, &tight_6g, 3), 8);
    assert_eq!(clamp_prefill_chunk_for_vram(64, &tight_6g, 6), 8);
    assert_eq!(clamp_prefill_chunk_for_vram(4, &cpu_route, 2), 1);
}

#[test]
fn session_lease_tracker_failover_rotation_evicts_old_session_before_new() {
    let mut tracker = SessionLeaseTracker::new();
    let s0 = SessionId(9_175_670_838_831_516_046);
    let r0 = vec![
        make_stage("t1", 0, 28, 7168),
        make_stage("t2", 28, 48, 5024),
    ];
    tracker.register_route(s0, &r0);
    assert_eq!(tracker.active_session_count(), 1);
    assert_eq!(tracker.active_lease_count(), 2);

    // Simulate 3 consecutive prefill failovers.
    let s1 = SessionId(17_621_499_677_357_373_220);
    let evict1 = tracker.mark_failed_over(s0, s1, vec!["t1".to_string(), "t3".to_string()]);
    assert_eq!(evict1, vec![(s0, "t1".to_string()), (s0, "t2".to_string())]);

    let s2 = SessionId(100);
    let evict2 = tracker.mark_failed_over(s1, s2, vec!["t1".to_string(), "t3".to_string()]);
    assert_eq!(evict2, vec![(s1, "t1".to_string()), (s1, "t3".to_string())]);

    let s3 = SessionId(200);
    let evict3 = tracker.mark_failed_over(s2, s3, vec!["t4".to_string()]);
    assert_eq!(evict3, vec![(s2, "t1".to_string()), (s2, "t3".to_string())]);

    // Only the latest session remains tracked.
    assert_eq!(tracker.active_session_count(), 1);
    assert_eq!(tracker.active_lease_count(), 1);
}

#[tokio::test]
async fn session_lease_tracker_drain_stale_and_evict_peer_are_idempotent() {
    let mut tracker = SessionLeaseTracker::new();
    let s1 = SessionId(11);
    let s2 = SessionId(22);
    tracker.register(s1, "p1".to_string());
    tracker.register(s1, "p2".to_string());
    tracker.register(s2, "p2".to_string());
    assert_eq!(tracker.active_lease_count(), 3);

    assert!(tracker.evict_peer(s1, &"p1".to_string()));
    assert!(!tracker.evict_peer(s1, &"p1".to_string()));
    assert_eq!(tracker.active_lease_count(), 2);

    // Duplicate entries in input are deduplicated by dispatch_lease_evictions.
    let mut drained = tracker.drain_stale();
    assert_eq!(
        drained,
        vec![(s1, "p2".to_string()), (s2, "p2".to_string())]
    );
    assert!(tracker.drain_stale().is_empty());
    assert_eq!(tracker.active_session_count(), 0);
    assert_eq!(tracker.active_lease_count(), 0);

    // Duplicate lease in dispatch list is only dispatched once; failing peer doesn't block others.
    drained.push((s1, "p2".to_string()));
    let ok = dispatch_lease_evictions(
        drained,
        |sid, peer| async move { !(sid == s1 && peer == "p2") },
    )
    .await;
    assert_eq!(ok, 1);
}

#[tokio::test]
async fn evict_leases_on_network_dispatches_and_handles_missing_peer_gracefully() {
    use control_plane::{LayerPlan, NetworkConfig, NetworkDiscovery, RequestHandler};
    use protocol::{Ack, Message};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct EvictCountingHandler(Arc<AtomicUsize>);
    #[async_trait::async_trait]
    impl RequestHandler for EvictCountingHandler {
        async fn handle(&self, _from: &PeerId, msg: Message) -> Message {
            if matches!(msg, Message::EvictCacheRequest(_)) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
            Message::Ack(Ack)
        }
    }

    let net_cfg = || NetworkConfig {
        listen_addr: "127.0.0.1:0".parse().unwrap(),
        plan: LayerPlan {
            total_layers: 8,
            layer_mem_mb: 16,
            max_slice_layers: 8,
            vocab_fingerprint: 1,
        },
        lan_discovery: false,
        dns_seeds: Vec::new(),
        ..NetworkConfig::default()
    };

    let evicted = Arc::new(AtomicUsize::new(0));
    let worker =
        ControlPlaneNetwork::start(net_cfg(), Arc::new(EvictCountingHandler(evicted.clone())))
            .await
            .unwrap();
    let mut client_net = ControlPlaneNetwork::start(
        net_cfg(),
        Arc::new(EvictCountingHandler(Arc::new(AtomicUsize::new(0)))),
    )
    .await
    .unwrap();
    client_net
        .bootstrap(vec![format!(
            "{}@{}",
            worker.local_peer_id(),
            worker.local_addr().unwrap()
        )])
        .await
        .unwrap();
    let client_net = Arc::new(client_net);

    let leases = vec![
        (SessionId(42), worker.local_peer_id().clone()),
        (SessionId(42), worker.local_peer_id().clone()), // duplicate
        (SessionId(42), "missing-peer".to_string()),
    ];
    let ok = evict_leases_on_network(&client_net, None, leases).await;
    assert_eq!(ok, 1);
    assert_eq!(evicted.load(Ordering::SeqCst), 1);

    client_net.shutdown().await;
    worker.shutdown().await;
}

#[test]
fn handler_resolve_logits_mode_preserves_full_chunk_and_gates_prefill() {
    assert_eq!(
        resolve_handler_logits_mode(false, true, None, 64),
        LogitsMode::FullChunkCapped
    );
    assert_eq!(
        resolve_handler_logits_mode(true, true, None, 64),
        LogitsMode::SkipPrefill
    );
    assert_eq!(
        resolve_handler_logits_mode(true, false, Some(&[10, 20, 30]), 4),
        LogitsMode::TailPositions(4)
    );
    assert_eq!(
        resolve_handler_logits_mode(true, false, None, 1),
        LogitsMode::LastTokenOnly
    );
    assert_eq!(
        resolve_handler_logits_mode(true, false, None, 8),
        LogitsMode::FullChunkCapped
    );
}
