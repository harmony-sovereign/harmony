use super::pipeline::verify_route;
use super::*;
use protocol::ExecutionMode;

fn stage(id: &str, start: u16, end: u16) -> PeerCapability {
    PeerCapability {
        peer_id: id.into(),
        available_ram_mb: 0,
        available_vram_mb: 0,
        compute_score: 0.0,
        rtt_bucket_ms: 0,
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
fn route_validation_catches_gaps_and_short_pipelines() {
    let good = [stage("a", 0, 16), stage("b", 16, 32)];
    assert!(verify_route(&good, 32).is_ok());
    assert!(verify_route(&[stage("a", 0, 8), stage("b", 16, 32)], 32).is_err());
    assert!(verify_route(&[stage("a", 1, 32)], 32).is_err());
    assert!(verify_route(&[stage("a", 0, 16)], 32).is_err());
}

#[test]
fn synthetic_activations_are_deterministic_and_bounded() {
    let a = synth_activations(&[3, 9], 16);
    assert_eq!(a, synth_activations(&[3, 9], 16));
    assert_eq!(a.len(), 32);
    assert!(a.iter().all(|v| (-1.0..=1.0).contains(v)));
}

#[test]
fn synthetic_prompt_is_deterministic_and_never_empty() {
    assert_eq!(synthetic_prompt(0).len(), 1);
    assert_eq!(synthetic_prompt(16), synthetic_prompt(16));
    assert_eq!(synthetic_prompt(3), vec![1, 8, 15]);
}

#[test]
fn report_math() {
    let r = GenerationReport {
        tokens: vec![0; 40],
        rounds: 8,
        drafted: 40,
        accepted: 30,
        ttft: Duration::from_millis(10),
        elapsed: Duration::from_secs(2),
        round_latencies: vec![Duration::from_millis(100), Duration::from_millis(300)],
        activation_bytes_wire: 250,
        activation_bytes_fp32: 1000,
        stages: 4,
        kv_rollbacks: 2,
        prefill_chunks: 3,
        ..GenerationReport::default()
    };
    assert_eq!(r.tokens_per_sec(), 20.0);
    assert_eq!(r.acceptance_rate(), 0.75);
    assert_eq!(r.activation_reduction(), 0.75);
    assert_eq!(r.mean_round_latency(), Duration::from_millis(200));
    assert!(r.summary().contains("75.0% saved"));
    assert!(r.summary().contains("3 prefill chunks"));
    assert!(!r.summary().contains("failover"));
}

#[test]
fn summary_mentions_failovers_chaining_and_audits() {
    let r = GenerationReport {
        chained_rounds: 7,
        failovers: vec![FailoverEvent {
            failed: vec!["a".into()],
            replacements: vec!["b".into()],
            cause: "gone".into(),
            recovered_in: Duration::from_millis(420),
            replayed_tokens: 20,
        }],
        audits: 3,
        ..GenerationReport::default()
    };
    let s = r.summary();
    assert!(s.contains("7 direct-chained"), "{s}");
    assert!(s.contains("1 failover(s)") && s.contains("420"), "{s}");
    assert!(s.contains("3 audited round(s), 0 fault(s)"), "{s}");
}

#[tokio::test]
async fn kv_compass_optimize_target_prefers_cached_stage_zero_replica() {
    use async_trait::async_trait;
    use control_plane::{LayerPlan, NetworkConfig, RequestHandler};
    use protocol::{
        compute_kv_block_chain_hashes, kv_bloom_from_hashes, LoadMetrics, Message, NodeRole,
        PeerRegister, RpcErrorCode,
    };

    struct DummyHandler;
    #[async_trait]
    impl RequestHandler for DummyHandler {
        async fn handle(&self, _from: &PeerId, _request: Message) -> Message {
            Message::error(RpcErrorCode::Unsupported, "dummy")
        }
    }

    let cfg = NetworkConfig {
        listen_addr: "127.0.0.1:0".parse().unwrap(),
        plan: LayerPlan {
            total_layers: 32,
            layer_mem_mb: 16,
            max_slice_layers: 16,
            vocab_fingerprint: 0xABCD,
        },
        lan_discovery: false,
        dns_seeds: Vec::new(),
        ..NetworkConfig::default()
    };
    let net = ControlPlaneNetwork::start(cfg, Arc::new(DummyHandler))
        .await
        .unwrap();
    net.registry()
        .configure_coordinator(None, 5000, false, true);

    let prompt: Vec<u32> = (1..=260).collect();
    let hashes = compute_kv_block_chain_hashes(0xABCD, 16, &prompt[..256]);
    let bloom = kv_bloom_from_hashes(&hashes);

    let mut cap_a = stage("peer-a", 0, 16);
    cap_a.vocab_fingerprint = 0xABCD;
    net.registry()
        .register(
            "peer-a",
            PeerRegister {
                admission: None,
                capability: cap_a.clone(),
                role: NodeRole::ComputeWorker,
                load: LoadMetrics::default(),
                knowledge: None,
                kv_prefix_bloom: Vec::new(),
                kv_block_tokens: 0,
                allocation_request: protocol::AllocationRequest::Auto,
                hardware: None,
                link_rtt_ms: None,
                wire_quant: None,
            },
        )
        .unwrap();
    net.registry()
        .update_rtt("peer-a", Duration::from_millis(5));

    let mut cap_b = stage("peer-b", 0, 16);
    cap_b.vocab_fingerprint = 0xABCD;
    net.registry()
        .register(
            "peer-b",
            PeerRegister {
                admission: None,
                capability: cap_b,
                role: NodeRole::ComputeWorker,
                load: LoadMetrics::default(),
                knowledge: None,
                kv_prefix_bloom: bloom,
                kv_block_tokens: 16,
                allocation_request: protocol::AllocationRequest::Auto,
                hardware: None,
                link_rtt_ms: None,
                wire_quant: None,
            },
        )
        .unwrap();
    net.registry()
        .update_rtt("peer-b", Duration::from_millis(25));

    let mut tail = stage("peer-tail", 16, 32);
    tail.vocab_fingerprint = 0xABCD;

    let client = SwarmClient::new(net.clone(), ClientConfig::default(), None);
    let optimized = client.optimize_target_for_prompt(
        GenerationTarget::Pipeline(vec![cap_a, tail]),
        0xABCD,
        &prompt,
    );
    match optimized {
        GenerationTarget::Pipeline(route) => {
            assert_eq!(route[0].peer_id, "peer-b");
            assert_eq!(route[1].peer_id, "peer-tail");
        }
        GenerationTarget::WholeModel(_) => panic!("expected pipeline"),
    }

    net.shutdown().await;
}

#[test]
fn skipped_layer_kv_buffer_concatenates_missed_hidden_states_at_downstream_offset() {
    use super::early_exit_sync::SkippedLayerKvBuffer;

    let mut sync = SkippedLayerKvBuffer::new(2, 4);
    assert_eq!(sync.stage_offsets, vec![4, 4]);
    assert!(!sync.has_pending_catchup());

    // Two consecutive early exits at Stage 0 (offsets 4 and 5).
    let h4 = TensorPayload::from_f32(vec![1, 1, 2], &[1.0, 2.0]).with_sequence_offset(4);
    sync.record_early_exit(0, 5, h4).unwrap();
    let h5 = TensorPayload::from_f32(vec![1, 1, 2], &[3.0, 4.0]).with_sequence_offset(5);
    sync.record_early_exit(0, 6, h5).unwrap();

    assert_eq!(sync.stage_offsets, vec![6, 4]);
    assert!(sync.has_pending_catchup());
    assert_eq!(sync.pending_count_from(0), 2);

    // Next full-depth round at offset 6 emits [1, 2, 2] from Stage 0 -> concatenated for Stage 1 at offset 4.
    let current =
        TensorPayload::from_f32(vec![1, 2, 2], &[5.0, 6.0, 7.0, 8.0]).with_sequence_offset(6);
    let (stage1_offset, combined) = sync.prepare_stage_input(1, current).unwrap();
    assert_eq!(stage1_offset, 4);
    assert_eq!(combined.sequence_offset, 4);
    assert_eq!(combined.shape, vec![1, 4, 2]);
    assert_eq!(
        combined.to_f32().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    );

    sync.set_all_offsets(8);
    assert!(!sync.has_pending_catchup());
    assert_eq!(sync.stage_offsets, vec![8, 8]);
}

#[tokio::test]
async fn test_synthetic_mock_drafter_never_proposes_multi_token_drafts_against_candle_worker() {
    use crate::cli::{Config, NodeMode};
    use crate::orchestrator::{EngineKind, Orchestrator};
    use compute_plane::{CandleConfig, CandleSliceBackend, MockBackend};

    let mut model_cfg = CandleConfig::tiny();
    model_cfg.n_layers = 4;

    let stage0 = CandleSliceBackend::from_tiny_config(model_cfg.clone(), 41).unwrap();
    let stage1 = CandleSliceBackend::from_tiny_config(model_cfg, 41).unwrap();

    let n0 = Orchestrator::start_with_engine(
        Config {
            mode: NodeMode::SwarmNode,
            layers: Some((0, 2)),
            listen_addr: "127.0.0.1:0".into(),
            total_layers: Some(4),
            probe_environment: false,
            generate_tokens: 0,
            ..Config::default()
        },
        Box::new(stage0),
        EngineKind::Candle,
    )
    .await
    .unwrap();

    let n1 = Orchestrator::start_with_engine(
        Config {
            mode: NodeMode::SwarmNode,
            layers: Some((2, 4)),
            listen_addr: "127.0.0.1:0".into(),
            bootstrap_peers: vec![format!("{}@{}", n0.peer_id(), n0.local_addr().unwrap())],
            total_layers: Some(4),
            probe_environment: false,
            generate_tokens: 0,
            ..Config::default()
        },
        Box::new(stage1),
        EngineKind::Candle,
    )
    .await
    .unwrap();

    let client_node = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        bootstrap_peers: vec![
            format!("{}@{}", n0.peer_id(), n0.local_addr().unwrap()),
            format!("{}@{}", n1.peer_id(), n1.local_addr().unwrap()),
        ],
        total_layers: Some(4),
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .unwrap();

    let client = client_node.client_with(|c| {
        c.draft_k = 6;
        c.adaptive_draft = true;
        c.specu_progressive = true;
    });
    let route = client
        .wait_for_coverage(Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(route.len(), 2);
    assert!(route[0].token_input);

    let drafter = MockBackend::new();
    assert!(drafter.is_synthetic_mock());
    let report = client
        .generate_pipeline(&route, SessionId(909), &[1, 2, 3, 4], 4, &drafter)
        .await
        .unwrap();
    // Synthetic mock drafters skip drafting (`draft = []`) on token_input pipelines so
    // decode runs `tokens=1` per step without a guaranteed-rejected fake draft token.
    assert_eq!(report.drafted, 0);
    assert_eq!(report.tokens.len(), 4);

    client_node.shutdown().await;
    n1.shutdown().await;
    n0.shutdown().await;
}

#[tokio::test]
async fn test_kv_control_evict_timeout_is_at_least_30s_and_recovers_slow_cpu_worker() {
    use async_trait::async_trait;
    use control_plane::{
        ControlPlaneNetwork, LayerPlan, NetworkConfig, NetworkDiscovery, RequestHandler,
        TransportConfig,
    };
    use protocol::{Ack, LayerRange, Message, PeerId, RpcErrorCode};

    assert!(
        CONTROL_KV_RPC_TIMEOUT >= Duration::from_secs(30),
        "CONTROL_KV_RPC_TIMEOUT must be >= 30s to accommodate busy CPU workers"
    );

    struct SlowEvictHandler;
    #[async_trait]
    impl RequestHandler for SlowEvictHandler {
        async fn handle(&self, _from: &PeerId, msg: Message) -> Message {
            match msg {
                Message::EvictCacheRequest(_) => {
                    // Exceeds TransportConfig.request_timeout (80ms) to prove evict uses CONTROL_KV_RPC_TIMEOUT.
                    tokio::time::sleep(Duration::from_millis(180)).await;
                    Message::Ack(Ack)
                }
                _ => Message::error(RpcErrorCode::Unsupported, "unsupported"),
            }
        }
    }

    struct NoopHandler;
    #[async_trait]
    impl RequestHandler for NoopHandler {
        async fn handle(&self, _from: &PeerId, _msg: Message) -> Message {
            Message::Ack(Ack)
        }
    }

    let worker = ControlPlaneNetwork::start(
        NetworkConfig {
            listen_addr: "127.0.0.1:0".parse().unwrap(),
            plan: LayerPlan {
                total_layers: 4,
                layer_mem_mb: 16,
                max_slice_layers: 4,
                vocab_fingerprint: 1,
            },
            lan_discovery: false,
            dns_seeds: Vec::new(),
            transport: TransportConfig {
                request_timeout: Duration::from_millis(80),
                ..TransportConfig::default()
            },
            ..NetworkConfig::default()
        },
        Arc::new(SlowEvictHandler),
    )
    .await
    .unwrap();
    let mut client = ControlPlaneNetwork::start(
        NetworkConfig {
            listen_addr: "127.0.0.1:0".parse().unwrap(),
            plan: LayerPlan {
                total_layers: 4,
                layer_mem_mb: 16,
                max_slice_layers: 4,
                vocab_fingerprint: 1,
            },
            lan_discovery: false,
            dns_seeds: Vec::new(),
            transport: TransportConfig {
                request_timeout: Duration::from_millis(80),
                ..TransportConfig::default()
            },
            ..NetworkConfig::default()
        },
        Arc::new(NoopHandler),
    )
    .await
    .unwrap();

    client
        .bootstrap(vec![format!(
            "{}@{}",
            worker.local_peer_id(),
            worker.local_addr().unwrap()
        )])
        .await
        .unwrap();

    // Verify normal call_stage (80ms request_timeout) times out, while call_kv_control_stage succeeds!
    let evict = Message::EvictCacheRequest(protocol::EvictCacheRequest {
        session_id: SessionId(7),
        before_offset: 0,
    });
    assert!(
        call_stage(&client, None, worker.local_peer_id(), evict.clone())
            .await
            .is_err(),
        "default short request_timeout should time out on slow CPU evict"
    );
    let reply = call_kv_control_stage(&client, None, worker.local_peer_id(), evict)
        .await
        .expect("call_kv_control_stage must wait >= 30s and succeed without failover");
    assert!(matches!(reply, Message::Ack(_)));

    let _ = LayerRange { start: 0, end: 4 };
    client.shutdown().await;
    worker.shutdown().await;
}

#[test]
fn pipeline_timeouts_default_to_60s_chained_and_45s_single_stage_and_respect_stage_timeout() {
    use super::pipeline::{resolve_chained_forward_timeout, resolve_single_stage_timeout};

    let cfg = ClientConfig::default();
    assert!(cfg.stage_timeout.is_none());
    assert!(
        resolve_chained_forward_timeout(&cfg, Duration::from_secs(5), 2) >= Duration::from_secs(60)
    );
    assert!(resolve_single_stage_timeout(&cfg, Duration::from_secs(5)) >= Duration::from_secs(45));

    let custom = ClientConfig {
        stage_timeout: Some(Duration::from_secs(90)),
        ..ClientConfig::default()
    };
    assert_eq!(
        resolve_chained_forward_timeout(&custom, Duration::from_secs(5), 2),
        Duration::from_secs(90)
    );
    assert_eq!(
        resolve_single_stage_timeout(&custom, Duration::from_secs(5)),
        Duration::from_secs(90)
    );
}

#[test]
fn cpu_backed_pipeline_slices_256_token_prompt_into_64_token_chunks_while_gpu_retains_larger_chunks(
) {
    use super::pipeline::effective_prefill_chunk;
    use latency_engine::AsyncPrefillScheduler;

    let cfg = ClientConfig::default();

    let mut cpu0 = stage("cpu-0", 0, 16);
    cpu0.token_input = true;
    cpu0.available_vram_mb = 0;
    let mut cpu1 = stage("cpu-1", 16, 32);
    cpu1.available_vram_mb = 0;

    let cpu_chunk = effective_prefill_chunk(&cfg, &[cpu0.clone(), cpu1.clone()], 256);
    assert_eq!(cpu_chunk, 64);
    let cpu_plan = AsyncPrefillScheduler::new(cpu_chunk).plan_prefill_chunks(256);
    assert_eq!(cpu_plan, vec![(0, 64), (64, 128), (128, 192), (192, 256)]);

    let mut gpu0 = stage("gpu-0", 0, 16);
    gpu0.token_input = true;
    gpu0.available_vram_mb = 8192;
    let mut gpu1 = stage("gpu-1", 16, 32);
    gpu1.available_vram_mb = 8192;

    let gpu_chunk = effective_prefill_chunk(&cfg, &[gpu0.clone(), gpu1], 256);
    assert!((128..=256).contains(&gpu_chunk));
    assert_eq!(
        AsyncPrefillScheduler::new(gpu_chunk).plan_prefill_chunks(256),
        vec![(0, 256)]
    );

    // Hybrid GPU + CPU pipeline still caps to 64-token chunks because CPU stage is in route.
    assert_eq!(effective_prefill_chunk(&cfg, &[gpu0, cpu1], 256), 64);
}

#[tokio::test]
async fn prefill_failure_with_zero_committed_tokens_allocates_fresh_session_without_evict() {
    use async_trait::async_trait;
    use control_plane::{
        ControlPlaneNetwork, LayerPlan, NetworkConfig, NetworkDiscovery, RequestHandler,
    };
    use protocol::{Ack, ForwardResponse, Message, PeerId, RpcErrorCode, TensorPayload};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let evict_called = Arc::new(AtomicUsize::new(0));
    let fail_first_prefill = Arc::new(AtomicBool::new(true));
    let seen_sessions = Arc::new(std::sync::Mutex::new(Vec::new()));

    struct PrefillRetryHandler {
        evict_called: Arc<AtomicUsize>,
        fail_first_prefill: Arc<AtomicBool>,
        seen_sessions: Arc<std::sync::Mutex<Vec<u64>>>,
    }

    #[async_trait]
    impl RequestHandler for PrefillRetryHandler {
        async fn handle(&self, _from: &PeerId, msg: Message) -> Message {
            match msg {
                Message::EvictCacheRequest(_) => {
                    self.evict_called.fetch_add(1, Ordering::SeqCst);
                    Message::Ack(Ack)
                }
                Message::DiscoCommitRequest(_) => Message::Ack(Ack),
                Message::ForwardRequest(req) => {
                    self.seen_sessions.lock().unwrap().push(req.session_id.0);
                    if self.fail_first_prefill.swap(false, Ordering::SeqCst) {
                        return Message::error(RpcErrorCode::Internal, "busy CPU prefill");
                    }
                    let verif =
                        req.verify_draft_tokens
                            .as_ref()
                            .map(|d| protocol::VerificationResult {
                                accepted_count: d.len() as u32,
                                batch_size: d.len() as u32,
                                correction_token: Some(77),
                                output_activations: None,
                            });
                    Message::ForwardResponse(ForwardResponse {
                        session_id: req.session_id,
                        sequence_offset: req.sequence_offset,
                        layer_range: req.layer_range,
                        activations: TensorPayload::from_f32(vec![1, 1, 4], &[0.0; 4]),
                        compute_micros: 10,
                        verification: verif,
                        early_exit: None,
                        stage_kv_stored_bytes: 0,
                        stage_kv_fp16_bytes: 0,
                        stage_telemetry: Vec::new(),
                        moe_telemetry: None,
                        terminal_logprobs: Vec::new(),
                    })
                }
                _ => Message::error(RpcErrorCode::Unsupported, "unsupported"),
            }
        }
    }

    struct NoopHandler;
    #[async_trait]
    impl RequestHandler for NoopHandler {
        async fn handle(&self, _from: &PeerId, _msg: Message) -> Message {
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

    let worker = ControlPlaneNetwork::start(
        net_cfg(),
        Arc::new(PrefillRetryHandler {
            evict_called: evict_called.clone(),
            fail_first_prefill,
            seen_sessions: seen_sessions.clone(),
        }),
    )
    .await
    .unwrap();
    let mut client_net = ControlPlaneNetwork::start(net_cfg(), Arc::new(NoopHandler))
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

    let mut w_cap = stage(worker.local_peer_id(), 0, 8);
    w_cap.total_layers = Some(8);
    w_cap.vocab_fingerprint = 1;
    w_cap.listen_addr = worker.local_addr().unwrap().to_string();
    client_net
        .registry()
        .register(
            worker.local_peer_id(),
            protocol::PeerRegister {
                admission: None,
                capability: w_cap.clone(),
                role: protocol::NodeRole::ComputeWorker,
                load: protocol::LoadMetrics::default(),
                knowledge: None,
                kv_prefix_bloom: Vec::new(),
                kv_block_tokens: 0,
                allocation_request: protocol::AllocationRequest::Auto,
                hardware: None,
                link_rtt_ms: None,
                wire_quant: None,
            },
        )
        .unwrap();

    let client = SwarmClient::new(
        client_net.clone(),
        ClientConfig {
            total_layers: 8,
            hidden_dim: 4,
            draft_k: 1,
            quantize: false,
            direct_chaining: false,
            fused_verify: true,
            ..ClientConfig::default()
        },
        None,
    );
    let report = client
        .generate_pipeline(
            &[w_cap],
            SessionId(100),
            &[10, 11, 12],
            1,
            &compute_plane::MockBackend::new(),
        )
        .await
        .expect("retry after zero-commit prefill failure should succeed");
    assert_eq!(report.tokens.len(), 1);
    assert_eq!(evict_called.load(Ordering::SeqCst), 1);
    let sessions = seen_sessions.lock().unwrap().clone();
    assert!(sessions.len() >= 2 && sessions[0] == 100 && sessions[1] != 100);

    client_net.shutdown().await;
    worker.shutdown().await;
}

#[tokio::test]
async fn generation_report_separates_per_stage_compute_ms_from_network_rtt_ms_and_counts_cross_host_hops(
) {
    use control_plane::NetworkDiscovery;
    use protocol::InferenceEngine;
    struct NoopHandler;
    #[async_trait::async_trait]
    impl control_plane::RequestHandler for NoopHandler {
        async fn handle(&self, _from: &PeerId, _msg: Message) -> Message {
            Message::Ack(protocol::Ack)
        }
    }

    let mut e0 = compute_plane::MockBackend::new().with_reference_target();
    e0.load_layer_slice(0, 12).await.unwrap();
    let h0 = Arc::new(
        crate::handler::NodeHandler::new(
            Arc::new(tokio::sync::Mutex::new(Box::new(e0))),
            Arc::new(std::sync::RwLock::new(Some(LayerRange {
                start: 0,
                end: 12,
            }))),
            Arc::new(latency_engine::ActivationQuantizer::new(128)),
            true,
        )
        .with_total_layers(28)
        .with_wire_quant_mode(protocol::WireQuantMode::Int8),
    );
    let mut e1 = compute_plane::MockBackend::new().with_reference_target();
    e1.load_layer_slice(12, 28).await.unwrap();
    let h1 = Arc::new(
        crate::handler::NodeHandler::new(
            Arc::new(tokio::sync::Mutex::new(Box::new(e1))),
            Arc::new(std::sync::RwLock::new(Some(LayerRange {
                start: 12,
                end: 28,
            }))),
            Arc::new(latency_engine::ActivationQuantizer::new(128)),
            true,
        )
        .with_total_layers(28)
        .with_wire_quant_mode(protocol::WireQuantMode::Int8),
    );

    let net_cfg = || control_plane::NetworkConfig {
        listen_addr: "127.0.0.1:0".parse().unwrap(),
        plan: control_plane::LayerPlan {
            total_layers: 28,
            layer_mem_mb: 512,
            max_slice_layers: 28,
            vocab_fingerprint: 0,
        },
        lan_discovery: false,
        dns_seeds: Vec::new(),
        ..control_plane::NetworkConfig::default()
    };
    let mut net0 = control_plane::ControlPlaneNetwork::start(net_cfg(), h0.clone())
        .await
        .unwrap();
    let net1 = control_plane::ControlPlaneNetwork::start(net_cfg(), h1.clone())
        .await
        .unwrap();
    let mut client_net =
        control_plane::ControlPlaneNetwork::start(net_cfg(), Arc::new(NoopHandler))
            .await
            .unwrap();
    h0.attach_network(&net0);
    h1.attach_network(&net1);

    let addr0 = net0.local_addr().unwrap();
    let addr1 = net1.local_addr().unwrap();
    client_net
        .bootstrap(vec![
            format!("{}@{}", net0.local_peer_id(), addr0),
            format!("{}@{}", net1.local_peer_id(), addr1),
        ])
        .await
        .unwrap();
    net0.bootstrap(vec![format!("{}@{}", net1.local_peer_id(), addr1)])
        .await
        .unwrap();

    let mut cap0 = stage(net0.local_peer_id(), 0, 12);
    cap0.available_vram_mb = 6144;
    cap0.listen_addr = addr0.to_string();
    cap0.total_layers = Some(28);
    cap0.activation_wire_version = protocol::ACTIVATION_WIRE_VERSION;
    cap0.quantization_capable = true;

    let mut cap1 = stage(net1.local_peer_id(), 12, 28);
    cap1.available_vram_mb = 8192;
    // Distinct host IP on cap1 to exercise cross_host_hops counting in report aggregation,
    // while net0 dials addr1 via pre-established peer connection.
    cap1.listen_addr = format!("192.168.0.180:{}", addr1.port());
    cap1.total_layers = Some(28);
    cap1.activation_wire_version = protocol::ACTIVATION_WIRE_VERSION;
    cap1.quantization_capable = true;

    net0.registry()
        .register(
            net1.local_peer_id(),
            protocol::PeerRegister {
                admission: None,
                capability: PeerCapability {
                    listen_addr: addr1.to_string(),
                    ..cap1.clone()
                },
                role: protocol::NodeRole::ComputeWorker,
                load: protocol::LoadMetrics::default(),
                knowledge: None,
                kv_prefix_bloom: Vec::new(),
                kv_block_tokens: 16,
                allocation_request: protocol::AllocationRequest::Auto,
                hardware: None,
                link_rtt_ms: None,
                wire_quant: None,
            },
        )
        .unwrap();

    let client = SwarmClient::new(
        client_net.clone(),
        ClientConfig {
            direct_chaining: true,
            wire_quant_mode: protocol::WireQuantMode::Int8,
            wire_dtype: protocol::WireDType::Int8PerToken,
            wire_dtype_explicit: true,
            draft_k: 1,
            total_layers: 28,
            hidden_dim: 4,
            ..ClientConfig::default()
        },
        None,
    );

    let report = client
        .generate_pipeline(
            &[cap0, cap1],
            SessionId(909),
            &[10, 11, 12],
            2,
            &compute_plane::MockBackend::new(),
        )
        .await
        .expect("chained two-stage generation succeeds");

    assert_eq!(report.stage_metrics.len(), 2);
    assert_eq!(report.cross_host_hops, 1);
    assert_eq!(report.wire_quant_used, "aswt-int8");
    assert!(report.activation_bytes_wire > 0);
    assert!(report.activation_bytes_fp32 > report.activation_bytes_wire);
    assert!(report.total_compute_ms >= 0.0);
    assert!(report.total_network_ms >= 0.0);
    assert_eq!(
        report.stage_metrics[0].wire_dtype,
        Some(protocol::WireDType::Int8PerToken)
    );
    assert!(report.stage_metrics[0].wire_bytes > 0);

    client_net.shutdown().await;
    net0.shutdown().await;
    net1.shutdown().await;
}

#[test]
fn wifi_and_int8_align_prefill_chunk_and_gateway_fp16_does_not_force_workers() {
    use super::pipeline::effective_prefill_chunk;

    let cfg = ClientConfig {
        mtu_profile: control_plane::MtuProfile::Wifi,
        ..ClientConfig::default()
    };
    let gpu0 = PeerCapability {
        available_vram_mb: 6144,
        token_input: true,
        ..stage("gpu-0", 0, 16)
    };
    let gpu1 = PeerCapability {
        available_vram_mb: 8192,
        ..stage("gpu-1", 16, 32)
    };
    let wifi_chunk = effective_prefill_chunk(&cfg, &[gpu0.clone(), gpu1.clone()], 256);
    assert!((32..=128).contains(&wifi_chunk), "got {wifi_chunk}");

    // Gateway with HARMONY_WIRE_QUANT=fp16 (wire_quant_explicit=true, wire_dtype_explicit=false)
    // must NOT stamp Some(F16) onto ForwardRequest.wire_dtype.
    struct NoopHandler;
    #[async_trait::async_trait]
    impl control_plane::RequestHandler for NoopHandler {
        async fn handle(
            &self,
            _from: &protocol::PeerId,
            _msg: protocol::Message,
        ) -> protocol::Message {
            protocol::Message::Ack(protocol::Ack)
        }
    }

    let gw_net = tokio::runtime::Runtime::new().unwrap().block_on(async {
        control_plane::ControlPlaneNetwork::start(
            control_plane::NetworkConfig {
                listen_addr: "127.0.0.1:0".parse().unwrap(),
                plan: control_plane::LayerPlan {
                    total_layers: 32,
                    layer_mem_mb: 16,
                    max_slice_layers: 32,
                    vocab_fingerprint: 1,
                },
                ..control_plane::NetworkConfig::default()
            },
            Arc::new(NoopHandler),
        )
        .await
        .unwrap()
    });
    let gw_client = SwarmClient::new(
        gw_net.clone(),
        ClientConfig {
            wire_quant_mode: protocol::WireQuantMode::Fp16,
            wire_quant_explicit: true,
            wire_dtype_explicit: false,
            ..ClientConfig::default()
        },
        None,
    );
    assert_eq!(
        gw_client.effective_request_wire_dtype(&[gpu0.clone(), gpu1.clone()]),
        None
    );

    let forced_client = SwarmClient::new(
        gw_net.clone(),
        ClientConfig {
            wire_dtype: protocol::WireDType::F16,
            wire_dtype_explicit: true,
            ..ClientConfig::default()
        },
        None,
    );
    assert_eq!(
        forced_client.effective_request_wire_dtype(&[gpu0, gpu1]),
        Some(protocol::WireDType::F16)
    );
    tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(gw_net.shutdown());
}

#[tokio::test]
async fn offset_mismatch_rewinds_directly_over_direct_chaining_without_relay_or_rebuild() {
    use control_plane::NetworkDiscovery;
    struct Stage0Handler {
        net: Arc<std::sync::Mutex<Option<Arc<control_plane::ControlPlaneNetwork>>>>,
        stage1: protocol::PeerId,
        seen: Arc<std::sync::Mutex<Vec<(u32, bool)>>>,
        rejected_once: std::sync::atomic::AtomicBool,
    }
    #[async_trait::async_trait]
    impl control_plane::RequestHandler for Stage0Handler {
        async fn handle(&self, _: &protocol::PeerId, msg: protocol::Message) -> protocol::Message {
            match msg {
                protocol::Message::Ping(p) => {
                    protocol::Message::Pong(protocol::Pong { nonce: p.nonce })
                }
                protocol::Message::ForwardRequest(req) => {
                    self.seen
                        .lock()
                        .unwrap()
                        .push((req.sequence_offset.0, !req.remaining_hops.is_empty()));
                    if req.sequence_offset.0 == 5
                        && !self
                            .rejected_once
                            .swap(true, std::sync::atomic::Ordering::SeqCst)
                    {
                        return protocol::Message::Error(protocol::RpcError {
                            code: protocol::RpcErrorCode::BadRequest,
                            message: "OffsetMismatch (cache holds 0 tokens, request starts at 5)"
                                .to_string(),
                        });
                    }
                    let next_net = self.net.lock().unwrap().clone().unwrap();
                    let next_req = protocol::Message::ForwardRequest(protocol::ForwardRequest {
                        layer_range: protocol::LayerRange { start: 4, end: 8 },
                        remaining_hops: Vec::new(),
                        ..req
                    });
                    next_net
                        .transport()
                        .request(&self.stage1, &next_req)
                        .await
                        .unwrap()
                }
                other => panic!("unexpected: {other:?}"),
            }
        }
    }
    struct Stage1Handler;
    #[async_trait::async_trait]
    impl control_plane::RequestHandler for Stage1Handler {
        async fn handle(&self, _: &protocol::PeerId, msg: protocol::Message) -> protocol::Message {
            match msg {
                protocol::Message::Ping(p) => {
                    protocol::Message::Pong(protocol::Pong { nonce: p.nonce })
                }
                protocol::Message::ForwardRequest(req) => {
                    let seq = req.activations.shape.get(1).copied().unwrap_or(1);
                    let acts = if req.discard_output {
                        protocol::TensorPayload::new(
                            vec![0],
                            protocol::DataType::Fp32,
                            Vec::<u8>::new(),
                        )
                    } else {
                        protocol::TensorPayload::from_f32(
                            vec![1, seq, 16],
                            &vec![0.1; (seq as usize) * 16],
                        )
                    };
                    protocol::Message::ForwardResponse(protocol::ForwardResponse {
                        session_id: req.session_id,
                        sequence_offset: req.sequence_offset,
                        layer_range: req.layer_range,
                        activations: acts,
                        verification: None,
                        early_exit: None,
                        compute_micros: 100,
                        stage_kv_stored_bytes: 0,
                        stage_kv_fp16_bytes: 0,
                        stage_telemetry: Vec::new(),
                        moe_telemetry: None,
                        terminal_logprobs: Vec::new(),
                    })
                }
                protocol::Message::EvictCacheRequest(_) => protocol::Message::Ack(protocol::Ack),
                protocol::Message::CancelSessionRequest(_) => protocol::Message::Ack(protocol::Ack),
                other => panic!("unexpected: {other:?}"),
            }
        }
    }

    let plan = control_plane::LayerPlan {
        total_layers: 8,
        layer_mem_mb: 16,
        max_slice_layers: 8,
        vocab_fingerprint: 1,
    };
    let net1 = control_plane::ControlPlaneNetwork::start(
        control_plane::NetworkConfig {
            listen_addr: "127.0.0.1:0".parse().unwrap(),
            plan,
            ..Default::default()
        },
        Arc::new(Stage1Handler),
    )
    .await
    .unwrap();
    let addr1 = net1.local_addr().unwrap();
    let cap1 = PeerCapability {
        listen_addr: addr1.to_string(),
        total_layers: Some(8),
        vocab_fingerprint: 1,
        ..stage(net1.local_peer_id(), 4, 8)
    };
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let h0 = Arc::new(Stage0Handler {
        net: Arc::new(std::sync::Mutex::new(None)),
        stage1: cap1.peer_id.clone(),
        seen: seen.clone(),
        rejected_once: std::sync::atomic::AtomicBool::new(false),
    });
    let mut net0 = control_plane::ControlPlaneNetwork::start(
        control_plane::NetworkConfig {
            listen_addr: "127.0.0.1:0".parse().unwrap(),
            plan,
            ..Default::default()
        },
        h0.clone(),
    )
    .await
    .unwrap();
    let addr0 = net0.local_addr().unwrap();
    *h0.net.lock().unwrap() = Some(net0.clone());
    net0.bootstrap(vec![format!("{}@{}", cap1.peer_id, addr1)])
        .await
        .unwrap();
    let cap0 = PeerCapability {
        listen_addr: addr0.to_string(),
        total_layers: Some(8),
        vocab_fingerprint: 1,
        token_input: true,
        ..stage(net0.local_peer_id(), 0, 4)
    };
    let mut client_net = control_plane::ControlPlaneNetwork::start(
        control_plane::NetworkConfig {
            listen_addr: "127.0.0.1:0".parse().unwrap(),
            plan,
            ..Default::default()
        },
        Arc::new(Stage1Handler),
    )
    .await
    .unwrap();
    client_net
        .bootstrap(vec![
            format!("{}@{}", cap0.peer_id, addr0),
            format!("{}@{}", cap1.peer_id, addr1),
        ])
        .await
        .unwrap();
    let client = SwarmClient::new(
        client_net.clone(),
        ClientConfig {
            direct_chaining: true,
            draft_k: 1,
            total_layers: 8,
            hidden_dim: 4,
            ..Default::default()
        },
        None,
    );
    let report = client
        .generate_with_commit_hook_and_cached_prefix(
            &GenerationTarget::Pipeline(vec![cap0, cap1]),
            SessionId(42),
            &[1, 2, 3, 4, 5, 6],
            5,
            1,
            &compute_plane::MockBackend::new(),
            None,
        )
        .await
        .expect("rewind succeeds");
    assert!(report.failovers.is_empty());
    assert!(!report.relay_fallback_used);
    assert_eq!(
        report.recovery_reason.as_deref(),
        Some("offset_mismatch_rewind")
    );
    assert_eq!(report.replayed_tokens, 5);
    let offsets = seen.lock().unwrap().clone();
    assert_eq!(offsets[0], (5, true));
    assert_eq!(offsets[1], (0, true));
    client_net.shutdown().await;
    net0.shutdown().await;
    net1.shutdown().await;
}

#[tokio::test]
async fn handler_timeout_with_all_stages_alive_retries_bounded_without_pipeline_rebuild() {
    use control_plane::NetworkDiscovery;
    struct TimeoutOnceHandler {
        timed_out_once: std::sync::atomic::AtomicBool,
    }
    #[async_trait::async_trait]
    impl control_plane::RequestHandler for TimeoutOnceHandler {
        async fn handle(&self, _: &protocol::PeerId, msg: protocol::Message) -> protocol::Message {
            match msg {
                protocol::Message::Ping(p) => {
                    protocol::Message::Pong(protocol::Pong { nonce: p.nonce })
                }
                protocol::Message::ForwardRequest(req) => {
                    if !self
                        .timed_out_once
                        .swap(true, std::sync::atomic::Ordering::SeqCst)
                    {
                        return protocol::Message::Error(protocol::RpcError {
                            code: protocol::RpcErrorCode::Internal,
                            message: "handler timed out".to_string(),
                        });
                    }
                    let seq = req.activations.shape.get(1).copied().unwrap_or(1);
                    let acts = if req.discard_output {
                        protocol::TensorPayload::new(
                            vec![0],
                            protocol::DataType::Fp32,
                            Vec::<u8>::new(),
                        )
                    } else {
                        protocol::TensorPayload::from_f32(
                            vec![1, seq, 16],
                            &vec![0.2; (seq as usize) * 16],
                        )
                    };
                    protocol::Message::ForwardResponse(protocol::ForwardResponse {
                        session_id: req.session_id,
                        sequence_offset: req.sequence_offset,
                        layer_range: req.layer_range,
                        activations: acts,
                        verification: None,
                        early_exit: None,
                        compute_micros: 50,
                        stage_kv_stored_bytes: 0,
                        stage_kv_fp16_bytes: 0,
                        stage_telemetry: Vec::new(),
                        moe_telemetry: None,
                        terminal_logprobs: Vec::new(),
                    })
                }
                protocol::Message::EvictCacheRequest(_) => protocol::Message::Ack(protocol::Ack),
                protocol::Message::CancelSessionRequest(_) => protocol::Message::Ack(protocol::Ack),
                other => panic!("unexpected: {other:?}"),
            }
        }
    }

    let plan = control_plane::LayerPlan {
        total_layers: 8,
        layer_mem_mb: 16,
        max_slice_layers: 8,
        vocab_fingerprint: 1,
    };
    let net0 = control_plane::ControlPlaneNetwork::start(
        control_plane::NetworkConfig {
            listen_addr: "127.0.0.1:0".parse().unwrap(),
            plan,
            ..Default::default()
        },
        Arc::new(TimeoutOnceHandler {
            timed_out_once: std::sync::atomic::AtomicBool::new(false),
        }),
    )
    .await
    .unwrap();
    let addr0 = net0.local_addr().unwrap();
    let cap0 = PeerCapability {
        listen_addr: addr0.to_string(),
        total_layers: Some(8),
        vocab_fingerprint: 1,
        token_input: true,
        ..stage(net0.local_peer_id(), 0, 8)
    };
    let mut client_net = control_plane::ControlPlaneNetwork::start(
        control_plane::NetworkConfig {
            listen_addr: "127.0.0.1:0".parse().unwrap(),
            plan,
            ..Default::default()
        },
        Arc::new(TimeoutOnceHandler {
            timed_out_once: std::sync::atomic::AtomicBool::new(true),
        }),
    )
    .await
    .unwrap();
    client_net
        .bootstrap(vec![format!("{}@{}", cap0.peer_id, addr0)])
        .await
        .unwrap();
    let client = SwarmClient::new(
        client_net.clone(),
        ClientConfig {
            direct_chaining: true,
            draft_k: 1,
            total_layers: 8,
            hidden_dim: 4,
            ..Default::default()
        },
        None,
    );
    let report = client
        .generate_pipeline(
            &[cap0],
            SessionId(77),
            &[1, 2, 3],
            2,
            &compute_plane::MockBackend::new(),
        )
        .await
        .expect("overload retry succeeds");
    assert!(report.failovers.is_empty());
    assert!(!report.relay_fallback_used);
    assert_eq!(report.tokens.len(), 2);
    client_net.shutdown().await;
    net0.shutdown().await;
}

#[tokio::test]
async fn client_disconnect_after_failover_session_rotation_cancels_rotated_session_and_leaves_zero_leases(
) {
    use control_plane::NetworkDiscovery;
    let active_sessions = Arc::new(std::sync::Mutex::new(std::collections::HashSet::from([
        100u64, 200u64,
    ])));
    struct CancelTrackingHandler {
        active_sessions: Arc<std::sync::Mutex<std::collections::HashSet<u64>>>,
    }
    #[async_trait::async_trait]
    impl control_plane::RequestHandler for CancelTrackingHandler {
        async fn handle(&self, _: &protocol::PeerId, msg: protocol::Message) -> protocol::Message {
            if let protocol::Message::CancelSessionRequest(req) = msg {
                self.active_sessions
                    .lock()
                    .unwrap()
                    .remove(&req.session_id.0);
            }
            protocol::Message::Ack(protocol::Ack)
        }
    }
    let plan = control_plane::LayerPlan {
        total_layers: 8,
        layer_mem_mb: 16,
        max_slice_layers: 8,
        vocab_fingerprint: 1,
    };
    let net = control_plane::ControlPlaneNetwork::start(
        control_plane::NetworkConfig {
            listen_addr: "127.0.0.1:0".parse().unwrap(),
            plan,
            ..Default::default()
        },
        Arc::new(CancelTrackingHandler {
            active_sessions: active_sessions.clone(),
        }),
    )
    .await
    .unwrap();
    let addr = net.local_addr().unwrap();
    let cap = PeerCapability {
        listen_addr: addr.to_string(),
        total_layers: Some(8),
        vocab_fingerprint: 1,
        ..stage(net.local_peer_id(), 0, 8)
    };
    let mut client_net = control_plane::ControlPlaneNetwork::start(
        control_plane::NetworkConfig {
            listen_addr: "127.0.0.1:0".parse().unwrap(),
            plan,
            ..Default::default()
        },
        Arc::new(CancelTrackingHandler {
            active_sessions: active_sessions.clone(),
        }),
    )
    .await
    .unwrap();
    client_net
        .bootstrap(vec![format!("{}@{}", cap.peer_id, addr)])
        .await
        .unwrap();
    let client = SwarmClient::new(client_net.clone(), ClientConfig::default(), None);

    let handle =
        super::ActiveSessionHandle::new(GenerationTarget::Pipeline(vec![cap]), SessionId(100));
    handle.rotate_session(SessionId(200));
    handle.mark_cancelled();
    if let Some((target, sessions)) = handle.take_for_cancel() {
        for sid in sessions {
            client.broadcast_cancel(&target, sid).await;
        }
    }
    assert!(active_sessions.lock().unwrap().is_empty());
    client_net.shutdown().await;
    net.shutdown().await;
}

#[tokio::test]
async fn undrafted_token_input_decode_samples_on_terminal_stage_with_under_256_bytes_wire_payload()
{
    use async_trait::async_trait;
    use control_plane::NetworkDiscovery;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const VOCAB: usize = 151_936;
    const STEPS: u32 = 90;

    struct LargeVocabStage {
        terminal: bool,
        forward_calls: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl protocol::InferenceEngine for LargeVocabStage {
        async fn load_layer_slice(&mut self, _start: u16, _end: u16) -> protocol::Result<()> {
            Ok(())
        }
        async fn forward_activations(
            &mut self,
            activations: TensorPayload,
            _session_id: SessionId,
        ) -> protocol::Result<TensorPayload> {
            self.forward_calls.fetch_add(1, Ordering::Relaxed);
            let seq_len = activations.shape.get(1).copied().unwrap_or(1);
            if !self.terminal {
                let vals = vec![0.5_f32; (seq_len as usize) * 8];
                return Ok(TensorPayload::from_f32(vec![1, seq_len, 8], &vals)
                    .with_sequence_offset(activations.sequence_offset));
            }
            let mut logits = vec![-10.0_f32; (seq_len as usize) * VOCAB];
            for r in 0..(seq_len as usize) {
                let target = ((activations.sequence_offset as usize) + r + 7) % VOCAB;
                logits[r * VOCAB + target] = 10.0;
            }
            Ok(
                TensorPayload::from_f32(vec![1, seq_len, VOCAB as u32], &logits)
                    .with_sequence_offset(activations.sequence_offset),
            )
        }
        async fn verify_speculative_batch(
            &self,
            _draft_tokens: Vec<u32>,
            _activations: TensorPayload,
        ) -> protocol::Result<protocol::VerificationResult> {
            unreachable!("not used when draft is empty")
        }
        async fn evict_kv_cache(
            &mut self,
            _session_id: SessionId,
            _before_offset: u32,
        ) -> protocol::Result<()> {
            Ok(())
        }
        async fn sample_terminal_logits(
            &self,
            activations: TensorPayload,
            params: &protocol::TerminalSampleParams,
            repetition_penalty: f32,
            penalty_tokens: Vec<u32>,
            _grammar: Option<&protocol::GrammarConstraint>,
            _prompt_token_len: u32,
        ) -> protocol::Result<(u32, Vec<protocol::TokenLogprob>)> {
            let logits = activations.to_f32()?;
            let sampling = compute_plane::SamplingParams {
                temperature: params.temperature,
                top_p: params.top_p,
                top_k: params.top_k as usize,
                repetition_penalty,
                stop_tokens: Vec::new(),
            };
            compute_plane::sample_terminal_row(
                &logits,
                &sampling,
                params.seed,
                &penalty_tokens,
                params.top_logprobs,
            )
            .map_err(|e| protocol::ProtocolError::Backend(e.to_string()))
        }
    }

    let plan = control_plane::LayerPlan {
        total_layers: 32,
        layer_mem_mb: 16,
        max_slice_layers: 16,
        vocab_fingerprint: 1,
    };
    let s0_calls = Arc::new(AtomicUsize::new(0));
    let s1_calls = Arc::new(AtomicUsize::new(0));

    let s0_handler = Arc::new(
        NodeHandler::new(
            Arc::new(tokio::sync::Mutex::new(Box::new(LargeVocabStage {
                terminal: false,
                forward_calls: s0_calls.clone(),
            }))),
            Arc::new(std::sync::RwLock::new(Some(LayerRange {
                start: 0,
                end: 16,
            }))),
            Arc::new(latency_engine::ActivationQuantizer::new(8)),
            false,
        )
        .with_total_layers(32),
    );
    let s0_net = control_plane::ControlPlaneNetwork::start(
        control_plane::NetworkConfig {
            listen_addr: "127.0.0.1:0".parse().unwrap(),
            plan,
            ..Default::default()
        },
        s0_handler.clone(),
    )
    .await
    .unwrap();
    s0_handler.attach_network(&s0_net);
    let s0_addr = s0_net.local_addr().unwrap();

    let s1_handler = Arc::new(
        NodeHandler::new(
            Arc::new(tokio::sync::Mutex::new(Box::new(LargeVocabStage {
                terminal: true,
                forward_calls: s1_calls.clone(),
            }))),
            Arc::new(std::sync::RwLock::new(Some(LayerRange {
                start: 16,
                end: 32,
            }))),
            Arc::new(latency_engine::ActivationQuantizer::new(8)),
            false,
        )
        .with_total_layers(32),
    );
    let s1_net = control_plane::ControlPlaneNetwork::start(
        control_plane::NetworkConfig {
            listen_addr: "127.0.0.1:0".parse().unwrap(),
            plan,
            ..Default::default()
        },
        s1_handler.clone(),
    )
    .await
    .unwrap();
    s1_handler.attach_network(&s1_net);
    let s1_addr = s1_net.local_addr().unwrap();

    let mut client_net = control_plane::ControlPlaneNetwork::start(
        control_plane::NetworkConfig {
            listen_addr: "127.0.0.1:0".parse().unwrap(),
            plan,
            ..Default::default()
        },
        Arc::new(NodeHandler::new(
            Arc::new(tokio::sync::Mutex::new(Box::new(
                compute_plane::MockBackend::new(),
            ))),
            Arc::new(std::sync::RwLock::new(None)),
            Arc::new(latency_engine::ActivationQuantizer::new(8)),
            false,
        )),
    )
    .await
    .unwrap();
    client_net
        .bootstrap(vec![
            format!("{}@{}", s0_net.local_peer_id(), s0_addr),
            format!("{}@{}", s1_net.local_peer_id(), s1_addr),
        ])
        .await
        .unwrap();

    let direct_req = Message::ForwardRequest(protocol::ForwardRequest {
        session_id: SessionId(55),
        sequence_offset: protocol::SequenceOffset(0),
        layer_range: LayerRange { start: 16, end: 32 },
        activations: TensorPayload::from_f32(vec![1, 1, 8], &[0.5; 8]),
        remaining_hops: Vec::new(),
        verify_draft_tokens: None,
        discard_output: false,
        repetition_penalty: 1.0,
        penalty_tokens: Vec::new(),
        draft_id: None,
        draft_probs: Vec::new(),
        adapter_id: None,
        early_exit_threshold: 1.0,
        grammar: None,
        prompt_token_len: 0,
        wire_dtype: None,
        terminal_sample: Some(protocol::TerminalSampleParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: 55,
            top_logprobs: None,
        }),
    });
    let reply = client_net
        .transport()
        .request(&s1_net.local_peer_id().clone(), &direct_req)
        .await
        .unwrap();
    let encoded_reply_len = protocol::serialization::encode_frame(&reply).unwrap().len();
    match reply {
        Message::ForwardResponse(resp) => {
            assert_eq!(resp.activations.wire_bytes(), 0);
            assert_eq!(
                resp.verification.as_ref().and_then(|v| v.correction_token),
                Some(7)
            );
            assert!(
                encoded_reply_len < 256,
                "expected < 256 byte wire response, got {encoded_reply_len}"
            );
        }
        other => panic!("expected ForwardResponse, got {other:?}"),
    }

    let route = vec![
        PeerCapability {
            listen_addr: s0_addr.to_string(),
            total_layers: Some(32),
            vocab_fingerprint: 1,
            token_input: true,
            ..stage(s0_net.local_peer_id(), 0, 16)
        },
        PeerCapability {
            listen_addr: s1_addr.to_string(),
            total_layers: Some(32),
            vocab_fingerprint: 1,
            ..stage(s1_net.local_peer_id(), 16, 32)
        },
    ];
    let client = SwarmClient::new(
        client_net.clone(),
        ClientConfig {
            total_layers: 32,
            hidden_dim: 8,
            ..Default::default()
        },
        None,
    );
    let drafter = compute_plane::MockBackend::new();
    let report = client
        .generate_pipeline(&route, SessionId(77), &[1, 2, 3], STEPS, &drafter)
        .await
        .unwrap();
    assert_eq!(report.tokens.len(), STEPS as usize);
    assert!(
        report.activation_bytes_wire < 64 * 1024,
        "expected KB-scale total activation_bytes_wire (< 64 KiB for 90 steps), got {}",
        report.activation_bytes_wire
    );

    client_net.shutdown().await;
    s1_net.shutdown().await;
    s0_net.shutdown().await;
}

#[tokio::test]
async fn terminal_sampling_preserves_greedy_and_stochastic_top_p_top_k_grammar_parity() {
    use protocol::InferenceEngine;
    let mut cfg = compute_plane::CandleConfig::tiny();
    cfg.vocab_size = 256;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.n_layers = 2;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 8;
    cfg.max_positions = 128;
    let tokenizer = compute_plane::ByteFallbackTokenizer;
    let mut engine = compute_plane::CandleSliceBackend::from_tiny_config(cfg.clone(), 42)
        .unwrap()
        .with_tokenizer(&tokenizer);
    engine.load_layer_slice(0, 2).await.unwrap();

    let prompt = [1_u32, 5, 9];
    let out = engine
        .forward_activations_with_options(
            TensorPayload::from_token_ids(&prompt),
            SessionId(101),
            protocol::ForwardExecOptions {
                logits_mode: protocol::LogitsMode::LastTokenOnly,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let logits = out.to_f32().unwrap();
    let vocab = cfg.vocab_size;

    let greedy_params = protocol::TerminalSampleParams {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        seed: 101,
        top_logprobs: None,
    };
    let (tok_term, lps) = engine
        .sample_terminal_logits(out.clone(), &greedy_params, 1.0, Vec::new(), None, 3)
        .await
        .unwrap();
    assert!(lps.is_empty());
    let mut gw =
        compute_plane::SpeculativeVerifier::new(compute_plane::SamplingParams::default(), 101)
            .unwrap();
    let gw_out = gw.verify(&[], &logits, vocab, &[]).unwrap();
    assert_eq!(tok_term, gw_out.emitted_tokens[0]);

    let stoch_params = protocol::TerminalSampleParams {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 40,
        seed: 101 ^ 7,
        top_logprobs: Some(3),
    };
    let pen = vec![1_u32, 5, 9, 12];
    let (tok_term_s, lps_s) = engine
        .sample_terminal_logits(out.clone(), &stoch_params, 1.1, pen.clone(), None, 3)
        .await
        .unwrap();
    assert_eq!(lps_s.len(), 3);
    let mut gw_s = compute_plane::SpeculativeVerifier::new(
        compute_plane::SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            repetition_penalty: 1.1,
            stop_tokens: Vec::new(),
        },
        101 ^ 7,
    )
    .unwrap();
    let gw_s_out = gw_s.verify(&[], &logits, vocab, &pen).unwrap();
    assert_eq!(tok_term_s, gw_s_out.emitted_tokens[0]);

    let json_grammar = protocol::GrammarConstraint::JsonObject;
    let (tok_term_g, _) = engine
        .sample_terminal_logits(
            out.clone(),
            &greedy_params,
            1.0,
            Vec::new(),
            Some(&json_grammar),
            3,
        )
        .await
        .unwrap();
    let ver_g = engine
        .verify_speculative_batch_constrained(
            Vec::new(),
            out,
            1.0,
            Vec::new(),
            Some(&json_grammar),
            3,
        )
        .await
        .unwrap();
    assert_eq!(Some(tok_term_g), ver_g.correction_token);
}
