use super::sim::WanSim;
use super::*;
use protocol::{Ack, Ping, Pong};
use std::time::Instant;

struct Echo;

#[async_trait]
impl RequestHandler for Echo {
    async fn handle(&self, _from: &PeerId, request: Message) -> Message {
        match request {
            Message::Ping(p) => Message::Pong(Pong { nonce: p.nonce }),
            Message::Ack(_) => {
                tokio::time::sleep(Duration::from_secs(30)).await;
                Message::Ack(Ack)
            }
            _ => Message::error(RpcErrorCode::Unsupported, "echo only"),
        }
    }
}

fn loopback() -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], 0))
}

fn node(cfg: TransportConfig) -> QuicTransport {
    QuicTransport::bind(loopback(), cfg, Arc::new(Echo)).unwrap()
}

#[tokio::test]
async fn connect_authenticates_identity_both_ways() {
    let server = node(TransportConfig::default());
    let client = node(TransportConfig::default());

    let seen = client
        .connect(server.local_addr().unwrap(), None)
        .await
        .unwrap();
    assert_eq!(&seen, server.local_peer_id());
    assert_ne!(client.local_peer_id(), server.local_peer_id());
    assert_eq!(seen.len(), 64);

    // The server learned the client's identity from the inbound connection.
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(
        server.connected_peers(),
        vec![client.local_peer_id().clone()]
    );
}

#[tokio::test]
async fn request_response_and_remote_error() {
    let server = node(TransportConfig::default());
    let client = node(TransportConfig::default());
    let peer = client
        .connect(server.local_addr().unwrap(), None)
        .await
        .unwrap();

    let reply = client
        .request(&peer, &Message::Ping(Ping { nonce: 77 }))
        .await
        .unwrap();
    assert_eq!(reply, Message::Pong(Pong { nonce: 77 }));

    let err = client
        .request(
            &peer,
            &Message::EvictCacheRequest(protocol::EvictCacheRequest {
                session_id: protocol::SessionId(1),
                before_offset: 0,
            }),
        )
        .await
        .unwrap_err();
    assert!(matches!(
        err,
        TransportError::Remote {
            code: RpcErrorCode::Unsupported,
            ..
        }
    ));
    assert!(client.bytes_sent() > 0 && client.bytes_received() > 0);
}

#[tokio::test]
async fn server_can_call_back_over_inbound_connection() {
    let server = node(TransportConfig::default());
    let client = node(TransportConfig::default());
    client
        .connect(server.local_addr().unwrap(), None)
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;

    let reply = server
        .request(client.local_peer_id(), &Message::Ping(Ping { nonce: 5 }))
        .await
        .unwrap();
    assert_eq!(reply, Message::Pong(Pong { nonce: 5 }));
}

#[tokio::test]
async fn concurrent_requests_are_multiplexed() {
    let server = node(TransportConfig::default());
    let client = Arc::new(node(TransportConfig::default()));
    let peer = client
        .connect(server.local_addr().unwrap(), None)
        .await
        .unwrap();

    let mut tasks = Vec::new();
    for nonce in 0..32u64 {
        let (client, peer) = (client.clone(), peer.clone());
        tasks.push(tokio::spawn(async move {
            client.request(&peer, &Message::Ping(Ping { nonce })).await
        }));
    }
    for (nonce, task) in tasks.into_iter().enumerate() {
        let reply = task.await.unwrap().unwrap();
        assert_eq!(
            reply,
            Message::Pong(Pong {
                nonce: nonce as u64
            })
        );
    }
    assert_eq!(client.connected_peers().len(), 1, "one pooled connection");
}

#[tokio::test]
async fn pinned_identity_mismatch_is_rejected() {
    let server = node(TransportConfig::default());
    let client = node(TransportConfig::default());
    let wrong = "0".repeat(64);
    let err = client
        .connect(server.local_addr().unwrap(), Some(&wrong))
        .await
        .unwrap_err();
    assert!(matches!(err, TransportError::PeerIdMismatch { .. }));
    assert!(client.connected_peers().is_empty());
}

#[tokio::test]
async fn per_hop_timeout_is_enforced() {
    let server = node(TransportConfig::default());
    let client = node(TransportConfig::default());
    let peer = client
        .connect(server.local_addr().unwrap(), None)
        .await
        .unwrap();

    let started = Instant::now();
    let err = client
        .request_with_timeout(&peer, &Message::Ack(Ack), Duration::from_millis(200))
        .await
        .unwrap_err();
    assert!(matches!(err, TransportError::Timeout { .. }));
    assert!(started.elapsed() < Duration::from_secs(2));
}
#[tokio::test]
async fn connect_to_dead_address_times_out() {
    let cfg = TransportConfig {
        connect_timeout: Duration::from_millis(300),
        ..TransportConfig::default()
    };
    let client = node(cfg);
    // Bind-and-drop to obtain a port with nothing listening.
    let dead = {
        let s = std::net::UdpSocket::bind(loopback()).unwrap();
        s.local_addr().unwrap()
    };
    let started = Instant::now();
    assert!(client.connect(dead, None).await.is_err());
    assert!(started.elapsed() < Duration::from_secs(3));
}

#[tokio::test]
async fn request_to_unknown_peer_fails_fast() {
    let client = node(TransportConfig::default());
    let err = client
        .request("nobody", &Message::Ping(Ping { nonce: 1 }))
        .await
        .unwrap_err();
    assert!(matches!(err, TransportError::NoConnection(_)));
}

#[tokio::test]
async fn simultaneous_dials_converge_on_one_working_connection() {
    let a = Arc::new(node(TransportConfig::default()));
    let b = Arc::new(node(TransportConfig::default()));
    let (a_addr, b_addr) = (a.local_addr().unwrap(), b.local_addr().unwrap());
    let (a_id, b_id) = (a.local_peer_id().clone(), b.local_peer_id().clone());

    let (ra, rb) = tokio::join!(
        a.connect(b_addr, Some(&b_id)),
        b.connect(a_addr, Some(&a_id))
    );
    ra.unwrap();
    rb.unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;

    // Both sides still have a live connection, and it carries traffic both ways.
    assert!(a.is_connected(&b_id) && b.is_connected(&a_id));
    let reply = a
        .request(&b_id, &Message::Ping(Ping { nonce: 1 }))
        .await
        .unwrap();
    assert_eq!(reply, Message::Pong(Pong { nonce: 1 }));
    let reply = b
        .request(&a_id, &Message::Ping(Ping { nonce: 2 }))
        .await
        .unwrap();
    assert_eq!(reply, Message::Pong(Pong { nonce: 2 }));
}

#[tokio::test]
async fn simulated_wan_adds_one_rtt_per_request() {
    let server = node(TransportConfig::default());
    let client = node(TransportConfig {
        simulated_rtt_ms: 80,
        simulated_jitter_ms: 20,
        ..TransportConfig::default()
    });
    let peer = client
        .connect(server.local_addr().unwrap(), None)
        .await
        .unwrap();

    let mut samples = Vec::new();
    for nonce in 0..5 {
        let started = Instant::now();
        client
            .request(&peer, &Message::Ping(Ping { nonce }))
            .await
            .unwrap();
        samples.push(started.elapsed());
    }
    for s in &samples {
        assert!(
            *s >= Duration::from_millis(68) && *s < Duration::from_millis(200),
            "{s:?}"
        );
    }
    let distinct = samples.windows(2).filter(|w| w[0] != w[1]).count();
    assert!(distinct > 0, "jitter should vary the samples");

    // The server side does not simulate, so its calls are fast.
    let started = Instant::now();
    tokio::time::sleep(Duration::from_millis(50)).await;
    server
        .request(client.local_peer_id(), &Message::Ping(Ping { nonce: 9 }))
        .await
        .unwrap();
    assert!(started.elapsed() < Duration::from_millis(120));
}

#[tokio::test]
async fn simulated_delay_counts_against_the_hop_timeout() {
    let server = node(TransportConfig::default());
    let client = node(TransportConfig {
        simulated_rtt_ms: 300,
        ..TransportConfig::default()
    });
    let peer = client
        .connect(server.local_addr().unwrap(), None)
        .await
        .unwrap();
    let err = client
        .request_with_timeout(
            &peer,
            &Message::Ping(Ping { nonce: 1 }),
            Duration::from_millis(100),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, TransportError::Timeout { .. }));
}

#[test]
fn wan_sim_is_deterministic_and_nonnegative() {
    let cfg = TransportConfig {
        simulated_rtt_ms: 4,
        simulated_jitter_ms: 40,
        ..TransportConfig::default()
    };
    let (a, b) = (
        WanSim::from_config(&cfg).unwrap(),
        WanSim::from_config(&cfg).unwrap(),
    );
    for _ in 0..50 {
        assert_eq!(a.leg(), b.leg());
    }
    assert!(WanSim::from_config(&TransportConfig::default()).is_none());
}

#[tokio::test]
async fn shutdown_closes_connections_and_is_idempotent() {
    let server = node(TransportConfig::default());
    let client = node(TransportConfig::default());
    let peer = client
        .connect(server.local_addr().unwrap(), None)
        .await
        .unwrap();
    server.shutdown().await;
    server.shutdown().await;

    let err = client
        .request_with_timeout(
            &peer,
            &Message::Ping(Ping { nonce: 1 }),
            Duration::from_secs(1),
        )
        .await;
    assert!(err.is_err());
}

#[tokio::test]
async fn requests_to_a_departed_peer_fail_fast_without_redialing() {
    let server = node(TransportConfig::default());
    let client = node(TransportConfig {
        redial_timeout: Duration::from_secs(3),
        ..TransportConfig::default()
    });
    let peer = client
        .connect(server.local_addr().unwrap(), None)
        .await
        .unwrap();
    server.shutdown().await;
    // Let the CONNECTION_CLOSE frame arrive.
    tokio::time::sleep(Duration::from_millis(100)).await;

    let started = Instant::now();
    let err = client
        .request(&peer, &Message::Ping(Ping { nonce: 1 }))
        .await
        .unwrap_err();
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "took {:?}: {err}",
        started.elapsed()
    );
}

#[tokio::test]
async fn silent_crash_is_detected_by_the_idle_timeout() {
    let fast_idle = TransportConfig {
        max_idle_timeout: Duration::from_millis(1200),
        keep_alive_interval: Duration::from_millis(250),
        ..TransportConfig::default()
    };
    let server = node(fast_idle.clone());
    let client = node(fast_idle);
    let peer = client
        .connect(server.local_addr().unwrap(), None)
        .await
        .unwrap();

    // Keep-alives carry an otherwise idle connection across several idle windows.
    tokio::time::sleep(Duration::from_millis(2600)).await;
    assert!(client.is_connected(&peer), "keep-alive must hold the link");
    client
        .request(&peer, &Message::Ping(Ping { nonce: 1 }))
        .await
        .unwrap();

    server.simulate_crash();
    let crashed = Instant::now();
    // A request in flight to the dead peer fails when the connection dies.
    let in_flight = client.request_with_timeout(
        &peer,
        &Message::Ping(Ping { nonce: 2 }),
        Duration::from_secs(5),
    );
    let err = in_flight.await.unwrap_err();
    let detected = crashed.elapsed();
    assert!(!client.is_connected(&peer), "{err}");
    assert!(
        detected < Duration::from_millis(1500),
        "took {detected:?}: {err}"
    );
    assert!(
        detected > Duration::from_millis(700),
        "no CONNECTION_CLOSE was sent, so this had to wait for the idle timeout ({detected:?})"
    );
}

#[tokio::test]
async fn test_wan_bbr_flow_windows_and_persistent_bidi_stream_pooling() {
    let cfg = TransportConfig::default();
    assert_eq!(cfg.stream_receive_window_bytes, 8 * 1024 * 1024);
    assert_eq!(cfg.connection_receive_window_bytes, 32 * 1024 * 1024);
    assert_eq!(cfg.send_window_bytes, 32 * 1024 * 1024);
    assert_eq!(cfg.initial_rtt, Duration::from_millis(10));
    assert_eq!(
        cfg.mtu_discovery_upper_bound,
        DEFAULT_MTU_DISCOVERY_UPPER_BOUND
    );
    assert_eq!(cfg.mtu_discovery_upper_bound, 1452);
    assert_eq!(cfg.udp_recv_buffer_bytes, 16 * 1024 * 1024);
    assert_eq!(cfg.udp_send_buffer_bytes, 16 * 1024 * 1024);
    assert_eq!(cfg.udp_busy_poll_us, 50);
    assert!(cfg.enable_bbr);

    let wan_cfg = TransportConfig::wan_profile();
    assert_eq!(wan_cfg.keep_alive_interval, Duration::from_secs(5));

    let server = node(TransportConfig::default());
    let client = node(TransportConfig::default());
    let peer = client
        .connect(server.local_addr().unwrap(), None)
        .await
        .unwrap();

    for nonce in 0..10u64 {
        let reply = client
            .request(&peer, &Message::Ping(Ping { nonce }))
            .await
            .unwrap();
        assert_eq!(reply, Message::Pong(Pong { nonce }));
    }
    assert!(
        client.reused_streams() >= 9,
        "expected >= 9 warm pooled bidirectional stream reuses across 10 sequential RPCs, got {}",
        client.reused_streams()
    );
}

#[tokio::test]
async fn test_binary_activation_scatter_gather_round_trips_over_pooled_quic_streams() {
    use protocol::{
        ForwardRequest, ForwardResponse, LayerRange, SequenceOffset, SessionId, TensorPayload,
    };

    struct ForwardEcho;

    #[async_trait]
    impl RequestHandler for ForwardEcho {
        async fn handle(&self, _from: &PeerId, request: Message) -> Message {
            match request {
                Message::ForwardRequest(req) => Message::ForwardResponse(ForwardResponse {
                    session_id: req.session_id,
                    sequence_offset: req.sequence_offset,
                    layer_range: req.layer_range,
                    activations: req.activations,
                    compute_micros: 12,
                    verification: None,
                    early_exit: None,
                    stage_kv_stored_bytes: 0,
                    stage_kv_fp16_bytes: 0,
                    stage_telemetry: Vec::new(),
                    moe_telemetry: None,
                    terminal_logprobs: Vec::new(),
                }),
                other => other,
            }
        }
    }

    let server = QuicTransport::bind(
        loopback(),
        TransportConfig::default(),
        Arc::new(ForwardEcho),
    )
    .unwrap();
    let client = QuicTransport::bind(
        loopback(),
        TransportConfig::default(),
        Arc::new(ForwardEcho),
    )
    .unwrap();
    let peer = client
        .connect(server.local_addr().unwrap(), None)
        .await
        .unwrap();

    let values: Vec<f32> = (0..1536).map(|i| (i as f32 - 768.0) * 0.01).collect();
    let payload = TensorPayload::from_int8_per_token(vec![1, 1, 1536], &values)
        .unwrap()
        .with_sequence_offset(3);

    for step in 0..10u32 {
        let req = Message::ForwardRequest(ForwardRequest {
            session_id: SessionId(55),
            sequence_offset: SequenceOffset(step),
            layer_range: LayerRange { start: 0, end: 8 },
            activations: payload.clone(),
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
            wire_dtype: Some(protocol::WireDType::Int8PerToken),
            terminal_sample: None,
        });
        let reply = client.request(&peer, &req).await.unwrap();
        match reply {
            Message::ForwardResponse(resp) => {
                assert_eq!(resp.session_id, SessionId(55));
                assert_eq!(resp.sequence_offset, SequenceOffset(step));
                assert_eq!(resp.activations, payload);
            }
            other => panic!("unexpected reply {other:?}"),
        }
    }
    assert!(
        client.reused_streams() >= 9,
        "expected >= 9 warm pooled streams, got {}",
        client.reused_streams()
    );
}

#[test]
fn persistent_identity_file_matches_quic_transport_peer_id() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "harmony-idfile-test-{}-{nanos}",
        std::process::id()
    ));
    let id_path = dir.join("identity.key");

    let pre_id = crate::load_or_create_identity_file(&id_path).unwrap();
    assert_eq!(pre_id.len(), 64);
    assert!(id_path.is_file());

    let pre_id_again = crate::load_or_create_identity_file(&id_path).unwrap();
    assert_eq!(pre_id, pre_id_again);

    let cfg = TransportConfig {
        identity_file: Some(id_path),
        ..TransportConfig::default()
    };
    let rt = tokio::runtime::Runtime::new().unwrap();
    let bound_id = rt.block_on(async {
        let transport = QuicTransport::bind(loopback(), cfg, Arc::new(Echo)).unwrap();
        let id = transport.local_peer_id().clone();
        transport.shutdown().await;
        id
    });
    assert_eq!(bound_id, pre_id);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn unadmitted_peer_oversized_frame_disconnects_before_allocation() {
    use protocol::{ForwardRequest, LayerRange, SequenceOffset, SessionId, TensorPayload};
    use std::sync::atomic::AtomicUsize;

    struct CountingHandler(Arc<AtomicUsize>);

    #[async_trait]
    impl RequestHandler for CountingHandler {
        async fn handle(&self, _from: &PeerId, _request: Message) -> Message {
            self.0.fetch_add(1, Ordering::SeqCst);
            Message::Ack(Ack)
        }
    }

    let calls = Arc::new(AtomicUsize::new(0));
    let gate: AdmissionGate = Arc::new(|_| false);
    let server = QuicTransport::bind_with_admission_gate(
        loopback(),
        TransportConfig::default(),
        Arc::new(CountingHandler(calls.clone())),
        Some(gate),
    )
    .unwrap();
    let client = node(TransportConfig::default());
    let peer = client
        .connect(server.local_addr().unwrap(), None)
        .await
        .unwrap();

    // Send a >1 MiB ForwardRequest frame from an unadmitted peer.
    let big_payload = TensorPayload::new(
        vec![1, 1, 262_144],
        protocol::DataType::Fp32,
        vec![0u8; 1024 * 1024],
    );
    let oversized_req = Message::ForwardRequest(ForwardRequest {
        session_id: SessionId(1),
        sequence_offset: SequenceOffset(0),
        layer_range: LayerRange { start: 0, end: 8 },
        activations: big_payload,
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
        terminal_sample: None,
    });
    let err = client
        .request(&peer, &oversized_req)
        .await
        .expect_err("1 MiB frame from unadmitted peer must fail");
    assert!(
        matches!(err, TransportError::Io(_)),
        "unexpected error: {err}"
    );

    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "handler must not be called"
    );
    assert_eq!(
        server.bytes_received(),
        0,
        "oversized pre-admission frame must be rejected before payload read/allocation"
    );
    assert!(
        !client.is_connected(&peer),
        "server must immediately disconnect unadmitted peer sending oversized frame"
    );

    client.shutdown().await;
    server.shutdown().await;
}

#[tokio::test]
async fn unadmitted_peer_allows_only_ping_and_register_until_admitted() {
    use protocol::{
        ExecutionMode, LayerRange, LoadMetrics, NodeRole, PeerCapability, PeerRegister,
    };
    use std::sync::atomic::AtomicUsize;

    struct GateHandler {
        calls: Arc<AtomicUsize>,
        admitted: Arc<Mutex<HashSet<PeerId>>>,
    }

    #[async_trait]
    impl RequestHandler for GateHandler {
        async fn handle(&self, from: &PeerId, request: Message) -> Message {
            self.calls.fetch_add(1, Ordering::SeqCst);
            match request {
                Message::Ping(p) => Message::Pong(Pong { nonce: p.nonce }),
                Message::PeerRegister(_) => {
                    lock(&self.admitted).insert(from.clone());
                    Message::Ack(Ack)
                }
                _ => Message::Ack(Ack),
            }
        }
    }

    let calls = Arc::new(AtomicUsize::new(0));
    let admitted = Arc::new(Mutex::new(HashSet::new()));
    let gate_set = admitted.clone();
    let gate: AdmissionGate = Arc::new(move |peer| lock(&gate_set).contains(peer));
    let server = QuicTransport::bind_with_admission_gate(
        loopback(),
        TransportConfig::default(),
        Arc::new(GateHandler {
            calls: calls.clone(),
            admitted: admitted.clone(),
        }),
        Some(gate),
    )
    .unwrap();
    let client = node(TransportConfig::default());
    let peer = client
        .connect(server.local_addr().unwrap(), None)
        .await
        .unwrap();

    // Small disallowed message tag (Ack = 21) is rejected before handler invocation.
    let err = client
        .request(&peer, &Message::Ack(Ack))
        .await
        .expect_err("non-Ping/PeerRegister tag must be rejected pre-admission");
    assert!(
        matches!(err, TransportError::Io(_)),
        "unexpected error: {err}"
    );
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert!(!client.is_connected(&peer));

    // Reconnect: Ping (tag 4) and PeerRegister (tag 1) succeed pre-admission, flipping the gate.
    client
        .connect(server.local_addr().unwrap(), None)
        .await
        .unwrap();
    let pong = client
        .request(&peer, &Message::Ping(Ping { nonce: 11 }))
        .await
        .unwrap();
    assert_eq!(pong, Message::Pong(Pong { nonce: 11 }));

    let reg = Message::PeerRegister(PeerRegister {
        admission: None,
        capability: PeerCapability {
            peer_id: client.local_peer_id().clone(),
            available_ram_mb: 1024,
            available_vram_mb: 0,
            compute_score: 1.0,
            rtt_bucket_ms: 0,
            layer_range: LayerRange { start: 0, end: 8 },
            quantization_capable: true,
            uptime_pct: 100.0,
            execution_mode: ExecutionMode::TensorSlice,
            listen_addr: String::new(),
            vocab_fingerprint: 0,
            answers_subqueries: false,
            token_input: false,
            total_layers: Some(8),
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
    });
    assert_eq!(
        client.request(&peer, &reg).await.unwrap(),
        Message::Ack(Ack)
    );

    // Now admitted: Ack (tag 21) succeeds.
    assert_eq!(
        client.request(&peer, &Message::Ack(Ack)).await.unwrap(),
        Message::Ack(Ack)
    );
    assert_eq!(calls.load(Ordering::SeqCst), 3);

    client.shutdown().await;
    server.shutdown().await;
}

#[tokio::test]
async fn identity_file_and_identity_dir_create_restricted_secret_files() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "harmony-tls-secret-perms-{}-{nanos}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);

    let id_file = dir.join("single").join("identity.key");
    let peer_id = crate::load_or_create_identity_file(&id_file).expect("create identity.key");
    assert_eq!(peer_id.len(), 64);
    assert!(id_file.is_file());
    assert!(!id_file.with_file_name("identity.key.part").exists());
    crate::secret_fs::tests::assert_restricted_file_permissions(&id_file);

    let id_dir = dir.join("dir_store");
    let transport = QuicTransport::bind(
        loopback(),
        TransportConfig {
            identity_dir: Some(id_dir.clone()),
            ..TransportConfig::default()
        },
        Arc::new(Echo),
    )
    .expect("bind with identity_dir");
    let key_der = id_dir.join("node-identity.key.der");
    assert!(key_der.is_file());
    assert!(!id_dir.join("node-identity.key.der.part").exists());
    crate::secret_fs::tests::assert_restricted_file_permissions(&key_der);

    transport.shutdown().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_aswt_wire_telemetry_counters() {
    use protocol::{
        ForwardRequest, ForwardResponse, LayerRange, SequenceOffset, SessionId, TensorPayload,
    };

    struct ForwardEcho;

    #[async_trait]
    impl RequestHandler for ForwardEcho {
        async fn handle(&self, _from: &PeerId, request: Message) -> Message {
            match request {
                Message::ForwardRequest(r) => Message::ForwardResponse(ForwardResponse {
                    session_id: r.session_id,
                    sequence_offset: r.sequence_offset,
                    layer_range: r.layer_range,
                    activations: r.activations,
                    compute_micros: 1,
                    verification: None,
                    early_exit: None,
                    stage_kv_stored_bytes: 0,
                    stage_kv_fp16_bytes: 0,
                    stage_telemetry: Vec::new(),
                    moe_telemetry: None,
                    terminal_logprobs: Vec::new(),
                }),
                _ => Message::Ack(Ack),
            }
        }
    }

    let server = QuicTransport::bind(
        loopback(),
        TransportConfig::default(),
        Arc::new(ForwardEcho),
    )
    .unwrap();
    let client = QuicTransport::bind(
        loopback(),
        TransportConfig::default(),
        Arc::new(ForwardEcho),
    )
    .unwrap();
    let peer = client
        .connect(server.local_addr().unwrap(), None)
        .await
        .unwrap();

    let values: Vec<f32> = (0..512).map(|i| (i as f32 - 256.0) * 0.01).collect();
    let fp16_payload = TensorPayload::from_f16(vec![1, 2, 256], &values);
    let int8_payload = TensorPayload::from_int8_per_token(vec![1, 2, 256], &values).unwrap();

    let mk_req = |activations, wire_dtype| {
        Message::ForwardRequest(ForwardRequest {
            session_id: SessionId(7),
            sequence_offset: SequenceOffset(0),
            layer_range: LayerRange { start: 0, end: 4 },
            activations,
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
            wire_dtype: Some(wire_dtype),
            terminal_sample: None,
        })
    };

    let _ = client
        .request(
            &peer,
            &mk_req(fp16_payload.clone(), protocol::WireDType::F16),
        )
        .await
        .unwrap();
    let _ = client
        .request(
            &peer,
            &mk_req(int8_payload.clone(), protocol::WireDType::Int8PerToken),
        )
        .await
        .unwrap();

    let snap = client.wire_telemetry();
    assert_eq!(snap.frames_fp16, 1);
    assert_eq!(snap.frames_int8, 1);
    let expected_raw = (512 * 2) * 2; // 2 frames, 512 elements each, FP16 baseline (2 bytes/elem)
    assert_eq!(snap.bytes_sent_raw, expected_raw as u64);
    assert_eq!(
        snap.bytes_sent_wire,
        (fp16_payload.data.len() + int8_payload.data.len()) as u64
    );

    let server_snap = server.wire_telemetry();
    assert_eq!(server_snap.frames_fp16, 1);
    assert_eq!(server_snap.frames_int8, 1);

    client.shutdown().await;
    server.shutdown().await;
}

#[derive(Default)]
struct TransportAuditVisitor {
    event: Option<String>,
    reason: Option<String>,
    error: Option<String>,
}

impl tracing::field::Visit for TransportAuditVisitor {
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        match field.name() {
            "event" => self.event = Some(value.to_string()),
            "reason" => self.reason = Some(value.to_string()),
            "error" => self.error = Some(value.to_string()),
            _ => {}
        }
    }

    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        let rendered = format!("{value:?}").trim_matches('"').to_string();
        match field.name() {
            "event" => self.event = Some(rendered),
            "reason" => self.reason = Some(rendered),
            "error" => self.error = Some(rendered),
            _ => {}
        }
    }
}

type TransportAuditEvents = Arc<Mutex<Vec<(String, Option<String>, Option<String>)>>>;

#[derive(Clone, Default)]
struct TransportAuditCapture {
    events: TransportAuditEvents,
}

impl tracing::Subscriber for TransportAuditCapture {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.target() == "harmony::security_audit"
    }
    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        if event.metadata().target() != "harmony::security_audit" {
            return;
        }
        let mut visitor = TransportAuditVisitor::default();
        event.record(&mut visitor);
        if let Some(ev) = visitor.event {
            lock(&self.events).push((ev, visitor.reason, visitor.error));
        }
    }
    fn enter(&self, _span: &tracing::span::Id) {}
    fn exit(&self, _span: &tracing::span::Id) {}
}

#[tokio::test]
async fn pre_admission_rejected_frame_logs_underlying_transport_error() {
    let capture = TransportAuditCapture::default();
    let _guard = tracing::subscriber::set_default(capture.clone());

    let gate: AdmissionGate = Arc::new(|_| false);
    let server = QuicTransport::bind_with_admission_and_acl(
        loopback(),
        TransportConfig::default(),
        Arc::new(Echo),
        Some(gate),
        None,
    )
    .unwrap();
    let client = node(TransportConfig::default());
    let peer = client
        .connect(server.local_addr().unwrap(), None)
        .await
        .unwrap();

    let err = client
        .request(&peer, &Message::Ack(Ack))
        .await
        .expect_err("disallowed pre-admission frame must be rejected");
    assert!(
        matches!(err, TransportError::Io(_)),
        "unexpected err: {err}"
    );

    tokio::time::sleep(Duration::from_millis(50)).await;
    let recorded = lock(&capture.events).clone();
    assert!(
        recorded.iter().any(|(ev, reason, err)| {
            ev == "peer_admission_denied"
                && reason.as_deref() == Some("pre-admission frame rejected")
                && err.as_deref().is_some_and(|e| {
                    e.contains("message type tag 21 rejected before cluster admission")
                })
        }),
        "expected peer_admission_denied with underlying transport error, got: {recorded:?}"
    );

    client.shutdown().await;
    server.shutdown().await;
}

#[tokio::test]
async fn superseded_unadmitted_connection_with_idle_ping_stream_does_not_emit_admission_denied() {
    let capture = TransportAuditCapture::default();
    let _guard = tracing::subscriber::set_default(capture.clone());

    let gate: AdmissionGate = Arc::new(|_| false);
    let server = QuicTransport::bind_with_admission_and_acl(
        loopback(),
        TransportConfig::default(),
        Arc::new(Echo),
        Some(gate),
        None,
    )
    .unwrap();
    let server_addr = server.local_addr().unwrap();

    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let id_dir = std::env::temp_dir().join(format!(
        "harmony-transport-superseded-{}-{stamp}",
        std::process::id()
    ));
    let client_cfg = TransportConfig {
        identity_dir: Some(id_dir.clone()),
        ..TransportConfig::default()
    };

    let client1 = node(client_cfg.clone());
    let peer1 = client1.connect(server_addr, None).await.unwrap();
    let pong = client1
        .request(&peer1, &Message::Ping(Ping { nonce: 1 }))
        .await
        .unwrap();
    assert_eq!(pong, Message::Pong(Pong { nonce: 1 }));

    let client2 = node(client_cfg);
    let peer2 = client2.connect(server_addr, None).await.unwrap();
    let pong2 = client2
        .request(&peer2, &Message::Ping(Ping { nonce: 2 }))
        .await
        .unwrap();
    assert_eq!(pong2, Message::Pong(Pong { nonce: 2 }));

    tokio::time::sleep(Duration::from_millis(100)).await;
    let denied: Vec<_> = lock(&capture.events)
        .iter()
        .filter(|(ev, _, _)| ev == "peer_admission_denied")
        .cloned()
        .collect();
    assert!(
        denied.is_empty(),
        "superseding an unadmitted connection with an idle ping stream must not emit peer_admission_denied: {denied:?}"
    );

    client1.shutdown().await;
    client2.shutdown().await;
    server.shutdown().await;
    let _ = std::fs::remove_dir_all(id_dir);
}

#[tokio::test]
async fn test_validate_mtu_upper_bound_zero_disables() {
    assert_eq!(validate_mtu_discovery_upper_bound(0), Ok(0));

    let cfg = TransportConfig {
        mtu_discovery_upper_bound: 0,
        ..TransportConfig::default()
    };
    let server = node(cfg.clone());
    let client = node(cfg);
    let peer = client
        .connect(server.local_addr().unwrap(), None)
        .await
        .unwrap();
    let reply = client
        .request(&peer, &Message::Ping(Ping { nonce: 42 }))
        .await
        .unwrap();
    assert_eq!(reply, Message::Pong(Pong { nonce: 42 }));

    client.shutdown().await;
    server.shutdown().await;
}

#[tokio::test]
async fn test_validate_mtu_upper_bound_rejects_below_1200() {
    for invalid in [1u16, 576, 1199] {
        let err = validate_mtu_discovery_upper_bound(invalid)
            .expect_err("sub-1200 non-zero MTU upper bound must be rejected");
        assert!(
            err.contains("1200") && err.contains("0"),
            "error should mention 0 and 1200: {err}"
        );
    }

    let err = QuicTransport::bind(
        loopback(),
        TransportConfig {
            mtu_discovery_upper_bound: 1199,
            ..TransportConfig::default()
        },
        Arc::new(Echo),
    )
    .err()
    .expect("QuicTransport::bind must reject mtu_discovery_upper_bound < 1200");
    assert!(
        matches!(err, TransportError::Bind(_)),
        "expected TransportError::Bind, got {err:?}"
    );
}

#[tokio::test]
async fn test_validate_mtu_upper_bound_accepts_1452_and_9000() {
    assert_eq!(MIN_QUIC_MTU_UPPER_BOUND, 1200);
    assert_eq!(DEFAULT_MTU_DISCOVERY_UPPER_BOUND, 1452);

    for valid in [1200u16, 1452, 9000, 65527] {
        assert_eq!(validate_mtu_discovery_upper_bound(valid), Ok(valid));
    }

    for bound in [1452u16, 9000] {
        let cfg = TransportConfig {
            mtu_discovery_upper_bound: bound,
            ..TransportConfig::default()
        };
        let server = node(cfg.clone());
        let client = node(cfg);
        let peer = client
            .connect(server.local_addr().unwrap(), None)
            .await
            .unwrap();
        let reply = client
            .request(
                &peer,
                &Message::Ping(Ping {
                    nonce: u64::from(bound),
                }),
            )
            .await
            .unwrap();
        assert_eq!(
            reply,
            Message::Pong(Pong {
                nonce: u64::from(bound)
            })
        );

        client.shutdown().await;
        server.shutdown().await;
    }
}

#[test]
fn test_validate_mtu_upper_bound_rejects_above_max_udp_payload() {
    for invalid in [65528u16, u16::MAX] {
        let err = validate_mtu_discovery_upper_bound(invalid)
            .expect_err("MTU upper bound > 65527 must be rejected");
        assert!(err.contains("65527"), "unexpected error: {err}");
    }

    let err = QuicTransport::bind(
        loopback(),
        TransportConfig {
            mtu_discovery_upper_bound: 65528,
            ..TransportConfig::default()
        },
        Arc::new(Echo),
    )
    .err()
    .expect("QuicTransport::bind must reject mtu_discovery_upper_bound > 65527");
    assert!(
        matches!(err, TransportError::Bind(_)),
        "expected TransportError::Bind, got {err:?}"
    );
}

#[tokio::test]
async fn wifi_impairment_10pct_loss_25ms_jitter_1280_mtu_preserves_control_and_activations() {
    use protocol::{
        ForwardRequest, ForwardResponse, LayerRange, SequenceOffset, SessionId, TensorPayload,
    };

    struct MixedHandler;

    #[async_trait]
    impl RequestHandler for MixedHandler {
        async fn handle(&self, _from: &PeerId, request: Message) -> Message {
            match request {
                Message::Ping(p) => Message::Pong(Pong { nonce: p.nonce }),
                Message::ForwardRequest(req) => Message::ForwardResponse(ForwardResponse {
                    session_id: req.session_id,
                    sequence_offset: req.sequence_offset,
                    layer_range: req.layer_range,
                    activations: req.activations,
                    compute_micros: 5,
                    verification: None,
                    early_exit: None,
                    stage_kv_stored_bytes: 0,
                    stage_kv_fp16_bytes: 0,
                    stage_telemetry: Vec::new(),
                    moe_telemetry: None,
                    terminal_logprobs: Vec::new(),
                }),
                other => other,
            }
        }
    }

    let server_cfg = TransportConfig {
        mtu_discovery_upper_bound: MtuProfile::VpnOverlay.mtu_upper_bound(),
        simulated_rtt_ms: 25,
        simulated_jitter_ms: 25,
        ..TransportConfig::default()
    };
    let client_cfg = server_cfg.clone();

    let server = QuicTransport::bind(loopback(), server_cfg, Arc::new(MixedHandler)).unwrap();
    let client = QuicTransport::bind(loopback(), client_cfg, Arc::new(Echo)).unwrap();
    let peer = client
        .connect(server.local_addr().unwrap(), None)
        .await
        .unwrap();

    // Inject 10% packet loss and 1280-byte overlay MTU cap on the client socket.
    client.set_fault_injection(10, 1280);

    // Run concurrent Activation bursts and Control pings; neither must panic or drop the session.
    let big_payload = TensorPayload::from_f16(vec![1, 16, 128], &vec![0.5_f32; 16 * 128]);
    let act_req = Message::ForwardRequest(ForwardRequest {
        session_id: SessionId(7),
        sequence_offset: SequenceOffset(0),
        layer_range: LayerRange { start: 0, end: 8 },
        activations: big_payload,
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
        prompt_token_len: 16,
        wire_dtype: Some(protocol::WireDType::F16),
        terminal_sample: None,
    });

    let act_resp = client.request(&peer, &act_req).await.unwrap();
    assert!(matches!(act_resp, Message::ForwardResponse(_)));

    for nonce in 0..5u64 {
        let pong = client
            .request(&peer, &Message::Ping(Ping { nonce }))
            .await
            .unwrap();
        assert_eq!(pong, Message::Pong(Pong { nonce }));
    }
    assert!(client.is_connected(&peer));

    client.shutdown().await;
    server.shutdown().await;
}

#[tokio::test]
async fn quic_transport_peer_link_stats_samples_live_connection() {
    let server = node(TransportConfig::default());
    let client = node(TransportConfig::default());
    let peer = client
        .connect(server.local_addr().unwrap(), None)
        .await
        .unwrap();

    for nonce in 0..3u64 {
        let _ = client
            .request(&peer, &Message::Ping(Ping { nonce }))
            .await
            .unwrap();
    }
    client.refresh_peer_link_stats();

    let stats = client.peer_link_stats();
    let snap = stats.get(&peer).expect("peer path snapshot present");
    assert!(snap.sent_packets > 0);
    assert!(snap.current_mtu >= MIN_QUIC_MTU_UPPER_BOUND);
    assert!(snap.rtt_ms >= 0.0 && snap.rtt_ms.is_finite());
    assert!(snap.estimated_bw_mbps > 0.0 && snap.estimated_bw_mbps.is_finite());
    assert_eq!(client.peer_link_stat(&peer), Some(*snap));

    client.shutdown().await;
    server.shutdown().await;
}

#[tokio::test]
async fn cve_2026_142232_transport_enforces_allowlist_and_bounded_stream_windows() {
    let cfg = TransportConfig::default();
    assert_eq!(cfg.max_concurrent_streams, 256);
    assert_eq!(cfg.stream_receive_window_bytes, 8 * 1024 * 1024);
    assert_eq!(cfg.connection_receive_window_bytes, 32 * 1024 * 1024);

    // Allowlist-gated server must reject non-allowlisted peers at TLS handshake
    // before any QUIC stream or frame is ever processed.
    let allowlist = Arc::new(std::sync::RwLock::new(Some(
        std::collections::HashSet::new(),
    )));
    let acl = PeerTlsAcl {
        allowed_peers: allowlist.clone(),
        revoked_peers: Arc::new(std::sync::RwLock::new(std::collections::HashSet::new())),
    };
    let server = QuicTransport::bind_with_admission_and_acl(
        loopback(),
        cfg.clone(),
        Arc::new(Echo),
        None,
        Some(acl),
    )
    .unwrap();
    let client = node(cfg);
    if let Ok(peer) = client.connect(server.local_addr().unwrap(), None).await {
        let ping_err = client
            .request(&peer, &Message::Ping(Ping { nonce: 1 }))
            .await
            .expect_err("non-allowlisted peer must be rejected before processing any stream");
        assert!(
            matches!(
                ping_err,
                TransportError::Io(_)
                    | TransportError::Connect(_)
                    | TransportError::NoConnection(_)
            ),
            "expected connection/stream rejection, got {ping_err:?}"
        );
    }

    // Adding the client to the allowlist permits ordered bidirectional stream RPCs.
    allowlist
        .write()
        .unwrap()
        .as_mut()
        .unwrap()
        .insert(client.local_peer_id().clone());
    let peer = client
        .connect(server.local_addr().unwrap(), None)
        .await
        .unwrap();
    let reply = client
        .request(&peer, &Message::Ping(Ping { nonce: 99 }))
        .await
        .unwrap();
    assert_eq!(reply, Message::Pong(Pong { nonce: 99 }));

    client.shutdown().await;
    server.shutdown().await;
}
