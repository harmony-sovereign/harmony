use super::{StageChainTransport, StageForwardParams};
use async_trait::async_trait;
use control_plane::{
    AdmissionConfig, ControlPlaneNetwork, LayerPlan, NetworkConfig, RequestHandler, TransportConfig,
};
use protocol::{
    DataType, LayerRange, Message, NodeRole, PeerCapability, PipelineHop, RpcErrorCode,
    SequenceOffset, SessionId, TensorPayload, ACTIVATION_WIRE_VERSION,
};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

struct EchoForwardHandler {
    local_range: LayerRange,
}

#[async_trait]
impl RequestHandler for EchoForwardHandler {
    async fn handle(&self, _from: &protocol::PeerId, request: Message) -> Message {
        match request {
            Message::ForwardRequest(req) => Message::ForwardResponse(protocol::ForwardResponse {
                session_id: req.session_id,
                sequence_offset: req.sequence_offset,
                layer_range: self.local_range,
                activations: req.activations,
                compute_micros: 10,
                verification: None,
                early_exit: None,
                stage_kv_stored_bytes: 0,
                stage_kv_fp16_bytes: 0,
                stage_telemetry: Vec::new(),
                moe_telemetry: None,
                terminal_logprobs: Vec::new(),
            }),
            other => Message::sanitized_error(
                RpcErrorCode::Unsupported,
                format!("unexpected {:?}", other.message_type()),
            ),
        }
    }
}

fn cap(peer_id: &str, listen_addr: String, start: u16, end: u16) -> PeerCapability {
    PeerCapability {
        peer_id: peer_id.to_string(),
        available_ram_mb: 8192,
        available_vram_mb: 4096,
        compute_score: 10.0,
        rtt_bucket_ms: 1,
        layer_range: LayerRange { start, end },
        quantization_capable: true,
        uptime_pct: 100.0,
        execution_mode: protocol::ExecutionMode::TensorSlice,
        listen_addr,
        vocab_fingerprint: 1,
        answers_subqueries: false,
        token_input: start == 0,
        total_layers: Some(16),
        advertised_models: vec!["test".into()],
        specialization: protocol::ComputeSpecialization::default(),
        advertised_adapters: Vec::new(),
        activation_wire_version: ACTIVATION_WIRE_VERSION,
        build_sha: None,
        compiled_backends: Vec::new(),
    }
}

fn net_cfg(secret: Option<&str>) -> NetworkConfig {
    NetworkConfig {
        listen_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
        transport: TransportConfig {
            connect_timeout: Duration::from_secs(2),
            request_timeout: Duration::from_secs(2),
            ..TransportConfig::default()
        },
        plan: LayerPlan {
            total_layers: 16,
            layer_mem_mb: 256,
            max_slice_layers: 8,
            vocab_fingerprint: 1,
        },
        role: NodeRole::ComputeWorker,
        admission: secret.map(AdmissionConfig::from_secret),
        ..NetworkConfig::default()
    }
}

#[tokio::test]
async fn stage_chain_transport_validates_inputs_and_admits_on_demand_without_gossip() {
    let secret = "m3-stage-chain-secret";
    let stage0 = ControlPlaneNetwork::start(
        net_cfg(Some(secret)),
        Arc::new(EchoForwardHandler {
            local_range: LayerRange { start: 0, end: 8 },
        }),
    )
    .await
    .unwrap();
    let stage0_addr = stage0.local_addr().unwrap().to_string();
    stage0.set_local_capability(cap(stage0.local_peer_id(), stage0_addr, 0, 8));

    let stage1 = ControlPlaneNetwork::start(
        net_cfg(Some(secret)),
        Arc::new(EchoForwardHandler {
            local_range: LayerRange { start: 8, end: 16 },
        }),
    )
    .await
    .unwrap();
    let stage1_addr = stage1.local_addr().unwrap().to_string();
    stage1.set_local_capability(cap(stage1.local_peer_id(), stage1_addr.clone(), 8, 16));

    // Notice: stage0 and stage1 have NOT gossiped or connected to each other yet!
    assert!(!stage0.transport().is_connected(stage1.local_peer_id()));

    let base_params = || StageForwardParams {
        session_id: SessionId(7),
        sequence_offset: SequenceOffset(0),
        mine: LayerRange { start: 0, end: 8 },
        activations: TensorPayload::new(vec![1, 1, 2], DataType::Fp32, vec![0u8; 8]),
        hops: vec![PipelineHop {
            peer_id: stage1.local_peer_id().clone(),
            listen_addr: stage1_addr.clone(),
            layer_range: LayerRange { start: 8, end: 16 },
        }],
        verify_draft_tokens: None,
        discard_output: false,
        repetition_penalty: 1.0,
        penalty_tokens: Vec::new(),
        draft_id: None,
        draft_probs: Vec::new(),
        adapter_id: None,
        early_exit_threshold: 1.0,
        grammar: None,
        prompt_token_len: 1,
        wire_dtype: None,
        terminal_sample: None,
    };

    // Guard checks: no network, empty hops, non-contiguous range, self-loop.
    let no_net = StageChainTransport::forward_next_hop(None, base_params()).await;
    assert!(matches!(
        no_net,
        Message::Error(e) if e.code == RpcErrorCode::RouteFailed
    ));

    let mut empty_hops = base_params();
    empty_hops.hops.clear();
    assert!(matches!(
        StageChainTransport::forward_next_hop(Some(&stage0), empty_hops).await,
        Message::Error(e) if e.code == RpcErrorCode::BadRequest
    ));

    let mut bad_range = base_params();
    bad_range.hops[0].layer_range = LayerRange { start: 9, end: 16 };
    assert!(matches!(
        StageChainTransport::forward_next_hop(Some(&stage0), bad_range).await,
        Message::Error(e) if e.code == RpcErrorCode::BadRequest
    ));

    let mut self_loop = base_params();
    self_loop.hops[0].peer_id = stage0.local_peer_id().clone();
    assert!(matches!(
        StageChainTransport::forward_next_hop(Some(&stage0), self_loop).await,
        Message::Error(e) if e.code == RpcErrorCode::BadRequest
    ));

    // Happy path: on-demand TLS + BLAKE3 PeerRegister admission + direct ForwardRequest!
    let reply = StageChainTransport::forward_next_hop(Some(&stage0), base_params()).await;
    assert!(
        matches!(reply, Message::ForwardResponse(ref r) if r.layer_range == LayerRange { start: 8, end: 16 }),
        "expected ForwardResponse from stage1, got {reply:?}"
    );
    assert!(stage0.transport().is_connected(stage1.local_peer_id()));
    assert!(!stage0.transport().has_departed(stage1.local_peer_id()));

    stage0.shutdown().await;
    stage1.shutdown().await;
}

struct ChainingEchoHandler {
    local_range: LayerRange,
    net: Arc<std::sync::OnceLock<Arc<ControlPlaneNetwork>>>,
}

#[async_trait]
impl RequestHandler for ChainingEchoHandler {
    async fn handle(&self, _from: &protocol::PeerId, request: Message) -> Message {
        match request {
            Message::ForwardRequest(req) => {
                if req.remaining_hops.is_empty() {
                    return Message::ForwardResponse(protocol::ForwardResponse {
                        session_id: req.session_id,
                        sequence_offset: req.sequence_offset,
                        layer_range: self.local_range,
                        activations: req.activations,
                        compute_micros: 5,
                        verification: None,
                        early_exit: None,
                        stage_kv_stored_bytes: 0,
                        stage_kv_fp16_bytes: 0,
                        stage_telemetry: vec![protocol::StageHopTelemetry {
                            peer_id: self
                                .net
                                .get()
                                .map(|n| n.local_peer_id().clone())
                                .unwrap_or_default(),
                            layer_range: self.local_range,
                            compute_micros: 5,
                            downstream_network_micros: 0,
                            outbound_wire_dtype: None,
                            outbound_wire_bytes: 0,
                            retransmits: 0,
                            loss_rate: 0.0,
                            effective_mtu: 0,
                            offload_h2d_ms: 0.0,
                            ram_offloaded_layers: 0,
                        }],
                        moe_telemetry: None,
                        terminal_logprobs: Vec::new(),
                    });
                }
                let mut reply = StageChainTransport::forward_next_hop(
                    self.net.get(),
                    StageForwardParams {
                        session_id: req.session_id,
                        sequence_offset: req.sequence_offset,
                        mine: self.local_range,
                        activations: req.activations,
                        hops: req.remaining_hops,
                        verify_draft_tokens: req.verify_draft_tokens,
                        discard_output: req.discard_output,
                        repetition_penalty: req.repetition_penalty,
                        penalty_tokens: req.penalty_tokens,
                        draft_id: req.draft_id,
                        draft_probs: req.draft_probs,
                        adapter_id: req.adapter_id,
                        early_exit_threshold: req.early_exit_threshold,
                        grammar: req.grammar,
                        prompt_token_len: req.prompt_token_len,
                        wire_dtype: req.wire_dtype,
                        terminal_sample: req.terminal_sample,
                    },
                )
                .await;
                if let Message::ForwardResponse(ref mut resp) = reply {
                    let mut merged = vec![protocol::StageHopTelemetry {
                        peer_id: self
                            .net
                            .get()
                            .map(|n| n.local_peer_id().clone())
                            .unwrap_or_default(),
                        layer_range: self.local_range,
                        compute_micros: 5,
                        downstream_network_micros: 1,
                        outbound_wire_dtype: None,
                        outbound_wire_bytes: 0,
                        retransmits: 0,
                        loss_rate: 0.0,
                        effective_mtu: 0,
                        offload_h2d_ms: 0.0,
                        ram_offloaded_layers: 0,
                    }];
                    merged.append(&mut resp.stage_telemetry);
                    resp.stage_telemetry = merged;
                }
                reply
            }
            other => Message::sanitized_error(
                RpcErrorCode::Unsupported,
                format!("unexpected {:?}", other.message_type()),
            ),
        }
    }
}

#[tokio::test]
async fn stage_chain_transport_n_stage_chains_3_4_10_complete_with_zero_gossip() {
    let secret = "m3-n-stage-secret";
    for n in [3usize, 4, 10] {
        let mut stages = Vec::with_capacity(n);
        let mut addrs = Vec::with_capacity(n);
        for i in 0..n {
            let start = (i * 2) as u16;
            let end = start + 2;
            let net_cell = Arc::new(std::sync::OnceLock::new());
            let handler = Arc::new(ChainingEchoHandler {
                local_range: LayerRange { start, end },
                net: net_cell.clone(),
            });
            let mut cfg = net_cfg(Some(secret));
            cfg.plan.total_layers = (n * 2) as u16;
            let net = ControlPlaneNetwork::start(cfg, handler).await.unwrap();
            let addr = net.local_addr().unwrap().to_string();
            let mut c = cap(net.local_peer_id(), addr.clone(), start, end);
            c.total_layers = Some((n * 2) as u16);
            net.set_local_capability(c);
            let _ = net_cell.set(net.clone());
            stages.push(net);
            addrs.push(addr);
        }

        let hops: Vec<PipelineHop> = (1..n)
            .map(|i| PipelineHop {
                peer_id: stages[i].local_peer_id().clone(),
                listen_addr: addrs[i].clone(),
                layer_range: LayerRange {
                    start: (i * 2) as u16,
                    end: ((i + 1) * 2) as u16,
                },
            })
            .collect();

        let reply = StageChainTransport::forward_next_hop(
            Some(&stages[0]),
            StageForwardParams {
                session_id: SessionId(n as u64),
                sequence_offset: SequenceOffset(0),
                mine: LayerRange { start: 0, end: 2 },
                activations: TensorPayload::new(vec![1, 1, 2], DataType::Fp32, vec![0u8; 8]),
                hops,
                verify_draft_tokens: None,
                discard_output: false,
                repetition_penalty: 1.0,
                penalty_tokens: Vec::new(),
                draft_id: None,
                draft_probs: Vec::new(),
                adapter_id: None,
                early_exit_threshold: 1.0,
                grammar: None,
                prompt_token_len: 1,
                wire_dtype: None,
                terminal_sample: None,
            },
        )
        .await;

        match reply {
            Message::ForwardResponse(resp) => {
                assert_eq!(
                    resp.stage_telemetry.len(),
                    n - 1,
                    "N={n} chain must report N-1 downstream stage hops"
                );
                assert_eq!(
                    resp.layer_range,
                    LayerRange {
                        start: ((n - 1) * 2) as u16,
                        end: (n * 2) as u16,
                    }
                );
            }
            other => panic!("N={n} chain failed: {other:?}"),
        }

        for s in stages {
            s.shutdown().await;
        }
    }
}

#[tokio::test]
async fn stage_chain_transport_unreachable_hop_returns_route_failed_without_poisoning_departed() {
    let stage0 = ControlPlaneNetwork::start(
        net_cfg(Some("m3-unreachable")),
        Arc::new(EchoForwardHandler {
            local_range: LayerRange { start: 0, end: 8 },
        }),
    )
    .await
    .unwrap();
    let stage0_addr = stage0.local_addr().unwrap().to_string();
    stage0.set_local_capability(cap(stage0.local_peer_id(), stage0_addr, 0, 8));

    let dead_stage = ControlPlaneNetwork::start(
        net_cfg(Some("m3-unreachable")),
        Arc::new(EchoForwardHandler {
            local_range: LayerRange { start: 8, end: 16 },
        }),
    )
    .await
    .unwrap();
    let dead_id = dead_stage.local_peer_id().clone();
    let dead_addr = dead_stage.local_addr().unwrap().to_string();
    dead_stage.shutdown().await;

    let reply = StageChainTransport::forward_next_hop(
        Some(&stage0),
        StageForwardParams {
            session_id: SessionId(99),
            sequence_offset: SequenceOffset(0),
            mine: LayerRange { start: 0, end: 8 },
            activations: TensorPayload::new(vec![1, 1, 2], DataType::Fp32, vec![0u8; 8]),
            hops: vec![PipelineHop {
                peer_id: dead_id.clone(),
                listen_addr: dead_addr,
                layer_range: LayerRange { start: 8, end: 16 },
            }],
            verify_draft_tokens: None,
            discard_output: false,
            repetition_penalty: 1.0,
            penalty_tokens: Vec::new(),
            draft_id: None,
            draft_probs: Vec::new(),
            adapter_id: None,
            early_exit_threshold: 1.0,
            grammar: None,
            prompt_token_len: 1,
            wire_dtype: None,
            terminal_sample: None,
        },
    )
    .await;

    assert!(matches!(
        reply,
        Message::Error(ref e) if e.code == RpcErrorCode::RouteFailed
    ));
    assert!(!stage0.transport().has_departed(&dead_id));

    stage0.shutdown().await;
}

struct AckReplyHandler;

#[async_trait]
impl RequestHandler for AckReplyHandler {
    async fn handle(&self, _from: &protocol::PeerId, _request: Message) -> Message {
        Message::Ack(protocol::Ack)
    }
}

struct RemoteErrorReplyHandler;

#[async_trait]
impl RequestHandler for RemoteErrorReplyHandler {
    async fn handle(&self, _from: &protocol::PeerId, _request: Message) -> Message {
        Message::sanitized_error(RpcErrorCode::BadRequest, "downstream bad activation")
    }
}

#[tokio::test]
async fn stage_chain_transport_handles_unexpected_reply_and_remote_error() {
    let secret = "m3-edge-cases";
    let stage0 = ControlPlaneNetwork::start(
        net_cfg(Some(secret)),
        Arc::new(EchoForwardHandler {
            local_range: LayerRange { start: 0, end: 8 },
        }),
    )
    .await
    .unwrap();
    let s0_addr = stage0.local_addr().unwrap().to_string();
    stage0.set_local_capability(cap(stage0.local_peer_id(), s0_addr, 0, 8));

    let ack_peer = ControlPlaneNetwork::start(net_cfg(Some(secret)), Arc::new(AckReplyHandler))
        .await
        .unwrap();
    let ack_addr = ack_peer.local_addr().unwrap().to_string();
    ack_peer.set_local_capability(cap(ack_peer.local_peer_id(), ack_addr.clone(), 8, 16));

    let mk_params = |peer_id: String, listen_addr: String| StageForwardParams {
        session_id: SessionId(55),
        sequence_offset: SequenceOffset(0),
        mine: LayerRange { start: 0, end: 8 },
        activations: TensorPayload::new(vec![1, 1, 2], DataType::Fp32, vec![0u8; 8]),
        hops: vec![PipelineHop {
            peer_id,
            listen_addr,
            layer_range: LayerRange { start: 8, end: 16 },
        }],
        verify_draft_tokens: None,
        discard_output: false,
        repetition_penalty: 1.0,
        penalty_tokens: Vec::new(),
        draft_id: None,
        draft_probs: Vec::new(),
        adapter_id: None,
        early_exit_threshold: 1.0,
        grammar: None,
        prompt_token_len: 1,
        wire_dtype: None,
        terminal_sample: None,
    };

    let ack_reply = StageChainTransport::forward_next_hop(
        Some(&stage0),
        mk_params(ack_peer.local_peer_id().clone(), ack_addr),
    )
    .await;
    assert!(matches!(
        ack_reply,
        Message::Error(ref e) if e.code == RpcErrorCode::RouteFailed
    ));

    let err_peer =
        ControlPlaneNetwork::start(net_cfg(Some(secret)), Arc::new(RemoteErrorReplyHandler))
            .await
            .unwrap();
    let err_addr = err_peer.local_addr().unwrap().to_string();
    err_peer.set_local_capability(cap(err_peer.local_peer_id(), err_addr.clone(), 8, 16));

    let remote_err_reply = StageChainTransport::forward_next_hop(
        Some(&stage0),
        mk_params(err_peer.local_peer_id().clone(), err_addr),
    )
    .await;
    assert!(matches!(
        remote_err_reply,
        Message::Error(ref e) if e.code == RpcErrorCode::BadRequest && e.message.contains("via ")
    ));

    ack_peer.shutdown().await;
    err_peer.shutdown().await;
    stage0.shutdown().await;
}

#[tokio::test]
async fn stage_chain_transport_retries_transient_timeout_and_fails_cleanly() {
    let secret = "m3-transient";
    let mut cfg0 = net_cfg(Some(secret));
    cfg0.transport.request_timeout = Duration::from_millis(120);
    let stage0 = ControlPlaneNetwork::start(
        cfg0,
        Arc::new(EchoForwardHandler {
            local_range: LayerRange { start: 0, end: 8 },
        }),
    )
    .await
    .unwrap();
    let s0_addr = stage0.local_addr().unwrap().to_string();
    stage0.set_local_capability(cap(stage0.local_peer_id(), s0_addr, 0, 8));

    let stage1 = ControlPlaneNetwork::start(
        net_cfg(Some(secret)),
        Arc::new(EchoForwardHandler {
            local_range: LayerRange { start: 8, end: 16 },
        }),
    )
    .await
    .unwrap();
    let s1_id = stage1.local_peer_id().clone();
    let s1_addr = stage1.local_addr().unwrap().to_string();
    stage1.set_local_capability(cap(&s1_id, s1_addr.clone(), 8, 16));

    // Admit stage1 first, then blackhole its socket to simulate transient packet loss/drop.
    stage0
        .ensure_authenticated_peer(&s1_id, &s1_addr)
        .await
        .unwrap();
    stage1.transport().simulate_crash();

    let reply = StageChainTransport::forward_next_hop(
        Some(&stage0),
        StageForwardParams {
            session_id: SessionId(77),
            sequence_offset: SequenceOffset(0),
            mine: LayerRange { start: 0, end: 8 },
            activations: TensorPayload::new(vec![1, 1, 2], DataType::Fp32, vec![0u8; 8]),
            hops: vec![PipelineHop {
                peer_id: s1_id,
                listen_addr: s1_addr,
                layer_range: LayerRange { start: 8, end: 16 },
            }],
            verify_draft_tokens: None,
            discard_output: false,
            repetition_penalty: 1.0,
            penalty_tokens: Vec::new(),
            draft_id: None,
            draft_probs: Vec::new(),
            adapter_id: None,
            early_exit_threshold: 1.0,
            grammar: None,
            prompt_token_len: 1,
            wire_dtype: None,
            terminal_sample: None,
        },
    )
    .await;

    assert!(matches!(
        reply,
        Message::Error(ref e) if e.code == RpcErrorCode::RouteFailed
    ));

    stage0.shutdown().await;
    stage1.shutdown().await;
}
