use super::*;
use crate::transport::{TransportConfig, TransportError};
use protocol::{
    CancelSessionRequest, DiscoCommitRequest, ForwardRequest, LayerRange, Message, PeerHeartbeat,
    Ping, ProtocolError, RpcErrorCode, SequenceOffset, SessionId, ShardChunkRequest,
    SpeculativeBatch, TensorPayload, VerifyBatchRequest,
};
use std::time::Duration;

#[test]
fn stream_class_priorities_and_message_mapping() {
    assert_eq!(StreamClass::Control.priority(), 100);
    assert_eq!(StreamClass::Activation.priority(), 10);
    assert_eq!(StreamClass::BulkTransfer.priority(), 0);

    let ping = Message::Ping(Ping { nonce: 1 });
    assert_eq!(StreamClass::for_message(&ping), StreamClass::Control);

    let cancel = Message::CancelSessionRequest(CancelSessionRequest {
        session_id: SessionId(1),
    });
    assert_eq!(StreamClass::for_message(&cancel), StreamClass::Control);

    let commit = Message::DiscoCommitRequest(DiscoCommitRequest {
        session_id: SessionId(1),
        draft_id: protocol::DraftId(1),
        committed_kv_len: 4,
    });
    assert_eq!(StreamClass::for_message(&commit), StreamClass::Control);

    let hb = Message::PeerHeartbeat(PeerHeartbeat {
        capability: protocol::PeerCapability {
            peer_id: "p1".into(),
            available_ram_mb: 1024,
            available_vram_mb: 1024,
            compute_score: 1.0,
            rtt_bucket_ms: 1,
            layer_range: LayerRange { start: 0, end: 1 },
            quantization_capable: true,
            uptime_pct: 100.0,
            execution_mode: protocol::ExecutionMode::TensorSlice,
            listen_addr: "127.0.0.1:4001".into(),
            vocab_fingerprint: 1,
            answers_subqueries: false,
            token_input: true,
            total_layers: Some(1),
            advertised_models: vec![],
            specialization: protocol::ComputeSpecialization::Balanced,
            advertised_adapters: vec![],
            activation_wire_version: 1,
            build_sha: None,
            compiled_backends: Vec::new(),
        },
        load: protocol::LoadMetrics {
            cpu_load_pct: 0.0,
            ram_used_mb: 0,
            active_sessions: 0,
            tokens_per_sec: 0.0,
            queue_depth: 0,
            rolling_tok_per_sec: 0.0,
            kv_compressed_bytes: 0,
            kv_fp16_equiv_bytes: 0,
            forward_steps_total: 0,
            tokens_processed_total: 0,
            kv_quant_mode: protocol::KvQuantMode::TurboQuant,
            kv_compression_ratio: 1.0,
            kv_saved_bytes: 0,
            ..protocol::LoadMetrics::default()
        },
        kv_prefix_bloom: vec![],
        kv_block_tokens: 16,
        hardware: None,
        link_rtt_ms: None,
    });
    assert_eq!(StreamClass::for_message(&hb), StreamClass::Control);

    let fwd = Message::ForwardRequest(ForwardRequest {
        session_id: SessionId(1),
        sequence_offset: SequenceOffset(0),
        layer_range: LayerRange { start: 0, end: 4 },
        activations: TensorPayload::from_f16(vec![1, 1, 2], &[1.0, 2.0]),
        remaining_hops: vec![],
        verify_draft_tokens: None,
        discard_output: false,
        repetition_penalty: 1.0,
        penalty_tokens: vec![],
        draft_id: None,
        draft_probs: vec![],
        adapter_id: None,
        early_exit_threshold: 1.0,
        grammar: None,
        prompt_token_len: 1,
        wire_dtype: None,
        terminal_sample: None,
    });
    assert_eq!(StreamClass::for_message(&fwd), StreamClass::Activation);

    let verify = Message::VerifyBatchRequest(VerifyBatchRequest {
        batch: SpeculativeBatch {
            tokens: vec![1],
            session_id: SessionId(1),
            sequence_offset: 0,
        },
        activations: TensorPayload::from_f16(vec![1, 1, 2], &[1.0, 2.0]),
        repetition_penalty: 1.0,
        penalty_tokens: vec![],
        adapter_id: None,
        grammar: None,
        prompt_token_len: 1,
    });
    assert_eq!(StreamClass::for_message(&verify), StreamClass::Activation);

    let shard = Message::ShardChunkRequest(ShardChunkRequest {
        model_id: "m".into(),
        shard_name: "shard.gguf".into(),
        chunk_index: 0,
    });
    assert_eq!(StreamClass::for_message(&shard), StreamClass::BulkTransfer);
}

#[test]
fn mtu_profile_bounds_parsing_and_blackhole_downgrade() {
    assert_eq!(MtuProfile::Lan.mtu_upper_bound(), 1452);
    assert_eq!(MtuProfile::Wifi.mtu_upper_bound(), 1360);
    assert_eq!(MtuProfile::VpnOverlay.mtu_upper_bound(), 1280);
    assert_eq!(BLACKHOLE_FLOOR_MTU, 1200);

    assert_eq!("lan".parse::<MtuProfile>(), Ok(MtuProfile::Lan));
    assert_eq!("WiFi".parse::<MtuProfile>(), Ok(MtuProfile::Wifi));
    assert_eq!(
        "vpn-overlay".parse::<MtuProfile>(),
        Ok(MtuProfile::VpnOverlay)
    );
    assert_eq!("vpn".parse::<MtuProfile>(), Ok(MtuProfile::VpnOverlay));
    assert_eq!("overlay".parse::<MtuProfile>(), Ok(MtuProfile::VpnOverlay));
    assert!("jumbo".parse::<MtuProfile>().is_err());

    assert_eq!(MtuProfile::Lan.to_string(), "lan");
    assert_eq!(MtuProfile::Wifi.to_string(), "wifi");
    assert_eq!(MtuProfile::VpnOverlay.to_string(), "vpn-overlay");

    assert_eq!(MtuProfile::downgrade_on_blackhole(1452), 1360);
    assert_eq!(MtuProfile::downgrade_on_blackhole(1360), 1280);
    assert_eq!(MtuProfile::downgrade_on_blackhole(1280), 1200);
    assert_eq!(MtuProfile::downgrade_on_blackhole(1200), 1200);
    assert_eq!(MtuProfile::downgrade_on_blackhole(900), 1200);
}

#[test]
fn transport_fault_classification_and_retry_backoff_schedule() {
    assert_eq!(
        classify_transport_error(&TransportError::Timeout {
            op: "request",
            after: Duration::from_secs(1),
        }),
        TransportFaultClass::TransientTransport
    );
    assert_eq!(
        classify_transport_error(&TransportError::Io("stream reset".into())),
        TransportFaultClass::TransientTransport
    );
    assert_eq!(
        classify_transport_error(&TransportError::Codec(ProtocolError::Frame(
            "bad wire version".into()
        ))),
        TransportFaultClass::CodecMismatch
    );
    assert_eq!(
        classify_transport_error(&TransportError::Remote {
            code: RpcErrorCode::BadRequest,
            message: "unsupported wire dtype Int8PerToken".into(),
        }),
        TransportFaultClass::CodecMismatch
    );
    assert_eq!(
        classify_transport_error(&TransportError::NoConnection("peer-1".into())),
        TransportFaultClass::HardStageFailure
    );
    assert_eq!(
        classify_transport_error(&TransportError::Remote {
            code: RpcErrorCode::LayerMismatch,
            message: "layers changed".into(),
        }),
        TransportFaultClass::HardStageFailure
    );

    assert_eq!(TRANSIENT_RETRY_BACKOFFS_MS, [40, 100, 220]);
    for (attempt, &base) in TRANSIENT_RETRY_BACKOFFS_MS.iter().enumerate() {
        let d = jittered_retry_delay(attempt, 42);
        let min_ms = (base * 80) / 100;
        let max_ms = (base * 120) / 100;
        assert!(
            d >= Duration::from_millis(min_ms) && d <= Duration::from_millis(max_ms),
            "attempt {attempt} delay {d:?} outside [{min_ms}ms, {max_ms}ms]"
        );
    }
    let clamped = jittered_retry_delay(99, 7);
    assert!(clamped >= Duration::from_millis(176) && clamped <= Duration::from_millis(264));
}

#[test]
fn wifi_tolerant_default_idle_timeout_is_5000ms() {
    let cfg = TransportConfig::default();
    assert_eq!(cfg.max_idle_timeout, Duration::from_millis(5000));
    assert!(cfg.keep_alive_interval < cfg.max_idle_timeout);
}

#[test]
fn codec_mismatch_message_variants_and_mtu_default() {
    assert_eq!(MtuProfile::default(), MtuProfile::Lan);
    for msg in [
        "wire version mismatch",
        "unsupported codec",
        "invalid activation header",
        "unexpected int8 scale",
    ] {
        assert_eq!(
            classify_transport_error(&TransportError::Remote {
                code: RpcErrorCode::BadRequest,
                message: msg.into(),
            }),
            TransportFaultClass::CodecMismatch
        );
    }
    assert_eq!(
        classify_transport_error(&TransportError::Remote {
            code: RpcErrorCode::BadRequest,
            message: "malformed prompt".into(),
        }),
        TransportFaultClass::HardStageFailure
    );
    assert_eq!(
        classify_transport_error(&TransportError::Io("connection lost".into())),
        TransportFaultClass::HardStageFailure
    );
}
