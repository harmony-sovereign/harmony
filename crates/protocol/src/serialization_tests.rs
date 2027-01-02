use super::*;
use crate::{
    AdapterDescriptor, ComputeSpecialization, DataType, DraftId, EarlyExitDecision, ExecutionMode,
    GrammarConstraint, LayerRange, NodeRole, PeerCapability, SequenceOffset, SessionId,
    SpeculativeBatch, TensorPayload, TerminalSampleParams, TokenLogprob, VerificationResult,
    ACTIVATION_WIRE_VERSION,
};

fn adapter_descriptor() -> AdapterDescriptor {
    AdapterDescriptor {
        adapter_id: "sql-lora".into(),
        base_model: "swarm-auto".into(),
        rank: 8,
        alpha: 16.0,
        is_dora: false,
        blake3_hex: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
        byte_len: 1024,
    }
}

fn capability() -> PeerCapability {
    PeerCapability {
        peer_id: "abc123".into(),
        available_ram_mb: 8192,
        available_vram_mb: 4096,
        compute_score: 12.5,
        rtt_bucket_ms: 20,
        layer_range: LayerRange { start: 8, end: 16 },
        quantization_capable: true,
        uptime_pct: 99.0,
        execution_mode: ExecutionMode::TensorSlice,
        listen_addr: "127.0.0.1:7777".into(),
        vocab_fingerprint: 0xFEED_FACE,
        answers_subqueries: true,
        token_input: true,
        total_layers: Some(32),
        advertised_models: vec!["swarm-auto".into()],
        specialization: ComputeSpecialization::PrefillHeavy,
        advertised_adapters: vec![adapter_descriptor()],
        activation_wire_version: ACTIVATION_WIRE_VERSION,
        build_sha: Some("abc123def456".into()),
        compiled_backends: vec!["cpu".into()],
    }
}

fn record() -> PeerRecord {
    PeerRecord {
        capability: capability(),
        role: NodeRole::Hybrid,
        knowledge: Some(advert()),
    }
}

fn advert() -> PublishCentroids {
    PublishCentroids {
        embedder_id: "hash-v1-256".into(),
        bucket_keys: vec![0xDEAD_BEEF, u64::MAX],
        num_chunks: 12,
        embedding_dim: 256,
        centroid_sketches: Vec::new(),
        token_bloom_filter: vec![0x0123_4567_89AB_CDEF; 32],
        num_documents: 3,
        corpus_epoch: 5,
    }
}

fn int8_payload() -> TensorPayload {
    let mut p = TensorPayload::new(
        vec![1, 4, 8],
        DataType::Int8 { block_size: 16 },
        (0..32u8).collect::<Vec<_>>(),
    )
    .with_sequence_offset(7);
    p.scale_factors = Some(vec![0.5, 0.25]);
    p
}

fn all_messages() -> Vec<Message> {
    let range = LayerRange { start: 0, end: 8 };
    vec![
        Message::PeerRegister(PeerRegister {
            admission: None,
            capability: capability(),
            role: NodeRole::ComputeWorker,
            load: LoadMetrics::default(),
            knowledge: Some(advert()),
            kv_prefix_bloom: vec![0xABCD; 16],
            kv_block_tokens: 16,
            allocation_request: crate::AllocationRequest::Auto,
            hardware: Some(crate::WorkerHardwareTelemetry {
                backend: "cuda".into(),
                gpu_name: Some("GTX 1070".into()),
                gpu_ordinal: Some(0),
                gpu_count: 1,
                vram_total_mb: 8192,
                vram_free_mb: 8041,
                vram_usable_mb: 7691,
                ram_total_mb: 16384,
                ram_free_mb: 12000,
                ram_usable_mb: 10000,
                cpu_cores: 8,
                pcie_h2d_gbps: 6.5,
                spillover_override: None,
                ram_offload_override_mb: None,
                ..Default::default()
            }),
            link_rtt_ms: Some(0.5),
            wire_quant: Some(crate::WireQuantMode::Int8),
        }),
        Message::RegisterAck(RegisterAck {
            accepted: true,
            reason: String::new(),
            self_record: Some(record()),
            peers: vec![record()],
            wire_quant: Some(crate::WireQuantMode::Fp16),
        }),
        Message::PeerDirectorySync(PeerDirectorySync {
            peers: vec![record(), record()],
        }),
        Message::PublishCentroids(advert()),
        Message::RagQueryRequest(RagQueryRequest {
            session_id: SessionId(5),
            embedder_id: "hash-v1-256".into(),
            query_embedding: vec![0.25, -0.5, 1.0],
            lsh_keys: vec![7, 9],
            top_k: 3,
            query_text: Some("QUIC stream multiplexing".into()),
            document_ids: vec!["0123456789abcdef".into()],
        }),
        Message::RagQueryResponse(RagQueryResponse {
            session_id: SessionId(5),
            chunks: vec![ScoredChunk {
                source_id: "notes.md#2".into(),
                text: "QUIC streams are multiplexed.".into(),
                score: 0.75,
            }],
        }),
        Message::PeerHeartbeat(PeerHeartbeat {
            capability: capability(),
            load: LoadMetrics {
                cpu_load_pct: 42.0,
                ram_used_mb: 1024,
                active_sessions: 2,
                tokens_per_sec: 18.5,
                queue_depth: 2,
                rolling_tok_per_sec: 21.0,
                kv_compressed_bytes: 4096,
                kv_fp16_equiv_bytes: 16384,
                forward_steps_total: 10,
                tokens_processed_total: 40,
                kv_quant_mode: crate::KvQuantMode::TurboQuant,
                kv_compression_ratio: 4.0,
                kv_saved_bytes: 12288,
                process_rss_mb: 1450,
                process_commit_mb: 1620,
                host_ram_used_mb: 9800,
            },
            kv_prefix_bloom: vec![0x1234; 16],
            kv_block_tokens: 16,
            hardware: None,
            link_rtt_ms: Some(0.8),
        }),
        Message::GetClusterAssignmentRequest(GetClusterAssignmentRequest {
            peer_id: "peer-auto".into(),
            allocation_request: crate::AllocationRequest::Auto,
            hardware: crate::WorkerHardwareTelemetry::default(),
            link_rtt_ms: Some(1.2),
            total_layers_hint: Some(28),
            model_hash: Some("qwen2.5".into()),
            currently_loaded_range: None,
            model_spec_hint: Some(crate::ClusterModelSpec {
                total_layers: 28,
                tie_word_embeddings: true,
                embed_bytes: 1024,
                head_bytes: 1024,
                per_layer_pinned_bytes: vec![512; 28],
                per_layer_expert_bytes: vec![0; 28],
                kv_bytes_per_token_per_layer_fp16: 128,
                model_hash: "qwen2.5".into(),
                expected_shard_roots: vec![crate::ShardRootPin {
                    shard_name: "model-00001-of-00002.safetensors".into(),
                    total_bytes: 4096,
                    root_blake3: [7u8; 32],
                }],
            }),
        }),
        Message::ClusterAssignmentResponse(ClusterAssignmentResponse {
            gateway_boot_id: "boot-uuid".into(),
            plan_epoch: 1,
            planner_state: crate::PlannerState::Converged,
            total_layers: 28,
            model_hash: "qwen2.5".into(),
            assignment: Some(crate::PeerLayerAssignment {
                peer_id: "peer-auto".into(),
                mode: crate::AssignmentMode::Auto,
                range: Some(range),
                recommended_spillover: crate::SpilloverPolicy::GpuPreferred,
                recommended_ram_offload_mb: 0,
                standby_reason: None,
                standby_reason_code: None,
            }),
            reason: "converged".into(),
            retry_after_ms: 0,
            layer_overlaps: Vec::new(),
            overlapping_layer_count: 0,
            objective: crate::AllocationObjective::Latency,
            wire_quant: Some(crate::WireQuantMode::Int8),
            expected_shard_roots: vec![crate::ShardRootPin {
                shard_name: "model-00001-of-00002.safetensors".into(),
                total_bytes: 4096,
                root_blake3: [7u8; 32],
            }],
        }),
        Message::Ping(Ping { nonce: 9 }),
        Message::Pong(Pong { nonce: 9 }),
        Message::ClaimLayersRequest(ClaimLayersRequest {
            pledged_ram_mb: 4096,
            pledged_vram_mb: 0,
            execution_mode: ExecutionMode::TensorSlice,
            allow_rebalance_split: true,
        }),
        Message::ClaimLayersResponse(ClaimLayersResponse {
            range: Some(range),
            total_layers: 32,
            reason: String::new(),
            remaining_uncovered: vec![LayerRange { start: 8, end: 32 }],
            layer_mem_mb: 512,
            split_donor_peer: Some("donor-peer".into()),
            split_donor_retained: Some(LayerRange { start: 0, end: 4 }),
        }),
        Message::ForwardRequest(ForwardRequest {
            session_id: SessionId(1),
            sequence_offset: SequenceOffset(7),
            layer_range: range,
            activations: int8_payload(),
            remaining_hops: vec![
                PipelineHop {
                    peer_id: "next".into(),
                    listen_addr: "10.0.0.2:7777".into(),
                    layer_range: LayerRange { start: 8, end: 16 },
                },
                PipelineHop {
                    peer_id: "last".into(),
                    listen_addr: "10.0.0.3:7777".into(),
                    layer_range: LayerRange { start: 16, end: 32 },
                },
            ],
            verify_draft_tokens: Some(vec![5, 6, 7]),
            discard_output: false,
            repetition_penalty: 1.1,
            penalty_tokens: vec![1, 2, 3, 4],
            draft_id: Some(DraftId(1)),
            draft_probs: vec![0.9, 0.8, 0.7],
            adapter_id: Some("sql-lora".into()),
            early_exit_threshold: 0.85,
            grammar: Some(GrammarConstraint::JsonSchema {
                name: "weather".into(),
                schema_json: r#"{"type":"object","required":["city"]}"#.into(),
            }),
            prompt_token_len: 7,
            wire_dtype: Some(crate::WireDType::F16),
            terminal_sample: None,
        }),
        Message::ForwardResponse(ForwardResponse {
            session_id: SessionId(1),
            sequence_offset: SequenceOffset(7),
            layer_range: LayerRange { start: 16, end: 32 },
            activations: TensorPayload::new(vec![1, 0, 0], DataType::Fp32, Vec::new()),
            compute_micros: 99,
            verification: Some(VerificationResult {
                accepted_count: 2,
                batch_size: 3,
                correction_token: Some(42),
                output_activations: None,
            }),
            early_exit: None,
            stage_kv_stored_bytes: 1024,
            stage_kv_fp16_bytes: 4915,
            stage_telemetry: Vec::new(),
            moe_telemetry: None,
            terminal_logprobs: Vec::new(),
        }),
        Message::ForwardResponse(ForwardResponse::early_exit(
            SessionId(1),
            SequenceOffset(7),
            range,
            42,
            EarlyExitDecision {
                token_id: 123,
                confidence: 0.94,
                exited_at_layer: 8,
            },
        )),
        Message::SubQueryRequest(SubQueryRequest {
            request_id: 17,
            sub_prompt: "What changed?".into(),
            context_slice: "Section 4: héllo wörld ✓".into(),
            max_tokens: 128,
        }),
        Message::SubQueryResponse(SubQueryResponse {
            request_id: 17,
            answer: "Nothing.".into(),
            tokens_used: 3,
        }),
        Message::error(RpcErrorCode::RouteFailed, "next hop unreachable"),
        Message::ForwardResponse(ForwardResponse {
            session_id: SessionId(1),
            sequence_offset: SequenceOffset(7),
            layer_range: range,
            activations: int8_payload(),
            compute_micros: 1234,
            verification: None,
            early_exit: None,
            stage_kv_stored_bytes: 0,
            stage_kv_fp16_bytes: 0,
            stage_telemetry: Vec::new(),
            moe_telemetry: None,
            terminal_logprobs: Vec::new(),
        }),
        Message::VerifyBatchRequest(VerifyBatchRequest {
            batch: SpeculativeBatch {
                tokens: vec![1, 2, 3],
                session_id: SessionId(1),
                sequence_offset: 7,
            },
            activations: int8_payload(),
            repetition_penalty: 1.1,
            penalty_tokens: vec![10, 11],
            adapter_id: Some("sql-lora".into()),
            grammar: Some(GrammarConstraint::ToolCall {
                tools_json: r#"[{"name":"get_weather"}]"#.into(),
                forced_tool_name: Some("get_weather".into()),
            }),
            prompt_token_len: 7,
        }),
        Message::VerifyBatchResponse(VerifyBatchResponse {
            session_id: SessionId(1),
            result: VerificationResult {
                accepted_count: 2,
                batch_size: 3,
                correction_token: Some(99),
                output_activations: Some(int8_payload()),
            },
        }),
        Message::EvictCacheRequest(EvictCacheRequest {
            session_id: SessionId(1),
            before_offset: 5,
        }),
        Message::Ack(Ack),
        Message::DiscoDraftRequest(DiscoDraftRequest {
            session_id: SessionId(1),
            draft_id: DraftId(3),
            sequence_offset: SequenceOffset(7),
            anchor_token: 4,
            candidate_tokens: vec![5, 6, 7],
            draft_probs: vec![0.9, 0.8, 0.7],
            repetition_penalty: 1.1,
            penalty_tokens: vec![1, 2, 3],
        }),
        Message::DiscoVerifyResponse(DiscoVerifyResponse {
            session_id: SessionId(1),
            draft_id: DraftId(3),
            accepted_count: 2,
            correction_token: 42,
            target_prob: 0.91,
            settled_kv_len: 10,
        }),
        Message::DiscoCommitRequest(DiscoCommitRequest {
            session_id: SessionId(1),
            draft_id: DraftId(3),
            committed_kv_len: 10,
        }),
        Message::AdapterManifestRequest(AdapterManifestRequest {
            adapter_id: "sql-lora".into(),
        }),
        Message::AdapterManifestResponse(AdapterManifestResponse {
            descriptor: Some(adapter_descriptor()),
            chunk_size: 262_144,
        }),
        Message::AdapterChunkRequest(AdapterChunkRequest {
            adapter_id: "sql-lora".into(),
            offset: 0,
            max_bytes: 1024,
        }),
        Message::AdapterChunkResponse(AdapterChunkResponse {
            adapter_id: "sql-lora".into(),
            offset: 0,
            data: bytes::Bytes::from_static(b"lora-chunk"),
            eof: true,
        }),
        Message::ShardManifestRequest(ShardManifestRequest {
            model_id: "Qwen/Qwen2.5-1.5B-Instruct".into(),
            shard_name: "model-00001-of-00002.safetensors".into(),
        }),
        Message::ShardManifestResponse(ShardManifestResponse {
            available: true,
            total_bytes: 1048576,
            chunk_size: 1048576,
            root_blake3: [0xAB; 32],
            chunk_blake3_hashes: vec![[0xCD; 32]],
        }),
        Message::ShardChunkRequest(ShardChunkRequest {
            model_id: "Qwen/Qwen2.5-1.5B-Instruct".into(),
            shard_name: "model-00001-of-00002.safetensors".into(),
            chunk_index: 0,
        }),
        Message::ShardChunkResponse(ShardChunkResponse {
            model_id: "Qwen/Qwen2.5-1.5B-Instruct".into(),
            shard_name: "model-00001-of-00002.safetensors".into(),
            chunk_index: 0,
            data: bytes::Bytes::from_static(b"shard-chunk"),
            chunk_blake3: [0xEF; 32],
        }),
        Message::RagIngestRequest(RagIngestRequest {
            filename: "runbook.md".into(),
            compressed_body: bytes::Bytes::from_static(b"zstd-body"),
            uncompressed_len: 128,
            tags: vec!["tenant:acme".into()],
            timestamp_ms: 1_730_000_000_000,
        }),
        Message::RagIngestResponse(RagIngestResponse {
            document_id: "0123456789abcdef".into(),
            blake3_hex: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
            deduplicated: false,
            filename: "runbook.md".into(),
            chunks_indexed: 3,
            total_documents: 1,
            owner_peer: "peer-a".into(),
        }),
        Message::RagDocListRequest(RagDocListRequest {
            tag_filter: Some("tenant:acme".into()),
        }),
        Message::RagDocListResponse(RagDocListResponse {
            documents: vec![RagDocumentMetadata {
                document_id: "0123456789abcdef".into(),
                blake3_hex: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                    .into(),
                filename: "runbook.md".into(),
                chunks: 3,
                compressed_bytes: 412,
                source_peer: "peer-a".into(),
                timestamp_ms: 1_730_000_000_000,
                tags: vec!["tenant:acme".into()],
                vectors_ready: true,
            }],
        }),
        Message::RagDocDeleteRequest(RagDocDeleteRequest {
            document_id: "0123456789abcdef".into(),
            tag: None,
        }),
        Message::RagDocDeleteResponse(RagDocDeleteResponse {
            deleted: true,
            tag_detached_only: false,
            chunks_removed: 3,
            total_documents: 0,
        }),
        Message::SplitSliceRequest(SplitSliceRequest {
            new_peer_id: "peer-new".into(),
            new_peer_addr: "127.0.0.1:7788".into(),
            retained_range: LayerRange { start: 0, end: 4 },
            delegated_range: LayerRange { start: 4, end: 8 },
        }),
        Message::SplitSliceResponse(SplitSliceResponse {
            accepted: true,
            reason: String::new(),
            migrated_sessions: 2,
            retained_range: LayerRange { start: 0, end: 4 },
        }),
        Message::error(RpcErrorCode::OffsetMismatch, "expected 5, got 7"),
    ]
}
#[test]
fn every_message_round_trips() {
    for msg in all_messages() {
        let frame = encode_frame(&msg).unwrap();
        assert_eq!(
            decode_frame(&frame).unwrap(),
            msg,
            "{:?}",
            msg.message_type()
        );
    }
}

#[test]
fn encoding_is_deterministic() {
    for msg in all_messages() {
        assert_eq!(encode_frame(&msg).unwrap(), encode_frame(&msg).unwrap());
    }
}

#[test]
fn header_layout_is_prefix_version_type() {
    let frame = encode_frame(&Message::Ping(Ping { nonce: 1 })).unwrap();
    let body_len = u32::from_be_bytes([frame[0], frame[1], frame[2], frame[3]]) as usize;
    assert_eq!(body_len, frame.len() - LEN_PREFIX_BYTES);
    assert_eq!(frame[4], WIRE_VERSION);
    assert_eq!(frame[5], MessageType::Ping as u8);
    // Fixed-width u64 nonce, no varint surprises.
    assert_eq!(body_len, HEADER_BYTES + 8);
}

#[test]
fn rejects_wrong_version() {
    let mut frame = encode_frame(&Message::Ack(Ack)).unwrap();
    frame[4] = WIRE_VERSION + 1;
    assert!(matches!(decode_frame(&frame), Err(ProtocolError::Frame(_))));
}

#[test]
fn rejects_unknown_type_tag() {
    let mut frame = encode_frame(&Message::Ack(Ack)).unwrap();
    frame[5] = 200;
    assert!(matches!(decode_frame(&frame), Err(ProtocolError::Frame(_))));
}

#[test]
fn rejects_oversized_and_undersized_length_prefix() {
    let huge = ((MAX_FRAME_LEN + 1) as u32).to_be_bytes();
    assert!(parse_frame_len(huge).is_err());
    assert!(parse_frame_len(1u32.to_be_bytes()).is_err());
    assert_eq!(parse_frame_len(10u32.to_be_bytes()).unwrap(), 10);
}

#[test]
fn rejects_truncated_and_trailing_bytes() {
    let frame = encode_frame(&Message::RegisterAck(RegisterAck {
        accepted: true,
        reason: String::new(),
        self_record: Some(record()),
        peers: vec![record()],
        wire_quant: None,
    }))
    .unwrap();
    assert!(decode_frame(&frame[..frame.len() - 1]).is_err());

    let mut padded = frame.clone();
    padded.push(0);
    assert!(decode_frame(&padded).is_err());

    // Prefix consistent with the buffer, but payload has trailing junk.
    let mut body = frame[LEN_PREFIX_BYTES..].to_vec();
    body.push(0);
    assert!(decode_frame_body(&body).is_err());
}

#[test]
fn rejects_garbage_payload_without_panicking() {
    // Claims a Vec with an enormous length; the codec limit must stop it.
    let mut body = vec![WIRE_VERSION, MessageType::ForwardRequest as u8];
    body.extend_from_slice(&[0xFF; 64]);
    assert!(decode_frame_body(&body).is_err());
}

#[test]
fn wire_codec_trait_matches_free_functions() {
    let msg = Message::Pong(Pong { nonce: 3 });
    let frame = <Message as WireCodec>::encode(&msg).unwrap();
    assert_eq!(frame, encode_frame(&msg).unwrap());
    assert_eq!(<Message as WireCodec>::decode(&frame).unwrap(), msg);
}

#[test]
fn f32_payload_round_trip() {
    let values = [1.5f32, -2.25, 0.0, 1e-3];
    let payload = TensorPayload::from_f32(vec![1, 4], &values);
    assert_eq!(payload.to_f32().unwrap(), values);
    assert!(int8_payload().to_f32().is_err());

    let tokens = [0u32, 7, 31999, u32::MAX];
    let ids = TensorPayload::from_token_ids(&tokens);
    assert_eq!(ids.to_token_ids().unwrap(), tokens);
    assert_eq!(ids.shape, vec![1, 4]);
    assert!(payload.to_token_ids().is_err());
    assert_eq!(int8_payload().wire_bytes(), 32 + 8);
}

#[test]
fn test_disco_wire_frames_under_256_bytes_and_round_trip() {
    use crate::DraftId;

    let draft_req = Message::DiscoDraftRequest(DiscoDraftRequest {
        session_id: SessionId(42),
        draft_id: DraftId(7),
        sequence_offset: SequenceOffset(128),
        anchor_token: 99,
        candidate_tokens: vec![10, 20, 30, 40, 50, 60, 70, 80],
        draft_probs: vec![0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55],
        repetition_penalty: 1.1,
        penalty_tokens: vec![1, 2, 3, 4, 5, 6, 7, 8],
    });
    let draft_frame = encode_frame(&draft_req).unwrap();
    assert!(
        draft_frame.len() < 256,
        "DiscoDraftRequest frame length {} must be < 256 bytes",
        draft_frame.len()
    );
    assert_eq!(draft_frame[5], 32);
    assert_eq!(
        MessageType::from_u8(32),
        Some(MessageType::DiscoDraftRequest)
    );
    assert_eq!(decode_frame(&draft_frame).unwrap(), draft_req);

    let verify_resp = Message::DiscoVerifyResponse(DiscoVerifyResponse {
        session_id: SessionId(42),
        draft_id: DraftId(7),
        accepted_count: 6,
        correction_token: 88,
        target_prob: 0.92,
        settled_kv_len: 135,
    });
    let verify_frame = encode_frame(&verify_resp).unwrap();
    assert!(
        verify_frame.len() < 64,
        "DiscoVerifyResponse frame length {} must be < 64 bytes",
        verify_frame.len()
    );
    assert_eq!(verify_frame[5], 33);
    assert_eq!(
        MessageType::from_u8(33),
        Some(MessageType::DiscoVerifyResponse)
    );
    assert_eq!(decode_frame(&verify_frame).unwrap(), verify_resp);

    let commit_req = Message::DiscoCommitRequest(DiscoCommitRequest {
        session_id: SessionId(42),
        draft_id: DraftId(7),
        committed_kv_len: 135,
    });
    let commit_frame = encode_frame(&commit_req).unwrap();
    assert_eq!(commit_frame[5], 34);
    assert_eq!(
        MessageType::from_u8(34),
        Some(MessageType::DiscoCommitRequest)
    );
    assert_eq!(decode_frame(&commit_frame).unwrap(), commit_req);
}

#[test]
fn test_rag_document_wire_messages_43_to_48_round_trip() {
    let ingest_req = Message::RagIngestRequest(RagIngestRequest {
        filename: "runbook.md".into(),
        compressed_body: bytes::Bytes::from_static(b"zstd-payload"),
        uncompressed_len: 42,
        tags: vec!["tenant:acme".into(), "env:prod".into()],
        timestamp_ms: 1_730_000_000_000,
    });
    let ingest_frame = encode_frame(&ingest_req).unwrap();
    assert_eq!(ingest_frame[5], 43);
    assert_eq!(
        MessageType::from_u8(43),
        Some(MessageType::RagIngestRequest)
    );
    assert_eq!(decode_frame(&ingest_frame).unwrap(), ingest_req);

    let ingest_resp = Message::RagIngestResponse(RagIngestResponse {
        document_id: "0123456789abcdef".into(),
        blake3_hex: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
        deduplicated: false,
        filename: "runbook.md".into(),
        chunks_indexed: 3,
        total_documents: 1,
        owner_peer: "peer-a".into(),
    });
    let ingest_resp_frame = encode_frame(&ingest_resp).unwrap();
    assert_eq!(ingest_resp_frame[5], 44);
    assert_eq!(
        MessageType::from_u8(44),
        Some(MessageType::RagIngestResponse)
    );
    assert_eq!(decode_frame(&ingest_resp_frame).unwrap(), ingest_resp);

    let list_req = Message::RagDocListRequest(RagDocListRequest {
        tag_filter: Some("tenant:acme".into()),
    });
    let list_req_frame = encode_frame(&list_req).unwrap();
    assert_eq!(list_req_frame[5], 45);
    assert_eq!(
        MessageType::from_u8(45),
        Some(MessageType::RagDocListRequest)
    );
    assert_eq!(decode_frame(&list_req_frame).unwrap(), list_req);

    let list_resp = Message::RagDocListResponse(RagDocListResponse {
        documents: vec![RagDocumentMetadata {
            document_id: "0123456789abcdef".into(),
            blake3_hex: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
            filename: "runbook.md".into(),
            chunks: 3,
            compressed_bytes: 412,
            source_peer: "peer-a".into(),
            timestamp_ms: 1_730_000_000_000,
            tags: vec!["tenant:acme".into()],
            vectors_ready: true,
        }],
    });
    let list_resp_frame = encode_frame(&list_resp).unwrap();
    assert_eq!(list_resp_frame[5], 46);
    assert_eq!(
        MessageType::from_u8(46),
        Some(MessageType::RagDocListResponse)
    );
    assert_eq!(decode_frame(&list_resp_frame).unwrap(), list_resp);

    let del_req = Message::RagDocDeleteRequest(RagDocDeleteRequest {
        document_id: "0123456789abcdef".into(),
        tag: Some("tenant:acme".into()),
    });
    let del_req_frame = encode_frame(&del_req).unwrap();
    assert_eq!(del_req_frame[5], 47);
    assert_eq!(
        MessageType::from_u8(47),
        Some(MessageType::RagDocDeleteRequest)
    );
    assert_eq!(decode_frame(&del_req_frame).unwrap(), del_req);

    let del_resp = Message::RagDocDeleteResponse(RagDocDeleteResponse {
        deleted: true,
        tag_detached_only: true,
        chunks_removed: 0,
        total_documents: 1,
    });
    let del_resp_frame = encode_frame(&del_resp).unwrap();
    assert_eq!(del_resp_frame[5], 48);
    assert_eq!(
        MessageType::from_u8(48),
        Some(MessageType::RagDocDeleteResponse)
    );
    assert_eq!(decode_frame(&del_resp_frame).unwrap(), del_resp);
}

#[test]
fn binary_activation_frames_51_to_53_round_trip_and_zero_copy_decode() {
    let raw_f16 =
        TensorPayload::from_f16(vec![1, 2, 4], &[0.5, -1.0, 2.0, 3.0, -0.25, 4.0, 1.5, -2.0])
            .with_sequence_offset(9);
    let fwd_req = Message::ForwardRequest(ForwardRequest {
        session_id: SessionId(77),
        sequence_offset: SequenceOffset(9),
        layer_range: LayerRange { start: 0, end: 8 },
        activations: raw_f16.clone(),
        remaining_hops: vec![PipelineHop {
            peer_id: "stage-1".into(),
            listen_addr: "127.0.0.1:7778".into(),
            layer_range: LayerRange { start: 8, end: 16 },
        }],
        verify_draft_tokens: Some(vec![10, 11]),
        discard_output: false,
        repetition_penalty: 1.1,
        penalty_tokens: vec![5, 6],
        draft_id: Some(DraftId(4)),
        draft_probs: vec![0.9, 0.8],
        adapter_id: Some("lora-a".into()),
        early_exit_threshold: 0.9,
        grammar: None,
        prompt_token_len: 9,
        wire_dtype: Some(crate::WireDType::F16),
        terminal_sample: None,
    });

    let chunks = encode_frame_chunks(&fwd_req).expect("encode ForwardRequestBin");
    assert_eq!(
        chunks.len(),
        2,
        "must emit control+header chunk and raw payload chunk"
    );
    assert_eq!(chunks[0][4], WIRE_VERSION);
    assert_eq!(chunks[0][5], MessageType::ForwardRequestBin as u8);
    assert_eq!(chunks[0][5], 51);
    // Payload chunk must share the exact underlying pointer with TensorPayload.data (O(1) refcount clone).
    assert_eq!(chunks[1].as_ptr(), raw_f16.data.as_ptr());

    // Assemble body (without 4-byte length prefix) into a single owned Bytes buffer to simulate socket read.
    let mut body_mut = bytes::BytesMut::new();
    body_mut.extend_from_slice(&chunks[0][LEN_PREFIX_BYTES..]);
    body_mut.extend_from_slice(&chunks[1]);
    let body = body_mut.freeze();
    let body_start = body.as_ptr() as usize;
    let body_end = body_start + body.len();

    let decoded = decode_frame_body_bytes(body).expect("decode ForwardRequestBin");
    assert_eq!(decoded, fwd_req);
    if let Message::ForwardRequest(ref r) = decoded {
        let p = r.activations.data.as_ptr() as usize;
        assert!(
            p >= body_start && p + r.activations.data.len() <= body_end,
            "decoded TensorPayload.data must be a zero-copy slice inside received Bytes body"
        );
    } else {
        panic!("expected ForwardRequest");
    }

    // ForwardResponseBin (52)
    let fwd_resp = Message::ForwardResponse(ForwardResponse {
        session_id: SessionId(77),
        sequence_offset: SequenceOffset(9),
        layer_range: LayerRange { start: 0, end: 8 },
        activations: raw_f16.clone(),
        compute_micros: 123,
        verification: None,
        early_exit: None,
        stage_kv_stored_bytes: 512,
        stage_kv_fp16_bytes: 2048,
        stage_telemetry: Vec::new(),
        moe_telemetry: None,
        terminal_logprobs: Vec::new(),
    });
    let resp_chunks = encode_frame_chunks(&fwd_resp).unwrap();
    assert_eq!(resp_chunks[0][5], 52);
    assert_eq!(
        MessageType::from_u8(52),
        Some(MessageType::ForwardResponseBin)
    );
    let mut resp_body = bytes::BytesMut::from(&resp_chunks[0][LEN_PREFIX_BYTES..]);
    resp_body.extend_from_slice(&resp_chunks[1]);
    assert_eq!(
        decode_frame_body_bytes(resp_body.freeze()).unwrap(),
        fwd_resp
    );

    // VerifyBatchRequestBin (53)
    let verify_req = Message::VerifyBatchRequest(VerifyBatchRequest {
        batch: SpeculativeBatch {
            tokens: vec![1, 2],
            session_id: SessionId(77),
            sequence_offset: 9,
        },
        activations: raw_f16,
        repetition_penalty: 1.1,
        penalty_tokens: vec![3, 4],
        adapter_id: None,
        grammar: None,
        prompt_token_len: 9,
    });
    let v_chunks = encode_frame_chunks(&verify_req).unwrap();
    assert_eq!(v_chunks[0][5], 53);
    assert_eq!(
        MessageType::from_u8(53),
        Some(MessageType::VerifyBatchRequestBin)
    );
    let mut v_body = bytes::BytesMut::from(&v_chunks[0][LEN_PREFIX_BYTES..]);
    v_body.extend_from_slice(&v_chunks[1]);
    assert_eq!(
        decode_frame_body_bytes(v_body.freeze()).unwrap(),
        verify_req
    );
}

#[test]
fn binary_activation_frame_fails_fast_on_bad_magic_or_version() {
    let req = Message::ForwardRequest(ForwardRequest {
        session_id: SessionId(1),
        sequence_offset: SequenceOffset(0),
        layer_range: LayerRange { start: 0, end: 4 },
        activations: TensorPayload::from_f32(vec![1, 1, 2], &[1.0, 2.0]),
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
    let chunks = encode_frame_chunks(&req).unwrap();
    let mut body = bytes::BytesMut::from(&chunks[0][LEN_PREFIX_BYTES..]);
    body.extend_from_slice(&chunks[1]);
    let mut bytes_vec = body.to_vec();
    let ctrl_len = u32::from_le_bytes(bytes_vec[2..6].try_into().unwrap()) as usize;
    let hdr_start = 6 + ctrl_len;

    // Corrupt ActivationHeader magic
    let mut bad_magic = bytes_vec.clone();
    bad_magic[hdr_start] = b'Z';
    assert!(matches!(
        decode_frame_body(&bad_magic),
        Err(ProtocolError::Frame(_))
    ));

    // Corrupt ActivationHeader version
    bytes_vec[hdr_start + 4] = 99;
    assert!(matches!(
        decode_frame_body(&bytes_vec),
        Err(ProtocolError::Frame(_))
    ));
}

#[test]
fn forward_response_bin_decodes_stage_telemetry_and_rejects_truncated_control_blocks() {
    let raw_f16 = TensorPayload::from_f16(vec![1, 1, 2], &[1.5, -2.5]);
    let hop0 = StageHopTelemetry {
        peer_id: "stage-0".into(),
        layer_range: LayerRange { start: 0, end: 12 },
        compute_micros: 420,
        downstream_network_micros: 180,
        outbound_wire_dtype: Some(WireDType::Int8PerToken),
        outbound_wire_bytes: 1024,
        retransmits: 0,
        loss_rate: 0.0,
        effective_mtu: 0,
        offload_h2d_ms: 0.0,
        ram_offloaded_layers: 0,
    };
    let hop1 = StageHopTelemetry {
        peer_id: "stage-1".into(),
        layer_range: LayerRange { start: 12, end: 28 },
        compute_micros: 610,
        downstream_network_micros: 0,
        outbound_wire_dtype: None,
        outbound_wire_bytes: 0,
        retransmits: 0,
        loss_rate: 0.0,
        effective_mtu: 0,
        offload_h2d_ms: 0.0,
        ram_offloaded_layers: 0,
    };
    let extended = Message::ForwardResponse(ForwardResponse {
        session_id: SessionId(88),
        sequence_offset: SequenceOffset(5),
        layer_range: LayerRange { start: 12, end: 28 },
        activations: raw_f16.clone(),
        compute_micros: 1030,
        verification: None,
        early_exit: None,
        stage_kv_stored_bytes: 256,
        stage_kv_fp16_bytes: 1024,
        stage_telemetry: vec![hop0.clone(), hop1.clone()],
        moe_telemetry: None,
        terminal_logprobs: Vec::new(),
    });
    let ext_chunks = encode_frame_chunks(&extended).unwrap();
    let mut ext_body = bytes::BytesMut::from(&ext_chunks[0][LEN_PREFIX_BYTES..]);
    ext_body.extend_from_slice(&ext_chunks[1]);
    assert_eq!(
        decode_frame_body_bytes(ext_body.freeze()).unwrap(),
        extended
    );

    // The encoder emits exactly one control layout (`ForwardResponseControlV5Ext4`).
    // A control block truncated at any of the shorter pre-existing layouts
    // (Ext/Ext2/Ext3/plain) is therefore byte-identical to a truncated v6 frame and must
    // fail closed instead of decoding with `moe_telemetry: None` /
    // `terminal_logprobs: []` or with the per-hop link stats zeroed.
    let hdr = ActivationHeader::from_payload(SessionId(88), &raw_f16).unwrap();
    let full_ctrl = codec()
        .serialize(&ForwardResponseControlV5Ext4 {
            session_id: SessionId(88),
            sequence_offset: SequenceOffset(5),
            layer_range: LayerRange { start: 12, end: 28 },
            compute_micros: 1030,
            verification: &None,
            early_exit: None,
            stage_kv_stored_bytes: 256,
            stage_kv_fp16_bytes: 1024,
            scale_factors: &raw_f16.scale_factors,
            block_size: None,
            stage_telemetry: &[hop0, hop1],
            moe_telemetry: None,
            terminal_logprobs: &[],
        })
        .unwrap();
    // Tail of the widest control: `moe_telemetry: None` (1 tag byte) plus an empty
    // `terminal_logprobs` (8-byte fixint length).
    assert!(
        full_ctrl[full_ctrl.len() - 9..].iter().all(|b| *b == 0),
        "expected the Ext4 control tail to be 9 zero bytes"
    );
    for cut in 1..=full_ctrl.len() {
        let truncated = &full_ctrl[..full_ctrl.len() - cut];
        let mut body = bytes::BytesMut::new();
        body.put_u8(WIRE_VERSION);
        body.put_u8(MessageType::ForwardResponseBin as u8);
        body.put_u32_le(truncated.len() as u32);
        body.extend_from_slice(truncated);
        hdr.encode_into(&mut body);
        body.extend_from_slice(&raw_f16.data);
        assert!(
            matches!(
                decode_frame_body_bytes(body.freeze()),
                Err(ProtocolError::Serialization(_))
            ),
            "truncated ForwardResponseBin control ({cut} bytes dropped) must fail closed"
        );
    }
}

#[test]
fn rejects_trailing_bytes_in_binary_activation_control_headers() {
    let raw_f16 = TensorPayload::from_f16(vec![1, 1, 2], &[1.0, -1.0]);
    let fwd_req = Message::ForwardRequest(ForwardRequest {
        session_id: SessionId(11),
        sequence_offset: SequenceOffset(3),
        layer_range: LayerRange { start: 0, end: 4 },
        activations: raw_f16.clone(),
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
        prompt_token_len: 3,
        wire_dtype: Some(WireDType::F16),
        terminal_sample: None,
    });
    let chunks = encode_frame_chunks(&fwd_req).unwrap();
    let mut body = bytes::BytesMut::from(&chunks[0][LEN_PREFIX_BYTES..]);
    let orig_ctrl_len = u32::from_le_bytes(body[2..6].try_into().unwrap()) as usize;
    let ctrl_end = HEADER_BYTES + 4 + orig_ctrl_len;
    let mut tampered = bytes::BytesMut::new();
    tampered.extend_from_slice(&body[..2]);
    tampered.extend_from_slice(&((orig_ctrl_len + 1) as u32).to_le_bytes());
    tampered.extend_from_slice(&body[6..ctrl_end]);
    tampered.extend_from_slice(&[0xAA]); // trailing junk byte inside control block
    tampered.extend_from_slice(&body[ctrl_end..]);
    tampered.extend_from_slice(&chunks[1]);
    assert!(
        matches!(
            decode_frame_body_bytes(tampered.freeze()),
            Err(ProtocolError::Serialization(_))
        ),
        "ForwardRequestBin must reject trailing bytes in control block"
    );

    let verify_req = Message::VerifyBatchRequest(VerifyBatchRequest {
        batch: SpeculativeBatch {
            tokens: vec![1, 2],
            session_id: SessionId(11),
            sequence_offset: 3,
        },
        activations: raw_f16,
        repetition_penalty: 1.0,
        penalty_tokens: Vec::new(),
        adapter_id: None,
        grammar: None,
        prompt_token_len: 3,
    });
    let v_chunks = encode_frame_chunks(&verify_req).unwrap();
    body = bytes::BytesMut::from(&v_chunks[0][LEN_PREFIX_BYTES..]);
    let v_ctrl_len = u32::from_le_bytes(body[2..6].try_into().unwrap()) as usize;
    let v_ctrl_end = HEADER_BYTES + 4 + v_ctrl_len;
    let mut v_tampered = bytes::BytesMut::new();
    v_tampered.extend_from_slice(&body[..2]);
    v_tampered.extend_from_slice(&((v_ctrl_len + 1) as u32).to_le_bytes());
    v_tampered.extend_from_slice(&body[6..v_ctrl_end]);
    v_tampered.extend_from_slice(&[0xBB]);
    v_tampered.extend_from_slice(&body[v_ctrl_end..]);
    v_tampered.extend_from_slice(&v_chunks[1]);
    assert!(
        matches!(
            decode_frame_body_bytes(v_tampered.freeze()),
            Err(ProtocolError::Serialization(_))
        ),
        "VerifyBatchRequestBin must reject trailing bytes in control block"
    );
}

#[test]
fn rejects_binary_activation_overflow_and_truncation_without_panicking() {
    assert!(parse_frame_len(u32::MAX.to_be_bytes()).is_err());
    assert!(parse_frame_len_with_limit(
        ((MAX_UNADMITTED_FRAME_LEN + 1) as u32).to_be_bytes(),
        MAX_UNADMITTED_FRAME_LEN
    )
    .is_err());

    // ctrl_len = u32::MAX must fail cleanly without overflow/OOM.
    let mut overflow_body = bytes::BytesMut::new();
    overflow_body.extend_from_slice(&[WIRE_VERSION, MessageType::ForwardRequestBin as u8]);
    overflow_body.extend_from_slice(&u32::MAX.to_le_bytes());
    overflow_body.extend_from_slice(&[0u8; ACTIVATION_HEADER_BYTES]);
    assert!(matches!(
        decode_frame_body_bytes(overflow_body.freeze()),
        Err(ProtocolError::Frame(_))
    ));

    // Truncated body shorter than header + ctrl_len + ACTIVATION_HEADER_BYTES.
    let mut trunc_body = bytes::BytesMut::new();
    trunc_body.extend_from_slice(&[WIRE_VERSION, MessageType::ForwardResponseBin as u8]);
    trunc_body.extend_from_slice(&16u32.to_le_bytes());
    assert!(matches!(
        decode_frame_body_bytes(trunc_body.freeze()),
        Err(ProtocolError::Frame(_))
    ));
}

#[test]
fn test_load_metrics_kv_quant_and_forward_steps_wire_roundtrip() {
    let msg = Message::PeerHeartbeat(PeerHeartbeat {
        capability: capability(),
        load: LoadMetrics {
            cpu_load_pct: 33.5,
            ram_used_mb: 2048,
            active_sessions: 3,
            tokens_per_sec: 24.0,
            queue_depth: 1,
            rolling_tok_per_sec: 25.5,
            kv_compressed_bytes: 3200,
            kv_fp16_equiv_bytes: 15488,
            forward_steps_total: 42,
            tokens_processed_total: 128,
            kv_quant_mode: crate::KvQuantMode::TurboQuant,
            kv_compression_ratio: 4.84,
            kv_saved_bytes: 12288,
            process_rss_mb: 1200,
            process_commit_mb: 1400,
            host_ram_used_mb: 8000,
        },
        kv_prefix_bloom: vec![0x5555; 16],
        kv_block_tokens: 16,
        hardware: None,
        link_rtt_ms: None,
    });
    let frame = encode_frame(&msg).unwrap();
    let decoded = decode_frame(&frame).unwrap();
    assert_eq!(msg, decoded);
}

#[test]
fn rejects_bincode_vec_length_bomb_without_oom() {
    // 16-byte crafted PeerDirectorySync frame whose Vec<PeerRecord> length prefix is u64::MAX.
    let mut bomb = Vec::with_capacity(18);
    bomb.push(WIRE_VERSION);
    bomb.push(MessageType::PeerDirectorySync as u8);
    bomb.extend_from_slice(&u64::MAX.to_le_bytes());
    bomb.extend_from_slice(&[0u8; 8]);
    assert_eq!(bomb.len(), 18);

    assert!(matches!(
        decode_frame_body(&bomb),
        Err(ProtocolError::Serialization(_))
    ));
    assert!(matches!(
        decode_frame_body_bytes_with_limit(
            bytes::Bytes::from(bomb.clone()),
            MAX_UNADMITTED_FRAME_LEN
        ),
        Err(ProtocolError::Serialization(_))
    ));

    // Crafted PeerRegister (18 bytes) claiming Option::None admission + String len = 64 KiB
    // must be stopped by the 32 KiB pre-admission bincode limit.
    let mut reg_bomb = Vec::with_capacity(18);
    reg_bomb.push(WIRE_VERSION);
    reg_bomb.push(MessageType::PeerRegister as u8);
    reg_bomb.push(0u8); // AdmissionProof::None
    reg_bomb.extend_from_slice(&(64 * 1024u64).to_le_bytes()); // peer_id String length
    reg_bomb.extend_from_slice(&[b'a'; 7]);
    assert_eq!(reg_bomb.len(), 18);

    assert!(matches!(
        decode_frame_body_with_limit(&reg_bomb, MAX_UNADMITTED_FRAME_LEN),
        Err(ProtocolError::Serialization(_))
    ));
}

#[test]
fn parse_frame_len_with_limit_enforces_unadmitted_cap() {
    assert_eq!(
        parse_frame_len_with_limit(
            (MAX_UNADMITTED_FRAME_LEN as u32).to_be_bytes(),
            MAX_UNADMITTED_FRAME_LEN
        )
        .unwrap(),
        MAX_UNADMITTED_FRAME_LEN
    );
    assert!(matches!(
        parse_frame_len_with_limit(
            ((MAX_UNADMITTED_FRAME_LEN + 1) as u32).to_be_bytes(),
            MAX_UNADMITTED_FRAME_LEN
        ),
        Err(ProtocolError::Frame(_))
    ));
    assert!(matches!(
        parse_frame_len_with_limit((1024 * 1024u32).to_be_bytes(), MAX_UNADMITTED_FRAME_LEN),
        Err(ProtocolError::Frame(_))
    ));
}

#[test]
fn binary_activation_int8_sets_flag_quant_int8_and_decodes_legacy_planar() {
    let values = vec![1.0_f32, -2.0, 3.0, -4.0, 0.5, -0.5, 2.0, -1.0];
    let int8_payload = TensorPayload::from_int8_per_token(vec![1, 2, 4], &values).unwrap();
    let req = Message::ForwardRequest(ForwardRequest {
        session_id: SessionId(55),
        sequence_offset: SequenceOffset(3),
        layer_range: LayerRange { start: 0, end: 8 },
        activations: int8_payload.clone(),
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
        wire_dtype: Some(crate::WireDType::Int8PerToken),
        terminal_sample: None,
    });

    let chunks = encode_frame_chunks(&req).expect("encode ForwardRequestBin Int8");
    assert_eq!(chunks.len(), 2);
    // Last byte-offset 7 of the 40B ActivationHeader at the end of chunks[0] is flags.
    let hdr_start = chunks[0].len() - crate::ACTIVATION_HEADER_BYTES;
    assert_eq!(chunks[0][hdr_start + 7], crate::activation::FLAG_QUANT_INT8);

    let mut body_mut = bytes::BytesMut::from(&chunks[0][LEN_PREFIX_BYTES..]);
    body_mut.extend_from_slice(&chunks[1]);
    let decoded = decode_frame_body_bytes(body_mut.freeze()).unwrap();
    assert_eq!(decoded, req);

    // Simulate a legacy v1 peer sending unflagged (flags=0x00) planar Int8PerToken bytes
    let legacy_planar = crate::activation::encode_legacy_planar_int8_bytes(&values, 2, 4).unwrap();
    let mut legacy_body = bytes::BytesMut::from(&chunks[0][LEN_PREFIX_BYTES..hdr_start]);
    let mut legacy_hdr = chunks[0][hdr_start..].to_vec();
    legacy_hdr[7] = 0x00;
    legacy_body.extend_from_slice(&legacy_hdr);
    legacy_body.extend_from_slice(&legacy_planar);

    let legacy_decoded = decode_frame_body_bytes(legacy_body.freeze()).unwrap();
    if let Message::ForwardRequest(r) = legacy_decoded {
        let dec_vals = r.activations.to_int8_per_token_as_f32().unwrap();
        for (&o, &d) in values.iter().zip(dec_vals.iter()) {
            assert!((o - d).abs() < 0.05);
        }
    } else {
        panic!("expected ForwardRequest");
    }
}

#[test]
fn aswt_int8_and_fp16_prefill_23_tokens_and_single_token_decode_round_trip() {
    let reassemble = |chunks: Vec<bytes::Bytes>| -> bytes::Bytes {
        let mut body = bytes::BytesMut::from(&chunks[0][LEN_PREFIX_BYTES..]);
        for c in chunks.into_iter().skip(1) {
            body.extend_from_slice(&c);
        }
        body.freeze()
    };

    for (wire_dtype, is_int8) in [(WireDType::Int8PerToken, true), (WireDType::F16, false)] {
        let prefill_tokens: Vec<u32> = (100..123).collect();
        let prefill_req = Message::ForwardRequest(ForwardRequest {
            session_id: SessionId(23),
            sequence_offset: SequenceOffset(0),
            layer_range: LayerRange { start: 0, end: 12 },
            activations: TensorPayload::from_token_ids(&prefill_tokens),
            remaining_hops: vec![PipelineHop {
                peer_id: "stage-1".into(),
                listen_addr: "127.0.0.1:7778".into(),
                layer_range: LayerRange { start: 12, end: 28 },
            }],
            verify_draft_tokens: None,
            discard_output: true,
            repetition_penalty: 1.0,
            penalty_tokens: Vec::new(),
            draft_id: None,
            draft_probs: Vec::new(),
            adapter_id: None,
            early_exit_threshold: 1.0,
            grammar: None,
            prompt_token_len: 23,
            wire_dtype: Some(wire_dtype),
            terminal_sample: None,
        });
        let p_chunks = encode_frame_chunks(&prefill_req).unwrap();
        assert_eq!(
            decode_frame_body_bytes(reassemble(p_chunks)).unwrap(),
            prefill_req
        );

        for seq_len in [23usize, 1usize] {
            let vals: Vec<f32> = (0..(seq_len * 64))
                .map(|i| ((i % 17) as f32 - 8.0) * 0.125)
                .collect();
            let payload = if is_int8 {
                TensorPayload::from_int8_per_token(vec![1, seq_len as u32, 64], &vals).unwrap()
            } else {
                TensorPayload::from_f16(vec![1, seq_len as u32, 64], &vals)
            };
            let fwd_req = Message::ForwardRequest(ForwardRequest {
                session_id: SessionId(23),
                sequence_offset: SequenceOffset(if seq_len == 1 { 23 } else { 0 }),
                layer_range: LayerRange { start: 12, end: 28 },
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
                prompt_token_len: 23,
                wire_dtype: Some(wire_dtype),
                terminal_sample: None,
            });
            let req_chunks = encode_frame_chunks(&fwd_req).unwrap();
            assert_eq!(
                decode_frame_body_bytes(reassemble(req_chunks)).unwrap(),
                fwd_req
            );

            let fwd_resp = Message::ForwardResponse(ForwardResponse {
                session_id: SessionId(23),
                sequence_offset: SequenceOffset(0),
                layer_range: LayerRange { start: 0, end: 12 },
                activations: payload,
                compute_micros: 250,
                verification: None,
                early_exit: None,
                stage_kv_stored_bytes: 1024,
                stage_kv_fp16_bytes: 4096,
                stage_telemetry: vec![StageHopTelemetry {
                    peer_id: "073229d3".into(),
                    layer_range: LayerRange { start: 0, end: 12 },
                    compute_micros: 250,
                    downstream_network_micros: 0,
                    outbound_wire_dtype: Some(wire_dtype),
                    outbound_wire_bytes: 512,
                    retransmits: 3,
                    loss_rate: 0.025,
                    effective_mtu: 1360,
                    offload_h2d_ms: 1.75,
                    ram_offloaded_layers: 4,
                }],
                moe_telemetry: None,
                terminal_logprobs: Vec::new(),
            });
            let resp_chunks = encode_frame_chunks(&fwd_resp).unwrap();
            assert_eq!(
                decode_frame_body_bytes(reassemble(resp_chunks)).unwrap(),
                fwd_resp
            );
        }
    }
}

#[test]
fn truncated_forward_response_tag17_fails_closed_and_trailing_bytes_gives_diagnostic() {
    #[derive(Serialize)]
    struct TruncatedForwardResponseTag17 {
        session_id: SessionId,
        sequence_offset: SequenceOffset,
        layer_range: LayerRange,
        activations: TensorPayload,
        compute_micros: u64,
        verification: Option<VerificationResult>,
        early_exit: Option<EarlyExitDecision>,
        stage_kv_stored_bytes: u64,
        stage_kv_fp16_bytes: u64,
    }

    let truncated = TruncatedForwardResponseTag17 {
        session_id: SessionId(9),
        sequence_offset: SequenceOffset(0),
        layer_range: LayerRange { start: 0, end: 12 },
        activations: TensorPayload::new(vec![1, 0, 0], DataType::Fp32, Vec::new()),
        compute_micros: 321,
        verification: None,
        early_exit: None,
        stage_kv_stored_bytes: 128,
        stage_kv_fp16_bytes: 512,
    };
    // The 9-field shape above is a v6 `ForwardResponse` truncated right after
    // `stage_kv_fp16_bytes`. It used to be accepted as a "legacy tag 17" frame with
    // empty `stage_telemetry` / `moe_telemetry` / `terminal_logprobs`; it must now be a
    // hard decode error.
    let mut truncated_body = Vec::new();
    truncated_body.push(WIRE_VERSION);
    truncated_body.push(MessageType::ForwardResponse as u8);
    codec()
        .serialize_into(&mut truncated_body, &truncated)
        .unwrap();
    assert!(
        matches!(
            decode_frame_body(&truncated_body),
            Err(ProtocolError::Serialization(_))
        ),
        "a truncated v6 tag 17 ForwardResponse must not decode with empty telemetry"
    );

    let raw_f16 = TensorPayload::from_f16(vec![1, 1, 2], &[1.0, 2.0]);
    let mut ctrl_bytes = codec()
        .serialize(&ForwardResponseControlV5Ext4 {
            session_id: SessionId(9),
            sequence_offset: SequenceOffset(0),
            layer_range: LayerRange { start: 0, end: 12 },
            compute_micros: 100,
            verification: &None,
            early_exit: None,
            stage_kv_stored_bytes: 0,
            stage_kv_fp16_bytes: 0,
            scale_factors: &None,
            block_size: None,
            stage_telemetry: &[],
            moe_telemetry: None,
            terminal_logprobs: &[],
        })
        .unwrap();
    ctrl_bytes.extend_from_slice(&[0xAA, 0xBB, 0xCC]);
    let hdr = ActivationHeader::from_payload(SessionId(9), &raw_f16).unwrap();
    let mut bad_body = bytes::BytesMut::new();
    bad_body.put_u8(WIRE_VERSION);
    bad_body.put_u8(MessageType::ForwardResponseBin as u8);
    bad_body.put_u32_le(ctrl_bytes.len() as u32);
    bad_body.extend_from_slice(&ctrl_bytes);
    hdr.encode_into(&mut bad_body);
    bad_body.extend_from_slice(&raw_f16.data);

    let err = decode_frame_body_bytes(bad_body.freeze()).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("Slice had bytes remaining after deserialization")
            && msg.contains("peer binary"),
        "expected clear diagnostic for trailing bytes, got: {msg}"
    );
}

#[test]
fn forward_request_bin_and_verify_batch_request_bin_reject_trailing_bytes() {
    let raw_f16 = TensorPayload::from_f16(vec![1, 1, 2], &[1.0, -2.0]);
    let hdr = ActivationHeader::from_payload(SessionId(42), &raw_f16).unwrap();

    // ForwardRequestBin with trailing extension bytes appended to
    // ForwardRequestControlV5Ext (the only control layout the encoder emits).
    let mut fwd_ctrl = codec()
        .serialize(&ForwardRequestControlV5Ext {
            session_id: SessionId(42),
            sequence_offset: SequenceOffset(7),
            layer_range: LayerRange { start: 0, end: 8 },
            remaining_hops: &[],
            verify_draft_tokens: &None,
            discard_output: false,
            repetition_penalty: 1.0,
            penalty_tokens: &[],
            draft_id: None,
            draft_probs: &[],
            adapter_id: &None,
            early_exit_threshold: 1.0,
            grammar: &None,
            prompt_token_len: 7,
            wire_dtype: None,
            scale_factors: &None,
            block_size: None,
            terminal_sample: &None,
        })
        .unwrap();
    // Simulate trailing bytes appended to the control header.
    fwd_ctrl.extend_from_slice(&[0x01, 0x2A, 0x00, 0x00, 0x00]);

    let mut fwd_body = bytes::BytesMut::new();
    fwd_body.put_u8(WIRE_VERSION);
    fwd_body.put_u8(MessageType::ForwardRequestBin as u8);
    fwd_body.put_u32_le(fwd_ctrl.len() as u32);
    fwd_body.extend_from_slice(&fwd_ctrl);
    hdr.encode_into(&mut fwd_body);
    fwd_body.extend_from_slice(&raw_f16.data);

    let err_fwd = decode_frame_body_bytes(fwd_body.freeze())
        .expect_err("ForwardRequestBin must reject trailing bytes");
    assert!(
        matches!(err_fwd, ProtocolError::Serialization(ref msg) if msg.contains("Slice had bytes remaining")),
        "expected trailing-bytes Serialization error, got {err_fwd:?}"
    );

    // VerifyBatchRequestBin with trailing extension bytes appended to VerifyBatchRequestControl.
    let batch = SpeculativeBatch {
        tokens: vec![11, 22],
        session_id: SessionId(42),
        sequence_offset: 7,
    };
    let mut verify_ctrl = codec()
        .serialize(&VerifyBatchRequestControl {
            batch: &batch,
            repetition_penalty: 1.0,
            penalty_tokens: &[],
            adapter_id: &None,
            grammar: &None,
            prompt_token_len: 7,
            scale_factors: &None,
            block_size: None,
        })
        .unwrap();
    verify_ctrl.extend_from_slice(&[0x01, 0x7F]);

    let mut verify_body = bytes::BytesMut::new();
    verify_body.put_u8(WIRE_VERSION);
    verify_body.put_u8(MessageType::VerifyBatchRequestBin as u8);
    verify_body.put_u32_le(verify_ctrl.len() as u32);
    verify_body.extend_from_slice(&verify_ctrl);
    hdr.encode_into(&mut verify_body);
    verify_body.extend_from_slice(&raw_f16.data);

    let err_verify = decode_frame_body_bytes(verify_body.freeze())
        .expect_err("VerifyBatchRequestBin must reject trailing bytes");
    assert!(
        matches!(err_verify, ProtocolError::Serialization(ref msg) if msg.contains("Slice had bytes remaining")),
        "expected trailing-bytes Serialization error, got {err_verify:?}"
    );

    // Truncated control slice must still fail cleanly with Serialization error.
    let mut truncated = bytes::BytesMut::new();
    truncated.put_u8(WIRE_VERSION);
    truncated.put_u8(MessageType::ForwardRequestBin as u8);
    truncated.put_u32_le(4);
    truncated.extend_from_slice(&[0x01, 0x02, 0x03, 0x04]);
    hdr.encode_into(&mut truncated);
    truncated.extend_from_slice(&raw_f16.data);
    assert!(matches!(
        decode_frame_body_bytes(truncated.freeze()),
        Err(ProtocolError::Serialization(_))
    ));
}

#[test]
fn binary_activation_frames_reject_truncated_and_trailing_garbage() {
    let raw_f16 = TensorPayload::from_f16(vec![1, 1, 2], &[1.0, -1.0]);

    let check = |msg: Message, tag: MessageType| {
        let chunks = encode_frame_chunks(&msg).unwrap();
        assert_eq!(
            chunks.len(),
            2,
            "{tag:?}: expected control + payload chunks"
        );
        let head = &chunks[0][LEN_PREFIX_BYTES..];
        assert_eq!(head[1], tag as u8);
        let ctrl_len = u32::from_le_bytes(head[2..6].try_into().unwrap()) as usize;
        let ctrl = &head[6..6 + ctrl_len];
        let hdr_bytes = &head[6 + ctrl_len..];
        let data = &chunks[1];
        let body = |ctrl: &[u8], hdr_bytes: &[u8], data: &[u8]| -> bytes::Bytes {
            let mut out = bytes::BytesMut::new();
            out.put_u8(WIRE_VERSION);
            out.put_u8(tag as u8);
            out.put_u32_le(ctrl.len() as u32);
            out.extend_from_slice(ctrl);
            out.extend_from_slice(hdr_bytes);
            out.extend_from_slice(data);
            out.freeze()
        };

        // Sanity: the untouched frame decodes.
        assert_eq!(
            decode_frame_body_bytes(body(ctrl, hdr_bytes, data)).unwrap(),
            msg
        );

        // Truncated control block: exact-consumption decode fails closed.
        assert!(
            matches!(
                decode_frame_body_bytes(body(&ctrl[..ctrl.len() - 1], hdr_bytes, data)),
                Err(ProtocolError::Serialization(_))
            ),
            "{tag:?}: truncated control block must fail closed"
        );

        // One trailing garbage byte inside the control block: same.
        let mut ctrl_plus = ctrl.to_vec();
        ctrl_plus.push(0xAA);
        assert!(
            matches!(
                decode_frame_body_bytes(body(&ctrl_plus, hdr_bytes, data)),
                Err(ProtocolError::Serialization(_))
            ),
            "{tag:?}: trailing byte in control block must fail closed"
        );

        // Trailing garbage after the tensor payload: exact frame-length check.
        let mut data_plus = data.to_vec();
        data_plus.push(0x00);
        assert!(
            matches!(
                decode_frame_body_bytes(body(ctrl, hdr_bytes, &data_plus)),
                Err(ProtocolError::Frame(_))
            ),
            "{tag:?}: trailing byte after payload must fail closed"
        );

        // Truncated tensor payload: same.
        assert!(
            matches!(
                decode_frame_body_bytes(body(ctrl, hdr_bytes, &data[..data.len() - 1])),
                Err(ProtocolError::Frame(_))
            ),
            "{tag:?}: truncated payload must fail closed"
        );
    };

    check(
        Message::ForwardRequest(ForwardRequest {
            session_id: SessionId(31),
            sequence_offset: SequenceOffset(2),
            layer_range: LayerRange { start: 0, end: 8 },
            activations: raw_f16.clone(),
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
            prompt_token_len: 2,
            wire_dtype: Some(WireDType::F16),
            terminal_sample: None,
        }),
        MessageType::ForwardRequestBin,
    );
    check(
        Message::ForwardResponse(ForwardResponse {
            session_id: SessionId(31),
            sequence_offset: SequenceOffset(2),
            layer_range: LayerRange { start: 8, end: 16 },
            activations: raw_f16.clone(),
            compute_micros: 100,
            verification: None,
            early_exit: None,
            stage_kv_stored_bytes: 0,
            stage_kv_fp16_bytes: 0,
            stage_telemetry: Vec::new(),
            moe_telemetry: None,
            terminal_logprobs: Vec::new(),
        }),
        MessageType::ForwardResponseBin,
    );
    check(
        Message::VerifyBatchRequest(VerifyBatchRequest {
            batch: SpeculativeBatch {
                tokens: vec![1, 2],
                session_id: SessionId(31),
                sequence_offset: 2,
            },
            activations: raw_f16,
            repetition_penalty: 1.0,
            penalty_tokens: Vec::new(),
            adapter_id: None,
            grammar: None,
            prompt_token_len: 2,
        }),
        MessageType::VerifyBatchRequestBin,
    );
}

#[test]
fn verify_batch_request_bin_rejects_empty_oversized_and_overflow_offsets() {
    let raw_f16 = TensorPayload::from_f16(vec![1, 2, 4], &[1.0_f32; 8]).with_sequence_offset(3);

    // Empty tokens -> rejected
    let empty_req = Message::VerifyBatchRequest(VerifyBatchRequest {
        batch: SpeculativeBatch {
            tokens: Vec::new(),
            session_id: SessionId(1),
            sequence_offset: 3,
        },
        activations: raw_f16.clone(),
        repetition_penalty: 1.0,
        penalty_tokens: Vec::new(),
        adapter_id: None,
        grammar: None,
        prompt_token_len: 0,
    });
    let empty_bytes = encode_frame_bytes(&empty_req).unwrap();
    assert!(matches!(
        decode_frame_body_bytes(empty_bytes.slice(LEN_PREFIX_BYTES..)),
        Err(ProtocolError::Frame(_))
    ));

    // Oversized tokens (> MAX_VERIFY_BATCH_TOKENS) -> rejected
    let big_req = Message::VerifyBatchRequest(VerifyBatchRequest {
        batch: SpeculativeBatch {
            tokens: vec![1; MAX_VERIFY_BATCH_TOKENS + 1],
            session_id: SessionId(1),
            sequence_offset: 3,
        },
        activations: raw_f16.clone(),
        repetition_penalty: 1.0,
        penalty_tokens: Vec::new(),
        adapter_id: None,
        grammar: None,
        prompt_token_len: 0,
    });
    let big_bytes = encode_frame_bytes(&big_req).unwrap();
    assert!(matches!(
        decode_frame_body_bytes(big_bytes.slice(LEN_PREFIX_BYTES..)),
        Err(ProtocolError::Frame(_))
    ));

    // sequence_offset + seq_len overflow -> rejected
    let overflow_req = Message::VerifyBatchRequest(VerifyBatchRequest {
        batch: SpeculativeBatch {
            tokens: vec![1, 2],
            session_id: SessionId(1),
            sequence_offset: u32::MAX,
        },
        activations: raw_f16,
        repetition_penalty: 1.0,
        penalty_tokens: Vec::new(),
        adapter_id: None,
        grammar: None,
        prompt_token_len: 0,
    });
    let overflow_bytes = encode_frame_bytes(&overflow_req).unwrap();
    assert!(matches!(
        decode_frame_body_bytes(overflow_bytes.slice(LEN_PREFIX_BYTES..)),
        Err(ProtocolError::Frame(_))
    ));
}

#[test]
fn truncated_v6_get_cluster_assignment_request_and_cluster_assignment_response_fail_closed() {
    #[derive(Serialize)]
    struct TruncatedGetClusterAssignmentRequest {
        peer_id: crate::PeerId,
        allocation_request: crate::AllocationRequest,
        hardware: crate::WorkerHardwareTelemetry,
        link_rtt_ms: Option<f32>,
        total_layers_hint: Option<u16>,
        model_hash: Option<String>,
        currently_loaded_range: Option<LayerRange>,
    }
    let req_truncated = TruncatedGetClusterAssignmentRequest {
        peer_id: "p1".into(),
        allocation_request: crate::AllocationRequest::Auto,
        hardware: crate::WorkerHardwareTelemetry::default(),
        link_rtt_ms: Some(3.0),
        total_layers_hint: Some(48),
        model_hash: Some("qwen3".into()),
        currently_loaded_range: None,
    };
    let mut req_body = vec![WIRE_VERSION, MessageType::GetClusterAssignmentRequest as u8];
    req_body.extend_from_slice(&codec().serialize(&req_truncated).unwrap());
    // `req_truncated` is a v6 `GetClusterAssignmentRequest` truncated right before
    // `model_spec_hint`. The removed 7-field fallback used to accept it and re-materialise
    // `model_spec_hint: None`, letting the planner assign against the wrong model spec.
    assert!(
        matches!(
            decode_frame_body(&req_body),
            Err(ProtocolError::Serialization(_))
        ),
        "a truncated v6 GetClusterAssignmentRequest must fail closed"
    );

    #[derive(Serialize)]
    struct LegacyPeerLayerAssignment {
        peer_id: crate::PeerId,
        mode: crate::AssignmentMode,
        range: Option<LayerRange>,
        recommended_spillover: crate::SpilloverPolicy,
        recommended_ram_offload_mb: u64,
        standby_reason: Option<String>,
    }
    #[derive(Serialize)]
    struct LegacyClusterAssignmentResponse {
        gateway_boot_id: String,
        plan_epoch: u64,
        planner_state: crate::PlannerState,
        total_layers: u16,
        model_hash: String,
        assignment: Option<LegacyPeerLayerAssignment>,
        reason: String,
        retry_after_ms: u64,
        layer_overlaps: Vec<crate::LayerOverlap>,
    }
    let resp_legacy = LegacyClusterAssignmentResponse {
        gateway_boot_id: "boot-1".into(),
        plan_epoch: 2,
        planner_state: crate::PlannerState::Converged,
        total_layers: 48,
        model_hash: "qwen3".into(),
        assignment: Some(LegacyPeerLayerAssignment {
            peer_id: "p1".into(),
            mode: crate::AssignmentMode::Standby,
            range: None,
            recommended_spillover: crate::SpilloverPolicy::GpuPreferred,
            recommended_ram_offload_mb: 0,
            standby_reason: Some("hurts_serial_latency".into()),
        }),
        reason: "converged".into(),
        retry_after_ms: 0,
        layer_overlaps: Vec::new(),
    };
    let mut resp_body = vec![WIRE_VERSION, MessageType::ClusterAssignmentResponse as u8];
    resp_body.extend_from_slice(&codec().serialize(&resp_legacy).unwrap());
    // No legacy fallback for `ClusterAssignmentResponse` under `WIRE_VERSION = 6`: the
    // old V1 decoder would have re-materialised `wire_quant: None` plus
    // `expected_shard_roots: Vec::new()`, silently dropping the coordinator's pins.
    assert!(
        decode_frame_body(&resp_body).is_err(),
        "a v6-tagged legacy/truncated ClusterAssignmentResponse must fail closed"
    );
}

#[test]
fn truncated_v6_peer_register_and_heartbeat_fail_closed() {
    #[derive(Serialize)]
    struct TruncatedLoadMetrics {
        cpu_load_pct: f32,
        ram_used_mb: u32,
        active_sessions: u32,
        tokens_per_sec: f32,
        queue_depth: u32,
        rolling_tok_per_sec: f32,
        kv_compressed_bytes: u64,
        kv_fp16_equiv_bytes: u64,
        forward_steps_total: u64,
        tokens_processed_total: u64,
        kv_quant_mode: crate::KvQuantMode,
        kv_compression_ratio: f32,
        kv_saved_bytes: u64,
    }
    let truncated_load = TruncatedLoadMetrics {
        cpu_load_pct: 12.5,
        ram_used_mb: 512,
        active_sessions: 1,
        tokens_per_sec: 10.0,
        queue_depth: 0,
        rolling_tok_per_sec: 10.0,
        kv_compressed_bytes: 0,
        kv_fp16_equiv_bytes: 0,
        forward_steps_total: 1,
        tokens_processed_total: 5,
        kv_quant_mode: crate::KvQuantMode::Fp16,
        kv_compression_ratio: 1.0,
        kv_saved_bytes: 0,
    };
    #[derive(Serialize)]
    struct TruncatedPeerRegisterV2<'a> {
        capability: PeerCapability,
        role: NodeRole,
        load: &'a TruncatedLoadMetrics,
        knowledge: Option<PublishCentroids>,
        admission: Option<AdmissionProof>,
        kv_prefix_bloom: Vec<u64>,
        kv_block_tokens: u16,
        allocation_request: crate::AllocationRequest,
        hardware: Option<crate::WorkerHardwareTelemetry>,
        link_rtt_ms: Option<f32>,
    }
    let reg_v2 = TruncatedPeerRegisterV2 {
        capability: capability(),
        role: NodeRole::ComputeWorker,
        load: &truncated_load,
        knowledge: None,
        admission: None,
        kv_prefix_bloom: Vec::new(),
        kv_block_tokens: 0,
        allocation_request: crate::AllocationRequest::Auto,
        hardware: None,
        link_rtt_ms: Some(1.5),
    };
    let mut reg_body = vec![WIRE_VERSION, MessageType::PeerRegister as u8];
    reg_body.extend_from_slice(&codec().serialize(&reg_v2).unwrap());
    // `reg_v2` is a v6 `PeerRegister` truncated to the pre-v6 layout (13-field
    // `LoadMetrics`, no `wire_quant`). The removed fallbacks used to accept it and hand
    // back `wire_quant: None` plus zeroed `process_rss_mb`/`process_commit_mb`/
    // `host_ram_used_mb`; the shortest fallback additionally forced
    // `allocation_request: Auto` and dropped `hardware`/`link_rtt_ms`.
    assert!(
        matches!(
            decode_frame_body(&reg_body),
            Err(ProtocolError::Serialization(_))
        ),
        "a truncated v6 PeerRegister must fail closed"
    );

    #[derive(Serialize)]
    struct TruncatedPeerHeartbeatV2<'a> {
        capability: PeerCapability,
        load: &'a TruncatedLoadMetrics,
        kv_prefix_bloom: Vec<u64>,
        kv_block_tokens: u16,
        hardware: Option<crate::WorkerHardwareTelemetry>,
        link_rtt_ms: Option<f32>,
    }
    let hb_v2 = TruncatedPeerHeartbeatV2 {
        capability: capability(),
        load: &truncated_load,
        kv_prefix_bloom: Vec::new(),
        kv_block_tokens: 0,
        hardware: None,
        link_rtt_ms: Some(2.0),
    };
    let mut hb_body = vec![WIRE_VERSION, MessageType::PeerHeartbeat as u8];
    hb_body.extend_from_slice(&codec().serialize(&hb_v2).unwrap());
    assert!(
        matches!(
            decode_frame_body(&hb_body),
            Err(ProtocolError::Serialization(_))
        ),
        "a truncated v6 PeerHeartbeat must fail closed"
    );

    // The complete v6 frames still round-trip with `allocation_request`, `hardware`,
    // `link_rtt_ms` and `wire_quant` intact.
    let full_reg = Message::PeerRegister(PeerRegister {
        admission: None,
        capability: capability(),
        role: NodeRole::ComputeWorker,
        load: LoadMetrics {
            ram_used_mb: 512,
            process_rss_mb: 1450,
            process_commit_mb: 1620,
            host_ram_used_mb: 9800,
            ..LoadMetrics::default()
        },
        knowledge: None,
        kv_prefix_bloom: vec![0xABCD; 16],
        kv_block_tokens: 16,
        allocation_request: crate::AllocationRequest::Manual { start: 0, end: 8 },
        hardware: Some(crate::WorkerHardwareTelemetry::default()),
        link_rtt_ms: Some(1.5),
        wire_quant: Some(crate::WireQuantMode::Int8),
    });
    let decoded_reg = decode_frame(&encode_frame(&full_reg).unwrap()).unwrap();
    assert_eq!(decoded_reg, full_reg);
    if let Message::PeerRegister(r) = decoded_reg {
        assert_eq!(r.load.process_rss_mb, 1450);
        assert_eq!(
            r.allocation_request,
            crate::AllocationRequest::Manual { start: 0, end: 8 }
        );
        assert!(r.hardware.is_some());
        assert_eq!(r.link_rtt_ms, Some(1.5));
        assert_eq!(r.wire_quant, Some(crate::WireQuantMode::Int8));
    }

    // Trailing garbage / one-byte truncation on the complete payload must fail closed
    // (bincode `reject_trailing_bytes` requires exact slice consumption).
    let reg_body = encode_frame(&full_reg).unwrap()[LEN_PREFIX_BYTES..].to_vec();
    let mut reg_padded = reg_body.clone();
    reg_padded.push(0x00);
    assert!(
        matches!(
            decode_frame_body(&reg_padded),
            Err(ProtocolError::Serialization(_))
        ),
        "a v6 PeerRegister with a trailing garbage byte must fail closed"
    );
    assert!(
        matches!(
            decode_frame_body(&reg_body[..reg_body.len() - 1]),
            Err(ProtocolError::Serialization(_))
        ),
        "a one-byte-truncated v6 PeerRegister must fail closed"
    );

    let full_hb = Message::PeerHeartbeat(PeerHeartbeat {
        capability: capability(),
        load: LoadMetrics {
            ram_used_mb: 512,
            process_rss_mb: 1450,
            process_commit_mb: 1620,
            host_ram_used_mb: 9800,
            ..LoadMetrics::default()
        },
        kv_prefix_bloom: vec![0x1234; 16],
        kv_block_tokens: 16,
        hardware: Some(crate::WorkerHardwareTelemetry::default()),
        link_rtt_ms: Some(2.0),
    });
    let decoded_hb = decode_frame(&encode_frame(&full_hb).unwrap()).unwrap();
    assert_eq!(decoded_hb, full_hb);
    if let Message::PeerHeartbeat(hb) = decoded_hb {
        assert_eq!(hb.load.process_rss_mb, 1450);
        assert!(hb.hardware.is_some());
        assert_eq!(hb.link_rtt_ms, Some(2.0));
    }

    let hb_body = encode_frame(&full_hb).unwrap()[LEN_PREFIX_BYTES..].to_vec();
    let mut hb_padded = hb_body.clone();
    hb_padded.push(0x00);
    assert!(
        matches!(
            decode_frame_body(&hb_padded),
            Err(ProtocolError::Serialization(_))
        ),
        "a v6 PeerHeartbeat with a trailing garbage byte must fail closed"
    );
    assert!(
        matches!(
            decode_frame_body(&hb_body[..hb_body.len() - 1]),
            Err(ProtocolError::Serialization(_))
        ),
        "a one-byte-truncated v6 PeerHeartbeat must fail closed"
    );
}

#[test]
fn truncated_v6_register_ack_and_cluster_assignment_responses_fail_closed() {
    use bincode::Options;
    let codec = || {
        bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_little_endian()
            .reject_trailing_bytes()
    };

    #[derive(Serialize)]
    struct TruncatedRegisterAck {
        accepted: bool,
        reason: String,
        self_record: Option<PeerRecord>,
        peers: Vec<PeerRecord>,
    }

    let ack_truncated = TruncatedRegisterAck {
        accepted: true,
        reason: "ok".into(),
        self_record: Some(record()),
        peers: vec![record()],
    };
    // `ack_truncated` is a v6 `RegisterAck` truncated right before `wire_quant`. The
    // removed fallback used to accept it and hand back `wire_quant: None`, silently
    // dropping the quant policy the coordinator enforces.
    let mut ack_body = vec![WIRE_VERSION, MessageType::RegisterAck as u8];
    ack_body.extend_from_slice(&codec().serialize(&ack_truncated).unwrap());
    assert!(
        matches!(
            decode_frame_body(&ack_body),
            Err(ProtocolError::Serialization(_))
        ),
        "a truncated v6 RegisterAck must not decode as wire_quant: None"
    );

    #[derive(Serialize)]
    struct LegacyClusterAssignmentResponseV2 {
        gateway_boot_id: String,
        plan_epoch: u64,
        planner_state: crate::PlannerState,
        total_layers: u16,
        model_hash: String,
        assignment: Option<crate::PeerLayerAssignment>,
        reason: String,
        retry_after_ms: u64,
        layer_overlaps: Vec<crate::LayerOverlap>,
        overlapping_layer_count: u16,
        objective: crate::AllocationObjective,
    }
    let resp_v2 = LegacyClusterAssignmentResponseV2 {
        gateway_boot_id: "boot-v2".into(),
        plan_epoch: 3,
        planner_state: crate::PlannerState::Converged,
        total_layers: 28,
        model_hash: "qwen@abc".into(),
        assignment: None,
        reason: "converged".into(),
        retry_after_ms: 0,
        layer_overlaps: Vec::new(),
        overlapping_layer_count: 0,
        objective: crate::AllocationObjective::Latency,
    };
    // `resp_v2` is byte-identical to a `WIRE_VERSION = 6` `ClusterAssignmentResponse`
    // truncated right after `objective` (i.e. dropping `wire_quant` and
    // `expected_shard_roots`). The removed legacy fallback used to accept it and hand
    // back an *unpinned* response (`expected_shard_roots == []`), so it must now be a
    // hard decode error.
    let mut resp_body = vec![WIRE_VERSION, MessageType::ClusterAssignmentResponse as u8];
    resp_body.extend_from_slice(&codec().serialize(&resp_v2).unwrap());
    assert!(
        decode_frame_body(&resp_body).is_err(),
        "a truncated v6 ClusterAssignmentResponse must not decode as unpinned"
    );

    // The same response with `wire_quant` + pins present still round-trips.
    let full_v6 = Message::ClusterAssignmentResponse(ClusterAssignmentResponse {
        gateway_boot_id: "boot-v2".into(),
        plan_epoch: 3,
        planner_state: crate::PlannerState::Converged,
        total_layers: 28,
        model_hash: "qwen@abc".into(),
        assignment: None,
        reason: "converged".into(),
        retry_after_ms: 0,
        layer_overlaps: Vec::new(),
        overlapping_layer_count: 0,
        objective: crate::AllocationObjective::Latency,
        wire_quant: Some(crate::WireQuantMode::Int8),
        expected_shard_roots: vec![crate::ShardRootPin {
            shard_name: "model-00001-of-00002.safetensors".into(),
            total_bytes: 4096,
            root_blake3: [3u8; 32],
        }],
    });
    let decoded = decode_frame(&encode_frame(&full_v6).unwrap()).unwrap();
    assert_eq!(decoded, full_v6);

    // Round-trip new RegisterAck and PeerRegister with wire_quant = Some(Int8).
    let ack_new = Message::RegisterAck(RegisterAck {
        accepted: true,
        reason: "ok".into(),
        self_record: None,
        peers: vec![],
        wire_quant: Some(crate::WireQuantMode::Int8),
    });
    let encoded = encode_frame(&ack_new).unwrap();
    let decoded = decode_frame(&encoded).unwrap();
    assert_eq!(decoded, ack_new);
}

#[test]
fn terminal_sampling_forward_request_and_response_round_trip() {
    let sample_params = TerminalSampleParams {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 40,
        seed: 0xDEAD_BEEF_CAFE_BABE,
        top_logprobs: Some(3),
    };
    let req = Message::ForwardRequest(ForwardRequest {
        session_id: SessionId(7),
        sequence_offset: SequenceOffset(12),
        layer_range: LayerRange { start: 0, end: 16 },
        activations: TensorPayload::from_token_ids(&[42]),
        remaining_hops: Vec::new(),
        verify_draft_tokens: None,
        discard_output: false,
        repetition_penalty: 1.1,
        penalty_tokens: vec![1, 2, 3],
        draft_id: Some(DraftId(9)),
        draft_probs: Vec::new(),
        adapter_id: None,
        early_exit_threshold: 1.0,
        grammar: None,
        prompt_token_len: 10,
        wire_dtype: Some(WireDType::Int8PerToken),
        terminal_sample: Some(sample_params.clone()),
    });
    let encoded = encode_frame(&req).unwrap();
    let decoded = decode_frame(&encoded).unwrap();
    assert_eq!(decoded, req);

    let resp = Message::ForwardResponse(ForwardResponse {
        session_id: SessionId(7),
        sequence_offset: SequenceOffset(12),
        layer_range: LayerRange { start: 16, end: 32 },
        activations: TensorPayload::new(vec![1, 0, 0], DataType::Fp32, Vec::new()),
        compute_micros: 1200,
        verification: Some(VerificationResult {
            accepted_count: 0,
            batch_size: 0,
            correction_token: Some(99),
            output_activations: None,
        }),
        early_exit: None,
        stage_kv_stored_bytes: 1024,
        stage_kv_fp16_bytes: 2048,
        stage_telemetry: vec![StageHopTelemetry {
            peer_id: "p1".into(),
            layer_range: LayerRange { start: 16, end: 32 },
            compute_micros: 1200,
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
        terminal_logprobs: vec![
            TokenLogprob {
                token_id: 99,
                logprob: -0.15,
            },
            TokenLogprob {
                token_id: 42,
                logprob: -2.3,
            },
        ],
    });
    let resp_encoded = encode_frame(&resp).unwrap();
    let resp_decoded = decode_frame(&resp_encoded).unwrap();
    assert_eq!(resp_decoded, resp);
}
