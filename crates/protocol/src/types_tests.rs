use super::*;
use crate::MAX_WIRE_SEQ_LEN;

#[test]
fn test_layer_range_contains() {
    let range = LayerRange::new(8, 16).unwrap();
    assert!(range.contains(8));
    assert!(range.contains(15));
    assert!(!range.contains(7));
    assert!(!range.contains(16));
}

#[test]
fn test_layer_range_layer_count() {
    let range = LayerRange::new(0, 32).unwrap();
    assert_eq!(range.layer_count(), 32);
}

#[test]
fn test_tensor_payload_total_elements() {
    let payload = TensorPayload::new(vec![2, 512, 4096], DataType::Fp32, vec![]);
    assert_eq!(payload.total_elements(), 2 * 512 * 4096);
}

#[test]
fn test_tensor_payload_validation_rejects_bad_rank_overflow_and_bounds() {
    // Rank > 4 rejected
    assert!(matches!(
        TensorPayload::try_new(vec![1, 1, 1, 1, 1], DataType::Fp32, vec![0u8; 4]),
        Err(ProtocolError::InvalidActivation(_))
    ));
    assert!(matches!(
        TensorPayload::try_from_f32(vec![1, 1, 1, 1, 1], &[1.0]),
        Err(ProtocolError::InvalidActivation(_))
    ));
    assert!(matches!(
        TensorPayload::from_bf16(vec![1, 1, 1, 1, 1], &[1.0]),
        Err(ProtocolError::InvalidActivation(_))
    ));
    assert!(matches!(
        TensorPayload::from_int8_per_token(vec![1, 1, 1, 1, 1], &[1.0]),
        Err(ProtocolError::InvalidActivation(_))
    ));

    // Shape product overflow rejected cleanly without wraparound
    let overflow_payload = TensorPayload::new(vec![2, u32::MAX, u32::MAX], DataType::Fp32, vec![]);
    assert!(matches!(
        overflow_payload.checked_total_elements(),
        Err(ProtocolError::InvalidActivation(_))
    ));
    assert!(overflow_payload.to_f32().is_err());

    // Sequence offset + seq_len exceeding max_context_len rejected
    let valid_wire = TensorPayload::try_from_f32(vec![1, 4, 2], &[0.5; 8])
        .unwrap()
        .with_sequence_offset(MAX_WIRE_SEQ_LEN - 2);
    assert!(matches!(
        valid_wire.validate_activation(MAX_WIRE_SEQ_LEN, true),
        Err(ProtocolError::InvalidActivation(_))
    ));
    assert_eq!(
        valid_wire
            .clone()
            .with_sequence_offset(MAX_WIRE_SEQ_LEN - 4)
            .validate_activation(MAX_WIRE_SEQ_LEN, true)
            .unwrap(),
        4
    );

    // Mismatched payload byte length rejected on decode and validate_activation
    let bad_len = TensorPayload::new(vec![1, 2, 2], DataType::Fp32, vec![0u8; 4]);
    assert!(matches!(
        bad_len.validate_activation(MAX_WIRE_SEQ_LEN, true),
        Err(ProtocolError::InvalidActivation(_))
    ));
    assert!(bad_len.to_f32().is_err());
}

#[test]
fn work_receipt_signature_verification_round_trip() {
    let signing = SigningKey::from_bytes(&[7u8; 32]);
    let verify = signing.verifying_key();
    let mut receipt = WorkReceipt::unsigned(
        "peer-a".to_string(),
        SessionId(9),
        LayerRange { start: 8, end: 16 },
        4,
        1_700_000,
    );
    receipt.sign(&signing);
    assert!(receipt.verify(&verify));

    let mut tampered = receipt.clone();
    tampered.verified_tokens += 1;
    assert!(!tampered.verify(&verify));
}

#[test]
fn kv_compass_chain_hashes_and_bloom_filter_round_trip() {
    let tokens: Vec<u32> = (10..50).collect();
    let hashes = compute_kv_block_chain_hashes(0xDEAD_BEEF, 16, &tokens);
    assert_eq!(hashes.len(), 2);

    let bloom = kv_bloom_from_hashes(&hashes);
    assert_eq!(bloom.len(), KV_COMPASS_BLOOM_WORDS);
    assert!(kv_bloom_contains(&bloom, hashes[0]));
    assert!(kv_bloom_contains(&bloom, hashes[1]));
    assert!(!kv_bloom_contains(&[], hashes[0]));
    assert!(kv_bloom_from_hashes(&[]).is_empty());

    // Different vocab fingerprint changes chain hashes cleanly.
    let other = compute_kv_block_chain_hashes(0x1234, 16, &tokens);
    assert_ne!(other, hashes);
}

fn sample_peer_capability(available_vram_mb: u32) -> PeerCapability {
    PeerCapability {
        peer_id: "peer-1".to_string(),
        available_ram_mb: 8192,
        available_vram_mb,
        compute_score: 10.0,
        rtt_bucket_ms: 2,
        layer_range: LayerRange { start: 0, end: 8 },
        quantization_capable: true,
        uptime_pct: 100.0,
        execution_mode: ExecutionMode::TensorSlice,
        listen_addr: "127.0.0.1:4001".to_string(),
        vocab_fingerprint: 1,
        answers_subqueries: false,
        token_input: true,
        total_layers: Some(28),
        advertised_models: vec!["qwen2.5-coder-1.5b".to_string()],
        specialization: ComputeSpecialization::Balanced,
        advertised_adapters: Vec::new(),
        activation_wire_version: 1,
        build_sha: None,
        compiled_backends: Vec::new(),
    }
}

#[test]
fn peer_capability_compute_class_distinguishes_gpu_from_cpu_only_workers() {
    let gpu_peer = sample_peer_capability(6144);
    let cpu_peer = sample_peer_capability(0);

    assert_eq!(gpu_peer.compute_class(), ComputeClass::Gpu);
    assert_eq!(cpu_peer.compute_class(), ComputeClass::Cpu);
    assert_ne!(ComputeClass::Gpu, ComputeClass::Cpu);
}

#[test]
fn spillover_policy_round_trips_all_cli_and_env_slugs() {
    assert_eq!(SpilloverPolicy::default(), SpilloverPolicy::GpuPreferred);

    for (input, expected, canonical) in [
        (
            "gpu-preferred",
            SpilloverPolicy::GpuPreferred,
            "gpu-preferred",
        ),
        ("DEFAULT", SpilloverPolicy::GpuPreferred, "gpu-preferred"),
        (
            "  gpu_preferred ",
            SpilloverPolicy::GpuPreferred,
            "gpu-preferred",
        ),
        (
            "allow-cpu",
            SpilloverPolicy::AllowCpuHotPath,
            "allow-cpu-hot-path",
        ),
        (
            "allow-cpu-hot-path",
            SpilloverPolicy::AllowCpuHotPath,
            "allow-cpu-hot-path",
        ),
        (
            "ALL",
            SpilloverPolicy::AllowCpuHotPath,
            "allow-cpu-hot-path",
        ),
        ("gpu-only", SpilloverPolicy::GpuOnly, "gpu-only"),
        ("GPU_ONLY", SpilloverPolicy::GpuOnly, "gpu-only"),
    ] {
        let parsed: SpilloverPolicy = input.parse().expect("valid spillover policy");
        assert_eq!(parsed, expected);
        assert_eq!(parsed.to_string(), canonical);
        assert_eq!(parsed.as_str(), canonical);
    }

    assert!("invalid-policy".parse::<SpilloverPolicy>().is_err());

    for policy in [
        SpilloverPolicy::GpuPreferred,
        SpilloverPolicy::AllowCpuHotPath,
        SpilloverPolicy::GpuOnly,
    ] {
        let encoded = bincode::serialize(&policy).expect("serialize SpilloverPolicy");
        let decoded: SpilloverPolicy =
            bincode::deserialize(&encoded).expect("deserialize SpilloverPolicy");
        assert_eq!(decoded, policy);
    }
}

#[test]
fn wire_dtype_parses_aswt_int8_aliases() {
    assert_eq!(
        "aswt-int8".parse::<WireDType>().expect("aswt-int8"),
        WireDType::Int8PerToken
    );
    assert_eq!(
        "ASWT_INT8".parse::<WireDType>().expect("ASWT_INT8"),
        WireDType::Int8PerToken
    );
}

#[test]
fn allocation_objective_and_standby_reason_round_trip() {
    assert_eq!(AllocationObjective::default(), AllocationObjective::Latency);
    for (raw, expected, canonical) in [
        ("latency", AllocationObjective::Latency, "latency"),
        (
            " THROUGHPUT ",
            AllocationObjective::Throughput,
            "throughput",
        ),
        ("Capacity", AllocationObjective::Capacity, "capacity"),
    ] {
        let parsed: AllocationObjective = raw.parse().expect("valid objective");
        assert_eq!(parsed, expected);
        assert_eq!(parsed.as_str(), canonical);
        assert_eq!(parsed.to_string(), canonical);
    }
    assert!("unknown".parse::<AllocationObjective>().is_err());

    for (reason, expected) in [
        (StandbyReason::HurtsSerialLatency, "hurts_serial_latency"),
        (StandbyReason::AllLayersCovered, "all_layers_covered"),
        (
            StandbyReason::ConvergedNoRebalance,
            "converged_no_rebalance",
        ),
        (StandbyReason::OverlapConflict, "overlap_conflict"),
        (StandbyReason::ForcedGpuOnly, "forced_gpu_only"),
        (StandbyReason::InsufficientMemory, "insufficient_memory"),
        (
            StandbyReason::InteriorPlacementUnavailable,
            "interior_placement_unavailable",
        ),
    ] {
        assert_eq!(reason.as_str(), expected);
        assert_eq!(reason.to_string(), expected);
    }
}
