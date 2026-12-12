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
