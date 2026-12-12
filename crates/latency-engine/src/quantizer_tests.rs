use super::*;

#[test]
fn test_quantize_int8_basic() {
    let quantizer = ActivationQuantizer::new(4);
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

    let (quantized, scales) = quantizer.quantize_int8_block_scaled(&data).unwrap();

    assert_eq!(quantized.len(), 8);
    assert_eq!(scales.len(), 2);
    assert!(scales[0] > 0.0);
    assert!(scales[1] > 0.0);
}

#[test]
fn test_dequantize_round_trip() {
    let quantizer = ActivationQuantizer::new(4);
    let original = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];

    let (quantized, scales) = quantizer.quantize_int8_block_scaled(&original).unwrap();
    let dequantized = quantizer
        .dequantize_int8_block_scaled(&quantized, &scales)
        .unwrap();

    // Check round-trip error is small
    for (o, d) in original.iter().zip(dequantized.iter()) {
        assert!((o - d).abs() < 0.01, "round-trip error too large");
    }
}

#[test]
fn test_quantization_error_measurement() {
    let quantizer = ActivationQuantizer::new(4);
    let original = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

    let (quantized, scales) = quantizer.quantize_int8_block_scaled(&original).unwrap();
    let error = quantizer
        .measure_quantization_error(&original, &quantized, &scales)
        .unwrap();

    assert!(error > 0.0, "error should be positive");
    assert!(
        error < 1.0,
        "error should be bounded for typical activations"
    );
}

#[test]
fn test_zero_tensor_quantization() {
    let quantizer = ActivationQuantizer::new(4);
    let zeros = vec![0.0; 8];

    let (quantized, scales) = quantizer.quantize_int8_block_scaled(&zeros).unwrap();

    assert!(quantized.iter().all(|&x| x == 0));
    assert!(scales.iter().all(|&x| x >= 1.0));
}

#[test]
fn test_compression_ratio() {
    let quantizer = ActivationQuantizer::new(128);
    let data = vec![0.1f32; 1024];

    let (quantized, scales) = quantizer.quantize_int8_block_scaled(&data).unwrap();

    let original_size = data.len() * 4; // FP32
    let quantized_size = quantized.len() + (scales.len() * 4); // INT8 + scale factors
    let compression = (1.0 - quantized_size as f32 / original_size as f32) * 100.0;

    assert!(compression > 50.0, "should achieve > 50% compression");
}

fn sample(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * 37 % 200) as f32 - 100.0) / 50.0)
        .collect()
}
#[test]
fn payload_round_trip_preserves_shape_offset_and_bounds_error() {
    let q = ActivationQuantizer::new(128);
    let values = sample(6 * 256);
    let fp32 = TensorPayload::from_f32(vec![1, 6, 256], &values).with_sequence_offset(9);

    let int8 = q.quantize_payload(&fp32).unwrap();
    assert_eq!(int8.dtype, DataType::Int8 { block_size: 128 });
    assert_eq!(int8.shape, fp32.shape);
    assert_eq!(int8.sequence_offset, 9);

    let restored = ActivationQuantizer::dequantize_payload(&int8).unwrap();
    assert_eq!(restored.shape, fp32.shape);
    assert_eq!(restored.sequence_offset, 9);
    let max_err = values
        .iter()
        .zip(restored.to_f32().unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 0.02, "max error {max_err}");
}

#[test]
fn payload_wire_size_is_about_a_quarter() {
    let q = ActivationQuantizer::new(128);
    let fp32 = TensorPayload::from_f32(vec![1, 8, 4096], &sample(8 * 4096));
    let int8 = q.quantize_payload(&fp32).unwrap();
    let reduction = 1.0 - int8.wire_bytes() as f64 / fp32.wire_bytes() as f64;
    assert!(reduction > 0.74, "reduction {reduction}");
}

#[test]
fn dequantize_payload_passes_fp32_through_and_rejects_malformed() {
    let fp32 = TensorPayload::from_f32(vec![1, 2], &[1.0, 2.0]);
    assert_eq!(
        ActivationQuantizer::dequantize_payload(&fp32).unwrap(),
        fp32
    );

    let q = ActivationQuantizer::new(4);
    let mut int8 = q
        .quantize_payload(&TensorPayload::from_f32(vec![1, 8], &sample(8)))
        .unwrap();

    let mut missing = int8.clone();
    missing.scale_factors = None;
    assert!(ActivationQuantizer::dequantize_payload(&missing).is_err());

    int8.scale_factors = Some(vec![1.0]); // needs 2 for 8 values in blocks of 4
    assert!(ActivationQuantizer::dequantize_payload(&int8).is_err());

    let tokens = TensorPayload::from_token_ids(&[1, 2]);
    assert!(ActivationQuantizer::dequantize_payload(&tokens).is_err());
    assert!(q.quantize_payload(&tokens).is_err());
}

#[test]
fn test_adaptive_wan_hadamard_int4_round_trip_cosine_and_wire_reduction() {
    let q = ActivationQuantizer::new(64);
    let mut raw = sample(4 * 256);
    // Inject severe transformer channel outliers (20x spikes)
    for row in 0..4 {
        raw[row * 256 + 13] = 28.5;
        raw[row * 256 + 129] = -24.0;
    }
    let fp32 = TensorPayload::from_f32(vec![1, 4, 256], &raw).with_sequence_offset(12);

    // Low-RTT LAN (< 2ms) uses Fp16 or Int8, NOT HadamardInt4
    let lan_payload = q.quantize_adaptive(&fp32, 0.8).unwrap();
    assert!(matches!(
        lan_payload.dtype,
        DataType::Fp16 | DataType::Int8 { .. }
    ));

    // High-RTT WAN (> 15ms) automatically switches to HadamardInt4
    let wan_payload = q.quantize_adaptive(&fp32, 40.0).unwrap();
    assert_eq!(wan_payload.dtype, DataType::HadamardInt4 { block_size: 64 });
    assert!(
        wan_payload.wire_bytes() * 2 < fp32.wire_bytes() / 3,
        "expected > 6x reduction vs FP32 (> 3x vs FP16): {} vs {}",
        wan_payload.wire_bytes(),
        fp32.wire_bytes()
    );

    let restored = ActivationQuantizer::dequantize_payload(&wan_payload).unwrap();
    let dec = restored.to_f32().unwrap();
    let dot: f32 = raw.iter().zip(&dec).map(|(a, b)| a * b).sum();
    let na = raw.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = dec.iter().map(|x| x * x).sum::<f32>().sqrt();
    let cos = dot / (na * nb);
    assert!(
        cos >= 0.995,
        "expected >= 0.995 cosine similarity on outlier-heavy WAN activations, got {cos:.5}"
    );
}

#[test]
fn test_hadamard_int4_small_row_dim_does_not_panic() {
    let q = ActivationQuantizer::new(64);
    let fp32 = TensorPayload::from_f32(vec![1, 1, 4], &[0.5, -0.25, 0.75, -0.5]);
    let packed = q.quantize_payload_hadamard_int4(&fp32).unwrap();
    assert_eq!(packed.dtype, DataType::HadamardInt4 { block_size: 4 });
    let restored = ActivationQuantizer::dequantize_payload(&packed).unwrap();
    assert_eq!(restored.shape, vec![1, 1, 4]);
    assert_eq!(restored.to_f32().unwrap().len(), 4);
}

#[test]
fn test_dequantize_and_audit_support_bf16_and_int8_per_token() {
    use crate::audit::compare_activations;

    let raw: Vec<f32> = (0..(2 * 128))
        .map(|i| ((i as f32) - 128.0) * 0.05)
        .collect();
    let fp32 = TensorPayload::from_f32(vec![1, 2, 128], &raw).with_sequence_offset(7);

    // Bf16 round-trip + audit cosine >= 0.999
    let bf16 = TensorPayload::from_bf16(vec![1, 2, 128], &raw)
        .unwrap()
        .with_sequence_offset(7);
    let deq_bf16 = ActivationQuantizer::dequantize_payload(&bf16).unwrap();
    assert_eq!(deq_bf16.dtype, DataType::Fp32);
    assert_eq!(deq_bf16.sequence_offset, 7);
    let cmp_bf16 = compare_activations(&fp32, &bf16).unwrap();
    assert!(
        cmp_bf16.cosine >= 0.999,
        "bf16 cosine={} < 0.999",
        cmp_bf16.cosine
    );

    // Int8PerToken round-trip + audit cosine >= 0.999
    let i8pt = TensorPayload::from_int8_per_token(vec![1, 2, 128], &raw)
        .unwrap()
        .with_sequence_offset(7);
    assert_eq!(i8pt.wire_bytes(), 2 * (4 + 128));
    let deq_i8 = ActivationQuantizer::dequantize_payload(&i8pt).unwrap();
    assert_eq!(deq_i8.dtype, DataType::Fp32);
    assert_eq!(deq_i8.sequence_offset, 7);
    let cmp_i8 = compare_activations(&fp32, &i8pt).unwrap();
    assert!(
        cmp_i8.cosine >= 0.999,
        "int8_per_token cosine={} < 0.999",
        cmp_i8.cosine
    );

    // Malformed lengths reject cleanly
    let bad_bf16 = TensorPayload::new(vec![1, 2, 128], DataType::Bf16, vec![0u8; 4]);
    assert!(ActivationQuantizer::dequantize_payload(&bad_bf16).is_err());
    let bad_i8 = TensorPayload::new(vec![1, 2, 128], DataType::Int8PerToken, vec![0u8; 4]);
    assert!(ActivationQuantizer::dequantize_payload(&bad_i8).is_err());
}

#[test]
fn test_dequantize_hadamard_int4_rejects_overflow_and_truncated_payloads_before_allocation() {
    // 1. Massive shape with tiny payload/scales must fail validation BEFORE allocating rows * p floats.
    let mut huge_shape_oom = TensorPayload::new(
        vec![1, 1_000_000, 4096],
        DataType::HadamardInt4 { block_size: 64 },
        vec![0u8; 4],
    );
    huge_shape_oom.scale_factors = Some(vec![1.0]);
    assert!(ActivationQuantizer::dequantize_payload(&huge_shape_oom).is_err());

    // 2. Shape element count overflow (u32::MAX * u32::MAX * 4 overflows usize)
    let mut shape_overflow = TensorPayload::new(
        vec![u32::MAX, u32::MAX, 4],
        DataType::HadamardInt4 { block_size: 64 },
        vec![0u8; 4],
    );
    shape_overflow.scale_factors = Some(vec![1.0]);
    assert!(ActivationQuantizer::dequantize_payload(&shape_overflow).is_err());

    // 3. Huge row_dim with tiny payload must fail before next_power_of_two / allocation
    let mut huge_row_dim = TensorPayload::new(
        vec![1, 1, u32::MAX],
        DataType::HadamardInt4 { block_size: 64 },
        vec![0u8; 4],
    );
    huge_row_dim.scale_factors = Some(vec![1.0]);
    assert!(ActivationQuantizer::dequantize_payload(&huge_row_dim).is_err());

    // 4. Truncated packed data for valid scales (shape [1, 2, 128] expects 128 packed bytes, 4 scales)
    let mut truncated_data = TensorPayload::new(
        vec![1, 2, 128],
        DataType::HadamardInt4 { block_size: 64 },
        vec![0u8; 64],
    );
    truncated_data.scale_factors = Some(vec![1.0; 4]);
    assert!(ActivationQuantizer::dequantize_payload(&truncated_data).is_err());

    // 5. Truncated scales for valid packed data
    let mut truncated_scales = TensorPayload::new(
        vec![1, 2, 128],
        DataType::HadamardInt4 { block_size: 64 },
        vec![0u8; 128],
    );
    truncated_scales.scale_factors = Some(vec![1.0; 2]);
    assert!(ActivationQuantizer::dequantize_payload(&truncated_scales).is_err());

    // 6. Empty shape with non-empty data or scales is rejected
    let mut empty_with_garbage = TensorPayload::new(
        vec![1, 0, 128],
        DataType::HadamardInt4 { block_size: 64 },
        vec![0u8; 8],
    );
    empty_with_garbage.scale_factors = Some(vec![1.0]);
    assert!(ActivationQuantizer::dequantize_payload(&empty_with_garbage).is_err());

    // 7. Non-power-of-two row_dim round-trips validly while mismatched lengths still reject
    let q = ActivationQuantizer::new(64);
    let non_pow2 = TensorPayload::from_f32(vec![1, 2, 5], &[0.1; 10]);
    let packed = q.quantize_payload_hadamard_int4(&non_pow2).unwrap();
    assert_eq!(packed.data.len(), 8); // 2 * padded(5=8) = 16 nibbles -> 8 bytes
    let restored = ActivationQuantizer::dequantize_payload(&packed).unwrap();
    assert_eq!(restored.to_f32().unwrap().len(), 10);
}
