use super::*;
use crate::{DataType, SessionId, TensorPayload, WireDType};

#[test]
fn activation_header_encodes_exact_40_le_bytes_and_round_trips() {
    let hdr = ActivationHeader::new(
        WireTensorDType::Int8PerToken,
        SessionId(0x0102_0304_0506_0708),
        42,
        &[1, 1, 1536],
        1540,
    )
    .expect("valid header");

    let raw = hdr.encode_to_bytes();
    assert_eq!(raw.len(), ACTIVATION_HEADER_BYTES);
    assert_eq!(raw.len(), 40);
    assert_eq!(&raw[0..4], b"ASWT");
    assert_eq!(raw[4], ACTIVATION_WIRE_VERSION);
    assert_eq!(raw[5], WireTensorDType::Int8PerToken as u8);
    assert_eq!(raw[6], 3); // ndim
    assert_eq!(raw[7], 0); // reserved flags
    assert_eq!(
        u64::from_le_bytes(raw[8..16].try_into().unwrap()),
        0x0102_0304_0506_0708
    );
    assert_eq!(u32::from_le_bytes(raw[16..20].try_into().unwrap()), 42);
    assert_eq!(u32::from_le_bytes(raw[20..24].try_into().unwrap()), 1);
    assert_eq!(u32::from_le_bytes(raw[24..28].try_into().unwrap()), 1);
    assert_eq!(u32::from_le_bytes(raw[28..32].try_into().unwrap()), 1536);
    assert_eq!(u32::from_le_bytes(raw[32..36].try_into().unwrap()), 0);
    assert_eq!(u32::from_le_bytes(raw[36..40].try_into().unwrap()), 1540);

    let decoded = ActivationHeader::decode(&raw).expect("decode header");
    assert_eq!(decoded, hdr);
    assert_eq!(decoded.shape_vec(), vec![1, 1, 1536]);
}

#[test]
fn activation_header_rejects_bad_magic_version_flags_and_bounds() {
    let hdr = ActivationHeader::new(WireTensorDType::F16, SessionId(9), 7, &[1, 2, 4], 16).unwrap();
    let valid = hdr.encode_to_bytes();

    // Bad magic
    let mut bad_magic = valid;
    bad_magic[0] = b'X';
    assert!(matches!(
        ActivationHeader::decode(&bad_magic),
        Err(ProtocolError::Frame(_))
    ));

    // Bad version
    let mut bad_ver = valid;
    bad_ver[4] = ACTIVATION_WIRE_VERSION + 1;
    assert!(matches!(
        ActivationHeader::decode(&bad_ver),
        Err(ProtocolError::Frame(_))
    ));

    // Unknown dtype
    let mut bad_dtype = valid;
    bad_dtype[5] = 99;
    assert!(matches!(
        ActivationHeader::decode(&bad_dtype),
        Err(ProtocolError::Frame(_))
    ));

    // ndim > 4
    let mut bad_ndim = valid;
    bad_ndim[6] = 5;
    assert!(matches!(
        ActivationHeader::decode(&bad_ndim),
        Err(ProtocolError::Frame(_))
    ));

    // Non-zero reserved flags
    let mut bad_flags = valid;
    bad_flags[7] = 1;
    assert!(matches!(
        ActivationHeader::decode(&bad_flags),
        Err(ProtocolError::Frame(_))
    ));

    // Non-zero trailing unused shape slot
    let mut dirty_shape = valid;
    dirty_shape[32..36].copy_from_slice(&1u32.to_le_bytes());
    assert!(matches!(
        ActivationHeader::decode(&dirty_shape),
        Err(ProtocolError::Frame(_))
    ));

    // payload_len mismatch against shape & dtype
    let mut bad_len = valid;
    bad_len[36..40].copy_from_slice(&18u32.to_le_bytes());
    assert!(matches!(
        ActivationHeader::decode(&bad_len),
        Err(ProtocolError::Frame(_))
    ));

    // Truncated buffer
    assert!(matches!(
        ActivationHeader::decode(&valid[..39]),
        Err(ProtocolError::Frame(_))
    ));
}

#[test]
fn wire_dtype_codecs_round_trip_and_handle_edge_cases() {
    let values = vec![0.0f32, -1.25, 3.5, 12.75, -0.0625, 42.125];

    // F32 exact
    let f32_bytes = encode_f32_bytes(&values).unwrap();
    assert_eq!(f32_bytes.len(), values.len() * 4);
    assert_eq!(decode_f32_bytes(&f32_bytes, values.len()).unwrap(), values);

    // F16 accuracy + finite overflow clamping (100_000.0 -> ±65504.0, never Inf)
    let f16_bytes = encode_f16_bytes(&values).unwrap();
    assert_eq!(f16_bytes.len(), values.len() * 2);
    let f16_decoded = decode_f16_bytes(&f16_bytes, values.len()).unwrap();
    for (orig, dec) in values.iter().zip(f16_decoded.iter()) {
        assert!((orig - dec).abs() < 0.05, "orig={orig} dec={dec}");
    }
    let clamped_bytes = encode_f16_bytes(&[100_000.0, -100_000.0]).unwrap();
    let clamped = decode_f16_bytes(&clamped_bytes, 2).unwrap();
    assert!(clamped[0].is_finite() && (clamped[0] - 65504.0).abs() < 1e-3);
    assert!(clamped[1].is_finite() && (clamped[1] + 65504.0).abs() < 1e-3);

    // BF16 preserves huge range without overflow
    let bf16_in = vec![100_000.0f32, -1.5, 0.25, 1e-6];
    let bf16_bytes = encode_bf16_bytes(&bf16_in).unwrap();
    assert_eq!(bf16_bytes.len(), bf16_in.len() * 2);
    let bf16_out = decode_bf16_bytes(&bf16_bytes, bf16_in.len()).unwrap();
    assert!((bf16_out[0] - 100_000.0).abs() / 100_000.0 < 0.01);
    assert!((bf16_out[1] + 1.5).abs() < 1e-3);

    // Reject NaN/Inf
    assert!(encode_f16_bytes(&[f32::NAN]).is_err());
    assert!(encode_bf16_bytes(&[f32::INFINITY]).is_err());
    assert!(encode_int8_per_token_bytes(&[f32::NEG_INFINITY, 1.0], 1, 2).is_err());
}

#[test]
fn int8_per_token_exact_size_and_all_zero_row_handling() {
    // [1, 1, 1536] -> 4 + 1536 = 1540 bytes
    let row: Vec<f32> = (0..1536).map(|i| ((i % 64) as f32 - 32.0) * 0.1).collect();
    let encoded = encode_int8_per_token_bytes(&row, 1, 1536).unwrap();
    assert_eq!(encoded.len(), 1540);
    let decoded = decode_int8_per_token_bytes(&encoded, 1, 1536).unwrap();
    assert_eq!(decoded.len(), 1536);
    for (a, b) in row.iter().zip(decoded.iter()) {
        assert!((a - b).abs() < 0.05, "a={a} b={b}");
    }

    // Multi-row with an all-zero row and a non-zero row
    let two_rows = vec![0.0, 0.0, 0.0, 0.0, -2.0, 0.0, 1.0, 4.0];
    let enc2 = encode_int8_per_token_bytes(&two_rows, 2, 4).unwrap();
    assert_eq!(enc2.len(), 2 * (4 + 4));
    let dec2 = decode_int8_per_token_bytes(&enc2, 2, 4).unwrap();
    assert_eq!(&dec2[0..4], &[0.0, 0.0, 0.0, 0.0]);
    assert!((dec2[4] + 2.0).abs() < 0.05);
    assert!((dec2[7] - 4.0).abs() < 0.05);

    // TensorPayload helper integration
    let payload = TensorPayload::from_int8_per_token(vec![1, 1, 1536], &row).unwrap();
    assert_eq!(payload.dtype, DataType::Int8PerToken);
    assert_eq!(payload.wire_bytes(), 1540);
    assert_eq!(
        WireDType::from_data_type(&payload.dtype),
        Some(WireDType::Int8PerToken)
    );
}

#[test]
fn test_aswt_flag_quant_int8_roundtrip() {
    assert_eq!(FLAG_QUANT_INT8, 0x02);
    let values = vec![1.0_f32, -2.0, 3.0, -4.0, 0.5, -0.5, 2.0, -1.0];
    let int8_payload = TensorPayload::from_int8_per_token(vec![1, 2, 4], &values).unwrap();
    let hdr = ActivationHeader::from_payload(SessionId(99), &int8_payload).unwrap();
    assert_eq!(hdr.flags, FLAG_QUANT_INT8);
    assert_eq!(hdr.dtype, WireTensorDType::Int8PerToken);
    assert_eq!(hdr.payload_len, 2 * (4 + 4));

    let raw = hdr.encode_to_bytes();
    assert_eq!(raw.len(), ACTIVATION_HEADER_BYTES);
    assert_eq!(raw[7], FLAG_QUANT_INT8);
    let decoded_hdr = ActivationHeader::decode(&raw).unwrap();
    assert_eq!(decoded_hdr, hdr);

    // Reject unknown flag bits (0x01, 0x04)
    for bad_flag in [0x01_u8, 0x04, 0x03, 0xFF] {
        let mut bad = raw;
        bad[7] = bad_flag;
        assert!(matches!(
            ActivationHeader::decode(&bad),
            Err(ProtocolError::Frame(_))
        ));
    }

    // Reject FLAG_QUANT_INT8 on non-Int8PerToken dtypes (e.g. F16)
    let f16_hdr =
        ActivationHeader::new(WireTensorDType::F16, SessionId(99), 0, &[1, 2, 4], 16).unwrap();
    let mut bad_f16 = f16_hdr.encode_to_bytes();
    bad_f16[7] = FLAG_QUANT_INT8;
    assert!(matches!(
        ActivationHeader::decode(&bad_f16),
        Err(ProtocolError::Frame(_))
    ));
}

#[test]
fn test_aswt_legacy_flag_compatibility_and_dispatch() {
    let values = vec![0.0_f32, -1.25, 2.5, 3.75, -4.0, 0.5, 1.5, -2.5];
    let shape = [1_usize, 2, 4];

    // 1. Dispatch round-trip via Fp16Codec (flags = 0x00)
    let fp16_frame =
        encode_aswt_frame(SessionId(12), 7, &values, &shape, &crate::Fp16Codec).unwrap();
    let fp16_hdr = ActivationHeader::decode(&fp16_frame[..ACTIVATION_HEADER_BYTES]).unwrap();
    assert_eq!(fp16_hdr.flags, 0);
    assert_eq!(fp16_hdr.dtype, WireTensorDType::F16);
    let (dec_fp16_hdr, dec_fp16_vals) = decode_aswt_frame(&fp16_frame).unwrap();
    assert_eq!(dec_fp16_hdr, fp16_hdr);
    for (&o, &d) in values.iter().zip(dec_fp16_vals.iter()) {
        assert!((o - d).abs() < 0.01);
    }

    // 2. Dispatch round-trip via Int8PerTokenCodec (flags = FLAG_QUANT_INT8)
    let int8_frame =
        encode_aswt_frame(SessionId(13), 8, &values, &shape, &crate::Int8PerTokenCodec).unwrap();
    let int8_hdr = ActivationHeader::decode(&int8_frame[..ACTIVATION_HEADER_BYTES]).unwrap();
    assert_eq!(int8_hdr.flags, FLAG_QUANT_INT8);
    assert_eq!(int8_hdr.dtype, WireTensorDType::Int8PerToken);
    let (dec_int8_hdr, dec_int8_vals) = decode_aswt_frame(&int8_frame).unwrap();
    assert_eq!(dec_int8_hdr, int8_hdr);
    for (&o, &d) in values.iter().zip(dec_int8_vals.iter()) {
        assert!((o - d).abs() < 0.05);
    }

    // 3. Legacy v1 unflagged planar Int8PerToken frame (flags == 0x00) decodes cleanly
    let legacy_planar = encode_legacy_planar_int8_bytes(&values, 2, 4).unwrap();
    let legacy_hdr = ActivationHeader::new(
        WireTensorDType::Int8PerToken,
        SessionId(14),
        9,
        &[1, 2, 4],
        legacy_planar.len(),
    )
    .unwrap();
    assert_eq!(legacy_hdr.flags, 0);
    let mut legacy_frame = Vec::with_capacity(ACTIVATION_HEADER_BYTES + legacy_planar.len());
    legacy_frame.extend_from_slice(&legacy_hdr.encode_to_bytes());
    legacy_frame.extend_from_slice(&legacy_planar);
    let (dec_legacy_hdr, dec_legacy_vals) = decode_aswt_frame(&legacy_frame).unwrap();
    assert_eq!(dec_legacy_hdr.flags, 0);
    for (&o, &d) in values.iter().zip(dec_legacy_vals.iter()) {
        assert!((o - d).abs() < 0.05);
    }
}

#[test]
fn aswt_telemetry_increments_fp16_fallbacks_counter_on_capability_downgrade() {
    let telemetry = AswtWireTelemetry::default();
    assert_eq!(telemetry.snapshot().fp16_fallbacks, 0);

    telemetry.record_fp16_fallback();
    telemetry.record_fp16_fallback();
    let snap = telemetry.snapshot();
    assert_eq!(snap.fp16_fallbacks, 2);
}
