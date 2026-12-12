use super::codebook::{BitReader, BitWriter};
use super::*;
use std::str::FromStr;

#[test]
fn f16_bit_conversion_handles_special_and_subnormal_values() {
    assert_eq!(f16_bits_to_f32(f32_to_f16_bits(0.0)), 0.0);
    assert!(f16_bits_to_f32(f32_to_f16_bits(-0.0)).is_sign_negative());
    assert_eq!(f16_bits_to_f32(f32_to_f16_bits(1.5)), 1.5);
    assert!((f16_bits_to_f32(f32_to_f16_bits(-12.25)) + 12.25).abs() < 1e-3);

    // Subnormal round-trip preserves order of magnitude
    let sub = 1e-5f32;
    let rt = f16_bits_to_f32(f32_to_f16_bits(sub));
    assert!((rt - sub).abs() < 1e-6, "subnormal got {rt}");

    // Finite overflow clamps to max finite f16 instead of Inf
    let clamped = f16_bits_to_f32(f32_to_f16_bits(100_000.0));
    assert!(clamped.is_finite() && clamped > 60_000.0);

    assert!(f16_bits_to_f32(f32_to_f16_bits(f32::INFINITY)).is_infinite());
    assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
}

#[test]
fn bit_writer_and_reader_round_trip_mixed_widths() {
    let mut writer = BitWriter::with_capacity_bits(23 + 5 + 3);
    writer.write_bits(0x5A_3211, 23);
    writer.write_bits(19, 5);
    writer.write_bits(6, 3);
    let bytes = writer.finish();

    let mut reader = BitReader::new(&bytes);
    assert_eq!(reader.read_bits(23), 0x5A_3211);
    assert_eq!(reader.read_bits(5), 19);
    assert_eq!(reader.read_bits(3), 6);
}

#[test]
fn kv_quant_mode_from_str_parses_aliases_and_rejects_unknown() {
    assert_eq!(KvQuantMode::from_str("auto").unwrap(), KvQuantMode::Auto);
    assert_eq!(
        KvQuantMode::from_str("TQ").unwrap(),
        KvQuantMode::TurboQuant
    );
    assert_eq!(KvQuantMode::from_str("none").unwrap(), KvQuantMode::Fp16);
    assert!(KvQuantMode::from_str("invalid").is_err());
    assert_eq!(KvQuantMode::Auto.capacity_multiplier(false), 4.8);
    assert_eq!(KvQuantMode::Auto.capacity_multiplier(true), 1.0);
}

#[test]
fn hadamard_int4_round_trip_preserves_outlier_rows() {
    let mut row = vec![0.1f32; 64];
    row[7] = 42.0;
    row[31] = -36.0;
    let (packed, scales, padded) = hadamard_int4_quantize(&row, 64, 32);
    assert_eq!(padded, 64);
    assert_eq!(scales.len(), 2);
    let restored = hadamard_int4_dequantize(&packed, &scales, 1, 64, 32);
    assert_eq!(restored.len(), 64);

    let dot: f32 = row.iter().zip(&restored).map(|(a, b)| a * b).sum();
    let na = row.iter().map(|v| v * v).sum::<f32>().sqrt();
    let nb = restored.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(dot / (na * nb) > 0.99, "cosine {}", dot / (na * nb));
}

#[test]
fn kv_session_snapshot_slice_layers_extracts_subrange() {
    let make_batch = |tag: u8| TurboQuantBatch {
        count: 2,
        orig_dim: 32,
        precision: TurboQuantPrecision::Standard3p5Bit,
        norms_f16: vec![100, 101],
        qjl_scales_u8: vec![tag, tag + 1],
        polar_data: bytes::Bytes::from(vec![tag; 16]),
        qjl_data: bytes::Bytes::from(vec![tag; 8]),
        polar_row_bytes: 8,
        qjl_row_bytes: 4,
    };
    let snap = KvSessionSnapshot {
        layer_range: crate::LayerRange { start: 0, end: 4 },
        seq_len: 2,
        n_kv_heads: 1,
        head_dim: 32,
        layers: vec![
            (make_batch(1), make_batch(2)),
            (make_batch(3), make_batch(4)),
            (make_batch(5), make_batch(6)),
            (make_batch(7), make_batch(8)),
        ],
    };
    let upper = snap.slice_layers(2, 4).expect("valid subslice");
    assert_eq!(upper.layer_range, crate::LayerRange { start: 2, end: 4 });
    assert_eq!(upper.layers.len(), 2);
    assert_eq!(upper.layers[0], snap.layers[2]);
    assert_eq!(upper.layers[1], snap.layers[3]);
    assert!(snap.slice_layers(2, 5).is_none());
    assert!(snap.slice_layers(3, 3).is_none());
}

#[test]
fn turboquant_batch_validate_accepts_valid_and_rejects_malformed_wire_inputs() {
    let make_valid = |count: u32, orig_dim: u16, precision: TurboQuantPrecision| {
        let codec = TurboQuantCodec::new(precision);
        let (p_bytes, q_bytes) = codec.row_byte_sizes(orig_dim as usize);
        let n = count as usize;
        TurboQuantBatch {
            count,
            orig_dim,
            precision,
            norms_f16: vec![f32_to_f16_bits(1.0); n],
            qjl_scales_u8: vec![128; n],
            polar_data: bytes::Bytes::from(vec![0u8; n * p_bytes]),
            qjl_data: bytes::Bytes::from(vec![0u8; n * q_bytes]),
            polar_row_bytes: p_bytes as u16,
            qjl_row_bytes: q_bytes as u16,
        }
    };

    // Valid non-empty batches (both precisions, power-of-two and non-power-of-two orig_dim).
    let b35 = make_valid(64, 128, TurboQuantPrecision::Standard3p5Bit);
    assert!(b35.validate(MAX_TURBOQUANT_BATCH_ROWS, Some(128)).is_ok());
    let b25 = make_valid(8, 96, TurboQuantPrecision::Compact2p5Bit);
    assert!(b25.validate(MAX_TURBOQUANT_BATCH_ROWS, Some(96)).is_ok());

    // Valid empty batches: zero strides (quantize_contiguous) and preserved strides (truncate_batch).
    let empty_zero = TurboQuantBatch {
        count: 0,
        orig_dim: 0,
        precision: TurboQuantPrecision::Standard3p5Bit,
        norms_f16: Vec::new(),
        qjl_scales_u8: Vec::new(),
        polar_data: bytes::Bytes::new(),
        qjl_data: bytes::Bytes::new(),
        polar_row_bytes: 0,
        qjl_row_bytes: 0,
    };
    assert!(empty_zero.validate(1024, None).is_ok());
    assert!(empty_zero.validate(1024, Some(128)).is_ok());

    let mut empty_with_dim = empty_zero.clone();
    empty_with_dim.orig_dim = 64;
    assert!(empty_with_dim.validate(1024, Some(64)).is_ok());
    assert!(empty_with_dim.validate(1024, Some(128)).is_err());

    let empty_preserved_strides = make_valid(0, 64, TurboQuantPrecision::Standard3p5Bit);
    assert!(empty_preserved_strides.validate(1024, Some(64)).is_ok());

    // Empty batch carrying non-empty buffers must fail.
    let mut empty_with_payload = empty_zero.clone();
    empty_with_payload.norms_f16.push(1);
    assert!(empty_with_payload.validate(1024, None).is_err());

    // Empty batch with orig_dim == 0 and non-zero stride must fail.
    let mut empty_bad_stride = empty_zero.clone();
    empty_bad_stride.polar_row_bytes = 8;
    assert!(empty_bad_stride.validate(1024, None).is_err());

    // Truncated norms_f16.
    let mut bad_norms = b35.clone();
    bad_norms.norms_f16.pop();
    assert!(bad_norms.validate(MAX_TURBOQUANT_BATCH_ROWS, None).is_err());

    // Truncated qjl_scales_u8.
    let mut bad_scales = b35.clone();
    bad_scales.qjl_scales_u8.pop();
    assert!(bad_scales
        .validate(MAX_TURBOQUANT_BATCH_ROWS, None)
        .is_err());

    // Truncated polar_data.
    let mut bad_polar = b35.clone();
    bad_polar.polar_data = bytes::Bytes::from_static(&[0u8; 4]);
    assert!(bad_polar.validate(MAX_TURBOQUANT_BATCH_ROWS, None).is_err());

    // Truncated qjl_data.
    let mut bad_qjl = b35.clone();
    bad_qjl.qjl_data = bytes::Bytes::from_static(&[0u8; 4]);
    assert!(bad_qjl.validate(MAX_TURBOQUANT_BATCH_ROWS, None).is_err());

    // Count overflow / exceeds max_rows.
    let mut huge_count = b35.clone();
    huge_count.count = u32::MAX;
    assert!(huge_count
        .validate(MAX_TURBOQUANT_BATCH_ROWS, None)
        .is_err());
    assert!(huge_count.validate(usize::MAX, None).is_err());
    assert!(b35.validate(63, None).is_err());

    // orig_dim == 0 when count > 0, or > MAX_TURBOQUANT_DIM, or expected_dim mismatch.
    let mut zero_dim = b35.clone();
    zero_dim.orig_dim = 0;
    assert!(zero_dim.validate(MAX_TURBOQUANT_BATCH_ROWS, None).is_err());

    let mut huge_dim = b35.clone();
    huge_dim.orig_dim = (MAX_TURBOQUANT_DIM as u16) + 1;
    assert!(huge_dim.validate(MAX_TURBOQUANT_BATCH_ROWS, None).is_err());

    assert!(b35.validate(MAX_TURBOQUANT_BATCH_ROWS, Some(64)).is_err());

    // Stride mismatch.
    let mut bad_stride = b35.clone();
    bad_stride.polar_row_bytes += 1;
    assert!(bad_stride
        .validate(MAX_TURBOQUANT_BATCH_ROWS, None)
        .is_err());
}
