//! Tests for [`crate::kv_quant`] (`KvBlockQ8_0`, `KvBlockQ4_0`, `F16`, KIVI seam).

use super::*;
use protocol::{KvCacheDType, KV_Q4_0_BLOCK_BYTES, KV_Q8_0_BLOCK_BYTES, KV_QUANT_BLOCK_SIZE};

fn deterministic_vec(len: usize, scale: f32, offset: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((i * 37 + 13) % 97) as f32 / 97.0 - 0.5;
            x * 2.0 * scale + offset
        })
        .collect()
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn round_trip_f16_q8_0_q4_0_across_head_dims_64_96_128() {
    for head_dim in [64usize, 96, 128] {
        let src = deterministic_vec(head_dim, 2.5, -0.3);

        // F16
        let mut f16_bytes = vec![0u8; KvCacheDType::F16.row_bytes(head_dim).unwrap()];
        let mut f16_out = vec![0.0f32; head_dim];
        quantize_kv_row(KvCacheDType::F16, &src, &mut f16_bytes).unwrap();
        dequantize_kv_row(KvCacheDType::F16, &f16_bytes, &mut f16_out).unwrap();
        assert!(max_abs_err(&src, &f16_out) < 2e-3);

        // Q8_0
        let mut q8_bytes = vec![0u8; KvCacheDType::Q8_0.row_bytes(head_dim).unwrap()];
        let mut q8_out = vec![0.0f32; head_dim];
        quantize_kv_row(KvCacheDType::Q8_0, &src, &mut q8_bytes).unwrap();
        dequantize_kv_row(KvCacheDType::Q8_0, &q8_bytes, &mut q8_out).unwrap();
        assert_eq!(
            q8_bytes.len(),
            (head_dim / KV_QUANT_BLOCK_SIZE) * KV_Q8_0_BLOCK_BYTES
        );
        assert!(
            max_abs_err(&src, &q8_out) < 0.03,
            "Q8_0 max_abs_err too large for head_dim={head_dim}: {}",
            max_abs_err(&src, &q8_out)
        );

        // Q4_0
        let mut q4_bytes = vec![0u8; KvCacheDType::Q4_0.row_bytes(head_dim).unwrap()];
        let mut q4_out = vec![0.0f32; head_dim];
        quantize_kv_row(KvCacheDType::Q4_0, &src, &mut q4_bytes).unwrap();
        dequantize_kv_row(KvCacheDType::Q4_0, &q4_bytes, &mut q4_out).unwrap();
        assert_eq!(
            q4_bytes.len(),
            (head_dim / KV_QUANT_BLOCK_SIZE) * KV_Q4_0_BLOCK_BYTES
        );
        assert!(
            max_abs_err(&src, &q4_out) < 0.45,
            "Q4_0 max_abs_err too large for head_dim={head_dim}: {}",
            max_abs_err(&src, &q4_out)
        );
    }
}

#[test]
fn handles_zeros_subnormals_extremes_and_negative_values() {
    let zeros = vec![0.0f32; 64];
    for dtype in [KvCacheDType::F16, KvCacheDType::Q8_0, KvCacheDType::Q4_0] {
        let mut enc = vec![0u8; dtype.row_bytes(64).unwrap()];
        let mut dec = vec![99.0f32; 64];
        quantize_kv_row(dtype, &zeros, &mut enc).unwrap();
        dequantize_kv_row(dtype, &enc, &mut dec).unwrap();
        assert!(dec.iter().all(|&v| v == 0.0));
    }

    let subnormals = vec![1e-8f32; 32];
    for dtype in [KvCacheDType::Q8_0, KvCacheDType::Q4_0] {
        let mut enc = vec![0u8; dtype.row_bytes(32).unwrap()];
        let mut dec = vec![0.0f32; 32];
        quantize_kv_row(dtype, &subnormals, &mut enc).unwrap();
        dequantize_kv_row(dtype, &enc, &mut dec).unwrap();
        assert!(dec.iter().all(|&v| v.is_finite()));
    }

    let mut mixed = vec![-12.0f32; 32];
    mixed[5] = 7.5;
    mixed[19] = -0.25;
    for dtype in [KvCacheDType::Q8_0, KvCacheDType::Q4_0] {
        let mut enc = vec![0u8; dtype.row_bytes(32).unwrap()];
        let mut dec = vec![0.0f32; 32];
        quantize_kv_row(dtype, &mixed, &mut enc).unwrap();
        dequantize_kv_row(dtype, &enc, &mut dec).unwrap();
        assert!((dec[0] - (-12.0)).abs() < 0.2);
        assert!((dec[5] - 7.5).abs() < 1.2);
    }
}

#[test]
fn rejects_non_divisible_head_dim_and_mismatched_buffer_lengths() {
    let bad_src = vec![1.0f32; 80];
    let mut bad_out = vec![0u8; 64];
    assert!(quantize_kv_row(KvCacheDType::Q8_0, &bad_src, &mut bad_out).is_err());
    assert!(quantize_kv_row(KvCacheDType::Q4_0, &bad_src, &mut bad_out).is_err());

    let src = vec![1.0f32; 64];
    let mut short_out = vec![0u8; 10];
    assert!(quantize_kv_row(KvCacheDType::F16, &src, &mut short_out).is_err());
    assert!(quantize_kv_row(KvCacheDType::Q8_0, &src, &mut short_out).is_err());
    assert!(quantize_kv_row(KvCacheDType::Q4_0, &src, &mut short_out).is_err());

    let mut short_dec = vec![0.0f32; 16];
    let enc = vec![0u8; KvCacheDType::Q8_0.row_bytes(64).unwrap()];
    assert!(dequantize_kv_row(KvCacheDType::Q8_0, &enc, &mut short_dec).is_err());
    assert!(dequantize_kv_row(KvCacheDType::Q8_0, &short_out, &mut vec![0.0f32; 64]).is_err());
    assert!(dequantize_kv_row(KvCacheDType::F16, &short_out, &mut vec![0.0f32; 64]).is_err());
    assert!(dequantize_kv_row(KvCacheDType::Q4_0, &short_out, &mut vec![0.0f32; 64]).is_err());
}

#[test]
fn block_structs_zeroize_cleanly_and_kivi_seam_is_exposed() {
    use zeroize::Zeroize;

    let mut b8 = KvBlockQ8_0::quantize(&[1.5f32; 32]);
    assert_ne!(b8.to_bytes(), [0u8; KV_Q8_0_BLOCK_BYTES]);
    b8.zeroize();
    assert_eq!(b8.to_bytes(), [0u8; KV_Q8_0_BLOCK_BYTES]);

    let mut b4 = KvBlockQ4_0::quantize(&[1.5f32; 32]);
    assert_ne!(b4.to_bytes(), [0u8; KV_Q4_0_BLOCK_BYTES]);
    b4.zeroize();
    assert_eq!(b4.to_bytes(), [0u8; KV_Q4_0_BLOCK_BYTES]);

    let std_layout = StandardBlockLayout;
    assert_eq!(std_layout.strategy(), KvLayoutStrategy::BlockWise);
    assert!(!std_layout.describe().is_empty());

    let kivi = KvLayoutStrategy::KiviPerChannelKeyPerTokenValue { residual_len: 128 };
    assert!(matches!(
        kivi,
        KvLayoutStrategy::KiviPerChannelKeyPerTokenValue { residual_len: 128 }
    ));
}

#[test]
fn non_finite_inputs_are_sanitized_to_zero_without_panic() {
    let mut vals = [1.0f32; KV_QUANT_BLOCK_SIZE];
    vals[0] = f32::NAN;
    vals[17] = f32::INFINITY;
    vals[31] = f32::NEG_INFINITY;

    let b8 = KvBlockQ8_0::quantize(&vals);
    let mut out8 = [0.0f32; KV_QUANT_BLOCK_SIZE];
    b8.dequantize(&mut out8);
    assert!(out8.iter().all(|v| v.is_finite()));
    assert_eq!(out8[0], 0.0);
    assert_eq!(out8[17], 0.0);

    let b4 = KvBlockQ4_0::quantize(&vals);
    let mut out4 = [0.0f32; KV_QUANT_BLOCK_SIZE];
    b4.dequantize(&mut out4);
    assert!(out4.iter().all(|v| v.is_finite()));
}
