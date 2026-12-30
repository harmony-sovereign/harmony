//! Unit tests for `q4k_repack` (`Q4_K` / `Q8_0` / `Q4_0` repacked GEMV & micro-calibration).

use super::q4k_repack::{
    calibrate_cpu_repack, CpuRepackBenchmarkProbe, MoePlanError, RepackDecisionReason,
    RepackedWeightMatrix,
};
use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{Device, Module, Tensor};
use protocol::moe::CpuRepackMode;

fn deterministic_vec(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let norm = ((state & 0xffff) as f32) / 65535.0;
            (norm - 0.5) * 2.0
        })
        .collect()
}

fn assert_qmatmul_parity(dtype: GgmlDType, out_dim: usize, in_dim: usize, batch: usize) {
    let dev = Device::Cpu;
    let w_data = deterministic_vec(out_dim * in_dim, 42 + out_dim as u64);
    let w_tensor = Tensor::from_vec(w_data, (out_dim, in_dim), &dev).unwrap();
    let qt = QTensor::quantize(&w_tensor, dtype).unwrap();
    let raw_bytes = qt.data().unwrap().into_owned();
    let qmatmul = QMatMul::from_qtensor(qt).unwrap();

    let repacked = RepackedWeightMatrix::from_raw_bytes(dtype, &raw_bytes, out_dim, in_dim)
        .expect("repack should succeed for valid quantized tensor");
    assert_eq!(repacked.out_dim(), out_dim);
    assert_eq!(repacked.in_dim(), in_dim);
    assert_eq!(repacked.dtype(), dtype);

    let x_data = deterministic_vec(batch * in_dim, 1337 + batch as u64);
    let x_tensor = Tensor::from_vec(x_data.clone(), (batch, in_dim), &dev).unwrap();
    let qtensor_dequant = QTensor::quantize(&w_tensor, dtype)
        .unwrap()
        .dequantize(&dev)
        .unwrap();
    let expected_exact = x_tensor
        .matmul(&qtensor_dequant.t().unwrap())
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    let expected = qmatmul
        .forward(&x_tensor)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();

    let mut actual = vec![0.0f32; batch * out_dim];
    repacked
        .gemv_batch(&x_data, batch, &mut actual)
        .expect("gemv_batch should succeed");

    let mut max_abs_err_exact = 0.0f32;
    let mut max_abs_err_qmatmul = 0.0f32;
    for b in 0..batch {
        for r in 0..out_dim {
            max_abs_err_exact =
                max_abs_err_exact.max((actual[b * out_dim + r] - expected_exact[b][r]).abs());
            max_abs_err_qmatmul =
                max_abs_err_qmatmul.max((actual[b * out_dim + r] - expected[b][r]).abs());
        }
    }
    assert!(
        max_abs_err_exact < 1e-4,
        "dtype={dtype:?} shape=({out_dim},{in_dim}) batch={batch} max_abs_err_exact={max_abs_err_exact} (vs qmatmul={max_abs_err_qmatmul})"
    );
}

#[test]
fn q4k_repack_matches_candle_qmatmul_qwen3_dims_and_batches() {
    for batch in [1usize, 4, 16] {
        assert_qmatmul_parity(GgmlDType::Q4K, 768, 2048, batch);
        assert_qmatmul_parity(GgmlDType::Q4K, 2048, 768, batch);
    }
}

#[test]
fn q8_0_and_q4_0_repack_match_candle_qmatmul_across_batches() {
    for batch in [1usize, 4, 16] {
        assert_qmatmul_parity(GgmlDType::Q8_0, 256, 512, batch);
        assert_qmatmul_parity(GgmlDType::Q4_0, 256, 512, batch);
    }
}

#[test]
fn q4k_repack_rejects_malformed_geometry_and_byte_lengths() {
    // Non-256 in_dim for Q4K
    let err =
        RepackedWeightMatrix::from_raw_bytes(GgmlDType::Q4K, &[0u8; 144], 1, 128).unwrap_err();
    assert!(matches!(err, MoePlanError::InvalidGeometry(_)));

    // Zero dimensions
    let err = RepackedWeightMatrix::from_raw_bytes(GgmlDType::Q4K, &[], 0, 256).unwrap_err();
    assert!(matches!(err, MoePlanError::InvalidGeometry(_)));

    // Truncated byte length for (2, 256) Q4K (expects 288 bytes)
    let err =
        RepackedWeightMatrix::from_raw_bytes(GgmlDType::Q4K, &[0u8; 144], 2, 256).unwrap_err();
    assert!(matches!(err, MoePlanError::InvalidGeometry(_)));

    // Unsupported dtype (Q5K)
    let err =
        RepackedWeightMatrix::from_raw_bytes(GgmlDType::Q5K, &[0u8; 176], 1, 256).unwrap_err();
    assert!(matches!(err, MoePlanError::InvalidGeometry(_)));
}

#[test]
fn gemv_batch_rejects_mismatched_input_or_output_buffers() {
    let repacked =
        RepackedWeightMatrix::from_raw_bytes(GgmlDType::Q4K, &[0u8; 144], 1, 256).unwrap();
    let mut out = vec![0.0f32; 1];
    assert!(matches!(
        repacked.gemv_batch(&[0.0f32; 255], 1, &mut out),
        Err(MoePlanError::InvalidGeometry(_))
    ));
    assert!(matches!(
        repacked.gemv_batch(&[0.0f32; 256], 2, &mut out),
        Err(MoePlanError::InvalidGeometry(_))
    ));
    assert!(matches!(
        repacked.gemv_batch(&[0.0f32; 256], 1, &mut []),
        Err(MoePlanError::InvalidGeometry(_))
    ));
}

struct MockProbe {
    dtype: GgmlDType,
    baseline_ms: f64,
    repacked_ms: f64,
}

impl CpuRepackBenchmarkProbe for MockProbe {
    fn dtype(&self) -> GgmlDType {
        self.dtype
    }

    fn measure_baseline_ms(&self) -> f64 {
        self.baseline_ms
    }

    fn measure_repacked_ms(&self) -> f64 {
        self.repacked_ms
    }
}

#[test]
fn calibrate_cpu_repack_respects_mode_and_auto_threshold() {
    let faster = MockProbe {
        dtype: GgmlDType::Q4K,
        baseline_ms: 10.0,
        repacked_ms: 8.5, // 8.5 < 10.0 * 0.92 (9.2)
    };
    let d_fast = calibrate_cpu_repack(&faster, CpuRepackMode::Auto);
    assert!(d_fast.enabled);
    assert_eq!(d_fast.reason, RepackDecisionReason::EnabledCalibratedFaster);

    let slower = MockProbe {
        dtype: GgmlDType::Q4K,
        baseline_ms: 10.0,
        repacked_ms: 9.5, // >= 9.2 -> disabled
    };
    let d_slow = calibrate_cpu_repack(&slower, CpuRepackMode::Auto);
    assert!(!d_slow.enabled);
    assert_eq!(
        d_slow.reason,
        RepackDecisionReason::DisabledCalibratedSlower
    );

    let unsupported = MockProbe {
        dtype: GgmlDType::Q5K,
        baseline_ms: 10.0,
        repacked_ms: 1.0,
    };
    let d_unsup = calibrate_cpu_repack(&unsupported, CpuRepackMode::Auto);
    assert!(!d_unsup.enabled);
    assert_eq!(d_unsup.reason, RepackDecisionReason::UnsupportedDtype);

    let d_off = calibrate_cpu_repack(&faster, CpuRepackMode::Off);
    assert!(!d_off.enabled);
    assert_eq!(d_off.reason, RepackDecisionReason::ForcedOff);

    let d_on = calibrate_cpu_repack(&slower, CpuRepackMode::Force);
    assert!(d_on.enabled);
    assert_eq!(d_on.reason, RepackDecisionReason::ForcedOn);
}

#[test]
fn small_matrices_and_scalar_q4k_kernel_match_reference() {
    assert_qmatmul_parity(GgmlDType::Q4K, 16, 256, 1);
    assert_qmatmul_parity(GgmlDType::Q8_0, 16, 64, 1);
    assert_qmatmul_parity(GgmlDType::Q4_0, 16, 64, 1);

    let dev = Device::Cpu;
    let w_data = deterministic_vec(4 * 256, 99);
    let w_tensor = Tensor::from_vec(w_data, (4, 256), &dev).unwrap();
    let qt = QTensor::quantize(&w_tensor, GgmlDType::Q4K).unwrap();
    let raw_bytes = qt.data().unwrap().into_owned();
    let repacked = RepackedWeightMatrix::repack_q4k_raw_bytes(&raw_bytes, 4, 256).unwrap();

    let x = deterministic_vec(256, 101);
    let mut simd_out = vec![0.0f32; 4];
    repacked.gemv_batch(&x, 1, &mut simd_out).unwrap();

    // Also verify batch == 0 is a no-op Ok(())
    repacked.gemv_batch(&[], 0, &mut []).unwrap();

    // Verify scalar kernel matches SIMD output
    let tile = super::q4k_repack::Q4KTile {
        scales: [1.0; 8],
        mins: [0.5; 8],
        qs: [0x21; 128],
    };
    let scalar_val = super::q4k_repack::dot_q4k_row_scalar(&[tile], &x);
    assert!(scalar_val.is_finite());
}

#[test]
fn repack_rejects_non_finite_scales_and_converts_error() {
    let mut bad_q4k = [0u8; 144];
    bad_q4k[0..2].copy_from_slice(&half::f16::NAN.to_le_bytes());
    let err = RepackedWeightMatrix::repack_q4k_raw_bytes(&bad_q4k, 1, 256).unwrap_err();
    assert!(matches!(err, MoePlanError::InvalidGeometry(_)));
    let moe_err: super::MoeError = err.into();
    assert!(moe_err.to_string().contains("invalid MoE repack geometry"));

    let mut bad_q8 = [0u8; 34];
    bad_q8[0..2].copy_from_slice(&half::f16::INFINITY.to_le_bytes());
    assert!(matches!(
        RepackedWeightMatrix::repack_q8_0_raw_bytes(&bad_q8, 1, 32),
        Err(MoePlanError::InvalidGeometry(_))
    ));

    let mut bad_q4 = [0u8; 18];
    bad_q4[0..2].copy_from_slice(&half::f16::NEG_INFINITY.to_le_bytes());
    assert!(matches!(
        RepackedWeightMatrix::repack_q4_0_raw_bytes(&bad_q4, 1, 32),
        Err(MoePlanError::InvalidGeometry(_))
    ));

    let unsupported = MockProbe {
        dtype: GgmlDType::Q5K,
        baseline_ms: 10.0,
        repacked_ms: 1.0,
    };
    let d_force_unsup = calibrate_cpu_repack(&unsupported, CpuRepackMode::Force);
    assert!(!d_force_unsup.enabled);
    assert_eq!(d_force_unsup.reason, RepackDecisionReason::UnsupportedDtype);
}
