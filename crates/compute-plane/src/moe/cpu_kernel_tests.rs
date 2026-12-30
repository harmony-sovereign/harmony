//! Unit tests for `QuantizedMoeCpuKernel` and the `DualLayoutPolicy` guard (`M7.5`).

use super::*;
use crate::kv_quant::{KvBlockQ4_0, KvBlockQ8_0};
use crate::path_safety::GgufStorageMode;
use half::f16;
use protocol::moe::CpuRepackMode;

fn naive_f64_dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn encode_f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_f16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    out
}

fn encode_q8_0_bytes(vals: &[f32]) -> (Vec<u8>, Vec<f64>) {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::new();
    let mut dequant = Vec::with_capacity(vals.len());
    for chunk in vals.as_chunks::<32>().0 {
        let blk = KvBlockQ8_0::quantize(chunk);
        out.extend_from_slice(&blk.to_bytes());
        let mut dq = [0.0f32; 32];
        blk.dequantize(&mut dq);
        dequant.extend(dq.iter().map(|&v| f64::from(v)));
    }
    (out, dequant)
}

fn encode_q4_0_bytes(vals: &[f32]) -> (Vec<u8>, Vec<f64>) {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::new();
    let mut dequant = Vec::with_capacity(vals.len());
    for chunk in vals.as_chunks::<32>().0 {
        let blk = KvBlockQ4_0::quantize(chunk);
        out.extend_from_slice(&blk.to_bytes());
        let mut dq = [0.0f32; 32];
        blk.dequantize(&mut dq);
        dequant.extend(dq.iter().map(|&v| f64::from(v)));
    }
    (out, dequant)
}

#[test]
fn simd_capability_detection_smoke() {
    let cap = CpuSimdCapability::detect();
    assert!(!cap.as_str().is_empty());
    assert!(!CpuSimdCapability::Scalar.has_simd());
    assert!(CpuSimdCapability::Avx2.has_simd());
    assert!(CpuSimdCapability::Avx512.has_simd());
    assert!(CpuSimdCapability::Neon.has_simd());
    assert_eq!(CpuSimdCapability::Scalar.as_str(), "scalar");
    assert_eq!(CpuSimdCapability::Avx2.as_str(), "avx2");
    assert_eq!(CpuSimdCapability::Avx512.as_str(), "avx512");
    assert_eq!(CpuSimdCapability::Neon.as_str(), "neon");
}

#[test]
fn cpu_kernel_f32_and_f16_match_naive_f64_reference() {
    let kernel = QuantizedMoeCpuKernel::with_capability(CpuSimdCapability::Scalar);
    assert_eq!(kernel.simd_capability(), CpuSimdCapability::Scalar);

    let weights: Vec<f32> = vec![
        0.0, -1.5, 2.25, 1e-6, -1e-6, 3.5, -0.125, 0.75, 0.0, -0.5, 1.0, -2.0, 0.25, -0.25, 4.0,
        -4.0,
    ];
    let input: Vec<f32> = vec![
        1.0, -2.0, 0.5, 1e-3, -1e-3, 0.25, 8.0, -1.0, 0.0, 3.0, -1.5, 0.5, 2.0, -2.0, 0.125, 0.25,
    ];

    let w_f32 = encode_f32_bytes(&weights);
    let got_f32 = kernel
        .dot_f32(&w_f32, QuantWeightDType::F32, &input)
        .unwrap();
    let ref_f32 = naive_f64_dot(
        &weights.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
        &input.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
    ) as f32;
    assert!((got_f32 - ref_f32).abs() <= 1e-5);

    let w_f16 = encode_f16_bytes(&weights);
    let got_f16 = kernel
        .dot_f32(&w_f16, QuantWeightDType::F16, &input)
        .unwrap();
    let ref_f16 = naive_f64_dot(
        &weights
            .iter()
            .map(|&x| f64::from(f16::from_f32(x).to_f32()))
            .collect::<Vec<_>>(),
        &input.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
    ) as f32;
    assert!((got_f16 - ref_f16).abs() <= 1e-4);
}

#[test]
fn cpu_kernel_q8_0_and_q4_0_match_naive_f64_reference() {
    let kernel = QuantizedMoeCpuKernel::new();
    let mut weights = Vec::with_capacity(64);
    let mut input = Vec::with_capacity(64);
    for i in 0..64 {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        let w = if i == 0 || i == 32 {
            0.0
        } else if i == 15 {
            1e-7
        } else {
            sign * ((i % 13) as f32 * 0.15)
        };
        weights.push(w);
        input.push(sign * ((i % 7) as f32 * 0.25 + 0.1));
    }
    let input_f64: Vec<f64> = input.iter().map(|&x| f64::from(x)).collect();

    let (w_q8, dq_q8) = encode_q8_0_bytes(&weights);
    let got_q8 = kernel
        .dot_f32(&w_q8, QuantWeightDType::Q8_0, &input)
        .unwrap();
    let ref_q8 = naive_f64_dot(&dq_q8, &input_f64) as f32;
    assert!((got_q8 - ref_q8).abs() <= 1e-4);

    let (w_q4, dq_q4) = encode_q4_0_bytes(&weights);
    let got_q4 = kernel
        .dot_f32(&w_q4, QuantWeightDType::Q4_0, &input)
        .unwrap();
    let ref_q4 = naive_f64_dot(&dq_q4, &input_f64) as f32;
    assert!((got_q4 - ref_q4).abs() <= 1e-4);
}

#[test]
fn cpu_kernel_rejects_invalid_inputs_and_malformed_blocks() {
    let kernel = QuantizedMoeCpuKernel::with_capability(CpuSimdCapability::Scalar);

    assert!(kernel.dot_f32(&[], QuantWeightDType::F32, &[]).is_err());
    assert!(kernel.dot_f32(&[0; 4], QuantWeightDType::F32, &[]).is_err());
    assert!(kernel.dot_f32(&[], QuantWeightDType::F32, &[1.0]).is_err());

    assert!(kernel
        .dot_f32(&[0; 4], QuantWeightDType::F32, &[f32::NAN])
        .is_err());
    assert!(kernel
        .dot_f32(&[0; 4], QuantWeightDType::F32, &[f32::INFINITY])
        .is_err());

    assert!(kernel
        .dot_f32(&[0; 34], QuantWeightDType::Q8_0, &[1.0; 31])
        .is_err());
    assert!(kernel
        .dot_f32(&[0; 18], QuantWeightDType::Q4_0, &[1.0; 33])
        .is_err());

    assert!(kernel
        .dot_f32(&[0; 8], QuantWeightDType::F32, &[1.0])
        .is_err());
    assert!(kernel
        .dot_f32(&[0; 33], QuantWeightDType::Q8_0, &[1.0; 32])
        .is_err());

    let nan_f32 = f32::NAN.to_le_bytes();
    assert!(kernel
        .dot_f32(&nan_f32, QuantWeightDType::F32, &[1.0])
        .is_err());

    let inf_f16 = f16::INFINITY.to_le_bytes();
    assert!(kernel
        .dot_f32(&inf_f16, QuantWeightDType::F16, &[1.0])
        .is_err());

    let mut bad_q8 = [0u8; 34];
    bad_q8[0..2].copy_from_slice(&f16::NAN.to_le_bytes());
    assert!(kernel
        .dot_f32(&bad_q8, QuantWeightDType::Q8_0, &[1.0; 32])
        .is_err());

    let mut bad_q4 = [0u8; 18];
    bad_q4[0..2].copy_from_slice(&f16::NEG_INFINITY.to_le_bytes());
    assert!(kernel
        .dot_f32(&bad_q4, QuantWeightDType::Q4_0, &[1.0; 32])
        .is_err());
}

#[test]
fn cpu_kernel_gemv_validates_dimensions_and_computes_rows() {
    let kernel = QuantizedMoeCpuKernel::default();
    assert_eq!(kernel.simd_capability(), CpuSimdCapability::detect());
    let weights = vec![1.0f32, 2.0, -3.0, 4.0];
    let bytes = encode_f32_bytes(&weights);
    let input = vec![2.0f32, 1.0];
    let mut out = vec![0.0f32; 2];

    kernel
        .gemv_bytes(
            &bytes,
            QuantWeightDType::F32,
            2,
            2,
            TensorLayout::CanonicalGguf,
            &input,
            &mut out,
        )
        .unwrap();
    assert!((out[0] - 4.0).abs() <= 1e-6);
    assert!((out[1] - (-2.0)).abs() <= 1e-6);

    assert!(kernel
        .gemv_bytes(
            &bytes,
            QuantWeightDType::F32,
            2,
            2,
            TensorLayout::CpuRepacked,
            &input,
            &mut [0.0; 1],
        )
        .is_err());
    assert!(kernel
        .gemv_bytes(
            &bytes,
            QuantWeightDType::F32,
            0,
            2,
            TensorLayout::CanonicalGguf,
            &input,
            &mut [],
        )
        .is_err());
    assert!(kernel
        .gemv_bytes(
            &bytes[..4],
            QuantWeightDType::F32,
            2,
            2,
            TensorLayout::CanonicalGguf,
            &input,
            &mut out,
        )
        .is_err());
    assert!(kernel
        .gemv_bytes(
            &bytes,
            QuantWeightDType::F32,
            2,
            2,
            TensorLayout::CanonicalGguf,
            &[1.0],
            &mut out,
        )
        .is_err());
    assert!(kernel
        .gemv_bytes(
            &[0u8; 34],
            QuantWeightDType::Q8_0,
            1,
            31,
            TensorLayout::CanonicalGguf,
            &[1.0; 31],
            &mut [0.0; 1],
        )
        .is_err());
    assert!(kernel
        .gemv_bytes(
            &[0u8; 4],
            QuantWeightDType::F32,
            2,
            0,
            TensorLayout::CanonicalGguf,
            &[],
            &mut [0.0; 2],
        )
        .is_err());
    assert!(kernel
        .gemv_bytes(
            &[0u8; 4],
            QuantWeightDType::F32,
            usize::MAX,
            4,
            TensorLayout::CanonicalGguf,
            &[1.0; 4],
            &mut [0.0; 1],
        )
        .is_err());
}

#[test]
fn dual_layout_guard_respects_off_auto_force_and_ram_caps() {
    let raw = encode_f32_bytes(&[1.0f32; 64]);
    let tensor_cpu = CanonicalExpertTensor {
        bytes: &raw,
        dtype: QuantWeightDType::F32,
        rows: 2,
        cols: 32,
        is_cuda_prefill_eligible: false,
        is_moe: true,
    };

    let mut off_policy = DualLayoutPolicy::new(
        CpuRepackMode::Off,
        GgufStorageMode::PureSafeReader,
        1024 * 1024,
    );
    assert_eq!(
        off_policy
            .plan_repack(&tensor_cpu, CpuSimdCapability::Avx2)
            .unwrap(),
        CpuRepackDecision::KeepCanonical
    );
    assert!(off_policy
        .repack_into_separate_copy(&tensor_cpu, CpuSimdCapability::Avx2)
        .unwrap()
        .is_none());
    assert_eq!(off_policy.used_repack_bytes(), 0);

    let dense_tensor = CanonicalExpertTensor {
        is_moe: false,
        ..tensor_cpu
    };
    let force_policy =
        DualLayoutPolicy::new(CpuRepackMode::Force, GgufStorageMode::AuditedMmap, 4096);
    assert_eq!(
        force_policy
            .plan_repack(&dense_tensor, CpuSimdCapability::Avx2)
            .unwrap(),
        CpuRepackDecision::KeepCanonical
    );

    let cuda_tensor = CanonicalExpertTensor {
        is_cuda_prefill_eligible: true,
        ..tensor_cpu
    };
    let mut auto_policy =
        DualLayoutPolicy::new(CpuRepackMode::Auto, GgufStorageMode::PureSafeReader, 512);
    assert_eq!(
        auto_policy
            .plan_repack(&cuda_tensor, CpuSimdCapability::Avx2)
            .unwrap(),
        CpuRepackDecision::KeepCanonical
    );
    assert_eq!(
        auto_policy
            .plan_repack(&tensor_cpu, CpuSimdCapability::Scalar)
            .unwrap(),
        CpuRepackDecision::KeepCanonical
    );
    let tight_auto =
        DualLayoutPolicy::new(CpuRepackMode::Auto, GgufStorageMode::PureSafeReader, 100);
    assert_eq!(
        tight_auto
            .plan_repack(&tensor_cpu, CpuSimdCapability::Avx2)
            .unwrap(),
        CpuRepackDecision::KeepCanonical
    );

    let repacked = auto_policy
        .repack_into_separate_copy(&tensor_cpu, CpuSimdCapability::Avx2)
        .unwrap()
        .expect("separate repacked copy");
    assert_eq!(repacked.layout(), TensorLayout::CpuRepacked);
    assert_eq!(repacked.storage_mode(), GgufStorageMode::PureSafeReader);
    assert_eq!(repacked.bytes(), raw.as_slice());
    assert_eq!(auto_policy.used_repack_bytes(), 256);

    let kernel = QuantizedMoeCpuKernel::with_capability(CpuSimdCapability::Avx2);
    let mut out = [0.0f32; 2];
    kernel
        .gemv_repacked(&repacked, &[1.0f32; 32], &mut out)
        .unwrap();
    assert!((out[0] - 32.0).abs() <= 1e-5);
    assert!((out[1] - 32.0).abs() <= 1e-5);

    let tiny_force =
        DualLayoutPolicy::new(CpuRepackMode::Force, GgufStorageMode::PureSafeReader, 128);
    assert!(tiny_force
        .plan_repack(&tensor_cpu, CpuSimdCapability::Avx2)
        .is_err());

    let mut overflow_policy = DualLayoutPolicy::new(
        CpuRepackMode::Force,
        GgufStorageMode::PureSafeReader,
        u64::MAX,
    );
    overflow_policy.used_repack_bytes = u64::MAX - 10;
    assert!(overflow_policy
        .plan_repack(&tensor_cpu, CpuSimdCapability::Avx2)
        .is_err());

    let zero_rows = CanonicalExpertTensor {
        rows: 0,
        ..tensor_cpu
    };
    assert!(zero_rows.validate().is_err());
    let bad_q8_cols = CanonicalExpertTensor {
        dtype: QuantWeightDType::Q8_0,
        rows: 1,
        cols: 31,
        ..tensor_cpu
    };
    assert!(bad_q8_cols.validate().is_err());
    let zero_cols = CanonicalExpertTensor {
        cols: 0,
        ..tensor_cpu
    };
    assert!(zero_cols.validate().is_err());
    let mut force_ok =
        DualLayoutPolicy::new(CpuRepackMode::Force, GgufStorageMode::AuditedMmap, 4096);
    assert!(force_ok
        .repack_into_separate_copy(&tensor_cpu, CpuSimdCapability::Scalar)
        .unwrap()
        .is_some());
    let bad_len = CanonicalExpertTensor {
        bytes: &raw[..4],
        ..tensor_cpu
    };
    assert!(bad_len.validate().is_err());
}

#[test]
fn cpu_kernel_gemv_parallel_threshold_matches_expected() {
    let kernel = QuantizedMoeCpuKernel::new();
    let rows = 256usize;
    let cols = 256usize;
    let weights = vec![1.0f32; rows * cols];
    let bytes = encode_f32_bytes(&weights);
    let input = vec![0.5f32; cols];
    let mut out = vec![0.0f32; rows];
    kernel
        .gemv_bytes(
            &bytes,
            QuantWeightDType::F32,
            rows,
            cols,
            TensorLayout::CanonicalGguf,
            &input,
            &mut out,
        )
        .unwrap();
    for val in out {
        assert!((val - 128.0).abs() <= 1e-5);
    }
}
