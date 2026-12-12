use super::*;

fn seeded_vec(seed: u64, dim: usize, outlier_scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(dim);
    for i in 0..dim {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let unit = (z >> 40) as f32 / (1u64 << 24) as f32;
        let mut v = unit * 2.0 - 1.0;
        if i == (seed as usize % dim) {
            v *= outlier_scale;
        }
        out.push(v);
    }
    out
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let na = dot(a, a).sqrt();
    let nb = dot(b, b).sqrt();
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot(a, b) / (na * nb)
}

fn softmax(xs: &[f32]) -> Vec<f32> {
    let max_v = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = xs.iter().map(|&x| (x - max_v).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

#[test]
fn test_walsh_hadamard_orthogonality_and_outlier_flattening() {
    let dim = 128;
    let x = seeded_vec(42, dim, 25.0);
    let y = seeded_vec(99, dim, 15.0);

    let rx = walsh_hadamard_rotate(&x, TURBOQUANT_POLAR_SEED);
    let ry = walsh_hadamard_rotate(&y, TURBOQUANT_POLAR_SEED);
    assert_eq!(rx.len(), dim);

    // H^T H = I: inverse rotation recovers exact vector
    let recovered = walsh_hadamard_unrotate(&rx, dim, TURBOQUANT_POLAR_SEED);
    let max_err = x
        .iter()
        .zip(recovered.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-5, "H^T H = I violated: max_err={max_err}");

    // Inner product & norm preservation
    let orig_dot = dot(&x, &y);
    let rot_dot = dot(&rx, &ry);
    assert!((orig_dot - rot_dot).abs() < 1e-3, "{orig_dot} vs {rot_dot}");

    // Outlier flattening: peak-to-RMS crest factor drops dramatically
    let max_before = x.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let max_after = rx.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(
        max_after < max_before * 0.45,
        "expected outlier flattening: before={max_before}, after={max_after}"
    );
}

fn normalize_unit_rms(mut v: Vec<f32>) -> Vec<f32> {
    let rms = (v.iter().map(|x| x * x).sum::<f32>() / (v.len() as f32)).sqrt();
    if rms > 0.0 {
        for x in &mut v {
            *x /= rms;
        }
    }
    v
}

#[test]
fn test_turboquant_unbiased_inner_product_attention_cosine_and_compression() {
    let dim = 128;
    let num_keys = 64;
    let codec = TurboQuantCodec::default();

    // Heavy-outlier post-RMSNorm Q/K head vectors (12x channel outlier spikes)
    let query = normalize_unit_rms(seeded_vec(7, dim, 12.0));
    let mut keys = Vec::with_capacity(num_keys);
    for k in 0..num_keys {
        let mut key = normalize_unit_rms(seeded_vec(1000 + k as u64, dim, 10.0));
        if k % 8 == 0 {
            let mix = 0.45 + 0.05 * ((k / 8) as f32);
            for i in 0..dim {
                key[i] = mix * query[i] + (1.0 - mix) * key[i];
            }
            key = normalize_unit_rms(key);
        }
        keys.push(key);
    }

    let batch = quantize_batch(&codec, &keys);
    let fp16_bytes = num_keys * dim * 2;
    let tq_bytes = batch.wire_bytes();
    let ratio = fp16_bytes as f64 / tq_bytes as f64;
    assert!(
        ratio >= 4.5,
        "expected >= 4.5x compression vs FP16, got {ratio:.2}x ({tq_bytes} B vs {fp16_bytes} B)"
    );

    let scale = 1.0 / (dim as f32).sqrt();
    let exact_scores: Vec<f32> = keys.iter().map(|k| dot(&query, k) * scale).collect();
    let approx_scores = asymmetric_attention_scores(&codec, &query, &batch, scale)
        .expect("valid batch attention scores");

    // Unbiasedness: mean signed error across keys is near zero
    let mean_bias: f32 = exact_scores
        .iter()
        .zip(approx_scores.iter())
        .map(|(e, a)| a - e)
        .sum::<f32>()
        / num_keys as f32;
    assert!(
        mean_bias.abs() < 0.05,
        "expected unbiased QJL inner product, mean signed bias = {mean_bias}"
    );

    let logit_cos = cosine(&exact_scores, &approx_scores);
    assert!(
        logit_cos >= 0.99,
        "expected >= 0.99 raw attention logit cosine similarity, got {logit_cos:.5}"
    );

    let exact_probs = softmax(&exact_scores);
    let approx_probs = softmax(&approx_scores);
    let attn_cos = cosine(&exact_probs, &approx_probs);
    assert!(
        attn_cos >= 0.995,
        "expected >= 0.995 attention distribution cosine similarity, got {attn_cos:.5}"
    );

    // Batch dequantize round-trip
    let dequantized = dequantize_batch(&codec, &batch).expect("valid batch dequantize");
    assert_eq!(dequantized.len(), num_keys);
    assert_eq!(dequantized[0].len(), dim);
}

#[test]
fn test_dequantize_and_scoring_reject_malformed_wire_batches_without_rayon_panic() {
    let codec = TurboQuantCodec::default();
    let dim = 64usize;
    let keys: Vec<Vec<f32>> = (0..64).map(|i| seeded_vec(i as u64, dim, 2.0)).collect();
    let valid = quantize_batch(&codec, &keys);
    let query = seeded_vec(999, dim, 1.0);

    // 1. Truncated norms_f16 with count >= PARALLEL_ROW_THRESHOLD (64)
    let mut bad_norms = valid.clone();
    bad_norms.norms_f16.clear();
    assert!(dequantize_batch(&codec, &bad_norms).is_err());
    assert!(dequantize_contiguous(&codec, &bad_norms).is_err());
    assert!(asymmetric_attention_scores(&codec, &query, &bad_norms, 1.0).is_err());

    // 2. Truncated polar_data with count = 64
    let mut bad_polar = valid.clone();
    bad_polar.polar_data = Bytes::from_static(&[0u8; 8]);
    assert!(dequantize_batch(&codec, &bad_polar).is_err());
    assert!(asymmetric_attention_scores(&codec, &query, &bad_polar, 1.0).is_err());

    // 3. Truncated qjl_data with count = 64
    let mut bad_qjl = valid.clone();
    bad_qjl.qjl_data = Bytes::from_static(&[0u8; 8]);
    assert!(dequantize_batch(&codec, &bad_qjl).is_err());
    assert!(asymmetric_attention_scores(&codec, &query, &bad_qjl, 1.0).is_err());

    // 4. Forged count = u32::MAX overflow
    let mut overflow_count = valid.clone();
    overflow_count.count = u32::MAX;
    assert!(dequantize_batch(&codec, &overflow_count).is_err());
    assert!(dequantize_contiguous(&codec, &overflow_count).is_err());
    assert!(asymmetric_attention_scores(&codec, &query, &overflow_count, 1.0).is_err());

    // 5. Forged row byte stride mismatch
    let mut bad_stride = valid.clone();
    bad_stride.polar_row_bytes = 0;
    assert!(dequantize_batch(&codec, &bad_stride).is_err());

    // 6. Query dimension mismatch on asymmetric_attention_scores
    let wrong_query = seeded_vec(1, 32, 1.0);
    assert!(asymmetric_attention_scores(&codec, &wrong_query, &valid, 1.0).is_err());
}
