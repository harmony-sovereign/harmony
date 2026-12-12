use super::*;

fn tensor(values: &[f32]) -> TensorPayload {
    TensorPayload::from_f32(vec![1, values.len() as u32], values)
}

#[test]
fn identical_tensors_agree_perfectly() {
    let a = tensor(&[0.5, -1.0, 2.0, 0.25]);
    let c = compare_activations(&a, &a.clone()).unwrap();
    assert!((c.cosine - 1.0).abs() < 1e-6);
    assert_eq!(c.max_abs_error, 0.0);
    assert!(c.agrees(DEFAULT_COSINE_TOLERANCE));
}

#[test]
fn int8_noise_agrees_but_corruption_does_not() {
    let values: Vec<f32> = (0..512)
        .map(|i| ((i * 37 % 200) as f32 - 100.0) / 50.0)
        .collect();
    let fp32 = tensor(&values);
    let int8 = ActivationQuantizer::new(128)
        .quantize_payload(&fp32)
        .unwrap();
    let noisy = compare_activations(&fp32, &int8).unwrap();
    assert!(
        noisy.agrees(DEFAULT_COSINE_TOLERANCE),
        "cosine {}",
        noisy.cosine
    );

    let flipped: Vec<f32> = values
        .iter()
        .enumerate()
        .map(|(i, v)| if i % 2 == 0 { -v } else { *v })
        .collect();
    let bad = compare_activations(&fp32, &tensor(&flipped)).unwrap();
    assert!(
        !bad.agrees(DEFAULT_COSINE_TOLERANCE),
        "cosine {}",
        bad.cosine
    );

    let scaled: Vec<f32> = values.iter().map(|v| v * 1.5 + 0.7).collect();
    assert!(!compare_activations(&fp32, &tensor(&scaled))
        .unwrap()
        .agrees(0.9999));
}

#[test]
fn degenerate_inputs_are_handled() {
    let zero = tensor(&[0.0; 4]);
    assert_eq!(compare_activations(&zero, &zero).unwrap().cosine, 1.0);
    assert_eq!(
        compare_activations(&zero, &tensor(&[1.0, 0.0, 0.0, 0.0]))
            .unwrap()
            .cosine,
        0.0
    );
    let nan = tensor(&[f32::NAN, 1.0, 1.0, 1.0]);
    assert!(!compare_activations(&nan, &tensor(&[1.0; 4]))
        .unwrap()
        .agrees(0.0));
    assert!(
        compare_activations(&tensor(&[1.0, 2.0]), &tensor(&[1.0, 2.0, 3.0])).is_err(),
        "shape mismatch"
    );
    assert!(compare_activations(&TensorPayload::from_token_ids(&[1]), &tensor(&[1.0])).is_err());
}
