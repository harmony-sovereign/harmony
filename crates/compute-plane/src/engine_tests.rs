use super::*;
use protocol::DataType;

#[tokio::test]
async fn test_mock_backend_load_layer_slice() {
    let mut backend = MockBackend::new();
    backend.load_layer_slice(0, 8).await.unwrap();

    assert_eq!(backend.layers_loaded.len(), 1);
    assert_eq!(backend.layers_loaded[0], (0, 8));
    assert_eq!(backend.loaded_layer_count(), 8);
}

#[tokio::test]
async fn test_mock_backend_forward_activations() {
    let mut backend = MockBackend::new();
    let payload = TensorPayload::new(
        vec![1, 512, 4096],
        DataType::Fp32,
        vec![0u8; 512 * 4096 * 4],
    );

    let result = backend
        .forward_activations(payload, SessionId(1))
        .await
        .unwrap();
    assert_eq!(result.shape, vec![1, 512, 4096]);
}

#[tokio::test]
async fn forward_applies_closed_form_per_loaded_layer() {
    let mut backend = MockBackend::new();
    backend.load_layer_slice(0, 8).await.unwrap();
    let input = [1.0f32, -0.5, 0.0];
    let out = backend
        .forward_activations(TensorPayload::from_f32(vec![1, 3], &input), SessionId(1))
        .await
        .unwrap()
        .to_f32()
        .unwrap();
    for (x, y) in input.iter().zip(&out) {
        assert!((y - MockBackend::expected_after_layers(*x, 8)).abs() < 1e-6);
    }
}

#[tokio::test]
async fn test_mock_backend_speculative_verification() {
    let backend = MockBackend::new();
    let result = backend
        .verify_speculative_batch(
            vec![1, 2, 3, 4, 5],
            TensorPayload::new(vec![1, 1], DataType::Fp32, vec![]),
        )
        .await
        .unwrap();

    assert_eq!(result.accepted_count, 5);
    assert_eq!(result.batch_size, 5);
    assert_eq!(result.correction_token, None);
}

#[tokio::test]
async fn mock_answers_are_deterministic_bounded_and_counted() {
    let m = MockBackend::new();
    let (answer, used) = m
        .answer("what changed?", "## Section 3\nbody text", 100)
        .await
        .unwrap();
    assert_eq!(answer, "[Section 3] what changed?");
    assert_eq!(used, 4);
    let (cut, used) = m.answer("a b c d e f", "x", 3).await.unwrap();
    assert_eq!((cut.as_str(), used), ("[x] a b", 3));
    assert_eq!(m.answers_served(), 2);
}

#[tokio::test]
async fn mock_draft_matches_reference_until_it_misses() {
    let drafter = MockBackend::new().with_draft_miss_every(3);
    let context = vec![9u32; 11]; // last committed token at position 10
    let perfect: Vec<u32> = (1..=5).map(|i| reference_token(10 + i)).collect();

    assert_eq!(drafter.draft(&context, 5).await.unwrap(), perfect);
    assert_eq!(drafter.draft(&context, 5).await.unwrap(), perfect);
    let third = drafter.draft(&context, 5).await.unwrap();
    assert_ne!(third, perfect, "every 3rd batch misses");
    assert_eq!(third[..2], perfect[..2], "a prefix is still right");

    assert!(drafter.draft(&[], 5).await.is_err());
    assert!(drafter.draft(&context, 0).await.is_err());
    assert_eq!(
        MockBackend::new().draft(&context, 4).await.unwrap().len(),
        4
    );
}

#[tokio::test]
async fn reference_target_accepts_prefix_and_returns_correction() {
    let backend = MockBackend::new().with_reference_target();
    let last = 10u32;
    let ctx = TensorPayload::new(vec![1, 1], DataType::Fp32, vec![]).with_sequence_offset(last);

    let mut draft: Vec<u32> = (1..=4).map(|i| reference_token(last + i)).collect();
    draft[2] ^= 1; // third draft token is wrong

    let result = backend
        .verify_speculative_batch(draft, ctx.clone())
        .await
        .unwrap();
    assert_eq!(result.accepted_count, 2);
    assert_eq!(result.correction_token, Some(reference_token(last + 3)));

    let perfect: Vec<u32> = (1..=4).map(|i| reference_token(last + i)).collect();
    let result = backend
        .verify_speculative_batch(perfect, ctx)
        .await
        .unwrap();
    assert_eq!(result.accepted_count, 4);
    assert_eq!(
        result.correction_token,
        Some(reference_token(last + 5)),
        "bonus token"
    );
}
