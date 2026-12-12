use super::*;
use crate::candle_backend::{CandleConfig, CandleSliceBackend};
use protocol::{InferenceEngine, SessionId, TensorPayload};

#[test]
fn test_early_exit_gate_disabled_at_threshold_1_0_and_shallow_layers() {
    let gate = SoftmaxMarginEarlyExitGate::default();
    let peaked = [10.0f32, 0.0, 0.0, 0.0];

    // Threshold 1.0 disables early exit even on a peaked distribution at sufficient depth.
    assert!(gate.evaluate(&peaked, 16, 32, 1.0).is_none());

    // Shallow layers (< 0.5 depth ratio) never early-exit.
    assert!(gate.evaluate(&peaked, 4, 32, 0.85).is_none());

    // Ambiguous logits below threshold do not exit.
    let flat = [2.0f32, 1.9, 0.0, 0.0];
    assert!(gate.evaluate(&flat, 16, 32, 0.85).is_none());

    // Peaked logit row at layer 16/32 (0.5 depth) with threshold 0.85 triggers early exit.
    let decision = gate
        .evaluate(&peaked, 16, 32, 0.85)
        .expect("peaked logits at half depth must trigger early exit");
    assert_eq!(decision.token_id, 0);
    assert_eq!(decision.exited_at_layer, 16);
    assert!(
        decision.confidence >= 0.85,
        "confidence {} < 0.85",
        decision.confidence
    );
}

#[tokio::test]
async fn test_candle_non_terminal_slice_evaluates_early_exit_head() {
    let mut cfg = CandleConfig::tiny();
    cfg.n_layers = 8;
    let mut stage0 = CandleSliceBackend::from_tiny_config(cfg.clone(), 17).unwrap();
    stage0.load_layer_slice(0, 4).await.unwrap();

    let hidden = stage0
        .forward_activations(
            TensorPayload::from_token_ids(&[12, 24]).with_sequence_offset(0),
            SessionId(1),
        )
        .await
        .unwrap();

    // Threshold 1.0 never exits.
    assert!(stage0
        .evaluate_early_exit(&hidden, 4, 8, 1.0)
        .await
        .unwrap()
        .is_none());

    // Permissive threshold projects through exit_head and yields a decision at layer 4.
    let decision = stage0
        .evaluate_early_exit(&hidden, 4, 8, 0.0)
        .await
        .unwrap()
        .expect("non-terminal slice with exit_head should produce decision at threshold 0.0");
    assert_eq!(decision.exited_at_layer, 4);
    assert!((decision.token_id as usize) < cfg.vocab_size);
}
