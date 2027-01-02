//! TDD tests for C3 `LogitsMode` last-token / `SkipPrefill` / `TailPositions` `lm_head` gate.

use super::model::{Head, LinearWeight};
use super::*;
use candle_core::{DType, Device, Tensor};
use protocol::{
    DataType, ForwardExecOptions, InferenceEngine, LogitsMode, SessionId, TensorPayload,
};

fn make_tiny_moe_cfg(vocab_size: usize) -> CandleConfig {
    let mut cfg = CandleConfig::tiny();
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.n_layers = 2;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 8;
    cfg.vocab_size = vocab_size;
    cfg.max_positions = 256;
    cfg
}

#[tokio::test]
async fn skip_prefill_commits_kv_without_running_lm_head_and_matches_decode() {
    let cfg = make_tiny_moe_cfg(64);
    let mut backend_skip = CandleSliceBackend::from_tiny_config(cfg.clone(), 42).expect("skip");
    backend_skip
        .load_layer_slice(0, 2)
        .await
        .expect("load skip");
    let mut backend_ref = CandleSliceBackend::from_tiny_config(cfg, 42).expect("ref");
    backend_ref.load_layer_slice(0, 2).await.expect("load ref");

    let prompt: Vec<u32> = (0..64).map(|i| (i % 60 + 1) as u32).collect();
    let prefill_payload = TensorPayload::from_token_ids(&prompt);

    let ref_prefill = backend_ref
        .forward_activations_with_options(
            prefill_payload.clone(),
            SessionId(1),
            ForwardExecOptions {
                logits_mode: LogitsMode::FullChunkCapped,
                ..Default::default()
            },
        )
        .await
        .expect("ref prefill");
    assert_eq!(ref_prefill.shape, vec![1, 64, 64]);

    let skip_prefill = backend_skip
        .forward_activations_with_options(
            prefill_payload,
            SessionId(1),
            ForwardExecOptions {
                logits_mode: LogitsMode::SkipPrefill,
                ..Default::default()
            },
        )
        .await
        .expect("skip prefill");
    assert_eq!(skip_prefill.shape, vec![1, 0, 0]);
    assert_eq!(skip_prefill.dtype, DataType::Fp32);
    assert!(skip_prefill.data.is_empty());
    let skip_metrics = backend_skip
        .last_phase_metrics()
        .expect("skip phase metrics");
    assert_eq!(skip_metrics.head_lm_ms, 0.0);

    let mut next_tok = TensorPayload::from_token_ids(&[7]);
    next_tok.sequence_offset = 64;
    let ref_decode = backend_ref
        .forward_activations_with_options(
            next_tok.clone(),
            SessionId(1),
            ForwardExecOptions {
                logits_mode: LogitsMode::FullChunkCapped,
                ..Default::default()
            },
        )
        .await
        .expect("ref decode");
    let last_decode = backend_skip
        .forward_activations_with_options(
            next_tok,
            SessionId(1),
            ForwardExecOptions {
                logits_mode: LogitsMode::LastTokenOnly,
                ..Default::default()
            },
        )
        .await
        .expect("last decode");
    assert_eq!(last_decode.shape, vec![1, 1, 64]);
    let ref_f32 = ref_decode.to_f32().expect("ref_f32");
    let last_f32 = last_decode.to_f32().expect("last_f32");
    let max_diff = ref_f32
        .iter()
        .zip(last_f32.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff == 0.0,
        "KV state after SkipPrefill must match FullChunkCapped bit-for-bit (max_diff={max_diff})"
    );
}

#[tokio::test]
async fn last_token_only_and_tail_positions_match_full_chunk_tail_logits() {
    let cfg = make_tiny_moe_cfg(64);
    let mut backend_full = CandleSliceBackend::from_tiny_config(cfg.clone(), 99).expect("full");
    backend_full
        .load_layer_slice(0, 2)
        .await
        .expect("load full");
    let mut backend_last = CandleSliceBackend::from_tiny_config(cfg.clone(), 99).expect("last");
    backend_last
        .load_layer_slice(0, 2)
        .await
        .expect("load last");
    let mut backend_tail = CandleSliceBackend::from_tiny_config(cfg, 99).expect("tail");
    backend_tail
        .load_layer_slice(0, 2)
        .await
        .expect("load tail");

    let tokens: Vec<u32> = vec![3, 11, 22, 33, 44, 55, 12, 8];
    let payload = TensorPayload::from_token_ids(&tokens);

    let full = backend_full
        .forward_activations_with_options(
            payload.clone(),
            SessionId(2),
            ForwardExecOptions {
                logits_mode: LogitsMode::FullChunkCapped,
                ..Default::default()
            },
        )
        .await
        .expect("full");
    assert_eq!(full.shape, vec![1, 8, 64]);
    let full_f32 = full.to_f32().expect("full_f32");

    let last = backend_last
        .forward_activations_with_options(
            payload.clone(),
            SessionId(2),
            ForwardExecOptions {
                logits_mode: LogitsMode::LastTokenOnly,
                ..Default::default()
            },
        )
        .await
        .expect("last");
    assert_eq!(last.shape, vec![1, 1, 64]);
    let last_f32 = last.to_f32().expect("last_f32");
    assert_eq!(last_f32.as_slice(), &full_f32[7 * 64..8 * 64]);

    let tail = backend_tail
        .forward_activations_with_options(
            payload,
            SessionId(2),
            ForwardExecOptions {
                logits_mode: LogitsMode::TailPositions(5),
                ..Default::default()
            },
        )
        .await
        .expect("tail");
    assert_eq!(tail.shape, vec![1, 5, 64]);
    assert_eq!(tail.sequence_offset, 3);
    let tail_f32 = tail.to_f32().expect("tail_f32");
    assert_eq!(tail_f32.as_slice(), &full_f32[3 * 64..8 * 64]);
}

#[test]
fn head_forward_with_mode_large_vocab_skip_prefill_allocates_zero_logits() {
    let vocab = 151_936usize;
    let hidden = 8usize;
    let seq_len = 64usize;
    let norm = Tensor::ones((hidden,), DType::F32, &Device::Cpu).expect("norm");
    let lm_w = Tensor::zeros((hidden, vocab), DType::F32, &Device::Cpu).expect("lm_w");
    let head = Head {
        norm,
        lm_head: LinearWeight::Dense(lm_w),
    };
    let x = Tensor::ones((1, seq_len, hidden), DType::F32, &Device::Cpu).expect("x");

    let skipped = head
        .forward_with_mode(&x, 1e-5, LogitsMode::SkipPrefill, MAX_LOGIT_ROWS)
        .expect("skip");
    assert!(skipped.is_none(), "SkipPrefill must return None");

    let (last_t, last_rows) = head
        .forward_with_mode(&x, 1e-5, LogitsMode::LastTokenOnly, MAX_LOGIT_ROWS)
        .expect("last")
        .expect("some last");
    assert_eq!(last_rows, 1);
    assert_eq!(last_t.dims(), &[1, 1, vocab]);

    let (tail_t, tail_rows) = head
        .forward_with_mode(&x, 1e-5, LogitsMode::TailPositions(0), MAX_LOGIT_ROWS)
        .expect("tail 0 clamped to 1")
        .expect("some tail");
    assert_eq!(tail_rows, 1);
    assert_eq!(tail_t.dims(), &[1, 1, vocab]);

    let (capped_t, capped_rows) = head
        .forward_with_mode(&x, 1e-5, LogitsMode::FullChunkCapped, 16)
        .expect("capped")
        .expect("some capped");
    assert_eq!(capped_rows, 16);
    assert_eq!(capped_t.dims(), &[1, 16, vocab]);

    let empty_x = Tensor::ones((1, 0, hidden), DType::F32, &Device::Cpu).expect("empty_x");
    let empty_out = head
        .forward_with_mode(&empty_x, 1e-5, LogitsMode::LastTokenOnly, MAX_LOGIT_ROWS)
        .expect("empty");
    assert!(empty_out.is_none());
}
