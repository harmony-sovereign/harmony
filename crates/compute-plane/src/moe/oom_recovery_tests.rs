//! Unit tests for MoE GPU OOM detection, LRU eviction, retry, CPU fallback, and bounded pool wiring (`TASK-04`).

use super::oom_recovery::{execute_with_oom_recovery, is_device_oom_error, recompute_evict_target};
use crate::candle_backend::{CandleConfig, CandleSliceBackend};
use crate::moe::placement_policy::MoeVramPolicyKind;
use crate::moe::vram_cache::{BoundedGpuExpertPool, ExpertCacheStore, ExpertCacheView};
use candle_core::Error as CandleError;
use protocol::{InferenceEngine, SessionId, TensorPayload};
use std::sync::{Arc, Mutex};

#[test]
fn oom_error_detection_matches_cuda_and_metal_only() {
    let cuda_oom =
        CandleError::Msg("DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")".into());
    assert!(is_device_oom_error(&cuda_oom));

    let generic_oom = CandleError::Msg("CUDA out of memory while allocating 256MB".into());
    assert!(is_device_oom_error(&generic_oom));

    let metal_oom = CandleError::Msg("Metal buffer allocation failed: insufficient memory".into());
    assert!(is_device_oom_error(&metal_oom));

    let shape_err = CandleError::Msg("shape mismatch in matmul: [1, 64] vs [128, 64]".into());
    assert!(!is_device_oom_error(&shape_err));

    assert_eq!(
        recompute_evict_target(3 * 1024 * 1024),
        128 * 1024 * 1024,
        "small experts must use 128 MiB minimum eviction floor"
    );
    assert_eq!(
        recompute_evict_target(64 * 1024 * 1024),
        256 * 1024 * 1024,
        "large experts must evict at least 4x single_expert_bytes"
    );
}

#[test]
fn oom_evicts_lru_and_retries_cleanly_producing_identical_output() {
    let expert_bytes = 32 * 1024 * 1024;
    let limit = 64 * 1024 * 1024;
    let pool = Arc::new(Mutex::new(BoundedGpuExpertPool::<Vec<f32>>::new(
        256 * 1024 * 1024,
    )));
    {
        let mut guard = pool.lock().unwrap();
        for eid in 0..4u16 {
            guard.insert_gpu_within_budget(10, eid, vec![eid as f32; 4], expert_bytes);
        }
        assert_eq!(guard.used_bytes(), 128 * 1024 * 1024);
    }

    let expected = vec![1.25f32, -0.5, 3.0, 0.75];
    let mut attempts = 0usize;
    let (out, report) = execute_with_oom_recovery(
        &pool,
        recompute_evict_target(expert_bytes),
        10,
        "moe_layer_forward",
        || {
            attempts += 1;
            let used = pool.lock().unwrap().used_bytes();
            if used > limit {
                return Err(CandleError::Msg(
                    "DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")".into(),
                ));
            }
            Ok(expected.clone())
        },
        || panic!("CPU fallback should not run when GPU retry succeeds"),
    )
    .expect("OOM recovery retry must succeed");

    assert_eq!(attempts, 2);
    assert_eq!(report.oom_recoveries, 1);
    assert!(report.evicted_experts > 0);
    assert!(report.reclaimed_bytes >= 128 * 1024 * 1024);
    assert!(!report.fell_back_to_cpu);

    let max_diff = out
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5);

    let stats = pool.lock().unwrap().stats();
    assert!(stats.evictions > 0);
    assert_eq!(stats.oom_recoveries, 1);
}

#[test]
fn persistent_oom_falls_back_to_cpu_and_non_oom_fails_fast() {
    let pool = Arc::new(Mutex::new(BoundedGpuExpertPool::<u32>::new(
        128 * 1024 * 1024,
    )));
    {
        let mut guard = pool.lock().unwrap();
        guard.insert_gpu_within_budget(10, 0, 42, 32 * 1024 * 1024);
    }

    let mut gpu_attempts = 0usize;
    let (val, report) = execute_with_oom_recovery(
        &pool,
        64 * 1024 * 1024,
        10,
        "moe_layer_forward",
        || {
            gpu_attempts += 1;
            Err(CandleError::Msg(
                "DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")".into(),
            ))
        },
        || Ok(vec![9.0f32, 8.0f32]),
    )
    .expect("persistent OOM must fall back to CPU cleanly");

    assert_eq!(gpu_attempts, 2);
    assert_eq!(val, vec![9.0f32, 8.0f32]);
    assert!(report.fell_back_to_cpu);
    assert_eq!(report.oom_recoveries, 1);
    assert_eq!(pool.lock().unwrap().entry_count(), 0);

    // Non-OOM error must fail fast on attempt 1 without evicting or calling CPU fallback.
    {
        let mut guard = pool.lock().unwrap();
        guard.insert_gpu_within_budget(10, 1, 99, 16 * 1024 * 1024);
    }
    let mut non_oom_attempts = 0usize;
    let err = execute_with_oom_recovery(
        &pool,
        64 * 1024 * 1024,
        10,
        "moe_layer_forward",
        || {
            non_oom_attempts += 1;
            Err::<Vec<f32>, _>(CandleError::Msg("corrupted tensor shape".into()))
        },
        || panic!("CPU fallback must not run for non-OOM errors"),
    )
    .expect_err("non-OOM error must propagate");

    assert_eq!(non_oom_attempts, 1);
    assert!(err.to_string().contains("corrupted tensor shape"));
    assert_eq!(pool.lock().unwrap().entry_count(), 1);
}

#[tokio::test]
async fn tiny_qwen3_moe_prefill_and_decode_respects_bounded_pool_and_replicas() {
    let mut cfg = CandleConfig::tiny();
    cfg.n_layers = 2;
    cfg.hidden_size = 64;
    cfg.intermediate_size = 128;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 32;
    cfg.num_experts = 8;
    cfg.num_experts_per_tok = 2;
    cfg.moe_intermediate_size = Some(64);
    cfg.norm_topk_prob = true;
    cfg.attn_bias = false;

    let pool_budget_bytes = 256 * 1024 * 1024;
    let mut backend = CandleSliceBackend::from_tiny_config(cfg, 42)
        .expect("tiny config")
        .with_usable_vram_bytes(pool_budget_bytes)
        .with_moe_vram_policy(MoeVramPolicyKind::Adaptive)
        .with_moe_vram_reserve_bytes(16 * 1024 * 1024)
        .with_moe_prewarm_bytes(0)
        .with_moe_expert_replicas(4);
    backend.load_layer_slice(0, 2).await.expect("load slice");

    let stats_init = backend
        .gpu_expert_pool_stats()
        .expect("bounded GPU expert pool must be initialized");
    assert!(stats_init.capacity_bytes <= pool_budget_bytes);

    let session = SessionId(707);
    let prefill_tokens: Vec<u32> = (0..64).map(|i| (i % 64) as u32 + 1).collect();
    let mut prefill_input = TensorPayload::from_token_ids(&prefill_tokens);
    prefill_input.sequence_offset = 0;
    let _ = backend
        .forward_activations(prefill_input, session)
        .await
        .expect("64-token prefill must succeed");

    for step in 0..16u32 {
        let mut decode_input = TensorPayload::from_token_ids(&[(step % 32) + 1]);
        decode_input.sequence_offset = 64 + step;
        let _ = backend
            .forward_activations(decode_input, session)
            .await
            .expect("decode step must succeed");
    }

    let stats_after = backend.gpu_expert_pool_stats().unwrap();
    assert!(stats_after.used_bytes <= stats_after.capacity_bytes);
}

#[test]
fn oom_recovery_covers_happy_path_empty_pool_and_retry_non_oom() {
    let empty_pool = Arc::new(Mutex::new(BoundedGpuExpertPool::<u32>::new(
        64 * 1024 * 1024,
    )));

    // 1. Happy path: attempt 1 succeeds with zero recoveries or evictions.
    let (val, report) = execute_with_oom_recovery(
        &empty_pool,
        64 * 1024 * 1024,
        0,
        "moe_layer_forward",
        || Ok(vec![2.5f32]),
        || panic!("CPU fallback must not run on happy path"),
    )
    .expect("happy path must succeed");
    assert_eq!(val, vec![2.5f32]);
    assert_eq!(report.oom_recoveries, 0);
    assert_eq!(report.evicted_experts, 0);
    assert!(!report.fell_back_to_cpu);

    // 2. Empty pool on attempt 1 OOM -> skips GPU retry and falls back to CPU immediately.
    let mut gpu_attempts = 0usize;
    let (fb_val, fb_report) = execute_with_oom_recovery(
        &empty_pool,
        64 * 1024 * 1024,
        1,
        "moe_layer_forward",
        || {
            gpu_attempts += 1;
            Err::<Vec<f32>, _>(CandleError::Msg("CUDA out of memory".into()))
        },
        || Ok(vec![7.0f32]),
    )
    .expect("empty pool OOM must fall back to CPU");
    assert_eq!(gpu_attempts, 1);
    assert_eq!(fb_val, vec![7.0f32]);
    assert!(fb_report.fell_back_to_cpu);
    assert_eq!(fb_report.oom_recoveries, 1);

    // 3. Attempt 1 OOM -> eviction -> Attempt 2 non-OOM error propagates without CPU fallback.
    {
        let mut guard = empty_pool.lock().unwrap();
        guard.insert_gpu_within_budget(2, 0, 1, 16 * 1024 * 1024);
    }
    let mut attempt = 0usize;
    let err = execute_with_oom_recovery(
        &empty_pool,
        16 * 1024 * 1024,
        2,
        "moe_layer_forward",
        || {
            attempt += 1;
            if attempt == 1 {
                Err::<Vec<f32>, _>(CandleError::Msg("CUDA_ERROR_OUT_OF_MEMORY".into()))
            } else {
                Err(CandleError::Msg("invalid dtype on retry".into()))
            }
        },
        || panic!("CPU fallback must not run when retry fails with non-OOM error"),
    )
    .expect_err("non-OOM error on retry must propagate");
    assert_eq!(attempt, 2);
    assert!(err.to_string().contains("invalid dtype on retry"));
}

struct WarnCaptureSubscriber(std::sync::Arc<std::sync::Mutex<Vec<String>>>);

impl tracing::Subscriber for WarnCaptureSubscriber {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        *metadata.level() <= tracing::Level::WARN
    }
    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        struct FieldVisitor(String);
        impl tracing::field::Visit for FieldVisitor {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                self.0.push_str(&format!(" {}={:?}", field.name(), value));
            }
        }
        let mut visitor = FieldVisitor(String::new());
        event.record(&mut visitor);
        self.0.lock().unwrap().push(visitor.0);
    }
    fn enter(&self, _span: &tracing::span::Id) {}
    fn exit(&self, _span: &tracing::span::Id) {}
}

#[test]
fn oom_recovery_emits_structured_warn_fields() {
    let logs = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let subscriber = WarnCaptureSubscriber(std::sync::Arc::clone(&logs));
    let pool = Arc::new(Mutex::new(BoundedGpuExpertPool::<u32>::new(
        128 * 1024 * 1024,
    )));
    {
        let mut guard = pool.lock().unwrap();
        guard.insert_gpu_within_budget(10, 0, 1, 32 * 1024 * 1024);
    }
    tracing::subscriber::with_default(subscriber, || {
        let _ = execute_with_oom_recovery(
            &pool,
            32 * 1024 * 1024,
            10,
            "moe_layer_forward",
            || Err::<Vec<f32>, _>(CandleError::Msg("CUDA_ERROR_OUT_OF_MEMORY".into())),
            || Ok(vec![1.0f32]),
        )
        .unwrap();
    });
    let captured = logs.lock().unwrap().join("\n");
    assert!(captured.contains("layer=10"), "missing layer: {captured}");
    assert!(
        captured.contains("op=\"moe_layer_forward\""),
        "missing op: {captured}"
    );
    assert!(
        captured.contains("evicted_experts=1"),
        "missing evicted_experts: {captured}"
    );
    assert!(
        captured.contains("reclaimed_mb="),
        "missing reclaimed_mb: {captured}"
    );
}
