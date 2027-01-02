//! Synthetic GPU-free incident replay suite (`TASK-16` / C7).
//!
//! Reproduces all four production incident signatures deterministically without
//! requiring CUDA hardware:
//! 1. `0`-miss CPU-dominant vs. VRAM-promoted decode (T1/T2 budgets).
//! 2. Cold-miss burst (`misses=107`, exclusive `gguf_load_ms` accounting).
//! 3. Linear `seq_offset` scaling (`21..148..2048+`) proving `moe_router_gate_ms`
//!    stays `O(1)` while `kv_attn_ms` scales.
//! 4. 64-token Federated RAG prefill `lm_head` gate, non-polluting prefill,
//!    on-OOM LRU eviction + retry, and failover session cleanup.

use std::sync::Mutex;

use candle_core::Error as CandleError;
use compute_plane::moe::oom_recovery::{execute_with_oom_recovery, recompute_evict_target};
use compute_plane::moe::placement_policy::{
    ExpertPlacementPolicy, ExpertStepContext, LegacyStaticSplitPolicy, StepExpertBranch,
    VramFirstAdaptiveConfig, VramFirstAdaptivePolicy,
};
use compute_plane::moe::vram_cache::{
    compute_expert_pool_budget, BoundedGpuExpertPool, CacheInsertOutcome, ExpertCacheStore,
    ExpertCacheView,
};
use compute_plane::moe::ExpertExecBranch;
use compute_plane::telemetry::phase_timer::{Clock, MockClock, StageTimer};
use compute_plane::{CandleConfig, CandleSliceBackend};
use protocol::moe::MoeTelemetrySnapshot;
use protocol::{ForwardExecOptions, InferenceEngine, LogitsMode, SessionId, TensorPayload};

#[test]
fn replay_zero_miss_cpu_dominant_vs_vram_promoted_decode() {
    // T1 (GTX 1070 8 GiB): ~4016 MiB expert pool after trunk/KV/workspace reserves.
    let t1_pool_bytes = compute_expert_pool_budget(
        7400 * 1024 * 1024,
        3000 * 1024 * 1024,
        256 * 1024 * 1024,
        128 * 1024 * 1024,
    );
    // T2 (GTX 1660 6 GiB): ~1254 MiB expert pool after clamped budget & reserves.
    let t2_pool_bytes = compute_expert_pool_budget(
        4674 * 1024 * 1024,
        3100 * 1024 * 1024,
        192 * 1024 * 1024,
        128 * 1024 * 1024,
    );
    assert!(t1_pool_bytes >= 3900 * 1024 * 1024);
    assert!(t2_pool_bytes >= 1200 * 1024 * 1024);

    let single_expert_bytes = 2_800_000u64; // ~2.67 MiB per Q4_K_M expert
    let hot_experts: Vec<u16> = vec![90, 91, 92, 93, 94, 95, 96, 97]; // All above legacy cutoff=87

    // Baseline incident: LegacyStaticSplitPolicy routes 87..128 to CpuRam forever.
    let legacy_pool: BoundedGpuExpertPool<u32> = BoundedGpuExpertPool::new(t2_pool_bytes);
    let mut legacy = LegacyStaticSplitPolicy;
    let legacy_ctx = ExpertStepContext {
        layer_idx: 10,
        num_experts: 128,
        seq_len: 1,
        routed_experts: &hot_experts,
        single_expert_bytes,
        legacy_resident_cutoff: 87,
    };
    let legacy_plan = legacy.decide_step(&legacy_ctx, &legacy_pool);
    assert_eq!(legacy_plan.resident_hits, 0);
    assert_eq!(legacy_plan.cpu_experts.len(), 8);
    assert!(legacy_plan
        .decisions
        .iter()
        .all(|d| d.branch == StepExpertBranch::CpuRam));

    // Adaptive VRAM-first policy: promotes hot experts across 0..128 until 0-miss GPU decode.
    let mut adaptive_pool: BoundedGpuExpertPool<u32> = BoundedGpuExpertPool::new(t2_pool_bytes);
    let mut adaptive = VramFirstAdaptivePolicy::new(VramFirstAdaptiveConfig {
        max_promotions_per_layer_step: 4,
        ..Default::default()
    });

    for step in 0..3 {
        let plan = adaptive.decide_step(&legacy_ctx, &adaptive_pool);
        if step < 2 {
            assert_eq!(plan.promote_experts.len(), 4);
            for &exp in &plan.promote_experts {
                let outcome = adaptive_pool.insert_gpu_within_budget(
                    10,
                    exp,
                    exp as u32,
                    single_expert_bytes,
                );
                assert!(matches!(outcome, CacheInsertOutcome::Inserted { .. }));
            }
        } else {
            assert_eq!(plan.resident_hits, 8);
            assert!(plan.promote_experts.is_empty());
            assert!(plan.cpu_experts.is_empty());
            assert!(plan
                .decisions
                .iter()
                .all(|d| d.branch == StepExpertBranch::GpuResident));
        }
    }

    let stats = adaptive_pool.stats();
    assert_eq!(stats.entry_count, 8);
    assert_eq!(stats.used_bytes, 8 * single_expert_bytes);
}

#[test]
fn replay_cold_miss_burst_107_exclusive_gguf_accounting() {
    let clock = MockClock::new(1_000_000);
    let mut timer = StageTimer::new(&clock);

    // Replay 107 cold-miss expert loads: each takes 3.0 ms total, consisting of
    // 2.0 ms GGUF load + 0.4 ms H2D + 0.1 ms D2H + 0.5 ms exclusive GPU compute.
    for _ in 0..107 {
        let t_expert = clock.now_nanos();
        clock.advance_ms(2.0); // GGUF I/O + QTensor parse
        clock.advance_ms(0.4); // H2D upload
        clock.advance_ms(0.5); // Expert matmul compute
        clock.advance_ms(0.1); // D2H
        let total_ns = timer.span_elapsed_ns(t_expert);
        timer.record_expert_exec(
            ExpertExecBranch::GpuPciePrefetch,
            total_ns,
            2_000_000,
            400_000,
            100_000,
        );
    }

    let metrics = timer.finalize_now();
    assert!((metrics.total_ms - 321.0).abs() < 1e-6);
    assert!((metrics.gguf_load_ms - 214.0).abs() < 1e-6);
    assert!((metrics.h2d_ms - 42.8).abs() < 1e-6);
    assert!((metrics.d2h_ms - 10.7).abs() < 1e-6);
    // Exclusive compute must NOT double-count gguf_load_ms / h2d_ms / d2h_ms.
    assert!((metrics.moe_gpu_expert_compute_ms - 53.5).abs() < 1e-6);
    assert_eq!(metrics.moe_cpu_expert_compute_ms, 0.0);
    assert!(metrics.unaccounted_ms < 1e-6);

    let mut snap = MoeTelemetrySnapshot::default();
    metrics.apply_to_snapshot(&mut snap);
    assert!((snap.gguf_load_ms - 214.0).abs() < 1e-6);
    assert!((snap.moe_gpu_compute_exclusive_ms - 53.5).abs() < 1e-6);
}

#[test]
fn replay_linear_seq_offset_scaling_router_o1_vs_kv_attn() {
    let seq_offsets = [21usize, 64, 148, 512, 1024, 2048];
    let mut router_samples = Vec::with_capacity(seq_offsets.len());
    let mut kv_attn_samples = Vec::with_capacity(seq_offsets.len());

    for &seq_offset in &seq_offsets {
        let clock = MockClock::new(0);
        let mut timer = StageTimer::new(&clock);

        let t0 = clock.now_nanos();
        clock.advance_ms(0.15);
        timer.record_embed_wire_in(timer.span_elapsed_ns(t0));

        // GQA KV-cache attention scales linearly with seq_offset.
        let t_attn = clock.now_nanos();
        clock.advance_ms(0.5 + 0.015 * seq_offset as f64);
        timer.record_kv_attn(timer.span_elapsed_ns(t_attn));

        // Router gate + norm stays O(1) independent of seq_offset.
        let t_router = clock.now_nanos();
        clock.advance_ms(0.35);
        timer.record_router_gate(timer.span_elapsed_ns(t_router));

        let t_head = clock.now_nanos();
        clock.advance_ms(1.9);
        timer.record_head_lm(timer.span_elapsed_ns(t_head));

        let t_kv = clock.now_nanos();
        clock.advance_ms(0.05);
        timer.record_kv_commit(timer.span_elapsed_ns(t_kv));

        let t_wire = clock.now_nanos();
        clock.advance_ms(0.1);
        timer.record_wire_out(timer.span_elapsed_ns(t_wire));

        let m = timer.finalize_now();
        assert!(
            m.unaccounted_ms < 0.01,
            "unaccounted_ms={} at seq_offset={seq_offset}",
            m.unaccounted_ms
        );
        router_samples.push(m.moe_router_gate_ms);
        kv_attn_samples.push(m.kv_attn_ms);
    }

    for &r in &router_samples {
        assert!((r - 0.35).abs() < 1e-3, "router gate drifted: {r}");
    }
    for pair in kv_attn_samples.windows(2) {
        assert!(
            pair[1] > pair[0],
            "kv_attn_ms did not scale: {} -> {}",
            pair[0],
            pair[1]
        );
    }
    assert!(kv_attn_samples[5] > kv_attn_samples[0] * 20.0);
}

#[tokio::test]
async fn replay_64_tok_rag_prefill_oom_lru_eviction_retry_and_session_gc() {
    // 1. Non-polluting prefill: 64-token prefill routes missed experts to transient scratch,
    //    leaving the resident decode pool unpolluted.
    let single_expert_bytes = 2_800_000u64;
    let pool_cap = 16 * single_expert_bytes;
    let mut pool = BoundedGpuExpertPool::new(pool_cap);
    for exp in 0..8u16 {
        let res = pool.insert_gpu_within_budget(10, exp, exp as u32, single_expert_bytes);
        assert!(matches!(res, CacheInsertOutcome::Inserted { .. }));
    }
    assert_eq!(pool.entry_count(), 8);

    let mut adaptive = VramFirstAdaptivePolicy::new(VramFirstAdaptiveConfig::default());
    let prefill_experts: Vec<u16> = (20..28).collect();
    let prefill_ctx = ExpertStepContext {
        layer_idx: 10,
        num_experts: 128,
        seq_len: 64,
        routed_experts: &prefill_experts,
        single_expert_bytes,
        legacy_resident_cutoff: 87,
    };
    let prefill_plan = adaptive.decide_step(&prefill_ctx, &pool);
    assert!(prefill_plan.promote_experts.is_empty());
    assert_eq!(prefill_plan.transient_scratch_experts.len(), 8);
    assert_eq!(pool.entry_count(), 8);

    // 2. On-OOM LRU eviction + GPU retry succeeds without falling back to CPU.
    let pool_mutex = Mutex::new(pool);
    let min_evict = recompute_evict_target(single_expert_bytes);
    let mut attempts = 0usize;
    let (val, report) = execute_with_oom_recovery(
        &pool_mutex,
        min_evict,
        10,
        "moe_layer_forward",
        || {
            attempts += 1;
            if attempts == 1 {
                Err(CandleError::Msg(
                    "CUDA_ERROR_OUT_OF_MEMORY: out of memory".to_string(),
                ))
            } else {
                Ok(42usize)
            }
        },
        || Ok(0usize),
    )
    .expect("OOM recovery must succeed on retry");

    assert_eq!(val, 42);
    assert_eq!(attempts, 2);
    assert_eq!(report.oom_recoveries, 1);
    assert!(report.evicted_experts > 0);
    assert!(report.reclaimed_bytes > 0);
    assert!(!report.fell_back_to_cpu);

    // 3. 64-token RAG prefill with LogitsMode::SkipPrefill skips lm_head & commits KV,
    //    and evict_session prevents zombie KV session pile-up on failover.
    let mut cfg = CandleConfig::tiny();
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.n_layers = 2;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 8;
    cfg.vocab_size = 64;
    cfg.max_positions = 256;

    let mut backend = CandleSliceBackend::from_tiny_config(cfg, 7).expect("backend");
    backend.load_layer_slice(0, 2).await.expect("load slice");

    let prompt: Vec<u32> = (0..64).map(|i| (i % 60 + 1) as u32).collect();
    let skip_out = backend
        .forward_activations_with_options(
            TensorPayload::from_token_ids(&prompt),
            SessionId(9001),
            ForwardExecOptions {
                logits_mode: LogitsMode::SkipPrefill,
                ..Default::default()
            },
        )
        .await
        .expect("skip prefill");
    assert_eq!(skip_out.shape, vec![1, 0, 0]);
    assert!(skip_out.data.is_empty());
    let metrics = backend.last_phase_metrics().expect("phase metrics");
    assert_eq!(metrics.head_lm_ms, 0.0);

    // Subsequent 1-token decode at offset 64 with LastTokenOnly produces [1, 1, 64] logits.
    let mut decode_in = TensorPayload::from_token_ids(&[5]);
    decode_in.sequence_offset = 64;
    let decode_out = backend
        .forward_activations_with_options(
            decode_in,
            SessionId(9001),
            ForwardExecOptions {
                logits_mode: LogitsMode::LastTokenOnly,
                ..Default::default()
            },
        )
        .await
        .expect("last token decode");
    assert_eq!(decode_out.shape, vec![1, 1, 64]);

    // Evicting the session frees its KV state cleanly (no zombie session pile-up).
    let before_evict = backend.kv_memory_stats();
    assert!(before_evict.stored_bytes > 0);
    backend
        .evict_kv_cache(SessionId(9001), 0)
        .await
        .expect("evict kv cache");
    let after_evict = backend.kv_memory_stats();
    assert!(after_evict.stored_bytes < before_evict.stored_bytes);
}
