//! Deterministic unit tests for `telemetry::phase_timer`.

use super::*;

fn ms_to_ns(ms: f64) -> u64 {
    (ms * 1_000_000.0).round() as u64
}

fn approx_eq(a: f64, b: f64, eps: f64) -> bool {
    (a - b).abs() <= eps
}

#[test]
fn replay_t1_cold_burst_separates_nested_gguf_from_cpu_compute() {
    let clock = MockClock::new(1_000_000);
    let mut timer = StageTimer::new(&clock);

    timer.record_embed_wire_in(ms_to_ns(0.3));
    timer.record_kv_attn(ms_to_ns(2.9));
    timer.record_router_gate(ms_to_ns(0.45));
    // T1 seq_offset=21: total=486.2 ms, raw cpu_including_gguf=458.0 ms, gguf=221.3 ms
    timer.record_expert_exec(
        ExpertExecBranch::CpuRam,
        ms_to_ns(458.0),
        ms_to_ns(221.3),
        0,
        0,
    );
    timer.record_kv_commit(ms_to_ns(0.2));
    timer.record_wire_out(ms_to_ns(0.25));

    let metrics = timer.finalize(ms_to_ns(486.2));
    assert!(
        approx_eq(metrics.moe_cpu_expert_compute_ms, 236.7, 0.01),
        "expected 236.7 ms exclusive CPU compute, got {}",
        metrics.moe_cpu_expert_compute_ms
    );
    assert!(
        approx_eq(metrics.gguf_load_ms, 221.3, 0.01),
        "expected 221.3 ms gguf_load_ms, got {}",
        metrics.gguf_load_ms
    );
    assert!(
        metrics.exclusive_sum_ms() <= metrics.total_ms + 1e-6,
        "exclusive sum {} exceeded total {}",
        metrics.exclusive_sum_ms(),
        metrics.total_ms
    );
}

#[test]
fn replay_t1_kv_attn_scales_without_polluting_router_gate() {
    let clock = MockClock::new(0);

    let mut early = StageTimer::new(&clock);
    early.record_kv_attn(ms_to_ns(2.9));
    early.record_router_gate(ms_to_ns(0.45));
    let m_early = early.finalize(ms_to_ns(4.0));

    let mut late = StageTimer::new(&clock);
    late.record_kv_attn(ms_to_ns(15.1));
    late.record_router_gate(ms_to_ns(0.45));
    let m_late = late.finalize(ms_to_ns(16.0));

    assert!(approx_eq(m_early.kv_attn_ms, 2.9, 1e-4));
    assert!(approx_eq(m_late.kv_attn_ms, 15.1, 1e-4));
    assert!(approx_eq(m_early.moe_router_gate_ms, 0.45, 1e-4));
    assert!(approx_eq(m_late.moe_router_gate_ms, 0.45, 1e-4));
}

#[test]
fn replay_t2_p0_vs_p8_attributes_residual_to_head_lm_and_wire_out() {
    let clock = MockClock::new(0);

    let mut p0 = StageTimer::new(&clock);
    p0.record_kv_attn(ms_to_ns(1.2));
    p0.record_router_gate(ms_to_ns(0.3));
    p0.record_expert_exec(ExpertExecBranch::ResidentGpu, ms_to_ns(1.5), 0, 0, 0);
    p0.record_head_lm(ms_to_ns(1.85));
    p0.record_wire_out(ms_to_ns(0.3));
    let m_p0 = p0.finalize(ms_to_ns(5.3));
    assert!(approx_eq(m_p0.head_lm_ms, 1.85, 1e-4));
    assert!(m_p0.unaccounted_ms < 0.5);

    let mut p8 = StageTimer::new(&clock);
    p8.record_kv_attn(ms_to_ns(6.0));
    p8.record_router_gate(ms_to_ns(0.5));
    p8.record_expert_exec(
        ExpertExecBranch::GpuPciePrefetch,
        ms_to_ns(4.2),
        0,
        ms_to_ns(0.8),
        ms_to_ns(0.2),
    );
    p8.record_head_lm(ms_to_ns(48.2));
    p8.record_wire_out(ms_to_ns(3.1));
    let m_p8 = p8.finalize(ms_to_ns(62.2));
    assert!(approx_eq(m_p8.head_lm_ms, 48.2, 1e-4));
    assert!(approx_eq(m_p8.wire_out_ms, 3.1, 1e-4));
    assert!(approx_eq(m_p8.h2d_ms, 0.8, 1e-4));
    assert!(approx_eq(m_p8.d2h_ms, 0.2, 1e-4));
    assert!(approx_eq(m_p8.moe_gpu_expert_compute_ms, 3.2, 1e-4));
    assert!(m_p8.unaccounted_ms < 0.5);
}

#[test]
fn saturating_subtraction_and_clock_skew_edge_cases() {
    let clock = MockClock::new(5_000_000);
    let mut timer = StageTimer::new(&clock);

    // Clock skew: start_ns > now_nanos()
    assert_eq!(timer.span_elapsed_ns(10_000_000), 0);

    // nested_gguf_ns > total_ns clamps exclusive compute to 0.0 without NaN or negative values
    timer.record_expert_exec(
        ExpertExecBranch::CpuRam,
        ms_to_ns(1.0),
        ms_to_ns(2.5),
        ms_to_ns(0.5),
        0,
    );
    timer.record_expert_exec(
        ExpertExecBranch::RemotePeer,
        ms_to_ns(1.0),
        0,
        ms_to_ns(0.2),
        ms_to_ns(0.3),
    );

    clock.advance_ms(10.0);
    let metrics = timer.finalize_now();
    assert_eq!(metrics.moe_cpu_expert_compute_ms, 0.0);
    assert!(approx_eq(metrics.gguf_load_ms, 2.5, 1e-4));
    assert!(approx_eq(metrics.h2d_ms, 0.7, 1e-4));
    assert!(approx_eq(metrics.d2h_ms, 0.3, 1e-4));
    assert!(approx_eq(metrics.total_ms, 10.0, 1e-4));
    assert!(metrics.unaccounted_ms >= 0.0 && metrics.unaccounted_ms.is_finite());

    // Zero-duration step
    let zero_timer = StageTimer::new(&clock);
    let zero_metrics = zero_timer.finalize(0);
    assert_eq!(zero_metrics.total_ms, 0.0);
    assert_eq!(zero_metrics.unaccounted_ms, 0.0);
}

#[test]
fn mock_clock_and_monotonic_clock_behave_deterministically() {
    let mock = MockClock::new(100);
    assert_eq!(mock.now_nanos(), 100);
    assert_eq!(mock.advance_ns(50), 150);
    assert_eq!(mock.advance_ms(-5.0), 150);
    assert_eq!(mock.advance_ms(f64::NAN), 150);
    mock.set_nanos(u64::MAX - 10);
    assert_eq!(mock.advance_ns(100), u64::MAX);

    let mono = MonotonicClock::default();
    let t0 = mono.now_nanos();
    let timer = StageTimer::new(&mono);
    assert!(timer.clock().now_nanos() >= t0);
    assert!(timer.step_start_ns() >= t0);
}

#[test]
fn decode_phase_metrics_applies_to_snapshot_and_json_compat() {
    let metrics = DecodePhaseMetrics {
        total_ms: 12.5,
        embed_or_wire_in_ms: 0.4,
        kv_attn_ms: 3.1,
        moe_router_gate_ms: 0.5,
        moe_gpu_expert_compute_ms: 2.2,
        moe_cpu_expert_compute_ms: 1.8,
        gguf_load_ms: 1.1,
        h2d_ms: 0.6,
        d2h_ms: 0.2,
        head_lm_ms: 1.9,
        kv_commit_ms: 0.3,
        wire_out_ms: 0.4,
        unaccounted_ms: 0.0,
    };

    let mut snap = protocol::moe::MoeTelemetrySnapshot::default();
    metrics.apply_to_snapshot(&mut snap);
    assert!(approx_eq(snap.kv_attn_ms, 3.1, 1e-6));
    assert!(approx_eq(snap.moe_router_gate_ms, 0.5, 1e-6));
    assert!(approx_eq(snap.moe_cpu_compute_exclusive_ms, 1.8, 1e-6));
    assert!(approx_eq(snap.moe_gpu_compute_exclusive_ms, 2.2, 1e-6));
    assert!(approx_eq(snap.gguf_load_ms, 1.1, 1e-6));
    assert!(approx_eq(snap.h2d_ms, 0.6, 1e-6));
    assert!(approx_eq(snap.d2h_ms, 0.2, 1e-6));
    assert!(approx_eq(snap.head_lm_ms, 1.9, 1e-6));
    assert!(approx_eq(snap.kv_commit_ms, 0.3, 1e-6));
    assert!(approx_eq(snap.wire_out_ms, 0.4, 1e-6));
    assert!(approx_eq(snap.unaccounted_ms, 0.0, 1e-6));

    // Legacy JSON payload without new fields deserializes cleanly via #[serde(default)]
    let legacy_json = r#"{
        "moe_is_active": true,
        "moe_dense_pinned_bytes": 1024,
        "moe_cpu_branch_experts": 2,
        "moe_gpu_branch_experts": 6,
        "moe_remote_expert_hops": 0,
        "moe_replicated_hits": 1,
        "moe_branch_imbalance_ms": 1.25,
        "moe_migration_bytes": 4096,
        "moe_thrash_fallbacks": 0
    }"#;
    let parsed: protocol::moe::MoeTelemetrySnapshot = serde_json::from_str(legacy_json).unwrap();
    assert!(parsed.moe_is_active);
    assert_eq!(parsed.kv_attn_ms, 0.0);
    assert_eq!(parsed.gpu_cache_hits, 0);
    assert_eq!(parsed.oom_recoveries, 0);
}
