//! End-to-end phase-accounting tests for `MoeLayer::forward`, `Head::forward`,
//! and `Inner::forward` (`kv_state`) in `CandleSliceBackend`.

use super::*;
use crate::candle_backend::CandleConfig;
use protocol::moe::CpuRepackMode;
use protocol::{InferenceEngine, SessionId, TensorPayload};

fn tiny_qwen3_moe_cfg(n_layers: u16) -> CandleConfig {
    let mut cfg = CandleConfig::tiny();
    cfg.n_layers = n_layers;
    cfg.hidden_size = 64;
    cfg.intermediate_size = 128;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 32;
    cfg.num_experts = 4;
    cfg.num_experts_per_tok = 2;
    cfg.moe_intermediate_size = Some(64);
    cfg.norm_topk_prob = true;
    cfg.attn_bias = false;
    cfg
}

/// Independent passes over the offset ladder used to measure the accounting residual.
///
/// `unaccounted_ms` is a *derived* residual (`total_ms - sum_exclusive_ms`) over a
/// ~1-4 ms step, so it is a wall-clock measurement. On a shared 2-vCPU CI runner a
/// single preemption quantum (a sibling test thread, a page-cache miss, an IRQ) that
/// lands inside an un-timed window adds hundreds of microseconds to the residual —
/// tens of percent of such a short step. Those stalls are strictly additive: they can
/// only inflate `unaccounted_ms`, they can never hide a phase the forward pass failed
/// to record. Repeating the sequence and keeping the calmest pass per step therefore
/// yields a stable estimate of the real residual, while a genuinely dropped phase
/// bucket is missing in *every* pass and still trips [`MAX_UNACCOUNTED_RATIO`].
const ACCOUNTING_PASSES: usize = 5;

/// Maximum share of a step that may stay unattributed to any phase timer.
///
/// The measured residual of this scenario is ~2-7% (expert-output merge, hidden
/// flatten and contribution staging glue inside `Layer::forward`), while dropping any
/// single phase bucket moves 37-80% of the step into the residual, so a 15% ceiling
/// keeps full detection power.
const MAX_UNACCOUNTED_RATIO: f64 = 0.15;

/// One pass' worth of phase-accounting data for a single forward step.
#[derive(Debug, Clone, Copy)]
struct AccountingSample {
    total_ms: f64,
    unaccounted_ms: f64,
}

impl AccountingSample {
    fn from_metrics(metrics: crate::telemetry::DecodePhaseMetrics) -> Self {
        Self {
            total_ms: metrics.total_ms,
            unaccounted_ms: metrics.unaccounted_ms,
        }
    }

    /// Share of the step that no phase timer claimed.
    fn unaccounted_ratio(&self) -> f64 {
        if self.total_ms > 0.0 {
            self.unaccounted_ms / self.total_ms
        } else {
            f64::INFINITY
        }
    }
}

/// Keeps the calmest (lowest unaccounted-ratio) sample seen so far.
fn keep_calmest(best: &mut Option<AccountingSample>, candidate: AccountingSample) {
    let replace = match best {
        Some(prev) => candidate.unaccounted_ratio() < prev.unaccounted_ratio(),
        None => true,
    };
    if replace {
        *best = Some(candidate);
    }
}

#[tokio::test]
async fn two_stage_qwen3_moe_phase_accounting_across_offsets() {
    let cfg = tiny_qwen3_moe_cfg(4);
    let mut s0 = CandleSliceBackend::from_tiny_config(cfg.clone(), 42)
        .unwrap()
        .with_moe_cpu_repack(CpuRepackMode::Off);
    s0.load_layer_slice(0, 2).await.unwrap();

    let mut s1 = CandleSliceBackend::from_tiny_config(cfg.clone(), 42)
        .unwrap()
        .with_moe_cpu_repack(CpuRepackMode::Off);
    s1.load_layer_slice(2, 4).await.unwrap();

    // Run across seq_offset = 0 (32 toks), 32 (32 toks), 64 (64 toks), 128 (1 tok).
    let chunks: [usize; 4] = [32, 32, 64, 1];

    // Calmest sample per (step, stage) plus every sample seen, for diagnostics.
    let mut best: Vec<[Option<AccountingSample>; 2]> = vec![[None, None]; chunks.len()];
    let mut seen: Vec<[Vec<AccountingSample>; 2]> = vec![[Vec::new(), Vec::new()]; chunks.len()];

    for pass in 0..ACCOUNTING_PASSES {
        // A fresh session per pass so every pass replays the same offset ladder from
        // an empty KV cache.
        let session = SessionId(77 + pass as u64);
        let mut seq_offset = 0u32;
        for (step, &chunk_len) in chunks.iter().enumerate() {
            let tokens: Vec<u32> = (0..chunk_len)
                .map(|i| ((step * 31 + i) % cfg.vocab_size) as u32)
                .collect();
            let mut input = TensorPayload::from_token_ids(&tokens);
            input.sequence_offset = seq_offset;
            let hidden = s0.forward_activations(input, session).await.unwrap();
            let _logits = s1.forward_activations(hidden, session).await.unwrap();
            seq_offset += chunk_len as u32;

            let snap0 = s0
                .moe_telemetry_snapshot()
                .expect("stage 0 MoE snapshot must be Some");
            let snap1 = s1
                .moe_telemetry_snapshot()
                .expect("stage 1 MoE snapshot must be Some");
            let m0 = s0
                .last_phase_metrics()
                .expect("stage 0 DecodePhaseMetrics must be populated");
            let m1 = s1
                .last_phase_metrics()
                .expect("stage 1 DecodePhaseMetrics must be populated");

            // Stage 0: has embed_tokens, no head.
            assert_eq!(snap0.head_lm_ms, 0.0, "stage 0 has no lm_head");
            assert_eq!(m0.head_lm_ms, 0.0);
            assert!(
                m0.embed_or_wire_in_ms > 0.0,
                "stage 0 embed_or_wire_in_ms > 0"
            );
            assert!(snap0.kv_attn_ms > 0.0, "stage 0 kv_attn_ms > 0");
            assert!(
                snap0.moe_router_gate_ms > 0.0,
                "stage 0 moe_router_gate_ms > 0"
            );
            assert!(snap0.wire_out_ms > 0.0, "stage 0 wire_out_ms > 0");
            assert!(m0.exclusive_sum_ms() <= m0.total_ms + 1e-6);
            assert!(m0.unaccounted_ms >= 0.0);

            // Stage 1: has wire_in and head.
            assert!(snap1.head_lm_ms > 0.0, "stage 1 head_lm_ms > 0");
            assert!(
                m1.embed_or_wire_in_ms > 0.0,
                "stage 1 embed_or_wire_in_ms > 0"
            );
            assert!(snap1.kv_attn_ms > 0.0, "stage 1 kv_attn_ms > 0");
            assert!(
                snap1.moe_router_gate_ms > 0.0,
                "stage 1 moe_router_gate_ms > 0"
            );
            assert!(snap1.wire_out_ms > 0.0, "stage 1 wire_out_ms > 0");
            assert!(m1.exclusive_sum_ms() <= m1.total_ms + 1e-6);
            assert!(m1.unaccounted_ms >= 0.0);

            for (stage, metrics) in [(0usize, m0), (1usize, m1)] {
                let sample = AccountingSample::from_metrics(metrics);
                seen[step][stage].push(sample);
                keep_calmest(&mut best[step][stage], sample);
            }
        }
    }

    // The ratio assertions read the calmest pass per step: scheduler noise only ever
    // inflates the residual, so this is the tightest honest reading of the real gap.
    for (step, &chunk_len) in chunks.iter().enumerate() {
        let offset: u32 = chunks[..step].iter().sum::<usize>() as u32;
        for (stage, label) in [(0usize, "stage 0"), (1usize, "stage 1")] {
            let sample = best[step][stage].expect("every step has at least one sample");
            let ratios: Vec<String> = seen[step][stage]
                .iter()
                .map(|s| format!("{:.1}%", s.unaccounted_ratio() * 100.0))
                .collect();
            assert!(
                sample.total_ms > 0.0,
                "{label} offset {offset} chunk {chunk_len}: total_ms must be positive ({})",
                sample.total_ms
            );
            assert!(
                sample.unaccounted_ratio() < MAX_UNACCOUNTED_RATIO,
                "{label} offset {offset} chunk {chunk_len}: unaccounted_ms ({}) >= {}% of total_ms \
                 ({}) in the calmest of {} passes; unaccounted ratio per pass: [{}]",
                sample.unaccounted_ms,
                MAX_UNACCOUNTED_RATIO * 100.0,
                sample.total_ms,
                seen[step][stage].len(),
                ratios.join(", ")
            );
        }
    }
}

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, OnceLock};
use tracing::field::{Field, Visit};
use tracing::span;
use tracing::{Event, Metadata, Subscriber};

static GLOBAL_CAPTURE: OnceLock<Arc<Mutex<BTreeSet<String>>>> = OnceLock::new();

#[derive(Default)]
struct LogFieldCapture {
    fields: Arc<Mutex<BTreeSet<String>>>,
}

impl Visit for LogFieldCapture {
    fn record_debug(&mut self, field: &Field, _value: &dyn std::fmt::Debug) {
        if let Ok(mut set) = self.fields.lock() {
            set.insert(field.name().to_string());
        }
    }
}

struct CaptureSubscriber {
    fields: Arc<Mutex<BTreeSet<String>>>,
}

impl Subscriber for CaptureSubscriber {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.target().contains("kv_state")
    }
    fn new_span(&self, _span: &span::Attributes<'_>) -> span::Id {
        span::Id::from_u64(1)
    }
    fn record(&self, _span: &span::Id, _values: &span::Record<'_>) {}
    fn record_follows_from(&self, _span: &span::Id, _follows: &span::Id) {}
    fn event(&self, event: &Event<'_>) {
        if event.metadata().target().contains("kv_state") {
            let mut visitor = LogFieldCapture {
                fields: Arc::clone(&self.fields),
            };
            event.record(&mut visitor);
        }
    }
    fn enter(&self, _span: &span::Id) {}
    fn exit(&self, _span: &span::Id) {}
}

#[tokio::test]
async fn moe_router_gate_excludes_kv_attention_and_gguf_is_exclusive() {
    let captured_fields = GLOBAL_CAPTURE.get_or_init(|| {
        let fields = Arc::new(Mutex::new(BTreeSet::new()));
        let subscriber = CaptureSubscriber {
            fields: Arc::clone(&fields),
        };
        let _ = tracing::subscriber::set_global_default(subscriber);
        fields
    });

    let cfg = tiny_qwen3_moe_cfg(2);
    let mut backend = CandleSliceBackend::from_tiny_config(cfg, 99)
        .unwrap()
        .with_moe_cpu_repack(CpuRepackMode::Off);
    backend.load_layer_slice(0, 2).await.unwrap();

    let _out = backend
        .forward_activations(TensorPayload::from_token_ids(&[1, 2, 3, 4]), SessionId(10))
        .await
        .unwrap();

    let snap = backend
        .moe_telemetry_snapshot()
        .expect("MoE snapshot must be Some");
    let metrics = backend
        .last_phase_metrics()
        .expect("DecodePhaseMetrics must be populated");

    assert!(snap.kv_attn_ms > 0.0);
    assert!(snap.moe_router_gate_ms > 0.0);
    assert!(
        snap.moe_cpu_compute_exclusive_ms > 0.0,
        "CPU expert compute must be > 0 on CPU backend"
    );
    assert!(
        metrics.exclusive_sum_ms() <= metrics.total_ms + 1e-6,
        "exclusive sum ({}) must not double-count gguf_load_ms ({}) beyond total_ms ({})",
        metrics.exclusive_sum_ms(),
        metrics.gguf_load_ms,
        metrics.total_ms
    );

    let fields = captured_fields.lock().unwrap();
    for required in [
        "total_ms",
        "moe_router_ms",
        "moe_cpu_expert_ms",
        "moe_gpu_expert_ms",
        "gguf_load_ms",
        "cache_hits",
        "cache_misses",
        "cache_evictions",
        "kv_attn_ms",
        "moe_cpu_compute_exclusive_ms",
        "moe_gpu_compute_exclusive_ms",
        "lm_head_ms",
        "kv_commit_ms",
        "wire_out_ms",
        "embed_or_wire_in_ms",
        "unaccounted_ms",
    ] {
        assert!(
            fields.contains(required),
            "kv_state MoE breakdown log missing field `{required}`; got {fields:?}"
        );
    }
}

#[tokio::test]
async fn dense_model_regression_has_no_moe_telemetry() {
    let mut cfg = CandleConfig::tiny();
    cfg.n_layers = 2;
    cfg.num_experts = 0;

    let mut backend = CandleSliceBackend::from_tiny_config(cfg.clone(), 7).unwrap();
    backend.load_layer_slice(0, 2).await.unwrap();

    let out = backend
        .forward_activations(TensorPayload::from_token_ids(&[1, 5, 9]), SessionId(3))
        .await
        .unwrap();
    assert_eq!(out.shape, vec![1, 3, cfg.vocab_size as u32]);
    assert!(
        backend.moe_telemetry_snapshot().is_none(),
        "dense model must not emit MoE telemetry"
    );
    assert!(
        backend.last_phase_metrics().is_some(),
        "dense model still records DecodePhaseMetrics cleanly without panic"
    );
}
