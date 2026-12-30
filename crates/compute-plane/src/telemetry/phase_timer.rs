//! Deterministic phase-level timing for transformer prefill and decode steps.
//!
//! Separates KV-cache attention, MoE router gating, exclusive GGUF I/O, host-to-device
//! and device-to-host transfers, expert compute, terminal `lm_head`, KV commit, and
//! outbound wire serialization without double-counting nested durations.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::moe::ExpertExecBranch;

/// Monotonic nanosecond clock abstraction for deterministic unit testing.
pub trait Clock: Send + Sync {
    /// Returns a monotonic timestamp in nanoseconds.
    fn now_nanos(&self) -> u64;
}

/// Production [`Clock`] backed by [`std::time::Instant`].
#[derive(Debug)]
pub struct MonotonicClock {
    base: Instant,
}

impl MonotonicClock {
    /// Creates a new monotonic clock anchored at the current instant.
    pub fn new() -> Self {
        Self {
            base: Instant::now(),
        }
    }
}

impl Default for MonotonicClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for MonotonicClock {
    fn now_nanos(&self) -> u64 {
        u64::try_from(self.base.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }
}

/// Deterministic atomic [`Clock`] for unit tests.
#[derive(Debug)]
pub struct MockClock {
    now_ns: AtomicU64,
}

impl MockClock {
    /// Creates a mock clock initialized to `initial_ns`.
    pub fn new(initial_ns: u64) -> Self {
        Self {
            now_ns: AtomicU64::new(initial_ns),
        }
    }

    /// Advances the clock by `delta_ns` nanoseconds (saturating at `u64::MAX`).
    pub fn advance_ns(&self, delta_ns: u64) -> u64 {
        let mut cur = self.now_ns.load(Ordering::Acquire);
        loop {
            let next = cur.saturating_add(delta_ns);
            match self
                .now_ns
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return next,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Advances the clock by `delta_ms` milliseconds.
    pub fn advance_ms(&self, delta_ms: f64) -> u64 {
        let ns = if delta_ms.is_finite() && delta_ms > 0.0 {
            (delta_ms * 1_000_000.0).round() as u64
        } else {
            0
        };
        self.advance_ns(ns)
    }

    /// Sets the clock to an explicit nanosecond timestamp.
    pub fn set_nanos(&self, ts_ns: u64) {
        self.now_ns.store(ts_ns, Ordering::Release);
    }
}

impl Clock for MockClock {
    fn now_nanos(&self) -> u64 {
        self.now_ns.load(Ordering::Acquire)
    }
}

/// Exclusive per-phase breakdown of a single inference forward step in milliseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct DecodePhaseMetrics {
    pub total_ms: f64,
    pub embed_or_wire_in_ms: f64,
    pub kv_attn_ms: f64,
    pub moe_router_gate_ms: f64,
    pub moe_gpu_expert_compute_ms: f64,
    pub moe_cpu_expert_compute_ms: f64,
    pub gguf_load_ms: f64,
    pub h2d_ms: f64,
    pub d2h_ms: f64,
    pub head_lm_ms: f64,
    pub kv_commit_ms: f64,
    pub wire_out_ms: f64,
    pub unaccounted_ms: f64,
}

fn ns_to_ms(ns: u64) -> f64 {
    ns as f64 / 1_000_000.0
}

impl DecodePhaseMetrics {
    /// Returns the sum of all exclusive phase durations in milliseconds.
    pub fn exclusive_sum_ms(&self) -> f64 {
        self.embed_or_wire_in_ms
            + self.kv_attn_ms
            + self.moe_router_gate_ms
            + self.moe_gpu_expert_compute_ms
            + self.moe_cpu_expert_compute_ms
            + self.gguf_load_ms
            + self.h2d_ms
            + self.d2h_ms
            + self.head_lm_ms
            + self.kv_commit_ms
            + self.wire_out_ms
    }

    /// Copies exclusive phase metrics into a [`protocol::moe::MoeTelemetrySnapshot`].
    pub fn apply_to_snapshot(&self, snap: &mut protocol::moe::MoeTelemetrySnapshot) {
        snap.kv_attn_ms = self.kv_attn_ms;
        snap.moe_router_gate_ms = self.moe_router_gate_ms;
        snap.moe_cpu_compute_exclusive_ms = self.moe_cpu_expert_compute_ms;
        snap.moe_gpu_compute_exclusive_ms = self.moe_gpu_expert_compute_ms;
        snap.gguf_load_ms = self.gguf_load_ms;
        snap.h2d_ms = self.h2d_ms;
        snap.d2h_ms = self.d2h_ms;
        snap.head_lm_ms = self.head_lm_ms;
        snap.kv_commit_ms = self.kv_commit_ms;
        snap.wire_out_ms = self.wire_out_ms;
        snap.unaccounted_ms = self.unaccounted_ms;
    }
}

/// Accumulates exclusive phase durations for a single step using a [`Clock`].
pub struct StageTimer<'a> {
    clock: &'a dyn Clock,
    step_start_ns: u64,
    embed_wire_in_ns: u64,
    kv_attn_ns: u64,
    router_gate_ns: u64,
    gpu_expert_compute_ns: u64,
    cpu_expert_compute_ns: u64,
    gguf_load_ns: u64,
    h2d_ns: u64,
    d2h_ns: u64,
    head_lm_ns: u64,
    kv_commit_ns: u64,
    wire_out_ns: u64,
}

impl<'a> StageTimer<'a> {
    /// Starts a new step timer anchored at `clock.now_nanos()`.
    pub fn new(clock: &'a dyn Clock) -> Self {
        Self {
            clock,
            step_start_ns: clock.now_nanos(),
            embed_wire_in_ns: 0,
            kv_attn_ns: 0,
            router_gate_ns: 0,
            gpu_expert_compute_ns: 0,
            cpu_expert_compute_ns: 0,
            gguf_load_ns: 0,
            h2d_ns: 0,
            d2h_ns: 0,
            head_lm_ns: 0,
            kv_commit_ns: 0,
            wire_out_ns: 0,
        }
    }

    /// Returns the underlying clock reference.
    pub fn clock(&self) -> &'a dyn Clock {
        self.clock
    }

    /// Returns the step start timestamp in nanoseconds.
    pub fn step_start_ns(&self) -> u64 {
        self.step_start_ns
    }

    /// Returns elapsed nanoseconds since `start_ns`, saturating at zero on clock skew.
    pub fn span_elapsed_ns(&self, start_ns: u64) -> u64 {
        self.clock.now_nanos().saturating_sub(start_ns)
    }

    /// Records Stage-0 embedding or inbound wire tensor decode time.
    pub fn record_embed_wire_in(&mut self, elapsed_ns: u64) {
        self.embed_wire_in_ns = self.embed_wire_in_ns.saturating_add(elapsed_ns);
    }

    /// Records GQA KV-cache attention + attention norm + residual time.
    pub fn record_kv_attn(&mut self, elapsed_ns: u64) {
        self.kv_attn_ns = self.kv_attn_ns.saturating_add(elapsed_ns);
    }

    /// Records MoE MLP norm + router gate + top-k selection time.
    pub fn record_router_gate(&mut self, elapsed_ns: u64) {
        self.router_gate_ns = self.router_gate_ns.saturating_add(elapsed_ns);
    }

    /// Records an expert execution span, subtracting nested GGUF/H2D/D2H times from compute.
    pub fn record_expert_exec(
        &mut self,
        branch: ExpertExecBranch,
        total_ns: u64,
        nested_gguf_ns: u64,
        nested_h2d_ns: u64,
        nested_d2h_ns: u64,
    ) {
        self.gguf_load_ns = self.gguf_load_ns.saturating_add(nested_gguf_ns);
        self.h2d_ns = self.h2d_ns.saturating_add(nested_h2d_ns);
        self.d2h_ns = self.d2h_ns.saturating_add(nested_d2h_ns);

        let nested_total = nested_gguf_ns
            .saturating_add(nested_h2d_ns)
            .saturating_add(nested_d2h_ns);
        let exclusive_compute_ns = total_ns.saturating_sub(nested_total);

        match branch {
            ExpertExecBranch::ResidentGpu | ExpertExecBranch::GpuPciePrefetch => {
                self.gpu_expert_compute_ns = self
                    .gpu_expert_compute_ns
                    .saturating_add(exclusive_compute_ns);
            }
            ExpertExecBranch::CpuRam => {
                self.cpu_expert_compute_ns = self
                    .cpu_expert_compute_ns
                    .saturating_add(exclusive_compute_ns);
            }
            ExpertExecBranch::RemotePeer => {}
        }
    }

    /// Records terminal `final_norm` + `lm_head` projection time.
    pub fn record_head_lm(&mut self, elapsed_ns: u64) {
        self.head_lm_ns = self.head_lm_ns.saturating_add(elapsed_ns);
    }

    /// Records session KV-cache commit time.
    pub fn record_kv_commit(&mut self, elapsed_ns: u64) {
        self.kv_commit_ns = self.kv_commit_ns.saturating_add(elapsed_ns);
    }

    /// Records outbound D2H transfer and wire payload framing time.
    pub fn record_wire_out(&mut self, elapsed_ns: u64) {
        self.wire_out_ns = self.wire_out_ns.saturating_add(elapsed_ns);
    }

    /// Finalizes exclusive metrics against an explicit total step duration in nanoseconds.
    pub fn finalize(&self, total_elapsed_ns: u64) -> DecodePhaseMetrics {
        let total_ms = ns_to_ms(total_elapsed_ns);
        let mut metrics = DecodePhaseMetrics {
            total_ms,
            embed_or_wire_in_ms: ns_to_ms(self.embed_wire_in_ns),
            kv_attn_ms: ns_to_ms(self.kv_attn_ns),
            moe_router_gate_ms: ns_to_ms(self.router_gate_ns),
            moe_gpu_expert_compute_ms: ns_to_ms(self.gpu_expert_compute_ns),
            moe_cpu_expert_compute_ms: ns_to_ms(self.cpu_expert_compute_ns),
            gguf_load_ms: ns_to_ms(self.gguf_load_ns),
            h2d_ms: ns_to_ms(self.h2d_ns),
            d2h_ms: ns_to_ms(self.d2h_ns),
            head_lm_ms: ns_to_ms(self.head_lm_ns),
            kv_commit_ms: ns_to_ms(self.kv_commit_ns),
            wire_out_ms: ns_to_ms(self.wire_out_ns),
            unaccounted_ms: 0.0,
        };
        metrics.unaccounted_ms = (total_ms - metrics.exclusive_sum_ms()).max(0.0);
        metrics
    }

    /// Finalizes exclusive metrics using the elapsed time since [`StageTimer::new`].
    pub fn finalize_now(&self) -> DecodePhaseMetrics {
        self.finalize(self.span_elapsed_ns(self.step_start_ns))
    }
}

#[cfg(test)]
#[path = "phase_timer_tests.rs"]
mod tests;
