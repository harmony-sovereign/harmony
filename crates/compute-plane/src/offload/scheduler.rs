//! Phase-aware offload execution scheduler, offload-cliff cost model,
//! anti-thrashing circuit breaker, and sparse/dynamic placement extension seam.

use crate::candle_backend::{engine_err, CResult};
use std::fmt;
use std::str::FromStr;

/// Minimum clamped PCIe H2D bandwidth (GB/s).
pub const MIN_PCIE_H2D_GBPS: f64 = 0.25;
/// Maximum clamped PCIe H2D bandwidth (GB/s).
pub const MAX_PCIE_H2D_GBPS: f64 = 256.0;
/// Conservative default PCIe Gen 3 x8 effective H2D bandwidth (GB/s).
pub const DEFAULT_PCIE_H2D_GBPS: f64 = 6.5;

/// Minimum clamped host RAM bandwidth (GB/s).
pub const MIN_HOST_RAM_BW_GBPS: f64 = 1.0;
/// Maximum clamped host RAM bandwidth (GB/s).
pub const MAX_HOST_RAM_BW_GBPS: f64 = 2000.0;
/// Default DDR4/DDR5 host RAM bandwidth (GB/s).
pub const DEFAULT_HOST_RAM_BW_GBPS: f64 = 35.0;

/// Minimum clamped compute throughput (TFLOPS).
pub const MIN_PHASE_COMPUTE_TFLOPS: f64 = 0.01;
/// Maximum clamped compute throughput (TFLOPS).
pub const MAX_PHASE_COMPUTE_TFLOPS: f64 = 5000.0;

const DEFAULT_DMA_OVERLAP_EFFICIENCY: f64 = 0.85;
const QUANT_PARAMS_PER_BYTE: f64 = 1.8;

/// Execution phase of the current forward pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferencePhase {
    /// Initial prompt ingestion (`tokens >= 1`).
    Prefill { tokens: usize },
    /// Speculative verification burst (e.g. from `M5` Prompt Lookup Decoding).
    Verify { tokens: usize },
    /// Single-token autoregressive decode (`tokens == 1`).
    Decode,
}

impl InferencePhase {
    /// Number of tokens processed in this phase (`1` for `Decode`).
    pub fn tokens(self) -> usize {
        match self {
            Self::Prefill { tokens } | Self::Verify { tokens } => tokens.max(1),
            Self::Decode => 1,
        }
    }

    /// Classify a forward pass from its token count and whether it is a speculative verify step.
    pub fn classify(tokens: usize, is_verify: bool) -> Self {
        if tokens <= 1 {
            Self::Decode
        } else if is_verify {
            Self::Verify { tokens }
        } else {
            Self::Prefill { tokens }
        }
    }
}

/// Execution target chosen for a layer in the current inference phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OffloadExecTarget {
    /// Layer weights are pinned in GPU VRAM (zero H2D transfer overhead).
    ResidentGpu,
    /// Offloaded layer weights are prefetched via pinned host memory / DMA ring to GPU.
    PrefetchToGpuPinned,
    /// Offloaded layer weights execute directly in host RAM on CPU (zero PCIe weight streaming).
    ExecuteOnCpuRam,
}

/// User/operator-selectable offload scheduling mode for A/B benchmarking and production.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OffloadMode {
    /// Phase-aware cost model (`ExecuteOnCpuRam` for decode, `PrefetchToGpuPinned` for large prefill).
    #[default]
    Auto,
    /// Force all offloaded layers to execute in host CPU RAM across all phases.
    AlwaysCpuRam,
    /// Force all offloaded layers to prefetch over PCIe into the GPU staging ring across all phases.
    AlwaysGpuPrefetch,
}

impl fmt::Display for OffloadMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::AlwaysCpuRam => f.write_str("always-cpu-ram"),
            Self::AlwaysGpuPrefetch => f.write_str("always-gpu-prefetch"),
        }
    }
}

impl FromStr for OffloadMode {
    type Err = crate::candle_backend::CandleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "always-cpu-ram" | "always_cpu_ram" | "cpu-ram" | "cpu" => Ok(Self::AlwaysCpuRam),
            "always-gpu-prefetch" | "always_gpu_prefetch" | "gpu-prefetch" | "gpu" => {
                Ok(Self::AlwaysGpuPrefetch)
            }
            other => Err(engine_err(format!(
                "invalid offload mode '{other}' (expected auto, always-cpu-ram, or always-gpu-prefetch)"
            ))),
        }
    }
}

/// Hardware bandwidth and compute profile used by the offload-cliff cost model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OffloadCostProfile {
    /// Effective host-to-device PCIe bandwidth in GB/s.
    pub pcie_h2d_gbps: f64,
    /// Effective host system RAM bandwidth in GB/s.
    pub host_ram_bw_gbps: f64,
    /// Effective GPU compute throughput in TFLOPS.
    pub gpu_compute_tflops: f64,
    /// Effective CPU compute throughput in TFLOPS.
    pub cpu_compute_tflops: f64,
    /// Per-token activation bounce latency in ms when crossing CPU <-> GPU.
    pub activation_xfer_ms_per_token: f64,
    /// Base per-step activation bounce latency in ms.
    pub activation_bounce_base_ms: f64,
    /// Minimum latency advantage (ms) required to switch away from the previous target.
    pub hysteresis_margin_ms: f64,
    /// Observed empirical per-expert CPU execution latency in ms (from calibration or EWMA).
    pub observed_cpu_expert_ms: Option<f64>,
    /// Observed empirical per-expert GPU H2D + execution latency in ms (from calibration or EWMA).
    pub observed_gpu_h2d_plus_exec_ms: Option<f64>,
}

impl Default for OffloadCostProfile {
    fn default() -> Self {
        Self::pcie_gen3_x8_default()
    }
}

/// Estimated per-layer latency (ms) for both offloaded execution paths.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OffloadCostEstimate {
    pub pcie_prefetch_ms: f64,
    pub cpu_ram_ms: f64,
    pub overlapped_compute_ms: f64,
}

fn clamp_finite(val: f64, min: f64, max: f64, fallback: f64) -> f64 {
    if val.is_finite() {
        val.clamp(min, max)
    } else {
        fallback
    }
}

impl OffloadCostProfile {
    /// Conservative profile for a PCIe Gen 3 x8 link (`6.5 GB/s` H2D) and `35 GB/s` host RAM.
    pub fn pcie_gen3_x8_default() -> Self {
        Self {
            pcie_h2d_gbps: DEFAULT_PCIE_H2D_GBPS,
            host_ram_bw_gbps: DEFAULT_HOST_RAM_BW_GBPS,
            gpu_compute_tflops: 15.0,
            cpu_compute_tflops: 0.40,
            activation_xfer_ms_per_token: 0.02,
            activation_bounce_base_ms: 0.05,
            hysteresis_margin_ms: 1.0,
            observed_cpu_expert_ms: None,
            observed_gpu_h2d_plus_exec_ms: None,
        }
    }

    /// Validate all fields strictly, rejecting `NaN`, `Inf`, zero, or negative values.
    pub fn validate(&self) -> CResult<()> {
        if !self.pcie_h2d_gbps.is_finite() || self.pcie_h2d_gbps <= 0.0 {
            return Err(engine_err("pcie_h2d_gbps must be finite and > 0"));
        }
        if !self.host_ram_bw_gbps.is_finite() || self.host_ram_bw_gbps <= 0.0 {
            return Err(engine_err("host_ram_bw_gbps must be finite and > 0"));
        }
        if !self.gpu_compute_tflops.is_finite() || self.gpu_compute_tflops <= 0.0 {
            return Err(engine_err("gpu_compute_tflops must be finite and > 0"));
        }
        if !self.cpu_compute_tflops.is_finite() || self.cpu_compute_tflops <= 0.0 {
            return Err(engine_err("cpu_compute_tflops must be finite and > 0"));
        }
        if !self.activation_xfer_ms_per_token.is_finite() || self.activation_xfer_ms_per_token < 0.0
        {
            return Err(engine_err(
                "activation_xfer_ms_per_token must be finite and >= 0",
            ));
        }
        if !self.activation_bounce_base_ms.is_finite() || self.activation_bounce_base_ms < 0.0 {
            return Err(engine_err(
                "activation_bounce_base_ms must be finite and >= 0",
            ));
        }
        if !self.hysteresis_margin_ms.is_finite() || self.hysteresis_margin_ms < 0.0 {
            return Err(engine_err("hysteresis_margin_ms must be finite and >= 0"));
        }
        if let Some(obs) = self.observed_cpu_expert_ms {
            if !obs.is_finite() || obs <= 0.0 {
                return Err(engine_err("observed_cpu_expert_ms must be finite and > 0"));
            }
        }
        if let Some(obs) = self.observed_gpu_h2d_plus_exec_ms {
            if !obs.is_finite() || obs <= 0.0 {
                return Err(engine_err(
                    "observed_gpu_h2d_plus_exec_ms must be finite and > 0",
                ));
            }
        }
        Ok(())
    }

    /// Clamp untrusted or peer-advertised metrics to safe finite bounds.
    #[must_use]
    pub fn sanitize(self) -> Self {
        let def = Self::pcie_gen3_x8_default();
        Self {
            pcie_h2d_gbps: clamp_finite(
                self.pcie_h2d_gbps,
                MIN_PCIE_H2D_GBPS,
                MAX_PCIE_H2D_GBPS,
                def.pcie_h2d_gbps,
            ),
            host_ram_bw_gbps: clamp_finite(
                self.host_ram_bw_gbps,
                MIN_HOST_RAM_BW_GBPS,
                MAX_HOST_RAM_BW_GBPS,
                def.host_ram_bw_gbps,
            ),
            gpu_compute_tflops: clamp_finite(
                self.gpu_compute_tflops,
                MIN_PHASE_COMPUTE_TFLOPS,
                MAX_PHASE_COMPUTE_TFLOPS,
                def.gpu_compute_tflops,
            ),
            cpu_compute_tflops: clamp_finite(
                self.cpu_compute_tflops,
                MIN_PHASE_COMPUTE_TFLOPS,
                MAX_PHASE_COMPUTE_TFLOPS,
                def.cpu_compute_tflops,
            ),
            activation_xfer_ms_per_token: clamp_finite(
                self.activation_xfer_ms_per_token,
                0.0,
                100.0,
                def.activation_xfer_ms_per_token,
            ),
            activation_bounce_base_ms: clamp_finite(
                self.activation_bounce_base_ms,
                0.0,
                100.0,
                def.activation_bounce_base_ms,
            ),
            hysteresis_margin_ms: clamp_finite(
                self.hysteresis_margin_ms,
                0.0,
                1000.0,
                def.hysteresis_margin_ms,
            ),
            observed_cpu_expert_ms: self
                .observed_cpu_expert_ms
                .filter(|v| v.is_finite() && *v > 0.0)
                .map(|v| v.clamp(0.001, 10_000.0)),
            observed_gpu_h2d_plus_exec_ms: self
                .observed_gpu_h2d_plus_exec_ms
                .filter(|v| v.is_finite() && *v > 0.0)
                .map(|v| v.clamp(0.001, 10_000.0)),
        }
    }

    /// Evaluate the offload-cliff cost model for a single layer of `layer_weight_bytes`
    /// processing `tokens` tokens.
    pub fn estimate_costs(&self, layer_weight_bytes: u64, tokens: usize) -> OffloadCostEstimate {
        let safe = self.sanitize();
        let toks = (tokens.max(1)) as f64;
        let bytes = (layer_weight_bytes.min(16 * 1024 * 1024 * 1024 * 1024)) as f64;

        let pcie_transfer_ms = bytes / (safe.pcie_h2d_gbps * 1_000_000.0);
        let ram_read_ms = bytes / (safe.host_ram_bw_gbps * 1_000_000.0);

        let est_flops = 2.0 * (bytes * QUANT_PARAMS_PER_BYTE) * toks;
        let gpu_compute_ms = est_flops / (safe.gpu_compute_tflops * 1_000_000_000.0);
        let cpu_compute_ms = est_flops / (safe.cpu_compute_tflops * 1_000_000_000.0);

        let overlapped_compute_ms =
            pcie_transfer_ms.min(gpu_compute_ms) * DEFAULT_DMA_OVERLAP_EFFICIENCY;
        let pcie_prefetch_ms = (pcie_transfer_ms + gpu_compute_ms - overlapped_compute_ms).max(0.0);

        let activation_bounce_ms =
            safe.activation_bounce_base_ms + safe.activation_xfer_ms_per_token * toks;
        let cpu_ram_ms = ram_read_ms + cpu_compute_ms + activation_bounce_ms;

        OffloadCostEstimate {
            pcie_prefetch_ms,
            cpu_ram_ms,
            overlapped_compute_ms,
        }
    }
}

/// Configuration for the anti-thrashing guard on optional dynamic weight/expert caches.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicCachePolicyConfig {
    /// Minimum viable cache capacity as a fraction of the offloaded working set (`[0.05, 1.0]`).
    pub min_viable_capacity_fraction: f64,
    /// Minimum rolling cache hit rate required after `warmup_samples` (`[0.0, 1.0]`).
    pub min_cache_hit_rate: f64,
    /// Number of cache lookups before hit-rate enforcement can trip the breaker.
    pub warmup_samples: u64,
}

impl Default for DynamicCachePolicyConfig {
    fn default() -> Self {
        Self {
            min_viable_capacity_fraction: 0.25,
            min_cache_hit_rate: 0.50,
            warmup_samples: 16,
        }
    }
}

impl DynamicCachePolicyConfig {
    /// Validate policy bounds strictly.
    pub fn validate(&self) -> CResult<()> {
        if !self.min_viable_capacity_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.min_viable_capacity_fraction)
        {
            return Err(engine_err(
                "min_viable_capacity_fraction must be finite in [0.0, 1.0]",
            ));
        }
        if !self.min_cache_hit_rate.is_finite() || !(0.0..=1.0).contains(&self.min_cache_hit_rate) {
            return Err(engine_err(
                "min_cache_hit_rate must be finite in [0.0, 1.0]",
            ));
        }
        Ok(())
    }
}

/// Circuit breaker enforcing the no-naive-small-weight-cache invariant.
#[derive(Debug, Clone)]
pub struct AntiThrashCircuitBreaker {
    config: DynamicCachePolicyConfig,
    lookups: u64,
    hits: u64,
    tripped: bool,
    thrash_fallbacks: u64,
}

impl AntiThrashCircuitBreaker {
    /// Construct a new circuit breaker, validating capacity fraction `[0.0, 1.0]`.
    pub fn new(config: DynamicCachePolicyConfig, cache_capacity_fraction: f64) -> CResult<Self> {
        config.validate()?;
        if !cache_capacity_fraction.is_finite() || !(0.0..=1.0).contains(&cache_capacity_fraction) {
            return Err(engine_err(
                "cache_capacity_fraction must be finite in [0.0, 1.0]",
            ));
        }
        let undersized = cache_capacity_fraction < config.min_viable_capacity_fraction;
        Ok(Self {
            config,
            lookups: 0,
            hits: 0,
            tripped: undersized,
            thrash_fallbacks: if undersized { 1 } else { 0 },
        })
    }

    /// Record a dynamic cache lookup and trip the breaker if hit rate collapses after warmup.
    pub fn record_lookup(&mut self, hit: bool) {
        self.lookups = self.lookups.saturating_add(1);
        if hit {
            self.hits = self.hits.saturating_add(1);
        }
        if !self.tripped && self.lookups >= self.config.warmup_samples {
            let rate = self.hits as f64 / self.lookups as f64;
            if rate < self.config.min_cache_hit_rate {
                self.tripped = true;
                self.thrash_fallbacks = self.thrash_fallbacks.saturating_add(1);
            }
        }
    }

    /// True when thrashing or undersized capacity tripped the breaker to `ExecuteOnCpuRam`.
    pub fn is_tripped(&self) -> bool {
        self.tripped
    }

    /// Total number of thrash-fallback events recorded.
    pub fn thrash_fallbacks(&self) -> u64 {
        self.thrash_fallbacks
    }
}

/// Optional per-layer hotness / sparsity hint for future MoE or FFN-sparsity schedulers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerHotnessHint {
    pub layer_idx: u16,
    pub hotness_score: f32,
    pub active_expert_fraction: f32,
}

/// Extension seam for future sparse/dynamic placement policies (`DynamicInfer`-style).
pub trait DynamicPlacementPolicy: Send + Sync {
    /// Human-readable policy identifier.
    fn name(&self) -> &'static str;

    /// Optionally adjust `base_target` for `layer_idx` given `phase` and `hint`.
    fn adjust_target(
        &self,
        layer_idx: u16,
        phase: InferencePhase,
        base_target: OffloadExecTarget,
        hint: Option<&LayerHotnessHint>,
    ) -> OffloadExecTarget;
}

/// Default dense static policy (pass-through, zero sparse-kernel assumptions).
#[derive(Debug, Clone, Copy, Default)]
pub struct DenseStaticPolicy;

impl DynamicPlacementPolicy for DenseStaticPolicy {
    fn name(&self) -> &'static str {
        "dense-static"
    }

    fn adjust_target(
        &self,
        _layer_idx: u16,
        _phase: InferencePhase,
        base_target: OffloadExecTarget,
        _hint: Option<&LayerHotnessHint>,
    ) -> OffloadExecTarget {
        base_target
    }
}

/// Phase-aware scheduler deciding [`OffloadExecTarget`] per layer with hysteresis.
pub struct PhaseAwareOffloadScheduler {
    cost_profile: OffloadCostProfile,
    mode: OffloadMode,
    last_offloaded_target: Option<OffloadExecTarget>,
    phase_switches: u64,
    dynamic_policy: Box<dyn DynamicPlacementPolicy>,
}

impl PhaseAwareOffloadScheduler {
    /// Construct a new scheduler with sanitized cost profile and [`DenseStaticPolicy`].
    pub fn new(cost_profile: OffloadCostProfile, mode: OffloadMode) -> Self {
        Self {
            cost_profile: cost_profile.sanitize(),
            mode,
            last_offloaded_target: None,
            phase_switches: 0,
            dynamic_policy: Box::new(DenseStaticPolicy),
        }
    }

    /// Attach a custom [`DynamicPlacementPolicy`] extension seam.
    #[must_use]
    pub fn with_dynamic_policy(mut self, policy: Box<dyn DynamicPlacementPolicy>) -> Self {
        self.dynamic_policy = policy;
        self
    }

    /// Configured offload scheduling mode.
    pub fn mode(&self) -> OffloadMode {
        self.mode
    }

    /// Total number of transitions between `PrefetchToGpuPinned` and `ExecuteOnCpuRam`.
    pub fn phase_switches(&self) -> u64 {
        self.phase_switches
    }

    /// Decide the execution target for `layer_idx` in `phase`.
    pub fn decide(
        &mut self,
        layer_idx: u16,
        is_resident_gpu: bool,
        phase: InferencePhase,
        layer_weight_bytes: u64,
        hint: Option<&LayerHotnessHint>,
    ) -> OffloadExecTarget {
        self.decide_with_breaker(
            layer_idx,
            is_resident_gpu,
            phase,
            layer_weight_bytes,
            None,
            hint,
        )
    }

    /// Decide the execution target while honoring an optional [`AntiThrashCircuitBreaker`].
    pub fn decide_with_breaker(
        &mut self,
        layer_idx: u16,
        is_resident_gpu: bool,
        phase: InferencePhase,
        layer_weight_bytes: u64,
        breaker: Option<&AntiThrashCircuitBreaker>,
        hint: Option<&LayerHotnessHint>,
    ) -> OffloadExecTarget {
        if is_resident_gpu {
            return OffloadExecTarget::ResidentGpu;
        }

        if breaker.is_some_and(AntiThrashCircuitBreaker::is_tripped) {
            self.record_offload_target(OffloadExecTarget::ExecuteOnCpuRam);
            return OffloadExecTarget::ExecuteOnCpuRam;
        }

        let base_target = match self.mode {
            OffloadMode::AlwaysCpuRam => OffloadExecTarget::ExecuteOnCpuRam,
            OffloadMode::AlwaysGpuPrefetch => OffloadExecTarget::PrefetchToGpuPinned,
            OffloadMode::Auto => {
                let est = self
                    .cost_profile
                    .estimate_costs(layer_weight_bytes, phase.tokens());
                let raw_winner = if est.cpu_ram_ms <= est.pcie_prefetch_ms {
                    OffloadExecTarget::ExecuteOnCpuRam
                } else {
                    OffloadExecTarget::PrefetchToGpuPinned
                };
                match self.last_offloaded_target {
                    Some(prev) if prev != raw_winner => {
                        let diff = (est.cpu_ram_ms - est.pcie_prefetch_ms).abs();
                        if diff <= self.cost_profile.hysteresis_margin_ms {
                            prev
                        } else {
                            raw_winner
                        }
                    }
                    _ => raw_winner,
                }
            }
        };

        let final_target = self
            .dynamic_policy
            .adjust_target(layer_idx, phase, base_target, hint);
        self.record_offload_target(final_target);
        final_target
    }

    fn record_offload_target(&mut self, target: OffloadExecTarget) {
        if target == OffloadExecTarget::ResidentGpu {
            return;
        }
        if let Some(prev) = self.last_offloaded_target {
            if prev != target {
                self.phase_switches = self.phase_switches.saturating_add(1);
            }
        }
        self.last_offloaded_target = Some(target);
    }
}
