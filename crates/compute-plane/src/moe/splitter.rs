//! `HeteroMoE`-style dual-branch roofline expert splitter (`M7.2`).
//!
//! Partitions active routed experts of an MoE layer across `ResidentGpu`,
//! `CpuRam`, and `GpuPciePrefetch` branches (reserving `RemotePeer` for `M7.4`),
//! minimizing `max(cpu_branch_ms, gpu_branch_ms)` while reusing `M6`'s
//! [`OffloadCostProfile`], hysteresis margin, and [`AntiThrashCircuitBreaker`].

use crate::moe::{LayerExpertSplit, MoeError};
use crate::offload::{
    AntiThrashCircuitBreaker, DynamicPlacementPolicy, InferencePhase, LayerHotnessHint,
    OffloadCostProfile, OffloadExecTarget, OffloadMode, OffloadTelemetry,
};
use protocol::moe::MoeLayerGeometry;
use std::collections::HashMap;

const DEFAULT_DMA_OVERLAP_EFFICIENCY: f64 = 0.85;
const QUANT_PARAMS_PER_BYTE: f64 = 1.8;
const MAX_EXPERT_BYTES_CAP: u64 = 16 * 1024 * 1024 * 1024 * 1024;

/// Execution branch assigned to an active routed MoE expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExpertExecBranch {
    /// Expert weights are already pinned in GPU VRAM (zero H2D transfer overhead).
    ResidentGpu,
    /// Offloaded expert weights are streamed/prefetched from host RAM over PCIe to GPU.
    GpuPciePrefetch,
    /// Offloaded expert weights execute directly in host CPU RAM (zero PCIe weight transfer).
    CpuRam,
    /// Reserved for `M7.4` remote peer execution; never chosen over cheaper local replicas.
    RemotePeer,
}

/// Result of splitting a layer's active routed experts across execution branches.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertSplitDecision {
    /// Zero-based decoder layer index.
    pub layer_idx: u16,
    /// Inference phase for which this split was computed.
    pub phase: InferencePhase,
    /// Active experts already pinned in GPU VRAM (sorted ascending).
    pub resident_gpu_experts: Vec<u16>,
    /// Offloaded active experts assigned to GPU+PCIe prefetch (sorted ascending).
    pub gpu_pcie_prefetch_experts: Vec<u16>,
    /// Offloaded active experts assigned to host CPU RAM (sorted ascending).
    pub cpu_ram_experts: Vec<u16>,
    /// Reserved for `M7.4` remote peer execution (always empty in `M7.2`).
    pub remote_peer_experts: Vec<u16>,
    /// Estimated latency (ms) of the CPU RAM branch.
    pub estimated_cpu_branch_ms: f64,
    /// Estimated latency (ms) of the GPU (resident + PCIe prefetch) branch.
    pub estimated_gpu_branch_ms: f64,
    /// Estimated critical-path step latency `max(cpu_branch_ms, gpu_branch_ms)` in ms.
    pub estimated_step_ms: f64,
    /// Branch imbalance `|cpu_branch_ms - gpu_branch_ms|` in ms (for `H5` telemetry).
    pub branch_imbalance_ms: f64,
    /// `true` when `AntiThrashCircuitBreaker` tripped and forced offloaded experts to `CpuRam`.
    pub thrash_fallback_triggered: bool,
}

impl ExpertSplitDecision {
    /// Total number of unique active experts assigned across all branches.
    pub fn total_active_experts(&self) -> usize {
        self.resident_gpu_experts.len()
            + self.gpu_pcie_prefetch_experts.len()
            + self.cpu_ram_experts.len()
            + self.remote_peer_experts.len()
    }

    /// Look up the [`ExpertExecBranch`] assigned to `expert_id`, if present.
    pub fn branch_of(&self, expert_id: u16) -> Option<ExpertExecBranch> {
        if self.resident_gpu_experts.binary_search(&expert_id).is_ok() {
            Some(ExpertExecBranch::ResidentGpu)
        } else if self
            .gpu_pcie_prefetch_experts
            .binary_search(&expert_id)
            .is_ok()
        {
            Some(ExpertExecBranch::GpuPciePrefetch)
        } else if self.cpu_ram_experts.binary_search(&expert_id).is_ok() {
            Some(ExpertExecBranch::CpuRam)
        } else if self.remote_peer_experts.binary_search(&expert_id).is_ok() {
            Some(ExpertExecBranch::RemotePeer)
        } else {
            None
        }
    }
}

/// Trait for splitting active routed experts of an MoE layer across CPU and GPU branches.
pub trait ExpertBranchSplitter: Send + Sync {
    /// Partition `active_experts` into [`ExpertExecBranch`] buckets for `phase`.
    fn split_active_experts(
        &mut self,
        geometry: &MoeLayerGeometry,
        layer_split: &LayerExpertSplit,
        active_experts: &[u16],
        phase: InferencePhase,
        breaker: Option<&AntiThrashCircuitBreaker>,
    ) -> Result<ExpertSplitDecision, MoeError>;
}

/// Roofline-balanced dual-branch MoE expert splitter reusing `M6`'s [`OffloadCostProfile`].
#[derive(Debug, Clone)]
pub struct RooflineExpertSplitter {
    cost_profile: OffloadCostProfile,
    mode: OffloadMode,
    last_cpu_count_by_layer: HashMap<u16, usize>,
}

impl RooflineExpertSplitter {
    /// Construct a new splitter with a sanitized [`OffloadCostProfile`] and [`OffloadMode`].
    pub fn new(cost_profile: OffloadCostProfile, mode: OffloadMode) -> Self {
        Self {
            cost_profile: cost_profile.sanitize(),
            mode,
            last_cpu_count_by_layer: HashMap::new(),
        }
    }

    /// Return the sanitized [`OffloadCostProfile`] used by this splitter.
    pub fn cost_profile(&self) -> OffloadCostProfile {
        self.cost_profile
    }

    /// Return the configured [`OffloadMode`].
    pub fn mode(&self) -> OffloadMode {
        self.mode
    }

    /// Update `telemetry.moe_thrash_fallbacks` when `decision.thrash_fallback_triggered` is set.
    pub fn record_telemetry(decision: &ExpertSplitDecision, telemetry: &mut OffloadTelemetry) {
        if decision.thrash_fallback_triggered {
            telemetry.moe_thrash_fallbacks = telemetry.moe_thrash_fallbacks.saturating_add(1);
        }
    }

    /// Update rolling EWMA of empirical per-expert CPU and GPU+H2D latencies (in ms).
    /// Non-finite or non-positive observations are safely ignored.
    pub fn observe_step_latencies(
        &mut self,
        cpu_expert_ms: Option<f64>,
        gpu_h2d_plus_exec_ms: Option<f64>,
    ) {
        const EWMA_ALPHA: f64 = 0.25;
        let update_ewma = |slot: &mut Option<f64>, sample: Option<f64>| {
            if let Some(v) = sample.filter(|v| v.is_finite() && *v > 0.0) {
                let clamped = v.clamp(0.001, 10_000.0);
                *slot = Some(match *slot {
                    Some(prev) => prev * (1.0 - EWMA_ALPHA) + clamped * EWMA_ALPHA,
                    None => clamped,
                });
            }
        };
        update_ewma(&mut self.cost_profile.observed_cpu_expert_ms, cpu_expert_ms);
        update_ewma(
            &mut self.cost_profile.observed_gpu_h2d_plus_exec_ms,
            gpu_h2d_plus_exec_ms,
        );
    }

    fn compute_branch_costs(
        &self,
        expert_bytes: u64,
        tokens: usize,
        resident_count: usize,
        cpu_count: usize,
        pcie_count: usize,
    ) -> (f64, f64) {
        let safe = self.cost_profile;
        let toks = (tokens.max(1)) as f64;
        let bytes = (expert_bytes.min(MAX_EXPERT_BYTES_CAP)) as f64;

        let pcie_transfer_ms = bytes / (safe.pcie_h2d_gbps * 1_000_000.0);
        let ram_read_ms = bytes / (safe.host_ram_bw_gbps * 1_000_000.0);

        let est_flops = 2.0 * (bytes * QUANT_PARAMS_PER_BYTE) * toks;
        let gpu_compute_ms = est_flops / (safe.gpu_compute_tflops * 1_000_000_000.0);
        let cpu_compute_ms = est_flops / (safe.cpu_compute_tflops * 1_000_000_000.0);

        let overlapped_ms = pcie_transfer_ms.min(gpu_compute_ms) * DEFAULT_DMA_OVERLAP_EFFICIENCY;
        let single_pcie_prefetch_ms = safe.observed_gpu_h2d_plus_exec_ms.map_or(
            (pcie_transfer_ms + gpu_compute_ms - overlapped_ms).max(0.0),
            |obs| obs + (toks - 1.0) * gpu_compute_ms,
        );

        let cpu_branch_ms = if cpu_count == 0 {
            0.0
        } else {
            let bounce_ms =
                safe.activation_bounce_base_ms + safe.activation_xfer_ms_per_token * toks;
            let per_cpu_expert_ms = safe
                .observed_cpu_expert_ms
                .map_or(ram_read_ms + cpu_compute_ms, |obs| obs * toks);
            (cpu_count as f64) * per_cpu_expert_ms + bounce_ms
        };

        let gpu_branch_ms = (resident_count as f64) * gpu_compute_ms
            + (pcie_count as f64) * single_pcie_prefetch_ms;

        (cpu_branch_ms, gpu_branch_ms)
    }

    fn choose_optimal_cpu_count(
        &self,
        expert_bytes: u64,
        tokens: usize,
        resident_count: usize,
        offloaded_count: usize,
        layer_idx: u16,
    ) -> usize {
        let mut best_c = 0usize;
        let mut best_step_ms = f64::INFINITY;

        for c in 0..=offloaded_count {
            let g = offloaded_count - c;
            let (cpu_ms, gpu_ms) =
                self.compute_branch_costs(expert_bytes, tokens, resident_count, c, g);
            let step_ms = cpu_ms.max(gpu_ms);

            let better_step = step_ms < best_step_ms - 1e-12;
            let exact_tie_prefer_cpu = (step_ms - best_step_ms).abs() <= 1e-12 && c > best_c;

            if better_step || exact_tie_prefer_cpu {
                best_c = c;
                best_step_ms = step_ms;
            }
        }

        if let Some(&prev_c) = self.last_cpu_count_by_layer.get(&layer_idx) {
            if prev_c <= offloaded_count && prev_c != best_c {
                let (prev_cpu_ms, prev_gpu_ms) = self.compute_branch_costs(
                    expert_bytes,
                    tokens,
                    resident_count,
                    prev_c,
                    offloaded_count - prev_c,
                );
                let prev_step_ms = prev_cpu_ms.max(prev_gpu_ms);
                if (prev_step_ms - best_step_ms) <= self.cost_profile.hysteresis_margin_ms {
                    return prev_c;
                }
            }
        }

        best_c
    }
}

impl ExpertBranchSplitter for RooflineExpertSplitter {
    fn split_active_experts(
        &mut self,
        geometry: &MoeLayerGeometry,
        layer_split: &LayerExpertSplit,
        active_experts: &[u16],
        phase: InferencePhase,
        breaker: Option<&AntiThrashCircuitBreaker>,
    ) -> Result<ExpertSplitDecision, MoeError> {
        geometry.validate()?;
        if layer_split.layer_idx != geometry.layer_idx {
            return Err(MoeError::Execution(format!(
                "layer_idx mismatch: geometry={}, layer_split={}",
                geometry.layer_idx, layer_split.layer_idx
            )));
        }

        if !geometry.is_moe_layer() {
            if !active_experts.is_empty() {
                return Err(MoeError::InvalidRouting {
                    layer_idx: geometry.layer_idx,
                    token_idx: 0,
                    reason: "active experts provided for dense layer".to_string(),
                });
            }
            return Ok(ExpertSplitDecision {
                layer_idx: geometry.layer_idx,
                phase,
                resident_gpu_experts: Vec::new(),
                gpu_pcie_prefetch_experts: Vec::new(),
                cpu_ram_experts: Vec::new(),
                remote_peer_experts: Vec::new(),
                estimated_cpu_branch_ms: 0.0,
                estimated_gpu_branch_ms: 0.0,
                estimated_step_ms: 0.0,
                branch_imbalance_ms: 0.0,
                thrash_fallback_triggered: false,
            });
        }

        for (token_idx, &expert_id) in active_experts.iter().enumerate() {
            if expert_id >= geometry.num_experts {
                return Err(MoeError::InvalidRouting {
                    layer_idx: geometry.layer_idx,
                    token_idx,
                    reason: format!(
                        "expert_id {expert_id} out of range for num_experts={}",
                        geometry.num_experts
                    ),
                });
            }
        }

        let mut unique_experts = active_experts.to_vec();
        unique_experts.sort_unstable();
        unique_experts.dedup();

        if unique_experts.is_empty() {
            return Ok(ExpertSplitDecision {
                layer_idx: geometry.layer_idx,
                phase,
                resident_gpu_experts: Vec::new(),
                gpu_pcie_prefetch_experts: Vec::new(),
                cpu_ram_experts: Vec::new(),
                remote_peer_experts: Vec::new(),
                estimated_cpu_branch_ms: 0.0,
                estimated_gpu_branch_ms: 0.0,
                estimated_step_ms: 0.0,
                branch_imbalance_ms: 0.0,
                thrash_fallback_triggered: false,
            });
        }

        let mut resident_gpu_experts = Vec::new();
        let mut offloaded_candidates = Vec::new();
        for expert_id in unique_experts {
            if layer_split.gpu_resident_experts.contains(&expert_id) {
                resident_gpu_experts.push(expert_id);
            } else {
                offloaded_candidates.push(expert_id);
            }
        }

        let thrash_fallback_triggered = breaker.is_some_and(AntiThrashCircuitBreaker::is_tripped);
        let offloaded_count = offloaded_candidates.len();
        let tokens = phase.tokens();

        let chosen_cpu_count = if thrash_fallback_triggered {
            offloaded_count
        } else {
            match self.mode {
                OffloadMode::AlwaysCpuRam => offloaded_count,
                OffloadMode::AlwaysGpuPrefetch => 0,
                OffloadMode::Auto => self.choose_optimal_cpu_count(
                    geometry.single_expert_bytes,
                    tokens,
                    resident_gpu_experts.len(),
                    offloaded_count,
                    geometry.layer_idx,
                ),
            }
        };

        self.last_cpu_count_by_layer
            .insert(geometry.layer_idx, chosen_cpu_count);

        let cpu_ram_experts = offloaded_candidates[..chosen_cpu_count].to_vec();
        let gpu_pcie_prefetch_experts = offloaded_candidates[chosen_cpu_count..].to_vec();

        let (estimated_cpu_branch_ms, estimated_gpu_branch_ms) = self.compute_branch_costs(
            geometry.single_expert_bytes,
            tokens,
            resident_gpu_experts.len(),
            cpu_ram_experts.len(),
            gpu_pcie_prefetch_experts.len(),
        );
        let estimated_step_ms = estimated_cpu_branch_ms.max(estimated_gpu_branch_ms);
        let branch_imbalance_ms = (estimated_cpu_branch_ms - estimated_gpu_branch_ms).abs();

        Ok(ExpertSplitDecision {
            layer_idx: geometry.layer_idx,
            phase,
            resident_gpu_experts,
            gpu_pcie_prefetch_experts,
            cpu_ram_experts,
            remote_peer_experts: Vec::new(),
            estimated_cpu_branch_ms,
            estimated_gpu_branch_ms,
            estimated_step_ms,
            branch_imbalance_ms,
            thrash_fallback_triggered,
        })
    }
}

/// MoE-aware [`DynamicPlacementPolicy`] bridging `M6` layer-level scheduling with
/// [`LayerHotnessHint`] (`active_expert_fraction` and `hotness_score`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeDynamicPlacementPolicy {
    /// Minimum `hotness_score` in `[0.0, 1.0]` to promote to `PrefetchToGpuPinned`
    /// during multi-token phases.
    pub min_hotness_for_prefetch: f32,
    /// Maximum `active_expert_fraction` in `[0.0, 1.0]` below which `Decode` prefers `ExecuteOnCpuRam`.
    pub sparse_decode_fraction_threshold: f32,
}

impl Default for MoeDynamicPlacementPolicy {
    fn default() -> Self {
        Self {
            min_hotness_for_prefetch: 0.50,
            sparse_decode_fraction_threshold: 0.25,
        }
    }
}

impl DynamicPlacementPolicy for MoeDynamicPlacementPolicy {
    fn name(&self) -> &'static str {
        "moe-dynamic"
    }

    fn adjust_target(
        &self,
        _layer_idx: u16,
        phase: InferencePhase,
        base_target: OffloadExecTarget,
        hint: Option<&LayerHotnessHint>,
    ) -> OffloadExecTarget {
        if base_target == OffloadExecTarget::ResidentGpu {
            return OffloadExecTarget::ResidentGpu;
        }
        let Some(hint) = hint else {
            return base_target;
        };
        if !hint.hotness_score.is_finite() || !hint.active_expert_fraction.is_finite() {
            return base_target;
        }
        match phase {
            InferencePhase::Decode => {
                if hint.active_expert_fraction <= self.sparse_decode_fraction_threshold
                    && hint.hotness_score < self.min_hotness_for_prefetch
                {
                    OffloadExecTarget::ExecuteOnCpuRam
                } else {
                    base_target
                }
            }
            InferencePhase::Prefill { .. } | InferencePhase::Verify { .. } => {
                if hint.hotness_score >= self.min_hotness_for_prefetch
                    && hint.active_expert_fraction > self.sparse_decode_fraction_threshold
                {
                    OffloadExecTarget::PrefetchToGpuPinned
                } else {
                    base_target
                }
            }
        }
    }
}
