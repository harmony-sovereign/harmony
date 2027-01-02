//! Candle backend MoE extension wiring (`M7.5`).
//!
//! Connects `CandleConfig::is_moe()`, `ModelMemoryProfile`, [`DualLayoutPolicy`],
//! [`QuantizedMoeCpuKernel`], [`ExpertActivationMap`], and [`MoeStepTelemetry`]
//! with zero-overhead bypass for dense models.

use crate::candle_backend::CandleConfig;
use crate::loader::ModelMemoryProfile;
use crate::moe::{
    DualLayoutPolicy, ExpertActivationMap, ExpertSplitDecision, MoeError, QuantizedMoeCpuKernel,
};
use crate::offload::OffloadTelemetry;
use crate::path_safety::GgufStorageMode;
use protocol::moe::CpuRepackMode;
use protocol::LayerRange;

/// Non-breaking MoE telemetry snapshot emitted by `compute-plane` and surfaced by `node-daemon`.
pub type MoeStepTelemetry = protocol::moe::MoeTelemetrySnapshot;

/// Optional MoE runtime extension attached to `CandleSliceBackend` only when `is_moe() == true`.
#[derive(Debug)]
pub struct MoeCandleExtension {
    cpu_kernel: QuantizedMoeCpuKernel,
    dual_layout: DualLayoutPolicy,
    activation_map: ExpertActivationMap,
    telemetry: MoeStepTelemetry,
    repack_active_count: u64,
    repack_skipped_unsupported_dtype: u64,
    repack_unsupported_logged: bool,
}

impl MoeCandleExtension {
    /// Initialize an MoE extension if `config.is_moe()` is true; returns `Ok(None)` for dense models.
    pub fn try_new(
        config: &CandleConfig,
        profile: &ModelMemoryProfile,
        range: LayerRange,
        repack_mode: CpuRepackMode,
        storage_mode: GgufStorageMode,
        host_ram_cap_bytes: u64,
        activation_decay: f64,
    ) -> Result<Option<Self>, MoeError> {
        if !config.is_moe() && !profile.is_moe() {
            return Ok(None);
        }
        let num_experts = if config.num_experts > 0 {
            config.num_experts
        } else {
            profile
                .moe_layers
                .iter()
                .map(|g| g.num_experts)
                .max()
                .unwrap_or(0)
        }
        .max(1);
        let num_layers = config.n_layers.max(1);
        let activation_map = ExpertActivationMap::new(num_layers, num_experts, activation_decay)?;
        let dense_pinned_bytes = profile.hot_trunk_slice_bytes(range.start, range.end);
        let telemetry = MoeStepTelemetry {
            moe_is_active: true,
            moe_dense_pinned_bytes: dense_pinned_bytes,
            ..MoeStepTelemetry::default()
        };
        Ok(Some(Self {
            cpu_kernel: QuantizedMoeCpuKernel::new(),
            dual_layout: DualLayoutPolicy::new(repack_mode, storage_mode, host_ram_cap_bytes),
            activation_map,
            telemetry,
            repack_active_count: 0,
            repack_skipped_unsupported_dtype: 0,
            repack_unsupported_logged: false,
        }))
    }

    /// Record an [`ExpertSplitDecision`] and [`OffloadTelemetry`] into the MoE telemetry counters.
    pub fn record_split_step(
        &mut self,
        decision: &ExpertSplitDecision,
        offload_tel: &OffloadTelemetry,
        replicated_hits: u64,
        migration_bytes: u64,
    ) {
        self.telemetry.moe_cpu_branch_experts = self
            .telemetry
            .moe_cpu_branch_experts
            .saturating_add(decision.cpu_ram_experts.len() as u64);
        let gpu_experts = decision
            .resident_gpu_experts
            .len()
            .saturating_add(decision.gpu_pcie_prefetch_experts.len())
            as u64;
        self.telemetry.moe_gpu_branch_experts = self
            .telemetry
            .moe_gpu_branch_experts
            .saturating_add(gpu_experts);
        self.telemetry.moe_remote_expert_hops = self
            .telemetry
            .moe_remote_expert_hops
            .saturating_add(decision.remote_peer_experts.len() as u64);
        self.telemetry.moe_replicated_hits = self
            .telemetry
            .moe_replicated_hits
            .saturating_add(replicated_hits);
        self.telemetry.moe_branch_imbalance_ms = decision.branch_imbalance_ms;
        self.telemetry.moe_migration_bytes = self
            .telemetry
            .moe_migration_bytes
            .saturating_add(migration_bytes);
        self.telemetry.moe_thrash_fallbacks = offload_tel.moe_thrash_fallbacks;
    }

    /// Borrow the quantized CPU kernel.
    pub fn cpu_kernel(&self) -> &QuantizedMoeCpuKernel {
        &self.cpu_kernel
    }

    /// Mutably borrow the dual-layout repack policy.
    pub fn dual_layout_mut(&mut self) -> &mut DualLayoutPolicy {
        &mut self.dual_layout
    }

    /// Borrow the dual-layout repack policy.
    pub fn dual_layout(&self) -> &DualLayoutPolicy {
        &self.dual_layout
    }

    /// Record a successfully repacked CPU expert tensor.
    pub fn record_repack_active(&mut self) {
        self.repack_active_count = self.repack_active_count.saturating_add(1);
    }

    /// Record a skipped repack due to an unsupported quantized dtype, logging once per slice.
    pub fn record_repack_unsupported_dtype(&mut self, dtype: candle_core::quantized::GgmlDType) {
        self.repack_skipped_unsupported_dtype =
            self.repack_skipped_unsupported_dtype.saturating_add(1);
        if !self.repack_unsupported_logged {
            self.repack_unsupported_logged = true;
            tracing::info!(
                ?dtype,
                "CPU expert repacking skipped for unsupported quantized dtype; falling back to canonical QMatMul"
            );
        }
    }

    /// Return `(repack_active_count, repack_skipped_unsupported_dtype)` diagnostics.
    pub fn repack_diagnostics(&self) -> (u64, u64) {
        (
            self.repack_active_count,
            self.repack_skipped_unsupported_dtype,
        )
    }

    /// Mutably borrow the fixed-capacity activation map.
    pub fn activation_map_mut(&mut self) -> &mut ExpertActivationMap {
        &mut self.activation_map
    }

    /// Updates the MoE telemetry snapshot with exclusive phase timing metrics.
    pub fn record_phase_metrics(&mut self, metrics: &crate::telemetry::DecodePhaseMetrics) {
        metrics.apply_to_snapshot(&mut self.telemetry);
    }

    /// Current MoE telemetry snapshot.
    pub fn telemetry(&self) -> MoeStepTelemetry {
        self.telemetry
    }
}
