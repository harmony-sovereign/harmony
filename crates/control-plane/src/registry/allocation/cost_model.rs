//! Pure layer memory and stage latency cost model for dense and MoE models.

use super::types::{ModelLayerProfile, NodeCapacityProfile};
use protocol::LayerRange;

/// Default GPU activation workspace headroom reserved per CUDA stage (MiB).
pub const DEFAULT_GPU_HEADROOM_MB: u64 = 256;

const BYTES_PER_MIB: u64 = 1024 * 1024;
const BYTES_PER_GB: f64 = 1_000_000_000.0;

/// Precomputed capacity and speed weights for a node.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeWeight {
    pub peer_id: protocol::PeerId,
    pub memory_budget_bytes: u64,
    pub vram_bytes: u64,
    pub ram_bytes: u64,
    pub effective_tok_s: f64,
    pub capacity_weight: u64,
    pub speed_weight: u64,
}

/// Pure cost estimator for slice memory footprint and stage execution latency.
pub trait LayerCostEstimator {
    fn estimate_slice_bytes(
        &self,
        model: &ModelLayerProfile,
        node: &NodeCapacityProfile,
        range: LayerRange,
    ) -> u64;

    fn estimate_stage_ms(
        &self,
        model: &ModelLayerProfile,
        node: &NodeCapacityProfile,
        range: LayerRange,
    ) -> f64;

    fn node_weight(&self, model: &ModelLayerProfile, node: &NodeCapacityProfile) -> NodeWeight;
}

fn compute_node_weight(
    model: &ModelLayerProfile,
    node: &NodeCapacityProfile,
    gpu_headroom_mb: u64,
    is_moe: bool,
) -> NodeWeight {
    let vram_bytes = if node.role.is_gpu() {
        node.vram_usable_mb
            .saturating_sub(gpu_headroom_mb)
            .saturating_mul(BYTES_PER_MIB)
    } else {
        0
    };
    let ram_bytes = node.ram_usable_mb.saturating_mul(BYTES_PER_MIB);
    let memory_budget_bytes = match node.role {
        super::types::NodeRoleClass::GpuPrimary => vram_bytes,
        super::types::NodeRoleClass::GpuWithRamOffload => vram_bytes.saturating_add(ram_bytes),
        super::types::NodeRoleClass::CpuInteriorOnly | super::types::NodeRoleClass::CpuFallback => {
            ram_bytes
        }
    };

    let bw_gbps = node.sanitized_bw_gbps();
    let effective_tok_s = if let Some(measured) = node.sanitized_measured_tok_s() {
        measured
    } else {
        let avg_layer_bytes = if model.total_layers > 0 {
            let total: u64 = (0..model.total_layers)
                .map(|i| {
                    let pinned = model.layer_pinned_bytes(i);
                    let expert = if is_moe {
                        model.layer_expert_bytes(i) / 4
                    } else {
                        model.layer_expert_bytes(i)
                    };
                    pinned.saturating_add(expert)
                })
                .fold(0u64, u64::saturating_add);
            (total as f64 / f64::from(model.total_layers)).max(1.0)
        } else {
            1_000_000.0
        };
        let bytes_per_sec = bw_gbps * BYTES_PER_GB;
        (bytes_per_sec / (avg_layer_bytes * 8.0)).clamp(0.1, 10_000.0)
    };

    let capacity_weight = (memory_budget_bytes / BYTES_PER_MIB).max(1);
    let rtt_penalty = 1.0 + (node.sanitized_rtt_ms() / 50.0);
    let speed_score = (effective_tok_s / rtt_penalty).max(0.01);
    let speed_weight = ((speed_score * 100.0).round() as u64).max(1);

    NodeWeight {
        peer_id: node.peer_id.clone(),
        memory_budget_bytes,
        vram_bytes,
        ram_bytes,
        effective_tok_s,
        capacity_weight,
        speed_weight,
    }
}

fn estimate_stage_latency_ms(
    model: &ModelLayerProfile,
    node: &NodeCapacityProfile,
    range: LayerRange,
    gpu_headroom_mb: u64,
    is_moe: bool,
) -> f64 {
    if range.start >= range.end || model.total_layers == 0 {
        return 0.0;
    }
    let end = range.end.min(model.total_layers);
    let mut active_bytes = 0u64;
    let mut total_bytes = 0u64;
    for idx in range.start..end {
        let pinned = model.layer_pinned_bytes(idx);
        let expert = model.layer_expert_bytes(idx);
        total_bytes = total_bytes.saturating_add(pinned).saturating_add(expert);
        let active_expert = if is_moe { expert / 4 } else { expert };
        active_bytes = active_bytes
            .saturating_add(pinned)
            .saturating_add(active_expert);
    }
    if range.start == 0 {
        active_bytes = active_bytes.saturating_add(model.embed_bytes);
        total_bytes = total_bytes.saturating_add(model.embed_bytes);
    }
    let head = model.tail_head_bytes(range.start, end);
    active_bytes = active_bytes.saturating_add(head);
    total_bytes = total_bytes.saturating_add(head);
    let kv = model.kv_bytes_for_layers(
        end.saturating_sub(range.start),
        node.kv_quant,
        !node.role.is_gpu(),
    );
    total_bytes = total_bytes.saturating_add(kv);

    let bw_bytes_per_ms = node.sanitized_bw_gbps() * (BYTES_PER_GB / 1000.0);
    let compute_ms = if let Some(tok_s) = node.sanitized_measured_tok_s() {
        let layers_frac =
            f64::from(end.saturating_sub(range.start)) / f64::from(model.total_layers.max(1));
        (1000.0 / tok_s) * layers_frac.max(0.05)
    } else {
        (active_bytes as f64) / bw_bytes_per_ms.max(1.0)
    };

    let vram_budget = if node.role.is_gpu() {
        node.vram_usable_mb
            .saturating_sub(gpu_headroom_mb)
            .saturating_mul(BYTES_PER_MIB)
    } else {
        0
    };

    let offload_penalty_ms = if node.role.is_gpu() && total_bytes > vram_budget {
        let overflow_bytes = total_bytes.saturating_sub(vram_budget) as f64;
        let pcie_bytes_per_ms = node.sanitized_pcie_gbps() * (BYTES_PER_GB / 1000.0);
        overflow_bytes / pcie_bytes_per_ms.max(1.0)
    } else {
        0.0
    };

    let total_ms = compute_ms + offload_penalty_ms + node.sanitized_rtt_ms();
    if total_ms.is_finite() && total_ms >= 0.0 {
        total_ms
    } else {
        0.0
    }
}

/// Cost estimator for dense transformer models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseLayerCostEstimator {
    pub gpu_headroom_mb: u64,
}

impl Default for DenseLayerCostEstimator {
    fn default() -> Self {
        Self {
            gpu_headroom_mb: DEFAULT_GPU_HEADROOM_MB,
        }
    }
}

impl LayerCostEstimator for DenseLayerCostEstimator {
    fn estimate_slice_bytes(
        &self,
        model: &ModelLayerProfile,
        node: &NodeCapacityProfile,
        range: LayerRange,
    ) -> u64 {
        model.slice_bytes(range, node.kv_quant, !node.role.is_gpu())
    }

    fn estimate_stage_ms(
        &self,
        model: &ModelLayerProfile,
        node: &NodeCapacityProfile,
        range: LayerRange,
    ) -> f64 {
        estimate_stage_latency_ms(model, node, range, self.gpu_headroom_mb, false)
    }

    fn node_weight(&self, model: &ModelLayerProfile, node: &NodeCapacityProfile) -> NodeWeight {
        compute_node_weight(model, node, self.gpu_headroom_mb, false)
    }
}

/// Cost estimator for Mixture-of-Experts (MoE) models with pinned trunk + routed experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeLayerCostEstimator {
    pub gpu_headroom_mb: u64,
}

impl Default for MoeLayerCostEstimator {
    fn default() -> Self {
        Self {
            gpu_headroom_mb: DEFAULT_GPU_HEADROOM_MB,
        }
    }
}

impl LayerCostEstimator for MoeLayerCostEstimator {
    fn estimate_slice_bytes(
        &self,
        model: &ModelLayerProfile,
        node: &NodeCapacityProfile,
        range: LayerRange,
    ) -> u64 {
        model.slice_bytes(range, node.kv_quant, !node.role.is_gpu())
    }

    fn estimate_stage_ms(
        &self,
        model: &ModelLayerProfile,
        node: &NodeCapacityProfile,
        range: LayerRange,
    ) -> f64 {
        estimate_stage_latency_ms(model, node, range, self.gpu_headroom_mb, true)
    }

    fn node_weight(&self, model: &ModelLayerProfile, node: &NodeCapacityProfile) -> NodeWeight {
        compute_node_weight(model, node, self.gpu_headroom_mb, true)
    }
}
