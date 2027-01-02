//! Core pure data types for the heterogeneous cluster allocation engine.

use protocol::{AssignmentMode, ClusterModelSpec, KvQuantMode, LayerRange, PeerId, PlannerState};
use std::fmt;

/// Global optimization objective for heterogeneous cluster layer placement.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum AllocationObjective {
    #[default]
    Latency,
    Throughput,
    Capacity,
}

impl AllocationObjective {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Latency => "latency",
            Self::Throughput => "throughput",
            Self::Capacity => "capacity",
        }
    }
}

/// Hardware role classification for placement and spillover decisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeRoleClass {
    GpuPrimary,
    GpuWithRamOffload,
    CpuInteriorOnly,
    CpuFallback,
}

impl NodeRoleClass {
    pub fn role_rank(self) -> u8 {
        match self {
            Self::GpuPrimary => 0,
            Self::GpuWithRamOffload => 1,
            Self::CpuInteriorOnly => 2,
            Self::CpuFallback => 3,
        }
    }

    pub fn is_gpu(self) -> bool {
        matches!(self, Self::GpuPrimary | Self::GpuWithRamOffload)
    }
}

/// Pure node capacity & link telemetry profile used by the allocation engine.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct NodeCapacityProfile {
    pub peer_id: PeerId,
    pub host_ip: String,
    pub role: NodeRoleClass,
    pub backend: String,
    pub vram_usable_mb: u64,
    pub ram_usable_mb: u64,
    pub link_rtt_ms: f32,
    pub measured_tok_s: Option<f32>,
    pub est_bw_gbps: f32,
    pub pcie_h2d_gbps: f32,
    pub manual_range: Option<LayerRange>,
    pub healthy: bool,
    pub kv_quant: KvQuantMode,
    /// Largest slice this node may be assigned in one stage (`None` = uncapped).
    /// Mirrors `LayerPlan::max_slice_layers` so a lone auto peer cannot swallow a
    /// whole model and starve later joiners.
    pub max_slice_layers: Option<u16>,
}

impl NodeCapacityProfile {
    pub fn sanitized_rtt_ms(&self) -> f64 {
        let v = f64::from(self.link_rtt_ms);
        if v.is_finite() && v >= 0.0 {
            v
        } else {
            0.0
        }
    }

    pub fn sanitized_bw_gbps(&self) -> f64 {
        let v = f64::from(self.est_bw_gbps);
        if v.is_finite() && v > 0.0 {
            v
        } else if self.role.is_gpu() {
            100.0
        } else {
            20.0
        }
    }

    pub fn sanitized_pcie_gbps(&self) -> f64 {
        let v = f64::from(self.pcie_h2d_gbps);
        if v.is_finite() && v > 0.0 {
            v
        } else {
            8.0
        }
    }

    pub fn sanitized_measured_tok_s(&self) -> Option<f64> {
        self.measured_tok_s.and_then(|v| {
            let d = f64::from(v);
            if d.is_finite() && d > 0.0 {
                Some(d)
            } else {
                None
            }
        })
    }
}

/// Pure model layer memory & MoE profile derived from [`ClusterModelSpec`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ModelLayerProfile {
    pub total_layers: u16,
    pub embed_bytes: u64,
    pub head_bytes: u64,
    pub tie_word_embeddings: bool,
    pub per_layer_pinned_bytes: Vec<u64>,
    pub per_layer_expert_bytes: Vec<u64>,
    pub kv_bytes_per_token_per_layer_fp16: u64,
    pub target_ctx: usize,
    pub is_moe: bool,
}

impl ModelLayerProfile {
    pub fn from_cluster_spec(spec: &ClusterModelSpec, target_ctx: usize) -> Self {
        let is_moe = spec.per_layer_expert_bytes.iter().any(|&b| b > 0);
        Self {
            total_layers: spec.total_layers,
            embed_bytes: spec.embed_bytes,
            head_bytes: spec.head_bytes,
            tie_word_embeddings: spec.tie_word_embeddings,
            per_layer_pinned_bytes: spec.per_layer_pinned_bytes.clone(),
            per_layer_expert_bytes: spec.per_layer_expert_bytes.clone(),
            kv_bytes_per_token_per_layer_fp16: spec.kv_bytes_per_token_per_layer_fp16,
            target_ctx,
            is_moe,
        }
    }

    pub fn layer_pinned_bytes(&self, layer_idx: u16) -> u64 {
        self.per_layer_pinned_bytes
            .get(usize::from(layer_idx))
            .copied()
            .unwrap_or(0)
    }

    pub fn layer_expert_bytes(&self, layer_idx: u16) -> u64 {
        self.per_layer_expert_bytes
            .get(usize::from(layer_idx))
            .copied()
            .unwrap_or(0)
    }

    pub fn layer_bytes(&self, layer_idx: u16) -> u64 {
        self.layer_pinned_bytes(layer_idx)
            .saturating_add(self.layer_expert_bytes(layer_idx))
    }

    pub fn kv_bytes_for_layers(&self, num_layers: u16, kv_quant: KvQuantMode, is_cpu: bool) -> u64 {
        let fp16 = u64::from(num_layers)
            .saturating_mul(u64::try_from(self.target_ctx).unwrap_or(u64::MAX))
            .saturating_mul(self.kv_bytes_per_token_per_layer_fp16);
        let use_turboquant = match kv_quant {
            KvQuantMode::TurboQuant => true,
            KvQuantMode::Auto => is_cpu,
            KvQuantMode::Fp16 => false,
        };
        if use_turboquant {
            fp16.div_ceil(5)
        } else {
            fp16
        }
    }

    pub fn tail_head_bytes(&self, start: u16, end: u16) -> u64 {
        if end >= self.total_layers && self.total_layers > 0 {
            if start == 0 && self.tie_word_embeddings {
                self.head_bytes.saturating_sub(self.embed_bytes)
            } else {
                self.head_bytes
            }
        } else {
            0
        }
    }

    pub fn slice_bytes(&self, range: LayerRange, kv_quant: KvQuantMode, is_cpu: bool) -> u64 {
        if range.start >= range.end || self.total_layers == 0 {
            return 0;
        }
        let end = range.end.min(self.total_layers);
        let mut total = 0u64;
        for idx in range.start..end {
            total = total.saturating_add(self.layer_bytes(idx));
        }
        if range.start == 0 {
            total = total.saturating_add(self.embed_bytes);
        }
        total = total.saturating_add(self.tail_head_bytes(range.start, end));
        total.saturating_add(self.kv_bytes_for_layers(
            end.saturating_sub(range.start),
            kv_quant,
            is_cpu,
        ))
    }
}

/// Active layer assignment for a single peer.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LayerAssignment {
    pub peer_id: PeerId,
    pub range: LayerRange,
    pub mode: AssignmentMode,
    pub estimated_mem_bytes: u64,
    pub estimated_stage_ms: f64,
}

/// Contiguous layer span where two or more peers overlap.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct OverlapSpan {
    pub start: u16,
    pub end: u16,
    pub peer_ids: Vec<PeerId>,
}

/// Complete overlap and gap analysis across a set of layer slices.
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub struct OverlapReport {
    pub spans: Vec<OverlapSpan>,
    pub overlapping_layer_count: u16,
    pub gaps: Vec<LayerRange>,
}

/// Structured reason why a peer was placed in standby.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StandbyReason {
    HurtsSerialLatency,
    AllLayersCovered,
    ConvergedNoRebalance,
    OverlapConflict,
    ForcedGpuOnly,
    InsufficientMemory,
    InteriorPlacementUnavailable,
}

impl StandbyReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HurtsSerialLatency => "hurts_serial_latency",
            Self::AllLayersCovered => "all_layers_covered",
            Self::ConvergedNoRebalance => "converged_no_rebalance",
            Self::OverlapConflict => "overlap_conflict",
            Self::ForcedGpuOnly => "forced_gpu_only",
            Self::InsufficientMemory => "insufficient_memory",
            Self::InteriorPlacementUnavailable => "interior_placement_unavailable",
        }
    }
}

impl fmt::Display for StandbyReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Decision produced for an individual peer.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum NodeDecision {
    Active(LayerAssignment),
    Standby {
        peer_id: PeerId,
        reason: StandbyReason,
    },
}

/// Complete pure allocation plan returned by strategies and [`crate::registry::allocation::HeterogeneousPlanner`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AllocationPlan {
    pub objective: AllocationObjective,
    pub planner_state: PlannerState,
    pub decisions: Vec<NodeDecision>,
    pub overlap_report: OverlapReport,
    pub rejected_peers: Vec<(PeerId, String)>,
}

/// Errors returned by pure validation and planning entry points.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AllocationError {
    #[error("invalid model profile: {0}")]
    InvalidModel(String),
    #[error(
        "layer overlap detected across {} layer(s)",
        .0.overlapping_layer_count
    )]
    OverlapDetected(OverlapReport),
    #[error("no active peers available for allocation")]
    NoActivePeers,
}
