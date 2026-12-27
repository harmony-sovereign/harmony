//! Entropy-aware N-device MoE expert replica planner & Wi-Fi route guard (`M7.4`).
//!
//! Consumes `M4` [`DeviceProfile`]s, [`LinkQualityEstimator`] snapshots, and
//! `protocol::moe::MoeLayerGeometry` to enforce the `0..expert_count` coverage
//! invariant, selective hot-expert replication under checked memory budgets with
//! `shared_memory_pool_id` deduplication, and the `no-all-to-all-over-WiFi` guard.

use crate::link_quality::{link_penalty_ms, LinkQualityEstimator, LinkStabilityState};
use crate::placement::profile::{
    DeviceProfile, DeviceTier, SanitizedDeviceProfile, MAX_DEVICE_MEMORY_BYTES,
};
use protocol::moe::{MoeConfigError, MoeLayerGeometry};
use std::collections::{BTreeMap, HashSet};
use thiserror::Error;

/// Maximum per-layer hot-expert replica slots (matches `compute_plane::moe::MAX_EXPERT_REPLICA_SLOTS`).
pub const MAX_EXPERT_REPLICA_SLOTS: u16 = 16;

/// Typed errors returned by [`EntropyAwareReplicaPlanner`] and [`ExpertPlacementPolicy`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ExpertPlacementError {
    /// No authenticated, healthy devices with usable memory are available.
    #[error("no eligible authenticated/healthy devices in cluster")]
    EmptyCluster,
    /// `max_replicas` is outside `1..=MAX_EXPERT_REPLICA_SLOTS`.
    #[error("invalid max_replicas={max_replicas} (expected 1..={MAX_EXPERT_REPLICA_SLOTS})")]
    InvalidMaxReplicas { max_replicas: u16 },
    /// Invalid placement policy threshold.
    #[error("invalid placement policy: {0}")]
    InvalidPolicy(String),
    /// MoE layer geometry validation failed.
    #[error("invalid MoE geometry: {0}")]
    InvalidGeometry(#[from] MoeConfigError),
    /// Invalid activation summary for a layer.
    #[error("invalid activation summary at layer {layer_idx}: {reason}")]
    InvalidActivationSummary { layer_idx: u16, reason: String },
    /// Cluster memory pools cannot fit all `0..num_experts` primary replicas.
    #[error(
        "insufficient cluster capacity at layer {layer_idx}: need {required_bytes} bytes, available {available_bytes} bytes"
    )]
    InsufficientClusterCapacity {
        layer_idx: u16,
        required_bytes: u64,
        available_bytes: u64,
    },
    /// Checked memory arithmetic overflowed.
    #[error("checked arithmetic overflow in expert placement")]
    CapacityOverflow,
}

/// Policy governing selective hot-expert replication and the no-all-to-all-over-WiFi guard.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertPlacementPolicy {
    /// Maximum replicas per expert (`1..=MAX_EXPERT_REPLICA_SLOTS`).
    pub max_replicas: u16,
    /// Normalized entropy threshold below which hot experts are replicated (`0.0..=1.0`).
    pub entropy_replication_threshold: f64,
    /// Wi-Fi RTT threshold (ms) above which cross-host routing is penalized.
    pub wifi_rtt_penalty_threshold_ms: f64,
    /// Wi-Fi jitter threshold (ms) above which cross-host routing is penalized.
    pub wifi_jitter_penalty_threshold_ms: f64,
    /// Wi-Fi packet loss threshold above which cross-host routing is penalized.
    pub wifi_loss_penalty_threshold: f32,
    /// Additive penalty (ms) per relayed hop.
    pub relayed_hop_penalty_ms: f64,
}

impl Default for ExpertPlacementPolicy {
    fn default() -> Self {
        Self {
            max_replicas: 2,
            entropy_replication_threshold: 0.85,
            wifi_rtt_penalty_threshold_ms: 15.0,
            wifi_jitter_penalty_threshold_ms: 5.0,
            wifi_loss_penalty_threshold: 0.01,
            relayed_hop_penalty_ms: 25.0,
        }
    }
}

impl ExpertPlacementPolicy {
    /// Validate policy bounds (`1 <= max_replicas <= MAX_EXPERT_REPLICA_SLOTS`, finite thresholds).
    pub fn validate(&self) -> Result<(), ExpertPlacementError> {
        if self.max_replicas == 0 || self.max_replicas > MAX_EXPERT_REPLICA_SLOTS {
            return Err(ExpertPlacementError::InvalidMaxReplicas {
                max_replicas: self.max_replicas,
            });
        }
        if !self.entropy_replication_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.entropy_replication_threshold)
        {
            return Err(ExpertPlacementError::InvalidPolicy(
                "entropy_replication_threshold must be finite in [0.0, 1.0]".to_string(),
            ));
        }
        if !self.wifi_rtt_penalty_threshold_ms.is_finite()
            || self.wifi_rtt_penalty_threshold_ms < 0.0
            || !self.wifi_jitter_penalty_threshold_ms.is_finite()
            || self.wifi_jitter_penalty_threshold_ms < 0.0
            || !self.wifi_loss_penalty_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.wifi_loss_penalty_threshold)
            || !self.relayed_hop_penalty_ms.is_finite()
            || self.relayed_hop_penalty_ms < 0.0
        {
            return Err(ExpertPlacementError::InvalidPolicy(
                "Wi-Fi penalty thresholds must be finite and non-negative".to_string(),
            ));
        }
        Ok(())
    }
}

/// Numeric activation summary for a single MoE layer (decoupled from `compute-plane`).
#[derive(Debug, Clone, PartialEq)]
pub struct LayerActivationSummary {
    pub layer_idx: u16,
    pub normalized_entropy: f64,
    pub expert_scores: Vec<f64>,
}

/// Replica assignment for a single routed expert `expert_idx` in `layer_idx`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertReplicaAssignment {
    pub layer_idx: u16,
    pub expert_idx: u16,
    /// Authenticated, healthy peer IDs holding this expert (primary first).
    pub replica_peer_ids: Vec<String>,
}

/// Per-node memory accounting after placing a layer's experts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeExpertBudget {
    pub peer_id: String,
    pub assigned_expert_count: usize,
    pub used_bytes: u64,
    pub capacity_bytes: u64,
}

/// Complete replica plan for a single decoder layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerReplicaPlan {
    pub layer_idx: u16,
    pub expert_assignments: Vec<ExpertReplicaAssignment>,
    pub node_budgets: Vec<NodeExpertBudget>,
    pub total_replicas: usize,
}

/// Route target selected by [`select_expert_route`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExpertRouteTarget {
    /// Execute locally (local replica exists, or Wi-Fi guard prefers local CPU+RAM fallback).
    Local,
    /// Execute on a remote authenticated, healthy peer holding the expert.
    RemotePeer { peer_id: String },
}

/// Deterministic routing decision for a single expert invocation.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertRouteDecision {
    pub expert_idx: u16,
    pub target: ExpertRouteTarget,
    pub estimated_local_cost_ms: Option<f64>,
    pub estimated_remote_cost_ms: Option<f64>,
    pub reason: &'static str,
}

struct NodeSlot {
    profile: SanitizedDeviceProfile,
    pool_key: String,
    degraded: bool,
    link_penalty: f64,
    assigned_count: usize,
    used_bytes: u64,
    capacity_bytes: u64,
}

/// Entropy-aware N-device MoE expert replica planner (`N >= 1`).
#[derive(Debug, Clone, Default)]
pub struct EntropyAwareReplicaPlanner;

impl EntropyAwareReplicaPlanner {
    /// Plan primary coverage (`0..num_experts`) and selective hot-expert replication.
    ///
    /// - Dense layers (`!geometry.is_moe_layer()`) return an empty plan with zero overhead.
    /// - Unauthenticated, unhealthy, and zero-memory peers are excluded unconditionally.
    /// - `shared_memory_pool_id` pools are deduplicated so physical memory is never double-counted.
    /// - Output is deterministic and independent of input `devices` slice order.
    pub fn plan_layer(
        &self,
        devices: &[DeviceProfile],
        link_estimator: Option<&LinkQualityEstimator>,
        geometry: &MoeLayerGeometry,
        activation: Option<&LayerActivationSummary>,
        policy: &ExpertPlacementPolicy,
    ) -> Result<LayerReplicaPlan, ExpertPlacementError> {
        policy.validate()?;
        geometry.validate()?;

        if !geometry.is_moe_layer() {
            return Ok(LayerReplicaPlan {
                layer_idx: geometry.layer_idx,
                expert_assignments: Vec::new(),
                node_budgets: Vec::new(),
                total_replicas: 0,
            });
        }

        let num_experts = geometry.num_experts as usize;
        let expert_bytes = geometry.single_expert_bytes;

        let scores = validate_activation_scores(geometry, activation)?;
        let normalized_entropy = activation.map_or(1.0, |a| a.normalized_entropy);

        let mut sanitized: Vec<SanitizedDeviceProfile> =
            devices.iter().filter_map(DeviceProfile::sanitize).collect();
        if sanitized.is_empty() {
            return Err(ExpertPlacementError::EmptyCluster);
        }
        // Deterministic ordering independent of peer registration order.
        sanitized.sort_by(|a, b| a.peer_id.cmp(&b.peer_id));
        sanitized.dedup_by(|a, b| a.peer_id == b.peer_id);

        let mut pool_remaining: BTreeMap<String, u64> = BTreeMap::new();
        let mut nodes: Vec<NodeSlot> = Vec::with_capacity(sanitized.len());
        for prof in sanitized {
            let cap = prof
                .usable_vram_bytes
                .checked_add(prof.usable_ram_bytes)
                .unwrap_or(MAX_DEVICE_MEMORY_BYTES)
                .min(MAX_DEVICE_MEMORY_BYTES);
            let pool_key = prof
                .shared_memory_pool_id
                .clone()
                .unwrap_or_else(|| prof.peer_id.clone());
            pool_remaining
                .entry(pool_key.clone())
                .and_modify(|existing| *existing = (*existing).max(cap))
                .or_insert(cap);

            let (degraded, link_penalty) = link_status(&prof, link_estimator, policy);
            nodes.push(NodeSlot {
                profile: prof,
                pool_key,
                degraded,
                link_penalty,
                assigned_count: 0,
                used_bytes: 0,
                capacity_bytes: cap,
            });
        }

        let total_cluster_bytes = pool_remaining
            .values()
            .try_fold(0_u64, |acc, &v| acc.checked_add(v))
            .ok_or(ExpertPlacementError::CapacityOverflow)?;
        let required_primary_bytes = expert_bytes
            .checked_mul(geometry.num_experts as u64)
            .ok_or(ExpertPlacementError::CapacityOverflow)?;
        if total_cluster_bytes < required_primary_bytes {
            return Err(ExpertPlacementError::InsufficientClusterCapacity {
                layer_idx: geometry.layer_idx,
                required_bytes: required_primary_bytes,
                available_bytes: total_cluster_bytes,
            });
        }

        // Order experts by hotness descending (tie-break expert_idx ascending).
        let mut expert_order: Vec<usize> = (0..num_experts).collect();
        expert_order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));

        let mut assignments: Vec<Vec<String>> = vec![Vec::new(); num_experts];

        // Pass 1: Hard coverage invariant — every expert 0..num_experts placed on >= 1 node.
        for &exp_idx in &expert_order {
            let best_node = pick_best_node(&nodes, &pool_remaining, expert_bytes, None);
            let Some(node_idx) = best_node else {
                return Err(ExpertPlacementError::InsufficientClusterCapacity {
                    layer_idx: geometry.layer_idx,
                    required_bytes: required_primary_bytes,
                    available_bytes: total_cluster_bytes,
                });
            };
            allocate_expert(&mut nodes[node_idx], &mut pool_remaining, expert_bytes)?;
            assignments[exp_idx].push(nodes[node_idx].profile.peer_id.clone());
        }

        // Pass 2: Selective hot-expert replication under max_replicas and entropy threshold.
        if policy.max_replicas > 1
            && (normalized_entropy <= policy.entropy_replication_threshold || activation.is_some())
        {
            for &exp_idx in &expert_order {
                while assignments[exp_idx].len() < policy.max_replicas as usize {
                    let already: HashSet<&str> =
                        assignments[exp_idx].iter().map(String::as_str).collect();
                    let next_node =
                        pick_best_node(&nodes, &pool_remaining, expert_bytes, Some(&already));
                    let Some(node_idx) = next_node else {
                        break;
                    };
                    if nodes[node_idx].degraded {
                        break;
                    }
                    allocate_expert(&mut nodes[node_idx], &mut pool_remaining, expert_bytes)?;
                    assignments[exp_idx].push(nodes[node_idx].profile.peer_id.clone());
                }
            }
        }

        let mut total_replicas = 0_usize;
        let expert_assignments = assignments
            .into_iter()
            .enumerate()
            .map(|(idx, replica_peer_ids)| {
                total_replicas += replica_peer_ids.len();
                ExpertReplicaAssignment {
                    layer_idx: geometry.layer_idx,
                    expert_idx: idx as u16,
                    replica_peer_ids,
                }
            })
            .collect();

        let node_budgets = nodes
            .into_iter()
            .map(|n| NodeExpertBudget {
                peer_id: n.profile.peer_id,
                assigned_expert_count: n.assigned_count,
                used_bytes: n.used_bytes,
                capacity_bytes: n.capacity_bytes,
            })
            .collect();

        Ok(LayerReplicaPlan {
            layer_idx: geometry.layer_idx,
            expert_assignments,
            node_budgets,
            total_replicas,
        })
    }
}

fn validate_activation_scores(
    geometry: &MoeLayerGeometry,
    activation: Option<&LayerActivationSummary>,
) -> Result<Vec<f64>, ExpertPlacementError> {
    let n = geometry.num_experts as usize;
    let Some(act) = activation else {
        return Ok(vec![1.0; n]);
    };
    if !act.normalized_entropy.is_finite() || !(0.0..=1.0).contains(&act.normalized_entropy) {
        return Err(ExpertPlacementError::InvalidActivationSummary {
            layer_idx: geometry.layer_idx,
            reason: "normalized_entropy must be finite in [0.0, 1.0]".to_string(),
        });
    }
    if act.expert_scores.len() != n {
        return Err(ExpertPlacementError::InvalidActivationSummary {
            layer_idx: geometry.layer_idx,
            reason: format!(
                "expected {} expert_scores, got {}",
                n,
                act.expert_scores.len()
            ),
        });
    }
    if act.expert_scores.iter().any(|&s| !s.is_finite() || s < 0.0) {
        return Err(ExpertPlacementError::InvalidActivationSummary {
            layer_idx: geometry.layer_idx,
            reason: "expert_scores must be finite and non-negative".to_string(),
        });
    }
    Ok(act.expert_scores.clone())
}

fn link_status(
    prof: &SanitizedDeviceProfile,
    link_estimator: Option<&LinkQualityEstimator>,
    policy: &ExpertPlacementPolicy,
) -> (bool, f64) {
    let snap = link_estimator.and_then(|est| est.snapshot(&prof.peer_id));
    let rtt = snap.map_or(prof.link_rtt_ms, |s| s.ewma_rtt_ms);
    let jitter = snap.map_or(prof.link_jitter_ms, |s| s.ewma_jitter_ms);
    let loss = snap.map_or(prof.link_loss_rate, |s| s.ewma_loss_rate);
    let degraded = snap.is_some_and(|s| s.stability == LinkStabilityState::Degraded)
        || prof.relayed_hops > 0
        || loss > policy.wifi_loss_penalty_threshold;
    let penalty = rtt
        + jitter * 2.0
        + link_penalty_ms(loss, prof.retransmit_rate, 1500)
        + f64::from(prof.relayed_hops) * policy.relayed_hop_penalty_ms;
    (degraded, penalty)
}

fn pick_best_node(
    nodes: &[NodeSlot],
    pool_remaining: &BTreeMap<String, u64>,
    expert_bytes: u64,
    exclude_peers: Option<&HashSet<&str>>,
) -> Option<usize> {
    let mut best: Option<(usize, (u8, u8, usize, f64))> = None;
    for (idx, node) in nodes.iter().enumerate() {
        if let Some(excl) = exclude_peers {
            if excl.contains(node.profile.peer_id.as_str()) {
                continue;
            }
        }
        let rem = pool_remaining.get(&node.pool_key).copied().unwrap_or(0);
        if rem < expert_bytes {
            continue;
        }
        let degraded_rank = u8::from(node.degraded);
        let tier_rank = match node.profile.tier {
            DeviceTier::GpuVram => 0,
            DeviceTier::UnifiedOrHostRam => 1,
            DeviceTier::CpuOnly => 2,
        };
        let key = (
            degraded_rank,
            tier_rank,
            node.assigned_count,
            node.link_penalty - node.profile.memory_bw_gbps * 0.01,
        );
        let replace = match best {
            None => true,
            Some((best_idx, best_key)) => {
                key < best_key
                    || (key == best_key && node.profile.peer_id < nodes[best_idx].profile.peer_id)
            }
        };
        if replace {
            best = Some((idx, key));
        }
    }
    best.map(|(idx, _)| idx)
}

fn allocate_expert(
    node: &mut NodeSlot,
    pool_remaining: &mut BTreeMap<String, u64>,
    expert_bytes: u64,
) -> Result<(), ExpertPlacementError> {
    let rem = pool_remaining
        .get_mut(&node.pool_key)
        .ok_or(ExpertPlacementError::CapacityOverflow)?;
    *rem = rem
        .checked_sub(expert_bytes)
        .ok_or(ExpertPlacementError::CapacityOverflow)?;
    node.used_bytes = node
        .used_bytes
        .checked_add(expert_bytes)
        .ok_or(ExpertPlacementError::CapacityOverflow)?;
    node.assigned_count += 1;
    Ok(())
}

/// Deterministic `no-all-to-all-over-WiFi` expert route selector.
///
/// 1. Always selects [`ExpertRouteTarget::Local`] when `local_peer_id` holds a replica,
///    even if a remote GPU is faster.
/// 2. Otherwise evaluates authenticated, healthy remote replicas using link RTT, jitter,
///    loss, and relayed-hop penalties. If `local_cpu_fallback_ms` is available and cheaper
///    than the best remote link cost, selects [`ExpertRouteTarget::Local`].
/// 3. Allows [`ExpertRouteTarget::RemotePeer`] only when no local replica exists AND an
///    authenticated, healthy remote peer beats local fallback (or is required for coverage).
pub fn select_expert_route(
    local_peer_id: &str,
    assignment: &ExpertReplicaAssignment,
    devices: &[DeviceProfile],
    link_estimator: Option<&LinkQualityEstimator>,
    expert_bytes: u64,
    local_cpu_fallback_ms: Option<f64>,
    policy: &ExpertPlacementPolicy,
) -> ExpertRouteDecision {
    if assignment
        .replica_peer_ids
        .iter()
        .any(|p| p == local_peer_id)
    {
        return ExpertRouteDecision {
            expert_idx: assignment.expert_idx,
            target: ExpertRouteTarget::Local,
            estimated_local_cost_ms: local_cpu_fallback_ms,
            estimated_remote_cost_ms: None,
            reason: "local_replica",
        };
    }

    let mut best_remote: Option<(String, f64)> = None;
    for peer_id in &assignment.replica_peer_ids {
        let Some(prof) = devices
            .iter()
            .find(|d| d.peer_id == *peer_id)
            .and_then(DeviceProfile::sanitize)
        else {
            continue;
        };
        let (degraded, link_cost_ms) = link_status(&prof, link_estimator, policy);
        let bw_bytes_per_ms = prof.memory_bw_gbps * 1_000_000.0;
        let compute_ms = (expert_bytes as f64) / bw_bytes_per_ms.max(1.0);
        let wifi_penalized = degraded
            || prof.link_rtt_ms > policy.wifi_rtt_penalty_threshold_ms
            || prof.link_jitter_ms > policy.wifi_jitter_penalty_threshold_ms;
        let total_remote_ms = link_cost_ms + compute_ms + if wifi_penalized { 50.0 } else { 0.0 };

        let replace = match &best_remote {
            None => true,
            Some((best_id, best_cost)) => {
                total_remote_ms < *best_cost
                    || ((total_remote_ms - *best_cost).abs() < 1e-12 && prof.peer_id < *best_id)
            }
        };
        if replace {
            best_remote = Some((prof.peer_id, total_remote_ms));
        }
    }

    match best_remote {
        None => ExpertRouteDecision {
            expert_idx: assignment.expert_idx,
            target: ExpertRouteTarget::Local,
            estimated_local_cost_ms: local_cpu_fallback_ms,
            estimated_remote_cost_ms: None,
            reason: "no_healthy_remote_peer",
        },
        Some((peer_id, remote_ms)) => {
            if let Some(local_ms) = local_cpu_fallback_ms {
                if local_ms.is_finite() && remote_ms > local_ms {
                    return ExpertRouteDecision {
                        expert_idx: assignment.expert_idx,
                        target: ExpertRouteTarget::Local,
                        estimated_local_cost_ms: Some(local_ms),
                        estimated_remote_cost_ms: Some(remote_ms),
                        reason: "wifi_guard_local_fallback",
                    };
                }
            }
            ExpertRouteDecision {
                expert_idx: assignment.expert_idx,
                target: ExpertRouteTarget::RemotePeer { peer_id },
                estimated_local_cost_ms: local_cpu_fallback_ms,
                estimated_remote_cost_ms: Some(remote_ms),
                reason: "remote_peer_selected",
            }
        }
    }
}

#[cfg(test)]
#[path = "moe_placement_tests.rs"]
mod tests;
