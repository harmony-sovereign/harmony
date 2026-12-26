//! Gossip-churn hysteresis (`PinnedRouteCache`) for tensor pipeline routing.
//!
//! Prevents 2-second heartbeat/ping/gossip refreshes (`PeerDirectorySync`) from
//! churning active stage assignments or invalidating multi-turn KV caches while
//! still allowing immediate failover on unhealthy peers, layer splits, queue
//! overload, or pure-GPU hot-path upgrades.

use control_plane::registry::PeerInfo;
use latency_engine::{
    solve_min_latency_pipeline_with_policy, CandidateStageNode, PathSolverPolicy, SolvedRoute,
};
use protocol::{ComputeClass, PeerCapability, SpilloverPolicy};

/// Policy governing route pinning and gossip-churn hysteresis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutePinPolicy {
    /// Minimum latency improvement (ms) required for a challenger route to
    /// preempt an otherwise healthy pinned route.
    pub latency_hysteresis_ms: f64,
    /// Queue depth above which a pinned stage is considered overloaded if a
    /// challenger route has `queue_depth == 0` across all stages.
    pub overload_queue_threshold: u32,
    /// Spillover policy used when evaluating pinned routes and GPU upgrades.
    pub spillover: SpilloverPolicy,
}

impl Default for RoutePinPolicy {
    fn default() -> Self {
        Self {
            latency_hysteresis_ms: 5.0,
            overload_queue_threshold: 2,
            spillover: SpilloverPolicy::GpuPreferred,
        }
    }
}

/// Sticky route cache that resists sub-hysteresis RTT jitter across gossip refreshes.
#[derive(Debug, Clone, Default)]
pub struct PinnedRouteCache {
    policy: RoutePinPolicy,
    pinned: Option<Vec<PeerCapability>>,
}

impl PinnedRouteCache {
    /// Create a new [`PinnedRouteCache`] with the given [`RoutePinPolicy`].
    pub fn new(policy: RoutePinPolicy) -> Self {
        Self {
            policy,
            pinned: None,
        }
    }

    /// Return the active [`RoutePinPolicy`].
    pub fn policy(&self) -> RoutePinPolicy {
        self.policy
    }

    /// Return the currently pinned route, if any.
    pub fn pinned_route(&self) -> Option<&[PeerCapability]> {
        self.pinned.as_deref()
    }

    /// Clear any pinned route.
    pub fn clear(&mut self) {
        self.pinned = None;
    }

    /// Keep the currently pinned route if it remains healthy, non-split,
    /// non-overloaded, policy-compliant, and within hysteresis of `challenger`;
    /// otherwise switch to `challenger` and pin it.
    pub fn select_or_keep(
        &mut self,
        challenger: &SolvedRoute,
        healthy_infos: &[PeerInfo],
        candidates: &[CandidateStageNode],
        total_layers: u16,
    ) -> Vec<PeerCapability> {
        if let Some(pinned) = self.pinned.as_deref() {
            if should_keep_pinned(
                self.policy,
                pinned,
                challenger,
                healthy_infos,
                candidates,
                total_layers,
            ) {
                let refreshed: Vec<PeerCapability> = pinned
                    .iter()
                    .filter_map(|p| {
                        healthy_infos
                            .iter()
                            .find(|info| info.capability.peer_id == p.peer_id)
                            .map(|info| info.capability.clone())
                    })
                    .collect();
                if refreshed.len() == pinned.len() {
                    self.pinned = Some(refreshed.clone());
                    return refreshed;
                }
            }
        }

        let resolved: Vec<PeerCapability> = challenger
            .peer_ids
            .iter()
            .filter_map(|id| {
                healthy_infos
                    .iter()
                    .find(|info| info.capability.peer_id.as_str() == id.as_str())
                    .map(|info| info.capability.clone())
            })
            .collect();
        if resolved.len() == challenger.peer_ids.len() && !resolved.is_empty() {
            self.pinned = Some(resolved.clone());
        } else {
            self.pinned = None;
        }
        resolved
    }
}

/// Evaluate whether `pinned` should be kept over `challenger` under `policy`.
pub fn should_keep_pinned(
    policy: RoutePinPolicy,
    pinned: &[PeerCapability],
    challenger: &SolvedRoute,
    healthy_infos: &[PeerInfo],
    candidates: &[CandidateStageNode],
    total_layers: u16,
) -> bool {
    if pinned.is_empty() || total_layers == 0 {
        return false;
    }

    let challenger_all_idle = challenger.stages.iter().all(|s| s.queue_depth == 0);
    let mut pinned_candidates = Vec::with_capacity(pinned.len());

    for pinned_cap in pinned {
        let Some(info) = healthy_infos
            .iter()
            .find(|info| info.capability.peer_id == pinned_cap.peer_id)
        else {
            return false;
        };
        if info.capability.layer_range != pinned_cap.layer_range {
            return false;
        }
        let Some(cand) = candidates
            .iter()
            .find(|c| c.peer_id == pinned_cap.peer_id.as_str())
        else {
            return false;
        };
        if cand.queue_depth > policy.overload_queue_threshold && challenger_all_idle {
            return false;
        }
        pinned_candidates.push(cand.clone());
    }

    let pinned_uses_cpu = pinned
        .iter()
        .any(|p| p.compute_class() == ComputeClass::Cpu);
    let challenger_all_gpu = !challenger.used_cpu_spillover
        && challenger
            .stages
            .iter()
            .all(|s| s.compute_class() == ComputeClass::Gpu);
    if policy.spillover == SpilloverPolicy::GpuPreferred && pinned_uses_cpu && challenger_all_gpu {
        return false;
    }
    if policy.spillover == SpilloverPolicy::GpuOnly && pinned_uses_cpu {
        return false;
    }

    let Ok(pinned_eval) = solve_min_latency_pipeline_with_policy(
        &pinned_candidates,
        total_layers,
        PathSolverPolicy {
            spillover: policy.spillover,
            ..PathSolverPolicy::default()
        },
    ) else {
        return false;
    };

    if challenger.cross_host_hops < pinned_eval.cross_host_hops {
        return false;
    }
    if challenger.estimated_latency_ms + policy.latency_hysteresis_ms
        < pinned_eval.estimated_latency_ms
    {
        return false;
    }

    true
}
