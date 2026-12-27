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
use std::time::{Duration, Instant};

/// Default minimum dwell time (10s) before a healthy pinned route can be
/// preempted for latency-only improvements.
pub const DEFAULT_MIN_ROUTE_DWELL: Duration = Duration::from_secs(10);

/// Default cooldown (10s) between consecutive latency-triggered route switches.
pub const DEFAULT_ROUTE_SWITCH_COOLDOWN: Duration = Duration::from_secs(10);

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
    /// Minimum dwell duration before a healthy pinned route can be replaced
    /// for latency-only improvements (`>= 10s` default anti-flap guard).
    pub min_dwell: Duration,
    /// Minimum cooldown between consecutive latency-triggered route switches.
    pub switch_cooldown: Duration,
}

impl Default for RoutePinPolicy {
    fn default() -> Self {
        Self {
            latency_hysteresis_ms: 5.0,
            overload_queue_threshold: 2,
            spillover: SpilloverPolicy::GpuPreferred,
            min_dwell: DEFAULT_MIN_ROUTE_DWELL,
            switch_cooldown: DEFAULT_ROUTE_SWITCH_COOLDOWN,
        }
    }
}

/// Sticky route cache that resists sub-hysteresis RTT jitter across gossip refreshes.
#[derive(Debug, Clone, Default)]
pub struct PinnedRouteCache {
    policy: RoutePinPolicy,
    pinned: Option<Vec<PeerCapability>>,
    pinned_at: Option<Instant>,
    last_switch_at: Option<Instant>,
}

impl PinnedRouteCache {
    /// Create a new [`PinnedRouteCache`] with the given [`RoutePinPolicy`].
    pub fn new(policy: RoutePinPolicy) -> Self {
        Self {
            policy,
            pinned: None,
            pinned_at: None,
            last_switch_at: None,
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
        self.pinned_at = None;
    }

    /// Keep the currently pinned route if it remains healthy, non-split,
    /// non-overloaded, policy-compliant, within dwell/cooldown, and within
    /// hysteresis of `challenger`; otherwise switch to `challenger` and pin it.
    pub fn select_or_keep(
        &mut self,
        challenger: &SolvedRoute,
        healthy_infos: &[PeerInfo],
        candidates: &[CandidateStageNode],
        total_layers: u16,
    ) -> Vec<PeerCapability> {
        self.select_or_keep_at(
            challenger,
            healthy_infos,
            candidates,
            total_layers,
            Instant::now(),
        )
    }

    /// Deterministic clock-injected variant of [`Self::select_or_keep`].
    pub fn select_or_keep_at(
        &mut self,
        challenger: &SolvedRoute,
        healthy_infos: &[PeerInfo],
        candidates: &[CandidateStageNode],
        total_layers: u16,
        now: Instant,
    ) -> Vec<PeerCapability> {
        if let Some(pinned) = self.pinned.as_deref() {
            let decision = evaluate_pinned_route(
                self.policy,
                pinned,
                challenger,
                healthy_infos,
                candidates,
                total_layers,
            );
            let within_dwell = self
                .pinned_at
                .is_some_and(|t| now.saturating_duration_since(t) < self.policy.min_dwell);
            let within_cooldown = self
                .last_switch_at
                .is_some_and(|t| now.saturating_duration_since(t) < self.policy.switch_cooldown);
            let keep = match decision {
                PinDecision::Keep => true,
                PinDecision::SwitchSoft => within_dwell || within_cooldown,
                PinDecision::SwitchHard => false,
            };
            if keep {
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
            if self.pinned.is_some() {
                self.last_switch_at = Some(now);
            }
            self.pinned = Some(resolved.clone());
            self.pinned_at = Some(now);
        } else {
            self.pinned = None;
            self.pinned_at = None;
        }
        resolved
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PinDecision {
    Keep,
    SwitchSoft,
    SwitchHard,
}

fn evaluate_pinned_route(
    policy: RoutePinPolicy,
    pinned: &[PeerCapability],
    challenger: &SolvedRoute,
    healthy_infos: &[PeerInfo],
    candidates: &[CandidateStageNode],
    total_layers: u16,
) -> PinDecision {
    if pinned.is_empty() || total_layers == 0 {
        return PinDecision::SwitchHard;
    }

    let challenger_all_idle = challenger.stages.iter().all(|s| s.queue_depth == 0);
    let mut pinned_candidates = Vec::with_capacity(pinned.len());

    for pinned_cap in pinned {
        let Some(info) = healthy_infos
            .iter()
            .find(|info| info.capability.peer_id == pinned_cap.peer_id)
        else {
            return PinDecision::SwitchHard;
        };
        if info.capability.layer_range != pinned_cap.layer_range {
            return PinDecision::SwitchHard;
        }
        let Some(cand) = candidates
            .iter()
            .find(|c| c.peer_id == pinned_cap.peer_id.as_str())
        else {
            return PinDecision::SwitchHard;
        };
        if cand.queue_depth > policy.overload_queue_threshold && challenger_all_idle {
            return PinDecision::SwitchHard;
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
        return PinDecision::SwitchHard;
    }
    if policy.spillover == SpilloverPolicy::GpuOnly && pinned_uses_cpu {
        return PinDecision::SwitchHard;
    }

    let Ok(pinned_eval) = solve_min_latency_pipeline_with_policy(
        &pinned_candidates,
        total_layers,
        PathSolverPolicy {
            spillover: policy.spillover,
            ..PathSolverPolicy::default()
        },
    ) else {
        return PinDecision::SwitchHard;
    };

    if challenger.cross_host_hops < pinned_eval.cross_host_hops {
        return PinDecision::SwitchHard;
    }
    if challenger.estimated_latency_ms + policy.latency_hysteresis_ms
        < pinned_eval.estimated_latency_ms
    {
        return PinDecision::SwitchSoft;
    }

    PinDecision::Keep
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
    evaluate_pinned_route(
        policy,
        pinned,
        challenger,
        healthy_infos,
        candidates,
        total_layers,
    ) == PinDecision::Keep
}
