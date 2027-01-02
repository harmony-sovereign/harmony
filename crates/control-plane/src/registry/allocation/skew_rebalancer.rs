//! Rolling peer health skew rebalancer with debounce, hysteresis, and cooldown.

use super::types::NodeCapacityProfile;
use protocol::PeerId;
use std::collections::BTreeMap;

/// Rolling health signal observed from a worker's heartbeat or step telemetry.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PeerHealthSignal {
    pub p_state_tag: Option<String>,
    pub oom_events: u32,
    pub unaccounted_ms: f64,
    pub step_total_ms: f64,
}

/// Configuration for [`SkewRebalancer`] debounce, hysteresis, and anti-flap cooldown.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkewRebalancerConfig {
    pub p8_debounce_samples: u32,
    pub oom_threshold: u32,
    pub unaccounted_ratio_threshold: f64,
    pub unaccounted_debounce_samples: u32,
    pub degraded_weight_factor: f64,
    pub recovery_samples: u32,
    pub cooldown_ms: u64,
}

impl Default for SkewRebalancerConfig {
    fn default() -> Self {
        Self {
            p8_debounce_samples: 3,
            oom_threshold: 2,
            unaccounted_ratio_threshold: 0.35,
            unaccounted_debounce_samples: 3,
            degraded_weight_factor: 0.50,
            recovery_samples: 5,
            cooldown_ms: 30_000,
        }
    }
}

/// Reason a peer's weight was shifted down by [`SkewRebalancer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkewReason {
    SustainedP8Downclock,
    RepeatedOom,
    ElevatedUnaccountedMs,
}

/// Outcome returned by [`SkewRebalancer::observe_sample`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RebalanceDecision {
    Unchanged(f64),
    CooldownHeld(f64),
    ShiftedDown { new_factor: f64, reason: SkewReason },
    Recovered,
}

#[derive(Debug, Clone, Default)]
struct PeerSkewState {
    consecutive_p8: u32,
    rolling_ooms: u32,
    consecutive_high_unaccounted: u32,
    consecutive_healthy: u32,
    current_weight_factor: f64,
    last_transition_ms: Option<u64>,
}

/// Deterministic, clock-injected peer skew rebalancer with hysteresis and cooldown.
#[derive(Debug, Clone)]
pub struct SkewRebalancer {
    config: SkewRebalancerConfig,
    peers: BTreeMap<PeerId, PeerSkewState>,
}

impl Default for SkewRebalancer {
    fn default() -> Self {
        Self::new(SkewRebalancerConfig::default())
    }
}

impl SkewRebalancer {
    pub fn new(config: SkewRebalancerConfig) -> Self {
        let sanitized = SkewRebalancerConfig {
            p8_debounce_samples: config.p8_debounce_samples.max(1),
            oom_threshold: config.oom_threshold.max(1),
            unaccounted_ratio_threshold: if config.unaccounted_ratio_threshold.is_finite() {
                config.unaccounted_ratio_threshold.clamp(0.05, 0.99)
            } else {
                0.35
            },
            unaccounted_debounce_samples: config.unaccounted_debounce_samples.max(1),
            degraded_weight_factor: if config.degraded_weight_factor.is_finite() {
                config.degraded_weight_factor.clamp(0.1, 1.0)
            } else {
                0.50
            },
            recovery_samples: config.recovery_samples.max(1),
            cooldown_ms: config.cooldown_ms,
        };
        Self {
            config: sanitized,
            peers: BTreeMap::new(),
        }
    }

    pub fn observe_sample(
        &mut self,
        peer_id: &PeerId,
        signal: &PeerHealthSignal,
        now_ms: u64,
    ) -> RebalanceDecision {
        let state = self
            .peers
            .entry(peer_id.clone())
            .or_insert_with(|| PeerSkewState {
                current_weight_factor: 1.0,
                ..Default::default()
            });

        let is_p8 = signal
            .p_state_tag
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case("p8"));
        if is_p8 {
            state.consecutive_p8 = state.consecutive_p8.saturating_add(1);
        } else {
            state.consecutive_p8 = 0;
        }

        if signal.oom_events > 0 {
            state.rolling_ooms = state.rolling_ooms.saturating_add(signal.oom_events);
        } else {
            state.rolling_ooms = state.rolling_ooms.saturating_sub(1);
        }

        let high_unaccounted = signal.step_total_ms.is_finite()
            && signal.step_total_ms > 0.0
            && signal.unaccounted_ms.is_finite()
            && (signal.unaccounted_ms / signal.step_total_ms)
                >= self.config.unaccounted_ratio_threshold;
        if high_unaccounted {
            state.consecutive_high_unaccounted =
                state.consecutive_high_unaccounted.saturating_add(1);
        } else {
            state.consecutive_high_unaccounted = 0;
        }

        let trigger = if state.rolling_ooms >= self.config.oom_threshold {
            Some(SkewReason::RepeatedOom)
        } else if state.consecutive_p8 >= self.config.p8_debounce_samples {
            Some(SkewReason::SustainedP8Downclock)
        } else if state.consecutive_high_unaccounted >= self.config.unaccounted_debounce_samples {
            Some(SkewReason::ElevatedUnaccountedMs)
        } else {
            None
        };

        let in_cooldown = state
            .last_transition_ms
            .is_some_and(|t| now_ms.saturating_sub(t) < self.config.cooldown_ms);

        if let Some(reason) = trigger {
            state.consecutive_healthy = 0;
            if (state.current_weight_factor - self.config.degraded_weight_factor).abs() < 1e-9 {
                return RebalanceDecision::Unchanged(state.current_weight_factor);
            }
            if in_cooldown {
                return RebalanceDecision::CooldownHeld(state.current_weight_factor);
            }
            state.current_weight_factor = self.config.degraded_weight_factor;
            state.last_transition_ms = Some(now_ms);
            return RebalanceDecision::ShiftedDown {
                new_factor: state.current_weight_factor,
                reason,
            };
        }

        if state.current_weight_factor < 1.0 - 1e-9 {
            state.consecutive_healthy = state.consecutive_healthy.saturating_add(1);
            if state.consecutive_healthy >= self.config.recovery_samples && !in_cooldown {
                state.current_weight_factor = 1.0;
                state.rolling_ooms = 0;
                state.consecutive_healthy = 0;
                state.last_transition_ms = Some(now_ms);
                return RebalanceDecision::Recovered;
            }
            if in_cooldown {
                return RebalanceDecision::CooldownHeld(state.current_weight_factor);
            }
        }

        RebalanceDecision::Unchanged(state.current_weight_factor)
    }

    pub fn weight_factor(&self, peer_id: &PeerId) -> f64 {
        self.peers
            .get(peer_id)
            .map_or(1.0, |s| s.current_weight_factor)
    }

    pub fn is_degraded(&self, peer_id: &PeerId) -> bool {
        self.weight_factor(peer_id) < 1.0 - 1e-9
    }

    pub fn apply_to_node_profile(&self, node: &mut NodeCapacityProfile) {
        let factor = self.weight_factor(&node.peer_id);
        if (factor - 1.0).abs() < 1e-9 {
            return;
        }
        if node.est_bw_gbps.is_finite() && node.est_bw_gbps > 0.0 {
            node.est_bw_gbps = (f64::from(node.est_bw_gbps) * factor).max(1.0) as f32;
        }
        if let Some(tok_s) = node.measured_tok_s {
            if tok_s.is_finite() && tok_s > 0.0 {
                node.measured_tok_s = Some((f64::from(tok_s) * factor).max(0.1) as f32);
            }
        }
    }

    pub fn remove_peer(&mut self, peer_id: &PeerId) {
        self.peers.remove(peer_id);
    }
}

#[cfg(test)]
#[path = "skew_rebalancer_tests.rs"]
mod tests;
