//! EWMA + sliding-window link quality estimator for stage planning and route anti-flap.

use std::collections::{HashMap, VecDeque};

#[cfg(test)]
#[path = "link_quality_tests.rs"]
mod tests;

/// Instantaneous link health sample derived from `PeerPathSnapshot`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LinkHealthSample {
    pub rtt_ms: f64,
    pub jitter_ms: f64,
    pub loss_rate: f32,
    pub retransmit_rate: f32,
    pub current_mtu: u16,
    pub estimated_bw_mbps: f64,
}

/// Stability state for anti-flap hysteresis on a peer link.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LinkStabilityState {
    #[default]
    Healthy,
    Degraded,
}

/// Hysteresis thresholds preventing single-sample Wi-Fi spikes from flapping placement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinkHysteresisConfig {
    /// Window average score below which a `Healthy` link counts toward `Degraded`.
    pub enter_degraded_threshold: f64,
    /// Window average score above which a `Degraded` link counts toward recovery.
    pub exit_degraded_threshold: f64,
    /// Consecutive qualifying samples required before flipping stability state.
    pub min_dwell_samples: u32,
    /// Additive penalty (ms) per relayed hop.
    pub relayed_hop_penalty_ms: f64,
}

impl Default for LinkHysteresisConfig {
    fn default() -> Self {
        Self {
            enter_degraded_threshold: 0.55,
            exit_degraded_threshold: 0.72,
            min_dwell_samples: 3,
            relayed_hop_penalty_ms: 25.0,
        }
    }
}

/// Smoothed link quality snapshot for a peer.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LinkHealthSnapshot {
    pub ewma_rtt_ms: f64,
    pub ewma_jitter_ms: f64,
    pub ewma_loss_rate: f32,
    pub window_avg_score: f64,
    pub health_score: f64,
    pub penalty_ms: f64,
    pub stability: LinkStabilityState,
}

/// Compute additive latency penalty (ms) for packet loss, retransmits, and low-MTU paths.
pub fn link_penalty_ms(loss_rate: f32, retransmit_rate: f32, current_mtu: u16) -> f64 {
    let loss = if loss_rate.is_finite() {
        f64::from(loss_rate.clamp(0.0, 1.0))
    } else {
        0.0
    };
    let retx = if retransmit_rate.is_finite() {
        f64::from(retransmit_rate.clamp(0.0, 1.0))
    } else {
        0.0
    };
    let mtu_penalty = if current_mtu > 0 && current_mtu < 1360 {
        1.5
    } else {
        0.0
    };
    loss * 250.0 + retx * 120.0 + mtu_penalty
}

#[derive(Debug, Clone)]
struct PeerLinkState {
    samples: u64,
    ewma_rtt_ms: f64,
    ewma_jitter_ms: f64,
    ewma_loss_rate: f32,
    window: VecDeque<f64>,
    stability: LinkStabilityState,
    dwell_streak: u32,
    last: LinkHealthSnapshot,
}

/// Maintains EWMA + sliding-window health scores (`0.0..=1.0`) and anti-flap hysteresis per peer.
#[derive(Debug, Clone)]
pub struct LinkQualityEstimator {
    window_len: usize,
    hysteresis: LinkHysteresisConfig,
    peers: HashMap<String, PeerLinkState>,
}

impl Default for LinkQualityEstimator {
    fn default() -> Self {
        Self::new(8)
    }
}

impl LinkQualityEstimator {
    pub fn new(window_len: usize) -> Self {
        Self::with_hysteresis(window_len, LinkHysteresisConfig::default())
    }

    pub fn with_hysteresis(window_len: usize, hysteresis: LinkHysteresisConfig) -> Self {
        Self {
            window_len: window_len.max(1),
            hysteresis,
            peers: HashMap::new(),
        }
    }

    pub fn observe(&mut self, peer_id: &str, sample: LinkHealthSample) -> LinkHealthSnapshot {
        self.observe_with_hops(peer_id, sample, 1, 0)
    }

    pub fn observe_with_hops(
        &mut self,
        peer_id: &str,
        sample: LinkHealthSample,
        direct_hops: u32,
        relayed_hops: u32,
    ) -> LinkHealthSnapshot {
        let rtt_ms = if sample.rtt_ms.is_finite() && sample.rtt_ms >= 0.0 {
            sample.rtt_ms
        } else {
            0.0
        };
        let jitter_ms = if sample.jitter_ms.is_finite() && sample.jitter_ms >= 0.0 {
            sample.jitter_ms
        } else {
            0.0
        };
        let loss_rate = if sample.loss_rate.is_finite() {
            sample.loss_rate.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let retransmit_rate = if sample.retransmit_rate.is_finite() {
            sample.retransmit_rate.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let relay_penalty_score = if relayed_hops > 0 {
            0.25 * f64::from(relayed_hops.min(4))
        } else if direct_hops == 0 {
            0.05
        } else {
            0.0
        };

        let instant_score = (1.0
            - (f64::from(loss_rate) * 3.0 + f64::from(retransmit_rate) * 1.5)
            - (jitter_ms / 150.0)
            - (rtt_ms / 500.0)
            - relay_penalty_score)
            .clamp(0.0, 1.0);

        let entry = self
            .peers
            .entry(peer_id.to_string())
            .or_insert_with(|| PeerLinkState {
                samples: 0,
                ewma_rtt_ms: rtt_ms,
                ewma_jitter_ms: jitter_ms,
                ewma_loss_rate: loss_rate,
                window: VecDeque::with_capacity(self.window_len),
                stability: LinkStabilityState::Healthy,
                dwell_streak: 0,
                last: LinkHealthSnapshot::default(),
            });

        if entry.samples == 0 {
            entry.ewma_rtt_ms = rtt_ms;
            entry.ewma_jitter_ms = jitter_ms;
            entry.ewma_loss_rate = loss_rate;
        } else {
            entry.ewma_rtt_ms = 0.80 * entry.ewma_rtt_ms + 0.20 * rtt_ms;
            entry.ewma_jitter_ms = 0.75 * entry.ewma_jitter_ms + 0.25 * jitter_ms;
            entry.ewma_loss_rate = 0.50 * entry.ewma_loss_rate + 0.50 * loss_rate;
        }
        entry.samples = entry.samples.saturating_add(1);

        if entry.window.len() == self.window_len {
            entry.window.pop_front();
        }
        entry.window.push_back(instant_score);
        let window_avg_score =
            entry.window.iter().sum::<f64>() / (entry.window.len().max(1) as f64);

        let min_dwell = self.hysteresis.min_dwell_samples.max(1);
        match entry.stability {
            LinkStabilityState::Healthy => {
                if window_avg_score < self.hysteresis.enter_degraded_threshold {
                    entry.dwell_streak = entry.dwell_streak.saturating_add(1);
                    if entry.dwell_streak >= min_dwell {
                        entry.stability = LinkStabilityState::Degraded;
                        entry.dwell_streak = 0;
                    }
                } else {
                    entry.dwell_streak = 0;
                }
            }
            LinkStabilityState::Degraded => {
                if window_avg_score >= self.hysteresis.exit_degraded_threshold {
                    entry.dwell_streak = entry.dwell_streak.saturating_add(1);
                    if entry.dwell_streak >= min_dwell {
                        entry.stability = LinkStabilityState::Healthy;
                        entry.dwell_streak = 0;
                    }
                } else {
                    entry.dwell_streak = 0;
                }
            }
        }

        let relay_penalty_ms =
            f64::from(relayed_hops) * self.hysteresis.relayed_hop_penalty_ms.max(0.0);
        let penalty_ms = link_penalty_ms(entry.ewma_loss_rate, retransmit_rate, sample.current_mtu)
            + relay_penalty_ms;
        let snap = LinkHealthSnapshot {
            ewma_rtt_ms: entry.ewma_rtt_ms,
            ewma_jitter_ms: entry.ewma_jitter_ms,
            ewma_loss_rate: entry.ewma_loss_rate,
            window_avg_score,
            health_score: window_avg_score,
            penalty_ms,
            stability: entry.stability,
        };
        entry.last = snap;
        snap
    }

    pub fn score(&self, peer_id: &str) -> Option<f64> {
        self.peers.get(peer_id).map(|s| s.last.health_score)
    }

    pub fn snapshot(&self, peer_id: &str) -> Option<LinkHealthSnapshot> {
        self.peers.get(peer_id).map(|s| s.last)
    }
}
