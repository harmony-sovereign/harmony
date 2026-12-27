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

/// Smoothed link quality snapshot for a peer.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LinkHealthSnapshot {
    pub ewma_rtt_ms: f64,
    pub ewma_jitter_ms: f64,
    pub ewma_loss_rate: f32,
    pub window_avg_score: f64,
    pub health_score: f64,
    pub penalty_ms: f64,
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
    last: LinkHealthSnapshot,
}

/// Maintains EWMA + sliding-window health scores (`0.0..=1.0`) per peer.
#[derive(Debug, Clone)]
pub struct LinkQualityEstimator {
    window_len: usize,
    peers: HashMap<String, PeerLinkState>,
}

impl Default for LinkQualityEstimator {
    fn default() -> Self {
        Self::new(8)
    }
}

impl LinkQualityEstimator {
    pub fn new(window_len: usize) -> Self {
        Self {
            window_len: window_len.max(1),
            peers: HashMap::new(),
        }
    }

    pub fn observe(&mut self, peer_id: &str, sample: LinkHealthSample) -> LinkHealthSnapshot {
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

        let instant_score = (1.0
            - (f64::from(loss_rate) * 3.0 + f64::from(retransmit_rate) * 1.5)
            - (jitter_ms / 150.0)
            - (rtt_ms / 500.0))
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

        let penalty_ms = link_penalty_ms(entry.ewma_loss_rate, retransmit_rate, sample.current_mtu);
        let snap = LinkHealthSnapshot {
            ewma_rtt_ms: entry.ewma_rtt_ms,
            ewma_jitter_ms: entry.ewma_jitter_ms,
            ewma_loss_rate: entry.ewma_loss_rate,
            window_avg_score,
            health_score: window_avg_score,
            penalty_ms,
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
