//! Pure EMA performance feedback tracker with outlier clamping and NaN/zero/inf guards.

use protocol::PeerId;
use std::collections::BTreeMap;

/// Configuration for [`PerformanceTracker`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FeedbackConfig {
    pub ema_alpha: f64,
    pub min_ratio: f64,
    pub max_ratio: f64,
}

impl Default for FeedbackConfig {
    fn default() -> Self {
        Self {
            ema_alpha: 0.3,
            min_ratio: 0.25,
            max_ratio: 4.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct PeerPerfSample {
    ema_tok_s: f64,
    last_updated_ms: u64,
    sample_count: u64,
}

/// Deterministic, clock-free EMA throughput tracker keyed by [`PeerId`].
#[derive(Debug, Clone, Default)]
pub struct PerformanceTracker {
    config: FeedbackConfig,
    peers: BTreeMap<PeerId, PeerPerfSample>,
}

impl PerformanceTracker {
    pub fn new(config: FeedbackConfig) -> Self {
        let alpha = if config.ema_alpha.is_finite() && config.ema_alpha > 0.0 {
            config.ema_alpha.clamp(0.01, 1.0)
        } else {
            0.3
        };
        let min_ratio = if config.min_ratio.is_finite() && config.min_ratio > 0.0 {
            config.min_ratio.min(1.0)
        } else {
            0.25
        };
        let max_ratio = if config.max_ratio.is_finite() && config.max_ratio >= 1.0 {
            config.max_ratio
        } else {
            4.0
        };
        Self {
            config: FeedbackConfig {
                ema_alpha: alpha,
                min_ratio,
                max_ratio,
            },
            peers: BTreeMap::new(),
        }
    }

    /// Record an observed throughput sample (`tok/s`) at `now_ms`.
    /// Returns `false` if `observed_tok_s` is NaN, infinite, or `<= 0.0`.
    pub fn record_sample(&mut self, peer_id: &PeerId, observed_tok_s: f64, now_ms: u64) -> bool {
        if !observed_tok_s.is_finite() || observed_tok_s <= 0.0 {
            return false;
        }
        match self.peers.get_mut(peer_id) {
            Some(entry) => {
                let low = entry.ema_tok_s * self.config.min_ratio;
                let high = entry.ema_tok_s * self.config.max_ratio;
                let clamped = observed_tok_s.clamp(low, high);
                let next_ema = self.config.ema_alpha * clamped
                    + (1.0 - self.config.ema_alpha) * entry.ema_tok_s;
                if next_ema.is_finite() && next_ema > 0.0 {
                    entry.ema_tok_s = next_ema;
                    entry.last_updated_ms = now_ms;
                    entry.sample_count = entry.sample_count.saturating_add(1);
                    true
                } else {
                    false
                }
            }
            None => {
                self.peers.insert(
                    peer_id.clone(),
                    PeerPerfSample {
                        ema_tok_s: observed_tok_s,
                        last_updated_ms: now_ms,
                        sample_count: 1,
                    },
                );
                true
            }
        }
    }

    pub fn effective_tok_s(&self, peer_id: &PeerId) -> Option<f64> {
        self.peers.get(peer_id).map(|s| s.ema_tok_s)
    }

    pub fn last_updated_ms(&self, peer_id: &PeerId) -> Option<u64> {
        self.peers.get(peer_id).map(|s| s.last_updated_ms)
    }

    pub fn sample_count(&self, peer_id: &PeerId) -> u64 {
        self.peers.get(peer_id).map(|s| s.sample_count).unwrap_or(0)
    }

    pub fn remove_peer(&mut self, peer_id: &PeerId) {
        self.peers.remove(peer_id);
    }
}
