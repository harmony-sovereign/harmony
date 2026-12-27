//! Periodic QUIC path-telemetry sampling (`quinn::Connection::stats()`).

use protocol::PeerId;
use std::collections::HashMap;
use std::time::Duration;

#[cfg(test)]
#[path = "stats_tests.rs"]
mod tests;

/// Live QUIC path quality snapshot sampled from `quinn::Connection::stats()`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PeerPathSnapshot {
    pub rtt_ms: f64,
    pub jitter_ms: f64,
    pub loss_rate: f32,
    pub retransmit_rate: f32,
    pub congestion_events: u64,
    pub current_mtu: u16,
    pub estimated_bw_mbps: f64,
    pub lost_packets: u64,
    pub sent_packets: u64,
}

/// Raw inputs extracted from `quinn::ConnectionStats` for deterministic testing.
#[derive(Debug, Clone, Copy)]
pub struct PathStatsInput {
    pub rtt: Duration,
    pub lost_packets: u64,
    pub sent_packets: u64,
    pub congestion_events: u64,
    pub current_mtu: u16,
    pub cwnd_bytes: u64,
}

impl PathStatsInput {
    /// Extract path telemetry inputs from a live `quinn::ConnectionStats`.
    pub fn from_quinn(stats: &quinn::ConnectionStats) -> Self {
        Self {
            rtt: stats.path.rtt,
            lost_packets: stats.path.lost_packets,
            sent_packets: stats.path.sent_packets,
            congestion_events: stats.path.congestion_events,
            current_mtu: stats.path.current_mtu,
            cwnd_bytes: stats.path.cwnd,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PeerPathState {
    samples: u64,
    ewma_rtt_ms: f64,
    ewma_jitter_ms: f64,
    ewma_loss_rate: f32,
    prev_sent_packets: u64,
    prev_lost_packets: u64,
    snapshot: PeerPathSnapshot,
}

/// Per-peer EWMA + delta-window tracker for QUIC path statistics.
#[derive(Debug, Default)]
pub struct PathStatsTracker {
    peers: HashMap<PeerId, PeerPathState>,
}

impl PathStatsTracker {
    /// Record one path sample for `peer_id` and return the updated [`PeerPathSnapshot`].
    pub fn record_sample(&mut self, peer_id: &str, input: PathStatsInput) -> PeerPathSnapshot {
        let rtt_ms = (input.rtt.as_secs_f64() * 1000.0).max(0.0);
        let effective_rtt_ms = rtt_ms.max(0.25);
        let effective_mtu = input.current_mtu.max(super::MIN_QUIC_MTU_UPPER_BOUND);
        // BDP-derived instantaneous bandwidth estimate: (cwnd_bits / rtt_sec) / 1e6 = (cwnd_bytes * 8) / (rtt_ms * 1000)
        let bw_mbps = if input.cwnd_bytes > 0 {
            ((input.cwnd_bytes as f64) * 8.0) / (effective_rtt_ms * 1000.0)
        } else {
            0.0
        };
        let bw_mbps = if bw_mbps.is_finite() {
            bw_mbps.clamp(0.0, 100_000.0)
        } else {
            0.0
        };

        let entry = self
            .peers
            .entry(peer_id.to_string())
            .or_insert(PeerPathState {
                samples: 0,
                ewma_rtt_ms: rtt_ms,
                ewma_jitter_ms: 0.0,
                ewma_loss_rate: 0.0,
                prev_sent_packets: 0,
                prev_lost_packets: 0,
                snapshot: PeerPathSnapshot::default(),
            });

        let (delta_sent, delta_lost) = if entry.samples == 0
            || input.sent_packets < entry.prev_sent_packets
            || input.lost_packets < entry.prev_lost_packets
        {
            (input.sent_packets, input.lost_packets)
        } else {
            (
                input.sent_packets - entry.prev_sent_packets,
                input.lost_packets - entry.prev_lost_packets,
            )
        };

        let instant_loss = if delta_sent > 0 {
            ((delta_lost as f64) / (delta_sent as f64)).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };

        if entry.samples == 0 {
            entry.ewma_rtt_ms = rtt_ms;
            entry.ewma_jitter_ms = 0.0;
            entry.ewma_loss_rate = instant_loss;
        } else {
            let diff = (rtt_ms - entry.ewma_rtt_ms).abs();
            entry.ewma_jitter_ms = 0.75 * entry.ewma_jitter_ms + 0.25 * diff;
            entry.ewma_rtt_ms = 0.80 * entry.ewma_rtt_ms + 0.20 * rtt_ms;
            if delta_sent > 0 {
                entry.ewma_loss_rate = 0.5 * entry.ewma_loss_rate + 0.5 * instant_loss;
            } else {
                entry.ewma_loss_rate *= 0.9;
            }
        }

        let retransmit_rate = if input.sent_packets > 0 {
            ((input.lost_packets as f64) / (input.sent_packets as f64)).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };

        entry.samples = entry.samples.saturating_add(1);
        entry.prev_sent_packets = input.sent_packets;
        entry.prev_lost_packets = input.lost_packets;

        let snapshot = PeerPathSnapshot {
            rtt_ms: entry.ewma_rtt_ms,
            jitter_ms: entry.ewma_jitter_ms,
            loss_rate: entry.ewma_loss_rate.clamp(0.0, 1.0),
            retransmit_rate,
            congestion_events: input.congestion_events,
            current_mtu: effective_mtu,
            estimated_bw_mbps: bw_mbps,
            lost_packets: input.lost_packets,
            sent_packets: input.sent_packets,
        };
        entry.snapshot = snapshot;
        snapshot
    }

    /// Return the latest snapshot for `peer_id`, if any.
    pub fn snapshot(&self, peer_id: &str) -> Option<PeerPathSnapshot> {
        self.peers.get(peer_id).map(|s| s.snapshot)
    }

    /// Drop state for peers no longer present in `active_peers`.
    pub fn retain_peers(&mut self, active_peers: &[PeerId]) {
        self.peers.retain(|peer, _| active_peers.contains(peer));
    }
}
