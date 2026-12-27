//! Unit tests for [`super::stats`].

use super::{PathStatsInput, PathStatsTracker, PeerPathSnapshot};
use std::time::Duration;

#[test]
fn path_stats_tracker_computes_rtt_ewma_jitter_loss_and_bandwidth() {
    let mut tracker = PathStatsTracker::default();

    let s1 = tracker.record_sample(
        "peer-a",
        PathStatsInput {
            rtt: Duration::from_millis(10),
            lost_packets: 0,
            sent_packets: 100,
            congestion_events: 0,
            current_mtu: 1360,
            cwnd_bytes: 65_536,
        },
    );
    assert!((s1.rtt_ms - 10.0).abs() < 1e-6);
    assert!((s1.jitter_ms - 0.0).abs() < 1e-6);
    assert!((s1.loss_rate - 0.0).abs() < 1e-6);
    assert!((s1.retransmit_rate - 0.0).abs() < 1e-6);
    assert_eq!(s1.current_mtu, 1360);
    assert_eq!(s1.lost_packets, 0);
    assert_eq!(s1.sent_packets, 100);
    // 65_536 bytes / 10ms = 52.4288 Mbps
    assert!((s1.estimated_bw_mbps - 52.4288).abs() < 1e-3);

    // Second sample: 50 new packets, 5 lost -> 10% delta loss, RTT jumps to 20ms
    let s2 = tracker.record_sample(
        "peer-a",
        PathStatsInput {
            rtt: Duration::from_millis(20),
            lost_packets: 5,
            sent_packets: 150,
            congestion_events: 1,
            current_mtu: 1280,
            cwnd_bytes: 65_536,
        },
    );
    // EWMA RTT: 0.8 * 10 + 0.2 * 20 = 12.0 ms
    assert!((s2.rtt_ms - 12.0).abs() < 1e-6);
    // Jitter: 0.75 * 0 + 0.25 * |20 - 10| = 2.5 ms
    assert!((s2.jitter_ms - 2.5).abs() < 1e-6);
    // EWMA loss rate: 0.5 * 0.0 + 0.5 * (5 / 50) = 0.05; cumulative retransmit rate: 5 / 150
    assert!((s2.loss_rate - 0.05).abs() < 1e-4);
    assert!((s2.retransmit_rate - (5.0 / 150.0)).abs() < 1e-4);
    assert_eq!(s2.congestion_events, 1);
    assert_eq!(s2.current_mtu, 1280);
    assert_eq!(s2.lost_packets, 5);
    assert_eq!(s2.sent_packets, 150);
}

#[test]
fn path_stats_tracker_handles_counter_reset_zero_rtt_and_prune() {
    let mut tracker = PathStatsTracker::default();
    let _ = tracker.record_sample(
        "peer-b",
        PathStatsInput {
            rtt: Duration::from_millis(12),
            lost_packets: 10,
            sent_packets: 200,
            congestion_events: 2,
            current_mtu: 1452,
            cwnd_bytes: 120_000,
        },
    );

    // Simulated connection replacement where counters reset below previous values
    let reset = tracker.record_sample(
        "peer-b",
        PathStatsInput {
            rtt: Duration::ZERO,
            lost_packets: 1,
            sent_packets: 20,
            congestion_events: 0,
            current_mtu: 0,
            cwnd_bytes: 0,
        },
    );
    assert!(reset.loss_rate >= 0.0 && reset.loss_rate <= 1.0);
    assert!(reset.estimated_bw_mbps.is_finite());
    assert_eq!(reset.current_mtu, 1200); // clamped to RFC 9000 minimum when 0

    // No new packets sent: loss_rate decays smoothly
    let idle = tracker.record_sample(
        "peer-b",
        PathStatsInput {
            rtt: Duration::from_millis(10),
            lost_packets: 1,
            sent_packets: 20,
            congestion_events: 0,
            current_mtu: 1452,
            cwnd_bytes: 32_768,
        },
    );
    assert!(idle.loss_rate <= reset.loss_rate);

    tracker.retain_peers(&[]);
    assert!(tracker.snapshot("peer-b").is_none());
}

#[test]
fn peer_path_snapshot_default_is_zeroed() {
    let snap = PeerPathSnapshot::default();
    assert_eq!(snap.rtt_ms, 0.0);
    assert_eq!(snap.jitter_ms, 0.0);
    assert_eq!(snap.loss_rate, 0.0);
    assert_eq!(snap.retransmit_rate, 0.0);
    assert_eq!(snap.congestion_events, 0);
    assert_eq!(snap.current_mtu, 0);
    assert_eq!(snap.estimated_bw_mbps, 0.0);
}
