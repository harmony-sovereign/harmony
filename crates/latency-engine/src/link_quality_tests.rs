//! Unit tests for [`super::link_quality`].

use super::{link_penalty_ms, LinkHealthSample, LinkQualityEstimator};

#[test]
fn link_quality_estimator_tracks_ewma_and_sliding_window_score() {
    let mut est = LinkQualityEstimator::new(4);

    // Clean LAN sample -> high score (~1.0), near-zero penalty
    let clean = est.observe(
        "peer-lan",
        LinkHealthSample {
            rtt_ms: 2.0,
            jitter_ms: 0.2,
            loss_rate: 0.0,
            retransmit_rate: 0.0,
            current_mtu: 1452,
            estimated_bw_mbps: 1000.0,
        },
    );
    assert!(clean.health_score > 0.95);
    assert!(clean.penalty_ms < 1.0);

    // Lossy Wi-Fi sample -> lower score, higher penalty
    let lossy = est.observe(
        "peer-wifi",
        LinkHealthSample {
            rtt_ms: 35.0,
            jitter_ms: 15.0,
            loss_rate: 0.12,
            retransmit_rate: 0.10,
            current_mtu: 1280,
            estimated_bw_mbps: 24.0,
        },
    );
    assert!(lossy.health_score < clean.health_score);
    assert!(lossy.penalty_ms > 25.0);
    assert_eq!(est.score("peer-wifi"), Some(lossy.health_score));
    assert!(est.snapshot("peer-wifi").is_some());
    assert!(est.score("missing").is_none());
}

#[test]
fn link_quality_estimator_sanitizes_non_finite_inputs() {
    let mut est = LinkQualityEstimator::new(0); // clamps window to >= 1
    let snap = est.observe(
        "peer-nan",
        LinkHealthSample {
            rtt_ms: f64::NAN,
            jitter_ms: f64::INFINITY,
            loss_rate: f32::NAN,
            retransmit_rate: -0.5,
            current_mtu: 0,
            estimated_bw_mbps: f64::NEG_INFINITY,
        },
    );
    assert!(snap.health_score.is_finite());
    assert!(snap.penalty_ms.is_finite());
    assert!((0.0..=1.0).contains(&snap.health_score));
    assert_eq!(link_penalty_ms(f32::NAN, -1.0, 0), 0.0);
}

#[test]
fn link_quality_estimator_updates_ewma_and_evicts_sliding_window() {
    let mut est = LinkQualityEstimator::default();
    for i in 0..10 {
        let snap = est.observe(
            "peer-w",
            LinkHealthSample {
                rtt_ms: 10.0 + f64::from(i),
                jitter_ms: 1.0,
                loss_rate: 0.01,
                retransmit_rate: 0.02,
                current_mtu: 1452,
                estimated_bw_mbps: 500.0,
            },
        );
        assert!(snap.window_avg_score > 0.0);
    }
    let snap = est.snapshot("peer-w").expect("present");
    assert!(snap.ewma_rtt_ms > 10.0);
    assert!(snap.ewma_jitter_ms > 0.0);
    assert!(snap.penalty_ms > 0.0);
    assert_eq!(link_penalty_ms(0.0, 0.0, 1452), 0.0);
}
