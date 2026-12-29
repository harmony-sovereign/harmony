use super::feedback::{FeedbackConfig, PerformanceTracker};

#[test]
fn feedback_tracker_ema_clamping_and_nan_guards() {
    let mut tracker = PerformanceTracker::new(FeedbackConfig::default());
    let peer = "peer-1".to_string();

    assert!(!tracker.record_sample(&peer, f64::NAN, 100));
    assert!(!tracker.record_sample(&peer, f64::INFINITY, 100));
    assert!(!tracker.record_sample(&peer, 0.0, 100));
    assert!(!tracker.record_sample(&peer, -5.0, 100));
    assert_eq!(tracker.effective_tok_s(&peer), None);
    assert_eq!(tracker.sample_count(&peer), 0);

    assert!(tracker.record_sample(&peer, 20.0, 1000));
    assert_eq!(tracker.effective_tok_s(&peer), Some(20.0));
    assert_eq!(tracker.last_updated_ms(&peer), Some(1000));
    assert_eq!(tracker.sample_count(&peer), 1);

    // Outlier 1000.0 is clamped to 4.0 * 20.0 = 80.0; EMA = 0.3 * 80 + 0.7 * 20 = 38.0
    assert!(tracker.record_sample(&peer, 1000.0, 2000));
    let ema = tracker.effective_tok_s(&peer).unwrap();
    assert!((ema - 38.0).abs() < 1e-6);

    // Outlier 0.01 is clamped to 0.25 * 38.0 = 9.5; EMA = 0.3 * 9.5 + 0.7 * 38.0 = 29.45
    assert!(tracker.record_sample(&peer, 0.01, 3000));
    let ema2 = tracker.effective_tok_s(&peer).unwrap();
    assert!((ema2 - 29.45).abs() < 1e-6);

    tracker.remove_peer(&peer);
    assert_eq!(tracker.effective_tok_s(&peer), None);
}

#[test]
fn feedback_config_sanitizes_invalid_params() {
    let tracker = PerformanceTracker::new(FeedbackConfig {
        ema_alpha: f64::NAN,
        min_ratio: -1.0,
        max_ratio: 0.5,
    });
    let mut t = tracker;
    let p = "p".to_string();
    assert!(t.record_sample(&p, 10.0, 1));
    assert!(t.record_sample(&p, 20.0, 2));
    assert!(t.effective_tok_s(&p).unwrap() > 10.0);
}
