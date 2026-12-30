use super::*;
use crate::gpu_power::{GpuKeepaliveMode, NoopGpuTelemetryProvider, NoopKeepalivePulse};
use std::collections::VecDeque;
use std::sync::Mutex;

fn snap(
    p_state: u8,
    sm_mhz: u32,
    mem_mhz: u32,
    temp_c: u32,
    thermal_flag: bool,
) -> GpuPowerSnapshot {
    GpuPowerSnapshot {
        sm_clock_mhz: sm_mhz,
        mem_clock_mhz: mem_mhz,
        p_state: Some(p_state),
        power_w: Some(45.0),
        temp_c: Some(temp_c),
        hw_thermal_slowdown: thermal_flag,
    }
}

struct SequenceProvider {
    samples: Mutex<VecDeque<Option<GpuPowerSnapshot>>>,
}

impl SequenceProvider {
    fn new(samples: Vec<Option<GpuPowerSnapshot>>) -> Self {
        Self {
            samples: Mutex::new(samples.into()),
        }
    }
}

impl GpuTelemetryProvider for SequenceProvider {
    fn sample_gpu(
        &self,
        _pci_bus_id: Option<&str>,
        _pci_ordinal: usize,
    ) -> Option<GpuPowerSnapshot> {
        self.samples.lock().ok()?.pop_front().flatten()
    }
}

#[test]
fn t1_p2_to_p5_cool_temp_classifies_as_idle_downclock_after_debounce() {
    let mut monitor = PowerStateMonitor::new(PowerMonitorConfig::default());

    for t in 1..=3 {
        let d = monitor.observe(Some(snap(2, 1582, 3802, 54, false)), t);
        if t < 3 {
            assert_eq!(d.classification, PowerStateClassification::Unknown);
        } else {
            assert_eq!(d.classification, PowerStateClassification::Normal);
            assert!(d.changed);
        }
    }

    let d1 = monitor.observe(Some(snap(5, 784, 810, 52, false)), 4);
    assert_eq!(d1.classification, PowerStateClassification::Normal);
    assert!(!d1.changed);

    let d2 = monitor.observe(Some(snap(5, 784, 810, 52, false)), 5);
    assert_eq!(d2.classification, PowerStateClassification::Normal);
    assert!(!d2.changed);

    let d3 = monitor.observe(Some(snap(5, 784, 810, 52, false)), 6);
    assert_eq!(d3.classification, PowerStateClassification::IdleDownclock);
    assert!(d3.changed);
    assert!(d3.should_emit_alert);
    assert!(d3.keepalive_recommended);
    assert_eq!(
        monitor.classification(),
        PowerStateClassification::IdleDownclock
    );
}

#[test]
fn high_temp_or_hw_slowdown_classifies_as_thermal_throttle_and_disables_keepalive() {
    let mut monitor = PowerStateMonitor::new(PowerMonitorConfig::default());

    for t in 1..=3 {
        monitor.observe(Some(snap(0, 1800, 4001, 65, false)), t);
    }

    for t in 4..=6 {
        let d = monitor.observe(Some(snap(5, 900, 2000, 85, false)), t);
        if t == 6 {
            assert_eq!(d.classification, PowerStateClassification::ThermalThrottle);
            assert!(d.changed);
            assert!(d.should_emit_alert);
            assert!(!d.keepalive_recommended);
        }
    }

    for t in 7..=9 {
        monitor.observe(Some(snap(0, 1800, 4001, 70, false)), t);
    }
    assert_eq!(monitor.classification(), PowerStateClassification::Normal);

    for t in 70..=72 {
        let d = monitor.observe(Some(snap(2, 1200, 3802, 76, true)), t);
        if t == 72 {
            assert_eq!(d.classification, PowerStateClassification::ThermalThrottle);
            assert!(!d.keepalive_recommended);
        }
    }
}

#[test]
fn rate_limiter_suppresses_alert_storms_during_p0_p8_oscillation() {
    let mut monitor = PowerStateMonitor::new(PowerMonitorConfig {
        debounce_samples: 2,
        alert_cooldown_secs: 60,
        ..Default::default()
    });

    monitor.observe(Some(snap(0, 1800, 4001, 50, false)), 1);
    monitor.observe(Some(snap(0, 1800, 4001, 50, false)), 2);
    assert_eq!(monitor.classification(), PowerStateClassification::Normal);

    for t in 3..=10 {
        let s = if t % 2 == 1 {
            snap(8, 405, 405, 50, false)
        } else {
            snap(0, 1800, 4001, 50, false)
        };
        let d = monitor.observe(Some(s), t);
        assert_eq!(d.classification, PowerStateClassification::Normal);
        assert!(!d.should_emit_alert);
    }

    monitor.observe(Some(snap(8, 405, 405, 50, false)), 11);
    let first_alert = monitor.observe(Some(snap(8, 405, 405, 50, false)), 12);
    assert_eq!(
        first_alert.classification,
        PowerStateClassification::IdleDownclock
    );
    assert!(first_alert.should_emit_alert);

    monitor.observe(Some(snap(0, 1800, 4001, 50, false)), 13);
    monitor.observe(Some(snap(0, 1800, 4001, 50, false)), 14);
    monitor.observe(Some(snap(8, 405, 405, 50, false)), 15);
    let suppressed = monitor.observe(Some(snap(8, 405, 405, 50, false)), 16);
    assert_eq!(
        suppressed.classification,
        PowerStateClassification::IdleDownclock
    );
    assert!(suppressed.changed);
    assert!(!suppressed.should_emit_alert);

    monitor.observe(Some(snap(0, 1800, 4001, 50, false)), 73);
    monitor.observe(Some(snap(0, 1800, 4001, 50, false)), 74);
    monitor.observe(Some(snap(8, 405, 405, 50, false)), 75);
    let allowed = monitor.observe(Some(snap(8, 405, 405, 50, false)), 76);
    assert!(allowed.should_emit_alert);
}

#[test]
fn missing_provider_or_none_samples_degrade_cleanly_to_unknown() {
    let cache = Arc::new(CachedGpuTelemetrySnapshot::new());
    let mut poller = GpuPowerPoller::new(
        Arc::new(NoopGpuTelemetryProvider),
        None,
        0,
        Arc::clone(&cache),
        PowerStateMonitor::new(PowerMonitorConfig::default()),
        KeepaliveController::new(GpuKeepaliveMode::Auto, 25),
        Arc::new(NoopKeepalivePulse),
    );

    let d = poller.poll_once(1, 50, 1000);
    assert_eq!(d.classification, PowerStateClassification::Unknown);
    assert!(!d.should_emit_alert);
    assert!(!d.keepalive_recommended);
    assert_eq!(poller.snapshot_cache().load(), None);
    assert_eq!(poller.keepalive().pulse_count(), 0);
}

#[test]
fn poller_updates_snapshot_cache_and_triggers_keepalive_on_idle_downclock() {
    let provider = Arc::new(SequenceProvider::new(vec![
        Some(snap(2, 1582, 3802, 52, false)),
        Some(snap(5, 784, 810, 52, false)),
        Some(snap(5, 784, 810, 52, false)),
        None,
    ]));
    let cache = Arc::new(CachedGpuTelemetrySnapshot::new());
    let mut poller = GpuPowerPoller::new(
        provider,
        Some("0000:01:00.0".to_string()),
        0,
        Arc::clone(&cache),
        PowerStateMonitor::new(PowerMonitorConfig {
            debounce_samples: 1,
            ..Default::default()
        }),
        KeepaliveController::new(GpuKeepaliveMode::Auto, 25),
        Arc::new(NoopKeepalivePulse),
    );

    let d1 = poller.poll_once(1, 30, 100);
    assert_eq!(d1.classification, PowerStateClassification::Normal);
    assert_eq!(cache.load().map(|s| s.sm_clock_mhz), Some(1582));

    let d2 = poller.poll_once(2, 30, 200);
    assert_eq!(d2.classification, PowerStateClassification::IdleDownclock);
    assert_eq!(cache.load().map(|s| s.sm_clock_mhz), Some(784));

    let d3 = poller.poll_once(3, 30, 300);
    assert_eq!(d3.classification, PowerStateClassification::IdleDownclock);
    let d4 = poller.poll_once(4, 30, 400);
    assert_eq!(d4.classification, PowerStateClassification::Unknown);
    assert_eq!(cache.load(), None);
}

#[test]
fn alerts_emit_structured_warn_events_when_tracing_subscriber_active() {
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::WARN)
        .with_test_writer()
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        let mut monitor = PowerStateMonitor::new(PowerMonitorConfig {
            debounce_samples: 1,
            alert_cooldown_secs: 0,
            ..Default::default()
        });
        let d_idle = monitor.observe(Some(snap(5, 784, 810, 52, false)), 1);
        assert_eq!(
            d_idle.classification,
            PowerStateClassification::IdleDownclock
        );
        assert!(d_idle.should_emit_alert);

        let d_therm = monitor.observe(Some(snap(5, 784, 810, 86, true)), 2);
        assert_eq!(
            d_therm.classification,
            PowerStateClassification::ThermalThrottle
        );
        assert!(d_therm.should_emit_alert);
    });
}
