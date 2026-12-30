use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingPulse {
    calls: AtomicUsize,
    succeed: bool,
}

impl CountingPulse {
    fn new(succeed: bool) -> Self {
        Self {
            calls: AtomicUsize::new(0),
            succeed,
        }
    }
}

impl KeepalivePulse for CountingPulse {
    fn pulse(&self) -> bool {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.succeed
    }
}

#[test]
fn parse_nvidia_smi_power_csv_handles_valid_na_and_malformed_lines() {
    let valid = "P2, 1582, 3802, 74.50, 56, Not Active\n";
    let snap = parse_nvidia_smi_power_csv(valid).expect("valid csv");
    assert_eq!(snap.p_state, Some(2));
    assert_eq!(snap.p_state_tag(), "P2");
    assert_eq!(snap.sm_clock_mhz, 1582);
    assert_eq!(snap.mem_clock_mhz, 3802);
    assert_eq!(snap.power_w, Some(74.5));
    assert_eq!(snap.temp_c, Some(56));
    assert!(!snap.hw_thermal_slowdown);

    let active_thermal = "P8, 405, 405, [N/A], 85, Active";
    let snap2 = parse_nvidia_smi_power_csv(active_thermal).expect("thermal csv");
    assert_eq!(snap2.p_state, Some(8));
    assert_eq!(snap2.power_w, None);
    assert_eq!(snap2.temp_c, Some(85));
    assert!(snap2.hw_thermal_slowdown);

    let unknown_pstate = "[N/A], 1200, 3000, 50.0, [N/A], Not Active";
    let snap3 = parse_nvidia_smi_power_csv(unknown_pstate).expect("unknown pstate");
    assert_eq!(snap3.p_state, None);
    assert_eq!(snap3.p_state_tag(), "unknown");
    assert_eq!(snap3.temp_c, None);

    assert!(parse_nvidia_smi_power_csv("").is_none());
    assert!(parse_nvidia_smi_power_csv("P0, 1800").is_none());
    assert!(parse_nvidia_smi_power_csv("P0, bad, 3000, 50, 40, Not Active").is_none());
}

#[test]
fn cached_snapshot_and_noop_provider_behave_deterministically() {
    let noop = NoopGpuTelemetryProvider;
    assert!(noop.sample_gpu(Some("0000:01:00.0"), 0).is_none());

    let noop_pulse = NoopKeepalivePulse;
    assert!(!noop_pulse.pulse());

    let cache = CachedGpuTelemetrySnapshot::new();
    assert_eq!(cache.load(), None);
    assert_eq!(cache.sample_seq(), 0);

    let sample = GpuPowerSnapshot {
        sm_clock_mhz: 1582,
        mem_clock_mhz: 3802,
        p_state: Some(2),
        power_w: Some(68.0),
        temp_c: Some(54),
        hw_thermal_slowdown: false,
    };
    cache.store(Some(sample));
    assert_eq!(cache.load(), Some(sample));
    assert_eq!(cache.sample_seq(), 1);
}

#[test]
fn keepalive_mode_and_controller_respect_thermal_safety_and_idle_gaps() {
    assert_eq!(GpuKeepaliveMode::default(), GpuKeepaliveMode::Off);
    assert_eq!("off".parse::<GpuKeepaliveMode>(), Ok(GpuKeepaliveMode::Off));
    assert_eq!(
        "AUTO".parse::<GpuKeepaliveMode>(),
        Ok(GpuKeepaliveMode::Auto)
    );
    assert_eq!("On".parse::<GpuKeepaliveMode>(), Ok(GpuKeepaliveMode::On));
    assert!("invalid".parse::<GpuKeepaliveMode>().is_err());
    assert_eq!(GpuKeepaliveMode::Auto.to_string(), "auto");
    assert_eq!(GpuKeepaliveMode::Off.to_string(), "off");
    assert_eq!(GpuKeepaliveMode::On.to_string(), "on");

    let pulse = CountingPulse::new(true);

    // Off never fires.
    let mut off_ctrl = KeepaliveController::new(GpuKeepaliveMode::Off, 25);
    assert!(!off_ctrl.maybe_pulse(PowerStateClassification::IdleDownclock, 100, 100, &pulse));
    assert_eq!(off_ctrl.pulse_count(), 0);

    // Auto fires only during IdleDownclock when idle >= min_idle_gap_ms, and NEVER during ThermalThrottle.
    let mut auto_ctrl = KeepaliveController::new(GpuKeepaliveMode::Auto, 25);
    assert!(!auto_ctrl.maybe_pulse(PowerStateClassification::Normal, 100, 100, &pulse));
    assert!(!auto_ctrl.maybe_pulse(PowerStateClassification::IdleDownclock, 10, 110, &pulse));
    assert!(auto_ctrl.maybe_pulse(PowerStateClassification::IdleDownclock, 30, 140, &pulse));
    // Rate-limited within 25 ms of last pulse.
    assert!(!auto_ctrl.maybe_pulse(PowerStateClassification::IdleDownclock, 30, 150, &pulse));
    // ThermalThrottle blocks even after cooldown.
    assert!(!auto_ctrl.maybe_pulse(PowerStateClassification::ThermalThrottle, 50, 200, &pulse));
    assert_eq!(auto_ctrl.pulse_count(), 1);

    // On fires in Normal or IdleDownclock, but NEVER during ThermalThrottle.
    let mut on_ctrl = KeepaliveController::new(GpuKeepaliveMode::On, 25);
    assert!(on_ctrl.maybe_pulse(PowerStateClassification::Normal, 25, 300, &pulse));
    assert!(!on_ctrl.maybe_pulse(PowerStateClassification::ThermalThrottle, 50, 400, &pulse));
    assert_eq!(on_ctrl.pulse_count(), 1);

    // Failed pulse does not increment pulse_count.
    let failing_pulse = CountingPulse::new(false);
    assert!(!on_ctrl.maybe_pulse(PowerStateClassification::Normal, 25, 500, &failing_pulse));
    assert_eq!(on_ctrl.pulse_count(), 1);
}
