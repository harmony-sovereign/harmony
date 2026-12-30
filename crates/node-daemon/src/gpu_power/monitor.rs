//! Debounced GPU P-state downclock and thermal throttle monitor.

use super::{
    CachedGpuTelemetrySnapshot, GpuPowerSnapshot, GpuTelemetryProvider, KeepaliveController,
    KeepalivePulse,
};
use std::sync::Arc;

/// Debounced classification of GPU clock/power health.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PowerStateClassification {
    #[default]
    Unknown,
    Normal,
    IdleDownclock,
    ThermalThrottle,
}

/// Configuration for `PowerStateMonitor` debounce, thresholds, and alert rate limiting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PowerMonitorConfig {
    pub debounce_samples: usize,
    pub alert_cooldown_secs: u64,
    pub thermal_temp_c: u32,
    pub idle_pstate_threshold: u8,
    pub clock_drop_ratio: f32,
}

impl Default for PowerMonitorConfig {
    fn default() -> Self {
        Self {
            debounce_samples: 3,
            alert_cooldown_secs: 60,
            thermal_temp_c: 83,
            idle_pstate_threshold: 5,
            clock_drop_ratio: 0.65,
        }
    }
}

/// Outcome returned by `PowerStateMonitor::observe`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PowerMonitorDecision {
    pub classification: PowerStateClassification,
    pub changed: bool,
    pub should_emit_alert: bool,
    pub keepalive_recommended: bool,
    pub reason: String,
}

/// Stateful, debounced, rate-limited GPU power-state monitor.
#[derive(Debug, Clone)]
pub struct PowerStateMonitor {
    config: PowerMonitorConfig,
    confirmed: PowerStateClassification,
    pending: Option<(PowerStateClassification, usize)>,
    peak_sm_clock_mhz: u32,
    peak_mem_clock_mhz: u32,
    last_alert_secs: Option<u64>,
}

impl PowerStateMonitor {
    /// Create a new monitor with the given configuration.
    pub fn new(config: PowerMonitorConfig) -> Self {
        Self {
            config: PowerMonitorConfig {
                debounce_samples: config.debounce_samples.max(1),
                ..config
            },
            confirmed: PowerStateClassification::Unknown,
            pending: None,
            peak_sm_clock_mhz: 0,
            peak_mem_clock_mhz: 0,
            last_alert_secs: None,
        }
    }

    fn classify_raw(&mut self, sample: GpuPowerSnapshot) -> (PowerStateClassification, String) {
        let is_hot = sample
            .temp_c
            .is_some_and(|t| t >= self.config.thermal_temp_c);
        if sample.hw_thermal_slowdown || is_hot {
            let reason = format!(
                "thermal throttle detected (temp_c={:?}, hw_thermal_slowdown={}, pstate={}, sm={}MHz, mem={}MHz)",
                sample.temp_c,
                sample.hw_thermal_slowdown,
                sample.p_state_tag(),
                sample.sm_clock_mhz,
                sample.mem_clock_mhz,
            );
            return (PowerStateClassification::ThermalThrottle, reason);
        }

        if sample.sm_clock_mhz > self.peak_sm_clock_mhz {
            self.peak_sm_clock_mhz = sample.sm_clock_mhz;
        }
        if sample.mem_clock_mhz > self.peak_mem_clock_mhz {
            self.peak_mem_clock_mhz = sample.mem_clock_mhz;
        }

        let pstate_downclocked = sample
            .p_state
            .is_some_and(|p| p >= self.config.idle_pstate_threshold);
        let sm_ratio_dropped = self.peak_sm_clock_mhz > 0
            && (sample.sm_clock_mhz as f32)
                < (self.peak_sm_clock_mhz as f32) * self.config.clock_drop_ratio;
        let mem_ratio_dropped = self.peak_mem_clock_mhz > 0
            && (sample.mem_clock_mhz as f32)
                < (self.peak_mem_clock_mhz as f32) * self.config.clock_drop_ratio;

        if pstate_downclocked || (sm_ratio_dropped && mem_ratio_dropped) {
            let reason = format!(
                "idle/queue-starvation downclock at cool temp (pstate={}, sm={}/{}MHz, mem={}/{}MHz, temp_c={:?})",
                sample.p_state_tag(),
                sample.sm_clock_mhz,
                self.peak_sm_clock_mhz,
                sample.mem_clock_mhz,
                self.peak_mem_clock_mhz,
                sample.temp_c,
            );
            (PowerStateClassification::IdleDownclock, reason)
        } else {
            let reason = format!(
                "healthy GPU clocks (pstate={}, sm={}MHz, mem={}MHz)",
                sample.p_state_tag(),
                sample.sm_clock_mhz,
                sample.mem_clock_mhz,
            );
            (PowerStateClassification::Normal, reason)
        }
    }
    /// Observe one telemetry sample at `now_secs` and return the debounced decision.
    pub fn observe(
        &mut self,
        sample: Option<GpuPowerSnapshot>,
        now_secs: u64,
    ) -> PowerMonitorDecision {
        let Some(sample) = sample else {
            self.pending = None;
            let changed = self.confirmed != PowerStateClassification::Unknown;
            self.confirmed = PowerStateClassification::Unknown;
            return PowerMonitorDecision {
                classification: PowerStateClassification::Unknown,
                changed,
                should_emit_alert: false,
                keepalive_recommended: false,
                reason: "telemetry unavailable".to_string(),
            };
        };

        let (raw, reason) = self.classify_raw(sample);
        if raw == self.confirmed {
            self.pending = None;
            return PowerMonitorDecision {
                classification: self.confirmed,
                changed: false,
                should_emit_alert: false,
                keepalive_recommended: self.confirmed == PowerStateClassification::IdleDownclock,
                reason,
            };
        }

        let count = match self.pending {
            Some((prev_raw, prev_count)) if prev_raw == raw => prev_count + 1,
            _ => 1,
        };
        if count < self.config.debounce_samples {
            self.pending = Some((raw, count));
            return PowerMonitorDecision {
                classification: self.confirmed,
                changed: false,
                should_emit_alert: false,
                keepalive_recommended: self.confirmed == PowerStateClassification::IdleDownclock,
                reason,
            };
        }

        self.pending = None;
        self.confirmed = raw;

        let is_alert_state = matches!(
            raw,
            PowerStateClassification::IdleDownclock | PowerStateClassification::ThermalThrottle
        );
        let cooldown_elapsed = self
            .last_alert_secs
            .is_none_or(|last| now_secs.saturating_sub(last) >= self.config.alert_cooldown_secs);
        let should_emit_alert = is_alert_state && cooldown_elapsed;
        if should_emit_alert {
            self.last_alert_secs = Some(now_secs);
            if raw == PowerStateClassification::IdleDownclock {
                tracing::warn!(
                    classification = "IdleDownclock",
                    p_state = %sample.p_state_tag(),
                    sm_clock_mhz = sample.sm_clock_mhz,
                    mem_clock_mhz = sample.mem_clock_mhz,
                    temp_c = ?sample.temp_c,
                    "GPU idle downclock detected; set NVIDIA Control Panel 'Power management mode' to 'Prefer maximum performance' or enable VRAM-first MoE promotion"
                );
            } else {
                tracing::warn!(
                    classification = "ThermalThrottle",
                    p_state = %sample.p_state_tag(),
                    sm_clock_mhz = sample.sm_clock_mhz,
                    mem_clock_mhz = sample.mem_clock_mhz,
                    temp_c = ?sample.temp_c,
                    hw_thermal_slowdown = sample.hw_thermal_slowdown,
                    "GPU thermal throttling detected; keepalive pulses disabled"
                );
            }
        }

        PowerMonitorDecision {
            classification: self.confirmed,
            changed: true,
            should_emit_alert,
            keepalive_recommended: self.confirmed == PowerStateClassification::IdleDownclock,
            reason,
        }
    }

    /// Current debounced classification.
    pub fn classification(&self) -> PowerStateClassification {
        self.confirmed
    }
}

/// Background-pollable coordinator combining telemetry provider, atomic snapshot cache,
/// `PowerStateMonitor`, and `KeepaliveController`.
pub struct GpuPowerPoller {
    provider: Arc<dyn GpuTelemetryProvider>,
    pci_bus_id: Option<String>,
    pci_ordinal: usize,
    snapshot_cache: Arc<CachedGpuTelemetrySnapshot>,
    monitor: PowerStateMonitor,
    keepalive: KeepaliveController,
    pulse_sink: Arc<dyn KeepalivePulse>,
}

impl GpuPowerPoller {
    /// Construct a new poller for a single target GPU.
    pub fn new(
        provider: Arc<dyn GpuTelemetryProvider>,
        pci_bus_id: Option<String>,
        pci_ordinal: usize,
        snapshot_cache: Arc<CachedGpuTelemetrySnapshot>,
        monitor: PowerStateMonitor,
        keepalive: KeepaliveController,
        pulse_sink: Arc<dyn KeepalivePulse>,
    ) -> Self {
        Self {
            provider,
            pci_bus_id,
            pci_ordinal,
            snapshot_cache,
            monitor,
            keepalive,
            pulse_sink,
        }
    }

    /// Execute one poll cycle off the decode hot path.
    pub fn poll_once(
        &mut self,
        now_secs: u64,
        idle_gap_ms: u64,
        now_ms: u64,
    ) -> PowerMonitorDecision {
        let sample = self
            .provider
            .sample_gpu(self.pci_bus_id.as_deref(), self.pci_ordinal);
        self.snapshot_cache.store(sample);
        let decision = self.monitor.observe(sample, now_secs);
        let _ = self.keepalive.maybe_pulse(
            decision.classification,
            idle_gap_ms,
            now_ms,
            self.pulse_sink.as_ref(),
        );
        decision
    }

    /// Read-only access to the shared snapshot cache.
    pub fn snapshot_cache(&self) -> &Arc<CachedGpuTelemetrySnapshot> {
        &self.snapshot_cache
    }

    /// Read-only access to the keepalive controller.
    pub fn keepalive(&self) -> &KeepaliveController {
        &self.keepalive
    }
}

#[cfg(test)]
#[path = "monitor_tests.rs"]
mod tests;
