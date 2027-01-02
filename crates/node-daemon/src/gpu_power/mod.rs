//! GPU power-state telemetry, downclock/thermal monitoring, and opt-in
//! unprivileged keepalive scheduling.

pub mod monitor;
pub mod nvml_shim;

use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;

pub use monitor::{
    GpuPowerPoller, PowerMonitorConfig, PowerMonitorDecision, PowerStateClassification,
    PowerStateMonitor,
};
pub use nvml_shim::{default_gpu_telemetry_provider, NvidiaSmiTelemetryProvider};

/// Point-in-time GPU clock, P-state, power, and temperature sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuPowerSnapshot {
    pub sm_clock_mhz: u32,
    pub mem_clock_mhz: u32,
    pub p_state: Option<u8>,
    pub power_w: Option<f32>,
    pub temp_c: Option<u32>,
    pub hw_thermal_slowdown: bool,
}

impl GpuPowerSnapshot {
    /// Human-readable P-state tag (e.g. `"P0"`, `"P2"`, `"P8"`, or `"unknown"`).
    pub fn p_state_tag(&self) -> String {
        match self.p_state {
            Some(p) => format!("P{p}"),
            None => "unknown".to_string(),
        }
    }
}

/// Hardware-agnostic GPU power/clock telemetry provider.
pub trait GpuTelemetryProvider: Send + Sync {
    /// Sample current power/clock state for the target GPU, or `None` if unavailable.
    fn sample_gpu(&self, pci_bus_id: Option<&str>, pci_ordinal: usize) -> Option<GpuPowerSnapshot>;
}

/// Fallback provider for CPU-only hosts or environments without NVML/`nvidia-smi`.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopGpuTelemetryProvider;

impl GpuTelemetryProvider for NoopGpuTelemetryProvider {
    fn sample_gpu(
        &self,
        _pci_bus_id: Option<&str>,
        _pci_ordinal: usize,
    ) -> Option<GpuPowerSnapshot> {
        None
    }
}

/// Thread-safe cached telemetry snapshot read in O(1) off the decode hot path.
#[derive(Debug, Default)]
pub struct CachedGpuTelemetrySnapshot {
    latest: RwLock<Option<GpuPowerSnapshot>>,
    sample_seq: AtomicU64,
}

impl CachedGpuTelemetrySnapshot {
    /// Create an empty snapshot cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Store a newly polled snapshot (called by the background poller).
    pub fn store(&self, snapshot: Option<GpuPowerSnapshot>) {
        if let Ok(mut guard) = self.latest.write() {
            *guard = snapshot;
        }
        self.sample_seq.fetch_add(1, Ordering::Release);
    }

    /// Load the most recent cached snapshot without performing any I/O or FFI.
    pub fn load(&self) -> Option<GpuPowerSnapshot> {
        self.latest.read().ok().and_then(|g| *g)
    }

    /// Monotonic counter incremented on every `store`.
    pub fn sample_seq(&self) -> u64 {
        self.sample_seq.load(Ordering::Acquire)
    }
}

/// Opt-in GPU keepalive mode (`--gpu-keepalive`). Default is `Off`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GpuKeepaliveMode {
    #[default]
    Off,
    Auto,
    On,
}

impl fmt::Display for GpuKeepaliveMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Off => f.write_str("off"),
            Self::Auto => f.write_str("auto"),
            Self::On => f.write_str("on"),
        }
    }
}

impl FromStr for GpuKeepaliveMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" => Ok(Self::Off),
            "auto" => Ok(Self::Auto),
            "on" => Ok(Self::On),
            other => Err(format!(
                "invalid --gpu-keepalive mode '{other}'; expected one of: off, auto, on"
            )),
        }
    }
}

/// Trait abstracting an unprivileged keepalive pulse (e.g., 1x1 CUDA matmul).
pub trait KeepalivePulse: Send + Sync {
    /// Execute a tiny non-privileged compute pulse; returns `true` on success.
    fn pulse(&self) -> bool;
}

/// No-op keepalive pulse for CPU-only hosts or disabled keepalive.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopKeepalivePulse;

impl KeepalivePulse for NoopKeepalivePulse {
    fn pulse(&self) -> bool {
        false
    }
}

/// Unprivileged keepalive scheduler that respects thermal safety and idle gap thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeepaliveController {
    pub mode: GpuKeepaliveMode,
    pub min_idle_gap_ms: u64,
    last_pulse_ms: Option<u64>,
    pulse_count: u64,
}

impl KeepaliveController {
    /// Create a new controller with the specified mode and minimum idle gap (default 25 ms).
    pub fn new(mode: GpuKeepaliveMode, min_idle_gap_ms: u64) -> Self {
        Self {
            mode,
            min_idle_gap_ms: min_idle_gap_ms.max(1),
            last_pulse_ms: None,
            pulse_count: 0,
        }
    }

    /// Return `true` if a keepalive pulse should fire right now, updating internal state if so.
    pub fn maybe_pulse(
        &mut self,
        classification: PowerStateClassification,
        idle_gap_ms: u64,
        now_ms: u64,
        pulse_sink: &dyn KeepalivePulse,
    ) -> bool {
        if matches!(classification, PowerStateClassification::ThermalThrottle) {
            return false;
        }
        let mode_allows = match self.mode {
            GpuKeepaliveMode::Off => false,
            GpuKeepaliveMode::Auto => {
                matches!(classification, PowerStateClassification::IdleDownclock)
            }
            GpuKeepaliveMode::On => matches!(
                classification,
                PowerStateClassification::Normal | PowerStateClassification::IdleDownclock
            ),
        };
        if !mode_allows || idle_gap_ms < self.min_idle_gap_ms {
            return false;
        }
        if let Some(last) = self.last_pulse_ms {
            if now_ms.saturating_sub(last) < self.min_idle_gap_ms {
                return false;
            }
        }
        if pulse_sink.pulse() {
            self.last_pulse_ms = Some(now_ms);
            self.pulse_count = self.pulse_count.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// Total successful pulses emitted.
    pub fn pulse_count(&self) -> u64 {
        self.pulse_count
    }
}

fn parse_optional_pstate(raw: &str) -> Option<u8> {
    let trimmed = raw.trim();
    let rest = trimmed
        .strip_prefix('P')
        .or_else(|| trimmed.strip_prefix('p'))?;
    rest.parse::<u8>().ok()
}

fn parse_optional_u32(raw: &str) -> Option<u32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("[n/a]") || trimmed == "N/A" {
        return None;
    }
    trimmed.parse::<u32>().ok()
}

fn parse_optional_f32(raw: &str) -> Option<f32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("[n/a]") || trimmed == "N/A" {
        return None;
    }
    trimmed.parse::<f32>().ok()
}

/// Parse one line of `nvidia-smi --query-gpu=pstate,clocks.current.graphics,clocks.current.memory,power.draw,temperature.gpu,clocks_event_reasons.hw_thermal_slowdown --format=csv,noheader,nounits`.
pub fn parse_nvidia_smi_power_csv(stdout: &str) -> Option<GpuPowerSnapshot> {
    let line = stdout.lines().map(str::trim).find(|l| !l.is_empty())?;
    let parts: Vec<&str> = line.split(',').map(str::trim).collect();
    if parts.len() < 6 {
        return None;
    }
    let p_state = parse_optional_pstate(parts[0]);
    let sm_clock_mhz = parse_optional_u32(parts[1])?;
    let mem_clock_mhz = parse_optional_u32(parts[2])?;
    let power_w = parse_optional_f32(parts[3]);
    let temp_c = parse_optional_u32(parts[4]);
    let hw_thermal_slowdown = parts[5].eq_ignore_ascii_case("active");

    Some(GpuPowerSnapshot {
        sm_clock_mhz,
        mem_clock_mhz,
        p_state,
        power_w,
        temp_c,
        hw_thermal_slowdown,
    })
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;
