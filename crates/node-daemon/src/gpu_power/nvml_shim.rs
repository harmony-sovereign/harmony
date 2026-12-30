//! Thin OS/NVIDIA CLI shim for GPU power-state telemetry.

use super::{
    parse_nvidia_smi_power_csv, GpuPowerSnapshot, GpuTelemetryProvider, NoopGpuTelemetryProvider,
};
use std::process::Command;
use std::sync::Arc;

/// `nvidia-smi`-backed `GpuTelemetryProvider`. Degrades to `None` when `nvidia-smi`
/// is missing or returns a non-zero exit status.
#[derive(Debug, Default, Clone, Copy)]
pub struct NvidiaSmiTelemetryProvider;

impl GpuTelemetryProvider for NvidiaSmiTelemetryProvider {
    fn sample_gpu(&self, pci_bus_id: Option<&str>, pci_ordinal: usize) -> Option<GpuPowerSnapshot> {
        let mut cmd = Command::new("nvidia-smi");
        if let Some(bus_id) = pci_bus_id.filter(|s| !s.trim().is_empty()) {
            cmd.args(["-i", bus_id.trim()]);
        } else {
            cmd.args(["-i", &pci_ordinal.to_string()]);
        }
        cmd.args([
            "--query-gpu=pstate,clocks.current.graphics,clocks.current.memory,power.draw,temperature.gpu,clocks_event_reasons.hw_thermal_slowdown",
            "--format=csv,noheader,nounits",
        ]);
        let output = cmd.output().ok()?;
        if !output.status.success() {
            return None;
        }
        parse_nvidia_smi_power_csv(&String::from_utf8_lossy(&output.stdout))
    }
}

/// Return the default telemetry provider for the current host (`NvidiaSmiTelemetryProvider`
/// when `nvidia-smi` is reachable, otherwise `NoopGpuTelemetryProvider`).
pub fn default_gpu_telemetry_provider() -> Arc<dyn GpuTelemetryProvider> {
    if Command::new("nvidia-smi")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        Arc::new(NvidiaSmiTelemetryProvider)
    } else {
        Arc::new(NoopGpuTelemetryProvider)
    }
}
