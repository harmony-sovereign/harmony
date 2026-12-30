//! Thin OS/environment and `nvidia-smi` shim for GPU topology discovery.

use super::normalize::RawGpuDevice;
use crate::supervisor::gpu_discovery::{GpuDiscoveryProvider, NvidiaSmiDiscoveryProvider};
use async_trait::async_trait;

/// Snapshot of CUDA-related environment variables.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CudaEnvConfig {
    pub cuda_visible_devices: Option<String>,
    pub cuda_device_order: Option<String>,
}

/// Read `CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER` from the process environment.
pub fn read_cuda_env() -> CudaEnvConfig {
    CudaEnvConfig {
        cuda_visible_devices: std::env::var("CUDA_VISIBLE_DEVICES").ok(),
        cuda_device_order: std::env::var("CUDA_DEVICE_ORDER").ok(),
    }
}

/// Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` if it is currently unset so CUDA ordinals match
/// `nvidia-smi` PCI bus ordering.
pub fn ensure_pci_bus_id_order_if_unset() {
    if std::env::var_os("CUDA_DEVICE_ORDER").is_none() {
        // SAFETY: Called during single-threaded startup before spawning CUDA worker threads.
        #[allow(unused_unsafe)]
        unsafe {
            std::env::set_var("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
        }
    }
}

/// Trait abstracting physical GPU discovery for `gpu_topology`.
#[async_trait]
pub trait GpuTopologyProbe: Send + Sync {
    async fn probe_physical_gpus(&self) -> Vec<RawGpuDevice>;
}

/// Production `nvidia-smi` GPU topology probe delegating to `NvidiaSmiDiscoveryProvider`.
pub struct OsGpuTopologyProbe;

#[async_trait]
impl GpuTopologyProbe for OsGpuTopologyProbe {
    async fn probe_physical_gpus(&self) -> Vec<RawGpuDevice> {
        let gpus = NvidiaSmiDiscoveryProvider.discover_nvidia_gpus().await;
        gpus.iter().map(RawGpuDevice::from).collect()
    }
}
