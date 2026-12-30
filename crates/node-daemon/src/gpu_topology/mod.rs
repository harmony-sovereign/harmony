//! GPU topology normalization, `CUDA_VISIBLE_DEVICES` / `CUDA_DEVICE_ORDER`
//! ordinal mapping, and thin OS/nvidia-smi probing shims.

pub mod normalize;
pub mod os_probe;

pub use normalize::{
    normalize_topology, resolve_gpu_target, HiddenGpuDetails, NormalizedGpuDevice, RawGpuDevice,
    TopologyError,
};
pub use os_probe::{
    ensure_pci_bus_id_order_if_unset, read_cuda_env, CudaEnvConfig, GpuTopologyProbe,
    OsGpuTopologyProbe,
};
