//! Pure GPU topology normalizer and `CUDA_VISIBLE_DEVICES` / `CUDA_DEVICE_ORDER` mapper.

use crate::supervisor::gpu_discovery::DiscoveredGpu;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Raw physical GPU descriptor discovered from hardware/driver before CUDA visibility mapping.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawGpuDevice {
    pub pci_ordinal: usize,
    pub pci_bus_id: String,
    pub uuid: String,
    pub name: String,
    pub sm_arch: u32,
    pub total_vram_mb: u32,
    pub free_vram_mb: u32,
}

impl From<&DiscoveredGpu> for RawGpuDevice {
    fn from(gpu: &DiscoveredGpu) -> Self {
        Self {
            pci_ordinal: gpu.pci_ordinal,
            pci_bus_id: gpu.pci_bus_id.clone(),
            uuid: gpu.uuid.clone(),
            name: gpu.name.clone(),
            sm_arch: gpu.compute_cap,
            total_vram_mb: gpu.vram_total_mb,
            free_vram_mb: gpu.vram_free_mb,
        }
    }
}

/// Normalized GPU device with both canonical PCI identity and optional visible CUDA ordinal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NormalizedGpuDevice {
    pub pci_ordinal: usize,
    pub pci_bus_id: String,
    pub uuid: String,
    pub name: String,
    pub sm_arch: u32,
    pub total_vram_mb: u32,
    pub free_vram_mb: u32,
    pub visible_cuda_ordinal: Option<usize>,
}

/// Details explaining why a requested physical GPU is masked by `CUDA_VISIBLE_DEVICES`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HiddenGpuDetails {
    pub requested_pci_ordinal: usize,
    pub name: String,
    pub pci_bus_id: String,
    pub uuid: String,
    pub cuda_visible_devices: String,
    pub visible_pci_ordinals: Vec<usize>,
    pub visible_uuids: Vec<String>,
}

/// Errors produced when normalizing GPU topology or resolving a requested `--gpu-index`.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum TopologyError {
    #[error("invalid CUDA_DEVICE_ORDER={value:?}; expected PCI_BUS_ID or FASTEST_FIRST")]
    InvalidDeviceOrder { value: String },

    #[error("invalid CUDA_VISIBLE_DEVICES token {token:?}: {reason}")]
    InvalidVisibleDevice { token: String, reason: String },

    #[error(
        "ambiguous CUDA_VISIBLE_DEVICES UUID prefix {token:?} matched multiple GPUs: {matches:?}"
    )]
    AmbiguousUuidPrefix { token: String, matches: Vec<String> },

    #[error(
        "requested --gpu-index {requested} does not exist (physical PCI indices: {available_pci:?})"
    )]
    UnknownGpuIndex {
        requested: usize,
        available_pci: Vec<usize>,
    },

    #[error(
        "requested --gpu-index {} ({}, {}, {}) is hidden by CUDA_VISIBLE_DEVICES={}; visible PCI indices: {:?} (UUIDs: {:?}); unset CUDA_VISIBLE_DEVICES or include '{}'",
        .0.requested_pci_ordinal,
        .0.name,
        .0.pci_bus_id,
        .0.uuid,
        .0.cuda_visible_devices,
        .0.visible_pci_ordinals,
        .0.visible_uuids,
        .0.requested_pci_ordinal
    )]
    HiddenByCudaVisibleDevices(Box<HiddenGpuDetails>),
}

/// Pure resolver mapping physical GPUs to normalized devices with `visible_cuda_ordinal`
/// according to `CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER`.
pub fn normalize_topology(
    devices: &[RawGpuDevice],
    cuda_visible_devices: Option<&str>,
    cuda_device_order: Option<&str>,
) -> Result<Vec<NormalizedGpuDevice>, TopologyError> {
    enum DeviceOrder {
        PciBusId,
        FastestFirst,
    }

    let order = match cuda_device_order.map(str::trim) {
        None => DeviceOrder::PciBusId,
        Some(v) if v.eq_ignore_ascii_case("PCI_BUS_ID") => DeviceOrder::PciBusId,
        Some(v) if v.eq_ignore_ascii_case("FASTEST_FIRST") => DeviceOrder::FastestFirst,
        Some(other) => {
            return Err(TopologyError::InvalidDeviceOrder {
                value: other.to_string(),
            });
        }
    };

    let mut ordered: Vec<NormalizedGpuDevice> = devices
        .iter()
        .map(|d| NormalizedGpuDevice {
            pci_ordinal: d.pci_ordinal,
            pci_bus_id: d.pci_bus_id.clone(),
            uuid: d.uuid.clone(),
            name: d.name.clone(),
            sm_arch: d.sm_arch,
            total_vram_mb: d.total_vram_mb,
            free_vram_mb: d.free_vram_mb,
            visible_cuda_ordinal: None,
        })
        .collect();

    match order {
        DeviceOrder::PciBusId => ordered.sort_by(|a, b| {
            a.pci_bus_id
                .cmp(&b.pci_bus_id)
                .then_with(|| a.pci_ordinal.cmp(&b.pci_ordinal))
        }),
        DeviceOrder::FastestFirst => ordered.sort_by(|a, b| {
            b.sm_arch
                .cmp(&a.sm_arch)
                .then_with(|| b.total_vram_mb.cmp(&a.total_vram_mb))
                .then_with(|| a.pci_bus_id.cmp(&b.pci_bus_id))
        }),
    }

    match cuda_visible_devices {
        None => {
            for (idx, dev) in ordered.iter_mut().enumerate() {
                dev.visible_cuda_ordinal = Some(idx);
            }
        }
        Some(raw) => {
            let trimmed = raw.trim();
            if !(trimmed.is_empty()
                || trimmed == "-1"
                || trimmed.eq_ignore_ascii_case("nodevfiles"))
            {
                let mut seen = std::collections::HashSet::new();
                let mut next_visible_ordinal = 0usize;

                for token in trimmed.split(',').map(str::trim).filter(|t| !t.is_empty()) {
                    let matched_pos = if let Ok(idx) = token.parse::<usize>() {
                        if idx < ordered.len() {
                            idx
                        } else {
                            return Err(TopologyError::InvalidVisibleDevice {
                                token: token.to_string(),
                                reason: format!(
                                    "ordinal {idx} out of range (0..{})",
                                    ordered.len()
                                ),
                            });
                        }
                    } else if token.starts_with("GPU-") || token.starts_with("MIG-") {
                        let matches: Vec<usize> = ordered
                            .iter()
                            .enumerate()
                            .filter(|(_, d)| d.uuid.starts_with(token))
                            .map(|(i, _)| i)
                            .collect();
                        match matches.len() {
                            0 => {
                                return Err(TopologyError::InvalidVisibleDevice {
                                    token: token.to_string(),
                                    reason: "no GPU UUID matches token".to_string(),
                                });
                            }
                            1 => matches[0],
                            _ => {
                                return Err(TopologyError::AmbiguousUuidPrefix {
                                    token: token.to_string(),
                                    matches: matches
                                        .into_iter()
                                        .map(|i| ordered[i].uuid.clone())
                                        .collect(),
                                });
                            }
                        }
                    } else {
                        return Err(TopologyError::InvalidVisibleDevice {
                            token: token.to_string(),
                            reason: "expected numeric ordinal or GPU-/MIG- UUID".to_string(),
                        });
                    };

                    if seen.insert(matched_pos) {
                        ordered[matched_pos].visible_cuda_ordinal = Some(next_visible_ordinal);
                        next_visible_ordinal += 1;
                    }
                }
            }
        }
    }

    Ok(ordered)
}

/// Resolve a requested physical `--gpu-index` against normalized topology, returning an
/// actionable error if masked by `CUDA_VISIBLE_DEVICES`.
pub fn resolve_gpu_target<'a>(
    normalized: &'a [NormalizedGpuDevice],
    requested_pci_ordinal: usize,
    cuda_visible_devices: Option<&str>,
) -> Result<&'a NormalizedGpuDevice, TopologyError> {
    let Some(dev) = normalized
        .iter()
        .find(|d| d.pci_ordinal == requested_pci_ordinal)
    else {
        let mut available_pci: Vec<usize> = normalized.iter().map(|d| d.pci_ordinal).collect();
        available_pci.sort_unstable();
        return Err(TopologyError::UnknownGpuIndex {
            requested: requested_pci_ordinal,
            available_pci,
        });
    };

    if dev.visible_cuda_ordinal.is_some() {
        return Ok(dev);
    }

    let mut visible: Vec<&NormalizedGpuDevice> = normalized
        .iter()
        .filter(|d| d.visible_cuda_ordinal.is_some())
        .collect();
    visible.sort_by_key(|d| d.visible_cuda_ordinal);

    let visible_pci_ordinals = visible.iter().map(|d| d.pci_ordinal).collect();
    let visible_uuids = visible.iter().map(|d| d.uuid.clone()).collect();

    Err(TopologyError::HiddenByCudaVisibleDevices(Box::new(
        HiddenGpuDetails {
            requested_pci_ordinal,
            name: dev.name.clone(),
            pci_bus_id: dev.pci_bus_id.clone(),
            uuid: dev.uuid.clone(),
            cuda_visible_devices: cuda_visible_devices.unwrap_or("").to_string(),
            visible_pci_ordinals,
            visible_uuids,
        },
    )))
}

#[cfg(test)]
#[path = "normalize_tests.rs"]
mod tests;
