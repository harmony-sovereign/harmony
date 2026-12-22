//! PCI-ordered NVIDIA GPU discovery, `CUDA_VISIBLE_DEVICES` / `--gpu-index`
//! filtering, and `HARMONY_CUDA_MIN_CC` compute-capability gating.

use anyhow::{bail, Result};
use async_trait::async_trait;
use std::collections::HashSet;
use std::time::Duration;
use tracing::{debug, warn};

const NVIDIA_SMI_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredGpu {
    pub pci_ordinal: usize,
    pub nvidia_smi_index: usize,
    pub pci_bus_id: String,
    pub uuid: String,
    pub name: String,
    pub vram_total_mb: u32,
    pub vram_free_mb: u32,
    pub compute_cap: u32,
}

#[async_trait]
pub trait GpuDiscoveryProvider: Send + Sync {
    async fn discover_nvidia_gpus(&self) -> Vec<DiscoveredGpu>;
}

pub struct NvidiaSmiDiscoveryProvider;

#[async_trait]
impl GpuDiscoveryProvider for NvidiaSmiDiscoveryProvider {
    async fn discover_nvidia_gpus(&self) -> Vec<DiscoveredGpu> {
        let output = tokio::time::timeout(
            NVIDIA_SMI_TIMEOUT,
            tokio::process::Command::new("nvidia-smi")
                .args([
                    "--query-gpu=index,pci.bus_id,uuid,name,memory.total,memory.free,compute_cap",
                    "--format=csv,noheader,nounits",
                ])
                .kill_on_drop(true)
                .output(),
        )
        .await;

        match output {
            Ok(Ok(out)) if out.status.success() => {
                parse_extended_nvidia_smi(&String::from_utf8_lossy(&out.stdout))
            }
            other => {
                debug!(
                    result = ?other.map(|r| r.map(|o| o.status)),
                    "no NVIDIA GPU via extended nvidia-smi"
                );
                Vec::new()
            }
        }
    }
}

pub fn parse_compute_cap(raw: &str) -> Option<u32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some((major, minor)) = trimmed.split_once('.') {
        let maj = major.trim().parse::<u32>().ok()?;
        let min = minor.trim().parse::<u32>().ok()?;
        if min >= 10 {
            return None;
        }
        return Some(maj * 10 + min);
    }
    trimmed.parse::<u32>().ok()
}

/// Parse `nvidia-smi --query-gpu=index,pci.bus_id,uuid,name,memory.total,memory.free,compute_cap
/// --format=csv,noheader,nounits` output and sort deterministically by PCI Bus ID ascending
/// (matching `CUDA_DEVICE_ORDER=PCI_BUS_ID`).
pub fn parse_extended_nvidia_smi(stdout: &str) -> Vec<DiscoveredGpu> {
    let mut gpus: Vec<DiscoveredGpu> = stdout
        .lines()
        .filter_map(|line| {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                return None;
            }
            let (idx_raw, rest) = trimmed.split_once(',')?;
            let (pci_raw, rest) = rest.split_once(',')?;
            let (uuid_raw, rest) = rest.split_once(',')?;

            let mut right = rest.rsplitn(4, ',');
            let cc_raw = right.next()?;
            let free_raw = right.next()?;
            let total_raw = right.next()?;
            let name_raw = right.next()?;

            let nvidia_smi_index = idx_raw.trim().parse::<usize>().ok()?;
            let pci_bus_id = pci_raw.trim().to_ascii_lowercase();
            let uuid = uuid_raw.trim().to_string();
            let name = name_raw.trim().to_string();
            let vram_total_mb = total_raw.trim().parse::<u32>().ok()?;
            let vram_free_mb = free_raw.trim().parse::<u32>().ok()?;
            let compute_cap = parse_compute_cap(cc_raw)?;

            Some(DiscoveredGpu {
                pci_ordinal: 0,
                nvidia_smi_index,
                pci_bus_id,
                uuid,
                name,
                vram_total_mb,
                vram_free_mb,
                compute_cap,
            })
        })
        .collect();

    gpus.sort_by(|a, b| {
        a.pci_bus_id
            .cmp(&b.pci_bus_id)
            .then_with(|| a.nvidia_smi_index.cmp(&b.nvidia_smi_index))
    });
    for (ord, gpu) in gpus.iter_mut().enumerate() {
        gpu.pci_ordinal = ord;
    }
    gpus
}

/// Filter PCI-ordered GPUs according to `CUDA_VISIBLE_DEVICES` and optional `--gpu-index`.
pub fn filter_visible_gpus(
    gpus: &[DiscoveredGpu],
    cuda_visible_devices: Option<&str>,
    explicit_gpu_indices: Option<&[usize]>,
) -> Result<Vec<DiscoveredGpu>> {
    let visible: Vec<DiscoveredGpu> = match cuda_visible_devices {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty()
                || trimmed == "-1"
                || trimmed.eq_ignore_ascii_case("nodevfiles")
            {
                Vec::new()
            } else {
                let mut selected = Vec::new();
                let mut seen = HashSet::new();
                for token in trimmed.split(',').map(str::trim).filter(|t| !t.is_empty()) {
                    let matched = if let Ok(idx) = token.parse::<usize>() {
                        gpus.iter().find(|g| g.pci_ordinal == idx)
                    } else if token.starts_with("GPU-") || token.starts_with("MIG-") {
                        gpus.iter().find(|g| g.uuid.starts_with(token))
                    } else {
                        None
                    };
                    if let Some(gpu) = matched {
                        if seen.insert(gpu.pci_ordinal) {
                            selected.push(gpu.clone());
                        }
                    }
                }
                selected
            }
        }
        None => gpus.to_vec(),
    };

    let Some(indices) = explicit_gpu_indices else {
        return Ok(visible);
    };

    let available: Vec<usize> = visible.iter().map(|g| g.pci_ordinal).collect();
    let mut picked = Vec::with_capacity(indices.len());
    let mut seen = HashSet::new();
    for &idx in indices {
        let Some(gpu) = visible.iter().find(|g| g.pci_ordinal == idx) else {
            bail!(
                "requested --gpu-index {idx} is not available (visible PCI GPU indices: {available:?})"
            );
        };
        if seen.insert(gpu.pci_ordinal) {
            picked.push(gpu.clone());
        }
    }
    Ok(picked)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkippedGpu {
    pub gpu: DiscoveredGpu,
    pub reason: String,
}

pub fn partition_supported_gpus(
    gpus: Vec<DiscoveredGpu>,
    min_cc: Option<u32>,
) -> (Vec<DiscoveredGpu>, Vec<SkippedGpu>) {
    let mut supported = Vec::new();
    let mut skipped = Vec::new();

    for gpu in gpus {
        match min_cc {
            None => {
                let reason = "binary built without CUDA support (HARMONY_CUDA_MIN_CC is None)".to_string();
                warn!(
                    gpu_index = gpu.pci_ordinal,
                    name = %gpu.name,
                    gpu_cc = gpu.compute_cap,
                    "skipping CUDA GPU because binary was not built with CUDA feature"
                );
                skipped.push(SkippedGpu { gpu, reason });
            }
            Some(min_compiled_cc) if gpu.compute_cap < min_compiled_cc => {
                let reason = format!(
                    "compute capability sm_{} is below compiled HARMONY_CUDA_MIN_CC=sm_{min_compiled_cc}; rebuild with HARMONY_CUDA_ARCHS if supported",
                    gpu.compute_cap
                );
                warn!(
                    gpu_index = gpu.pci_ordinal,
                    name = %gpu.name,
                    gpu_cc = gpu.compute_cap,
                    min_compiled_cc,
                    "skipping GPU below compiled HARMONY_CUDA_MIN_CC; rebuild with HARMONY_CUDA_ARCHS if supported"
                );
                skipped.push(SkippedGpu { gpu, reason });
            }
            Some(_) => supported.push(gpu),
        }
    }

    (supported, skipped)
}

pub fn ensure_explicit_gpus_supported(
    skipped: &[SkippedGpu],
    explicit_gpu_indices: Option<&[usize]>,
    min_cc: Option<u32>,
) -> Result<()> {
    let Some(indices) = explicit_gpu_indices else {
        return Ok(());
    };
    for &idx in indices {
        if let Some(entry) = skipped.iter().find(|s| s.gpu.pci_ordinal == idx) {
            match min_cc {
                Some(min_compiled_cc) => bail!(
                    "explicit --gpu-index {idx} ({}, sm_{}) is below compiled HARMONY_CUDA_MIN_CC (sm_{min_compiled_cc}); rebuild with HARMONY_CUDA_ARCHS if supported",
                    entry.gpu.name,
                    entry.gpu.compute_cap
                ),
                None => bail!(
                    "explicit --gpu-index {idx} ({}) cannot be used because this binary was built without CUDA support",
                    entry.gpu.name
                ),
            }
        }
    }
    Ok(())
}
