//! Zero-friction contributor profiling: detect what this machine can donate
//! and which local AI runtimes are already running, then turn the
//! contributor's (optional) caps into a safe `ResourcePledge`.
//!
//! Every probe is async with a hard timeout, so a wedged `nvidia-smi` or a
//! half-open localhost port can never stall startup.

use compute_plane::{probe_runtime, RuntimeInfo, WELL_KNOWN_RUNTIME_URLS};
use std::time::Duration;
use sysinfo::System;
use tokio::task::JoinSet;
use tracing::debug;

const MB_PER_GB: f64 = 1024.0;
const GPU_PROBE_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Apple,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuInfo {
    pub vendor: GpuVendor,
    pub name: String,
    pub vram_total_mb: u32,
    pub vram_free_mb: u32,
    /// Shares memory with the CPU (Apple Silicon); pledge RAM, not VRAM.
    pub unified_memory: bool,
}

#[derive(Debug, Clone, Default)]
pub struct HardwareProfile {
    pub total_ram_mb: u32,
    pub available_ram_mb: u32,
    pub cpu_cores: u32,
    pub gpus: Vec<GpuInfo>,
    pub runtimes: Vec<RuntimeInfo>,
}

#[derive(Debug, Clone, Copy)]
pub struct ProbeOptions {
    pub gpus: bool,
    pub runtimes: bool,
    pub runtime_timeout: Duration,
}

impl Default for ProbeOptions {
    fn default() -> Self {
        Self {
            gpus: true,
            runtimes: true,
            runtime_timeout: Duration::from_millis(600),
        }
    }
}

impl HardwareProfile {
    pub fn free_vram_mb(&self) -> u32 {
        self.gpus
            .iter()
            .filter(|g| !g.unified_memory)
            .map(|g| g.vram_free_mb)
            .sum()
    }

    /// One-paragraph human summary for the startup log.
    pub fn summary(&self) -> String {
        let gpus = if self.gpus.is_empty() {
            "none".to_string()
        } else {
            self.gpus
                .iter()
                .map(|g| {
                    if g.unified_memory {
                        format!("{} (unified memory)", g.name)
                    } else {
                        format!(
                            "{} ({} MB free of {} MB)",
                            g.name, g.vram_free_mb, g.vram_total_mb
                        )
                    }
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        let runtimes = if self.runtimes.is_empty() {
            "none".to_string()
        } else {
            self.runtimes
                .iter()
                .map(|r| format!("{} at {}", r.kind.name(), r.base_url))
                .collect::<Vec<_>>()
                .join(", ")
        };
        format!(
            "{} cores, {} MB RAM ({} MB available); GPUs: {gpus}; local runtimes: {runtimes}",
            self.cpu_cores, self.total_ram_mb, self.available_ram_mb
        )
    }
}

fn bytes_to_mb(bytes: u64) -> u32 {
    u32::try_from(bytes / (1024 * 1024)).unwrap_or(u32::MAX)
}

/// Detect hardware and (optionally) GPUs and local runtimes.
pub async fn detect(opts: ProbeOptions) -> HardwareProfile {
    let mut profile = tokio::task::spawn_blocking(|| {
        let mut sys = System::new();
        sys.refresh_memory();
        let cores = crate::orchestrator::scanner::resolve_physical_cores(
            sys.physical_core_count()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0),
            std::thread::available_parallelism()
                .ok()
                .and_then(|n| u32::try_from(n.get()).ok())
                .unwrap_or(1)
                .max(1),
        );
        HardwareProfile {
            total_ram_mb: bytes_to_mb(sys.total_memory()),
            available_ram_mb: bytes_to_mb(sys.available_memory()),
            cpu_cores: cores,
            ..HardwareProfile::default()
        }
    })
    .await
    .unwrap_or_default();

    let (gpus, runtimes) = tokio::join!(
        async {
            if opts.gpus {
                detect_gpus(profile.total_ram_mb).await
            } else {
                Vec::new()
            }
        },
        async {
            if opts.runtimes {
                detect_runtimes(opts.runtime_timeout).await
            } else {
                Vec::new()
            }
        }
    );
    profile.gpus = gpus;
    profile.runtimes = runtimes;
    profile
}

/// Probe the well-known localhost ports concurrently, in port-table order.
pub async fn detect_runtimes(timeout: Duration) -> Vec<RuntimeInfo> {
    let mut probes = JoinSet::new();
    for (order, url) in WELL_KNOWN_RUNTIME_URLS.iter().enumerate() {
        probes.spawn(async move { (order, probe_runtime(url, timeout).await) });
    }
    let mut found = Vec::new();
    while let Some(done) = probes.join_next().await {
        if let Ok((order, Some(info))) = done {
            found.push((order, info));
        }
    }
    found.sort_by_key(|(order, _)| *order);
    found.into_iter().map(|(_, info)| info).collect()
}

async fn detect_gpus(total_ram_mb: u32) -> Vec<GpuInfo> {
    let mut gpus = Vec::new();
    gpus.extend(detect_nvidia().await);
    gpus.extend(detect_amd_sysfs().await);
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        gpus.push(GpuInfo {
            vendor: GpuVendor::Apple,
            name: "Apple Silicon (Metal)".into(),
            vram_total_mb: total_ram_mb,
            vram_free_mb: 0,
            unified_memory: true,
        });
    }
    gpus
}

async fn detect_nvidia() -> Vec<GpuInfo> {
    let provider = crate::supervisor::gpu_discovery::NvidiaSmiDiscoveryProvider;
    let discovered =
        crate::supervisor::gpu_discovery::GpuDiscoveryProvider::discover_nvidia_gpus(&provider)
            .await;
    if !discovered.is_empty() {
        let cuda_visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
        let visible = crate::supervisor::gpu_discovery::filter_visible_gpus(
            &discovered,
            cuda_visible.as_deref(),
            None,
        )
        .unwrap_or(discovered);
        return visible
            .into_iter()
            .map(|g| GpuInfo {
                vendor: GpuVendor::Nvidia,
                name: g.name,
                vram_total_mb: g.vram_total_mb,
                vram_free_mb: g.vram_free_mb,
                unified_memory: false,
            })
            .collect();
    }

    let output = tokio::time::timeout(
        GPU_PROBE_TIMEOUT,
        tokio::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ])
            .kill_on_drop(true)
            .output(),
    )
    .await;
    match output {
        Ok(Ok(out)) if out.status.success() => {
            parse_nvidia_smi(&String::from_utf8_lossy(&out.stdout))
        }
        other => {
            debug!(result = ?other.map(|r| r.map(|o| o.status)), "no NVIDIA GPU via nvidia-smi");
            Vec::new()
        }
    }
}

/// Parse `nvidia-smi --query-gpu=name,memory.total,memory.free
/// --format=csv,noheader,nounits` output.
pub fn parse_nvidia_smi(stdout: &str) -> Vec<GpuInfo> {
    stdout
        .lines()
        .filter_map(|line| {
            let mut cols = line.rsplitn(3, ',');
            let free = cols.next()?.trim().parse::<u32>().ok()?;
            let total = cols.next()?.trim().parse::<u32>().ok()?;
            let name = cols.next()?.trim().to_string();
            Some(GpuInfo {
                vendor: GpuVendor::Nvidia,
                name,
                vram_total_mb: total,
                vram_free_mb: free,
                unified_memory: false,
            })
        })
        .collect()
}

async fn detect_amd_sysfs() -> Vec<GpuInfo> {
    let mut gpus = Vec::new();
    let Ok(mut dir) = tokio::fs::read_dir("/sys/class/drm").await else {
        return gpus;
    };
    while let Ok(Some(entry)) = dir.next_entry().await {
        let name = entry.file_name().to_string_lossy().to_string();
        // Only whole cards ("card0"), not connectors ("card0-DP-1").
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let device = entry.path().join("device");
        let read = |file: &'static str| {
            let path = device.join(file);
            async move { tokio::fs::read_to_string(path).await.ok() }
        };
        let (vendor, total, used) = tokio::join!(
            read("vendor"),
            read("mem_info_vram_total"),
            read("mem_info_vram_used")
        );
        if let (Some(vendor), Some(total), Some(used)) = (vendor, total, used) {
            if let Some(gpu) = amd_gpu_from_sysfs(&name, &vendor, &total, &used) {
                gpus.push(gpu);
            }
        }
    }
    gpus
}

/// Build a GPU record from amdgpu sysfs values (bytes); `None` for non-AMD.
pub fn amd_gpu_from_sysfs(card: &str, vendor: &str, total: &str, used: &str) -> Option<GpuInfo> {
    if vendor.trim() != "0x1002" {
        return None;
    }
    let total = total.trim().parse::<u64>().ok()?;
    let used = used.trim().parse::<u64>().ok()?;
    Some(GpuInfo {
        vendor: GpuVendor::Amd,
        name: format!("AMD GPU ({card})"),
        vram_total_mb: bytes_to_mb(total),
        vram_free_mb: bytes_to_mb(total.saturating_sub(used)),
        unified_memory: false,
    })
}

/// What this node donates to the swarm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourcePledge {
    pub ram_mb: u32,
    pub vram_mb: u32,
}

impl ResourcePledge {
    /// Memory budget used for layer auto-assignment.
    pub fn budget_mb(&self) -> u32 {
        self.ram_mb.saturating_add(self.vram_mb)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PledgeResolution {
    pub pledge: ResourcePledge,
    /// Caps that had to be reduced, for the startup log.
    pub warnings: Vec<String>,
}

fn gb_to_mb(gb: f64) -> u32 {
    (gb * MB_PER_GB).round().clamp(0.0, u32::MAX as f64) as u32
}

/// Apply the contributor's caps to what is actually free.
///
/// * RAM defaults to 50% of available RAM and is never more than available.
/// * VRAM is opt-in (default 0) and never more than free VRAM; requesting
///   VRAM with no discrete GPU yields 0 plus a warning.
pub fn resolve_pledge(
    profile: &HardwareProfile,
    ram_gb: Option<f64>,
    vram_gb: Option<f64>,
) -> PledgeResolution {
    let mut warnings = Vec::new();

    let ram_mb = match ram_gb {
        None => profile.available_ram_mb / 2,
        Some(gb) => {
            let want = gb_to_mb(gb);
            if want > profile.available_ram_mb {
                warnings.push(format!(
                    "requested {want} MB RAM but only {} MB is available; pledging {} MB",
                    profile.available_ram_mb, profile.available_ram_mb
                ));
            }
            want.min(profile.available_ram_mb)
        }
    };

    let free_vram = profile.free_vram_mb();
    let vram_mb = match vram_gb {
        None => 0,
        Some(gb) => {
            let want = gb_to_mb(gb);
            if want > free_vram {
                warnings.push(format!(
                    "requested {want} MB VRAM but only {free_vram} MB is free; pledging {free_vram} MB"
                ));
            }
            want.min(free_vram)
        }
    };

    PledgeResolution {
        pledge: ResourcePledge { ram_mb, vram_mb },
        warnings,
    }
}

/// Rough relative compute score: CPU cores plus a GPU-memory bonus.
pub fn compute_score(profile: &HardwareProfile, pledge: &ResourcePledge) -> f32 {
    profile.cpu_cores as f32 + (pledge.vram_mb as f32 / 1024.0) * 4.0
}

/// Resolve [`protocol::ComputeSpecialization`] from `--node-role` and hardware profile/pledge.
pub fn resolve_specialization(
    role: crate::cli::NodeRoleArg,
    profile: &HardwareProfile,
    pledge: &ResourcePledge,
) -> protocol::ComputeSpecialization {
    match role {
        crate::cli::NodeRoleArg::Prefill => protocol::ComputeSpecialization::PrefillHeavy,
        crate::cli::NodeRoleArg::Decode => protocol::ComputeSpecialization::DecodeHeavy,
        crate::cli::NodeRoleArg::Balanced => protocol::ComputeSpecialization::Balanced,
        crate::cli::NodeRoleArg::Auto => {
            if pledge.vram_mb > 0 || profile.free_vram_mb() > 0 {
                protocol::ComputeSpecialization::PrefillHeavy
            } else {
                protocol::ComputeSpecialization::Balanced
            }
        }
    }
}

#[cfg(test)]
#[path = "profiler_tests.rs"]
mod tests;
