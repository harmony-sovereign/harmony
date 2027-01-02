//! Engine, drafter, tokenizer, knowledge store, hardware profiler, and
//! security/admission helpers for [`Orchestrator`](super::Orchestrator).

use super::{EngineKind, Orchestrator, DEFAULT_TOTAL_LAYERS, UNKNOWN_TOTAL_LAYERS};
use crate::cli::{Config, NodeMode};
use crate::hf_fetch;
use crate::profiler::{self, HardwareProfile, ProbeOptions, ResourcePledge};
use crate::rag::{self, KnowledgeState};
use anyhow::{bail, Context, Result};
use compute_plane::{
    load_tokenizer_with_security, BridgeConfig, CandleDevicePreference, CandleDrafter,
    CandleSliceBackend, LocalAiBridgeBackend, MockBackend, ModelLoadSecurity, RuntimeKind,
    SwarmTokenizer,
};
use knowledge_plane::{ChunkEnricher, ContextualChunkEnricher, EmbeddingProvider};
use protocol::{DraftGenerator, InferenceEngine, QueryAnswerer};
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;
use tracing::{info, warn};

pub(super) struct BuiltEngine {
    pub(super) engine: Box<dyn InferenceEngine>,
    pub(super) kind: EngineKind,
    pub(super) total_layers: u16,
    /// Answers RLM sub-queries; `None` when the engine cannot generate text.
    pub(super) answerer: Option<Arc<dyn QueryAnswerer>>,
    /// Vocabulary rows of a real model, to check against the tokenizer.
    pub(super) model_vocab: Option<usize>,
    /// Measured memory per layer, replacing `--layer-mem-mb` for the planner.
    pub(super) layer_mem_mb: Option<u32>,
    /// Prefer `Fp16` on `<= 15 ms` LAN hops for full-scale LLM hidden states.
    pub(super) prefer_lan_fp16: bool,
    /// Model's `max_position_embeddings` capped at [`protocol::MAX_WIRE_SEQ_LEN`], if known.
    pub(super) max_context_len: Option<u32>,
    /// Exact per-layer / MoE / embedding memory specification for the cluster planner, if known.
    pub(super) cluster_model_spec: Option<protocol::ClusterModelSpec>,
}

/// RAII handle that releases a [`crate::resource_ledger::ResourceLease`] on drop
/// or explicit [`OwnedResourceLease::release`].
pub(crate) struct OwnedResourceLease {
    ledger: Arc<crate::resource_ledger::ResourceLedger>,
    lease_id: u64,
    released: std::sync::atomic::AtomicBool,
}

impl OwnedResourceLease {
    /// Idempotently release the underlying ledger lease.
    pub(crate) fn release(&self) {
        if !self
            .released
            .swap(true, std::sync::atomic::Ordering::AcqRel)
        {
            if let Err(err) = self.ledger.release_lease(self.lease_id) {
                warn!(
                    lease_id = self.lease_id,
                    error = %err,
                    "failed to release host resource ledger lease"
                );
            }
        }
    }
}

impl Drop for OwnedResourceLease {
    fn drop(&mut self) {
        self.release();
    }
}

/// Resolved CUDA GPU selection pairing canonical PCI identity with process-visible CUDA ordinal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ResolvedGpuTarget {
    pub(super) pci_ordinal: usize,
    pub(super) visible_cuda_ordinal: usize,
    pub(super) uuid: String,
    pub(super) pci_bus_id: String,
    pub(super) name: String,
    pub(super) sm_arch: u32,
    pub(super) free_vram_mb: u32,
    pub(super) total_vram_mb: u32,
}

/// Resolve the target discrete GPU using [`crate::gpu_topology::normalize_topology`] when raw
/// physical GPUs are available, falling back to `profile.gpus` for synthetic profiles.
pub(super) fn resolve_gpu_target_from_topology(
    profile: &HardwareProfile,
    raw_gpus: &[crate::gpu_topology::RawGpuDevice],
    config: &Config,
    cuda_env: &crate::gpu_topology::CudaEnvConfig,
) -> Option<ResolvedGpuTarget> {
    if !raw_gpus.is_empty() {
        let normalized = match crate::gpu_topology::normalize_topology(
            raw_gpus,
            cuda_env.cuda_visible_devices.as_deref(),
            cuda_env.cuda_device_order.as_deref(),
        ) {
            Ok(n) => n,
            Err(err) => {
                warn!(error = %err, "failed to normalize GPU topology");
                return None;
            }
        };

        if let Some(indices) = config.gpu_index.as_deref().filter(|i| !i.is_empty()) {
            for &req_pci in indices {
                match crate::gpu_topology::resolve_gpu_target(
                    &normalized,
                    req_pci,
                    cuda_env.cuda_visible_devices.as_deref(),
                ) {
                    Ok(dev) => {
                        if let Some(vis) = dev.visible_cuda_ordinal {
                            info!(
                                pci_ordinal = dev.pci_ordinal,
                                visible_cuda_ordinal = vis,
                                pci_bus_id = %dev.pci_bus_id,
                                gpu_uuid = %dev.uuid,
                                gpu_name = %dev.name,
                                "resolved requested CUDA GPU target"
                            );
                            return Some(ResolvedGpuTarget {
                                pci_ordinal: dev.pci_ordinal,
                                visible_cuda_ordinal: vis,
                                uuid: dev.uuid.clone(),
                                pci_bus_id: dev.pci_bus_id.clone(),
                                name: dev.name.clone(),
                                sm_arch: dev.sm_arch,
                                free_vram_mb: dev.free_vram_mb,
                                total_vram_mb: dev.total_vram_mb,
                            });
                        }
                    }
                    Err(err) => {
                        warn!(error = %err, requested_pci_ordinal = req_pci, "requested GPU unavailable");
                    }
                }
            }
            return None;
        }

        let best = normalized
            .iter()
            .filter_map(|d| d.visible_cuda_ordinal.map(|vis| (d, vis)))
            .max_by_key(|(d, _)| (d.free_vram_mb, std::cmp::Reverse(d.pci_ordinal)));

        if let Some((dev, vis)) = best {
            info!(
                pci_ordinal = dev.pci_ordinal,
                visible_cuda_ordinal = vis,
                pci_bus_id = %dev.pci_bus_id,
                gpu_uuid = %dev.uuid,
                gpu_name = %dev.name,
                "auto-selected CUDA GPU target"
            );
            return Some(ResolvedGpuTarget {
                pci_ordinal: dev.pci_ordinal,
                visible_cuda_ordinal: vis,
                uuid: dev.uuid.clone(),
                pci_bus_id: dev.pci_bus_id.clone(),
                name: dev.name.clone(),
                sm_arch: dev.sm_arch,
                free_vram_mb: dev.free_vram_mb,
                total_vram_mb: dev.total_vram_mb,
            });
        }
        return None;
    }

    let (idx, gpu) = if let Some(indices) = config.gpu_index.as_deref().filter(|i| !i.is_empty()) {
        indices.iter().find_map(|&idx| {
            profile
                .gpus
                .get(idx)
                .filter(|g| !g.unified_memory)
                .map(|g| (idx, g))
        })?
    } else {
        profile
            .gpus
            .iter()
            .enumerate()
            .filter(|(_, g)| !g.unified_memory)
            .max_by_key(|(idx, g)| (g.vram_free_mb, std::cmp::Reverse(*idx)))?
    };

    Some(ResolvedGpuTarget {
        pci_ordinal: idx,
        visible_cuda_ordinal: idx,
        uuid: String::new(),
        pci_bus_id: String::new(),
        name: gpu.name.clone(),
        sm_arch: 0,
        free_vram_mb: gpu.vram_free_mb,
        total_vram_mb: gpu.vram_total_mb,
    })
}

fn select_discrete_gpu_vram(
    profile: &HardwareProfile,
    config: &Config,
) -> Option<(usize, u32, u32)> {
    let cuda_env = crate::gpu_topology::read_cuda_env();
    resolve_gpu_target_from_topology(profile, &[], config, &cuda_env)
        .map(|sel| (sel.pci_ordinal, sel.free_vram_mb, sel.total_vram_mb))
}

pub(super) fn estimate_model_file_mb(config: &Config) -> u64 {
    let Some(path) = config
        .candle_model
        .as_deref()
        .or(config.model_path.as_deref())
    else {
        return 0;
    };
    let Ok(meta) = std::fs::metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len() / (1024 * 1024);
    }
    if meta.is_dir() {
        let Ok(entries) = std::fs::read_dir(path) else {
            return 0;
        };
        let bytes: u64 = entries
            .flatten()
            .filter_map(|entry| {
                let p = entry.path();
                let ext = p.extension().and_then(|e| e.to_str())?;
                if ext.eq_ignore_ascii_case("gguf") || ext.eq_ignore_ascii_case("safetensors") {
                    entry
                        .metadata()
                        .ok()
                        .filter(|m| m.is_file())
                        .map(|m| m.len())
                } else {
                    None
                }
            })
            .sum();
        return bytes / (1024 * 1024);
    }
    0
}

/// Resolve unified RAM + VRAM pledge via [`crate::resource_ledger::ResourceLedger`].
pub(super) fn detect_environment_with_ledger(
    profile: &HardwareProfile,
    config: &Config,
    gpu_backend_compiled: bool,
    mem_probe: &dyn crate::resource_ledger::HostMemoryProbe,
    ledger: &Arc<crate::resource_ledger::ResourceLedger>,
    model_file_mb: u64,
) -> (ResourcePledge, Option<OwnedResourceLease>) {
    let requested_vram_mb = config.vram_budget_mb.map(u64::from).or_else(|| {
        config
            .contribute_vram_gb
            .map(|gb| (gb * 1024.0).round().max(0.0) as u64)
    });
    let reserve_mb = u64::from(
        config
            .vram_headroom_mb
            .unwrap_or(compute_plane::offload::GPU_DISPLAY_RESERVE_MB),
    );

    let (vram_mb, gpu_id) = if gpu_backend_compiled {
        if let Some((ord, free_mb, total_mb)) = select_discrete_gpu_vram(profile, config) {
            match crate::resource_ledger::clamp_vram_budget(
                requested_vram_mb,
                u64::from(free_mb),
                reserve_mb,
            ) {
                Ok(clamped) => {
                    info!(
                        requested_vram_mb = ?clamped.requested_mb,
                        physical_total_mb = total_mb,
                        physical_free_mb = clamped.physical_free_mb,
                        reserve_mb = clamped.reserve_mb,
                        clamped_vram_mb = clamped.clamped_mb,
                        reason = ?clamped.reason,
                        "resolved clamped GPU VRAM budget"
                    );
                    (
                        u32::try_from(clamped.clamped_mb).unwrap_or(u32::MAX),
                        Some(format!("gpu:{ord}")),
                    )
                }
                Err(err) => {
                    warn!(
                        error = %err,
                        physical_free_mb = free_mb,
                        reserve_mb,
                        "insufficient free VRAM; falling back to 0 MiB VRAM pledge"
                    );
                    (0, None)
                }
            }
        } else {
            if requested_vram_mb.is_some() {
                warn!(
                    "VRAM budget requested but no discrete GPU was detected; pledging 0 MiB VRAM"
                );
            }
            (0, None)
        }
    } else {
        if requested_vram_mb.is_some() {
            warn!("VRAM budget requested without GPU backend compiled; pledging 0 MiB VRAM");
        }
        (0, None)
    };

    let ram_cfg = crate::resource_ledger::RamPledgeConfig {
        no_mmap: config.no_mmap,
        model_file_mb,
        os_reserve_mb: 2048,
        mmap_page_cache_reserve_mb_override: config.ram_page_cache_reserve_mb,
        requested_ram_mb: config
            .contribute_ram_gb
            .map(|gb| (gb * 1024.0).round().max(0.0) as u64),
    };

    match ledger.acquire_pledged_ram_lease(mem_probe, ram_cfg, u64::from(vram_mb), gpu_id) {
        Ok((lease, plan)) => {
            info!(
                lease_id = lease.lease_id,
                pledged_ram_mb = plan.pledged_ram_mb,
                host_pool_mb = plan.host_pledgeable_pool_mb,
                active_sibling_ram_mb = plan.active_sibling_ram_mb,
                os_reserve_mb = plan.os_reserve_mb,
                mmap_page_cache_reserve_mb = plan.mmap_page_cache_reserve_mb,
                no_mmap = config.no_mmap,
                "acquired host resource ledger lease"
            );
            let pledge = ResourcePledge {
                ram_mb: u32::try_from(plan.pledged_ram_mb).unwrap_or(u32::MAX),
                vram_mb,
            };
            let handle = OwnedResourceLease {
                ledger: Arc::clone(ledger),
                lease_id: lease.lease_id,
                released: std::sync::atomic::AtomicBool::new(false),
            };
            (pledge, Some(handle))
        }
        Err(err) => {
            warn!(
                error = %err,
                "failed to acquire host resource ledger lease; falling back to local RAM estimate"
            );
            let fallback = profiler::resolve_pledge(profile, config.contribute_ram_gb, None);
            (
                ResourcePledge {
                    ram_mb: fallback.pledge.ram_mb,
                    vram_mb,
                },
                None,
            )
        }
    }
}

/// Derive a safe resident KV-cache byte budget from the node's pledged VRAM or RAM.
pub(super) fn derive_max_kv_cache_bytes(pledge: &ResourcePledge) -> u64 {
    let half_mb = if pledge.vram_mb > 0 {
        u64::from(pledge.vram_mb) / 2
    } else if pledge.ram_mb > 0 {
        u64::from(pledge.ram_mb) / 2
    } else {
        return compute_plane::cache::DEFAULT_MAX_KV_CACHE_BYTES;
    };
    half_mb.max(256).saturating_mul(1024 * 1024)
}

/// Resolve usable GPU VRAM in MiB, unifying `pledge.vram_mb` with `--vram-budget-mb`
/// without ever exceeding the clamped `pledge.vram_mb` when GPU VRAM is pledged.
pub(super) fn effective_usable_vram_mb(pledge: &ResourcePledge, config: &Config) -> u32 {
    match config.vram_budget_mb {
        Some(req) if pledge.vram_mb > 0 => req.min(pledge.vram_mb),
        Some(req) => req,
        None => pledge.vram_mb,
    }
}

/// Derive a safe resident KV-cache byte budget after subtracting loaded weight VRAM,
/// activation workspace reserve, and any 2-slot offload staging ring.
pub(super) fn derive_max_kv_cache_bytes_with_budget(
    pledge: &ResourcePledge,
    config: &Config,
    weight_vram_bytes: u64,
    workspace_reserve_bytes: u64,
    staging_ring_bytes: u64,
) -> u64 {
    let usable_vram_mb = effective_usable_vram_mb(pledge, config);
    if usable_vram_mb > 0 {
        let usable_vram_bytes = u64::from(usable_vram_mb).saturating_mul(1024 * 1024);
        let overhead = weight_vram_bytes
            .saturating_add(workspace_reserve_bytes)
            .saturating_add(staging_ring_bytes);
        if overhead > 0 {
            let remaining = usable_vram_bytes.saturating_sub(overhead);
            return match config.kv_vram_reserve_mb {
                Some(reserve_mb) => {
                    remaining.min(u64::from(reserve_mb).saturating_mul(1024 * 1024))
                }
                None => remaining,
            };
        }
        let default_half = (usable_vram_bytes / 2)
            .max(256 * 1024 * 1024)
            .min(usable_vram_bytes);
        return match config.kv_vram_reserve_mb {
            Some(reserve_mb) => default_half.min(u64::from(reserve_mb).saturating_mul(1024 * 1024)),
            None => default_half,
        };
    }
    derive_max_kv_cache_bytes(pledge)
}

/// Default VRAM pledge (in GB) when `cuda` or `metal` kernels are compiled and
/// neither `node-profile.json` nor `--contribute-vram-gb` was provided.
///
/// Reserves `350 MB` display headroom on discrete GPUs and floors to whole GBs.
pub fn default_gpu_vram_pledge_gb(
    profile: &HardwareProfile,
    gpu_backend_compiled: bool,
) -> Option<f64> {
    default_gpu_vram_pledge_gb_for_indices(profile, gpu_backend_compiled, None)
}

/// Scoped variant of [`default_gpu_vram_pledge_gb`] that restricts free-VRAM
/// accounting to `--gpu-index` when provided (or the primary selected GPU on
/// multi-GPU hosts) instead of summing across all detected GPUs.
pub fn default_gpu_vram_pledge_gb_for_indices(
    profile: &HardwareProfile,
    gpu_backend_compiled: bool,
    gpu_indices: Option<&[usize]>,
) -> Option<f64> {
    if !gpu_backend_compiled {
        return None;
    }
    let free_vram_mb: u32 = match gpu_indices {
        Some(indices) if !indices.is_empty() => indices
            .iter()
            .filter_map(|&idx| profile.gpus.get(idx))
            .filter(|g| !g.unified_memory)
            .fold(0u32, |acc, g| acc.saturating_add(g.vram_free_mb)),
        _ if profile.gpus.len() > 1 => profile
            .gpus
            .iter()
            .filter(|g| !g.unified_memory)
            .map(|g| g.vram_free_mb)
            .max()
            .unwrap_or(0),
        _ => profile.free_vram_mb(),
    };
    let usable_mb = free_vram_mb.saturating_sub(compute_plane::offload::GPU_DISPLAY_RESERVE_MB);
    let whole_gb = usable_mb / 1024;
    (whole_gb >= 1).then(|| f64::from(whole_gb))
}

/// Inspect sibling `config.json` beside `tokenizer_path` (file or directory) and parse positive `num_hidden_layers`.
pub fn infer_total_layers_from_sibling_config(tokenizer_path: &std::path::Path) -> Option<u16> {
    let config_path = if tokenizer_path.is_dir() {
        tokenizer_path.join("config.json")
    } else {
        tokenizer_path.parent()?.join("config.json")
    };
    let raw = std::fs::read_to_string(config_path).ok()?;
    let parsed: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let layers = parsed.get("num_hidden_layers")?.as_u64()?;
    u16::try_from(layers).ok().filter(|&n| n > 0)
}

pub(super) fn fallback_total_layers(config: &Config) -> u16 {
    if let Some(total) = config.total_layers {
        return total;
    }
    if config.candle_model.is_none() && config.hf_model.is_none() && config.model_path.is_none() {
        if let Some(inferred) = config
            .tokenizer_path
            .as_deref()
            .and_then(infer_total_layers_from_sibling_config)
        {
            return inferred;
        }
    }
    if config.serve_http
        || config.mode == NodeMode::Client
        || (config.is_modelless_without_explicit_layers()
            && !config.bootstrap_peers.is_empty()
            && config.layers.is_none())
    {
        return UNKNOWN_TOTAL_LAYERS;
    }
    if config.mode.hosts_layers() {
        DEFAULT_TOTAL_LAYERS
    } else {
        UNKNOWN_TOTAL_LAYERS
    }
}

pub(super) fn candle_device_preference(
    pledge: &ResourcePledge,
    config: &Config,
) -> CandleDevicePreference {
    candle_device_preference_with_visible_ordinal(pledge, config, None)
}

/// Resolve [`CandleDevicePreference`] using an explicit `visible_cuda_ordinal` when
/// `CUDA_VISIBLE_DEVICES` remaps `--gpu-index` (PCI ordinal) to a different process ordinal.
pub(super) fn candle_device_preference_with_visible_ordinal(
    pledge: &ResourcePledge,
    config: &Config,
    visible_cuda_ordinal: Option<usize>,
) -> CandleDevicePreference {
    if pledge.vram_mb == 0 {
        CandleDevicePreference::Cpu
    } else if !config.supervisor_child {
        if let Some(ordinal) = visible_cuda_ordinal {
            CandleDevicePreference::CudaOrdinal {
                ordinal,
                max_vram_mb: pledge.vram_mb,
            }
        } else if let Some([ordinal]) = config.gpu_index.as_deref() {
            CandleDevicePreference::CudaOrdinal {
                ordinal: *ordinal,
                max_vram_mb: pledge.vram_mb,
            }
        } else {
            CandleDevicePreference::Auto {
                max_vram_mb: pledge.vram_mb,
            }
        }
    } else {
        CandleDevicePreference::Auto {
            max_vram_mb: pledge.vram_mb,
        }
    }
}

/// Select the best CUDA ordinal when `gpu_count > 1` and `--gpu-index` was omitted,
/// logging a one-line hint showing how to start a second worker on the other GPU.
pub(super) fn select_default_cuda_ordinal(
    profile: &HardwareProfile,
    config: &Config,
) -> Option<usize> {
    if let Some([ordinal]) = config.gpu_index.as_deref() {
        return Some(*ordinal);
    }
    if profile.gpus.len() > 1 && !config.supervisor_child {
        let best = profile
            .gpus
            .iter()
            .enumerate()
            .max_by_key(|(idx, g)| (g.vram_free_mb, std::cmp::Reverse(*idx)))
            .map(|(idx, _)| idx)?;
        let other = (0..profile.gpus.len()).find(|&i| i != best).unwrap_or(1);
        info!(
            selected_gpu = best,
            gpu_count = profile.gpus.len(),
            "detected {} CUDA GPUs; auto-selected --gpu-index {best} (most free VRAM). Start a second worker with `--gpu-index {other}`",
            profile.gpus.len()
        );
        return Some(best);
    }
    if profile.gpus.len() == 1 {
        return Some(0);
    }
    None
}

/// Build [`protocol::WorkerHardwareTelemetry`] enriched with normalized GPU topology and
/// optional startup micro-calibration metrics.
pub(super) fn build_worker_hardware_telemetry_with_topology(
    profile: &HardwareProfile,
    pledge: &ResourcePledge,
    config: &Config,
    resolved_target: Option<&ResolvedGpuTarget>,
    calibration: Option<&crate::gpu_topology::CalibrationMetrics>,
) -> protocol::WorkerHardwareTelemetry {
    let selected_ordinal = resolved_target
        .map(|t| t.pci_ordinal)
        .or_else(|| select_default_cuda_ordinal(profile, config));
    let selected_gpu = selected_ordinal.and_then(|i| profile.gpus.get(i));
    let is_cuda = cfg!(feature = "cuda")
        && pledge.vram_mb > 0
        && (resolved_target.is_some() || selected_gpu.is_some());
    let vram_usable_mb = effective_usable_vram_mb(pledge, config);
    let ram_total_mb = profile.total_ram_mb;
    let ram_free_mb = profile.available_ram_mb;
    let ram_usable_mb = pledge.ram_mb;
    protocol::WorkerHardwareTelemetry {
        backend: if is_cuda || pledge.vram_mb > 0 {
            "cuda".to_string()
        } else {
            "cpu".to_string()
        },
        gpu_name: resolved_target
            .map(|t| t.name.clone())
            .or_else(|| selected_gpu.map(|g| g.name.clone())),
        gpu_ordinal: selected_ordinal.and_then(|i| u32::try_from(i).ok()),
        gpu_count: u32::try_from(profile.gpus.len()).unwrap_or(0),
        vram_total_mb: resolved_target
            .map(|t| t.total_vram_mb)
            .unwrap_or_else(|| selected_gpu.map_or(pledge.vram_mb, |g| g.vram_total_mb)),
        vram_free_mb: resolved_target
            .map(|t| t.free_vram_mb)
            .unwrap_or_else(|| selected_gpu.map_or(pledge.vram_mb, |g| g.vram_free_mb)),
        vram_usable_mb,
        ram_total_mb,
        ram_free_mb,
        ram_usable_mb,
        cpu_cores: profile.cpu_cores,
        pcie_h2d_gbps: config.pcie_h2d_gbps.unwrap_or(6.5) as f32,
        spillover_override: config
            .spillover_policy_explicit
            .then_some(config.spillover_policy),
        ram_offload_override_mb: (config.ram_offload_mb > 0)
            .then_some(u64::from(config.ram_offload_mb)),
        gpu_uuid: resolved_target
            .filter(|t| !t.uuid.is_empty())
            .map(|t| t.uuid.clone()),
        pci_bus_id: resolved_target
            .filter(|t| !t.pci_bus_id.is_empty())
            .map(|t| t.pci_bus_id.clone()),
        visible_cuda_ordinal: resolved_target
            .and_then(|t| u32::try_from(t.visible_cuda_ordinal).ok()),
        sm_arch: resolved_target.filter(|t| t.sm_arch > 0).map(|t| t.sm_arch),
        calibrated_mem_bw_gbps: calibration.map(|c| c.mem_bw_gbps),
        calibrated_gemv_gflops: calibration.map(|c| c.gemv_gflops),
        calibrated_tok_s: None,
        p_state_tag: calibration.map(|c| c.p_state_tag.clone()),
    }
}

pub(super) async fn read_cluster_secret_from_file(path: &std::path::Path) -> Result<String> {
    let path_owned = path.to_path_buf();
    let trimmed = tokio::task::spawn_blocking(move || std::fs::read_to_string(path_owned))
        .await
        .context("cluster secret file read task failed")?
        .context("reading cluster secret file")
        .map(|s| s.trim().to_string())?;
    if trimmed.is_empty() {
        bail!("--cluster-secret-file {} is empty", path.display());
    }
    if crate::orchestrator::scanner::is_placeholder_secret(&trimmed) {
        bail!(
            "--cluster-secret-file {} contains a placeholder secret; replace it with a 256-bit random value",
            path.display()
        );
    }
    Ok(trimmed)
}

/// Synchronously read and validate a bearer API key from `--api-key-file`.
pub fn read_api_key_file_sync(path: &std::path::Path) -> Result<String> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading --api-key-file {}", path.display()))?;
    let trimmed = raw.trim().to_string();
    if trimmed.is_empty() {
        bail!("--api-key-file {} is empty", path.display());
    }
    if crate::orchestrator::scanner::is_placeholder_secret(&trimmed) {
        bail!(
            "--api-key-file {} contains a placeholder secret; replace it with a 256-bit random value",
            path.display()
        );
    }
    Ok(trimmed)
}

pub(super) async fn read_api_key_from_file(path: &std::path::Path) -> Result<String> {
    let path_owned = path.to_path_buf();
    tokio::task::spawn_blocking(move || read_api_key_file_sync(&path_owned))
        .await
        .context("api key file read task failed")?
}

pub(super) async fn read_allowed_peers_from_file(
    path: &std::path::Path,
) -> Result<HashSet<String>> {
    let path = path.to_path_buf();
    let text = tokio::task::spawn_blocking(move || std::fs::read_to_string(path))
        .await
        .context("allowlist file read task failed")?
        .context("reading allowlist file")?;
    Ok(control_plane::parse_allowed_peers_text(&text))
}

pub(super) fn derive_cluster_secret_key(secret: &str) -> [u8; 32] {
    use sha2::Digest;

    let mut hasher = sha2::Sha256::new();
    hasher.update(secret.as_bytes());
    hasher.finalize().into()
}

pub(super) fn draft_model_load_security(
    config: &Config,
    draft_path: &std::path::Path,
) -> ModelLoadSecurity {
    let containment_root = config.hf_cache_dir.clone().or_else(|| {
        if draft_path.is_dir() {
            Some(draft_path.to_path_buf())
        } else {
            draft_path.parent().map(std::path::Path::to_path_buf)
        }
    });
    ModelLoadSecurity {
        allow_symlinks: config.allow_model_symlinks,
        containment_root,
        require_checksums: config.require_model_checksums,
        gguf_storage_mode: if config.no_mmap {
            compute_plane::GgufStorageMode::PureSafeReader
        } else {
            compute_plane::GgufStorageMode::AuditedMmap
        },
    }
}

pub(super) fn model_load_security(config: &Config) -> ModelLoadSecurity {
    let containment_root = config.hf_cache_dir.clone().or_else(|| {
        config.candle_model.as_deref().and_then(|p| {
            if p.is_dir() {
                Some(p.to_path_buf())
            } else {
                p.parent().map(std::path::Path::to_path_buf)
            }
        })
    });
    ModelLoadSecurity {
        allow_symlinks: config.allow_model_symlinks,
        containment_root,
        require_checksums: config.require_model_checksums,
        gguf_storage_mode: if config.no_mmap {
            compute_plane::GgufStorageMode::PureSafeReader
        } else {
            compute_plane::GgufStorageMode::AuditedMmap
        },
    }
}

pub(super) fn resolve_moe_cpu_cache_bytes(config: &Config, pledge_ram_mb: u32) -> u64 {
    if let Some(mb) = config.moe.cpu_cache_mb {
        return mb.saturating_mul(1024 * 1024);
    }
    let sys = sysinfo::System::new_with_specifics(
        sysinfo::RefreshKind::nothing().with_memory(sysinfo::MemoryRefreshKind::everything()),
    );
    let avail_bytes = sys.available_memory();
    let base_bytes = if avail_bytes > 0 {
        avail_bytes
    } else {
        u64::from(pledge_ram_mb).saturating_mul(1024 * 1024)
    };
    let eight_gib = 8u64 * 1024 * 1024 * 1024;
    let one_gib = 1024u64 * 1024 * 1024;
    if base_bytes >= one_gib {
        (base_bytes / 3).clamp(256 * 1024 * 1024, eight_gib)
    } else {
        base_bytes / 4
    }
}

pub(super) async fn build_engine(
    config: &Config,
    pledge: &ResourcePledge,
    tokenizer: &Arc<dyn SwarmTokenizer>,
) -> Result<BuiltEngine> {
    if let Some(path) = &config.candle_model {
        let file = path.clone();
        let preference = candle_device_preference(pledge, config);
        let security = model_load_security(config);
        let kv_quant = config.kv_quant;
        let lora_cache_mb = config.lora_cache_mb;
        let cpu_auto_tq = pledge.vram_mb == 0 && config.vram_budget_mb.unwrap_or(0) == 0;
        let usable_vram_mb = effective_usable_vram_mb(pledge, config);
        let usable_vram_bytes = u64::from(usable_vram_mb).saturating_mul(1024 * 1024);
        let ram_offload_bytes = u64::from(config.ram_offload_mb).saturating_mul(1024 * 1024);
        let configure_vram_budget =
            config.vram_budget_mb.is_some() || config.ram_offload_mb > 0 || usable_vram_bytes > 0;
        let pledge_clone = *pledge;
        let config_clone = config.clone();
        let tok_ref = tokenizer.clone();
        // Reading headers and parsing config is blocking file I/O.
        let open_res = tokio::task::spawn_blocking(move || {
            CandleSliceBackend::from_file_with_security(&file, preference, &security).map(|b| {
                let profile = b.memory_profile();
                let est_slice_layers =
                    u64::from(b.n_layers().min(config_clone.max_slice_layers.max(1)));
                let est_weights = est_slice_layers.saturating_mul(profile.per_layer_weight_bytes);
                let staging_ring = if ram_offload_bytes > 0 && est_weights > usable_vram_bytes {
                    2u64.saturating_mul(profile.per_layer_weight_bytes)
                } else {
                    0
                };
                let max_kv_bytes = derive_max_kv_cache_bytes_with_budget(
                    &pledge_clone,
                    &config_clone,
                    est_weights.min(usable_vram_bytes),
                    compute_plane::offload::DEFAULT_WORKSPACE_RESERVE_BYTES,
                    staging_ring,
                )
                .max(1);
                let mut b = b
                    .with_kv_quant_mode(kv_quant)
                    .with_kv_cache_dtypes(config_clone.cache_type_k, config_clone.cache_type_v)
                    .with_ram_constrained_auto(cpu_auto_tq)
                    .with_lora_cache_mb(lora_cache_mb)
                    .with_max_kv_cache_bytes(max_kv_bytes)
                    .with_ram_offload_bytes(ram_offload_bytes)
                    .with_offload_mode(config_clone.offload_mode)
                    .with_offload_ring_slots(config_clone.offload_ring_slots)
                    .with_moe_split_mode(config_clone.moe.split_mode)
                    .with_moe_cpu_repack(config_clone.moe.cpu_repack)
                    .with_moe_expert_replicas(config_clone.moe.expert_replicas)
                    .with_moe_activation_decay(config_clone.moe.activation_decay)
                    .with_moe_max_migration_bytes(
                        config_clone
                            .moe
                            .max_migration_bytes()
                            .unwrap_or(512 * 1024 * 1024),
                    )
                    .with_moe_cpu_cache_bytes(resolve_moe_cpu_cache_bytes(
                        &config_clone,
                        pledge_clone.ram_mb,
                    ))
                    .with_tokenizer(tok_ref.as_ref());
                if let Some(max_staging_mb) = config_clone.offload_max_staging_mb {
                    b = b.with_offload_max_staging_mb(max_staging_mb);
                }
                if let Some(pcie_gbps) = config_clone.pcie_h2d_gbps {
                    b = b.with_pcie_h2d_gbps(pcie_gbps);
                }
                if configure_vram_budget {
                    b = b.with_usable_vram_bytes(usable_vram_bytes);
                }
                b
            })
        })
        .await
        .context("candle model loading task panicked")?;
        let backend = match open_res {
            Ok(backend) => backend,
            Err(_err)
                if config.p2p_weights && path.is_dir() && path.join("config.json").is_file() =>
            {
                let cfg_path = path.join("config.json");
                let text = tokio::fs::read_to_string(&cfg_path)
                    .await
                    .with_context(|| format!("reading {}", cfg_path.display()))?;
                let cfg = compute_plane::CandleConfig::from_hf_json(&text)
                    .map_err(|e| anyhow::anyhow!(e.to_string()))?;
                info!(
                    dir = %path.display(),
                    layers = cfg.n_layers,
                    vocab = cfg.vocab_size,
                    layer_mb = cfg.estimated_layer_mb(),
                    "candle metadata ready (shards will stream via --p2p-weights after layer assignment)"
                );
                return Ok(BuiltEngine {
                    engine: Box::new(MockBackend::new().with_reference_target()),
                    kind: EngineKind::Candle,
                    total_layers: cfg.n_layers,
                    answerer: None,
                    model_vocab: Some(cfg.vocab_size),
                    layer_mem_mb: Some(cfg.estimated_layer_mb()),
                    prefer_lan_fp16: cfg.hidden_size > 256,
                    max_context_len: Some(
                        u32::try_from(cfg.max_positions)
                            .unwrap_or(u32::MAX)
                            .min(protocol::MAX_WIRE_SEQ_LEN),
                    ),
                    cluster_model_spec: None,
                });
            }
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("opening candle model {}", path.display()));
            }
        };
        let cfg = backend.config();
        let profile = backend.memory_profile();
        let layer_mb = profile.estimated_layer_mb(cfg.max_positions);
        let prefer_lan_fp16 = cfg.hidden_size > 256;
        let max_context_len = u32::try_from(backend.max_context_len()).ok();
        let model_hash = config
            .hf_model
            .clone()
            .or_else(|| {
                path.file_name()
                    .and_then(|n| n.to_str())
                    .map(ToOwned::to_owned)
            })
            .unwrap_or_else(|| "swarm-auto".to_string());
        let cluster_model_spec = Some({
            let n = cfg.n_layers;
            let per_layer_pinned_bytes = (0..n)
                .map(|l| profile.hot_trunk_slice_bytes(l, l + 1))
                .collect();
            let per_layer_expert_bytes = (0..n)
                .map(|l| profile.cold_routed_experts_slice_bytes(l, l + 1))
                .collect();
            protocol::ClusterModelSpec {
                total_layers: n,
                tie_word_embeddings: profile.tail_head_bytes == 0,
                embed_bytes: profile.stage0_embedding_bytes,
                head_bytes: profile.tail_head_bytes,
                per_layer_pinned_bytes,
                per_layer_expert_bytes,
                kv_bytes_per_token_per_layer_fp16: profile.kv_bytes_per_token_per_layer,
                model_hash,
                // Shard-root pins are published by `Orchestrator` once the local shard
                // catalog has indexed the model directory.
                expected_shard_roots: Vec::new(),
            }
        });
        info!(
            layers = cfg.n_layers,
            hidden = cfg.hidden_size,
            vocab = cfg.vocab_size,
            layer_mb,
            "pure-Rust candle engine ready (weights load per layer slice)"
        );
        return Ok(BuiltEngine {
            total_layers: cfg.n_layers,
            model_vocab: Some(cfg.vocab_size),
            layer_mem_mb: Some(layer_mb),
            prefer_lan_fp16,
            engine: Box::new(backend),
            kind: EngineKind::Candle,
            answerer: None,
            max_context_len,
            cluster_model_spec,
        });
    }

    if let Some(repo_id) = &config.hf_model {
        let metadata = hf_fetch::prepare_model_metadata_with_options(
            repo_id,
            config.hf_cache_dir.as_deref(),
            hf_fetch::HfFetchOptions {
                revision: config.hf_revision.as_deref(),
                allow_symlinks: config.allow_model_symlinks,
                require_checksums: config.require_model_checksums,
                air_gapped: config.air_gapped,
                gguf_file: config.hf_gguf_file.as_deref(),
            },
        )
        .await
        .with_context(|| format!("preparing Hugging Face model metadata for {repo_id}"))?;
        info!(
            repo = %repo_id,
            cache = %metadata.cache_dir.display(),
            layers = metadata.total_layers,
            vocab = metadata.vocab_size,
            layer_mb = metadata.layer_mem_mb,
            "Hugging Face metadata ready (slice shards will download after layer assignment)"
        );
        return Ok(BuiltEngine {
            // Placeholder: replaced with a candle backend after layer assignment.
            engine: Box::new(MockBackend::new().with_reference_target()),
            kind: EngineKind::Candle,
            total_layers: metadata.total_layers,
            answerer: None,
            model_vocab: Some(metadata.vocab_size),
            layer_mem_mb: Some(metadata.layer_mem_mb),
            prefer_lan_fp16: true,
            max_context_len: None,
            cluster_model_spec: None,
        });
    }

    if let Some(path) = &config.model_path {
        #[cfg(feature = "llama-cpp")]
        {
            let mut llama = compute_plane::llama_backend::LlamaConfig::new(path);
            llama.n_gpu_layers = if pledge.vram_mb > 0 { 999 } else { 0 };
            let backend = compute_plane::LlamaCppBackend::load(llama)
                .await
                .with_context(|| format!("loading GGUF {}", path.display()))?;
            let total_layers = backend.n_layer();
            // The native backend verifies token ids but has no text generation.
            return Ok(BuiltEngine {
                engine: Box::new(backend),
                kind: EngineKind::WholeModel,
                total_layers,
                answerer: None,
                model_vocab: None,
                layer_mem_mb: None,
                prefer_lan_fp16: false,
                max_context_len: None,
                cluster_model_spec: None,
            });
        }
        #[cfg(not(feature = "llama-cpp"))]
        {
            let _ = pledge;
            bail!(
                "--model-path {} needs native GGUF support; rebuild with \
                 `cargo build --release --features llama-cpp`",
                path.display()
            );
        }
    }

    if let Some(url) = &config.local_runtime_url {
        let bridge_layers = fallback_total_layers(config);
        let bridge = LocalAiBridgeBackend::connect(BridgeConfig::new(url, bridge_layers))
            .await
            .with_context(|| format!("connecting to local runtime at {url}"))?;
        info!(
            kind = bridge.kind().name(),
            model = bridge.model(),
            "using local AI runtime"
        );
        // Only llama-server accepts and returns token ids, so only it can verify.
        let kind = if bridge.kind() == RuntimeKind::LlamaServer {
            EngineKind::WholeModel
        } else {
            warn!(
                "{} speaks text only and cannot serve distributed inference; this node will \
                 contribute embeddings / knowledge but host no layers",
                bridge.kind().name()
            );
            EngineKind::TextOnly
        };
        // A second handle on the same runtime: HTTP calls are independent, and
        // sub-queries should not queue behind the engine lock.
        let answerer: Arc<dyn QueryAnswerer> = Arc::new(
            LocalAiBridgeBackend::connect(BridgeConfig::new(url, bridge_layers))
                .await
                .with_context(|| format!("connecting to local runtime at {url}"))?,
        );
        return Ok(BuiltEngine {
            engine: Box::new(bridge),
            kind,
            total_layers: fallback_total_layers(config),
            answerer: Some(answerer),
            model_vocab: None,
            layer_mem_mb: None,
            prefer_lan_fp16: false,
            max_context_len: None,
            cluster_model_spec: None,
        });
    }

    info!("no --model-path or --local-runtime-url: using MockBackend");
    let answerer = if config.mode.hosts_layers()
        && !config.serve_http
        && tokenizer.chat_prompt_format() == compute_plane::ChatPromptFormat::Plain
    {
        Some(Arc::new(MockBackend::new()) as Arc<dyn QueryAnswerer>)
    } else {
        None
    };
    Ok(BuiltEngine {
        engine: Box::new(
            MockBackend::new()
                .with_reference_target()
                .with_tokenizer(tokenizer.clone()),
        ),
        kind: EngineKind::Mock,
        total_layers: fallback_total_layers(config),
        // Mock echo answerer is restricted to offline non-HTTP Plain Mock nodes;
        // gateways and real-tokenizer nodes dispatch via PipelineFallbackAnswerer.
        answerer,
        model_vocab: None,
        layer_mem_mb: None,
        prefer_lan_fp16: false,
        max_context_len: None,
        cluster_model_spec: None,
    })
}

/// The local draft model for speculative decoding: the configured runtime
/// when it can draft token ids, otherwise the deterministic mock.
pub(super) async fn build_drafter(
    config: &Config,
    tokenizer: &dyn SwarmTokenizer,
) -> Result<Arc<dyn DraftGenerator>> {
    if let (Some(path), true) = (&config.candle_draft_model, config.mode.drives_queries()) {
        let file = path.clone();
        let draft_security = draft_model_load_security(config, path);
        let drafter = tokio::task::spawn_blocking(move || {
            CandleDrafter::from_file_with_security(&file, &draft_security)
        })
        .await
        .context("draft model loading task panicked")?
        .with_context(|| format!("loading the candle draft model {}", path.display()))?;
        if tokenizer.vocab_size() > drafter.vocab_size() {
            bail!(
                "the draft model has {} vocabulary rows but the tokenizer has {} ids; \
                 they must share a vocabulary",
                drafter.vocab_size(),
                tokenizer.vocab_size()
            );
        }
        let mut drafter = drafter
            .with_stop_tokens(tokenizer.stop_token_ids())
            .with_repetition_penalty(1.1)
            .with_tokenizer(tokenizer);
        if config.specu_progressive {
            drafter = drafter.with_min_draft_prob(config.specu_min_draft_prob);
        }
        info!(model = %path.display(), "drafting locally with a pure-Rust candle model");
        return Ok(Arc::new(drafter));
    }
    if config.mode.drives_queries() {
        if let Some(url) = &config.local_runtime_url {
            let mut bridge_config = BridgeConfig::new(url, fallback_total_layers(config));
            if let Some(model) = &config.draft_model {
                bridge_config = bridge_config.with_model(model);
            }
            let bridge = LocalAiBridgeBackend::connect(bridge_config)
                .await
                .with_context(|| format!("connecting the draft model at {url}"))?;
            if bridge.kind() == RuntimeKind::LlamaServer {
                info!(model = bridge.model(), "drafting locally with llama-server");
                return Ok(Arc::new(bridge));
            }
            warn!(
                "{} returns text, not token ids, so its drafts cannot be verified against the \
                 swarm's vocabulary; using the deterministic mock drafter instead",
                bridge.kind().name()
            );
        }
    }
    Ok(Arc::new(MockBackend::new().with_draft_miss_every(4)))
}

impl Orchestrator {
    /// Load `--tokenizer-path` (or auto-discovered `tokenizer.json` beside `--candle-model`
    /// or `--candle-draft-model`, falling back to the byte-level tokenizer) off the runtime.
    pub(super) async fn load_tokenizer(config: &Config) -> Result<Arc<dyn SwarmTokenizer>> {
        let explicit = config.tokenizer_path.clone();
        let candle_hint = config.candle_model.clone();
        let draft_hint = config.candle_draft_model.clone();
        let tok_security = ModelLoadSecurity {
            allow_symlinks: config.allow_model_symlinks,
            containment_root: config.hf_cache_dir.clone(),
            require_checksums: config.require_model_checksums,
            gguf_storage_mode: if config.no_mmap {
                compute_plane::GgufStorageMode::PureSafeReader
            } else {
                compute_plane::GgufStorageMode::AuditedMmap
            },
        };
        let (tokenizer, used_custom) = tokio::task::spawn_blocking(move || {
            let resolve_adjacent = |model_path: &std::path::Path| -> Option<std::path::PathBuf> {
                let candidate = if model_path.is_dir() {
                    model_path.join("tokenizer.json")
                } else {
                    model_path.parent()?.join("tokenizer.json")
                };
                std::fs::symlink_metadata(&candidate)
                    .is_ok()
                    .then_some(candidate)
            };
            let resolved = explicit
                .or_else(|| candle_hint.as_deref().and_then(resolve_adjacent))
                .or_else(|| draft_hint.as_deref().and_then(resolve_adjacent));
            if resolved.is_some() {
                return load_tokenizer_with_security(resolved.as_deref(), &tok_security)
                    .map(|t| (t, true));
            }
            if let Some(gguf_candidate) = candle_hint.as_deref().filter(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            }) {
                if let Ok(embedded) = compute_plane::GgufEmbeddedTokenizer::from_gguf_path(
                    gguf_candidate,
                    &tok_security,
                ) {
                    let arc: Arc<dyn SwarmTokenizer> = Arc::new(embedded);
                    return Ok((arc, true));
                }
            }
            load_tokenizer_with_security(None, &tok_security).map(|t| (t, false))
        })
        .await
        .context("tokenizer loading task panicked")?
        .context("loading the tokenizer")?;
        info!(
            vocab = tokenizer.vocab_size(),
            fingerprint = format!("{:#018x}", tokenizer.vocab_fingerprint()),
            custom = used_custom,
            "tokenizer ready"
        );
        Ok(tokenizer)
    }

    pub(super) async fn load_knowledge(
        config: &Config,
        embedder: &dyn EmbeddingProvider,
        answerer: Option<&Arc<dyn QueryAnswerer>>,
    ) -> Result<Option<Arc<KnowledgeState>>> {
        let contextual_enricher: Option<Arc<dyn ChunkEnricher>> = if config
            .rag_contextual_enrichment
        {
            answerer.map(|ans| {
                Arc::new(ContextualChunkEnricher::new(ans.clone(), 48)) as Arc<dyn ChunkEnricher>
            })
        } else {
            None
        };
        let Some(dir) = &config.knowledge_dir else {
            if !(config.serve_http || config.mode.hosts_layers()) {
                return Ok(None);
            }
            if let Some(data_dir) = &config.data_dir {
                let index_path = data_dir.join(rag::INDEX_FILE);
                let store = rag::load_or_create_store(&index_path, embedder).await?;
                let mut state = KnowledgeState::new(store)
                    .with_persistence_path(Some(index_path))
                    .with_private_corpus(config.rag_private);
                if let Some(enricher) = contextual_enricher {
                    state = state.with_enricher(enricher);
                }
                return Ok(Some(Arc::new(state)));
            }
            let dim = if embedder.id() == format!("hash-v1-{}", rag::HASH_EMBEDDING_DIM) {
                rag::HASH_EMBEDDING_DIM
            } else {
                let probe = embedder
                    .embed(&["dimension probe".to_string()])
                    .await
                    .context("probing embedding dimension for runtime knowledge store")?;
                probe
                    .first()
                    .map_or(rag::HASH_EMBEDDING_DIM, Vec::len)
                    .max(1)
            };
            let mut state = KnowledgeState::new(knowledge_plane::LocalVectorStore::new_turboquant(
                embedder.id(),
                dim,
            ))
            .with_private_corpus(config.rag_private);
            if let Some(enricher) = contextual_enricher {
                state = state.with_enricher(enricher);
            }
            return Ok(Some(Arc::new(state)));
        };
        let (store, report) =
            rag::ingest_directory_with_enricher(dir, embedder, contextual_enricher.as_deref())
                .await?;
        info!(
            dir = %dir.display(),
            indexed = report.files_indexed,
            unchanged = report.files_unchanged,
            removed = report.files_removed,
            chunks = store.len(),
            embedder = %embedder.id(),
            contextual = contextual_enricher.is_some(),
            "knowledge index ready"
        );
        let mut state = KnowledgeState::new(store)
            .with_persistence_path(Some(dir.join(rag::INDEX_FILE)))
            .with_private_corpus(config.rag_private);
        if let Some(enricher) = contextual_enricher {
            state = state.with_enricher(enricher);
        }
        Ok(Some(Arc::new(state)))
    }

    pub(super) async fn detect_environment(
        config: &Config,
    ) -> (
        HardwareProfile,
        ResourcePledge,
        Option<OwnedResourceLease>,
        Option<ResolvedGpuTarget>,
        Option<crate::gpu_topology::CalibrationMetrics>,
    ) {
        crate::gpu_topology::ensure_pci_bus_id_order_if_unset();
        const GPU_BACKEND_COMPILED: bool = cfg!(any(feature = "cuda", feature = "metal"));
        let probe = ProbeOptions {
            gpus: config.probe_environment,
            runtimes: config.probe_environment,
            runtime_timeout: Duration::from_millis(250),
        };
        let mut profile = profiler::detect(probe).await;
        let raw_gpus = if config.probe_environment {
            use crate::gpu_topology::GpuTopologyProbe as _;
            crate::gpu_topology::OsGpuTopologyProbe
                .probe_physical_gpus()
                .await
        } else {
            Vec::new()
        };
        let cuda_env = crate::gpu_topology::read_cuda_env();
        let resolved_gpu_target =
            resolve_gpu_target_from_topology(&profile, &raw_gpus, config, &cuda_env);
        let startup_calibration = None;
        let effective_cores =
            super::scanner::detect_effective_cpu_cores(profile.cpu_cores.max(1) as usize);
        profile.cpu_cores = u32::try_from(effective_cores)
            .unwrap_or(profile.cpu_cores)
            .max(1);
        let mem_probe = crate::resource_ledger::SysinfoHostMemoryProbe;
        let ledger = Arc::new(crate::resource_ledger::ResourceLedger::new(
            crate::resource_ledger::ResourceLedgerConfig::default(),
            Box::new(crate::resource_ledger::OsPidLivenessChecker),
        ));
        let model_file_mb = estimate_model_file_mb(config);
        let (pledge, lease) = detect_environment_with_ledger(
            &profile,
            config,
            GPU_BACKEND_COMPILED,
            &mem_probe,
            &ledger,
            model_file_mb,
        );
        info!("detected: {}", profile.summary());
        info!(
            ram_mb = pledge.ram_mb,
            vram_mb = pledge.vram_mb,
            "pledging resources"
        );

        if config.local_runtime_url.is_none() && config.model_path.is_none() {
            for runtime in &profile.runtimes {
                info!(
                    "found {} at {} (models: {}); pass --local-runtime-url {} to contribute through it",
                    runtime.kind.name(),
                    runtime.base_url,
                    runtime.models.join(", "),
                    runtime.base_url
                );
            }
        }
        if pledge.vram_mb == 0 && profile.gpus.iter().any(|g| !g.unified_memory) {
            info!("GPU detected; pass --contribute-vram-gb <N> to donate VRAM");
        }
        (
            profile,
            pledge,
            lease,
            resolved_gpu_target,
            startup_calibration,
        )
    }
}
