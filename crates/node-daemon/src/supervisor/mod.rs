//! Multi-GPU worker supervision: PCI-ordered GPU discovery, compute-capability
//! gating, VRAM-weighted layer partitioning, ephemeral UDP port allocation, and
//! child worker lifecycle management.

pub mod gpu_discovery;
pub mod partitioner;
pub mod port_alloc;
pub mod process;

#[cfg(test)]
mod tests;

use crate::cli::Config;
use crate::hf_fetch::{prepare_model_metadata_with_options, HfFetchOptions};
use crate::orchestrator::scanner::resolve_data_dir;
use anyhow::Result;
use compute_plane::CandleConfig;
use gpu_discovery::{
    ensure_explicit_gpus_supported, filter_visible_gpus, partition_supported_gpus,
    GpuDiscoveryProvider, NvidiaSmiDiscoveryProvider,
};
use partitioner::{
    default_vram_headroom_mb, plan_multi_gpu_slices_with_footprint, MultiGpuPartitionInput,
};
use port_alloc::allocate_worker_listen_addrs;
use process::{
    build_child_command_spec, run_supervised_workers, should_supervise_multi_gpu, TokioChildSpawner,
};
use protocol::LayerRange;
use std::net::SocketAddr;
use tokio::sync::watch;
use tracing::{info, warn};

/// Inspect local GPUs and, if multi-GPU `contribute` supervision applies, spawn
/// isolated per-GPU child workers and supervise them until `Ctrl+C`.
///
/// Returns `Ok(true)` if supervision ran and completed, or `Ok(false)` to fall
/// through to normal single-process `Orchestrator::start`.
pub async fn maybe_run_multi_gpu_supervisor(config: &Config) -> Result<bool> {
    const GPU_BACKEND_COMPILED: bool = cfg!(any(feature = "cuda", feature = "metal"));
    maybe_run_multi_gpu_supervisor_with_backend(config, GPU_BACKEND_COMPILED).await
}

/// Testable helper deciding whether a CPU-only build should skip multi-GPU spawning
/// and emit a `-cuda` binary hint when NVIDIA GPUs are present.
pub(crate) fn gate_cpu_only_multi_gpu(
    discovered: &[gpu_discovery::DiscoveredGpu],
    gpu_backend_compiled: bool,
) -> bool {
    if gpu_backend_compiled {
        return true;
    }
    if !discovered.is_empty() {
        warn!(
            gpu_count = discovered.len(),
            "NVIDIA GPU(s) detected, but this binary was compiled without CUDA/Metal support; skipping multi-GPU fan-out to avoid duplicate CPU workers. Download the '-cuda' release binary (or rebuild with --features cuda) to enable GPU acceleration."
        );
        eprintln!(
            "Note: {} NVIDIA GPU(s) detected on a CPU-only build; skipping multi-GPU fan-out. Use the '-cuda' release binary to enable GPU acceleration.",
            discovered.len()
        );
    }
    false
}

/// Testable entry point for multi-GPU supervision accepting `gpu_backend_compiled`.
pub async fn maybe_run_multi_gpu_supervisor_with_backend(
    config: &Config,
    gpu_backend_compiled: bool,
) -> Result<bool> {
    if config.supervisor_child
        || config.no_multi_gpu
        || !matches!(
            config.mode,
            crate::cli::NodeMode::SwarmNode | crate::cli::NodeMode::Hybrid
        )
    {
        return Ok(false);
    }

    let discovered = NvidiaSmiDiscoveryProvider.discover_nvidia_gpus().await;
    if discovered.is_empty() {
        return Ok(false);
    }
    if !gate_cpu_only_multi_gpu(&discovered, gpu_backend_compiled) {
        return Ok(false);
    }

    let cuda_visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let visible = filter_visible_gpus(
        &discovered,
        cuda_visible.as_deref(),
        config.gpu_index.as_deref(),
    )?;
    let (supported, skipped) =
        partition_supported_gpus(visible, compute_plane::HARMONY_CUDA_MIN_CC);
    ensure_explicit_gpus_supported(
        &skipped,
        config.gpu_index.as_deref(),
        compute_plane::HARMONY_CUDA_MIN_CC,
    )?;

    if !should_supervise_multi_gpu(config, supported.len()) {
        return Ok(false);
    }

    let headroom_mb = config
        .vram_headroom_mb
        .unwrap_or_else(default_vram_headroom_mb);
    let requested_range = config.layers.map(|(start, end)| LayerRange { start, end });
    let geometry = resolve_supervisor_model_geometry(config).await;
    let max_slice_layers = config
        .max_slice_layers_explicit
        .then_some(config.max_slice_layers);
    let assignments = plan_multi_gpu_slices_with_footprint(
        &MultiGpuPartitionInput {
            gpus: supported,
            headroom_mb,
            requested_range,
            layer_mem_mb: geometry.layer_mem_mb.or(Some(config.layer_mem_mb)),
            max_slice_layers,
            inferred_total_layers: geometry.total_layers,
            stage0_overhead_mb: geometry.stage0_overhead_mb,
            standalone_or_full_model_fit: geometry.total_layers.is_some(),
            ..Default::default()
        },
        &geometry.per_layer_weight_bytes_exact,
    )?;

    if assignments.len() < 2 {
        warn!(
            eligible = assignments.len(),
            "fewer than 2 GPUs have sufficient usable VRAM after headroom; falling back to single-process mode"
        );
        return Ok(false);
    }

    let base_listen: SocketAddr = config
        .listen_addr
        .parse()
        .unwrap_or_else(|_| SocketAddr::from(([0, 0, 0, 0], 7777)));
    let listen_addrs = allocate_worker_listen_addrs(base_listen, assignments.len())?;
    let base_data_dir = resolve_data_dir(config.data_dir.as_deref());

    println!(
        "\n=== Harmony Multi-GPU Supervisor ({} GPUs) ===",
        assignments.len()
    );
    let mut specs = Vec::with_capacity(assignments.len());
    let mut gpu0_bootstrap: Option<String> = None;
    for (idx, (assignment, listen_addr)) in assignments.iter().zip(listen_addrs).enumerate() {
        let mut spec =
            build_child_command_spec(config, assignment, listen_addr, &base_data_dir, idx > 0);
        let peer_id = control_plane::load_or_create_identity_dir(&spec.data_dir)?;
        if idx == 0
            && config.mode == crate::cli::NodeMode::Hybrid
            && config.bootstrap_peers.is_empty()
        {
            let dial_ip = if listen_addr.ip().is_unspecified() {
                std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST)
            } else {
                listen_addr.ip()
            };
            gpu0_bootstrap = Some(format!("{peer_id}@{dial_ip}:{}", listen_addr.port()));
        } else if idx > 0 {
            if let Some(ref boot) = gpu0_bootstrap {
                // Insert --bootstrap-peers before the trailing subcommand (`contribute`).
                let insert_pos = spec.args.len().saturating_sub(1);
                spec.args.insert(insert_pos, boot.clone());
                spec.args
                    .insert(insert_pos, "--bootstrap-peers".to_string());
            }
        }
        println!(
            "  gpu-{} ({}, sm_{}): sha256:{} -> {}",
            assignment.gpu.pci_ordinal,
            assignment.gpu.name,
            assignment.gpu.compute_cap,
            peer_id,
            listen_addr
        );
        specs.push(spec);
    }

    let spawner: std::sync::Arc<dyn process::ChildProcessSpawner> =
        std::sync::Arc::new(TokioChildSpawner::current_exe()?);
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    tokio::spawn(async move {
        let _ = tokio::signal::ctrl_c().await;
        info!("received Ctrl+C; shutting down supervised GPU workers");
        let _ = shutdown_tx.send(true);
    });

    run_supervised_workers(specs, spawner, shutdown_rx).await?;
    Ok(true)
}

#[derive(Debug, Clone, Default)]
pub(crate) struct SupervisorModelGeometry {
    pub total_layers: Option<u16>,
    pub layer_mem_mb: Option<u32>,
    pub stage0_overhead_mb: u32,
    pub per_layer_weight_bytes_exact: Vec<u64>,
}

pub(crate) async fn resolve_supervisor_model_geometry(config: &Config) -> SupervisorModelGeometry {
    let mut geometry = SupervisorModelGeometry {
        total_layers: config.total_layers,
        layer_mem_mb: None,
        stage0_overhead_mb: 0,
        per_layer_weight_bytes_exact: Vec::new(),
    };

    if let Some(candle_path) = &config.candle_model {
        let is_gguf_target = candle_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            || (candle_path.is_dir()
                && std::fs::read_dir(candle_path).ok().is_some_and(|rd| {
                    rd.filter_map(|e| e.ok()).any(|e| {
                        e.path()
                            .extension()
                            .and_then(|ext| ext.to_str())
                            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
                    })
                }));
        if is_gguf_target {
            let sec = compute_plane::ModelLoadSecurity {
                allow_symlinks: config.allow_model_symlinks,
                containment_root: config.hf_cache_dir.clone().or_else(|| {
                    if candle_path.is_dir() {
                        Some(candle_path.clone())
                    } else {
                        candle_path.parent().map(std::path::Path::to_path_buf)
                    }
                }),
                require_checksums: config.require_model_checksums,
                gguf_storage_mode: if config.no_mmap {
                    compute_plane::GgufStorageMode::PureSafeReader
                } else {
                    compute_plane::GgufStorageMode::AuditedMmap
                },
            };
            if let Ok((weights, cc)) =
                compute_plane::GgufShardedWeights::open_with_security(candle_path, &sec)
            {
                let profile = weights.memory_profile(&cc);
                geometry.total_layers = geometry.total_layers.or(Some(cc.n_layers));
                geometry.layer_mem_mb = Some(profile.estimated_layer_mb(cc.max_positions));
                geometry.stage0_overhead_mb =
                    u32::try_from(profile.stage0_embedding_bytes.div_ceil(1024 * 1024))
                        .unwrap_or(u32::MAX);
                geometry.per_layer_weight_bytes_exact = profile.per_layer_weight_bytes_exact;
                return geometry;
            }
        }
        let cfg_path = if candle_path.is_dir() {
            Some(candle_path.join("config.json"))
        } else {
            candle_path.parent().map(|p| p.join("config.json"))
        };
        if let Some(path) = cfg_path {
            if let Ok(raw) = tokio::fs::read_to_string(&path).await {
                if let Ok(cc) = CandleConfig::from_hf_json(&raw) {
                    geometry.total_layers = geometry.total_layers.or(Some(cc.n_layers));
                    geometry.layer_mem_mb = Some(cc.estimated_fp16_layer_mb());
                    geometry.stage0_overhead_mb = cc.estimated_stage0_extra_fp16_mb();
                    return geometry;
                }
            }
        }
    }

    if let Some(repo) = &config.hf_model {
        let opts = HfFetchOptions {
            revision: config.hf_revision.as_deref(),
            allow_symlinks: config.allow_model_symlinks,
            require_checksums: config.require_model_checksums,
            air_gapped: config.air_gapped,
            gguf_file: config.hf_gguf_file.as_deref(),
        };
        if let Ok(meta) =
            prepare_model_metadata_with_options(repo, config.hf_cache_dir.as_deref(), opts).await
        {
            geometry.total_layers = geometry.total_layers.or(Some(meta.total_layers));
            let cfg_path = meta.cache_dir.join("config.json");
            if let Ok(raw) = tokio::fs::read_to_string(&cfg_path).await {
                if let Ok(cc) = CandleConfig::from_hf_json(&raw) {
                    geometry.layer_mem_mb = Some(cc.estimated_fp16_layer_mb());
                    geometry.stage0_overhead_mb = cc.estimated_stage0_extra_fp16_mb();
                    return geometry;
                }
            }
            geometry.layer_mem_mb = Some(meta.layer_mem_mb);
        }
    }

    geometry
}
