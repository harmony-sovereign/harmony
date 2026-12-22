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
use crate::orchestrator::scanner::resolve_data_dir;
use anyhow::Result;
use gpu_discovery::{
    ensure_explicit_gpus_supported, filter_visible_gpus, partition_supported_gpus,
    GpuDiscoveryProvider, NvidiaSmiDiscoveryProvider,
};
use partitioner::{default_vram_headroom_mb, plan_multi_gpu_slices, MultiGpuPartitionInput};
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
    if config.supervisor_child || config.no_multi_gpu || config.mode != crate::cli::NodeMode::SwarmNode {
        return Ok(false);
    }

    let discovered = NvidiaSmiDiscoveryProvider.discover_nvidia_gpus().await;
    if discovered.is_empty() {
        return Ok(false);
    }

    let cuda_visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let visible = filter_visible_gpus(
        &discovered,
        cuda_visible.as_deref(),
        config.gpu_index.as_deref(),
    )?;
    let (supported, skipped) = partition_supported_gpus(visible, compute_plane::HARMONY_CUDA_MIN_CC);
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
    let requested_range = config
        .layers
        .map(|(start, end)| LayerRange { start, end });
    let assignments = plan_multi_gpu_slices(&MultiGpuPartitionInput {
        gpus: supported,
        headroom_mb,
        requested_range,
        layer_mem_mb: Some(config.layer_mem_mb),
        max_slice_layers: Some(config.max_slice_layers),
    });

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
    for (idx, (assignment, listen_addr)) in assignments.iter().zip(listen_addrs).enumerate() {
        let spec = build_child_command_spec(
            config,
            assignment,
            listen_addr,
            &base_data_dir,
            idx > 0,
        );
        let id_path = spec.data_dir.join("node-identity.key");
        if let Ok(peer_id) = control_plane::load_or_create_identity_file(&id_path) {
            println!(
                "  gpu-{} ({}, sm_{}): sha256:{} -> {}",
                assignment.gpu.pci_ordinal,
                assignment.gpu.name,
                assignment.gpu.compute_cap,
                peer_id,
                listen_addr
            );
        }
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
