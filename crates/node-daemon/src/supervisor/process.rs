//! Child-process multi-GPU supervisor lifecycle: isolated `gpu-<N>/` state,
//! shared `--hf-cache-dir`, `Ctrl+C` shutdown propagation, and bounded crash backoff.

use super::partitioner::GpuWorkerAssignment;
use crate::cli::{Config, NodeMode};
use anyhow::Result;
use async_trait::async_trait;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::watch;
use tokio::time::{sleep, timeout, Instant};
use tracing::{error, info, warn};

const INITIAL_BACKOFF: Duration = Duration::from_secs(1);
const MAX_BACKOFF: Duration = Duration::from_secs(30);
const HEALTHY_UPTIME_RESET: Duration = Duration::from_secs(60);
const MAX_CONSECUTIVE_RAPID_CRASHES: u32 = 5;
const GRACEFUL_SHUTDOWN_WAIT: Duration = Duration::from_secs(5);

#[derive(Clone)]
pub struct ChildCommandSpec {
    pub gpu_ordinal: usize,
    pub gpu_name: String,
    pub data_dir: PathBuf,
    pub listen_addr: SocketAddr,
    pub args: Vec<String>,
    pub env: Vec<(String, zeroize::Zeroizing<String>)>,
}

impl std::fmt::Debug for ChildCommandSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let redacted_env: Vec<(&str, &str)> = self
            .env
            .iter()
            .map(|(k, v)| {
                let val = if k.contains("SECRET") || k.contains("KEY") || k.contains("TOKEN") {
                    "[REDACTED]"
                } else {
                    v.as_str()
                };
                (k.as_str(), val)
            })
            .collect();
        f.debug_struct("ChildCommandSpec")
            .field("gpu_ordinal", &self.gpu_ordinal)
            .field("gpu_name", &self.gpu_name)
            .field("data_dir", &self.data_dir)
            .field("listen_addr", &self.listen_addr)
            .field("args", &self.args)
            .field("env", &redacted_env)
            .finish()
    }
}

#[async_trait]
pub trait ManagedChild: Send {
    fn id(&self) -> Option<u32>;
    async fn wait(&mut self) -> Result<ExitStatus>;
    async fn kill(&mut self) -> Result<()>;
}

#[async_trait]
pub trait ChildProcessSpawner: Send + Sync {
    async fn spawn(&self, spec: &ChildCommandSpec) -> Result<Box<dyn ManagedChild>>;
}

pub struct TokioChildSpawner {
    exe_path: PathBuf,
}

impl TokioChildSpawner {
    pub fn current_exe() -> Result<Self> {
        Ok(Self {
            exe_path: std::env::current_exe()?,
        })
    }
}

struct TokioManagedChild {
    child: Child,
}

#[async_trait]
impl ManagedChild for TokioManagedChild {
    fn id(&self) -> Option<u32> {
        self.child.id()
    }

    async fn wait(&mut self) -> Result<ExitStatus> {
        Ok(self.child.wait().await?)
    }

    async fn kill(&mut self) -> Result<()> {
        self.child.kill().await?;
        Ok(())
    }
}

#[async_trait]
impl ChildProcessSpawner for TokioChildSpawner {
    async fn spawn(&self, spec: &ChildCommandSpec) -> Result<Box<dyn ManagedChild>> {
        let mut cmd = Command::new(&self.exe_path);
        cmd.args(&spec.args)
            .kill_on_drop(true)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for (k, v) in &spec.env {
            cmd.env(k, v.as_str());
        }

        let mut child = cmd.spawn()?;
        let tag = format!(
            "[gpu-{} | {}]",
            spec.gpu_ordinal,
            short_gpu_label(&spec.gpu_name)
        );
        if let Some(stdout) = child.stdout.take() {
            let tag_out = tag.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stdout).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    println!("{tag_out} {line}");
                }
            });
        }
        if let Some(stderr) = child.stderr.take() {
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    eprintln!("{tag} {line}");
                }
            });
        }
        Ok(Box::new(TokioManagedChild { child }))
    }
}

fn short_gpu_label(name: &str) -> &str {
    name.strip_prefix("NVIDIA GeForce ")
        .or_else(|| name.strip_prefix("NVIDIA "))
        .unwrap_or(name)
}

pub fn should_supervise_multi_gpu(config: &Config, eligible_gpu_count: usize) -> bool {
    matches!(config.mode, NodeMode::SwarmNode | NodeMode::Hybrid)
        && !config.supervisor_child
        && !config.no_multi_gpu
        && eligible_gpu_count >= 2
}

pub fn build_child_command_spec(
    config: &Config,
    assignment: &GpuWorkerAssignment,
    listen_addr: SocketAddr,
    base_data_dir: &Path,
    is_secondary_worker: bool,
) -> ChildCommandSpec {
    let gpu_idx = assignment.gpu.pci_ordinal;
    let data_dir = base_data_dir.join(format!("gpu-{gpu_idx}"));

    let child_max_slice = if config.max_slice_layers_explicit {
        config.max_slice_layers
    } else {
        assignment
            .assigned_layers
            .map_or(config.max_slice_layers, |r| {
                (r.end - r.start).max(config.max_slice_layers)
            })
    };

    let mut args = vec![
        "--supervisor-child".to_string(),
        "--data-dir".to_string(),
        data_dir.display().to_string(),
        "--listen-addr".to_string(),
        listen_addr.to_string(),
        "--contribute-vram-gb".to_string(),
        format!("{:.3}", assignment.vram_pledge_gb),
        "--mtu-upper-bound".to_string(),
        config.mtu_upper_bound.to_string(),
        "--max-slice-layers".to_string(),
        child_max_slice.to_string(),
        "--layer-mem-mb".to_string(),
        config.layer_mem_mb.to_string(),
        "--kv-quant".to_string(),
        config.kv_quant.as_str().to_string(),
    ];

    if config.wire_quant_explicit {
        args.push("--wire-quant".to_string());
        args.push(config.wire_quant_mode.canonical_wire_label().to_string());
    }
    if config.wire_dtype_explicit {
        args.push("--wire-dtype".to_string());
        args.push(config.wire_dtype.as_str().to_string());
    }
    if config.spillover_policy_explicit {
        args.push("--spillover-policy".to_string());
        args.push(config.spillover_policy.as_str().to_string());
    }
    if let Some(stages) = config.force_pipeline_stages {
        args.push("--force-pipeline-stages".to_string());
        args.push(stages.to_string());
    }
    for seed in &config.dns_seed {
        args.push("--dns-seed".to_string());
        args.push(seed.clone());
    }
    if let Some(path) = &config.allowed_peers_file {
        args.push("--allowed-peers-file".to_string());
        args.push(path.display().to_string());
    }

    if let Some(range) = assignment.assigned_layers {
        args.push("--layers".to_string());
        args.push(format!("{}-{}", range.start, range.end));
    } else {
        args.push("--layers".to_string());
        args.push("auto".to_string());
    }

    if let Some(cache) = &config.hf_cache_dir {
        args.push("--hf-cache-dir".to_string());
        args.push(cache.display().to_string());
    }
    if let Some(repo) = &config.hf_model {
        args.push("--hf-model".to_string());
        args.push(repo.clone());
    }
    if let Some(rev) = &config.hf_revision {
        args.push("--hf-revision".to_string());
        args.push(rev.clone());
    }
    if let Some(gguf) = &config.hf_gguf_file {
        args.push("--hf-gguf-file".to_string());
        args.push(gguf.clone());
    }
    if let Some(model) = &config.candle_model {
        args.push("--candle-model".to_string());
        args.push(model.display().to_string());
    }
    if let Some(model) = &config.model_path {
        args.push("--model-path".to_string());
        args.push(model.display().to_string());
    }
    if let Some(tok) = &config.tokenizer_path {
        args.push("--tokenizer-path".to_string());
        args.push(tok.display().to_string());
    }
    for peer in &config.bootstrap_peers {
        args.push("--bootstrap-peers".to_string());
        args.push(peer.clone());
    }
    if let Some(path) = &config.cluster_secret_file {
        args.push("--cluster-secret-file".to_string());
        args.push(path.display().to_string());
    }
    if config.allow_unauthenticated_cluster {
        args.push("--allow-unauthenticated-cluster".to_string());
    }
    if config.p2p_weights {
        args.push("--p2p-weights".to_string());
    }
    if config.air_gapped {
        args.push("--air-gapped".to_string());
    }
    if !config.lan_discovery || (is_secondary_worker && !config.bootstrap_peers.is_empty()) {
        args.push("--no-lan-discovery".to_string());
    }
    if config.mode == NodeMode::Hybrid && !is_secondary_worker && config.serve_http {
        if let Some(api_key_file) = &config.api_key_file {
            args.push("--api-key-file".to_string());
            args.push(api_key_file.display().to_string());
        }
        args.push("serve".to_string());
        args.push("--http-listen-addr".to_string());
        args.push(config.http_listen_addr.clone());
    } else {
        args.push("contribute".to_string());
    }

    let mut env = vec![
        (
            "CUDA_DEVICE_ORDER".to_string(),
            zeroize::Zeroizing::new("PCI_BUS_ID".to_string()),
        ),
        (
            "CUDA_VISIBLE_DEVICES".to_string(),
            zeroize::Zeroizing::new(gpu_idx.to_string()),
        ),
    ];
    if config.cluster_secret_file.is_none() {
        if let Some(secret) = &config.cluster_secret {
            env.push(("HARMONY_CLUSTER_SECRET".to_string(), secret.clone()));
        }
    }

    ChildCommandSpec {
        gpu_ordinal: gpu_idx,
        gpu_name: assignment.gpu.name.clone(),
        data_dir,
        listen_addr,
        args,
        env,
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BackoffPolicy {
    pub initial: Duration,
    pub max: Duration,
    pub healthy_uptime_reset: Duration,
    pub max_consecutive_rapid_crashes: u32,
    pub graceful_shutdown_wait: Duration,
}

impl Default for BackoffPolicy {
    fn default() -> Self {
        Self {
            initial: INITIAL_BACKOFF,
            max: MAX_BACKOFF,
            healthy_uptime_reset: HEALTHY_UPTIME_RESET,
            max_consecutive_rapid_crashes: MAX_CONSECUTIVE_RAPID_CRASHES,
            graceful_shutdown_wait: GRACEFUL_SHUTDOWN_WAIT,
        }
    }
}

pub async fn run_supervised_workers(
    specs: Vec<ChildCommandSpec>,
    spawner: std::sync::Arc<dyn ChildProcessSpawner>,
    shutdown_rx: watch::Receiver<bool>,
) -> Result<()> {
    run_supervised_workers_with_policy(specs, spawner, shutdown_rx, BackoffPolicy::default()).await
}

pub async fn run_supervised_workers_with_policy(
    specs: Vec<ChildCommandSpec>,
    spawner: std::sync::Arc<dyn ChildProcessSpawner>,
    shutdown_rx: watch::Receiver<bool>,
    policy: BackoffPolicy,
) -> Result<()> {
    let mut set = tokio::task::JoinSet::new();
    for spec in specs {
        let mut rx = shutdown_rx.clone();
        let spawner = spawner.clone();
        set.spawn(async move {
            let gpu_ordinal = spec.gpu_ordinal;
            let gpu_name = spec.gpu_name.clone();
            supervise_single_slot(spec, spawner.as_ref(), &mut rx, policy).await;
            info!(gpu_ordinal, name = %gpu_name, "worker slot exited");
        });
    }
    while set.join_next().await.is_some() {}
    Ok(())
}

async fn supervise_single_slot(
    spec: ChildCommandSpec,
    spawner: &dyn ChildProcessSpawner,
    shutdown_rx: &mut watch::Receiver<bool>,
    policy: BackoffPolicy,
) {
    let mut rapid_crashes = 0u32;
    let mut backoff = policy.initial;

    loop {
        if *shutdown_rx.borrow() {
            return;
        }
        let started_at = Instant::now();
        let mut child = match spawner.spawn(&spec).await {
            Ok(c) => c,
            Err(err) => {
                rapid_crashes += 1;
                error!(
                    gpu_ordinal = spec.gpu_ordinal,
                    error = %err,
                    rapid_crashes,
                    "failed to spawn GPU worker child"
                );
                if rapid_crashes > policy.max_consecutive_rapid_crashes {
                    error!(
                        gpu_ordinal = spec.gpu_ordinal,
                        "halting GPU slot after repeated spawn failures"
                    );
                    return;
                }
                tokio::select! {
                    _ = sleep(backoff) => {}
                    _ = shutdown_rx.changed() => return,
                }
                backoff = (backoff * 2).min(policy.max);
                continue;
            }
        };

        tokio::select! {
            wait_res = child.wait() => {
                if *shutdown_rx.borrow() {
                    return;
                }
                let uptime = started_at.elapsed();
                if uptime >= policy.healthy_uptime_reset {
                    rapid_crashes = 0;
                    backoff = policy.initial;
                } else {
                    rapid_crashes += 1;
                }
                match wait_res {
                    Ok(status) if status.success() => {
                        info!(gpu_ordinal = spec.gpu_ordinal, "GPU worker exited cleanly");
                        return;
                    }
                    Ok(status) => {
                        warn!(
                            gpu_ordinal = spec.gpu_ordinal,
                            ?status,
                            rapid_crashes,
                            backoff_secs = backoff.as_secs(),
                            "GPU worker crashed"
                        );
                    }
                    Err(err) => {
                        warn!(
                            gpu_ordinal = spec.gpu_ordinal,
                            error = %err,
                            rapid_crashes,
                            "error waiting for GPU worker"
                        );
                    }
                }
                if rapid_crashes > policy.max_consecutive_rapid_crashes {
                    error!(
                        gpu_ordinal = spec.gpu_ordinal,
                        max_crashes = policy.max_consecutive_rapid_crashes,
                        "halting GPU slot after exceeding consecutive rapid crash limit"
                    );
                    return;
                }
                tokio::select! {
                    _ = sleep(backoff) => {}
                    _ = shutdown_rx.changed() => return,
                }
                backoff = (backoff * 2).min(policy.max);
            }
            _ = shutdown_rx.changed() => {
                let _ = child.kill().await;
                let _ = timeout(policy.graceful_shutdown_wait, child.wait()).await;
                return;
            }
        }
    }
}
