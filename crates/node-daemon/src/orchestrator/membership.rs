//! Swarm membership, layer slice assignment (`choose_layers`), model
//! advertisement, and background load-reporter / session-reaper loops.

use super::builders::candle_device_preference;
use super::{short, EngineKind, Orchestrator};
use crate::cli::NodeMode;
use crate::handler::{NodeHandler, SharedEngine};
use crate::hf_fetch;
use crate::profiler;
use anyhow::{anyhow, bail, Context, Result};
use compute_plane::CandleSliceBackend;
use control_plane::ControlPlaneNetwork;
use protocol::{
    ExecutionMode, InferenceEngine, KvQuantMode, LayerRange, LoadMetrics, NodeRole, PeerCapability,
};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};
use sysinfo::System;
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tracing::{debug, error, info, warn};

#[cfg(windows)]
fn process_commit_mb_windows() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut counters = PROCESS_MEMORY_COUNTERS_EX {
        cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32,
        PageFaultCount: 0,
        PeakWorkingSetSize: 0,
        WorkingSetSize: 0,
        QuotaPeakPagedPoolUsage: 0,
        QuotaPagedPoolUsage: 0,
        QuotaPeakNonPagedPoolUsage: 0,
        QuotaNonPagedPoolUsage: 0,
        PagefileUsage: 0,
        PeakPagefileUsage: 0,
        PrivateUsage: 0,
    };
    let ok = unsafe {
        K32GetProcessMemoryInfo(
            GetCurrentProcess(),
            &mut counters as *mut _ as *mut _,
            counters.cb,
        )
    };
    if ok == 0 {
        0
    } else {
        counters.PrivateUsage as u64 / (1024 * 1024)
    }
}

#[cfg(not(windows))]
fn process_commit_mb_windows() -> u64 {
    0
}

pub(super) fn node_role(mode: NodeMode, kind: EngineKind, has_knowledge: bool) -> NodeRole {
    match (mode.role(), kind, has_knowledge) {
        (_, EngineKind::TextOnly, true) => NodeRole::KnowledgeContributor,
        (_, EngineKind::TextOnly, false) => NodeRole::ClientEdge,
        (NodeRole::ClientEdge, _, true) => NodeRole::KnowledgeContributor,
        (NodeRole::ComputeWorker, _, true) => NodeRole::Hybrid,
        (role, _, _) => role,
    }
}

pub(super) async fn resolve_addr(addr: &str) -> Result<SocketAddr> {
    tokio::net::lookup_host(addr)
        .await
        .with_context(|| format!("resolving listen address {addr}"))?
        .next()
        .ok_or_else(|| anyhow!("listen address {addr} resolved to nothing"))
}

/// Sample global CPU usage, per-process RSS/commit (MiB), and host-wide used RAM (MiB).
pub(super) fn sample_memory_metrics(
    sys: &mut System,
    pid: Option<sysinfo::Pid>,
) -> (f32, u64, u64, u64) {
    sys.refresh_cpu_usage();
    sys.refresh_memory();
    let host_used_bytes = sys.total_memory().saturating_sub(sys.available_memory());
    let host_ram_used_mb = host_used_bytes / (1024 * 1024);
    let (process_rss_mb, process_commit_mb) = if let Some(p) = pid {
        sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[p]), true);
        if let Some(proc_info) = sys.process(p) {
            (
                proc_info.memory() / (1024 * 1024),
                process_commit_mb_windows(),
            )
        } else {
            (0, 0)
        }
    } else {
        (0, 0)
    };
    (
        sys.global_cpu_usage(),
        process_rss_mb,
        process_commit_mb,
        host_ram_used_mb,
    )
}

/// Publish live CPU / RAM / session / throughput numbers with each heartbeat.
pub(super) fn spawn_load_reporter(
    net: Arc<ControlPlaneNetwork>,
    handler: Arc<NodeHandler>,
    interval: Duration,
    mut shutdown: watch::Receiver<bool>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let sys = Arc::new(Mutex::new(System::new()));
        let current_pid = sysinfo::get_current_pid().ok();
        let stats = handler.stats();
        let mut last_tokens = 0u64;
        let mut last_tick = Instant::now();
        let mut ewma_tok_per_sec: Option<f32> = None;
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

        loop {
            tokio::select! {
                _ = ticker.tick() => {}
                _ = shutdown.changed() => return,
            }
            let probe = sys.clone();
            let sample = tokio::task::spawn_blocking(move || {
                let mut sys = probe.lock().unwrap_or_else(PoisonError::into_inner);
                sample_memory_metrics(&mut sys, current_pid)
            })
            .await;
            let Ok((cpu, process_rss_mb, process_commit_mb, host_ram_used_mb)) = sample else {
                continue;
            };
            let ram_used_mb = u32::try_from(process_rss_mb).unwrap_or(u32::MAX);

            let tokens = stats
                .tokens_processed
                .load(std::sync::atomic::Ordering::Relaxed);
            let secs = last_tick.elapsed().as_secs_f32().max(f32::EPSILON);
            let tokens_per_sec = (tokens - last_tokens) as f32 / secs;
            let rolling_tok_per_sec = if tokens > last_tokens {
                let smoothed = match ewma_tok_per_sec {
                    Some(prev) if prev > 0.0 => 0.3 * tokens_per_sec + 0.7 * prev,
                    _ => tokens_per_sec,
                };
                ewma_tok_per_sec = Some(smoothed);
                smoothed
            } else {
                ewma_tok_per_sec.unwrap_or(0.0)
            };
            (last_tokens, last_tick) = (tokens, Instant::now());
            let queue_depth = stats
                .in_flight_forwards
                .load(std::sync::atomic::Ordering::Relaxed);

            let (kv_bloom, kv_block_tokens) = handler.prefix_kv_bloom().await;
            let kv_stats = handler.kv_memory_stats().await;
            let forward_steps_total = stats.forwards.load(std::sync::atomic::Ordering::Relaxed);
            net.set_local_kv_prefix_bloom(kv_bloom, kv_block_tokens);
            net.set_local_load(LoadMetrics {
                cpu_load_pct: cpu,
                ram_used_mb,
                active_sessions: handler.active_sessions().await as u32,
                tokens_per_sec,
                queue_depth,
                rolling_tok_per_sec,
                kv_compressed_bytes: kv_stats.stored_bytes,
                kv_fp16_equiv_bytes: kv_stats.fp16_equivalent_bytes,
                forward_steps_total,
                tokens_processed_total: tokens,
                kv_quant_mode: handler.kv_quant_mode(),
                kv_compression_ratio: kv_stats.compression_ratio() as f32,
                kv_saved_bytes: kv_stats.saved_bytes(),
                process_rss_mb,
                process_commit_mb,
                host_ram_used_mb,
            });
            // Bound live-split handoffs: a donor whose joining peer never registered
            // re-widens after `SPLIT_HANDOFF_TTL` so the delegated span is owned again.
            crate::rebalance_handler::sweep_pending_split_handoff(&net, &handler, Instant::now())
                .await;
        }
    })
}

/// Periodically evict idle KV sessions to keep memory bounded.
pub(super) fn spawn_session_reaper(
    handler: Arc<NodeHandler>,
    ttl: Duration,
    mut shutdown: watch::Receiver<bool>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let sweep_secs = (ttl.as_secs().max(1) / 4).clamp(5, 60);
        let mut ticker = tokio::time::interval(Duration::from_secs(sweep_secs));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = ticker.tick() => {}
                _ = shutdown.changed() => return,
            }
            let evicted = handler.reap_stale_sessions(ttl).await;
            if evicted > 0 {
                info!(
                    evicted,
                    ttl_secs = ttl.as_secs(),
                    "reaped stale KV sessions"
                );
            }
        }
    })
}
impl Orchestrator {
    pub(super) async fn join_swarm(&mut self, engine: &SharedEngine) -> Result<()> {
        let mut connected = 0;
        for spec in &self.config.bootstrap_peers {
            match self.net.connect_bootstrap(spec).await {
                Ok(peer) => {
                    info!(bootstrap = %spec, peer = %short(&peer), "connected to bootstrap peer");
                    connected += 1;
                }
                Err(e) => warn!(bootstrap = %spec, error = %e, "could not reach bootstrap peer"),
            }
        }
        if !self.config.bootstrap_peers.is_empty() && connected == 0 {
            bail!(
                "none of the {} bootstrap peers is reachable",
                self.config.bootstrap_peers.len()
            );
        }
        if !self.config.dns_seed.is_empty() {
            let dns_connected = self.net.bootstrap_dns_seeds().await;
            if dns_connected > 0 {
                info!(dns_connected, "connected to peers via --dns-seed");
                connected += dns_connected;
            }
        }

        let claim = if self.config.mode.hosts_layers() {
            self.choose_layers().await?
        } else {
            if self.config.layers.is_some() || self.config.auto_assign_layers {
                warn!("--layers / --auto-layers ignored in client mode");
            }
            None
        };
        let assigned = claim.as_ref().map(|c| c.range);

        if let Some(layers) = assigned {
            if self.loaded_range == Some(layers) {
                info!(
                    start = layers.start,
                    end = layers.end,
                    "assigned slice matches already-loaded weights; skipping reload"
                );
            } else {
                let early_exit_enabled = self.config.early_exit_threshold < 1.0;
                if let Some(repo_id) = &self.config.hf_model {
                    let cache_dir = hf_fetch::fetch_slice_artifacts_with_options(
                        repo_id,
                        self.config.hf_cache_dir.as_deref(),
                        layers,
                        self.total_layers,
                        early_exit_enabled,
                        self.config.p2p_weights.then_some(self.net.as_ref()),
                        hf_fetch::HfFetchOptions {
                            revision: self.config.hf_revision.as_deref(),
                            allow_symlinks: self.config.allow_model_symlinks,
                            require_checksums: self.config.require_model_checksums,
                            air_gapped: self.config.air_gapped,
                            gguf_file: self.config.hf_gguf_file.as_deref(),
                        },
                    )
                    .await
                    .with_context(|| {
                        format!(
                            "fetching Hugging Face slice artifacts for layers {}..{}",
                            layers.start, layers.end
                        )
                    })?;
                    // Publish the coordinator's resolved shard roots (indexed from the
                    // sha256-verified HF cache) so joiners pin their P2P transfers to them.
                    let pins = self.net.shard_catalog().shard_roots(repo_id);
                    self.net.registry().set_coordinator_shard_pins(pins);
                    let path = cache_dir.clone();
                    let preference = candle_device_preference(&self.pledge, &self.config);
                    let has_sha256sums = compute_plane::SHA256SUMS_FILENAMES
                        .iter()
                        .any(|name| path.join(name).is_file());
                    let security = compute_plane::ModelLoadSecurity {
                        allow_symlinks: self.config.allow_model_symlinks,
                        containment_root: Some(
                            self.config
                                .hf_cache_dir
                                .clone()
                                .unwrap_or_else(|| path.clone()),
                        ),
                        require_checksums: self.config.require_model_checksums
                            && (self.config.air_gapped || has_sha256sums),
                        gguf_storage_mode: if self.config.no_mmap {
                            compute_plane::GgufStorageMode::PureSafeReader
                        } else {
                            compute_plane::GgufStorageMode::AuditedMmap
                        },
                    };
                    let kv_quant = self.config.kv_quant;
                    let lora_cache_mb = self.config.lora_cache_mb;
                    let cpu_auto_tq =
                        self.pledge.vram_mb == 0 && self.config.vram_budget_mb.unwrap_or(0) == 0;
                    let usable_vram_mb =
                        super::builders::effective_usable_vram_mb(&self.pledge, &self.config);
                    let usable_vram_bytes = u64::from(usable_vram_mb).saturating_mul(1024 * 1024);
                    let ram_offload_bytes =
                        u64::from(self.config.ram_offload_mb).saturating_mul(1024 * 1024);
                    let configure_vram_budget = self.config.vram_budget_mb.is_some()
                        || self.config.ram_offload_mb > 0
                        || usable_vram_bytes > 0;
                    let pledge_clone = self.pledge;
                    let config_clone = self.config.clone();
                    let tok_ref = self.tokenizer.clone();
                    let wire_dtype = self.config.effective_wire_dtype();
                    let candle = tokio::task::spawn_blocking(move || {
                        CandleSliceBackend::from_file_with_security(&path, preference, &security)
                            .map(|b| {
                                let profile = b.memory_profile();
                                let est_weights = u64::from(layers.layer_count())
                                    .saturating_mul(profile.per_layer_weight_bytes);
                                let staging_ring =
                                    if ram_offload_bytes > 0 && est_weights > usable_vram_bytes {
                                        2u64.saturating_mul(profile.per_layer_weight_bytes)
                                    } else {
                                        0
                                    };
                                let max_kv_bytes =
                                    super::builders::derive_max_kv_cache_bytes_with_budget(
                                        &pledge_clone,
                                        &config_clone,
                                        est_weights.min(usable_vram_bytes),
                                        compute_plane::offload::DEFAULT_WORKSPACE_RESERVE_BYTES,
                                        staging_ring,
                                    )
                                    .max(1);
                                let mut b = b
                                    .with_kv_quant_mode(kv_quant)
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
                                    .with_moe_cpu_cache_bytes(
                                        super::builders::resolve_moe_cpu_cache_bytes(
                                            &config_clone,
                                            pledge_clone.ram_mb,
                                        ),
                                    )
                                    .with_early_exit_enabled(early_exit_enabled)
                                    .with_wire_dtype(wire_dtype)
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
                    .context("candle backend init task panicked")?
                    .with_context(|| {
                        format!(
                            "opening cached Hugging Face weights from {}",
                            cache_dir.display()
                        )
                    })?;
                    self.handler.set_max_context_len(
                        u32::try_from(candle.max_context_len())
                            .unwrap_or(protocol::MAX_WIRE_SEQ_LEN),
                    );
                    self.handler
                        .set_supports_native_wire_dtypes(candle.supports_native_wire_dtypes());
                    *engine.lock().await = Box::new(candle);
                } else if self.config.p2p_weights {
                    if let Some(model_path) = self.config.candle_model.clone() {
                        if model_path.is_dir() {
                            crate::rebalance_handler::ensure_candle_shards_p2p(
                                &self.net,
                                &model_path,
                                layers,
                                self.total_layers,
                                early_exit_enabled,
                                claim.as_ref().and_then(|c| c.split_donor_peer.as_deref()),
                                &self.coordinator_shard_pins,
                            )
                            .await?;
                            let path = model_path.clone();
                            let preference = candle_device_preference(&self.pledge, &self.config);
                            let security = super::builders::model_load_security(&self.config);
                            let kv_quant = self.config.kv_quant;
                            let lora_cache_mb = self.config.lora_cache_mb;
                            let cpu_auto_tq = self.pledge.vram_mb == 0
                                && self.config.vram_budget_mb.unwrap_or(0) == 0;
                            let usable_vram_mb = super::builders::effective_usable_vram_mb(
                                &self.pledge,
                                &self.config,
                            );
                            let usable_vram_bytes =
                                u64::from(usable_vram_mb).saturating_mul(1024 * 1024);
                            let ram_offload_bytes =
                                u64::from(self.config.ram_offload_mb).saturating_mul(1024 * 1024);
                            let configure_vram_budget = self.config.vram_budget_mb.is_some()
                                || self.config.ram_offload_mb > 0
                                || usable_vram_bytes > 0;
                            let pledge_clone = self.pledge;
                            let config_clone = self.config.clone();
                            let tok_ref = self.tokenizer.clone();
                            let wire_dtype = self.config.effective_wire_dtype();
                            let candle = tokio::task::spawn_blocking(move || {
                                CandleSliceBackend::from_file_with_security(
                                    &path, preference, &security,
                                )
                                .map(|b| {
                                    let profile = b.memory_profile();
                                    let est_weights = u64::from(layers.layer_count())
                                        .saturating_mul(profile.per_layer_weight_bytes);
                                    let staging_ring = if ram_offload_bytes > 0
                                        && est_weights > usable_vram_bytes
                                    {
                                        2u64.saturating_mul(profile.per_layer_weight_bytes)
                                    } else {
                                        0
                                    };
                                    let max_kv_bytes =
                                        super::builders::derive_max_kv_cache_bytes_with_budget(
                                            &pledge_clone,
                                            &config_clone,
                                            est_weights.min(usable_vram_bytes),
                                            compute_plane::offload::DEFAULT_WORKSPACE_RESERVE_BYTES,
                                            staging_ring,
                                        )
                                        .max(1);
                                    let mut b = b
                                        .with_kv_quant_mode(kv_quant)
                                        .with_ram_constrained_auto(cpu_auto_tq)
                                        .with_lora_cache_mb(lora_cache_mb)
                                        .with_max_kv_cache_bytes(max_kv_bytes)
                                        .with_ram_offload_bytes(ram_offload_bytes)
                                        .with_offload_mode(config_clone.offload_mode)
                                        .with_offload_ring_slots(config_clone.offload_ring_slots)
                                        .with_moe_split_mode(config_clone.moe.split_mode)
                                        .with_moe_cpu_repack(config_clone.moe.cpu_repack)
                                        .with_moe_expert_replicas(config_clone.moe.expert_replicas)
                                        .with_moe_activation_decay(
                                            config_clone.moe.activation_decay,
                                        )
                                        .with_moe_max_migration_bytes(
                                            config_clone
                                                .moe
                                                .max_migration_bytes()
                                                .unwrap_or(512 * 1024 * 1024),
                                        )
                                        .with_moe_cpu_cache_bytes(
                                            super::builders::resolve_moe_cpu_cache_bytes(
                                                &config_clone,
                                                pledge_clone.ram_mb,
                                            ),
                                        )
                                        .with_early_exit_enabled(early_exit_enabled)
                                        .with_wire_dtype(wire_dtype)
                                        .with_tokenizer(tok_ref.as_ref());
                                    if let Some(max_staging_mb) =
                                        config_clone.offload_max_staging_mb
                                    {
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
                            .context("candle p2p backend init task panicked")?
                            .with_context(|| {
                                format!("opening candle model directory {}", model_path.display())
                            })?;
                            self.handler.set_max_context_len(
                                u32::try_from(candle.max_context_len())
                                    .unwrap_or(protocol::MAX_WIRE_SEQ_LEN),
                            );
                            self.handler.set_supports_native_wire_dtypes(
                                candle.supports_native_wire_dtypes(),
                            );
                            *engine.lock().await = Box::new(candle);
                        }
                        let model_id = model_path
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("swarm-auto")
                            .to_string();
                        let catalog = self.net.shard_catalog().clone();
                        let pin_model_id = model_id.clone();
                        let _ = tokio::task::spawn_blocking(move || {
                            let _ = catalog.register_dir(&model_id, &model_path);
                            if model_id != "swarm-auto" {
                                let _ = catalog.register_dir("swarm-auto", &model_path);
                            }
                        })
                        .await;
                        // Publish the coordinator's resolved shard roots so joiners verify
                        // P2P transfers against them instead of donor self-certification.
                        let pins = self.net.shard_catalog().shard_roots(&pin_model_id);
                        self.net.registry().set_coordinator_shard_pins(pins);
                    }
                }
                engine
                    .lock()
                    .await
                    .set_vocab_fingerprint_hint(self.tokenizer.vocab_fingerprint());
                engine
                    .lock()
                    .await
                    .load_layer_slice(layers.start, layers.end)
                    .await
                    .with_context(|| format!("loading layers {}..{}", layers.start, layers.end))?;
                for desc in self.handler.adapter_store().descriptors() {
                    if let Some((desc, raw)) = self.handler.adapter_store().get(&desc.adapter_id) {
                        if let Err(err) = engine
                            .lock()
                            .await
                            .register_lora_adapter_bytes(desc.clone(), &raw)
                        {
                            warn!(
                                adapter = %desc.adapter_id,
                                error = %err,
                                "skipping local LoRA registration on engine"
                            );
                        }
                    }
                }
                if let Ok(mut slot) = self.range.write() {
                    *slot = Some(layers);
                }
                self.loaded_range = Some(layers);
                info!(start = layers.start, end = layers.end, mode = ?self.kind.execution_mode(), "hosting layers");
            }
        }

        let capability = PeerCapability {
            peer_id: self.net.local_peer_id().clone(),
            available_ram_mb: self.pledge.ram_mb,
            available_vram_mb: self.pledge.vram_mb,
            compute_score: profiler::compute_score(&self.profile, &self.pledge),
            rtt_bucket_ms: 0,
            // An empty range means "hosts no layers".
            layer_range: assigned.unwrap_or(LayerRange { start: 0, end: 0 }),
            quantization_capable: true,
            uptime_pct: 100.0,
            execution_mode: if assigned.is_some() {
                self.kind.execution_mode()
            } else {
                ExecutionMode::TensorSlice
            },
            // Filled with the bound address by the network.
            listen_addr: String::new(),
            // Text-only runtimes never exchange token ids and are exempt.
            // Query-driving clients still draft/verify token ids, so they must
            // advertise their tokenizer fingerprint.
            vocab_fingerprint: if self.kind == EngineKind::TextOnly {
                0
            } else {
                self.tokenizer.vocab_fingerprint()
            },
            answers_subqueries: self.answerer.is_some() && self.config.mode.hosts_layers(),
            token_input: self.kind == EngineKind::Candle
                && assigned.is_some_and(|range| range.start == 0),
            total_layers: assigned.and({
                if self.total_layers > 0 {
                    Some(self.total_layers)
                } else {
                    None
                }
            }),
            advertised_models: self.advertised_models(assigned),
            specialization: profiler::resolve_specialization(
                self.config.node_role,
                &self.profile,
                &self.pledge,
            ),
            advertised_adapters: self.handler.adapter_store().descriptors(),
            activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
            build_sha: Some(crate::cli::HARMONY_GIT_SHA.to_string()),
            compiled_backends: crate::cli::compiled_backends_list(),
        };
        self.net.set_local_capability(capability);
        // Publish this node's own slice to the coordinator planner. A hybrid seed
        // hosting `--layers 0-16` must appear in the plan as a manual reservation,
        // otherwise the coordinator hands those layers to a joining worker and the
        // overlap guard rejects that worker's registration.
        if let Some(local_range) = assigned {
            let hardware = super::builders::build_worker_hardware_telemetry_with_topology(
                &self.profile,
                &self.pledge,
                &self.config,
                self.resolved_gpu_target.as_ref(),
                self.startup_calibration.as_ref(),
            );
            let allocation = match self.config.layers {
                Some((start, end)) => protocol::AllocationRequest::Manual { start, end },
                // A node that has already picked its span (standalone seed or a
                // coordinator assignment it just loaded) hosts exactly that slice:
                // advertise it as a manual reservation so later joiners fill the
                // remaining gap instead of reshuffling live stages. `rebalance-on-join`
                // explicitly opts back into being re-planned.
                None if self.config.rebalance_on_join => protocol::AllocationRequest::Auto,
                None => protocol::AllocationRequest::Manual {
                    start: local_range.start,
                    end: local_range.end,
                },
            };
            self.net.set_local_plan_context(Some(hardware), allocation);
        }
        if !self.config.rag_private {
            if let Some(knowledge) = &self.knowledge {
                if !knowledge.is_empty() {
                    self.net.set_local_knowledge(Some(knowledge.advert()));
                }
            }
        }
        if assigned.is_some() {
            // Let claims and routes on this node see its own slice.
            self.net
                .enable_local_hosting()
                .context("registering local layers")?;
        }
        // Complete a negotiated live slice split *before* publishing this node's own
        // registration: the handoff narrows the donor to its retained range, so the
        // delegated range no longer collides with the donor under the overlap guard.
        if let Some(ref c) = claim {
            if let (Some(donor), Some(retained)) = (&c.split_donor_peer, c.split_donor_retained) {
                crate::rebalance_handler::complete_live_split_join(
                    &self.net, donor, retained, c.range,
                )
                .await?;
            }
        }
        if connected > 0 {
            let accepted = match self.net.register_with_bootstrap().await {
                Ok(n) => n,
                Err(err) => {
                    let msg = err.to_string();
                    if msg.contains("cluster key")
                        || msg.contains("admission")
                        || msg.contains("Join rejected")
                    {
                        bail!(
                            "Join rejected: cluster key mismatch. Copy the Join URI or HARMONY_CLUSTER_SECRET from your seed node. ({msg})"
                        );
                    }
                    return Err(err).context("registering with bootstrap peers");
                }
            };
            info!(accepted, "registered with the swarm");
            if !self.config.rag_private && self.knowledge.as_ref().is_some_and(|k| !k.is_empty()) {
                let acked = self.net.publish_knowledge().await.unwrap_or(0);
                info!(peers = acked, "published knowledge centroids");
            }
        } else if !self.net.transport().connected_peers().is_empty() {
            let _ = self.net.broadcast_updated_registration().await;
        }
        self.refresh_total_layers_from_peers(engine).await?;
        Ok(())
    }

    fn advertised_models(&self, assigned: Option<LayerRange>) -> Vec<String> {
        let mut models = Vec::new();
        if assigned.is_some() {
            if let Some(path) = &self.config.candle_model {
                if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    models.push(name.to_string());
                }
            }
            if let Some(repo_id) = &self.config.hf_model {
                models.push(repo_id.clone());
            }
            if let Some(path) = &self.config.model_path {
                if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    models.push(name.to_string());
                }
            }
            if models.is_empty() {
                models.push("swarm-auto".to_string());
            }
        } else {
            if let Some(model) = &self.config.embedding_model {
                models.push(model.clone());
            }
            if let Some(model) = &self.config.draft_model {
                models.push(model.clone());
            }
            if models.is_empty() && self.kind == EngineKind::TextOnly {
                models.push("swarm-text-only".to_string());
            }
        }
        if self.config.deep_research {
            models.push("swarm-deep-research".to_string());
        }
        models.sort();
        models.dedup();
        models
    }

    fn infer_total_layers_from_peers(&self) -> Result<Option<u16>> {
        let mut inferred: Option<u16> = None;
        for peer in self.net.registry().registered() {
            let Some(total) = peer.total_layers else {
                continue;
            };
            if total == 0 {
                continue;
            }
            if let Some(existing) = inferred {
                if existing != total {
                    bail!("conflicting total_layers advertised by peers: {existing} and {total}");
                }
            } else {
                inferred = Some(total);
            }
        }
        if let Some(explicit) = self.config.total_layers {
            if let Some(found) = inferred {
                if found != explicit {
                    bail!("--total-layers {explicit} conflicts with peers advertising {found}");
                }
            }
            return Ok(Some(explicit));
        }
        if let (Some(found), true) = (inferred, self.total_layers > 0) {
            if found != self.total_layers {
                bail!(
                    "local model has {} layers but peers advertise {found}",
                    self.total_layers
                );
            }
        }
        Ok(inferred.or({
            if self.total_layers > 0 {
                Some(self.total_layers)
            } else {
                None
            }
        }))
    }

    async fn refresh_total_layers_from_peers(&mut self, engine: &SharedEngine) -> Result<()> {
        if let Some(total) = self.infer_total_layers_from_peers()? {
            self.total_layers = total;
            let _ = self.net.registry().adopt_or_verify_total_layers(total);
            self.handler.set_total_layers(total);
            engine.lock().await.set_total_layers_hint(total);
        }
        Ok(())
    }

    /// Decide which layers this node hosts.
    async fn choose_layers(&mut self) -> Result<Option<ClaimedLayers>> {
        if let Some((start, end)) = self.config.layers {
            let range = LayerRange::new(start, end).context("invalid --layers")?;
            let model_hash = compute_join_model_hash(&self.config);
            let total_layers_hint = (self.total_layers > 0).then_some(self.total_layers);
            for peer in self.net.bootstrap_peers() {
                let req = build_cluster_assignment_request(
                    self.net.local_peer_id(),
                    protocol::AllocationRequest::Manual { start, end },
                    &self.profile,
                    &self.pledge,
                    &self.config,
                    self.resolved_gpu_target.as_ref(),
                    self.startup_calibration.as_ref(),
                    total_layers_hint,
                    model_hash.clone(),
                    self.loaded_range,
                    self.cluster_model_spec.clone(),
                );
                if let Ok(resp) = self.net.request_cluster_assignment(&peer, req).await {
                    self.coordinator_shard_pins = resp.expected_shard_roots.clone();
                    if let Some(remote_wq) = resp.wire_quant {
                        if remote_wq != self.config.wire_quant_mode {
                            bail!(
                                "wire_quant policy mismatch: cluster uses '{}', but this node requested '{}'. Restart with `--wire-quant {}`.",
                                remote_wq.canonical_wire_label(),
                                self.config.wire_quant_mode.canonical_wire_label(),
                                remote_wq.canonical_wire_label(),
                            );
                        }
                    }
                    if resp.assignment.is_none()
                        && resp.retry_after_ms == 0
                        && resp.reason.contains("mismatch")
                    {
                        bail!("{}", resp.reason);
                    }
                    if !evaluate_manual_assignment_response(
                        &resp,
                        start,
                        end,
                        self.config.allow_layer_overlap,
                    )? {
                        return Ok(None);
                    }
                    break;
                }
            }
            return Ok(Some(ClaimedLayers {
                range,
                split_donor_peer: None,
                split_donor_retained: None,
            }));
        }
        match self.kind {
            EngineKind::TextOnly => return Ok(None),
            EngineKind::WholeModel => {
                if self.total_layers == 0 {
                    bail!(
                        "total layer count is unknown; pass --total-layers when serving a whole model"
                    );
                }
                // Serves the whole model; there is no slice to claim.
                if self.config.auto_assign_layers {
                    info!("serving the whole model; skipping slice auto-assignment");
                }
                return Ok(Some(ClaimedLayers {
                    range: LayerRange {
                        start: 0,
                        end: self.total_layers,
                    },
                    split_donor_peer: None,
                    split_donor_retained: None,
                }));
            }
            EngineKind::Mock | EngineKind::Custom | EngineKind::Candle => {}
        }
        if !self.config.auto_assign_layers {
            return Ok(None);
        }

        let (effective_ram_mb, effective_vram_mb) =
            effective_auto_layer_budgets(&self.pledge, self.config.kv_quant);

        let bootstrap = self.net.bootstrap_peers();
        if bootstrap.is_empty() && self.config.dns_seed.is_empty() {
            if self.total_layers == 0 {
                bail!(
                    "total layer count is unknown; pass --total-layers or start from a model that reports its layer count"
                );
            }
            let pledged_mb = effective_ram_mb.saturating_add(effective_vram_mb);
            let layer_mem = self
                .net
                .registry()
                .plan()
                .layer_mem_mb
                .max(self.config.layer_mem_mb)
                .max(1);
            let fit_layers = (pledged_mb / layer_mem).min(u32::from(self.total_layers)) as u16;
            if fit_layers == 0 {
                bail!("local memory budget is too small to auto-assign at least 1 layer");
            }
            let range = LayerRange::new(0, fit_layers)?;
            info!(
                start = range.start,
                end = range.end,
                total_layers = self.total_layers,
                "standalone seed claiming initial layer slice locally"
            );
            return Ok(Some(ClaimedLayers {
                range,
                split_donor_peer: None,
                split_donor_retained: None,
            }));
        }

        // Coordinator-owned global assignment gate (never silently grab [0, 8) locally).
        let mut hw = super::builders::build_worker_hardware_telemetry_with_topology(
            &self.profile,
            &self.pledge,
            &self.config,
            self.resolved_gpu_target.as_ref(),
            self.startup_calibration.as_ref(),
        );
        hw.ram_usable_mb = effective_ram_mb;
        hw.vram_usable_mb = effective_vram_mb;
        let wait_timeout = Duration::from_secs(self.config.plan_wait_timeout_secs.max(1));
        let deadline = Instant::now() + wait_timeout;
        let mut last_reason = String::from("no coordinator answered");
        let mut reconnect_needed = false;
        loop {
            if reconnect_needed {
                reconnect_needed = false;
                for spec in &self.config.bootstrap_peers {
                    match self.net.connect_bootstrap(spec).await {
                        Ok(peer) => {
                            info!(bootstrap = %spec, peer = %short(&peer), "reconnected to bootstrap peer");
                        }
                        Err(e) => {
                            warn!(bootstrap = %spec, error = %e, "could not reach bootstrap peer on reconnect");
                        }
                    }
                }
                if !self.config.dns_seed.is_empty() {
                    let dns_connected = self.net.bootstrap_dns_seeds().await;
                    if dns_connected > 0 {
                        info!(dns_connected, "reconnected to peers via --dns-seed");
                    }
                }
            }
            let mut peers = self.net.bootstrap_peers();
            if peers.is_empty() && !self.config.dns_seed.is_empty() {
                let _ = self.net.bootstrap_dns_seeds().await;
                peers = self.net.bootstrap_peers();
            }
            let mut retry_ms = 500u64;
            for peer in &peers {
                let req = protocol::GetClusterAssignmentRequest {
                    peer_id: self.net.local_peer_id().clone(),
                    allocation_request: protocol::AllocationRequest::Auto,
                    hardware: hw.clone(),
                    link_rtt_ms: None,
                    total_layers_hint: (self.total_layers > 0).then_some(self.total_layers),
                    model_hash: compute_join_model_hash(&self.config),
                    currently_loaded_range: self.loaded_range,
                    model_spec_hint: self.cluster_model_spec.clone(),
                };
                match self.net.request_cluster_assignment(peer, req).await {
                    Ok(resp) => {
                        self.coordinator_shard_pins = resp.expected_shard_roots.clone();
                        if let Some(remote_wq) = resp.wire_quant {
                            if remote_wq != self.config.wire_quant_mode {
                                bail!(
                                    "wire_quant policy mismatch: cluster uses '{}', but this node requested '{}'. Restart with `--wire-quant {}`.",
                                    remote_wq.canonical_wire_label(),
                                    self.config.wire_quant_mode.canonical_wire_label(),
                                    remote_wq.canonical_wire_label(),
                                );
                            }
                        }
                        if resp.assignment.is_none()
                            && resp.retry_after_ms == 0
                            && resp.reason.contains("mismatch")
                        {
                            bail!("{}", resp.reason);
                        }
                        if !accept_assignment_epoch(
                            &mut self.last_gateway_boot_id,
                            &mut self.last_plan_epoch,
                            &resp.gateway_boot_id,
                            resp.plan_epoch,
                        ) {
                            continue;
                        }
                        if resp.planner_state == protocol::PlannerState::Debouncing
                            && resp.assignment.is_none()
                        {
                            retry_ms = resp.retry_after_ms.clamp(50, 1000);
                            last_reason = resp.reason;
                            continue;
                        }
                        if let Some(assign) = resp.assignment {
                            if assign.mode == protocol::AssignmentMode::Standby {
                                // A standby peer is a healthy replica that takes over
                                // when the active stage fails — but only when it could
                                // actually host a slice. Parking a node that cannot hold
                                // even one layer would leave the operator with a silent
                                // no-op contributor, so fail loudly with the reason.
                                if assign.standby_reason_code
                                    == Some(protocol::StandbyReason::InsufficientMemory)
                                {
                                    bail!(
                                        "could not auto-assign a layer slice: {}",
                                        assign
                                            .standby_reason
                                            .unwrap_or_else(|| "insufficient memory".into())
                                    );
                                }
                                // A converged cluster that cannot place this peer can
                                // still donate part of an overloaded stage when the
                                // operator asked for live rebalancing
                                // (`--rebalance-on-join`): negotiate a slice split with
                                // a bootstrap peer so the newcomer joins instead of idling.
                                if self.config.rebalance_on_join {
                                    if let Some(split) = self.try_live_slice_split().await {
                                        return Ok(Some(split));
                                    }
                                }
                                self.net.disable_local_hosting();
                                info!(
                                    plan_epoch = resp.plan_epoch,
                                    reason = ?assign.standby_reason,
                                    "coordinator assigned Standby (skipping shard download)"
                                );
                                return Ok(None);
                            }
                            if let Some(range) = assign.range {
                                if self.config.ram_offload_mb == 0
                                    && assign.recommended_ram_offload_mb > 0
                                {
                                    self.config.ram_offload_mb =
                                        u32::try_from(assign.recommended_ram_offload_mb)
                                            .unwrap_or(u32::MAX);
                                }
                                if !self.config.spillover_policy_explicit {
                                    self.config.spillover_policy = assign.recommended_spillover;
                                }
                                info!(
                                    plan_epoch = resp.plan_epoch,
                                    start = range.start,
                                    end = range.end,
                                    spillover = %assign.recommended_spillover,
                                    ram_offload_mb = self.config.ram_offload_mb,
                                    "received coordinator layer assignment"
                                );
                                return Ok(Some(ClaimedLayers {
                                    range,
                                    split_donor_peer: None,
                                    split_donor_retained: None,
                                }));
                            }
                        }
                        last_reason = resp.reason;
                    }
                    Err(err) => {
                        let msg = err.to_string();
                        if msg.contains("cluster key")
                            || msg.contains("admission")
                            || msg.contains("Join rejected")
                        {
                            bail!(
                                "Join rejected: cluster key mismatch. Copy the Join URI or HARMONY_CLUSTER_SECRET from your seed node. ({msg})"
                            );
                        }
                        if msg.contains("wire_quant policy mismatch")
                            || msg.contains("model_hash mismatch")
                        {
                            bail!("{msg}");
                        }
                        warn!(peer = %short(peer), error = %msg, "cluster assignment RPC failed; will re-dial bootstrap peers");
                        reconnect_needed = true;
                        last_reason = msg;
                    }
                }
            }
            if Instant::now() >= deadline {
                break;
            }
            tokio::time::sleep(Duration::from_millis(retry_ms)).await;
        }
        bail!(
            "timed out after {}s waiting for coordinator layer assignment ({last_reason})",
            wait_timeout.as_secs()
        )
    }

    /// Negotiate a live slice split with a bootstrap peer when the coordinator has no
    /// free layers left.
    ///
    /// Returns the donated half-range plus the donor bookkeeping so
    /// `complete_live_split_join` can migrate KV state and shrink the donor. `None`
    /// when no peer can donate (the caller then falls back to standing by).
    async fn try_live_slice_split(&mut self) -> Option<ClaimedLayers> {
        let (effective_ram_mb, effective_vram_mb) =
            effective_auto_layer_budgets(&self.pledge, self.config.kv_quant);
        for peer in self.net.bootstrap_peers() {
            match self
                .net
                .claim_layers_with_rebalance(
                    &peer,
                    effective_ram_mb,
                    effective_vram_mb,
                    self.kind.execution_mode(),
                    true,
                )
                .await
            {
                Ok(claim) => {
                    if let Some(range) = claim.range {
                        info!(
                            start = range.start,
                            end = range.end,
                            donor = ?claim.split_donor_peer,
                            retained = ?claim.split_donor_retained,
                            "live slice split accepted from bootstrap peer"
                        );
                        return Some(ClaimedLayers {
                            range,
                            split_donor_peer: claim.split_donor_peer,
                            split_donor_retained: claim.split_donor_retained,
                        });
                    }
                }
                Err(e) => {
                    warn!(peer = %short(&peer), error = %e, "live slice split request failed")
                }
            }
        }
        None
    }
}

pub(super) fn effective_auto_layer_budgets(
    pledge: &super::ResourcePledge,
    kv_quant: KvQuantMode,
) -> (u32, u32) {
    let gpu_resident = pledge.vram_mb > 0;
    let capacity_mult = kv_quant.capacity_multiplier(gpu_resident);
    let effective_ram_mb = if pledge.ram_mb > 0 {
        ((pledge.ram_mb as f32) * capacity_mult)
            .round()
            .min(u32::MAX as f32) as u32
    } else {
        0
    };
    let effective_vram_mb = if gpu_resident && kv_quant == KvQuantMode::TurboQuant {
        ((pledge.vram_mb as f32) * capacity_mult)
            .round()
            .min(u32::MAX as f32) as u32
    } else {
        pledge.vram_mb
    };
    (effective_ram_mb, effective_vram_mb)
}

/// Compute the join fingerprint (`model_hash`) for coordinator drift checks.
///
/// Includes `hf_revision` when `--hf-model` is used, or a deterministic BLAKE3
/// architecture + weight-manifest digest when `--candle-model` / `--model-path`
/// points to local files.
pub(crate) fn compute_join_model_hash(config: &crate::cli::Config) -> Option<String> {
    if let Some(repo) = config
        .hf_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return match config
            .hf_revision
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(rev) => Some(format!("{repo}@{rev}")),
            None => Some(repo.to_string()),
        };
    }

    let local_path = config
        .candle_model
        .as_deref()
        .or(config.model_path.as_deref())?;
    let name = local_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("local-model");

    // Architecture anchor: `config.json` and `model.safetensors.index.json` describe
    // *which* model is served (tensor→shard map + hyper-parameters) and exist in a
    // complete local directory as well as in a `--p2p-weights` destination that has
    // not fetched its shards yet. Hashing only these keeps the identity stable across
    // P2P shard streaming and independent of the directory path.
    let mut anchor = blake3::Hasher::new();
    if local_path.is_dir() {
        for anchor_name in ["config.json", "model.safetensors.index.json"] {
            if let Ok(bytes) = std::fs::read(local_path.join(anchor_name)) {
                anchor.update(anchor_name.as_bytes());
                anchor.update(&bytes);
            }
        }
    }
    let anchor_hex = anchor.finalize().to_hex();
    let anchor = &anchor_hex[..16];

    // With `--p2p-weights` the local directory is a *destination* filled from mesh
    // peers (live slice split / shard streaming), so a shard inventory differs on
    // every node. Anchor on the architecture digest rather than dropping the identity
    // (`None` weakened local-model P2P authentication and forced the coordinator to
    // advertise `"swarm-auto"`, breaking mixed local + P2P joins).
    if config.p2p_weights {
        return Some(format!("local:p2p:{anchor}"));
    }

    let mut hasher = blake3::Hasher::new();
    hasher.update(name.as_bytes());
    if local_path.is_dir() {
        for manifest_name in ["SHA256SUMS", ".harmony-sha256.lock"] {
            let manifest_path = local_path.join(manifest_name);
            if let Ok(bytes) = std::fs::read(&manifest_path) {
                hasher.update(manifest_name.as_bytes());
                hasher.update(&bytes);
            }
        }
        if let Ok(entries) = std::fs::read_dir(local_path) {
            let mut files: Vec<(String, u64)> = entries
                .filter_map(|e| e.ok())
                .filter_map(|entry| {
                    let fname = entry.file_name().to_string_lossy().into_owned();
                    let lower = fname.to_ascii_lowercase();
                    if lower.ends_with(".gguf")
                        || lower.ends_with(".safetensors")
                        || lower == "config.json"
                    {
                        let len = entry.metadata().ok().map(|m| m.len()).unwrap_or(0);
                        Some((fname, len))
                    } else {
                        None
                    }
                })
                .collect();
            files.sort();
            for (fname, len) in files {
                hasher.update(fname.as_bytes());
                hasher.update(&len.to_le_bytes());
            }
        }
    } else if let Ok(meta) = std::fs::metadata(local_path) {
        hasher.update(&meta.len().to_le_bytes());
    }
    let hex = hasher.finalize().to_hex();
    Some(format!("local:{name}:{anchor}:{}", &hex[..16]))
}

/// Build a [`protocol::GetClusterAssignmentRequest`] with topology-aware GPU hardware telemetry.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_cluster_assignment_request(
    peer_id: &str,
    allocation_request: protocol::AllocationRequest,
    profile: &super::HardwareProfile,
    pledge: &super::ResourcePledge,
    config: &super::Config,
    resolved_gpu_target: Option<&super::builders::ResolvedGpuTarget>,
    startup_calibration: Option<&crate::gpu_topology::CalibrationMetrics>,
    total_layers_hint: Option<u16>,
    model_hash: Option<String>,
    currently_loaded_range: Option<LayerRange>,
    model_spec_hint: Option<protocol::ClusterModelSpec>,
) -> protocol::GetClusterAssignmentRequest {
    let hardware = super::builders::build_worker_hardware_telemetry_with_topology(
        profile,
        pledge,
        config,
        resolved_gpu_target,
        startup_calibration,
    );
    protocol::GetClusterAssignmentRequest {
        peer_id: peer_id.to_string(),
        allocation_request,
        hardware,
        link_rtt_ms: None,
        total_layers_hint,
        model_hash,
        currently_loaded_range,
        model_spec_hint,
    }
}

/// Fail-closed gate for manual `--layers start-end` against coordinator replies.
///
/// Returns `Ok(true)` when the worker may proceed to load `[start, end)`,
/// `Ok(false)` when the coordinator placed the worker in `Standby` (skip load),
/// and `Err(...)` when a `Conflict` / overlap or explicit rejection is reported.
pub(super) fn evaluate_manual_assignment_response(
    resp: &protocol::ClusterAssignmentResponse,
    start: u16,
    end: u16,
    allow_layer_overlap: bool,
) -> Result<bool> {
    // Fail closed only on overlaps that actually touch *this* worker's claim. Two
    // other peers may intentionally replicate a stage elsewhere in the plan
    // (`--allow-layer-overlap`); that must not block an unrelated manual worker.
    let claim_overlap_layers: u16 = resp
        .layer_overlaps
        .iter()
        .map(|o| o.end.min(end).saturating_sub(o.start.max(start)))
        .sum();
    if !allow_layer_overlap && claim_overlap_layers > 0 {
        bail!(
            "coordinator rejected manual --layers {start}-{end} due to layer overlap conflict (overlapping_layers={claim_overlap_layers}, reason={})",
            resp.reason
        );
    }
    // A version-skewed coordinator may report an overlap count without a span
    // breakdown. Never trust the scoped sum in that case: an unverifiable overlap
    // report with `--allow-layer-overlap` off is a conflict until proven local.
    if !allow_layer_overlap && resp.overlapping_layer_count > 0 && resp.layer_overlaps.is_empty() {
        bail!(
            "coordinator rejected manual --layers {start}-{end} due to layer overlap conflict (overlapping_layers={}, reason={})",
            resp.overlapping_layer_count,
            resp.reason
        );
    }
    if let Some(assign) = resp.assignment.as_ref() {
        if assign.mode == protocol::AssignmentMode::Standby {
            info!(
                plan_epoch = resp.plan_epoch,
                reason = ?assign.standby_reason,
                "coordinator assigned Standby for manual --layers (skipping shard download)"
            );
            return Ok(false);
        }
    } else if !resp.reason.is_empty() {
        bail!("coordinator rejected manual --layers: {}", resp.reason);
    }
    if !resp.layer_overlaps.is_empty() {
        warn!(
            overlaps = ?resp.layer_overlaps,
            "coordinator reported manual layer overlap conflict (--allow-layer-overlap active)"
        );
    }
    Ok(true)
}

/// Monotonic `(gateway_boot_id, plan_epoch)` fencing: resets `last_epoch` when
/// `gateway_boot_id` changes and rejects stale `resp_epoch < *last_epoch`.
pub fn accept_assignment_epoch(
    last_boot_id: &mut Option<String>,
    last_epoch: &mut u64,
    resp_boot_id: &str,
    resp_epoch: u64,
) -> bool {
    if last_boot_id.as_deref() != Some(resp_boot_id) {
        *last_boot_id = Some(resp_boot_id.to_string());
        *last_epoch = resp_epoch;
        return true;
    }
    if resp_epoch < *last_epoch {
        return false;
    }
    *last_epoch = resp_epoch;
    true
}

struct ClaimedLayers {
    range: LayerRange,
    split_donor_peer: Option<protocol::PeerId>,
    split_donor_retained: Option<LayerRange>,
}

/// Actionable coverage diagnostic when `--layers auto` claims only part of the uncovered gap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutoLayerGapDiagnostic {
    pub claimed: LayerRange,
    pub uncovered_ranges: Vec<LayerRange>,
    pub uncovered_layers: u16,
    /// Minimum additional raw RAM (MB) needed with `--kv-quant turboquant` (`4.8x` capacity multiplier).
    pub min_ram_mb_turboquant: u32,
    /// Minimum additional dedicated VRAM/RAM (MB) needed in `fp16` (`1.0x` multiplier).
    pub min_vram_mb_fp16: u32,
}

/// Compute remaining coverage gap and minimum memory needed when `--layers auto` leaves uncovered spans.
pub fn compute_auto_layer_gap_diagnostic(
    claimed: LayerRange,
    uncovered_ranges: Vec<LayerRange>,
    layer_mem_mb: u32,
) -> Option<AutoLayerGapDiagnostic> {
    let uncovered_layers: u16 = uncovered_ranges
        .iter()
        .map(|r| r.end.saturating_sub(r.start))
        .sum();
    if uncovered_layers == 0 {
        return None;
    }
    let min_vram_mb_fp16 = u32::from(uncovered_layers).saturating_mul(layer_mem_mb.max(1));
    let tq_mult = f64::from(KvQuantMode::TurboQuant.capacity_multiplier(false));
    let min_ram_mb_turboquant = (f64::from(min_vram_mb_fp16) / tq_mult).ceil() as u32;
    Some(AutoLayerGapDiagnostic {
        claimed,
        uncovered_ranges,
        uncovered_layers,
        min_ram_mb_turboquant,
        min_vram_mb_fp16,
    })
}

/// Format an actionable warning describing the still-uncovered layer spans and minimum RAM/VRAM required.
pub fn format_auto_layer_gap_warning(diag: &AutoLayerGapDiagnostic) -> String {
    let spans: Vec<String> = diag
        .uncovered_ranges
        .iter()
        .map(|r| format!("[{}..{}]", r.start, r.end))
        .collect();
    format!(
        "claimed layers [{}..{}], but {} layer(s) remain uncovered ({}); add another worker with at least {} MB ({:.2} GB) RAM under --kv-quant turboquant or {} MB ({:.2} GB) VRAM/RAM in fp16",
        diag.claimed.start,
        diag.claimed.end,
        diag.uncovered_layers,
        spans.join(", "),
        diag.min_ram_mb_turboquant,
        f64::from(diag.min_ram_mb_turboquant) / 1024.0,
        diag.min_vram_mb_fp16,
        f64::from(diag.min_vram_mb_fp16) / 1024.0,
    )
}

/// Exponential backoff with `±20%` jitter for worker auto-re-registration.
///
/// Starts at `500 ms`, doubles up to `15s` for transient network/restart errors
/// (or `60s` for explicit auth/allowlist rejections), and resets to `500 ms` on
/// `accepted=1`.
#[derive(Debug, Clone)]
pub struct ReconnectBackoff {
    current_ms: u64,
    attempts: u32,
}

impl Default for ReconnectBackoff {
    fn default() -> Self {
        Self::new()
    }
}

impl ReconnectBackoff {
    pub const INITIAL_MS: u64 = 500;
    pub const MAX_TRANSIENT_MS: u64 = 15_000;
    pub const MAX_AUTH_MS: u64 = 60_000;

    /// Create a new backoff starting at `500 ms`.
    pub fn new() -> Self {
        Self {
            current_ms: Self::INITIAL_MS,
            attempts: 0,
        }
    }

    /// Number of failed attempts since the last reset.
    pub fn attempts(&self) -> u32 {
        self.attempts
    }

    /// Reset backoff to `500 ms` and zero attempts after a successful registration.
    pub fn reset(&mut self) {
        self.current_ms = Self::INITIAL_MS;
        self.attempts = 0;
    }

    /// Compute the next delay with `±20%` jitter and advance the exponential state.
    pub fn next_delay(&mut self, auth_rejected: bool) -> Duration {
        let mut rand_byte = [0u8; 1];
        let jitter_pct: i64 = if getrandom::getrandom(&mut rand_byte).is_ok() {
            (i64::from(rand_byte[0]) % 41) - 20
        } else {
            0
        };
        self.next_delay_with_jitter_pct(auth_rejected, jitter_pct)
    }

    /// Deterministic variant of [`Self::next_delay`] for unit testing (`jitter_pct` clamped to `-20..=20`).
    pub fn next_delay_with_jitter_pct(&mut self, auth_rejected: bool, jitter_pct: i64) -> Duration {
        let cap = if auth_rejected {
            Self::MAX_AUTH_MS
        } else {
            Self::MAX_TRANSIENT_MS
        };
        let base = self.current_ms.min(cap);
        let clamped_pct = jitter_pct.clamp(-20, 20);
        let jittered = ((base as i64 * (100 + clamped_pct)) / 100).max(100) as u64;
        self.current_ms = self.current_ms.saturating_mul(2).min(cap);
        self.attempts = self.attempts.saturating_add(1);
        Duration::from_millis(jittered)
    }
}

/// Return `true` when an error message represents an explicit authentication,
/// cluster-secret, or allowlist rejection (as opposed to transient unreachability
/// or `"unknown peer, register first"`).
pub fn is_auth_rejection_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    if lower.contains("unknown peer") {
        return false;
    }
    lower.contains("cluster key")
        || lower.contains("admission")
        || lower.contains("allowlist")
        || lower.contains("revoked")
        || lower.contains("join rejected")
}

/// Check registered remote peers for build SHA mismatches against `gateway_sha`
/// (or SHA changes across reconnects) and emit `warn!` logs without rejecting peers.
pub(crate) fn check_and_warn_peer_build_shas(
    seen: &mut HashMap<String, Option<String>>,
    peers: &[PeerCapability],
    local_peer_id: &str,
    gateway_sha: &str,
) -> Vec<String> {
    let mut warnings = Vec::new();
    for peer in peers {
        if peer.peer_id == local_peer_id {
            continue;
        }
        let host_ip = peer
            .listen_addr
            .split(':')
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or("unknown");
        match seen.get(&peer.peer_id) {
            None => {
                if let Some(peer_sha) = peer.build_sha.as_deref() {
                    if peer_sha != gateway_sha && peer_sha != "unknown" && gateway_sha != "unknown"
                    {
                        let msg = format!(
                            "peer {} ({host_ip}) registered with build_sha={peer_sha} != gateway_sha={gateway_sha}",
                            short(&peer.peer_id)
                        );
                        warn!(
                            peer = %short(&peer.peer_id),
                            host_ip = %host_ip,
                            peer_sha = %peer_sha,
                            gateway_sha = %gateway_sha,
                            "peer build SHA mismatch (warn-only)"
                        );
                        warnings.push(msg);
                    }
                }
                seen.insert(peer.peer_id.clone(), peer.build_sha.clone());
            }
            Some(prev_sha) if prev_sha != &peer.build_sha => {
                let msg = format!(
                    "peer {} ({host_ip}) reconnected with changed build_sha: {:?} -> {:?}",
                    short(&peer.peer_id),
                    prev_sha,
                    peer.build_sha
                );
                warn!(
                    peer = %short(&peer.peer_id),
                    host_ip = %host_ip,
                    prev_sha = ?prev_sha,
                    new_sha = ?peer.build_sha,
                    gateway_sha = %gateway_sha,
                    "peer reconnected with changed build SHA"
                );
                warnings.push(msg);
                seen.insert(peer.peer_id.clone(), peer.build_sha.clone());
            }
            _ => {}
        }
    }
    warnings
}

struct BootstrapReregisterTarget<'a> {
    bootstrap_specs: &'a [String],
    dns_seeds: &'a [String],
    range: &'a Arc<std::sync::RwLock<Option<LayerRange>>>,
    has_knowledge: bool,
    rag_private: bool,
}

async fn attempt_bootstrap_reregister(
    net: &Arc<ControlPlaneNetwork>,
    target: BootstrapReregisterTarget<'_>,
    backoff: &mut ReconnectBackoff,
    shutdown: &mut watch::Receiver<bool>,
) -> bool {
    let BootstrapReregisterTarget {
        bootstrap_specs,
        dns_seeds,
        range,
        has_knowledge,
        rag_private,
    } = target;
    loop {
        for spec in bootstrap_specs {
            let _ = net.connect_bootstrap(spec).await;
        }
        if !dns_seeds.is_empty() {
            let _ = net.bootstrap_dns_seeds().await;
        }

        if net.bootstrap_peers().is_empty() {
            let delay = backoff.next_delay(false);
            debug!(
                attempt = backoff.attempts(),
                backoff_ms = delay.as_millis() as u64,
                dns_seeds = ?dns_seeds,
                "no remote bootstrap peers resolved yet; backing off"
            );
            tokio::select! {
                _ = tokio::time::sleep(delay) => {}
                _ = shutdown.changed() => return false,
            }
            continue;
        }

        match net.register_with_bootstrap().await {
            Ok(accepted) if accepted > 0 => {
                if has_knowledge && !rag_private {
                    let _ = net.publish_knowledge().await;
                }
                let attempts = backoff.attempts().saturating_add(1);
                let span = range.read().ok().and_then(|g| *g);
                match span {
                    Some(r) => info!(
                        accepted,
                        attempts,
                        start = r.start,
                        end = r.end,
                        "re-registered with gateway accepted={accepted} after {attempts} attempts, layers=[{},{})",
                        r.start,
                        r.end
                    ),
                    None => info!(
                        accepted,
                        attempts,
                        "re-registered with gateway accepted={accepted} after {attempts} attempts"
                    ),
                }
                backoff.reset();
                return true;
            }
            Ok(_) => {
                let delay = backoff.next_delay(false);
                debug!(
                    attempt = backoff.attempts(),
                    backoff_ms = delay.as_millis() as u64,
                    "gateway returned accepted=0; backing off"
                );
                tokio::select! {
                    _ = tokio::time::sleep(delay) => {}
                    _ = shutdown.changed() => return false,
                }
            }
            Err(err) => {
                let err_str = err.to_string();
                let auth_rejected = is_auth_rejection_error(&err_str);
                let delay = backoff.next_delay(auth_rejected);
                if auth_rejected {
                    error!(
                        attempt = backoff.attempts(),
                        backoff_ms = delay.as_millis() as u64,
                        error = %err_str,
                        "gateway rejected re-registration (auth/allowlist); retrying with slow backoff"
                    );
                } else {
                    info!(
                        attempt = backoff.attempts(),
                        backoff_ms = delay.as_millis() as u64,
                        error = %err_str,
                        "re-registration attempt failed; backing off"
                    );
                }
                tokio::select! {
                    _ = tokio::time::sleep(delay) => {}
                    _ = shutdown.changed() => return false,
                }
            }
        }
    }
}

/// Return `true` when this node should run worker-style bootstrap
/// re-registration. A `serve` coordinator with no upstream `--bootstrap-peers`
/// is the cluster seed itself and must never try to re-register against an
/// empty bootstrap list (even when `--dns-seed` is set for K8s peer discovery).
pub(crate) fn should_run_worker_reregister(
    is_serve_coordinator: bool,
    bootstrap_specs: &[String],
    dns_seeds: &[String],
) -> bool {
    if is_serve_coordinator && bootstrap_specs.is_empty() {
        return false;
    }
    !bootstrap_specs.is_empty() || !dns_seeds.is_empty()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum AutoPlanUpdate {
    Assign(LayerRange),
    Standby {
        reason_code: Option<protocol::StandbyReason>,
        reason: Option<String>,
    },
}

pub(super) fn evaluate_auto_poll_response(
    last_gateway_boot_id: &mut Option<String>,
    last_plan_epoch: &mut u64,
    current_range: Option<LayerRange>,
    resp: &protocol::ClusterAssignmentResponse,
) -> Option<AutoPlanUpdate> {
    if !accept_assignment_epoch(
        last_gateway_boot_id,
        last_plan_epoch,
        &resp.gateway_boot_id,
        resp.plan_epoch,
    ) {
        return None;
    }
    let assign = resp.assignment.as_ref()?;
    if assign.mode == protocol::AssignmentMode::Standby {
        if current_range.is_some() {
            return Some(AutoPlanUpdate::Standby {
                reason_code: assign.standby_reason_code,
                reason: assign.standby_reason.clone(),
            });
        }
        return None;
    }
    let new_range = assign.range?;
    if current_range != Some(new_range) {
        return Some(AutoPlanUpdate::Assign(new_range));
    }
    None
}

pub(super) struct StandbyPollContext {
    pub(super) hardware: protocol::WorkerHardwareTelemetry,
    pub(super) total_layers_hint: Option<u16>,
    pub(super) model_hash: Option<String>,
    pub(super) last_gateway_boot_id: Option<String>,
    pub(super) last_plan_epoch: u64,
    pub(super) promote_tx: tokio::sync::mpsc::UnboundedSender<AutoPlanUpdate>,
}

/// Background supervisor that:
/// 1. Watches for peer build SHA mismatches / changes on the gateway registry.
/// 2. Detects gateway restarts or transport drops and drives exponential-backoff
///    auto-re-registration for `contribute` / worker nodes.
/// 3. Polls the coordinator when in `Standby` so `plan_epoch` advances promote
///    the worker cleanly without requiring a manual restart.
#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_membership_supervisor(
    net: Arc<ControlPlaneNetwork>,
    is_serve_coordinator: bool,
    bootstrap_specs: Vec<String>,
    dns_seeds: Vec<String>,
    range: Arc<std::sync::RwLock<Option<LayerRange>>>,
    has_knowledge: bool,
    rag_private: bool,
    probe_interval: Duration,
    mut standby_ctx: Option<StandbyPollContext>,
    mut shutdown: watch::Receiver<bool>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(probe_interval.max(Duration::from_millis(500)));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut seen_shas: HashMap<String, Option<String>> = HashMap::new();
        let mut consecutive_failures: u32 = 0;
        let mut backoff = ReconnectBackoff::new();
        let mut standby_ticks: u32 = 0;

        loop {
            tokio::select! {
                _ = ticker.tick() => {}
                _ = shutdown.changed() => return,
            }

            let registered = net.registry().registered();
            let _ = check_and_warn_peer_build_shas(
                &mut seen_shas,
                &registered,
                net.local_peer_id(),
                crate::cli::HARMONY_GIT_SHA,
            );

            if !should_run_worker_reregister(is_serve_coordinator, &bootstrap_specs, &dns_seeds) {
                continue;
            }

            let current_bootstrap = net.bootstrap_peers();
            let mut needs_reregister = current_bootstrap.is_empty();
            let mut loss_reason = if current_bootstrap.is_empty() {
                Some("no active bootstrap peers".to_string())
            } else {
                None
            };

            for peer in &current_bootstrap {
                if !net.transport().is_connected(peer) {
                    consecutive_failures = consecutive_failures.saturating_add(1);
                    needs_reregister = true;
                    loss_reason = Some(format!("transport disconnected from {}", short(peer)));
                    break;
                }
                if let Err(err) = net.ping_peer(peer).await {
                    consecutive_failures = consecutive_failures.saturating_add(1);
                    if consecutive_failures >= 2 {
                        needs_reregister = true;
                        loss_reason = Some(format!(
                            "bootstrap probe failed {} consecutive times on {}: {err}",
                            consecutive_failures,
                            short(peer)
                        ));
                        break;
                    }
                } else {
                    consecutive_failures = 0;
                }
            }

            if !needs_reregister {
                if let Some(ctx) = standby_ctx.as_mut() {
                    standby_ticks = standby_ticks.saturating_add(1);
                    if standby_ticks >= 3 {
                        standby_ticks = 0;
                        if let Some(peer) = current_bootstrap.first() {
                            let current_range = range.read().ok().and_then(|g| *g);
                            let req = protocol::GetClusterAssignmentRequest {
                                peer_id: net.local_peer_id().clone(),
                                allocation_request: protocol::AllocationRequest::Auto,
                                hardware: ctx.hardware.clone(),
                                link_rtt_ms: None,
                                total_layers_hint: ctx.total_layers_hint,
                                model_hash: ctx.model_hash.clone(),
                                currently_loaded_range: current_range,
                                model_spec_hint: None,
                            };
                            if let Ok(resp) = net.request_cluster_assignment(peer, req).await {
                                if let Some(update) = evaluate_auto_poll_response(
                                    &mut ctx.last_gateway_boot_id,
                                    &mut ctx.last_plan_epoch,
                                    current_range,
                                    &resp,
                                ) {
                                    match &update {
                                        AutoPlanUpdate::Assign(new_range) => {
                                            if let Some(old) = current_range {
                                                info!(
                                                    plan_epoch = resp.plan_epoch,
                                                    old_start = old.start,
                                                    old_end = old.end,
                                                    start = new_range.start,
                                                    end = new_range.end,
                                                    "auto worker layer slice updated on plan_epoch advance"
                                                );
                                            } else {
                                                info!(
                                                    plan_epoch = resp.plan_epoch,
                                                    start = new_range.start,
                                                    end = new_range.end,
                                                    "Standby peer promoted on plan_epoch advance"
                                                );
                                            }
                                        }
                                        AutoPlanUpdate::Standby {
                                            reason_code,
                                            reason,
                                        } => {
                                            info!(
                                                plan_epoch = resp.plan_epoch,
                                                standby_reason = ?reason_code,
                                                reason = ?reason,
                                                "auto worker demoted to Standby on plan_epoch advance"
                                            );
                                        }
                                    }
                                    let _ = ctx.promote_tx.send(update);
                                }
                            }
                        }
                    }
                }
                continue;
            }

            warn!(
                reason = %loss_reason.as_deref().unwrap_or("bootstrap connection lost"),
                bootstrap_peers = ?bootstrap_specs,
                "lost gateway registration/connectivity; starting auto-re-registration"
            );

            if !attempt_bootstrap_reregister(
                &net,
                BootstrapReregisterTarget {
                    bootstrap_specs: &bootstrap_specs,
                    dns_seeds: &dns_seeds,
                    range: &range,
                    has_knowledge,
                    rag_private,
                },
                &mut backoff,
                &mut shutdown,
            )
            .await
            {
                return;
            }
            consecutive_failures = 0;
        }
    })
}

#[cfg(test)]
#[path = "membership_tests.rs"]
mod tests;
