//! Wires the planes together: profile -> pledge -> knowledge -> engine ->
//! bind & join -> claim layers -> load slice -> register -> publish -> serve.
//!
//! This is the only layer allowed to know about the control, compute and
//! knowledge planes. They are connected through trait objects: [`NodeHandler`]
//! (a `RequestHandler` handed to the network), `InferenceEngine`,
//! `DraftGenerator` and `EmbeddingProvider`.

pub(crate) mod advisor_commands;
mod bench;
mod builders;
mod membership;
pub mod model_catalog;
pub mod model_providers;
mod query;
mod runner;
pub mod scanner;

#[cfg(test)]
#[path = "resource_wiring_tests.rs"]
mod resource_wiring_tests;
#[cfg(test)]
mod tests;

use crate::audit_log::spawn_work_receipt_audit_log;
use crate::cli::swarm_config::{detect_primary_lan_ip, SwarmJoinUri};
use crate::cli::Config;
use crate::client::{ClientConfig, GenerationReport, SwarmClient};
use crate::handler::{HandlerStats, NodeHandler, SharedEngine};
use crate::http_api::{spawn_http_api_with_tls, HttpApiState, HttpTlsConfig};
use crate::lora_sync::{load_adapters_from_dir_with_security, AdapterStore};
use crate::profiler::{HardwareProfile, ResourcePledge};
use crate::rag::{self, KnowledgeState};
use crate::rlm_dispatch::DeepResearchReport;
use crate::rlm_planner::DEFAULT_SCRIPT;
use anyhow::{bail, Context, Result};
use builders::{
    build_drafter, build_engine, derive_cluster_secret_key, fallback_total_layers,
    read_allowed_peers_from_file, read_api_key_from_file, read_cluster_secret_from_file,
    BuiltEngine,
};
pub use builders::{
    default_gpu_vram_pledge_gb, infer_total_layers_from_sibling_config, read_api_key_file_sync,
};
use compute_plane::{RuntimeInfo, SwarmTokenizer};
use control_plane::{
    AdmissionConfig, AllowlistConfig, ControlPlaneNetwork, LayerPlan, NetworkConfig,
    TransportConfig,
};
use knowledge_plane::{EmbeddingProvider, RetrievedChunk};
use latency_engine::ActivationQuantizer;
pub use membership::{
    compute_auto_layer_gap_diagnostic, format_auto_layer_gap_warning, AutoLayerGapDiagnostic,
};
use membership::{
    node_role, resolve_addr, spawn_load_reporter, spawn_membership_supervisor, spawn_session_reaper,
};
use protocol::{
    DraftGenerator, ExecutionMode, InferenceEngine, KvMemoryStats, LayerRange, QueryAnswerer,
};
use std::collections::HashSet;
use std::net::SocketAddr;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, RwLock};
use std::time::Duration;
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;
use tracing::{info, warn};

/// Most prompt tokens (retrieved context plus query) sent into the pipeline.
pub const MAX_CONTEXT_TOKENS: usize = 1024;
/// `--deep-research` retrieves at least this many chunks: its value is in breadth.
pub const DEEP_RESEARCH_MIN_TOP_K: u32 = 24;
pub(super) const DEFAULT_TOTAL_LAYERS: u16 = 32;
pub(super) const UNKNOWN_TOTAL_LAYERS: u16 = 0;

/// Probe localhost AI runtimes with a short timeout per endpoint.
pub async fn discover_local_runtimes() -> Vec<RuntimeInfo> {
    crate::profiler::detect_runtimes(Duration::from_millis(250)).await
}

/// Which kind of backend serves inference; decides what this node may host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineKind {
    /// Deterministic mock; hosts layer slices.
    Mock,
    /// Pure-Rust candle transformer; hosts a real layer slice, and its first
    /// stage embeds token ids itself.
    Candle,
    /// Caller-supplied engine; assumed to host layer slices.
    Custom,
    /// Serves the whole model at the token level: llama-server or native GGUF.
    WholeModel,
    /// A text-only runtime (Ollama, LM Studio, ...): it can embed and draft
    /// text but cannot verify token ids, so it hosts no inference at all.
    TextOnly,
}

impl EngineKind {
    pub fn hosts_slices(self) -> bool {
        matches!(
            self,
            EngineKind::Mock | EngineKind::Custom | EngineKind::Candle
        )
    }

    /// How a node of this kind executes its layers.
    pub fn execution_mode(self) -> ExecutionMode {
        match self {
            EngineKind::WholeModel => ExecutionMode::WholeModelToken,
            _ => ExecutionMode::TensorSlice,
        }
    }
}

#[cfg(test)]
use runner::{run_plan, RunPlan};

/// Outcome of [`Orchestrator::answer_query`].
#[derive(Debug, Clone)]
pub struct QueryReport {
    /// Retrieved context, best first (local and remote merged).
    pub chunks: Vec<RetrievedChunk>,
    pub prompt_tokens: usize,
    /// Prefill chunks the scheduler planned for the context.
    pub prefill_chunks: usize,
    /// `None` when generation was disabled (`--generate-tokens 0`) or the
    /// query went through the recursive planner.
    pub generation: Option<GenerationReport>,
    /// The generated tokens decoded with the swarm tokenizer, or the planner's
    /// synthesised answer.
    pub answer: Option<String>,
    /// Set when the recursive (Starlark) planner answered the query.
    pub deep_research: Option<DeepResearchReport>,
}

pub struct Orchestrator {
    config: Config,
    net: Arc<ControlPlaneNetwork>,
    handler: Arc<NodeHandler>,
    range: Arc<RwLock<Option<LayerRange>>>,
    profile: HardwareProfile,
    pledge: ResourcePledge,
    total_layers: u16,
    kind: EngineKind,
    embedder: Arc<dyn EmbeddingProvider>,
    knowledge: Option<Arc<KnowledgeState>>,
    drafter: Arc<dyn DraftGenerator>,
    tokenizer: Arc<dyn SwarmTokenizer>,
    answerer: Option<Arc<dyn QueryAnswerer>>,
    shutdown_tx: watch::Sender<bool>,
    tasks: Vec<JoinHandle<()>>,
    next_draft_id: Arc<AtomicU64>,
    cluster_secret: Option<String>,
    cluster_secret_auto_generated: bool,
    initial_credentials_reveal: bool,
    http_tls_enabled: bool,
    last_gateway_boot_id: Option<String>,
    last_plan_epoch: u64,
    loaded_range: Option<LayerRange>,
    cluster_model_spec: Option<protocol::ClusterModelSpec>,
    /// Coordinator-published BLAKE3 root pins for P2P weight-shard transfers
    /// (`ClusterModelSpec::expected_shard_roots`). Empty = unpinned.
    coordinator_shard_pins: Vec<protocol::ShardRootPin>,
    resource_lease: Option<builders::OwnedResourceLease>,
    resolved_gpu_target: Option<builders::ResolvedGpuTarget>,
    startup_calibration: Option<crate::gpu_topology::CalibrationMetrics>,
}

fn validate(config: &Config) -> Result<()> {
    if std::env::var_os("HARMONY_ALLOW_UNAUTHENTICATED_SWARM").is_some_and(|v| {
        let s = v.to_string_lossy();
        let trimmed = s.trim();
        !trimmed.is_empty() && trimmed != "0" && !trimmed.eq_ignore_ascii_case("false")
    }) {
        bail!(
            "HARMONY_ALLOW_UNAUTHENTICATED_SWARM is disabled: Harmony Sovereign enforces mandatory 256-bit shared-key cluster admission for all nodes"
        );
    }
    if let Some(err) = config.join_uri_parse_error.as_deref() {
        bail!("{err}");
    }
    if config.http_tls_cert.is_some() != config.http_tls_key.is_some() {
        bail!("--http-tls-cert and --http-tls-key must both be provided together");
    }
    let _ = crate::http_api::parse_trusted_proxies(&config.trusted_proxies)
        .map_err(|e| anyhow::anyhow!("invalid --trusted-proxies entry: {e}"))?;
    let _ = crate::http_api::parse_cors_origins(&config.cors_allow_origins)
        .map_err(|e| anyhow::anyhow!("invalid --cors-allow-origins entry: {e}"))?;
    if config.query.is_some() && !config.mode.drives_queries() {
        bail!("--query needs --mode client or --mode hybrid; a swarm-node never drives queries");
    }
    if config.total_layers == Some(0) {
        bail!("--total-layers must be positive");
    }
    if let Some(repo) = config.hf_model.as_deref() {
        let _ = crate::hf_fetch::parse_hf_model_spec(repo, config.hf_revision.as_deref())?;
    } else if config.hf_revision.is_some() {
        bail!("--hf-revision requires --hf-model");
    }
    if config.air_gapped {
        for seed in &config.dns_seed {
            let is_loopback_socket = seed
                .trim()
                .parse::<SocketAddr>()
                .is_ok_and(|sock| sock.ip().is_loopback());
            if !is_loopback_socket {
                bail!(
                    "external --dns-seed '{seed}' is blocked in --air-gapped mode; use --bootstrap-peers"
                );
            }
        }
    }
    Ok(())
}

fn resolve_rag_privacy_defaults(config: &mut Config) {
    if !config.rag_private_explicit
        && (config.air_gapped || (config.serve_http && config.knowledge_dir.is_none()))
    {
        config.rag_private = true;
    }
}

impl Orchestrator {
    /// Profile the machine, ingest knowledge, build the configured engine,
    /// and join the swarm.
    pub async fn start(mut config: Config) -> Result<Self> {
        if config.air_gapped {
            config.lan_discovery = false;
            config.trusted_providers =
                crate::cli::config::sanitize_air_gapped_providers(&config.trusted_providers);
        }
        resolve_rag_privacy_defaults(&mut config);
        validate(&config)?;
        if config.probe_environment || config.data_dir.is_some() {
            if let Some(profile_path) = crate::onboarding::inherit_saved_profile(&mut config)? {
                info!(
                    path = %profile_path.display(),
                    ram_gb = ?config.contribute_ram_gb,
                    vram_gb = ?config.contribute_vram_gb,
                    rag_max_context_tokens = config.rag_max_context_tokens,
                    "inherited resource configuration from node-profile.json"
                );
            }
        }
        let (sanitized_api_key, placeholder_api) =
            scanner::sanitize_secret_option(config.api_key.take().map(|z| z.to_string()));
        if placeholder_api {
            config.api_key_was_placeholder = true;
            warn!(
                "ignoring placeholder HARMONY_API_KEY / --api-key value; generating fresh 256-bit CSPRNG token"
            );
        }
        config.api_key = if let Some(key) = sanitized_api_key {
            Some(key.into())
        } else if let Some(path) = config.api_key_file.as_deref() {
            Some(read_api_key_from_file(path).await?.into())
        } else {
            None
        };

        let (sanitized_cluster_secret, placeholder_cluster) =
            scanner::sanitize_secret_option(config.cluster_secret.take().map(|z| z.to_string()));
        if placeholder_cluster {
            config.cluster_secret_was_placeholder = true;
            warn!(
                "ignoring placeholder HARMONY_CLUSTER_SECRET / --cluster-secret value; generating fresh 256-bit CSPRNG cluster secret"
            );
        }
        config.cluster_secret = sanitized_cluster_secret.map(Into::into);

        let data_dir = scanner::resolve_data_dir(config.data_dir.as_deref());
        if config.serve_http && config.api_key.is_none() {
            if config.probe_environment {
                let state = scanner::load_or_create_api_token_state(&data_dir)?;
                info!(
                    path = %state.path.display(),
                    created = state.created,
                    "resolved 256-bit dashboard API token from node-profile.json"
                );
                config.api_key = Some(state.token.into());
                config.initial_credentials_reveal = !state.credentials_revealed;
            } else if config.data_dir.is_some() {
                if let Some(token) = scanner::load_api_token_from_profile(&data_dir)? {
                    let revealed = scanner::load_credentials_revealed(&data_dir)?;
                    config.api_key = Some(token.into());
                    config.initial_credentials_reveal = !revealed;
                } else if config.api_key_was_placeholder {
                    let state = scanner::load_or_create_api_token_state(&data_dir)?;
                    config.api_key = Some(state.token.into());
                    config.initial_credentials_reveal = !state.credentials_revealed;
                }
            } else if config.api_key_was_placeholder {
                config.api_key = Some(scanner::generate_api_token()?.into());
                config.initial_credentials_reveal = true;
            }
        }
        let listen_sock_addr = if let Ok(sock) = config.listen_addr.parse::<SocketAddr>() {
            sock
        } else {
            resolve_addr(&config.listen_addr).await?
        };
        let is_non_loopback = !listen_sock_addr.ip().is_loopback();
        let has_allowlist = !config.allowed_peers.is_empty() || config.allowed_peers_file.is_some();

        if is_non_loopback
            && !config.allow_unauthenticated_cluster
            && config
                .cluster_secret
                .as_deref()
                .is_some_and(|s| scanner::is_public_default_cluster_secret(s.as_str()))
        {
            bail!(
                "Refusing to start on non-loopback address {} with a known public default cluster secret. Set a unique 256-bit secret (`openssl rand -hex 32`) via HARMONY_CLUSTER_SECRET / --cluster-secret / --cluster-secret-file, or pass --allow-unauthenticated-cluster for local-only testing.",
                config.listen_addr
            );
        }

        let has_invite = config.invite_sig.is_some();
        if let Some(exp) = config.invite_exp_sec {
            if crate::cli::swarm_config::now_unix_sec() > exp {
                bail!("swarm invite token has expired (exp={exp})");
            }
        }

        let is_joining_node = !config.bootstrap_peers.is_empty() || !config.dns_seed.is_empty();
        if config.cluster_secret.is_none() && config.cluster_secret_file.is_none() && !has_invite {
            if config.allow_unauthenticated_cluster {
                if !has_allowlist {
                    warn!(
                        listen_addr = %config.listen_addr,
                        "--allow-unauthenticated-cluster is active: binding cluster without a shared cluster_secret or peer allowlist"
                    );
                }
            } else if config.cluster_secret_was_placeholder {
                if is_joining_node {
                    bail!(
                        "Join rejected: placeholder HARMONY_CLUSTER_SECRET is not allowed when joining a swarm. Copy the Join URI or HARMONY_CLUSTER_SECRET from your seed node."
                    );
                }
                if config.probe_environment || config.data_dir.is_some() {
                    let state = scanner::load_or_create_cluster_secret_state(&data_dir)?;
                    config.cluster_secret = Some(state.token.into());
                    config.cluster_secret_auto_generated = true;
                    config.initial_credentials_reveal |= !state.credentials_revealed;
                } else {
                    config.cluster_secret = Some(scanner::generate_cluster_secret()?.into());
                    config.cluster_secret_auto_generated = true;
                    config.initial_credentials_reveal = true;
                }
            } else if config.probe_environment || (is_non_loopback && !has_allowlist) {
                if is_joining_node {
                    if config.probe_environment || config.data_dir.is_some() {
                        if let Some(saved) = scanner::load_cluster_secret_from_profile(&data_dir)? {
                            config.cluster_secret = Some(saved.into());
                        } else if !has_allowlist {
                            bail!(
                                "Joining a swarm requires the seed node's 256-bit cluster secret. Pass --join swarm://<PEER_ID>@<HOST>:<PORT>?token=<KEY>, set HARMONY_CLUSTER_SECRET / --cluster-secret, or run 'harmony' and choose [2] Join an existing Swarm."
                            );
                        }
                    } else {
                        bail!(
                            "Joining a non-loopback swarm requires the seed node's 256-bit cluster secret. Pass --join swarm://<PEER_ID>@<HOST>:<PORT>?token=<KEY>, --cluster-secret, --allowed-peers, or --allow-unauthenticated-cluster."
                        );
                    }
                } else if !has_allowlist {
                    if config.probe_environment || config.data_dir.is_some() {
                        let state = scanner::load_or_create_cluster_secret_state(&data_dir)?;
                        info!(
                            path = %data_dir.join(crate::cli::swarm_config::CLUSTER_SECRET_FILENAME).display(),
                            created = state.created,
                            "resolved 256-bit cluster admission secret"
                        );
                        config.cluster_secret = Some(state.token.into());
                        config.cluster_secret_auto_generated = state.created;
                        config.initial_credentials_reveal |= !state.credentials_revealed;
                    } else {
                        config.cluster_secret = Some(scanner::generate_cluster_secret()?.into());
                        config.cluster_secret_auto_generated = true;
                        config.initial_credentials_reveal = true;
                    }
                }
            }
        } else if config.probe_environment
            && !is_joining_node
            && !scanner::load_credentials_revealed(&data_dir).unwrap_or(true)
        {
            config.initial_credentials_reveal = true;
        }
        let (profile, pledge, resource_lease, resolved_gpu_target, startup_calibration) =
            Self::detect_environment(&config).await;
        let embedder = rag::build_embedder(&config).await?;
        if config.tokenizer_path.is_none() {
            if let Some(repo_id) = &config.hf_model {
                let metadata = crate::hf_fetch::prepare_model_metadata_with_options(
                    repo_id,
                    config.hf_cache_dir.as_deref(),
                    crate::hf_fetch::HfFetchOptions {
                        revision: config.hf_revision.as_deref(),
                        allow_symlinks: config.allow_model_symlinks,
                        require_checksums: config.require_model_checksums,
                        air_gapped: config.air_gapped,
                        gguf_file: config.hf_gguf_file.as_deref(),
                    },
                )
                .await
                .with_context(|| format!("preparing Hugging Face model metadata for {repo_id}"))?;
                let hf_tok = metadata.cache_dir.join("tokenizer.json");
                if tokio::fs::symlink_metadata(&hf_tok).await.is_ok() {
                    config.tokenizer_path = Some(hf_tok);
                }
            }
        }
        let tokenizer = Self::load_tokenizer(&config).await?;
        let built = build_engine(&config, &pledge, &tokenizer).await?;
        let knowledge =
            Self::load_knowledge(&config, embedder.as_ref(), built.answerer.as_ref()).await?;
        let drafter = build_drafter(&config, tokenizer.as_ref()).await?;
        Self::launch(
            config,
            profile,
            pledge,
            resource_lease,
            resolved_gpu_target,
            startup_calibration,
            built,
            embedder,
            knowledge,
            drafter,
            tokenizer,
        )
        .await
    }

    /// Like [`Self::start`] with a caller-supplied engine (tests, embedding).
    /// The engine is trusted to match `kind`: slice-capable for `Custom`,
    /// whole-model token level for `WholeModel`.
    pub async fn start_with_engine(
        config: Config,
        engine: Box<dyn InferenceEngine>,
        kind: EngineKind,
    ) -> Result<Self> {
        Self::start_with_answerer(config, engine, kind, None).await
    }

    /// Like [`Self::start_with_engine`], also serving RLM sub-queries with
    /// `answerer`.
    pub async fn start_with_answerer(
        mut config: Config,
        engine: Box<dyn InferenceEngine>,
        kind: EngineKind,
        answerer: Option<Arc<dyn QueryAnswerer>>,
    ) -> Result<Self> {
        resolve_rag_privacy_defaults(&mut config);
        validate(&config)?;
        let (profile, pledge, resource_lease, resolved_gpu_target, startup_calibration) =
            Self::detect_environment(&config).await;
        let embedder = rag::build_embedder(&config).await?;
        let knowledge = Self::load_knowledge(&config, embedder.as_ref(), answerer.as_ref()).await?;
        let tokenizer = Self::load_tokenizer(&config).await?;
        let drafter = build_drafter(&config, tokenizer.as_ref()).await?;
        let total_layers = fallback_total_layers(&config);
        let prefer_lan_fp16 = kind == EngineKind::Candle && engine.prefers_lan_fp16();
        let built = BuiltEngine {
            engine,
            kind,
            total_layers,
            answerer,
            model_vocab: None,
            layer_mem_mb: None,
            prefer_lan_fp16,
            max_context_len: None,
            cluster_model_spec: None,
        };
        Self::launch(
            config,
            profile,
            pledge,
            resource_lease,
            resolved_gpu_target,
            startup_calibration,
            built,
            embedder,
            knowledge,
            drafter,
            tokenizer,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn launch(
        config: Config,
        profile: HardwareProfile,
        pledge: ResourcePledge,
        resource_lease: Option<builders::OwnedResourceLease>,
        resolved_gpu_target: Option<builders::ResolvedGpuTarget>,
        startup_calibration: Option<crate::gpu_topology::CalibrationMetrics>,
        built: BuiltEngine,
        embedder: Arc<dyn EmbeddingProvider>,
        knowledge: Option<Arc<KnowledgeState>>,
        drafter: Arc<dyn DraftGenerator>,
        tokenizer: Arc<dyn SwarmTokenizer>,
    ) -> Result<Self> {
        let http_tls = if config.serve_http {
            match (&config.http_tls_cert, &config.http_tls_key) {
                (Some(cert), Some(key)) => Some(
                    HttpTlsConfig::from_pem_files(cert, key)
                        .context("loading HTTP gateway TLS certificate/key")?,
                ),
                (None, None) => None,
                _ => bail!("--http-tls-cert and --http-tls-key must both be provided together"),
            }
        } else {
            None
        };
        let http_tls_enabled = http_tls.is_some();

        let BuiltEngine {
            engine,
            kind,
            mut total_layers,
            answerer,
            model_vocab,
            layer_mem_mb,
            prefer_lan_fp16,
            max_context_len,
            cluster_model_spec,
        } = built;
        if let Some(explicit) = config.total_layers {
            if total_layers > 0 && explicit != total_layers {
                bail!(
                    "--total-layers {explicit} conflicts with the model-reported {total_layers} layers"
                );
            }
            total_layers = explicit;
        }
        // API/chat edge nodes infer total layers from registered workers when
        // the user did not pass --total-layers.
        if let Some(vocab) = model_vocab {
            if tokenizer.vocab_size() > vocab {
                bail!(
                    "the tokenizer has {} ids but the model only {vocab} vocabulary rows; \
                     pass the model's own --tokenizer-path",
                    tokenizer.vocab_size()
                );
            }
        }
        if config.wire_dtype_explicit {
            info!(
                wire_dtype = config.effective_wire_dtype().as_str(),
                "Wire activation codec: {} (explicit --wire-dtype)",
                config.effective_wire_dtype().as_str()
            );
        } else {
            match (config.wire_quant_mode, config.wire_quant_explicit) {
                (protocol::WireQuantMode::Fp16, false) => {
                    info!("Wire activation codec: fp16 (default)");
                }
                (protocol::WireQuantMode::Fp16, true) => {
                    info!("Wire activation codec: fp16");
                }
                (protocol::WireQuantMode::Int8, _) => {
                    info!("Wire activation codec: int8 (per-token symmetric)");
                }
                (protocol::WireQuantMode::Auto, _) => {
                    info!("Wire activation codec: auto (adaptive fp16 <-> int8)");
                }
            }
        }
        let adapter_cache_bytes = usize::try_from(config.lora_cache_mb)
            .unwrap_or(usize::MAX)
            .saturating_mul(1024 * 1024);
        let adapter_store = Arc::new(AdapterStore::new(adapter_cache_bytes));
        if let Some(dir) = config.lora_dir.clone() {
            let lora_sec = compute_plane::ModelLoadSecurity {
                allow_symlinks: config.allow_model_symlinks,
                containment_root: Some(dir.clone()),
                require_checksums: config.require_model_checksums,
                gguf_storage_mode: compute_plane::GgufStorageMode::default(),
            };
            let loaded = tokio::task::spawn_blocking(move || {
                load_adapters_from_dir_with_security(&dir, &lora_sec)
            })
            .await
            .context("LoRA directory loading task panicked")?
            .context("loading --lora-dir adapters")?;
            for (desc, raw) in loaded {
                info!(
                    adapter = %desc.adapter_id,
                    rank = desc.rank,
                    alpha = desc.alpha,
                    is_dora = desc.is_dora,
                    bytes = desc.byte_len,
                    "loaded local LoRA/DoRA adapter"
                );
                adapter_store.insert(desc, raw);
            }
        }
        let engine: SharedEngine = Arc::new(tokio::sync::Mutex::new(engine));
        let range = Arc::new(RwLock::new(None));
        let resolved_kv_mode = match (config.kv_quant, kind, pledge.vram_mb == 0) {
            (protocol::KvQuantMode::Auto, EngineKind::Candle, true) => {
                protocol::KvQuantMode::TurboQuant
            }
            (protocol::KvQuantMode::Auto, EngineKind::Candle, false) => protocol::KvQuantMode::Fp16,
            (mode, _, _) => mode,
        };
        let mut handler = NodeHandler::new(
            engine.clone(),
            range.clone(),
            Arc::new(ActivationQuantizer::new(128)),
            config.enable_quantization,
        )
        .with_kv_budget(
            max_context_len.unwrap_or(protocol::MAX_WIRE_SEQ_LEN),
            builders::derive_max_kv_cache_bytes(&pledge),
        )
        .with_adapter_store(adapter_store)
        .with_kv_quant_mode(resolved_kv_mode)
        .with_wire_dtype(config.effective_wire_dtype())
        .with_wire_quant_mode(config.wire_quant_mode)
        .with_allow_remote_rag_write(config.allow_remote_rag_write)
        .with_rag_private(config.rag_private)
        .with_rag_allowed_peers(config.rag_allowed_peers.iter().map(String::as_str));
        if total_layers > 0 {
            handler = handler.with_total_layers(total_layers);
        }
        if kind == EngineKind::Candle {
            handler = handler.with_token_slice_input();
        }
        if prefer_lan_fp16 {
            handler = handler.with_prefer_lan_fp16();
        }
        if let Some(knowledge) = &knowledge {
            handler = handler
                .with_knowledge(knowledge.clone())
                .with_embedder(embedder.clone());
        }
        // A pure client is a consumer, not a contributor: it never serves sub-queries.
        if let (Some(answerer), true) = (&answerer, config.mode.hosts_layers()) {
            handler = handler.with_answerer(answerer.clone());
        }
        let handler = Arc::new(handler);

        let request_timeout = Duration::from_millis(u64::from(config.quic_timeout_ms));
        let idle_timeout = Duration::from_millis(u64::from(config.quic_idle_timeout_ms.max(1)));
        let keep_alive = Duration::from_millis(u64::from(config.quic_keep_alive_ms.max(1)));
        if keep_alive >= idle_timeout {
            bail!(
                "--quic-keep-alive-ms ({}) must be smaller than --quic-idle-timeout-ms ({})",
                config.quic_keep_alive_ms,
                config.quic_idle_timeout_ms
            );
        }
        let ping = Duration::from_millis(config.ping_interval_ms.max(10));
        let cluster_secret = if let Some(secret) = config.cluster_secret.as_ref() {
            Some(secret.trim().to_string())
        } else if let Some(path) = config.cluster_secret_file.as_deref() {
            let secret = read_cluster_secret_from_file(path)
                .await
                .with_context(|| format!("loading --cluster-secret-file {}", path.display()))?;
            if secret.is_empty() {
                bail!("--cluster-secret-file {} is empty", path.display());
            }
            Some(secret)
        } else {
            None
        };

        let mut allowed_peers: HashSet<String> = config
            .allowed_peers
            .iter()
            .filter_map(|peer| {
                control_plane::parse_allowed_peer_id(peer).or_else(|| {
                    let trimmed = peer.trim();
                    (!trimmed.is_empty()).then(|| trimmed.to_string())
                })
            })
            .collect();
        if let Some(path) = config.allowed_peers_file.as_deref() {
            let from_file = read_allowed_peers_from_file(path)
                .await
                .with_context(|| format!("loading --allowed-peers-file {}", path.display()))?;
            allowed_peers.extend(from_file);
        }

        let listen_addr = resolve_addr(&config.listen_addr).await?;
        if !listen_addr.ip().is_loopback()
            && !config.allow_unauthenticated_cluster
            && cluster_secret
                .as_deref()
                .is_some_and(scanner::is_public_default_cluster_secret)
        {
            bail!(
                "Refusing to start on non-loopback address {} with a known public default cluster secret. Set a unique 256-bit secret (`openssl rand -hex 32`) via HARMONY_CLUSTER_SECRET / --cluster-secret / --cluster-secret-file, or pass --allow-unauthenticated-cluster for local-only testing.",
                config.listen_addr
            );
        }

        let admission = if let Some(secret) = cluster_secret.as_ref() {
            Some(AdmissionConfig {
                secret_key: derive_cluster_secret_key(secret),
                max_clock_skew: Duration::from_secs(30),
            })
        } else if let Some(sig) = config.invite_sig.as_deref() {
            Some(
                AdmissionConfig::from_invite_sig(sig)
                    .map_err(|e| anyhow::anyhow!("invalid invite signature: {e}"))?,
            )
        } else {
            None
        };
        let revoked_peers_file =
            (config.data_dir.is_some() || config.probe_environment).then(|| {
                scanner::resolve_data_dir(config.data_dir.as_deref())
                    .join(control_plane::REVOKED_PEERS_FILENAME)
            });

        let net_cfg = NetworkConfig {
            listen_addr,
            transport: TransportConfig {
                request_timeout,
                connect_timeout: request_timeout.min(Duration::from_secs(3)),
                // Chained forwards and sub-queries run longer than one hop.
                handler_timeout: (request_timeout * 6).max(Duration::from_secs(30)),
                max_idle_timeout: idle_timeout,
                keep_alive_interval: keep_alive,
                udp_busy_poll_us: config.udp_busy_poll_us,
                mtu_discovery_upper_bound: config.mtu_upper_bound,
                simulated_rtt_ms: config.simulate_wan_rtt_ms,
                simulated_jitter_ms: config.simulate_wan_jitter_ms,
                identity_dir: config.data_dir.clone(),
                identity_file: config.identity_file.clone(),
                ..TransportConfig::default()
            },
            plan: LayerPlan {
                total_layers,
                layer_mem_mb: layer_mem_mb.unwrap_or(config.layer_mem_mb),
                max_slice_layers: config.max_slice_layers,
                vocab_fingerprint: tokenizer.vocab_fingerprint(),
            },
            ping_interval: ping,
            heartbeat_interval: ping,
            stale_after: (ping * 5).max(Duration::from_secs(2)),
            role: node_role(
                config.mode,
                kind,
                !config.rag_private
                    && (config.knowledge_dir.is_some()
                        || knowledge.as_ref().is_some_and(|k| !k.is_empty())),
            ),
            lan_discovery: config.lan_discovery && !config.air_gapped,
            lan_discovery_port: 7778,
            lan_discovery_interval: Duration::from_secs(2),
            admission,
            invite_exp_sec: config.invite_exp_sec,
            allowlist: (!allowed_peers.is_empty() || config.allowed_peers_file.is_some())
                .then_some(AllowlistConfig {
                    peers: allowed_peers,
                    file_path: config.allowed_peers_file.clone(),
                    reload_interval: Duration::from_secs(2),
                }),
            revoked_peers_file,
            dns_seeds: if config.air_gapped {
                config
                    .dns_seed
                    .iter()
                    .filter(|s| {
                        s.trim()
                            .parse::<SocketAddr>()
                            .is_ok_and(|sock| sock.ip().is_loopback())
                    })
                    .cloned()
                    .collect()
            } else {
                config.dns_seed.clone()
            },
            dns_discovery_interval: Duration::from_secs(5),
            advertise_addr: config
                .advertise_addr
                .as_deref()
                .and_then(control_plane::dialable_addr),
            wire_quant: Some(config.wire_quant_mode),
            ..NetworkConfig::default()
        };
        let net = ControlPlaneNetwork::start(net_cfg, handler.clone())
            .await
            .context("starting control plane")?;
        net.registry()
            .set_hardware_policy(control_plane::registry::HardwarePlanPolicy {
                max_slice_explicit: config.max_slice_layers_explicit,
                spillover_policy: config.spillover_policy,
                force_stages: config.force_pipeline_stages,
            });
        net.registry().configure_coordinator(
            config.expected_peers,
            config.plan_debounce_ms,
            config.rebalance_on_join,
            config.allow_layer_overlap,
        );
        net.registry()
            .set_coordinator_wire_quant(Some(config.wire_quant_mode));
        net.registry()
            .set_coordinator_max_slice_layers(config.max_slice_layers);
        let coord_objective = match config.planner_objective {
            protocol::AllocationObjective::Latency => {
                control_plane::registry::allocation::AllocationObjective::Latency
            }
            protocol::AllocationObjective::Throughput => {
                control_plane::registry::allocation::AllocationObjective::Throughput
            }
            protocol::AllocationObjective::Capacity => {
                control_plane::registry::allocation::AllocationObjective::Capacity
            }
        };
        net.registry().set_coordinator_objective(coord_objective);
        let effective_cluster_spec = cluster_model_spec
            .clone()
            .map(|mut spec| {
                if let Some(join_hash) = membership::compute_join_model_hash(&config) {
                    spec.model_hash = join_hash;
                }
                spec
            })
            .or_else(|| {
                (total_layers > 0).then(|| {
                    let model_spec = compute_plane::sizing::ModelMemorySpec::uniform_fallback(
                        total_layers,
                        layer_mem_mb.unwrap_or(config.layer_mem_mb),
                    );
                    let model_hash = membership::compute_join_model_hash(&config)
                        .unwrap_or_else(|| "swarm-auto".to_string());
                    model_spec.to_cluster_spec(model_hash)
                })
            });
        if let Some(ref spec) = effective_cluster_spec {
            net.registry().set_coordinator_model_spec(spec.clone());
        }

        let cluster_secret_auto_generated = config.cluster_secret_auto_generated;
        let initial_credentials_reveal = config.initial_credentials_reveal;

        let mut config = config;
        if config.cluster_secret.is_none() {
            config.cluster_secret = cluster_secret.clone().map(Into::into);
        }
        let mut node = Self {
            config,
            net,
            handler,
            range,
            profile,
            pledge,
            total_layers,
            kind,
            embedder,
            knowledge,
            drafter,
            tokenizer,
            answerer,
            shutdown_tx: watch::channel(false).0,
            tasks: Vec::new(),
            next_draft_id: Arc::new(AtomicU64::new(1)),
            cluster_secret,
            cluster_secret_auto_generated,
            initial_credentials_reveal,
            http_tls_enabled,
            last_gateway_boot_id: None,
            last_plan_epoch: 0,
            loaded_range: None,
            cluster_model_spec: effective_cluster_spec,
            coordinator_shard_pins: Vec::new(),
            resource_lease,
            resolved_gpu_target,
            startup_calibration,
        };
        if let Some(path) = node.config.audit_log_path.clone() {
            let (tx, rx) = mpsc::unbounded_channel();
            let observer: Arc<dyn Fn(protocol::WorkReceipt) + Send + Sync> =
                Arc::new(move |receipt| {
                    let _ = tx.send(receipt);
                });
            node.net.set_work_receipt_observer(Some(observer));
            let verifying_key_hex = node.net.work_receipt_verifying_key_hex();
            node.tasks.push(spawn_work_receipt_audit_log(
                path,
                rx,
                verifying_key_hex,
                node.shutdown_tx.subscribe(),
            ));
        }
        node.handler.attach_network(&node.net);
        if let Err(e) = node.join_swarm(&engine).await {
            node.net.shutdown().await;
            return Err(e);
        }

        let shutdown_rx = node.shutdown_tx.subscribe();
        node.tasks.push(spawn_load_reporter(
            node.net.clone(),
            node.handler.clone(),
            ping,
            shutdown_rx,
        ));
        let is_auto_worker = node.config.mode.hosts_layers()
            && node.config.layers.is_none()
            && node.config.auto_assign_layers
            && node.kind != EngineKind::WholeModel
            && node.kind != EngineKind::TextOnly
            && (!node.config.bootstrap_peers.is_empty() || !node.config.dns_seed.is_empty())
            && !(node.config.serve_http && node.config.bootstrap_peers.is_empty());
        let standby_ctx = if is_auto_worker {
            let (promote_tx, mut promote_rx) =
                tokio::sync::mpsc::unbounded_channel::<membership::AutoPlanUpdate>();
            let eng = engine.clone();
            let net = node.net.clone();
            let range_arc = node.range.clone();
            let handler = node.handler.clone();
            let total_layers = node.total_layers;
            let is_candle = node.kind == EngineKind::Candle;
            let mut sd_rx = node.shutdown_tx.subscribe();
            node.tasks.push(tokio::spawn(async move {
                loop {
                    tokio::select! {
                        Some(update) = promote_rx.recv() => {
                            let current = range_arc.read().ok().and_then(|g| *g);
                            match update {
                                membership::AutoPlanUpdate::Assign(new_range) => {
                                    if current == Some(new_range) {
                                        continue;
                                    }
                                    let is_narrow = current.is_some_and(|old| {
                                        new_range.start >= old.start && new_range.end <= old.end
                                    });
                                    let load_res = {
                                        let mut guard = eng.lock().await;
                                        if is_narrow {
                                            guard.narrow_layer_slice(new_range.start, new_range.end).await
                                        } else {
                                            guard.load_layer_slice(new_range.start, new_range.end).await
                                        }
                                    };
                                    match load_res {
                                        Ok(()) => {
                                            if let Ok(mut slot) = range_arc.write() {
                                                *slot = Some(new_range);
                                            }
                                            if total_layers > 0 {
                                                handler.set_total_layers(total_layers);
                                            }
                                            if let Some(mut cap) = net.local_capability() {
                                                cap.layer_range = new_range;
                                                cap.token_input = is_candle && new_range.start == 0;
                                                if total_layers > 0 {
                                                    cap.total_layers = Some(total_layers);
                                                }
                                                net.set_local_capability(cap);
                                            }
                                            let _ = net.register_with_bootstrap().await;
                                            info!(start = new_range.start, end = new_range.end, "auto worker loaded updated layer slice");
                                        }
                                        Err(err) => {
                                            warn!(error = %err, start = new_range.start, end = new_range.end, "failed to load updated auto layer slice");
                                        }
                                    }
                                }
                                membership::AutoPlanUpdate::Standby { reason_code, reason } => {
                                    let Some(old) = current else {
                                        continue;
                                    };
                                    if let Ok(mut slot) = range_arc.write() {
                                        *slot = None;
                                    }
                                    net.disable_local_hosting();
                                    let _ = net.register_with_bootstrap().await;
                                    info!(
                                        old_start = old.start,
                                        old_end = old.end,
                                        standby_reason = ?reason_code,
                                        reason = ?reason,
                                        "auto worker released layer slice on Standby transition"
                                    );
                                }
                            }
                        }
                        _ = sd_rx.changed() => return,
                    }
                }
            }));
            Some(membership::StandbyPollContext {
                hardware: builders::build_worker_hardware_telemetry_with_topology(
                    &node.profile,
                    &node.pledge,
                    &node.config,
                    node.resolved_gpu_target.as_ref(),
                    node.startup_calibration.as_ref(),
                ),
                total_layers_hint: (node.total_layers > 0).then_some(node.total_layers),
                model_hash: node.config.hf_model.clone(),
                last_gateway_boot_id: node.last_gateway_boot_id.clone(),
                last_plan_epoch: node.last_plan_epoch,
                promote_tx,
            })
        } else {
            None
        };
        node.tasks.push(spawn_membership_supervisor(
            node.net.clone(),
            node.config.serve_http && node.config.bootstrap_peers.is_empty(),
            node.config.bootstrap_peers.clone(),
            node.config.dns_seed.clone(),
            node.range.clone(),
            node.knowledge.as_ref().is_some_and(|k| !k.is_empty()),
            node.config.rag_private,
            ping,
            standby_ctx,
            node.shutdown_tx.subscribe(),
        ));
        if node.config.session_ttl_secs > 0 {
            let ttl = Duration::from_secs(node.config.session_ttl_secs.max(1));
            node.tasks.push(spawn_session_reaper(
                node.handler.clone(),
                ttl,
                node.shutdown_tx.subscribe(),
            ));
        }
        if node.config.serve_http {
            let http_addr = resolve_addr(&node.config.http_listen_addr)
                .await
                .with_context(|| {
                    format!(
                        "resolving HTTP listen address {}",
                        node.config.http_listen_addr
                    )
                })?;
            if !http_addr.ip().is_loopback() && http_tls.is_none() {
                warn!(
                    http_listen_addr = %http_addr,
                    "HTTP gateway is bound to a non-loopback address without TLS enabled; pass --http-tls-cert and --http-tls-key to protect Bearer tokens and prompts in transit"
                );
            }
            node.tasks.push(spawn_http_api_with_tls(
                node.http_api_state(),
                http_addr,
                http_tls,
                node.shutdown_tx.subscribe(),
            ));
        }
        Ok(node)
    }

    pub fn peer_id(&self) -> &String {
        self.net.local_peer_id()
    }

    /// Configured bootstrap peers (empty when acting as a standalone seed).
    pub fn bootstrap_peers(&self) -> &[String] {
        &self.config.bootstrap_peers
    }

    /// Active HTTP gateway bearer token, when authentication is enabled.
    pub fn api_key(&self) -> Option<&str> {
        self.config.api_key.as_deref().map(String::as_str)
    }

    /// Active cluster admission secret, when enabled.
    pub fn cluster_secret(&self) -> Option<&str> {
        self.cluster_secret.as_deref()
    }

    /// True when the cluster secret was auto-generated or replaced from a placeholder.
    pub fn cluster_secret_auto_generated(&self) -> bool {
        self.cluster_secret_auto_generated
    }

    /// True when credentials were newly generated or rotated and have not yet been revealed.
    pub fn initial_credentials_reveal(&self) -> bool {
        self.initial_credentials_reveal
    }

    /// True when native HTTPS (`rustls`) is enabled on the HTTP gateway.
    pub fn http_tls_enabled(&self) -> bool {
        self.http_tls_enabled
    }

    /// Build a copyable `swarm://<PEER_ID>@<HOST>:<PORT>?token=<SECRET>` join URI
    /// when cluster admission control is active.
    pub fn join_uri(&self) -> Option<String> {
        let secret = self
            .cluster_secret
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())?;
        let addr = self.net.local_addr().ok()?;
        let host = if addr.ip().is_unspecified() {
            detect_primary_lan_ip().to_string()
        } else {
            addr.ip().to_string()
        };
        Some(
            SwarmJoinUri {
                peer_id: self.peer_id().clone(),
                host,
                port: addr.port(),
                token: secret.to_string(),
                exp: None,
                sig: None,
            }
            .format_swarm_uri(),
        )
    }

    pub fn local_addr(&self) -> Result<SocketAddr> {
        Ok(self.net.local_addr()?)
    }

    pub fn network(&self) -> &Arc<ControlPlaneNetwork> {
        &self.net
    }

    pub fn assigned_layers(&self) -> Option<LayerRange> {
        self.range.read().ok().and_then(|r| *r)
    }

    pub fn pledge(&self) -> ResourcePledge {
        self.pledge
    }

    pub fn profile(&self) -> &HardwareProfile {
        &self.profile
    }

    pub fn handler_stats(&self) -> Arc<HandlerStats> {
        self.handler.stats()
    }

    /// Sessions currently holding local KV cache state on this node.
    pub async fn active_sessions(&self) -> usize {
        self.handler.active_sessions().await
    }

    /// Live KV cache memory footprint vs `FP16` uncompressed equivalent.
    pub async fn kv_memory_stats(&self) -> KvMemoryStats {
        self.handler.kv_memory_stats().await
    }

    /// Return whether `adapter_id` is currently loaded in the local inference engine.
    pub async fn has_lora_adapter(&self, adapter_id: &str) -> bool {
        self.handler.has_lora_adapter(adapter_id).await
    }

    pub fn total_layers(&self) -> u16 {
        if self.total_layers > 0 {
            self.total_layers
        } else {
            self.net.registry().plan().total_layers
        }
    }

    pub fn engine_kind(&self) -> EngineKind {
        self.kind
    }

    pub fn embedder_id(&self) -> String {
        self.embedder.id()
    }

    /// Chunks indexed on this node (0 without `--knowledge-dir`).
    pub fn local_chunk_count(&self) -> usize {
        self.knowledge.as_ref().map_or(0, |k| k.len())
    }

    /// The local draft model used for speculative decoding.
    pub fn drafter(&self) -> Arc<dyn DraftGenerator> {
        self.drafter.clone()
    }

    /// The swarm tokenizer (`--tokenizer-path`, or the byte-level fallback).
    pub fn tokenizer(&self) -> Arc<dyn SwarmTokenizer> {
        self.tokenizer.clone()
    }

    /// Client for driving generation from this node.
    pub fn client(&self) -> SwarmClient {
        self.client_with(|_| {})
    }

    /// Effective client speculative/transport configuration for this node.
    pub fn client_config(&self) -> ClientConfig {
        self.build_client_config()
    }

    /// True when this node uses a synthetic `MockBackend` drafter without `--candle-draft-model`
    /// or a token-capable `--draft-model` while acting as a model-less gateway or querying real Candle workers.
    pub fn should_clamp_synthetic_speculation(&self) -> bool {
        self.drafter.is_synthetic_mock()
            && ((self.config.serve_http && self.assigned_layers().is_none())
                || (matches!(self.kind, EngineKind::Mock | EngineKind::TextOnly)
                    && (self.config.serve_http
                        || (self.kind == EngineKind::Mock
                            && self.config.candle_model.is_none()
                            && self.config.hf_model.is_none()
                            && self.config.model_path.is_none()
                            && self.config.candle_draft_model.is_none()
                            && self.config.draft_model.is_none()
                            && !self.config.bootstrap_peers.is_empty()
                            && !self.config.mode.hosts_layers()))))
    }

    fn build_client_config(&self) -> ClientConfig {
        let defaults = ClientConfig::default();
        let wan = Duration::from_millis(self.config.simulate_wan_rtt_ms * 4);
        let (draft_k, adaptive_draft, specu_progressive) =
            if self.should_clamp_synthetic_speculation() {
                (1, false, false)
            } else {
                (
                    self.config.specu_draft_k,
                    true,
                    self.config.specu_progressive,
                )
            };
        ClientConfig {
            total_layers: self.total_layers(),
            draft_k,
            quantize: self.config.enable_quantization,
            wire_dtype: self.config.effective_wire_dtype(),
            wire_dtype_explicit: self.config.wire_dtype_explicit,
            wire_quant_mode: self.config.wire_quant_mode,
            wire_quant_explicit: self.config.wire_quant_explicit,
            direct_chaining: self.config.direct_chaining,
            fused_verify: self.config.fused_verify,
            adaptive_draft,
            specu_progressive,
            specu_max_lookahead: self.config.specu_max_lookahead,
            specu_min_draft_prob: self.config.specu_min_draft_prob,
            kv_quant: self.config.kv_quant,
            repetition_penalty: 1.1,
            stop_tokens: self.tokenizer.stop_token_ids(),
            prefill_disagg_threshold: self.config.prefill_disagg_threshold as usize,
            early_exit_threshold: self.config.early_exit_threshold,
            audit_rate: self.config.audit_rate,
            audit_min_sample_rate: self.config.audit_min_sample_rate,
            // A probe must outlast a few simulated round trips to be meaningful.
            probe_timeout: defaults.probe_timeout.max(wan),
            stage_timeout: self.config.stage_timeout_secs.map(Duration::from_secs),
            spillover_policy: self.config.spillover_policy,
            mtu_profile: self.config.mtu_profile,
            prompt_lookup: self.config.prompt_lookup,
            ..defaults
        }
    }

    /// Like [`Self::client`], adjusting the client configuration first.
    pub fn client_with(&self, adjust: impl FnOnce(&mut ClientConfig)) -> SwarmClient {
        let mut cfg = self.build_client_config();
        adjust(&mut cfg);
        SwarmClient::new(
            self.net.clone(),
            cfg,
            self.assigned_layers().map(|_| self.handler.clone()),
        )
        .with_shared_draft_counter(self.next_draft_id.clone())
    }

    /// Build the [`HttpApiState`] used by `harmony serve` for this orchestrator.
    pub fn http_api_state(&self) -> HttpApiState {
        let models = self
            .net
            .local_record()
            .map(|r| r.capability.advertised_models)
            .unwrap_or_default();
        let rlm_script = self
            .config
            .rlm_script
            .as_ref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .unwrap_or_else(|| DEFAULT_SCRIPT.to_string());
        let total = self.total_layers();
        HttpApiState::new(
            self.net.clone(),
            self.build_client_config(),
            self.assigned_layers().map(|_| self.handler.clone()),
            self.drafter.clone(),
            self.tokenizer.clone(),
            Duration::from_secs(self.config.swarm_wait_secs),
            self.config.generate_tokens.max(1),
            models,
            self.peer_id().clone(),
            (total > 0).then_some(total),
            self.config.api_key.as_deref().cloned(),
            self.config.rate_limit_rpm,
        )
        .with_knowledge_engine(self.embedder.clone(), self.knowledge.clone())
        .with_rag_options(
            self.config.rag_route_top_peers,
            self.config.rag_rerank_top_k,
            self.config.rag_max_context_tokens,
        )
        .with_research_answerer(self.answerer.clone())
        .with_research_defaults(
            rlm_script,
            self.config.max_rlm_iterations,
            self.config.max_sub_queries,
            self.config.rlm_context_threshold_chars,
        )
        .with_research_concurrency(self.config.rlm_max_concurrency)
        .with_response_caching(
            self.config.response_cache_entries,
            self.config.semantic_cache_threshold,
        )
        .with_scheduler(
            self.config.max_concurrent_generations,
            self.config.contributor_priority,
        )
        .with_air_gapped(self.config.air_gapped)
        .with_rag_private(self.config.rag_private)
        .with_onboarding_options(
            scanner::resolve_data_dir(self.config.data_dir.as_deref()),
            self.config.trusted_providers.clone(),
            self.config.http_listen_addr.clone(),
        )
        .with_credentials_context(self.cluster_secret.clone(), self.initial_credentials_reveal)
        .with_http_security(
            self.http_tls_enabled,
            self.config.allow_remote_credential_reveal,
        )
        .with_require_auth_agent_card(self.config.require_auth_agent_card)
        .with_a2a_grpc_url(self.config.a2a_grpc_url.clone())
        .with_a2a_compat_v03(self.config.a2a_compat_v03)
        .with_a2a_webhooks(self.config.a2a_webhooks)
        .with_inference_receipts(
            self.config.inference_receipts,
            self.config.eu_ai_act_provenance,
        )
        .with_model_provenance(self.config.hf_revision.clone(), None)
        .with_trusted_proxies(
            crate::http_api::parse_trusted_proxies(&self.config.trusted_proxies)
                .unwrap_or_default(),
        )
        .with_cors_allow_origins(
            crate::http_api::parse_cors_origins(&self.config.cors_allow_origins)
                .unwrap_or_default(),
        )
        .with_shared_draft_counter(self.next_draft_id.clone())
    }

    /// Chaos hook: die the way a killed process or an unplugged machine does.
    /// The transport goes silent first (every datagram in and out is dropped,
    /// so no `CONNECTION_CLOSE` ever reaches a peer) and only then are the
    /// tasks torn down, in the background. Peers can find out only through
    /// their QUIC idle timeout.
    pub fn simulate_crash(self) {
        self.net.transport().simulate_crash();
        tokio::spawn(self.shutdown());
    }

    /// Stop background tasks and close every connection.
    pub async fn shutdown(self) {
        if let Some(ref lease) = self.resource_lease {
            lease.release();
        }
        let _ = self.shutdown_tx.send(true);
        for task in self.tasks {
            let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
        }
        self.net.shutdown().await;
    }
}

pub(super) fn short(peer: &str) -> &str {
    &peer[..peer.len().min(8)]
}

pub(super) fn session_seed() -> u64 {
    static FALLBACK_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let mut bytes = [0u8; 8];
    if getrandom::getrandom(&mut bytes).is_ok() {
        u64::from_le_bytes(bytes)
    } else {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(1);
        nanos
            ^ FALLBACK_COUNTER
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }
}
