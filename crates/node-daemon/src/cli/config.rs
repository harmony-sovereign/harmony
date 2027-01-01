//! Validated runtime [`Config`] and conversion from [`CliArgs`].

use super::{
    listen_addr_is_local_or_private, CliArgs, CliCommand, LayerSpec, NodeMode, NodeRoleArg,
};
use crate::orchestrator::scanner::sanitize_secret_option;
use protocol::{KvQuantMode, SpilloverPolicy, WireDType, WireQuantMode, DEFAULT_WIRE_QUANT};
use std::path::PathBuf;
use tracing::warn;

/// Validated runtime configuration.
#[derive(Clone)]
pub struct Config {
    pub mode: NodeMode,
    pub layers: Option<(u16, u16)>,
    pub listen_addr: String,
    pub advertise_addr: Option<String>,
    pub bootstrap_peers: Vec<String>,
    pub kv_quant: KvQuantMode,
    pub cache_type_k: protocol::KvCacheDType,
    pub cache_type_v: protocol::KvCacheDType,
    pub enable_quantization: bool,
    pub wire_dtype: WireDType,
    pub wire_dtype_explicit: bool,
    pub wire_quant_mode: WireQuantMode,
    pub wire_quant_explicit: bool,
    pub spillover_policy: SpilloverPolicy,
    pub spillover_policy_explicit: bool,
    pub force_pipeline_stages: Option<u16>,
    pub udp_busy_poll_us: u32,
    pub mtu_upper_bound: u16,
    pub mtu_profile: control_plane::MtuProfile,
    pub quic_timeout_ms: u32,
    pub stage_timeout_secs: Option<u64>,
    pub quic_idle_timeout_ms: u32,
    pub quic_keep_alive_ms: u32,
    pub specu_draft_k: u32,
    pub specu_progressive: bool,
    pub specu_max_lookahead: u32,
    pub specu_min_draft_prob: f32,
    pub prompt_lookup: compute_plane::PromptLookupConfig,
    pub contribute_ram_gb: Option<f64>,
    pub contribute_vram_gb: Option<f64>,
    pub local_runtime_url: Option<String>,
    pub model_path: Option<PathBuf>,
    pub candle_model: Option<PathBuf>,
    pub candle_draft_model: Option<PathBuf>,
    pub hf_model: Option<String>,
    pub hf_revision: Option<String>,
    pub hf_gguf_file: Option<String>,
    pub hf_cache_dir: Option<PathBuf>,
    pub allow_model_symlinks: bool,
    pub require_model_checksums: bool,
    pub no_mmap: bool,
    pub auto_assign_layers: bool,
    pub total_layers: Option<u16>,
    pub lan_discovery: bool,
    pub layer_mem_mb: u32,
    pub max_slice_layers: u16,
    /// True when `--max-slice-layers` was explicitly supplied on the CLI.
    pub max_slice_layers_explicit: bool,
    pub ping_interval_ms: u64,
    pub session_ttl_secs: u64,
    pub generate_tokens: u32,
    pub swarm_wait_secs: u64,
    pub simulate_wan_rtt_ms: u64,
    pub simulate_wan_jitter_ms: u64,
    pub knowledge_dir: Option<PathBuf>,
    pub query: Option<String>,
    pub rag_top_k: u32,
    pub rag_route_top_peers: usize,
    pub rag_contextual_enrichment: bool,
    pub rag_rerank_top_k: usize,
    pub rag_max_context_tokens: usize,
    /// True when `--rag-max-context-tokens` was explicitly supplied on the CLI.
    pub rag_max_context_tokens_explicit: bool,
    /// Allow remote QUIC peers to mutate the local RAG store (`RagIngestRequest` / `RagDocDeleteRequest`).
    pub allow_remote_rag_write: bool,
    /// Suppress LSH centroid/Bloom publication and reject unlisted remote QUIC RAG reads.
    pub rag_private: bool,
    /// True when `--rag-private` or `HARMONY_RAG_PRIVATE` was explicitly set.
    pub rag_private_explicit: bool,
    /// Explicit peer IDs permitted to query/list (and write if `--allow-remote-rag-write`) RAG over QUIC.
    pub rag_allowed_peers: Vec<String>,
    pub embedding_model: Option<String>,
    pub draft_model: Option<String>,
    pub tokenizer_path: Option<PathBuf>,
    pub audit_rate: f64,
    pub direct_chaining: bool,
    pub fused_verify: bool,
    pub deep_research: bool,
    pub rlm_context_threshold_chars: usize,
    pub max_rlm_iterations: u32,
    pub max_sub_queries: usize,
    pub rlm_max_concurrency: Option<usize>,
    pub rlm_script: Option<PathBuf>,
    pub api_key: Option<zeroize::Zeroizing<String>>,
    pub api_key_file: Option<PathBuf>,
    pub api_key_was_placeholder: bool,
    pub initial_credentials_reveal: bool,
    pub print_token: bool,
    pub rotate_token: bool,
    pub rotate_all_secrets: bool,
    pub export_credentials: Option<PathBuf>,
    pub rate_limit_rpm: Option<u32>,
    /// CIDR ranges (or single IPs) of reverse proxies trusted for `X-Forwarded-For` / `X-Real-IP`.
    pub trusted_proxies: Vec<String>,
    /// Allowed browser `Origin` URLs for CORS (`Vec::new()` denies cross-origin browser reads).
    pub cors_allow_origins: Vec<String>,
    pub audit_log_path: Option<PathBuf>,
    pub cluster_secret: Option<zeroize::Zeroizing<String>>,
    pub cluster_secret_was_placeholder: bool,
    pub cluster_secret_auto_generated: bool,
    pub cluster_secret_file: Option<PathBuf>,
    pub invite_exp_sec: Option<u64>,
    pub invite_sig: Option<zeroize::Zeroizing<String>>,
    pub allow_unauthenticated_cluster: bool,
    pub join_uri_parse_error: Option<String>,
    /// Redacted `--join` URI (with `?token=` masked) for display in `--print-config` / banners.
    pub join_uri_redacted: Option<String>,
    pub allowed_peers: Vec<String>,
    pub allowed_peers_file: Option<PathBuf>,
    pub dns_seed: Vec<String>,
    /// Maximum cached completions in the gateway BLAKE3 exact-match LRU (`0` disables).
    pub response_cache_entries: usize,
    /// Opt-in TurboQuant QJL similarity threshold in `(0.0..=1.0]` (`None` disables).
    pub semantic_cache_threshold: Option<f32>,
    /// Hardware-aware Prefill/Decode specialization override (`auto` by default).
    pub node_role: NodeRoleArg,
    /// Prompt token threshold for disaggregated P/D prefill (`0` disables).
    pub prefill_disagg_threshold: u32,
    /// Directory of locally hosted hot-swappable LoRA / DoRA Safetensors adapters.
    pub lora_dir: Option<PathBuf>,
    /// Resident LoRA / DoRA adapter cache capacity in MB.
    pub lora_cache_mb: u32,
    /// Confidence threshold in `[0.0..=1.0]` for stage-boundary early exit (`1.0` = disabled).
    pub early_exit_threshold: f32,
    /// Minimum risk-adaptive shadow audit probability for high-reputation peers.
    pub audit_min_sample_rate: f64,
    /// Prioritize verified contributors ahead of pure consumers under gateway contention.
    pub contributor_priority: bool,
    /// Maximum concurrent gateway generations admitted before queuing.
    pub max_concurrent_generations: usize,
    /// Enable BLAKE3-verified P2P shard swarming over QUIC prior to HF HTTP fallback.
    pub p2p_weights: bool,
    /// Dynamically split the most-loaded worker's layer slice when a `--layers auto` worker joins a 100%-covered cluster.
    pub rebalance_on_join: bool,
    /// Persistent state directory (`node-profile.json`).
    pub data_dir: Option<PathBuf>,
    /// Optional single-file TLS identity store (`~/.harmony/identity.key`).
    pub identity_file: Option<PathBuf>,
    /// Allowlisted model source provider IDs.
    pub trusted_providers: Vec<String>,
    /// Strict air-gapped / offline enclave mode (`--air-gapped` / `HARMONY_AIR_GAPPED=1`).
    pub air_gapped: bool,
    /// Run benchmark workflow instead of query/demo serving.
    pub run_bench: bool,
    /// Number of prompts for `harmony bench`.
    pub bench_prompts: u32,
    /// Max generated tokens for `harmony bench`.
    pub bench_max_tokens: u32,
    /// Start the OpenAI-compatible HTTP API.
    pub serve_http: bool,
    /// HTTP listen address for the API.
    pub http_listen_addr: String,
    /// Optional PEM certificate chain path enabling native HTTPS (`rustls`) on the HTTP gateway.
    pub http_tls_cert: Option<PathBuf>,
    /// Optional PEM private key path matching `http_tls_cert`.
    pub http_tls_key: Option<PathBuf>,
    /// Explicitly allow `/v1/swarm/credentials/reveal` and `/v1/swarm/token/rotate` over cleartext non-loopback HTTP.
    pub allow_remote_credential_reveal: bool,
    /// Require Bearer auth + rate limiting on `GET /.well-known/agent-card.json` and `/.well-known/agent.json`.
    pub require_auth_agent_card: bool,
    /// Optional gRPC endpoint URL advertised in A2A `AgentCard.supportedInterfaces[]`.
    pub a2a_grpc_url: Option<String>,
    /// Allow absent or `0.3` `A2A-Version` on A2A v1.0 routes.
    pub a2a_compat_v03: bool,
    /// Enable opt-in outbound A2A push-notification webhooks (hard-blocked when `air_gapped`).
    pub a2a_webhooks: bool,
    /// Opt-in cryptographic `InferenceReceipt` (`H-03`) attachment on HTTP endpoints.
    pub inference_receipts: bool,
    /// Opt-in EU AI Act Article 50 provenance metadata inside `InferenceReceipt`.
    pub eu_ai_act_provenance: bool,
    /// Auto-open the web dashboard in the default browser once `/healthz` is ready.
    pub open_dashboard: bool,
    /// Probe GPUs and localhost runtimes at startup. Always true from the
    /// CLI; tests switch it off to stay hermetic.
    pub probe_environment: bool,
    /// Explicit PCI-ordered CUDA GPU indices (`--gpu-index`).
    pub gpu_index: Option<Vec<usize>>,
    /// Disable automatic multi-GPU supervisor fan-out (`--no-multi-gpu`).
    pub no_multi_gpu: bool,
    /// Per-GPU WDDM/OS VRAM headroom in MB (`--vram-headroom-mb`).
    pub vram_headroom_mb: Option<u32>,
    /// Explicit usable GPU VRAM budget in MB (`--vram-budget-mb`).
    pub vram_budget_mb: Option<u32>,
    /// Host system-RAM ceiling in MB for overflow layers and cold KV blocks (`--ram-offload-mb`; `0` = strict VRAM-only).
    pub ram_offload_mb: u32,
    /// Explicit GPU VRAM reserve in MB for resident KV cache (`--kv-vram-reserve-mb`).
    pub kv_vram_reserve_mb: Option<u32>,
    /// Phase-aware offload execution mode (`--offload-mode`).
    pub offload_mode: compute_plane::offload::OffloadMode,
    /// Per-device DMA staging ring slots (`--offload-ring-slots`, default `2`).
    pub offload_ring_slots: usize,
    /// Maximum staging pool cap in MB (`--offload-max-staging-mb`).
    pub offload_max_staging_mb: Option<u32>,
    /// Effective PCIe H2D bandwidth override in GB/s (`--pcie-h2d-gbps`).
    pub pcie_h2d_gbps: Option<f64>,
    /// Validated Hybrid MoE engine configuration (`--moe-*` / `HARMONY_MOE_*`).
    pub moe: super::moe_args::MoeCliConfig,
    /// MoE VRAM expert caching policy (`--moe-vram-policy`).
    pub moe_vram_policy: compute_plane::moe::placement_policy::MoeVramPolicyKind,
    /// Explicit prefill chunk size in tokens (`--prefill-chunk-size`; `None` = auto).
    pub prefill_chunk_size: Option<usize>,
    /// Opt-in GPU keepalive mode (`--gpu-keepalive`).
    pub gpu_keepalive: crate::gpu_power::GpuKeepaliveMode,
    /// Whether bounded startup hardware micro-calibration is enabled (`--calibrate-startup`).
    pub calibrate_startup: bool,
    /// Optional OS mmap page-cache reserve override in MiB (`--ram-page-cache-reserve-mb`).
    pub ram_page_cache_reserve_mb: Option<u64>,
    /// Internal flag preventing recursive supervision in child worker processes (`--supervisor-child`).
    pub supervisor_child: bool,
    /// Dry-run flag: print redacted effective config and exit 0.
    pub print_config: bool,
    /// Optional `worker.toml` path loaded via `--config` / `HARMONY_CONFIG`.
    pub config_file: Option<PathBuf>,
    /// Optional coordinator `--expected-peers` count for immediate plan finalization.
    pub expected_peers: Option<usize>,
    /// Coordinator join debounce window in milliseconds (default `5000`).
    pub plan_debounce_ms: u64,
    /// Maximum seconds an `auto` worker waits for coordinator assignment (default `30`).
    pub plan_wait_timeout_secs: u64,
    /// Allow overlapping manual layer ranges instead of failing closed.
    pub allow_layer_overlap: bool,
    /// Global cluster planner optimization objective (`latency`, `throughput`, or `capacity`).
    pub planner_objective: protocol::AllocationObjective,
}

pub(crate) fn env_optional_bool(name: &str) -> Option<bool> {
    let v = std::env::var(name).ok()?;
    let trimmed = v.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed == "1"
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("yes")
        || trimmed.eq_ignore_ascii_case("on")
    {
        Some(true)
    } else if trimmed == "0"
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("no")
        || trimmed.eq_ignore_ascii_case("off")
    {
        Some(false)
    } else {
        None
    }
}

pub(crate) fn env_flag_is_true(name: &str) -> bool {
    std::env::var(name).ok().is_some_and(|v| {
        let trimmed = v.trim();
        !trimmed.is_empty()
            && trimmed != "0"
            && !trimmed.eq_ignore_ascii_case("false")
            && !trimmed.eq_ignore_ascii_case("no")
            && !trimmed.eq_ignore_ascii_case("off")
    })
}

/// Filter `providers` for strict `--air-gapped` mode: strips all remote/network
/// providers (`huggingface`, `nvidia-ngc`, `ollama`) and preserves `local-mirror`
/// only when configured against a local filesystem path.
pub(crate) fn sanitize_air_gapped_providers(providers: &[String]) -> Vec<String> {
    let local_fs_mirror =
        crate::orchestrator::model_providers::LocalMirrorProvider::default().is_local_filesystem();
    if !local_fs_mirror {
        return Vec::new();
    }
    let has_local_mirror = providers
        .iter()
        .any(|p| p.trim().eq_ignore_ascii_case("local-mirror"));
    if has_local_mirror {
        vec!["local-mirror".to_string()]
    } else {
        Vec::new()
    }
}

impl Config {
    /// True when this node has no real local model (`--candle-model`, `--hf-model`, `--model-path`, `--local-runtime-url`) and no explicit `--total-layers`.
    pub fn is_modelless_without_explicit_layers(&self) -> bool {
        self.candle_model.is_none()
            && self.hf_model.is_none()
            && self.model_path.is_none()
            && self.local_runtime_url.is_none()
            && self.total_layers.is_none()
    }

    /// Resolved wire dtype honoring `--wire-dtype`, `--wire-quant`, env vars, and legacy `--enable-quantization=false`.
    pub fn effective_wire_dtype(&self) -> WireDType {
        if !self.enable_quantization && !self.wire_dtype_explicit && !self.wire_quant_explicit {
            WireDType::F32
        } else if self.wire_dtype_explicit {
            self.wire_dtype
        } else {
            match self.wire_quant_mode {
                WireQuantMode::Fp16 | WireQuantMode::Auto => WireDType::F16,
                WireQuantMode::Int8 => WireDType::Int8PerToken,
            }
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            mode: NodeMode::Hybrid,
            layers: None,
            listen_addr: "127.0.0.1:0".to_string(),
            advertise_addr: None,
            bootstrap_peers: Vec::new(),
            kv_quant: KvQuantMode::Auto,
            cache_type_k: protocol::KvCacheDType::F16,
            cache_type_v: protocol::KvCacheDType::F16,
            enable_quantization: true,
            wire_dtype: DEFAULT_WIRE_QUANT.resolve(None, true).to_wire_dtype(),
            wire_dtype_explicit: false,
            wire_quant_mode: DEFAULT_WIRE_QUANT,
            wire_quant_explicit: false,
            spillover_policy: SpilloverPolicy::GpuPreferred,
            spillover_policy_explicit: false,
            force_pipeline_stages: None,
            udp_busy_poll_us: 50,
            mtu_upper_bound: 1452,
            mtu_profile: control_plane::MtuProfile::Lan,
            quic_timeout_ms: 5000,
            stage_timeout_secs: None,
            quic_idle_timeout_ms: 5000,
            quic_keep_alive_ms: 1000,
            specu_draft_k: 5,
            specu_progressive: true,
            specu_max_lookahead: 8,
            specu_min_draft_prob: 0.25,
            prompt_lookup: compute_plane::PromptLookupConfig::default(),
            contribute_ram_gb: None,
            contribute_vram_gb: None,
            local_runtime_url: None,
            model_path: None,
            candle_model: None,
            candle_draft_model: None,
            hf_model: None,
            hf_revision: None,
            hf_gguf_file: None,
            hf_cache_dir: None,
            allow_model_symlinks: false,
            require_model_checksums: false,
            no_mmap: false,
            auto_assign_layers: false,
            total_layers: None,
            lan_discovery: false,
            layer_mem_mb: 512,
            max_slice_layers: 8,
            max_slice_layers_explicit: false,
            ping_interval_ms: 2000,
            session_ttl_secs: 600,
            generate_tokens: 32,
            swarm_wait_secs: 120,
            simulate_wan_rtt_ms: 0,
            simulate_wan_jitter_ms: 0,
            knowledge_dir: None,
            query: None,
            rag_top_k: 3,
            rag_route_top_peers: 3,
            rag_contextual_enrichment: false,
            rag_rerank_top_k: 5,
            rag_max_context_tokens: 1500,
            rag_max_context_tokens_explicit: false,
            allow_remote_rag_write: false,
            rag_private: false,
            rag_private_explicit: false,
            rag_allowed_peers: Vec::new(),
            embedding_model: None,
            draft_model: None,
            tokenizer_path: None,
            audit_rate: 0.05,
            direct_chaining: true,
            fused_verify: true,
            deep_research: false,
            rlm_context_threshold_chars: 16_000,
            max_rlm_iterations: 3,
            max_sub_queries: 16,
            rlm_max_concurrency: None,
            rlm_script: None,
            api_key: None,
            api_key_file: None,
            api_key_was_placeholder: false,
            initial_credentials_reveal: false,
            print_token: false,
            rotate_token: false,
            rotate_all_secrets: false,
            export_credentials: None,
            rate_limit_rpm: None,
            trusted_proxies: Vec::new(),
            cors_allow_origins: Vec::new(),
            audit_log_path: None,
            cluster_secret: None,
            cluster_secret_was_placeholder: false,
            cluster_secret_auto_generated: false,
            cluster_secret_file: None,
            invite_exp_sec: None,
            invite_sig: None,
            allow_unauthenticated_cluster: false,
            join_uri_parse_error: None,
            join_uri_redacted: None,
            allowed_peers: Vec::new(),
            allowed_peers_file: None,
            dns_seed: Vec::new(),
            response_cache_entries: 256,
            semantic_cache_threshold: None,
            node_role: NodeRoleArg::Auto,
            prefill_disagg_threshold: 256,
            lora_dir: None,
            lora_cache_mb: 512,
            early_exit_threshold: 1.0,
            audit_min_sample_rate: 0.05,
            contributor_priority: true,
            max_concurrent_generations: 4,
            p2p_weights: false,
            rebalance_on_join: false,
            data_dir: None,
            identity_file: None,
            trusted_providers: vec!["huggingface".to_string()],
            air_gapped: false,
            run_bench: false,
            bench_prompts: 8,
            bench_max_tokens: 64,
            serve_http: false,
            http_listen_addr: "127.0.0.1:8787".to_string(),
            http_tls_cert: None,
            http_tls_key: None,
            allow_remote_credential_reveal: false,
            require_auth_agent_card: false,
            a2a_grpc_url: None,
            a2a_compat_v03: false,
            a2a_webhooks: false,
            inference_receipts: false,
            eu_ai_act_provenance: false,
            open_dashboard: false,
            probe_environment: true,
            gpu_index: None,
            no_multi_gpu: false,
            vram_headroom_mb: None,
            vram_budget_mb: None,
            ram_offload_mb: 0,
            kv_vram_reserve_mb: None,
            offload_mode: compute_plane::offload::OffloadMode::Auto,
            offload_ring_slots: compute_plane::offload::DEFAULT_STAGING_RING_SLOTS,
            offload_max_staging_mb: None,
            pcie_h2d_gbps: None,
            moe: super::moe_args::MoeCliConfig::default(),
            moe_vram_policy: compute_plane::moe::placement_policy::MoeVramPolicyKind::Adaptive,
            prefill_chunk_size: None,
            gpu_keepalive: crate::gpu_power::GpuKeepaliveMode::Off,
            calibrate_startup: true,
            ram_page_cache_reserve_mb: None,
            supervisor_child: false,
            print_config: false,
            config_file: None,
            expected_peers: None,
            plan_debounce_ms: 5000,
            plan_wait_timeout_secs: 30,
            allow_layer_overlap: false,
            planner_objective: protocol::AllocationObjective::Latency,
        }
    }
}

impl From<CliArgs> for Config {
    fn from(a: CliArgs) -> Self {
        let air_gapped = a.effective_air_gapped();
        let mut mode = a.mode;
        let mut query = a.query;
        let mut serve_http = false;
        let mut http_listen_addr = "127.0.0.1:8787".to_string();
        let (layers, mut auto_assign_layers) = match a.layers {
            Some(LayerSpec::Range(s, e)) => (Some((s, e)), a.auto_assign_layers),
            Some(LayerSpec::Auto) => (None, true),
            None => (None, a.auto_assign_layers),
        };
        let mut run_bench = false;
        let mut bench_prompts = 8;
        let mut bench_max_tokens = 64;
        if let Some(command) = a.command.clone() {
            match command {
                CliCommand::Contribute => {
                    mode = NodeMode::SwarmNode;
                    if !auto_assign_layers
                        && layers.is_none()
                        && (a.candle_model.is_some() || a.hf_model.is_some())
                    {
                        auto_assign_layers = true;
                    }
                }
                CliCommand::Chat { prompt } => {
                    mode = NodeMode::Client;
                    if query.is_none() {
                        query = prompt;
                    }
                }
                CliCommand::Serve {
                    http_listen_addr: addr,
                } => {
                    serve_http = true;
                    http_listen_addr = addr;
                }
                CliCommand::Bench {
                    prompts,
                    max_tokens,
                } => {
                    mode = NodeMode::Client;
                    run_bench = true;
                    bench_prompts = prompts;
                    bench_max_tokens = max_tokens;
                }
                CliCommand::Scan { .. }
                | CliCommand::Setup { .. }
                | CliCommand::Invite { .. }
                | CliCommand::VerifyReceipt(_)
                | CliCommand::VerifyCard(_) => {}
            }
        }
        if !auto_assign_layers
            && layers.is_none()
            && mode == NodeMode::SwarmNode
            && (a.candle_model.is_some() || a.hf_model.is_some())
        {
            auto_assign_layers = true;
        }
        let lan_discovery = if air_gapped || a.no_lan_discovery {
            false
        } else if a.lan_discovery {
            true
        } else {
            listen_addr_is_local_or_private(&a.listen_addr)
        };
        let trusted_providers = if air_gapped {
            sanitize_air_gapped_providers(&a.trusted_providers)
        } else {
            a.trusted_providers
        };
        let (max_slice_layers, max_slice_layers_explicit) = match a.max_slice_layers {
            Some(v) => (v, true),
            None => (8, false),
        };
        let (rag_max_context_tokens, rag_max_context_tokens_explicit) =
            match a.rag_max_context_tokens {
                Some(v) => (v, true),
                None => (1500, false),
            };
        let allow_remote_rag_write =
            a.allow_remote_rag_write || env_flag_is_true("HARMONY_ALLOW_REMOTE_RAG_WRITE");
        let explicit_rag_private = a
            .rag_private
            .or_else(|| env_optional_bool("HARMONY_RAG_PRIVATE"));
        let is_gateway_only_local_corpus = serve_http && a.knowledge_dir.is_none();
        let (rag_private, rag_private_explicit) = match explicit_rag_private {
            Some(v) => (v, true),
            None => (air_gapped || is_gateway_only_local_corpus, false),
        };
        let rag_allowed_peers = if !a.rag_allowed_peers.is_empty() {
            a.rag_allowed_peers
        } else {
            std::env::var("HARMONY_RAG_ALLOWED_PEERS")
                .ok()
                .map(|raw| {
                    raw.split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToOwned::to_owned)
                        .collect()
                })
                .unwrap_or_default()
        };
        let (wire_quant_mode, wire_quant_explicit) = if let Some(mode) = a.wire_quant {
            (mode, true)
        } else if let Some(raw_wq) = std::env::var("HARMONY_WIRE_QUANT")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
        {
            match raw_wq.parse::<WireQuantMode>() {
                Ok(mode) => (mode, true),
                Err(err) => {
                    warn!(error = %err, "ignoring invalid HARMONY_WIRE_QUANT env value; falling back to default");
                    (DEFAULT_WIRE_QUANT, false)
                }
            }
        } else {
            (DEFAULT_WIRE_QUANT, false)
        };
        let (spillover_policy, spillover_policy_explicit) = if a.allow_cpu_hot_path {
            (SpilloverPolicy::AllowCpuHotPath, true)
        } else if let Some(policy) = a.spillover_policy {
            (policy, true)
        } else if env_flag_is_true("HARMONY_ALLOW_CPU_HOT_PATH") {
            (SpilloverPolicy::AllowCpuHotPath, true)
        } else if let Some(raw_sp) = std::env::var("HARMONY_SPILLOVER_POLICY")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
        {
            match raw_sp.parse::<SpilloverPolicy>() {
                Ok(policy) => (policy, true),
                Err(err) => {
                    warn!(error = %err, "ignoring invalid HARMONY_SPILLOVER_POLICY env value; falling back to gpu-preferred");
                    (SpilloverPolicy::GpuPreferred, false)
                }
            }
        } else {
            (SpilloverPolicy::GpuPreferred, false)
        };
        let force_pipeline_stages = a.force_pipeline_stages.or_else(|| {
            std::env::var("HARMONY_FORCE_PIPELINE_STAGES")
                .ok()
                .and_then(|v| {
                    let trimmed = v.trim();
                    if trimmed.is_empty() {
                        return None;
                    }
                    match trimmed.parse::<u16>() {
                        Ok(n) if n >= 1 => Some(n),
                        _ => {
                            warn!(
                                value = trimmed,
                                "ignoring invalid HARMONY_FORCE_PIPELINE_STAGES env value; must be >= 1"
                            );
                            None
                        }
                    }
                })
        });
        let (wire_dtype, wire_dtype_explicit) = if let Some(arg) = a.wire_dtype {
            (WireDType::from(arg), true)
        } else if let Some(env_wd) = std::env::var("HARMONY_WIRE_DTYPE")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .and_then(|v| v.parse::<WireDType>().ok())
        {
            (env_wd, true)
        } else if !a.enable_quantization && !wire_quant_explicit {
            (WireDType::F32, false)
        } else if wire_quant_explicit {
            let wd = match wire_quant_mode {
                WireQuantMode::Fp16 | WireQuantMode::Auto => WireDType::F16,
                WireQuantMode::Int8 => WireDType::Int8PerToken,
            };
            (wd, false)
        } else {
            (
                DEFAULT_WIRE_QUANT.resolve(None, true).to_wire_dtype(),
                false,
            )
        };
        let udp_busy_poll_us = a
            .udp_busy_poll_us
            .or_else(|| {
                std::env::var("HARMONY_UDP_BUSY_POLL_US")
                    .ok()
                    .and_then(|v| v.trim().parse::<u32>().ok())
            })
            .unwrap_or(50);
        let mtu_profile = a
            .mtu_profile
            .or_else(|| {
                std::env::var("HARMONY_MTU_PROFILE")
                    .ok()
                    .and_then(|v| {
                        let trimmed = v.trim();
                        if trimmed.is_empty() {
                            return None;
                        }
                        match trimmed.parse::<control_plane::MtuProfile>() {
                            Ok(p) => Some(p),
                            Err(err) => {
                                warn!(error = %err, "ignoring invalid HARMONY_MTU_PROFILE; using default lan");
                                None
                            }
                        }
                    })
            })
            .unwrap_or_default();
        let mtu_upper_bound = a
            .mtu_upper_bound
            .or_else(|| {
                std::env::var("HARMONY_MTU_UPPER_BOUND")
                    .ok()
                    .and_then(|v| {
                        let trimmed = v.trim();
                        if trimmed.is_empty() {
                            return None;
                        }
                        match trimmed.parse::<u16>() {
                            Ok(b) if b == 0 || (1200..=65527).contains(&b) => Some(b),
                            Ok(b) => {
                                warn!(
                                    bound = b,
                                    "ignoring invalid HARMONY_MTU_UPPER_BOUND (must be 0 or 1200..=65527); using profile default"
                                );
                                None
                            }
                            Err(err) => {
                                warn!(
                                    error = %err,
                                    "ignoring unparseable HARMONY_MTU_UPPER_BOUND; using profile default"
                                );
                                None
                            }
                        }
                    })
            })
            .unwrap_or_else(|| mtu_profile.mtu_upper_bound());
        let (api_key_raw, api_key_was_placeholder) =
            sanitize_secret_option(a.api_key.or_else(|| std::env::var("HARMONY_API_KEY").ok()));
        let api_key = api_key_raw.map(zeroize::Zeroizing::new);
        if api_key_was_placeholder {
            warn!(
                "ignoring placeholder HARMONY_API_KEY / --api-key value; a fresh 256-bit CSPRNG token will be generated"
            );
        }
        let (cluster_secret_raw, mut cluster_secret_was_placeholder) = sanitize_secret_option(
            a.cluster_secret
                .or_else(|| std::env::var("HARMONY_CLUSTER_SECRET").ok()),
        );
        let mut cluster_secret = cluster_secret_raw.map(zeroize::Zeroizing::new);
        if cluster_secret_was_placeholder {
            warn!(
                "ignoring placeholder HARMONY_CLUSTER_SECRET / --cluster-secret value; a fresh 256-bit CSPRNG cluster secret will be generated"
            );
        }
        let mut bootstrap_peers = a.bootstrap_peers;
        let mut join_uri_parse_error = None;
        let mut join_uri_redacted = None;
        let mut invite_exp_sec = None;
        let mut invite_sig = None;
        if let Some(raw_join) = a.join.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            join_uri_redacted = Some(super::print_config::redact_swarm_uri(raw_join));
            match super::swarm_config::parse_swarm_uri(raw_join) {
                Ok(parsed) => {
                    let target = parsed.to_bootstrap_peer();
                    if !bootstrap_peers.contains(&target) {
                        bootstrap_peers.push(target);
                    }
                    if cluster_secret.is_none() {
                        if let (Some(exp), Some(sig)) = (parsed.exp, parsed.sig) {
                            invite_exp_sec = Some(exp);
                            invite_sig = Some(zeroize::Zeroizing::new(sig));
                        } else if !parsed.token.is_empty() {
                            cluster_secret = Some(zeroize::Zeroizing::new(parsed.token));
                            cluster_secret_was_placeholder = false;
                        }
                    }
                }
                Err(err) => {
                    join_uri_parse_error = Some(format!("invalid --join URI: {err:#}"));
                }
            }
        }
        let shared_kv_cache_type = std::env::var("HARMONY_KV_CACHE_TYPE")
            .ok()
            .and_then(|v| v.trim().parse::<protocol::KvCacheDType>().ok());
        let cache_type_k = a
            .cache_type_k
            .or_else(|| {
                std::env::var("HARMONY_KV_CACHE_TYPE_K")
                    .ok()
                    .and_then(|v| v.trim().parse::<protocol::KvCacheDType>().ok())
            })
            .or(shared_kv_cache_type)
            .unwrap_or_default();
        let cache_type_v = a
            .cache_type_v
            .or_else(|| {
                std::env::var("HARMONY_KV_CACHE_TYPE_V")
                    .ok()
                    .and_then(|v| v.trim().parse::<protocol::KvCacheDType>().ok())
            })
            .or(shared_kv_cache_type)
            .unwrap_or_default();
        let advertise_addr = a.advertise_addr.or_else(|| {
            std::env::var("HARMONY_ADVERTISE_ADDR")
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        });
        if let Some(ref adv) = advertise_addr {
            if let Ok(parsed) = adv.parse::<std::net::SocketAddr>() {
                if parsed.port() == 0 || parsed.ip().is_unspecified() || parsed.ip().is_multicast()
                {
                    warn!(
                        advertise_addr = %adv,
                        "ignoring non-dialable --advertise-addr"
                    );
                }
            } else {
                warn!(
                    advertise_addr = %adv,
                    "ignoring unparseable --advertise-addr (expected HOST:PORT)"
                );
            }
        }
        Self {
            mode,
            layers,
            listen_addr: a.listen_addr,
            advertise_addr,
            bootstrap_peers,
            kv_quant: a.kv_quant,
            cache_type_k,
            cache_type_v,
            enable_quantization: a.enable_quantization,
            wire_dtype,
            wire_dtype_explicit,
            wire_quant_mode,
            wire_quant_explicit,
            spillover_policy,
            spillover_policy_explicit,
            force_pipeline_stages,
            udp_busy_poll_us,
            mtu_upper_bound,
            mtu_profile,
            quic_timeout_ms: a.quic_timeout_ms,
            stage_timeout_secs: a.stage_timeout_secs.or_else(|| {
                std::env::var("HARMONY_STAGE_TIMEOUT_SECS")
                    .ok()
                    .and_then(|v| v.trim().parse::<u64>().ok())
                    .filter(|&v| v >= 1)
            }),
            quic_idle_timeout_ms: a.quic_idle_timeout_ms,
            quic_keep_alive_ms: a.quic_keep_alive_ms,
            specu_draft_k: a.specu_draft_k,
            specu_progressive: a.specu_progressive,
            specu_max_lookahead: a.specu_max_lookahead,
            specu_min_draft_prob: a.specu_min_draft_prob,
            prompt_lookup: {
                let mut pld = compute_plane::PromptLookupConfig {
                    enabled: a.prompt_lookup || env_flag_is_true("HARMONY_PROMPT_LOOKUP"),
                    min_ngram: std::env::var("HARMONY_PLD_MIN_NGRAM")
                        .ok()
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .filter(|_| a.pld_min_ngram == 1)
                        .unwrap_or(a.pld_min_ngram),
                    max_ngram: std::env::var("HARMONY_PLD_MAX_NGRAM")
                        .ok()
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .filter(|_| a.pld_max_ngram == 3)
                        .unwrap_or(a.pld_max_ngram),
                    max_draft_tokens: std::env::var("HARMONY_PLD_MAX_DRAFT_TOKENS")
                        .ok()
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .filter(|_| a.pld_max_draft_tokens == 6)
                        .unwrap_or(a.pld_max_draft_tokens),
                    max_lookup_window: std::env::var("HARMONY_PLD_MAX_LOOKUP_WINDOW")
                        .ok()
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .filter(|_| a.pld_max_lookup_window == 4096)
                        .unwrap_or(a.pld_max_lookup_window),
                    min_accept_rate: std::env::var("HARMONY_PLD_MIN_ACCEPT_RATE")
                        .ok()
                        .and_then(|v| v.trim().parse::<f64>().ok())
                        .filter(|_| (a.pld_min_accept_rate - 0.25).abs() < 1e-12)
                        .unwrap_or(a.pld_min_accept_rate),
                };
                if let Err(e) = pld.validate() {
                    warn!(error = %e, "invalid Prompt Lookup Decoding configuration; clamping to safe bounds");
                    pld = pld.sanitized();
                }
                pld
            },
            contribute_ram_gb: a.contribute_ram_gb.or_else(|| {
                std::env::var("HARMONY_CONTRIBUTE_RAM_GB")
                    .ok()
                    .and_then(|v| v.trim().parse::<f64>().ok())
                    .filter(|v| v.is_finite() && *v >= 0.0)
            }),
            contribute_vram_gb: a.contribute_vram_gb.or_else(|| {
                std::env::var("HARMONY_CONTRIBUTE_VRAM_GB")
                    .ok()
                    .and_then(|v| v.trim().parse::<f64>().ok())
                    .filter(|v| v.is_finite() && *v >= 0.0)
            }),
            local_runtime_url: a.local_runtime_url,
            model_path: a.model_path,
            candle_model: a.candle_model,
            candle_draft_model: a.candle_draft_model,
            hf_model: a.hf_model.or_else(|| {
                std::env::var("HARMONY_HF_MODEL")
                    .ok()
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty())
            }),
            hf_revision: a.hf_revision.or_else(|| {
                std::env::var("HARMONY_HF_REVISION")
                    .ok()
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty())
            }),
            hf_gguf_file: a.hf_gguf_file.or_else(|| {
                std::env::var("HARMONY_HF_GGUF_FILE")
                    .ok()
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty())
            }),
            hf_cache_dir: a.hf_cache_dir,
            allow_model_symlinks: a.allow_model_symlinks
                || env_flag_is_true("HARMONY_ALLOW_MODEL_SYMLINKS"),
            require_model_checksums: a.require_model_checksums
                || env_flag_is_true("HARMONY_REQUIRE_MODEL_CHECKSUMS")
                || air_gapped,
            no_mmap: a.no_mmap || env_flag_is_true("HARMONY_NO_MMAP"),
            auto_assign_layers,
            total_layers: a.total_layers,
            lan_discovery,
            layer_mem_mb: a.layer_mem_mb,
            max_slice_layers,
            max_slice_layers_explicit,
            ping_interval_ms: a.ping_interval_ms,
            session_ttl_secs: a.session_ttl_secs,
            generate_tokens: a.generate_tokens,
            swarm_wait_secs: a.swarm_wait_secs,
            simulate_wan_rtt_ms: a.simulate_wan_rtt_ms,
            simulate_wan_jitter_ms: a.simulate_wan_jitter_ms,
            knowledge_dir: a.knowledge_dir,
            query,
            rag_top_k: a.rag_top_k,
            rag_route_top_peers: a.rag_route_top_peers,
            rag_contextual_enrichment: a.rag_contextual_enrichment,
            rag_rerank_top_k: a.rag_rerank_top_k,
            rag_max_context_tokens,
            rag_max_context_tokens_explicit,
            allow_remote_rag_write,
            rag_private,
            rag_private_explicit,
            rag_allowed_peers,
            embedding_model: a.embedding_model,
            draft_model: a.draft_model,
            tokenizer_path: a.tokenizer_path,
            audit_rate: a.audit_rate,
            direct_chaining: a.direct_chaining,
            fused_verify: a.fused_verify,
            deep_research: a.deep_research,
            rlm_context_threshold_chars: a.rlm_context_threshold_chars,
            max_rlm_iterations: a.max_rlm_iterations,
            max_sub_queries: a.max_sub_queries,
            rlm_max_concurrency: a.rlm_max_concurrency,
            rlm_script: a.rlm_script,
            api_key,
            api_key_file: a.api_key_file.or_else(|| {
                std::env::var("HARMONY_API_KEY_FILE")
                    .ok()
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            }),
            api_key_was_placeholder,
            initial_credentials_reveal: false,
            print_token: a.print_token,
            rotate_token: a.rotate_token,
            rotate_all_secrets: a.rotate_all_secrets,
            export_credentials: a.export_credentials,
            rate_limit_rpm: a.rate_limit_rpm,
            trusted_proxies: if !a.trusted_proxies.is_empty() {
                a.trusted_proxies
            } else {
                std::env::var("HARMONY_TRUSTED_PROXIES")
                    .ok()
                    .map(|raw| {
                        raw.split(',')
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(ToOwned::to_owned)
                            .collect()
                    })
                    .unwrap_or_default()
            },
            cors_allow_origins: if !a.cors_allow_origins.is_empty() {
                a.cors_allow_origins
            } else {
                std::env::var("HARMONY_CORS_ORIGINS")
                    .ok()
                    .map(|raw| {
                        raw.split(',')
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(ToOwned::to_owned)
                            .collect()
                    })
                    .unwrap_or_default()
            },
            audit_log_path: a.audit_log_path,
            cluster_secret,
            cluster_secret_was_placeholder,
            cluster_secret_auto_generated: false,
            cluster_secret_file: a.cluster_secret_file.or_else(|| {
                std::env::var("HARMONY_CLUSTER_SECRET_FILE")
                    .ok()
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            }),
            invite_exp_sec,
            invite_sig,
            allow_unauthenticated_cluster: a.allow_unauthenticated_cluster,
            join_uri_parse_error,
            join_uri_redacted,
            allowed_peers: a.allowed_peers,
            allowed_peers_file: a.allowed_peers_file.or_else(|| {
                std::env::var("HARMONY_ALLOWED_PEERS_FILE")
                    .ok()
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            }),
            dns_seed: if !a.dns_seed.is_empty() {
                a.dns_seed
            } else {
                std::env::var("HARMONY_DNS_SEEDS")
                    .ok()
                    .map(|raw| {
                        raw.split(',')
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(ToOwned::to_owned)
                            .collect()
                    })
                    .unwrap_or_default()
            },
            response_cache_entries: a.response_cache_entries,
            semantic_cache_threshold: a.semantic_cache_threshold,
            node_role: a.node_role,
            prefill_disagg_threshold: a.prefill_disagg_threshold,
            lora_dir: a.lora_dir,
            lora_cache_mb: a.lora_cache_mb,
            early_exit_threshold: a.early_exit_threshold,
            audit_min_sample_rate: a.audit_min_sample_rate,
            contributor_priority: a.contributor_priority,
            max_concurrent_generations: a.max_concurrent_generations,
            p2p_weights: a.p2p_weights,
            rebalance_on_join: a.rebalance_on_join,
            data_dir: a.data_dir,
            identity_file: None,
            trusted_providers,
            air_gapped,
            run_bench,
            bench_prompts,
            bench_max_tokens,
            serve_http,
            http_listen_addr,
            http_tls_cert: a.http_tls_cert.or_else(|| {
                std::env::var("HARMONY_HTTP_TLS_CERT")
                    .ok()
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            }),
            http_tls_key: a.http_tls_key.or_else(|| {
                std::env::var("HARMONY_HTTP_TLS_KEY")
                    .ok()
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            }),
            allow_remote_credential_reveal: a.allow_remote_credential_reveal,
            require_auth_agent_card: a.require_auth_agent_card
                || env_flag_is_true("HARMONY_REQUIRE_AUTH_AGENT_CARD"),
            a2a_grpc_url: a
                .a2a_grpc_url
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
                .or_else(|| {
                    std::env::var("HARMONY_A2A_GRPC_URL")
                        .ok()
                        .map(|v| v.trim().to_string())
                        .filter(|v| !v.is_empty())
                }),
            a2a_compat_v03: a.a2a_compat_v03 || env_flag_is_true("HARMONY_A2A_COMPAT_V03"),
            a2a_webhooks: a.a2a_webhooks || env_flag_is_true("HARMONY_A2A_WEBHOOKS"),
            inference_receipts: a.inference_receipts
                || env_flag_is_true("HARMONY_INFERENCE_RECEIPTS"),
            eu_ai_act_provenance: a.eu_ai_act_provenance
                || env_flag_is_true("HARMONY_EU_AI_ACT_PROVENANCE"),
            open_dashboard: a.open,
            probe_environment: true,
            gpu_index: if !a.gpu_index.is_empty() {
                Some(a.gpu_index)
            } else {
                std::env::var("HARMONY_GPU_INDEX")
                    .ok()
                    .map(|raw| {
                        raw.split(',')
                            .filter_map(|s| s.trim().parse::<usize>().ok())
                            .collect::<Vec<_>>()
                    })
                    .filter(|v| !v.is_empty())
            },
            no_multi_gpu: a.no_multi_gpu || env_flag_is_true("HARMONY_NO_MULTI_GPU"),
            vram_headroom_mb: a.vram_headroom_mb.or_else(|| {
                std::env::var("HARMONY_VRAM_HEADROOM_MB")
                    .ok()
                    .and_then(|v| v.trim().parse::<u32>().ok())
            }),
            vram_budget_mb: a.vram_budget_mb.or_else(|| {
                std::env::var("HARMONY_VRAM_BUDGET_MB")
                    .ok()
                    .and_then(|v| v.trim().parse::<u32>().ok())
            }),
            ram_offload_mb: a
                .ram_offload_mb
                .or_else(|| {
                    std::env::var("HARMONY_RAM_OFFLOAD_MB")
                        .ok()
                        .and_then(|v| v.trim().parse::<u32>().ok())
                })
                .unwrap_or(0),
            kv_vram_reserve_mb: a.kv_vram_reserve_mb.or_else(|| {
                std::env::var("HARMONY_KV_VRAM_RESERVE_MB")
                    .ok()
                    .and_then(|v| v.trim().parse::<u32>().ok())
            }),
            offload_mode: a
                .offload_mode
                .as_deref()
                .and_then(|s| s.parse::<compute_plane::offload::OffloadMode>().ok())
                .or_else(|| {
                    std::env::var("HARMONY_OFFLOAD_MODE")
                        .ok()
                        .and_then(|s| s.parse::<compute_plane::offload::OffloadMode>().ok())
                })
                .unwrap_or(compute_plane::offload::OffloadMode::Auto),
            offload_ring_slots: a
                .offload_ring_slots
                .or_else(|| {
                    std::env::var("HARMONY_OFFLOAD_RING_SLOTS")
                        .ok()
                        .and_then(|v| v.trim().parse::<usize>().ok())
                })
                .unwrap_or(compute_plane::offload::DEFAULT_STAGING_RING_SLOTS)
                .clamp(2, compute_plane::offload::MAX_STAGING_RING_SLOTS),
            offload_max_staging_mb: a.offload_max_staging_mb.or_else(|| {
                std::env::var("HARMONY_OFFLOAD_MAX_STAGING_MB")
                    .ok()
                    .and_then(|v| v.trim().parse::<u32>().ok())
            }),
            pcie_h2d_gbps: a
                .pcie_h2d_gbps
                .or_else(|| {
                    std::env::var("HARMONY_PCIE_H2D_GBPS")
                        .ok()
                        .and_then(|v| v.trim().parse::<f64>().ok())
                })
                .filter(|v| v.is_finite() && *v > 0.0),
            moe: {
                let mut m = super::moe_args::resolve_moe_config(
                    a.moe_split_mode,
                    a.moe_cpu_repack,
                    a.moe_expert_replicas,
                    a.moe_activation_decay,
                    a.moe_max_migration_mb,
                );
                if a.moe_cpu_cache_mb.is_some() {
                    m.cpu_cache_mb = a.moe_cpu_cache_mb;
                }
                m
            },
            moe_vram_policy: a
                .moe_vram_policy
                .or_else(|| {
                    std::env::var("HARMONY_MOE_VRAM_POLICY")
                        .ok()
                        .and_then(|s| super::runtime_schema::parse_moe_vram_policy(&s).ok())
                })
                .unwrap_or_default(),
            prefill_chunk_size: a.prefill_chunk_size.or_else(|| {
                std::env::var("HARMONY_PREFILL_CHUNK_SIZE")
                    .ok()
                    .and_then(|s| super::runtime_schema::parse_prefill_chunk_size(&s).ok())
            }),
            gpu_keepalive: a
                .gpu_keepalive
                .or_else(|| {
                    std::env::var("HARMONY_GPU_KEEPALIVE")
                        .ok()
                        .and_then(|s| super::runtime_schema::parse_gpu_keepalive(&s).ok())
                })
                .unwrap_or_default(),
            calibrate_startup: a
                .calibrate_startup
                .or_else(|| env_optional_bool("HARMONY_CALIBRATE_STARTUP"))
                .unwrap_or(true),
            ram_page_cache_reserve_mb: a.ram_page_cache_reserve_mb.or_else(|| {
                std::env::var("HARMONY_RAM_PAGE_CACHE_RESERVE_MB")
                    .ok()
                    .and_then(|v| v.trim().parse::<u64>().ok())
            }),
            supervisor_child: a.supervisor_child,
            print_config: a.print_config,
            config_file: a.config.clone().or_else(|| {
                std::env::var("HARMONY_CONFIG")
                    .ok()
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            }),
            expected_peers: a.expected_peers.or_else(|| {
                std::env::var("HARMONY_EXPECTED_PEERS")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
            }),
            plan_debounce_ms: a
                .plan_debounce_ms
                .or_else(|| {
                    std::env::var("HARMONY_PLAN_DEBOUNCE_MS")
                        .ok()
                        .and_then(|v| v.trim().parse::<u64>().ok())
                })
                .unwrap_or(5000),
            plan_wait_timeout_secs: a
                .plan_wait_timeout_secs
                .or_else(|| {
                    std::env::var("HARMONY_PLAN_WAIT_TIMEOUT_SECS")
                        .ok()
                        .and_then(|v| v.trim().parse::<u64>().ok())
                })
                .unwrap_or(30),
            allow_layer_overlap: a.allow_layer_overlap
                || env_flag_is_true("HARMONY_ALLOW_LAYER_OVERLAP"),
            planner_objective: a
                .planner_objective
                .or_else(|| {
                    std::env::var("HARMONY_PLANNER_OBJECTIVE")
                        .ok()
                        .and_then(|v| {
                            let trimmed = v.trim();
                            if trimmed.is_empty() {
                                return None;
                            }
                            match trimmed.parse::<protocol::AllocationObjective>() {
                                Ok(obj) => Some(obj),
                                Err(err) => {
                                    warn!(
                                        error = %err,
                                        "ignoring invalid HARMONY_PLANNER_OBJECTIVE; falling back to latency"
                                    );
                                    None
                                }
                            }
                        })
                })
                .unwrap_or_default(),
        }
    }
}

fn apply_saved_swarm_config(
    cfg: &mut Config,
    args: &CliArgs,
    saved: &super::swarm_config::SavedSwarmConfig,
    toml_table: Option<&toml::map::Map<String, toml::Value>>,
) -> anyhow::Result<()> {
    use super::swarm_config::{ModelSourceConfig, SwarmRole};
    let worker_has = |key: &str| toml_table.is_some_and(|table| table.contains_key(key));
    let env_set = |name: &str| {
        std::env::var(name)
            .ok()
            .is_some_and(|v| !v.trim().is_empty())
    };

    if args.command.is_none() {
        match saved.role {
            SwarmRole::GatewayWorker => {
                cfg.mode = super::NodeMode::Hybrid;
                if !worker_has("serve_http") && !env_set("HARMONY_SERVE_HTTP") {
                    cfg.serve_http = true;
                }
                if !worker_has("http_listen_addr") && !env_set("HARMONY_HTTP_LISTEN_ADDR") {
                    cfg.http_listen_addr = saved.http_listen_addr.clone();
                }
            }
            SwarmRole::WorkerOnly => {
                cfg.mode = super::NodeMode::SwarmNode;
                if !worker_has("serve_http") && !env_set("HARMONY_SERVE_HTTP") {
                    cfg.serve_http = false;
                }
            }
            SwarmRole::GatewayOnly => {
                cfg.mode = super::NodeMode::Client;
                if !worker_has("serve_http") && !env_set("HARMONY_SERVE_HTTP") {
                    cfg.serve_http = true;
                }
                if !worker_has("http_listen_addr") && !env_set("HARMONY_HTTP_LISTEN_ADDR") {
                    cfg.http_listen_addr = saved.http_listen_addr.clone();
                }
            }
        }
    }
    if args.listen_addr == "0.0.0.0:7777"
        && !env_set("HARMONY_LISTEN_ADDR")
        && !worker_has("listen_addr")
    {
        cfg.listen_addr = saved.listen_addr.clone();
        if saved
            .listen_addr
            .parse::<std::net::SocketAddr>()
            .is_ok_and(|sock| sock.port() == 7778)
        {
            cfg.lan_discovery = false;
        }
    }
    if cfg.identity_file.is_none() {
        cfg.identity_file = Some(saved.identity_file.clone());
    }
    if cfg.cluster_secret_file.is_none() && !worker_has("cluster_secret_file") {
        cfg.cluster_secret_file = Some(saved.cluster_secret_file.clone());
    }
    if cfg.bootstrap_peers.is_empty() && !worker_has("join") {
        cfg.bootstrap_peers = saved.bootstrap_peers.clone();
    }
    if cfg.contribute_ram_gb.is_none() && !worker_has("contribute_ram_gb") {
        cfg.contribute_ram_gb = Some(saved.contribute_ram_gb);
    }
    if cfg.contribute_vram_gb.is_none() && !worker_has("contribute_vram_gb") {
        cfg.contribute_vram_gb = Some(saved.contribute_vram_gb);
    }
    if cfg.hf_model.is_none()
        && cfg.candle_model.is_none()
        && cfg.model_path.is_none()
        && cfg.local_runtime_url.is_none()
    {
        match &saved.model_source {
            ModelSourceConfig::Local {
                candle_model,
                tokenizer_path,
            } => {
                cfg.candle_model = Some(candle_model.clone());
                cfg.tokenizer_path = Some(tokenizer_path.clone());
            }
            ModelSourceConfig::HuggingFace { repo_id } => {
                cfg.hf_model = Some(repo_id.clone());
            }
        }
    }
    if saved.role != SwarmRole::GatewayOnly
        && cfg.layers.is_none()
        && !cfg.auto_assign_layers
        && !worker_has("layers")
    {
        match super::parse_layer_spec(&saved.layers).map_err(anyhow::Error::msg)? {
            super::LayerSpec::Auto => {
                cfg.layers = None;
                cfg.auto_assign_layers = true;
            }
            super::LayerSpec::Range(start, end) => {
                cfg.layers = Some((start, end));
                cfg.auto_assign_layers = false;
            }
        }
    }
    if saved.air_gapped && !cfg.air_gapped && !worker_has("air_gapped") {
        cfg.air_gapped = true;
        cfg.lan_discovery = false;
        cfg.trusted_providers = sanitize_air_gapped_providers(&cfg.trusted_providers);
        if !cfg.rag_private_explicit {
            cfg.rag_private = true;
        }
    }
    if cfg.serve_http && cfg.knowledge_dir.is_none() && !cfg.rag_private_explicit {
        cfg.rag_private = true;
    }
    if !cfg.wire_quant_explicit
        && !cfg.wire_dtype_explicit
        && cfg.enable_quantization
        && !worker_has("wire_quant")
    {
        if let Some(wq) = saved.wire_quant {
            cfg.wire_quant_mode = wq;
            cfg.wire_quant_explicit = true;
            cfg.wire_dtype = cfg.effective_wire_dtype();
        }
    }
    if args.kv_quant == protocol::KvQuantMode::Auto
        && !env_set("HARMONY_KV_QUANT")
        && !worker_has("kv_quant")
    {
        if let Some(kq) = saved.kv_quant {
            cfg.kv_quant = kq;
        }
    }
    if !cfg.spillover_policy_explicit && !worker_has("spillover_policy") {
        if let Some(sp) = saved.spillover_policy {
            cfg.spillover_policy = sp;
            cfg.spillover_policy_explicit = true;
        }
    }
    if args.mtu_upper_bound.is_none() && !env_set("HARMONY_MTU_UPPER_BOUND") {
        if let Some(mtu) = saved.mtu_upper_bound {
            if mtu != 0 && !(1200..=65527).contains(&mtu) {
                anyhow::bail!(
                    "saved config.toml mtu_upper_bound must be 0 or 1200..=65527, got {mtu}"
                );
            }
            cfg.mtu_upper_bound = mtu;
        }
    }
    Ok(())
}

impl Config {
    /// Construct [`Config`] from [`CliArgs`], loading `--config` / `HARMONY_CONFIG`
    /// (`worker.toml`) when set while preserving `CLI > env > worker.toml > defaults`.
    pub fn from_cli_with_worker_toml(args: CliArgs) -> anyhow::Result<Self> {
        Self::resolve_unified(args, None, None)
    }

    /// Unified configuration resolver enforcing
    /// `CLI > env > worker.toml > config.toml > node-profile.json > defaults`.
    pub fn resolve_unified(
        args: CliArgs,
        saved_swarm: Option<&super::swarm_config::SavedSwarmConfig>,
        legacy_profile: Option<&crate::orchestrator::scanner::NodeProfile>,
    ) -> anyhow::Result<Self> {
        let mut cfg = Config::from(args.clone());
        let toml_table = if let Some(path) = cfg.config_file.clone() {
            Some(super::worker_toml::load_worker_toml_into_config(
                &mut cfg, &args, &path,
            )?)
        } else {
            None
        };
        if let Some(saved) = saved_swarm {
            apply_saved_swarm_config(&mut cfg, &args, saved, toml_table.as_ref())?;
        }
        if let Some(profile) = legacy_profile {
            crate::onboarding::apply_saved_profile_to_config(&mut cfg, profile);
        }
        let overrides = super::runtime_schema::RuntimeTuningOverrides {
            vram_budget_mb: args.vram_budget_mb,
            moe_cpu_repack: args.moe_cpu_repack,
            moe_vram_policy: args.moe_vram_policy,
            prefill_chunk_size: args.prefill_chunk_size,
            gpu_keepalive: args.gpu_keepalive,
            calibrate_startup: args.calibrate_startup,
            ram_page_cache_reserve_mb: args.ram_page_cache_reserve_mb,
        };
        let config_toml_tuning =
            saved_swarm.map(|saved| super::runtime_schema::RuntimeTuningOverrides {
                vram_budget_mb: saved.vram_budget_mb,
                moe_cpu_repack: saved.moe_cpu_repack,
                moe_vram_policy: None,
                prefill_chunk_size: None,
                gpu_keepalive: saved.gpu_keepalive,
                calibrate_startup: None,
                ram_page_cache_reserve_mb: None,
            });
        let ctx = super::runtime_schema::ValidationContext {
            vram_headroom_mb: cfg.vram_headroom_mb,
            contribute_ram_gb: cfg.contribute_ram_gb,
            no_mmap: cfg.no_mmap,
        };
        let (resolved, _) = super::runtime_schema::RuntimeTuningSchema::resolve_with_config_toml(
            &overrides,
            &super::runtime_schema::ProcessEnvLookup,
            toml_table.as_ref(),
            config_toml_tuning.as_ref(),
            &ctx,
        )?;
        cfg.vram_budget_mb = resolved.vram_budget_mb;
        cfg.moe.cpu_repack = resolved.moe_cpu_repack;
        cfg.moe_vram_policy = resolved.moe_vram_policy;
        cfg.prefill_chunk_size = resolved.prefill_chunk_size;
        cfg.gpu_keepalive = resolved.gpu_keepalive;
        cfg.calibrate_startup = resolved.calibrate_startup;
        cfg.ram_page_cache_reserve_mb = resolved.ram_page_cache_reserve_mb;
        Ok(cfg)
    }
}

impl std::fmt::Debug for Config {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Config")
            .field("mode", &self.mode)
            .field("layers", &self.layers)
            .field("listen_addr", &self.listen_addr)
            .field("bootstrap_peers", &self.bootstrap_peers)
            .field("air_gapped", &self.air_gapped)
            .field("require_model_checksums", &self.require_model_checksums)
            .field("allow_model_symlinks", &self.allow_model_symlinks)
            .field("no_mmap", &self.no_mmap)
            .field("candle_model", &self.candle_model)
            .field("hf_model", &self.hf_model)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("api_key_file", &self.api_key_file)
            .field(
                "cluster_secret",
                &self.cluster_secret.as_ref().map(|_| "[REDACTED]"),
            )
            .field("cluster_secret_file", &self.cluster_secret_file)
            .field(
                "invite_sig",
                &self.invite_sig.as_ref().map(|_| "[REDACTED]"),
            )
            .field("serve_http", &self.serve_http)
            .field("http_listen_addr", &self.http_listen_addr)
            .finish_non_exhaustive()
    }
}
