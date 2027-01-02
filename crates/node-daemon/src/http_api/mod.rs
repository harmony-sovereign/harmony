//! OpenAI-compatible HTTP API (`/v1/models`, `/v1/chat/completions`),
//! swarm-native endpoints (`/v1/rag/query`, `/v1/research/deep`, `/v1/swarm/status`),
//! Prometheus `/metrics`, and a built-in web UI / telemetry dashboard.

mod a2a;
mod a2a_card;
mod a2a_types;
mod a2a_v1;
pub mod a2a_webhook;
mod auth;
mod cache;
mod chat;
mod cors;
mod credentials;
mod dashboard_metrics;
mod rag_documents;
mod rag_research;
mod receipts;
mod recommend;
pub mod scheduler;
mod tls;
mod tools_json;
mod web_assets;

pub use auth::{parse_trusted_proxies, IpCidr};
pub use cors::{parse_cors_origin, parse_cors_origins, ParsedOrigin};
pub use tls::HttpTlsConfig;

#[cfg(test)]
mod tests;

use crate::cli::swarm_config::{detect_primary_lan_ip, SwarmJoinUri};
use crate::client::{ClientConfig, SwarmClient};
use crate::handler::NodeHandler;
use crate::orchestrator::scanner::resolve_data_dir;
use crate::rag::{KnowledgeState, HASH_EMBEDDING_DIM};
use crate::rlm_planner::DEFAULT_SCRIPT;
use a2a::A2aTaskStore;
use anyhow::{bail, Result};
use axum::routing::{get, post};
use axum::serve::ListenerExt;
use axum::Router;
use cache::{CacheHitKind, ExactResponseCache, SemanticResponseCache, SingleflightCoalescer};
use chat::chat_completions;
pub(crate) use chat::{prompt_from_messages, truncate_at_stop};
use compute_plane::SwarmTokenizer;
use control_plane::ControlPlaneNetwork;
use dashboard_metrics::{dashboard, healthz, metrics, readyz, root};
use knowledge_plane::{DeterministicHashEmbedder, EmbeddingProvider};
use protocol::{DraftGenerator, GrammarConstraint, PeerCapability, QueryAnswerer, SessionId};
pub(crate) use rag_research::{
    build_rag_prompt_plan, build_research_turns, sanitize_research_completion,
};
use rag_research::{deep_research_endpoint, rag_query};
use scheduler::{ContributorPriorityScheduler, QueueTier};
use std::collections::VecDeque;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{watch, Mutex};
use tokio::task::JoinHandle;
use tracing::{info, warn};
use zeroize::Zeroizing;

#[derive(Debug, Clone, Default)]
pub(super) struct StageTelemetryTotal {
    pub(super) compute_secs: f64,
    pub(super) net_secs: f64,
    pub(super) offload_h2d_ms: f32,
    pub(super) ram_offloaded_layers: u16,
    pub(super) outbound_wire_dtype: Option<String>,
    pub(super) inbound_wire_dtype: Option<String>,
}

type StageTelemetryTotals = std::collections::HashMap<(String, String), StageTelemetryTotal>;

/// Shared gateway runtime state backing the Axum router.
#[derive(Clone)]
pub struct HttpApiState {
    net: Arc<ControlPlaneNetwork>,
    client_cfg: ClientConfig,
    local_handler: Option<Arc<NodeHandler>>,
    drafter: Arc<dyn DraftGenerator>,
    tokenizer: Arc<dyn SwarmTokenizer>,
    swarm_wait: Duration,
    default_max_tokens: u32,
    model_ids: Vec<String>,
    local_peer_id: String,
    total_layers_hint: Option<u16>,
    api_key: Arc<std::sync::RwLock<Option<Zeroizing<String>>>>,
    cluster_secret: Arc<std::sync::RwLock<Option<Zeroizing<String>>>>,
    pending_ui_reveal: Arc<AtomicBool>,
    rate_limit_rpm: Option<u32>,
    rate_limiter: Arc<Mutex<auth::SlidingWindowRateLimiter>>,
    failed_auth_limiter: Arc<Mutex<auth::SlidingWindowRateLimiter>>,
    pub(super) trusted_proxies: Vec<IpCidr>,
    pub(super) cors_allow_origins: Vec<ParsedOrigin>,
    prefix_sessions: Arc<Mutex<PrefixSessionCache>>,
    pinned_route: Arc<std::sync::Mutex<crate::client::route_pin::PinnedRouteCache>>,
    throughput: Arc<Mutex<ThroughputWindow>>,
    requests_total: Arc<AtomicU64>,
    failovers_total: Arc<AtomicU64>,
    embedder: Arc<dyn EmbeddingProvider>,
    knowledge: Option<Arc<KnowledgeState>>,
    rag_route_top_peers: usize,
    rag_rerank_top_k: usize,
    pub(super) rag_max_context_tokens: usize,
    answerer: Option<Arc<dyn QueryAnswerer>>,
    rlm_script: String,
    default_max_iterations: u32,
    default_max_sub_queries: usize,
    default_context_threshold_chars: usize,
    pub(super) default_rlm_max_concurrency: Option<usize>,
    exact_cache: Arc<Mutex<ExactResponseCache>>,
    semantic_cache: Arc<Mutex<SemanticResponseCache>>,
    semantic_cache_threshold: Option<f32>,
    singleflight: Arc<SingleflightCoalescer>,
    scheduler: Arc<ContributorPriorityScheduler>,
    cache_hits_exact: Arc<AtomicU64>,
    cache_hits_semantic: Arc<AtomicU64>,
    cache_hits_none: Arc<AtomicU64>,
    early_exits_total: Arc<AtomicU64>,
    last_early_exit_layer: Arc<std::sync::Mutex<Option<u16>>>,
    last_active_adapter: Arc<std::sync::Mutex<Option<String>>>,
    last_rag_route_peers: Arc<std::sync::Mutex<Vec<String>>>,
    last_cache_hit: Arc<std::sync::Mutex<CacheHitKind>>,
    last_queue_tier: Arc<std::sync::Mutex<QueueTier>>,
    stage_telemetry_totals: Arc<std::sync::Mutex<StageTelemetryTotals>>,
    last_cross_host_hops: Arc<AtomicU64>,
    queue_requests_contributor: Arc<AtomicU64>,
    queue_requests_consumer: Arc<AtomicU64>,
    next_draft_id: Arc<AtomicU64>,
    a2a_tasks: Arc<A2aTaskStore>,
    data_dir: std::path::PathBuf,
    trusted_providers: Vec<String>,
    pub(super) air_gapped: bool,
    pub(super) rag_private: bool,
    http_listen_addr: String,
    pub(super) http_tls_enabled: bool,
    pub(super) allow_remote_credential_reveal: bool,
    pub(super) require_auth_agent_card: bool,
    pub(super) a2a_grpc_url: Option<String>,
    pub(super) a2a_compat_v03: bool,
    pub(super) a2a_webhooks: bool,
    pub(super) webhook_guard:
        Arc<a2a_webhook::WebhookGuard<a2a_webhook::TokioDnsResolver, a2a_webhook::SystemClock>>,
    pub(super) inference_receipts: bool,
    pub(super) eu_ai_act_provenance: bool,
    pub(super) hf_revision: Option<String>,
    pub(super) weight_manifest_hash: Option<String>,
}

pub(super) const DEFAULT_HTTP_BODY_LIMIT_BYTES: usize = 2 * 1024 * 1024;
pub(super) const RAG_UPLOAD_BODY_LIMIT_BYTES: usize = 32 * 1024 * 1024;

const THROUGHPUT_WINDOW: Duration = Duration::from_secs(5);
const THROUGHPUT_DEDUP_INTERVAL: Duration = Duration::from_millis(200);

#[derive(Debug, Clone, Default)]
struct ThroughputWindow {
    samples: VecDeque<(Instant, u64)>,
    tok_per_sec: f64,
}

#[derive(Debug, Clone)]
struct PrefixSessionEntry {
    vocab_fingerprint: u64,
    adapter_id: Option<String>,
    cached_prefix_tokens: Vec<u32>,
    session_id: SessionId,
    pinned_route: Vec<protocol::PeerId>,
    last_used_at: Instant,
    session_epoch: u64,
}

#[derive(Debug, Clone)]
struct PrefixSessionCache {
    cap: usize,
    ttl: Duration,
    next_epoch: u64,
    entries: VecDeque<PrefixSessionEntry>,
}

impl PrefixSessionCache {
    fn new(cap: usize) -> Self {
        Self::with_ttl(cap, Self::ttl_for_worker_session_ttl_secs(600))
    }

    fn with_ttl(cap: usize, ttl: Duration) -> Self {
        Self {
            cap: cap.max(1),
            ttl,
            next_epoch: 1,
            entries: VecDeque::new(),
        }
    }

    /// Clamp gateway prefix-session TTL strictly below worker `session_ttl_secs`
    /// (`min(worker_ttl * 80%, 480s)`) so idle-reaped worker sessions are never reused.
    fn ttl_for_worker_session_ttl_secs(worker_ttl_secs: u64) -> Duration {
        if worker_ttl_secs == 0 {
            return Duration::from_secs(480);
        }
        let clamped_secs = ((worker_ttl_secs.saturating_mul(4)) / 5).clamp(1, 480);
        Duration::from_secs(clamped_secs)
    }

    fn prune_expired(&mut self, now: Instant) {
        if self.ttl.is_zero() {
            return;
        }
        let ttl = self.ttl;
        self.entries
            .retain(|entry| now.saturating_duration_since(entry.last_used_at) < ttl);
    }

    /// Exclusively check out (pop) the longest matching prefix entry that has not expired.
    /// Concurrent callers with the same prefix will never share the same `SessionId`.
    fn checkout_best_match(
        &mut self,
        vocab_fingerprint: u64,
        adapter_id: Option<&str>,
        prompt_tokens: &[u32],
    ) -> Option<(SessionId, usize, Vec<protocol::PeerId>)> {
        self.prune_expired(Instant::now());
        let mut best: Option<(usize, u64, SessionId, usize)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            if entry.vocab_fingerprint != vocab_fingerprint
                || entry.adapter_id.as_deref() != adapter_id
            {
                continue;
            }
            let prefix = &entry.cached_prefix_tokens;
            if prefix.len() > prompt_tokens.len() || !prompt_tokens.starts_with(prefix) {
                continue;
            }
            if best.is_none_or(|(best_len, best_epoch, _, _)| {
                (prefix.len(), entry.session_epoch) > (best_len, best_epoch)
            }) {
                best = Some((prefix.len(), entry.session_epoch, entry.session_id, idx));
            }
        }
        let (prefix_len, _epoch, session_id, idx) = best?;
        let entry = self.entries.remove(idx)?;
        Some((session_id, prefix_len, entry.pinned_route))
    }

    #[cfg(test)]
    fn best_match(
        &mut self,
        vocab_fingerprint: u64,
        adapter_id: Option<&str>,
        prompt_tokens: &[u32],
    ) -> Option<(SessionId, usize, Vec<protocol::PeerId>)> {
        self.checkout_best_match(vocab_fingerprint, adapter_id, prompt_tokens)
    }

    fn remember(
        &mut self,
        vocab_fingerprint: u64,
        adapter_id: Option<String>,
        cached_prefix_tokens: Vec<u32>,
        session_id: SessionId,
        pinned_route: Vec<protocol::PeerId>,
    ) {
        if cached_prefix_tokens.is_empty() {
            return;
        }
        let now = Instant::now();
        self.prune_expired(now);
        self.entries.retain(|entry| {
            entry.session_id != session_id
                && !(entry.vocab_fingerprint == vocab_fingerprint
                    && entry.adapter_id == adapter_id
                    && entry.cached_prefix_tokens == cached_prefix_tokens)
        });
        let session_epoch = self.next_epoch;
        self.next_epoch = self.next_epoch.wrapping_add(1);
        self.entries.push_back(PrefixSessionEntry {
            vocab_fingerprint,
            adapter_id,
            cached_prefix_tokens,
            session_id,
            pinned_route,
            last_used_at: now,
            session_epoch,
        });
        while self.entries.len() > self.cap {
            let _ = self.entries.pop_front();
        }
    }
}
impl HttpApiState {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        net: Arc<ControlPlaneNetwork>,
        client_cfg: ClientConfig,
        local_handler: Option<Arc<NodeHandler>>,
        drafter: Arc<dyn DraftGenerator>,
        tokenizer: Arc<dyn SwarmTokenizer>,
        swarm_wait: Duration,
        default_max_tokens: u32,
        model_ids: Vec<String>,
        local_peer_id: String,
        total_layers_hint: Option<u16>,
        api_key: Option<String>,
        rate_limit_rpm: Option<u32>,
    ) -> Self {
        let mut model_ids = model_ids;
        if model_ids.is_empty() {
            model_ids.push("swarm-auto".to_string());
        }
        model_ids.sort();
        model_ids.dedup();
        let spillover = client_cfg.spillover_policy;
        Self {
            net,
            client_cfg,
            local_handler,
            drafter,
            tokenizer,
            swarm_wait,
            default_max_tokens,
            model_ids,
            local_peer_id,
            total_layers_hint,
            api_key: Arc::new(std::sync::RwLock::new(api_key.map(Zeroizing::new))),
            cluster_secret: Arc::new(std::sync::RwLock::new(None)),
            pending_ui_reveal: Arc::new(AtomicBool::new(false)),
            rate_limit_rpm,
            rate_limiter: Arc::new(Mutex::new(auth::SlidingWindowRateLimiter::new(
                auth::MAX_RATE_LIMIT_BUCKETS,
                auth::RATE_LIMIT_WINDOW,
            ))),
            failed_auth_limiter: Arc::new(Mutex::new(auth::SlidingWindowRateLimiter::new(
                auth::MAX_RATE_LIMIT_BUCKETS,
                auth::RATE_LIMIT_WINDOW,
            ))),
            trusted_proxies: Vec::new(),
            cors_allow_origins: Vec::new(),
            prefix_sessions: Arc::new(Mutex::new(PrefixSessionCache::new(128))),
            pinned_route: Arc::new(std::sync::Mutex::new(
                crate::client::route_pin::PinnedRouteCache::new(
                    crate::client::route_pin::RoutePinPolicy {
                        spillover,
                        ..crate::client::route_pin::RoutePinPolicy::default()
                    },
                ),
            )),
            throughput: Arc::new(Mutex::new(ThroughputWindow::default())),
            requests_total: Arc::new(AtomicU64::new(0)),
            failovers_total: Arc::new(AtomicU64::new(0)),
            embedder: Arc::new(DeterministicHashEmbedder::new(HASH_EMBEDDING_DIM)),
            knowledge: None,
            rag_route_top_peers: 3,
            rag_rerank_top_k: 5,
            rag_max_context_tokens: 1500,
            answerer: None,
            rlm_script: DEFAULT_SCRIPT.to_string(),
            default_max_iterations: 3,
            default_max_sub_queries: 16,
            default_context_threshold_chars: 16_000,
            default_rlm_max_concurrency: None,
            exact_cache: Arc::new(Mutex::new(ExactResponseCache::new(256))),
            semantic_cache: Arc::new(Mutex::new(SemanticResponseCache::new(256))),
            semantic_cache_threshold: None,
            singleflight: Arc::new(SingleflightCoalescer::new()),
            scheduler: Arc::new(ContributorPriorityScheduler::new(4, true)),
            cache_hits_exact: Arc::new(AtomicU64::new(0)),
            cache_hits_semantic: Arc::new(AtomicU64::new(0)),
            cache_hits_none: Arc::new(AtomicU64::new(0)),
            early_exits_total: Arc::new(AtomicU64::new(0)),
            last_early_exit_layer: Arc::new(std::sync::Mutex::new(None)),
            last_active_adapter: Arc::new(std::sync::Mutex::new(None)),
            last_rag_route_peers: Arc::new(std::sync::Mutex::new(Vec::new())),
            last_cache_hit: Arc::new(std::sync::Mutex::new(CacheHitKind::None)),
            last_queue_tier: Arc::new(std::sync::Mutex::new(QueueTier::Consumer)),
            stage_telemetry_totals: Arc::new(std::sync::Mutex::new(
                std::collections::HashMap::new(),
            )),
            last_cross_host_hops: Arc::new(AtomicU64::new(0)),
            queue_requests_contributor: Arc::new(AtomicU64::new(0)),
            queue_requests_consumer: Arc::new(AtomicU64::new(0)),
            next_draft_id: Arc::new(AtomicU64::new(1)),
            a2a_tasks: Arc::new(A2aTaskStore::new()),
            data_dir: resolve_data_dir(None),
            trusted_providers: vec!["huggingface".to_string()],
            air_gapped: false,
            rag_private: false,
            http_listen_addr: "127.0.0.1:8787".to_string(),
            http_tls_enabled: false,
            allow_remote_credential_reveal: false,
            require_auth_agent_card: false,
            a2a_grpc_url: None,
            a2a_compat_v03: false,
            a2a_webhooks: false,
            webhook_guard: Arc::new(a2a_webhook::WebhookGuard::new(
                false,
                false,
                Arc::new(a2a_webhook::TokioDnsResolver),
                Arc::new(a2a_webhook::SystemClock),
            )),
            inference_receipts: false,
            eu_ai_act_provenance: false,
            hf_revision: None,
            weight_manifest_hash: None,
        }
    }

    /// Configure strict `--air-gapped` mode on the HTTP gateway state.
    pub fn with_air_gapped(mut self, air_gapped: bool) -> Self {
        self.air_gapped = air_gapped;
        if air_gapped {
            self.trusted_providers =
                crate::cli::config::sanitize_air_gapped_providers(&self.trusted_providers);
        }
        self.webhook_guard = Arc::new(a2a_webhook::WebhookGuard::new(
            self.a2a_webhooks,
            self.air_gapped,
            Arc::new(a2a_webhook::TokioDnsResolver),
            Arc::new(a2a_webhook::SystemClock),
        ));
        self
    }

    /// Configure whether the gateway's local RAG corpus is private (`--rag-private`),
    /// preventing uploaded documents from being forwarded to remote silos.
    pub fn with_rag_private(mut self, rag_private: bool) -> Self {
        self.rag_private = rag_private;
        self
    }

    /// Configure persistent data directory, trusted model providers, and advertised HTTP address for onboarding endpoints.
    pub fn with_onboarding_options(
        mut self,
        data_dir: std::path::PathBuf,
        trusted_providers: Vec<String>,
        http_listen_addr: String,
    ) -> Self {
        self.data_dir = data_dir;
        self.trusted_providers = if self.air_gapped {
            crate::cli::config::sanitize_air_gapped_providers(&trusted_providers)
        } else {
            trusted_providers
        };
        if !http_listen_addr.trim().is_empty() {
            self.http_listen_addr = http_listen_addr;
        }
        self
    }

    /// Configure gateway HTTP transport security policy (`http_tls_enabled` and cleartext remote reveal override).
    pub fn with_http_security(
        mut self,
        http_tls_enabled: bool,
        allow_remote_credential_reveal: bool,
    ) -> Self {
        self.http_tls_enabled = http_tls_enabled;
        self.allow_remote_credential_reveal = allow_remote_credential_reveal;
        self
    }

    /// Require Bearer auth + rate limiting on `GET /.well-known/agent-card.json` and `/.well-known/agent.json`.
    pub fn with_require_auth_agent_card(mut self, require: bool) -> Self {
        self.require_auth_agent_card = require;
        self
    }

    /// Configure optional gRPC endpoint URL advertised in A2A `AgentCard.supportedInterfaces[]`.
    pub fn with_a2a_grpc_url(mut self, url: Option<String>) -> Self {
        self.a2a_grpc_url = url.map(|u| u.trim().to_string()).filter(|u| !u.is_empty());
        self
    }

    /// Allow absent or `0.3` `A2A-Version` on A2A v1.0 routes (backward-compatibility mode).
    pub fn with_a2a_compat_v03(mut self, compat: bool) -> Self {
        self.a2a_compat_v03 = compat;
        self
    }

    /// Enable opt-in outbound A2A push-notification webhooks (hard-blocked under `--air-gapped`).
    pub fn with_a2a_webhooks(mut self, enabled: bool) -> Self {
        self.a2a_webhooks = enabled;
        self.webhook_guard = Arc::new(a2a_webhook::WebhookGuard::new(
            self.a2a_webhooks,
            self.air_gapped,
            Arc::new(a2a_webhook::TokioDnsResolver),
            Arc::new(a2a_webhook::SystemClock),
        ));
        self
    }

    /// Enable opt-in `InferenceReceipt` (`H-03`) attachment and optional EU AI Act Art. 50 provenance.
    pub fn with_inference_receipts(mut self, enabled: bool, eu_ai_act_provenance: bool) -> Self {
        self.inference_receipts = enabled;
        self.eu_ai_act_provenance = eu_ai_act_provenance;
        self
    }

    /// Attach pinned model revision and weight manifest hash metadata for `InferenceReceipt` generation.
    pub fn with_model_provenance(
        mut self,
        hf_revision: Option<String>,
        weight_manifest_hash: Option<String>,
    ) -> Self {
        self.hf_revision = hf_revision;
        self.weight_manifest_hash = weight_manifest_hash;
        self
    }

    /// Configure trusted reverse-proxy CIDR ranges allowed to supply `X-Forwarded-For` / `X-Real-IP`.
    pub fn with_trusted_proxies(mut self, proxies: Vec<IpCidr>) -> Self {
        self.trusted_proxies = proxies;
        self
    }

    /// Configure explicit CORS origin allowlist (`Vec::new()` denies cross-origin browser access).
    pub fn with_cors_allow_origins(mut self, origins: Vec<ParsedOrigin>) -> Self {
        self.cors_allow_origins = origins;
        self
    }

    /// Attach cluster admission secret and one-time UI reveal status.
    pub fn with_credentials_context(
        self,
        cluster_secret: Option<String>,
        pending_ui_reveal: bool,
    ) -> Self {
        if let Ok(mut guard) = self.cluster_secret.write() {
            *guard = cluster_secret.map(Zeroizing::new);
        }
        self.pending_ui_reveal
            .store(pending_ui_reveal, Ordering::SeqCst);
        self
    }

    pub(super) fn current_api_key(&self) -> Option<Zeroizing<String>> {
        self.api_key
            .read()
            .ok()
            .and_then(|g| g.clone())
            .filter(|s| !s.trim().is_empty())
    }

    pub(super) fn has_api_key(&self) -> bool {
        self.current_api_key().is_some()
    }

    pub(super) fn set_api_key(&self, new_token: String) {
        if let Ok(mut guard) = self.api_key.write() {
            *guard = Some(Zeroizing::new(new_token));
        }
    }

    pub(super) fn current_cluster_secret(&self) -> Option<Zeroizing<String>> {
        self.cluster_secret
            .read()
            .ok()
            .and_then(|g| g.clone())
            .filter(|s| !s.trim().is_empty())
    }

    pub(super) fn has_cluster_secret(&self) -> bool {
        self.current_cluster_secret().is_some() || self.net.has_admission_control()
    }

    pub(super) fn join_host(&self) -> Option<String> {
        let addr = self.net.local_addr().ok()?;
        let host = if addr.ip().is_unspecified() {
            detect_primary_lan_ip().to_string()
        } else {
            addr.ip().to_string()
        };
        Some(format!("{host}:{}", addr.port()))
    }

    pub(super) fn build_join_uri(&self) -> Option<String> {
        let secret = self.current_cluster_secret()?;
        let addr = self.net.local_addr().ok()?;
        let host = if addr.ip().is_unspecified() {
            detect_primary_lan_ip().to_string()
        } else {
            addr.ip().to_string()
        };
        Some(
            SwarmJoinUri {
                peer_id: self.local_peer_id.clone(),
                host,
                port: addr.port(),
                token: secret.to_string(),
                exp: None,
                sig: None,
            }
            .format_swarm_uri(),
        )
    }

    /// Share an external monotonic `DraftId` counter with the owning `Orchestrator`.
    pub(crate) fn with_shared_draft_counter(mut self, counter: Arc<AtomicU64>) -> Self {
        self.next_draft_id = counter;
        self
    }

    /// Attach federated RAG embedding and optional local knowledge store.
    pub fn with_knowledge_engine(
        mut self,
        embedder: Arc<dyn EmbeddingProvider>,
        knowledge: Option<Arc<KnowledgeState>>,
    ) -> Self {
        self.embedder = embedder;
        self.knowledge = knowledge;
        self
    }

    /// Configure `RAGRoute` silo fan-out, gateway reranker cap, and anti-context-rot token budget.
    pub fn with_rag_options(
        mut self,
        route_top_peers: usize,
        rerank_top_k: usize,
        rag_max_context_tokens: usize,
    ) -> Self {
        self.rag_route_top_peers = route_top_peers.max(1);
        self.rag_rerank_top_k = rerank_top_k.max(1);
        self.rag_max_context_tokens = rag_max_context_tokens.max(1);
        self
    }

    /// Attach a local sub-query answerer for Starlark deep-research fallback.
    pub fn with_research_answerer(mut self, answerer: Option<Arc<dyn QueryAnswerer>>) -> Self {
        self.answerer = answerer;
        self
    }

    /// Configure default Starlark recursive planner parameters on this gateway.
    pub fn with_research_defaults(
        mut self,
        rlm_script: String,
        max_iterations: u32,
        max_sub_queries: usize,
        context_threshold_chars: usize,
    ) -> Self {
        self.rlm_script = rlm_script;
        self.default_max_iterations = max_iterations.clamp(1, 5);
        self.default_max_sub_queries = max_sub_queries.max(1);
        self.default_context_threshold_chars = context_threshold_chars;
        self
    }

    /// Configure the explicit Deep Research sub-query concurrency cap (`--rlm-max-concurrency`).
    pub fn with_research_concurrency(mut self, max_concurrency: Option<usize>) -> Self {
        self.default_rlm_max_concurrency = max_concurrency.map(|n| n.max(1));
        self
    }

    /// Configure three-tier response caching (`--response-cache-entries` and `--semantic-cache-threshold`).
    pub fn with_response_caching(
        mut self,
        exact_entries: usize,
        semantic_threshold: Option<f32>,
    ) -> Self {
        self.exact_cache = Arc::new(Mutex::new(ExactResponseCache::new(exact_entries)));
        self.semantic_cache = Arc::new(Mutex::new(SemanticResponseCache::new(exact_entries)));
        self.semantic_cache_threshold = semantic_threshold;
        self
    }

    /// Configure the tit-for-tat contributor priority scheduler (`--max-concurrent-generations`, `--contributor-priority`).
    pub fn with_scheduler(
        mut self,
        max_concurrent_generations: usize,
        contributor_priority_enabled: bool,
    ) -> Self {
        self.scheduler = Arc::new(ContributorPriorityScheduler::new(
            max_concurrent_generations,
            contributor_priority_enabled,
        ));
        self
    }

    pub(super) fn record_cache_hit(&self, kind: CacheHitKind) {
        match kind {
            CacheHitKind::Exact => {
                self.cache_hits_exact.fetch_add(1, Ordering::Relaxed);
            }
            CacheHitKind::Semantic => {
                self.cache_hits_semantic.fetch_add(1, Ordering::Relaxed);
            }
            CacheHitKind::None => {
                self.cache_hits_none.fetch_add(1, Ordering::Relaxed);
            }
        }
        if let Ok(mut slot) = self.last_cache_hit.lock() {
            *slot = kind;
        }
    }

    pub(super) fn record_queue_tier(&self, tier: QueueTier) {
        match tier {
            QueueTier::Contributor => {
                self.queue_requests_contributor
                    .fetch_add(1, Ordering::Relaxed);
            }
            QueueTier::Consumer => {
                self.queue_requests_consumer.fetch_add(1, Ordering::Relaxed);
            }
        }
        if let Ok(mut slot) = self.last_queue_tier.lock() {
            *slot = tier;
        }
    }

    pub(super) fn record_generation_telemetry(&self, completion: &cache::CachedCompletion) {
        self.last_cross_host_hops
            .store(completion.cross_host_hops as u64, Ordering::Relaxed);
        if let Ok(mut totals) = self.stage_telemetry_totals.lock() {
            let mut prev_outbound: Option<String> = None;
            for stage in &completion.stages {
                let entry = totals
                    .entry((stage.peer_id.clone(), stage.layer_range.clone()))
                    .or_default();
                entry.compute_secs += (stage.compute_ms / 1000.0).max(0.0);
                entry.net_secs += (stage.network_rtt_ms / 1000.0).max(0.0);
                entry.offload_h2d_ms = stage.offload_h2d_ms;
                entry.ram_offloaded_layers = stage.ram_offloaded_layers;
                if stage.wire_dtype.is_some() {
                    entry.outbound_wire_dtype = stage.wire_dtype.clone();
                }
                if prev_outbound.is_some() {
                    entry.inbound_wire_dtype = prev_outbound.clone();
                }
                prev_outbound = stage.wire_dtype.clone();
            }
        }
    }

    pub(super) fn record_early_exit(&self, count: u32, layer: Option<u16>) {
        if count > 0 {
            self.early_exits_total
                .fetch_add(u64::from(count), Ordering::Relaxed);
        }
        if let Some(layer_idx) = layer {
            if let Ok(mut slot) = self.last_early_exit_layer.lock() {
                *slot = Some(layer_idx);
            }
        }
    }

    pub(super) fn record_active_adapter(&self, adapter: Option<&str>) {
        if let Ok(mut slot) = self.last_active_adapter.lock() {
            *slot = adapter.map(str::to_string);
        }
    }

    pub(super) fn record_rag_route_peers(&self, peers: &[String]) {
        if let Ok(mut slot) = self.last_rag_route_peers.lock() {
            *slot = peers.to_vec();
        }
    }

    /// Construct a [`SwarmClient`] sharing this HTTP gateway's monotonic `DraftId` counter.
    pub fn client(&self) -> SwarmClient {
        SwarmClient::new(
            self.net.clone(),
            self.client_cfg.clone(),
            self.local_handler.clone(),
        )
        .with_shared_draft_counter(self.next_draft_id.clone())
        .with_shared_pinned_route(self.pinned_route.clone())
    }

    pub(super) fn client_for_generation_with_options(
        &self,
        repetition_penalty: f32,
        stop_ids: &[u32],
        adapter_id: Option<&str>,
        grammar: Option<GrammarConstraint>,
        prompt_token_len: u32,
    ) -> SwarmClient {
        let mut cfg = self.client_cfg.clone();
        cfg.repetition_penalty = repetition_penalty;
        cfg.stop_tokens = stop_ids.to_vec();
        cfg.adapter_id = adapter_id.map(str::to_string);
        cfg.grammar = grammar;
        cfg.prompt_token_len = prompt_token_len;
        SwarmClient::new(self.net.clone(), cfg, self.local_handler.clone())
            .with_shared_draft_counter(self.next_draft_id.clone())
            .with_shared_pinned_route(self.pinned_route.clone())
    }

    pub(super) async fn update_tokens_per_second(&self, verified_tokens_total: u64) -> f64 {
        let mut window = self.throughput.lock().await;
        let now = Instant::now();
        let should_push = match window.samples.back() {
            None => true,
            Some(&(last_at, last_total)) => {
                verified_tokens_total != last_total
                    || now.duration_since(last_at) >= THROUGHPUT_DEDUP_INTERVAL
            }
        };
        if should_push {
            window.samples.push_back((now, verified_tokens_total));
        }
        while window.samples.len() > 2 {
            let oldest_at = window.samples.front().map(|s| s.0).unwrap_or(now);
            if now.duration_since(oldest_at) > THROUGHPUT_WINDOW {
                window.samples.pop_front();
            } else {
                break;
            }
        }
        if let (Some(&(first_at, first_total)), Some(&(last_at, last_total))) =
            (window.samples.front(), window.samples.back())
        {
            let dt = last_at.duration_since(first_at).as_secs_f64();
            if dt > f64::EPSILON {
                let delta = last_total.saturating_sub(first_total);
                window.tok_per_sec = delta as f64 / dt;
            }
        }
        window.tok_per_sec
    }
}

fn build_http_router(state: HttpApiState) -> Router {
    let rag_upload_routes = Router::new()
        .route(
            "/v1/rag/documents",
            post(rag_documents::post_rag_document).get(rag_documents::get_rag_documents),
        )
        .layer(axum::extract::DefaultBodyLimit::max(
            RAG_UPLOAD_BODY_LIMIT_BYTES,
        ));

    let standard_routes = Router::new()
        .route("/", get(root))
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .route("/dashboard", get(dashboard))
        .route("/assets/{*path}", get(web_assets::serve_asset))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(dashboard_metrics::models))
        .route("/v1/swarm/status", get(dashboard_metrics::status))
        .route("/v1/swarm/recommend", get(recommend::get_swarm_recommend))
        .route("/v1/swarm/profile", post(recommend::post_swarm_profile))
        .route(
            "/v1/swarm/credentials/reveal",
            post(credentials::post_credentials_reveal),
        )
        .route(
            "/v1/swarm/credentials/ack",
            post(credentials::post_credentials_ack),
        )
        .route(
            "/v1/swarm/token/rotate",
            post(credentials::post_token_rotate),
        )
        .route(
            "/v1/swarm/peers/{peer_id}/revoke",
            post(credentials::post_revoke_peer),
        )
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/rag/query", post(rag_query))
        .route(
            "/v1/rag/documents/{id}",
            axum::routing::delete(rag_documents::delete_rag_document),
        )
        .route("/v1/research/deep", post(deep_research_endpoint))
        .route(
            "/.well-known/agent-card.json",
            get(a2a_card::get_agent_card_v1),
        )
        .route(
            "/.well-known/agent.json",
            get(a2a_card::get_agent_card_legacy),
        )
        .route("/v1/a2a/tasks", post(a2a::create_a2a_task))
        .route("/v1/a2a/tasks/{id}", get(a2a::get_a2a_task))
        .route("/a2a/v1/message:send", post(a2a_v1::send_message_v1))
        .route(
            "/a2a/v1/message:stream",
            post(a2a_v1::send_streaming_message_v1),
        )
        .route("/a2a/v1/tasks", get(a2a_v1::list_tasks_v1))
        .route("/a2a/v1/tasks/{id}", get(a2a_v1::get_task_v1))
        .route("/a2a/v1/rpc", post(a2a_v1::rpc_v1))
        .layer(axum::extract::DefaultBodyLimit::max(
            DEFAULT_HTTP_BODY_LIMIT_BYTES,
        ));

    standard_routes
        .merge(rag_upload_routes)
        .with_state(state.clone())
        .layer(axum::middleware::from_fn_with_state(
            state,
            cors::cors_middleware,
        ))
}

async fn serve_http_listener(
    mut state: HttpApiState,
    listener: tokio::net::TcpListener,
    tls: Option<HttpTlsConfig>,
    mut shutdown: watch::Receiver<bool>,
) {
    let listen_addr = listener.local_addr().ok();
    if tls.is_some() {
        state.http_tls_enabled = true;
    }
    let app = build_http_router(state).into_make_service_with_connect_info::<SocketAddr>();

    if let Some(tls_cfg) = tls {
        let tls_listener = match tls::TlsTcpListener::new(listener, tls_cfg) {
            Ok(l) => l.tap_io(|_| {}),
            Err(e) => {
                warn!(?listen_addr, error = %e, "HTTPS API listener setup failed");
                return;
            }
        };
        info!(
            ?listen_addr,
            "HTTPS API listening (rustls + TCP_NODELAY enabled)"
        );
        let server = axum::serve(tls_listener, app).with_graceful_shutdown(async move {
            let _ = shutdown.changed().await;
        });
        if let Err(e) = server.await {
            warn!(error = %e, "HTTPS API server stopped with an error");
        }
    } else {
        let tcp_listener = listener.tap_io(|stream: &mut tokio::net::TcpStream| {
            let _ = stream.set_nodelay(true);
        });
        info!(?listen_addr, "HTTP API listening (TCP_NODELAY enabled)");
        let server = axum::serve(tcp_listener, app).with_graceful_shutdown(async move {
            let _ = shutdown.changed().await;
        });
        if let Err(e) = server.await {
            warn!(error = %e, "HTTP API server stopped with an error");
        }
    }
}

/// Bind `listen_addr` and spawn the gateway HTTP/HTTPS API task until `shutdown` fires.
pub fn spawn_http_api_with_tls(
    state: HttpApiState,
    listen_addr: SocketAddr,
    tls: Option<HttpTlsConfig>,
    shutdown: watch::Receiver<bool>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let listener = match tokio::net::TcpListener::bind(listen_addr).await {
            Ok(listener) => listener,
            Err(e) => {
                warn!(%listen_addr, error = %e, "HTTP API bind failed");
                return;
            }
        };
        serve_http_listener(state, listener, tls, shutdown).await;
    })
}

/// Bind `listen_addr` and spawn the gateway HTTP API task until `shutdown` fires.
pub fn spawn_http_api(
    state: HttpApiState,
    listen_addr: SocketAddr,
    shutdown: watch::Receiver<bool>,
) -> JoinHandle<()> {
    spawn_http_api_with_tls(state, listen_addr, None, shutdown)
}

/// Spawn the gateway HTTP API task using an already-bound [`tokio::net::TcpListener`].
pub fn spawn_http_api_with_listener(
    state: HttpApiState,
    listener: tokio::net::TcpListener,
    shutdown: watch::Receiver<bool>,
) -> JoinHandle<()> {
    tokio::spawn(serve_http_listener(state, listener, None, shutdown))
}

pub(super) fn available_model_ids(state: &HttpApiState) -> Vec<String> {
    let mut ids = state.model_ids.clone();
    let mut extra = std::collections::BTreeSet::new();
    for peer in state.net.registry().registered() {
        for model in peer.advertised_models {
            if !model.is_empty() && !ids.contains(&model) {
                extra.insert(model);
            }
        }
    }
    ids.extend(extra);
    ids
}

pub(super) fn available_adapter_ids(state: &HttpApiState) -> Vec<String> {
    let mut adapters = std::collections::BTreeSet::new();
    if let Some(local) = state.net.local_record() {
        for desc in local.capability.advertised_adapters {
            if !desc.adapter_id.is_empty() {
                adapters.insert(desc.adapter_id);
            }
        }
    }
    for peer in state.net.registry().registered() {
        for desc in peer.advertised_adapters {
            if !desc.adapter_id.is_empty() {
                adapters.insert(desc.adapter_id);
            }
        }
    }
    adapters.into_iter().collect()
}

pub(super) fn infer_total_layers(peers: &[PeerCapability]) -> Result<Option<u16>> {
    let mut inferred = None;
    for peer in peers {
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
    Ok(inferred)
}

fn fallback_monotonic_seed() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1);
    nanos
        ^ COUNTER
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

pub(super) fn random_hex_128() -> String {
    let mut bytes = [0u8; 16];
    if getrandom::getrandom(&mut bytes).is_err() {
        let hi = fallback_monotonic_seed();
        let lo = fallback_monotonic_seed().wrapping_mul(0xBF58_476D_1CE4_E5B9);
        bytes[..8].copy_from_slice(&hi.to_le_bytes());
        bytes[8..].copy_from_slice(&lo.to_le_bytes());
    }
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(32);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub(super) fn completion_id() -> String {
    format!("chatcmpl-{}", random_hex_128())
}

pub(super) fn session_seed() -> u64 {
    let mut bytes = [0u8; 8];
    if getrandom::getrandom(&mut bytes).is_ok() {
        u64::from_le_bytes(bytes)
    } else {
        fallback_monotonic_seed()
    }
}

pub(super) fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
