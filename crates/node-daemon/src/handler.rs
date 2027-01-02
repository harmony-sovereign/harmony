//! Serves forward / verify / evict RPCs by driving the local `InferenceEngine`,
//! and federated-RAG queries from the local knowledge index.
//!
//! This is the only place the control plane (transport) and the compute plane
//! (engine, KV cache) meet; they never import each other. It owns the
//! invariant that makes rollback safe: a `ForwardRequest` must start exactly
//! where the session's KV cache ends.

use crate::disco_settlement::DraftReplyDeduplicator;
use crate::lora_sync::AdapterStore;
use crate::rag::KnowledgeState;
use crate::rebalance_handler::SplitHandoffBook;
use async_trait::async_trait;
use compute_plane::KvCacheManager;
use control_plane::{ControlPlaneNetwork, RequestHandler};
use knowledge_plane::{decompress_payload_zstd, EmbeddingProvider};
use latency_engine::ActivationQuantizer;
use protocol::{
    CancelSessionRequest, DataType, DraftId, EvictCacheRequest, ExportKvSnapshotRequest,
    ExportKvSnapshotResponse, ForwardRequest, ForwardResponse, GrammarConstraint,
    ImportKvSnapshotRequest, InferenceEngine, KvMemoryStats, LayerRange, Message, PeerId,
    PipelineHop, ProtocolError, QueryAnswerer, RagDocDeleteRequest, RagDocDeleteResponse,
    RagDocListRequest, RagDocListResponse, RagIngestRequest, RagIngestResponse, RagQueryRequest,
    RagQueryResponse, RpcErrorCode, SequenceOffset, SessionId, SubQueryRequest, SubQueryResponse,
    TensorPayload, VerifyBatchRequest, VerifyBatchResponse, WireDType, WireQuantMode,
    DEFAULT_WIRE_QUANT,
};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock, Weak};
use std::time::{Duration, Instant};
use tokio::sync::Mutex;
use tracing::debug;

/// Max tokens a session's KV cache may hold on this node.
pub const KV_CAPACITY_TOKENS: u32 = 8192;

/// Longest chain of downstream stages a forward may name.
pub const MAX_CHAIN_HOPS: usize = 16;
/// Most draft tokens one fused verification may carry.
pub const MAX_VERIFY_TOKENS: usize = 64;
/// Bounds on untrusted sub-query inputs.
pub const MAX_SUBQUERY_PROMPT_BYTES: usize = 8 * 1024;
pub const MAX_SUBQUERY_CONTEXT_BYTES: usize = 256 * 1024;
pub const MAX_SUBQUERY_TOKENS: u32 = 1024;

pub type SharedEngine = Arc<Mutex<Box<dyn InferenceEngine>>>;

/// Counters exposed for load reporting and tests.
#[derive(Debug, Default)]
pub struct HandlerStats {
    pub forwards: AtomicU64,
    pub verifies: AtomicU64,
    pub evicts: AtomicU64,
    pub tokens_processed: AtomicU64,
    pub rag_queries: AtomicU64,
    /// Forwards this node relayed straight to the next stage.
    pub chained_forwards: AtomicU64,
    pub subqueries: AtomicU64,
    /// Live in-flight forward + DISCO draft RPCs currently executing on this worker.
    pub in_flight_forwards: AtomicU32,
}

/// RAII guard incrementing an [`AtomicU32`] in-flight counter on entry and decrementing on drop.
pub(crate) struct InFlightGuard<'a>(&'a AtomicU32);

impl<'a> InFlightGuard<'a> {
    pub(crate) fn new(counter: &'a AtomicU32) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self(counter)
    }
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

struct ForwardCancelGuard {
    session_id: SessionId,
    flag: Arc<AtomicBool>,
    armed: bool,
}

impl ForwardCancelGuard {
    fn new(session_id: SessionId, flag: Arc<AtomicBool>) -> Self {
        Self {
            session_id,
            flag,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ForwardCancelGuard {
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(true, Ordering::Release);
            debug!(session = ?self.session_id, "forward dropped before completion; marked session as cancelled");
        }
    }
}

pub(crate) struct State {
    pub(crate) engine: SharedEngine,
    pub(crate) kv: KvCacheManager,
}

pub struct NodeHandler {
    state: Mutex<State>,
    dedup: Mutex<DraftReplyDeduplicator>,
    range: Arc<RwLock<Option<LayerRange>>>,
    quantizer: Arc<ActivationQuantizer>,
    quantize_responses: bool,
    stats: Arc<HandlerStats>,
    knowledge: Option<Arc<KnowledgeState>>,
    embedder: Option<Arc<dyn EmbeddingProvider>>,
    answerer: Option<Arc<dyn QueryAnswerer>>,
    /// Layers in the whole model; a stage whose range ends here is terminal
    /// and may verify drafts in the same call as its forward pass.
    total_layers: AtomicU16,
    /// The engine's first stage embeds `TokenIds` itself and owns real
    /// per-position KV state, so token payloads are offset-checked too.
    token_slice_input: bool,
    /// Prefer `Fp16` over `Int8` on `<= 15 ms` LAN hops for real LLM hidden states.
    prefer_lan_fp16: bool,
    /// Set once the network exists; needed to dial the next stage of a chain.
    net: OnceLock<Weak<ControlPlaneNetwork>>,
    /// Locally hosted and QUIC-cached LoRA / DoRA adapters.
    adapters: Arc<AdapterStore>,
    /// Resolved KV-cache quantization mode for heartbeat telemetry.
    kv_quant_mode: protocol::KvQuantMode,
    /// True when the attached engine natively decodes/encodes wire activation dtypes.
    supports_native_wire_dtypes: AtomicBool,
    /// Default wire activation dtype when `ForwardRequest.wire_dtype` is unset.
    default_wire_dtype: WireDType,
    /// Wire activation quantization policy (`--wire-quant <fp16|int8|auto>`).
    wire_quant_mode: WireQuantMode,
    /// Whether remote QUIC peers may mutate this node's RAG store (`--allow-remote-rag-write`).
    allow_remote_rag_write: bool,
    /// Whether this node's RAG corpus is private (`--rag-private`).
    rag_private: bool,
    /// Explicit peer IDs allowed to access this node's RAG store over QUIC (`--rag-allowed-peers`).
    rag_allowed_peers: HashSet<String>,
    /// Maximum context length (`sequence_offset + seq_len`) enforced on wire activations.
    max_context_len: AtomicU32,
    /// Donor-side record of a live slice split awaiting the joining peer's
    /// registration (`rebalance_handler::handle_split_slice_request`).
    split_handoff: Arc<std::sync::Mutex<SplitHandoffBook>>,
    /// Session-scoped cancellation flags set by timeout drop guards and cancel RPCs.
    cancel_flags: Arc<std::sync::Mutex<HashMap<SessionId, Arc<AtomicBool>>>>,
}

fn normalize_rag_peer_id(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let stripped = trimmed
        .strip_prefix("sha256:")
        .or_else(|| trimmed.strip_prefix("SHA256:"))
        .unwrap_or(trimmed)
        .trim();
    if stripped.len() == 64 && stripped.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(stripped.to_ascii_lowercase())
    } else {
        Some(trimmed.to_string())
    }
}

fn parse_host_ip(raw: &str) -> Option<std::net::IpAddr> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    trimmed
        .parse::<std::net::SocketAddr>()
        .map(|s| s.ip())
        .or_else(|_| trimmed.parse::<std::net::IpAddr>())
        .ok()
        .filter(|ip| !ip.is_unspecified())
}

fn same_host_ip(local: Option<std::net::SocketAddr>, remote_listen: &str) -> bool {
    let Some(local_ip) = local.map(|s| s.ip()).filter(|ip| !ip.is_unspecified()) else {
        return false;
    };
    let Some(remote_ip) = parse_host_ip(remote_listen) else {
        return false;
    };
    local_ip == remote_ip || (local_ip.is_loopback() && remote_ip.is_loopback())
}

impl NodeHandler {
    pub fn new(
        engine: SharedEngine,
        range: Arc<RwLock<Option<LayerRange>>>,
        quantizer: Arc<ActivationQuantizer>,
        quantize_responses: bool,
    ) -> Self {
        let supports_native_wire_dtypes = engine
            .try_lock()
            .map(|guard| guard.supports_native_wire_dtypes())
            .unwrap_or(false);
        Self {
            state: Mutex::new(State {
                engine,
                kv: KvCacheManager::new(),
            }),
            dedup: Mutex::new(DraftReplyDeduplicator::default()),
            range,
            quantizer,
            quantize_responses,
            stats: Arc::new(HandlerStats::default()),
            knowledge: None,
            embedder: None,
            answerer: None,
            total_layers: AtomicU16::new(0),
            token_slice_input: false,
            prefer_lan_fp16: false,
            net: OnceLock::new(),
            adapters: Arc::new(AdapterStore::default()),
            kv_quant_mode: protocol::KvQuantMode::Auto,
            supports_native_wire_dtypes: AtomicBool::new(supports_native_wire_dtypes),
            default_wire_dtype: DEFAULT_WIRE_QUANT.resolve(None, true).to_wire_dtype(),
            wire_quant_mode: DEFAULT_WIRE_QUANT,
            allow_remote_rag_write: false,
            rag_private: false,
            rag_allowed_peers: HashSet::new(),
            max_context_len: AtomicU32::new(protocol::MAX_WIRE_SEQ_LEN),
            split_handoff: Arc::new(std::sync::Mutex::new(SplitHandoffBook::default())),
            cancel_flags: Arc::new(std::sync::Mutex::new(HashMap::new())),
        }
    }

    fn session_cancel_flag(&self, session: SessionId) -> Arc<AtomicBool> {
        let mut flags = self
            .cancel_flags
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(
            flags
                .entry(session)
                .or_insert_with(|| Arc::new(AtomicBool::new(false))),
        )
    }

    fn clear_session_cancel_flag(&self, session: SessionId) {
        let mut flags = self
            .cancel_flags
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        flags.remove(&session);
    }

    #[cfg(test)]
    pub(crate) fn session_cancelled(&self, session: SessionId) -> bool {
        self.cancel_flags
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&session)
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    }

    /// Configure the maximum context length (`sequence_offset + seq_len`, capped at `32_768`)
    /// and resident KV cache byte budget enforced by this handler.
    pub fn with_kv_budget(self, max_context_len: u32, max_kv_cache_bytes: u64) -> Self {
        let clamped_ctx = max_context_len.clamp(1, protocol::MAX_WIRE_SEQ_LEN);
        self.max_context_len.store(clamped_ctx, Ordering::Release);
        if let Ok(mut state) = self.state.try_lock() {
            state.kv.set_limits(clamped_ctx, max_kv_cache_bytes.max(1));
        }
        self
    }

    /// Dynamically update the handler's `max_context_len` (clamped to `1..=MAX_WIRE_SEQ_LEN`).
    pub fn set_max_context_len(&self, max_context_len: u32) {
        let clamped_ctx = max_context_len.clamp(1, protocol::MAX_WIRE_SEQ_LEN);
        self.max_context_len.store(clamped_ctx, Ordering::Release);
        if let Ok(mut state) = self.state.try_lock() {
            let budget = state.kv.max_kv_cache_bytes();
            state.kv.set_limits(clamped_ctx, budget);
        }
    }

    /// Active context-length cap enforced on `ForwardRequest` / `VerifyBatchRequest`.
    pub(crate) fn max_context_len(&self) -> u32 {
        self.max_context_len.load(Ordering::Acquire)
    }

    /// Configure the default wire activation dtype used when `ForwardRequest.wire_dtype` is `None`.
    pub fn with_wire_dtype(mut self, wire_dtype: WireDType) -> Self {
        self.default_wire_dtype = wire_dtype;
        self
    }

    /// Configure the wire activation quantization policy (`fp16`, `int8`, `auto`).
    pub fn with_wire_quant_mode(mut self, mode: WireQuantMode) -> Self {
        self.wire_quant_mode = mode;
        self
    }

    /// Dynamically update whether the attached engine natively decodes/encodes wire dtypes.
    pub fn set_supports_native_wire_dtypes(&self, enabled: bool) {
        self.supports_native_wire_dtypes
            .store(enabled, Ordering::Release);
    }

    /// True when the attached engine natively decodes/encodes wire activation dtypes.
    pub fn supports_native_wire_dtypes(&self) -> bool {
        self.supports_native_wire_dtypes.load(Ordering::Acquire)
    }

    /// Resolve the concrete [`WireDType`] for an outbound forward hop to `target_peer`.
    pub fn resolve_hop_wire_dtype(
        &self,
        target_peer: &str,
        explicit_wire_dtype: Option<WireDType>,
    ) -> WireDType {
        if let Some(explicit @ (WireDType::F32 | WireDType::Bf16 | WireDType::F16)) =
            explicit_wire_dtype
        {
            return explicit;
        }
        if !self.quantize_responses && explicit_wire_dtype.is_none() {
            return WireDType::F32;
        }
        if explicit_wire_dtype.is_none()
            && self.wire_quant_mode == WireQuantMode::Fp16
            && !matches!(
                self.default_wire_dtype,
                WireDType::F16 | WireDType::Int8PerToken
            )
        {
            return self.default_wire_dtype;
        }
        let directive = match explicit_wire_dtype {
            Some(dt) => protocol::WireQuantDirective::ForceDType(dt),
            None => protocol::WireQuantDirective::InheritPeerPolicy,
        };
        let Some(net) = self.network() else {
            let caps = protocol::PeerWireCapabilities::default();
            return protocol::WireCodecNegotiator::resolve_hop(
                directive,
                self.wire_quant_mode,
                &caps,
                0.0,
            );
        };
        let target_cap = net.registry().capability_of(target_peer);
        let local_addr = net.local_addr().ok();
        let wan_rtt = net.effective_wan_rtt_ms(target_peer);
        let is_same_host = wan_rtt <= 0.0
            && (net.transport().is_peer_loopback(target_peer)
                || target_cap
                    .as_ref()
                    .is_some_and(|cap| same_host_ip(local_addr, &cap.listen_addr)));
        let peer_rtt_ms = if wan_rtt > 0.0 {
            Some(wan_rtt)
        } else {
            net.registry().rtt_ms(target_peer)
        };
        let caps = protocol::PeerWireCapabilities::from_capability(
            target_cap.as_ref(),
            peer_rtt_ms,
            is_same_host,
        );
        let negotiated = protocol::WireCodecNegotiator::resolve_hop_detailed(
            directive,
            self.wire_quant_mode,
            &caps,
            0.0,
        );
        if negotiated.fell_back_to_fp16 {
            net.transport().record_aswt_fp16_fallback();
        }
        negotiated.dtype
    }

    /// Set the resolved KV-cache quantization mode advertised in load heartbeats.
    pub fn with_kv_quant_mode(mut self, mode: protocol::KvQuantMode) -> Self {
        self.kv_quant_mode = mode;
        self
    }

    /// Return the resolved KV-cache quantization mode for this handler.
    pub fn kv_quant_mode(&self) -> protocol::KvQuantMode {
        self.kv_quant_mode
    }

    /// Declare the model size so the last stage can verify drafts in-line.
    pub fn with_total_layers(self, total_layers: u16) -> Self {
        self.set_total_layers(total_layers);
        self
    }

    /// Dynamically update the model's total layer count (`0` = unknown).
    pub fn set_total_layers(&self, total_layers: u16) {
        self.total_layers.store(total_layers, Ordering::Release);
    }

    /// Return the configured or dynamically adopted total layer count, if known.
    pub fn total_layers(&self) -> Option<u16> {
        let v = self.total_layers.load(Ordering::Acquire);
        (v > 0).then_some(v)
    }

    /// The engine's first stage consumes `TokenIds` into a real KV cache.
    pub fn with_token_slice_input(mut self) -> Self {
        self.token_slice_input = true;
        self
    }

    /// Use `Fp16` on `<= 15 ms` LAN hops to preserve outlier-heavy real LLM hidden states.
    pub fn with_prefer_lan_fp16(mut self) -> Self {
        self.prefer_lan_fp16 = true;
        self
    }

    /// Serve RLM sub-queries with `answerer`.
    pub fn with_answerer(mut self, answerer: Arc<dyn QueryAnswerer>) -> Self {
        self.answerer = Some(answerer);
        self
    }

    /// Give the handler the network it needs to forward activations directly
    /// to the next pipeline stage. Held weakly: the network owns the handler.
    pub fn attach_network(&self, net: &Arc<ControlPlaneNetwork>) {
        let _ = self.net.set(Arc::downgrade(net));
    }

    fn network(&self) -> Option<Arc<ControlPlaneNetwork>> {
        self.net.get().and_then(Weak::upgrade)
    }

    pub(crate) fn network_arc(&self) -> Option<Arc<ControlPlaneNetwork>> {
        self.network()
    }

    /// Attach the node's byte-bounded [`AdapterStore`] for LoRA/DoRA serving and caching.
    pub fn with_adapter_store(mut self, adapters: Arc<AdapterStore>) -> Self {
        self.adapters = adapters;
        self
    }

    pub(crate) fn adapter_store(&self) -> &Arc<AdapterStore> {
        &self.adapters
    }

    /// Return whether `adapter_id` is currently loaded in the local inference engine.
    pub async fn has_lora_adapter(&self, adapter_id: &str) -> bool {
        let state = self.state.lock().await;
        let engine = state.engine.lock().await;
        engine.has_lora_adapter(adapter_id)
    }

    /// Serve federated-RAG queries from this local index.
    pub fn with_knowledge(mut self, knowledge: Arc<KnowledgeState>) -> Self {
        self.knowledge = Some(knowledge);
        self
    }

    /// Attach the embedding provider used when handling remote [`RagIngestRequest`] RPCs.
    pub fn with_embedder(mut self, embedder: Arc<dyn EmbeddingProvider>) -> Self {
        self.embedder = Some(embedder);
        self
    }

    /// Allow or deny remote QUIC `RagIngestRequest` and `RagDocDeleteRequest` mutations.
    pub fn with_allow_remote_rag_write(mut self, allow: bool) -> Self {
        self.allow_remote_rag_write = allow;
        self
    }

    /// Enable or disable private RAG read isolation (`--rag-private`).
    pub fn with_rag_private(mut self, private: bool) -> Self {
        self.rag_private = private;
        self
    }

    /// Restrict remote QUIC RAG access to the specified peer IDs (`--rag-allowed-peers`).
    pub fn with_rag_allowed_peers<I, S>(mut self, peers: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.rag_allowed_peers = peers
            .into_iter()
            .filter_map(|p| normalize_rag_peer_id(p.as_ref()))
            .collect();
        self
    }

    fn is_rag_peer_allowed(&self, from: &str) -> bool {
        let normalized = normalize_rag_peer_id(from).unwrap_or_else(|| from.to_string());
        if self.rag_private {
            return self.rag_allowed_peers.contains(&normalized);
        }
        self.rag_allowed_peers.is_empty() || self.rag_allowed_peers.contains(&normalized)
    }

    pub fn stats(&self) -> Arc<HandlerStats> {
        self.stats.clone()
    }

    pub(crate) fn state(&self) -> &Mutex<State> {
        &self.state
    }

    pub(crate) fn dedup(&self) -> &Mutex<DraftReplyDeduplicator> {
        &self.dedup
    }

    pub(crate) fn assigned_range(&self) -> Option<LayerRange> {
        self.range.read().ok().and_then(|r| *r)
    }

    pub(crate) fn range_slot(&self) -> &Arc<RwLock<Option<LayerRange>>> {
        &self.range
    }

    /// Donor-side pending live-split handoff book (see `rebalance_handler`).
    pub(crate) fn split_handoff(&self) -> &Arc<std::sync::Mutex<SplitHandoffBook>> {
        &self.split_handoff
    }

    /// Sessions with KV state on this node.
    pub async fn active_sessions(&self) -> usize {
        self.state.lock().await.kv.session_count()
    }

    /// Live KV cache memory footprint vs `FP16` uncompressed equivalent.
    pub async fn kv_memory_stats(&self) -> KvMemoryStats {
        let state = self.state.lock().await;
        let engine = state.engine.lock().await;
        engine.kv_memory_stats()
    }

    /// Advertised `KVCompass` 1024-bit PrefixKV Bloom filter and block token size.
    pub async fn prefix_kv_bloom(&self) -> (Vec<u64>, u16) {
        let state = self.state.lock().await;
        let engine = state.engine.lock().await;
        engine.prefix_kv_bloom()
    }

    /// Evict sessions whose local KV state has been idle for at least `ttl`.
    /// Returns how many sessions were dropped.
    pub async fn reap_stale_sessions(&self, ttl: Duration) -> u32 {
        let (engine, stale) = {
            let mut state = self.state.lock().await;
            let stale = state.kv.stale_sessions(ttl);
            if stale.is_empty() {
                return 0;
            }
            for session in &stale {
                let _ = state.kv.remove_session(*session);
            }
            (state.engine.clone(), stale)
        };

        let mut engine = engine.lock().await;
        let mut evicted = 0u32;
        for session in stale {
            if engine.evict_kv_cache(session, 0).await.is_ok() {
                evicted += 1;
            }
        }
        self.stats
            .evicts
            .fetch_add(u64::from(evicted), Ordering::Relaxed);
        evicted
    }

    /// Decompress wire activations (`Int8`, `HadamardInt4`, `Fp16`, `Bf16`, `Int8PerToken`) -> `Fp32`
    /// on a blocking thread; `Fp32` and `TokenIds` pass through unchanged.
    async fn to_engine_input(&self, payload: TensorPayload) -> Result<TensorPayload, Box<Message>> {
        if !matches!(
            payload.dtype,
            DataType::Int8 { .. }
                | DataType::HadamardInt4 { .. }
                | DataType::Fp16
                | DataType::Bf16
                | DataType::Int8PerToken
        ) {
            return Ok(payload);
        }
        tokio::task::spawn_blocking(move || ActivationQuantizer::dequantize_payload(&payload))
            .await
            .map_err(|e| {
                tracing::warn!(error = %e, "dequantize task failed");
                Box::new(Message::sanitized_error(
                    RpcErrorCode::Internal,
                    format!("dequantize task: {e}"),
                ))
            })?
            .map_err(|e| {
                tracing::warn!(error = %e, "dequantize payload failed");
                Box::new(Message::sanitized_error(
                    RpcErrorCode::BadRequest,
                    e.to_string(),
                ))
            })
    }

    async fn to_explicit_wire(
        &self,
        payload: TensorPayload,
        terminal: bool,
        wire_dtype: WireDType,
    ) -> Result<TensorPayload, Box<Message>> {
        if terminal || payload.dtype == wire_dtype.to_data_type() {
            return Ok(payload);
        }
        if wire_dtype == WireDType::F32 {
            return self.to_engine_input(payload).await;
        }
        tokio::task::spawn_blocking(move || {
            let seq = payload.sequence_offset;
            let f32_payload = if payload.dtype == DataType::Fp32 {
                payload
            } else {
                ActivationQuantizer::dequantize_payload(&payload)
                    .map_err(|e| ProtocolError::InvalidActivation(e.to_string()))?
            };
            let values = f32_payload.to_f32()?;
            let encoded = match wire_dtype {
                WireDType::F32 => return Ok(f32_payload),
                WireDType::F16 => TensorPayload::from_f16(f32_payload.shape, &values),
                WireDType::Bf16 => TensorPayload::from_bf16(f32_payload.shape, &values)?,
                WireDType::Int8PerToken => {
                    TensorPayload::from_int8_per_token(f32_payload.shape, &values)?
                }
            };
            Ok::<_, ProtocolError>(encoded.with_sequence_offset(seq))
        })
        .await
        .map_err(|e| {
            tracing::warn!(error = %e, "wire encode task failed");
            Box::new(Message::sanitized_error(
                RpcErrorCode::Internal,
                format!("wire encode task: {e}"),
            ))
        })?
        .map_err(|e| {
            tracing::warn!(error = %e, "wire encode failed");
            Box::new(Message::sanitized_error(
                RpcErrorCode::Internal,
                e.to_string(),
            ))
        })
    }

    /// Compress `Fp32` -> `HadamardInt4` (when next hop RTT > 15 ms), `Fp16` (for outlier-bearing
    /// or full-scale LLM LAN hops `<= 15 ms`), or `Int8` on a blocking thread;
    /// terminal logits stay `Fp32` so argmax never flips.
    pub(crate) async fn to_wire(
        &self,
        payload: TensorPayload,
        terminal: bool,
        next_hop_rtt_ms: f64,
    ) -> Result<TensorPayload, Box<Message>> {
        if !self.quantize_responses || terminal || payload.dtype != DataType::Fp32 {
            return Ok(payload);
        }
        let quantizer = self.quantizer.clone();
        let prefer_fp16 = self.prefer_lan_fp16;
        tokio::task::spawn_blocking(move || {
            if prefer_fp16 && next_hop_rtt_ms <= 15.0 {
                quantizer.quantize_payload_fp16(&payload)
            } else {
                quantizer.quantize_adaptive(&payload, next_hop_rtt_ms)
            }
        })
        .await
        .map_err(|e| {
            tracing::warn!(error = %e, "quantize task failed");
            Box::new(Message::sanitized_error(
                RpcErrorCode::Internal,
                format!("quantize task: {e}"),
            ))
        })?
        .map_err(|e| {
            tracing::warn!(error = %e, "quantize payload failed");
            Box::new(Message::sanitized_error(
                RpcErrorCode::Internal,
                e.to_string(),
            ))
        })
    }

    async fn forward(&self, from: &PeerId, req: ForwardRequest) -> Message {
        let _inflight = InFlightGuard::new(&self.stats.in_flight_forwards);
        let ForwardRequest {
            session_id,
            sequence_offset,
            layer_range,
            activations,
            remaining_hops,
            verify_draft_tokens,
            discard_output,
            repetition_penalty,
            penalty_tokens,
            draft_id,
            draft_probs,
            adapter_id,
            early_exit_threshold,
            grammar,
            prompt_token_len,
            wire_dtype,
            terminal_sample,
        } = req;
        let target_peer_for_wire = remaining_hops
            .first()
            .map_or(from.as_str(), |hop| hop.peer_id.as_str());
        let target_wire_dtype = self.resolve_hop_wire_dtype(target_peer_for_wire, wire_dtype);
        let cancel_flag = self.session_cancel_flag(session_id);
        cancel_flag.store(false, Ordering::Release);

        if let Some(id) = draft_id {
            if let Some(cached) = self
                .dedup
                .lock()
                .await
                .get(session_id, id, sequence_offset.0)
            {
                return cached;
            }
        }

        if let Some(tokens) = &verify_draft_tokens {
            if tokens.is_empty() || tokens.len() > MAX_VERIFY_TOKENS {
                return Message::error(
                    RpcErrorCode::BadRequest,
                    format!(
                        "verification needs 1..={MAX_VERIFY_TOKENS} draft tokens, got {}",
                        tokens.len()
                    ),
                );
            }
        }
        let terminal = self.total_layers() == Some(layer_range.end);
        if verify_draft_tokens.is_some() && !terminal && remaining_hops.is_empty() {
            return Message::error(
                RpcErrorCode::BadRequest,
                "verification requested on a non-terminal stage with no stage after it",
            );
        }
        if remaining_hops.len() > MAX_CHAIN_HOPS {
            return Message::error(
                RpcErrorCode::BadRequest,
                format!(
                    "chain of {} hops exceeds {MAX_CHAIN_HOPS}",
                    remaining_hops.len()
                ),
            );
        }
        match self.assigned_range() {
            Some(mine) if mine == layer_range => {}
            mine => {
                return Message::error(
                    RpcErrorCode::LayerMismatch,
                    format!("this node hosts {mine:?}, request targets {layer_range:?}"),
                )
            }
        }

        let max_ctx = self.max_context_len();
        let check_seq_plus_offset =
            activations.dtype != DataType::TokenIds || self.token_slice_input;
        let validated_seq_len =
            match activations.validate_activation(max_ctx, check_seq_plus_offset) {
                Ok(s) => s,
                Err(e) => return protocol_error(e),
            };
        let req_end = if check_seq_plus_offset {
            sequence_offset.0.checked_add(validated_seq_len)
        } else {
            Some(sequence_offset.0)
        };
        if req_end.is_none_or(|end| end > max_ctx) {
            return protocol_error(ProtocolError::InvalidActivation(format!(
                "request sequence_offset {} + seq_len {validated_seq_len} exceeds max_context_len {max_ctx}",
                sequence_offset.0
            )));
        }

        let input = if self.supports_native_wire_dtypes()
            && matches!(
                activations.dtype,
                DataType::Fp32
                    | DataType::Fp16
                    | DataType::Bf16
                    | DataType::Int8PerToken
                    | DataType::TokenIds
            ) {
            activations
        } else {
            match self.to_engine_input(activations).await {
                Ok(p) => p,
                Err(e) => return *e,
            }
        };
        if let Some(ref aid) = adapter_id {
            if let Err(e) = crate::lora_sync::ensure_adapter_loaded(self, aid).await {
                return *e;
            }
        }
        // Whole-model token payloads carry full context and the engine owns
        // its KV state; a sliced engine's token input is a normal positional batch.
        let tracks_kv = input.dtype != DataType::TokenIds || self.token_slice_input;
        let seq_len = input.shape.get(1).copied().unwrap_or(0);

        let mut state = self.state.lock().await;
        if tracks_kv {
            let evicted = match state.kv.get_or_create_with_evictions(session_id, max_ctx) {
                Ok((_, evicted)) => evicted,
                Err(e) => return Message::error(RpcErrorCode::Internal, e.to_string()),
            };
            if !evicted.is_empty() {
                let evicted_count = evicted.len() as u64;
                let mut engine = state.engine.lock().await;
                for victim in evicted {
                    let _ = engine.evict_kv_cache(victim, 0).await;
                }
                self.stats
                    .evicts
                    .fetch_add(evicted_count, Ordering::Relaxed);
            }
            let cached = state.kv.current_offset(session_id).unwrap_or(0);
            if cached != sequence_offset.0 {
                // If a previous speculative round appended unverified draft token(s)
                // that were not yet truncated (e.g. a subsequent round starting at the
                // committed offset < cached), safely roll back the trailing tail.
                if draft_id.is_some()
                    && sequence_offset.0 > 0
                    && sequence_offset.0 < cached
                    && (cached - sequence_offset.0) as usize <= MAX_VERIFY_TOKENS + 1
                {
                    let evict_res = {
                        let mut engine = state.engine.lock().await;
                        engine.evict_kv_cache(session_id, sequence_offset.0).await
                    };
                    if let Err(e) = evict_res {
                        return protocol_error(e);
                    }
                    let _ = state.kv.evict_before(session_id, sequence_offset.0);
                    self.stats.evicts.fetch_add(1, Ordering::Relaxed);
                    debug!(
                        session = ?session_id,
                        from = cached,
                        to = sequence_offset.0,
                        "rolled back trailing unverified KV tokens before speculative forward"
                    );
                } else {
                    return Message::error(
                        RpcErrorCode::OffsetMismatch,
                        format!(
                            "session {session_id:?} cache holds {cached} tokens, request starts at {}",
                            sequence_offset.0
                        ),
                    );
                }
            }
            let _ = state.kv.touch(session_id);
        }

        let started = Instant::now();
        let logits_mode = if terminal && terminal_sample.is_some() && verify_draft_tokens.is_none()
        {
            protocol::LogitsMode::LastTokenOnly
        } else {
            crate::client::session_gc::resolve_handler_logits_mode(
                terminal,
                discard_output,
                verify_draft_tokens.as_deref(),
                seq_len,
            )
        };
        let exec_options = protocol::ForwardExecOptions {
            adapter_id: adapter_id.clone(),
            wire_dtype: self
                .supports_native_wire_dtypes()
                .then_some(target_wire_dtype),
            logits_mode,
        };
        let mut cancel_guard = ForwardCancelGuard::new(session_id, Arc::clone(&cancel_flag));
        let output = {
            let mut engine = state.engine.lock().await;
            engine
                .forward_activations_with_options(input, session_id, exec_options)
                .await
        };
        cancel_guard.disarm();
        let compute_micros = started.elapsed().as_micros() as u64;
        let output = match output {
            Ok(o) => o,
            Err(e) => {
                self.clear_session_cancel_flag(session_id);
                return protocol_error(e);
            }
        };
        if cancel_flag.load(Ordering::Acquire) {
            self.clear_session_cancel_flag(session_id);
            return Message::error(
                RpcErrorCode::Internal,
                "forward cancelled while awaiting backend execution",
            );
        }
        if tracks_kv {
            if let Err(e) = state.kv.append(session_id, seq_len) {
                return Message::error(RpcErrorCode::Internal, e.to_string());
            }
            let evicted = state.kv.evict_lru_if_needed(Some(session_id));
            if !evicted.is_empty() {
                let evicted_count = evicted.len() as u64;
                let mut engine = state.engine.lock().await;
                for victim in evicted {
                    let _ = engine.evict_kv_cache(victim, 0).await;
                }
                self.stats
                    .evicts
                    .fetch_add(evicted_count, Ordering::Relaxed);
            }
        }

        // Fused verification: the terminal stage checks the drafts against its
        // own logits, which therefore never leave this node.
        let mut terminal_logprobs = Vec::new();
        let verification = match (&verify_draft_tokens, &terminal_sample, terminal) {
            (Some(tokens), _, true) => {
                let verify_input =
                    match crate::early_exit_handler::tail_verify_input(&output, tokens.len()) {
                        Ok(sliced) => sliced,
                        Err(e) => return *e,
                    };
                let verdict = {
                    let engine = state.engine.lock().await;
                    engine
                        .verify_speculative_batch_constrained(
                            tokens.clone(),
                            verify_input,
                            repetition_penalty,
                            penalty_tokens.clone(),
                            grammar.as_ref(),
                            prompt_token_len,
                        )
                        .await
                };
                match verdict {
                    Ok(result) => Some(result),
                    Err(e) => return protocol_error(e),
                }
            }
            (None, Some(sample_params), true) => {
                let sampled = {
                    let engine = state.engine.lock().await;
                    engine
                        .sample_terminal_logits(
                            output.clone(),
                            sample_params,
                            repetition_penalty,
                            penalty_tokens.clone(),
                            grammar.as_ref(),
                            prompt_token_len,
                        )
                        .await
                };
                match sampled {
                    Ok((tok, top_lps)) => {
                        terminal_logprobs = top_lps;
                        Some(protocol::VerificationResult {
                            accepted_count: 0,
                            batch_size: 0,
                            correction_token: Some(tok),
                            output_activations: None,
                        })
                    }
                    Err(ProtocolError::Unsupported(_)) => None,
                    Err(e) => return protocol_error(e),
                }
            }
            _ => None,
        };
        let (local_kv, (ram_offloaded_layers, offload_h2d_ms), local_moe) = {
            let engine = state.engine.lock().await;
            (
                engine.kv_memory_stats(),
                engine.offload_telemetry_snapshot(),
                engine.moe_telemetry_snapshot(),
            )
        };
        drop(state);
        if !terminal {
            let params = crate::early_exit_handler::EarlyExitParams {
                session_id,
                sequence_offset,
                layer_range,
                from: from.as_str(),
                remaining_hops: &remaining_hops,
                verify_draft_tokens: verify_draft_tokens.as_deref(),
                discard_output,
                tracks_kv,
                seq_len,
                compute_micros,
                early_exit_threshold,
                draft_id,
            };
            if let Some(reply) =
                crate::early_exit_handler::maybe_handle_early_exit(self, params, &output).await
            {
                return reply;
            }
        }
        let discard = discard_output && terminal && verification.is_none();

        self.stats.forwards.fetch_add(1, Ordering::Relaxed);
        self.stats
            .tokens_processed
            .fetch_add(u64::from(seq_len), Ordering::Relaxed);
        let local_peer_id = self
            .network()
            .map(|n| n.local_peer_id().clone())
            .unwrap_or_else(|| "local".to_string());
        if verification.is_some() || discard {
            if verification.is_some() {
                self.stats.verifies.fetch_add(1, Ordering::Relaxed);
            }
            let total_compute_micros = started.elapsed().as_micros() as u64;
            let stage_hop = protocol::StageHopTelemetry {
                peer_id: local_peer_id,
                layer_range,
                compute_micros: total_compute_micros,
                downstream_network_micros: 0,
                outbound_wire_dtype: None,
                outbound_wire_bytes: 0,
                retransmits: 0,
                loss_rate: 0.0,
                effective_mtu: 0,
                offload_h2d_ms,
                ram_offloaded_layers,
            };
            let reply = Message::ForwardResponse(ForwardResponse {
                session_id,
                sequence_offset,
                layer_range,
                activations: TensorPayload::new(vec![1, 0, 0], DataType::Fp32, Vec::new()),
                compute_micros: total_compute_micros,
                verification,
                early_exit: None,
                stage_kv_stored_bytes: local_kv.stored_bytes,
                stage_kv_fp16_bytes: local_kv.fp16_equivalent_bytes,
                stage_telemetry: vec![stage_hop],
                moe_telemetry: local_moe,
                terminal_logprobs,
            });
            if let Some(id) = draft_id {
                self.dedup
                    .lock()
                    .await
                    .insert(session_id, id, sequence_offset.0, reply.clone());
            }
            self.clear_session_cancel_flag(session_id);
            return reply;
        }

        let target_peer = remaining_hops
            .first()
            .map_or(from.as_str(), |hop| hop.peer_id.as_str());
        let next_hop_rtt_ms = self
            .network()
            .map_or(5.0, |n| n.effective_wan_rtt_ms(target_peer));
        let activations = if (!self.quantize_responses && wire_dtype.is_none())
            || (self.supports_native_wire_dtypes()
                && (terminal || output.dtype == target_wire_dtype.to_data_type()))
        {
            output
        } else if let Some(explicit_wd) = wire_dtype {
            match self.to_explicit_wire(output, terminal, explicit_wd).await {
                Ok(a) => a,
                Err(e) => return *e,
            }
        } else if self.wire_quant_mode == WireQuantMode::Int8 {
            match self
                .to_explicit_wire(output, terminal, WireDType::Int8PerToken)
                .await
            {
                Ok(a) => a,
                Err(e) => return *e,
            }
        } else if self.network().is_some() {
            match self
                .to_explicit_wire(output, terminal, target_wire_dtype)
                .await
            {
                Ok(a) => a,
                Err(e) => return *e,
            }
        } else {
            match self.to_wire(output, terminal, next_hop_rtt_ms).await {
                Ok(a) => a,
                Err(e) => return *e,
            }
        };
        let outbound_wire_bytes = activations.wire_bytes() as u64;
        let outbound_wire_dtype = match activations.dtype {
            DataType::Fp32 => Some(WireDType::F32),
            DataType::Fp16 => Some(WireDType::F16),
            DataType::Bf16 => Some(WireDType::Bf16),
            DataType::Int8 { .. } | DataType::Int8PerToken => Some(WireDType::Int8PerToken),
            _ => None,
        };
        let link_stat = self
            .network()
            .and_then(|n| n.transport().peer_link_stat(target_peer));
        let (hop_retransmits, hop_loss_rate, hop_effective_mtu) = link_stat
            .map_or((0, 0.0, 0), |s| {
                (s.lost_packets, s.loss_rate, s.current_mtu)
            });
        if remaining_hops.is_empty() {
            let stage_hop = protocol::StageHopTelemetry {
                peer_id: local_peer_id,
                layer_range,
                compute_micros,
                downstream_network_micros: 0,
                outbound_wire_dtype,
                outbound_wire_bytes,
                retransmits: hop_retransmits,
                loss_rate: hop_loss_rate,
                effective_mtu: hop_effective_mtu,
                offload_h2d_ms,
                ram_offloaded_layers,
            };
            let reply = Message::ForwardResponse(ForwardResponse {
                session_id,
                sequence_offset,
                layer_range,
                activations,
                compute_micros,
                verification: None,
                early_exit: None,
                stage_kv_stored_bytes: local_kv.stored_bytes,
                stage_kv_fp16_bytes: local_kv.fp16_equivalent_bytes,
                stage_telemetry: vec![stage_hop],
                moe_telemetry: local_moe,
                terminal_logprobs: Vec::new(),
            });
            if let Some(id) = draft_id {
                self.dedup
                    .lock()
                    .await
                    .insert(session_id, id, sequence_offset.0, reply.clone());
            }
            self.clear_session_cancel_flag(session_id);
            return reply;
        }
        self.stats.chained_forwards.fetch_add(1, Ordering::Relaxed);
        let downstream_started = Instant::now();
        let mut reply = self
            .forward_downstream(
                session_id,
                sequence_offset,
                layer_range,
                activations,
                remaining_hops,
                verify_draft_tokens,
                discard_output,
                repetition_penalty,
                penalty_tokens,
                draft_id,
                draft_probs,
                adapter_id,
                early_exit_threshold,
                grammar,
                prompt_token_len,
                wire_dtype,
                terminal_sample,
            )
            .await;
        let downstream_elapsed_micros = downstream_started.elapsed().as_micros() as u64;
        if let Message::ForwardResponse(ref mut resp) = reply {
            resp.stage_kv_stored_bytes = resp
                .stage_kv_stored_bytes
                .saturating_add(local_kv.stored_bytes);
            resp.stage_kv_fp16_bytes = resp
                .stage_kv_fp16_bytes
                .saturating_add(local_kv.fp16_equivalent_bytes);
            let downstream_reported_micros: u64 = resp
                .stage_telemetry
                .iter()
                .map(|s| s.compute_micros.saturating_add(s.downstream_network_micros))
                .sum();
            let downstream_network_micros =
                downstream_elapsed_micros.saturating_sub(downstream_reported_micros);
            let mut merged = Vec::with_capacity(resp.stage_telemetry.len() + 1);
            merged.push(protocol::StageHopTelemetry {
                peer_id: local_peer_id,
                layer_range,
                compute_micros,
                downstream_network_micros,
                outbound_wire_dtype,
                outbound_wire_bytes,
                retransmits: hop_retransmits,
                loss_rate: hop_loss_rate,
                effective_mtu: hop_effective_mtu,
                offload_h2d_ms,
                ram_offloaded_layers,
            });
            merged.append(&mut resp.stage_telemetry);
            resp.stage_telemetry = merged;
            resp.compute_micros = resp.compute_micros.saturating_add(compute_micros);
            if let Some(local) = local_moe {
                match resp.moe_telemetry {
                    Some(ref mut downstream) => {
                        let mut combined = local;
                        combined.merge_stage(downstream);
                        *downstream = combined;
                    }
                    None => resp.moe_telemetry = Some(local),
                }
            }
        }
        if let (Some(id), Message::ForwardResponse(_)) = (draft_id, &reply) {
            self.dedup
                .lock()
                .await
                .insert(session_id, id, sequence_offset.0, reply.clone());
        } else if tracks_kv && !matches!(reply, Message::ForwardResponse(_)) {
            let mut state = self.state.lock().await;
            let _ = {
                let mut engine = state.engine.lock().await;
                engine.evict_kv_cache(session_id, sequence_offset.0).await
            };
            if sequence_offset.0 == 0 {
                let _ = state.kv.remove_session(session_id);
            } else {
                let _ = state.kv.evict_before(session_id, sequence_offset.0);
            }
        }
        self.clear_session_cancel_flag(session_id);
        reply
    }

    /// Relay this stage's output to the next stage and return the terminal
    /// stage's response. The state lock is not held here, so other sessions
    /// keep flowing while the downstream hops run.
    ///
    /// The hop list comes from the caller, so it is only a hint: the next
    /// stage must be contiguous with ours, must not be this node, and is
    /// dialed only if it is already connected or registered here, always with
    /// its identity pinned.
    #[allow(clippy::too_many_arguments)]
    async fn forward_downstream(
        &self,
        session_id: SessionId,
        sequence_offset: SequenceOffset,
        mine: LayerRange,
        activations: TensorPayload,
        hops: Vec<PipelineHop>,
        verify_draft_tokens: Option<Vec<u32>>,
        discard_output: bool,
        repetition_penalty: f32,
        penalty_tokens: Vec<u32>,
        draft_id: Option<DraftId>,
        draft_probs: Vec<f32>,
        adapter_id: Option<String>,
        early_exit_threshold: f32,
        grammar: Option<GrammarConstraint>,
        prompt_token_len: u32,
        wire_dtype: Option<WireDType>,
        terminal_sample: Option<protocol::TerminalSampleParams>,
    ) -> Message {
        crate::stage_chain::StageChainTransport::forward_next_hop(
            self.network().as_ref(),
            crate::stage_chain::StageForwardParams {
                session_id,
                sequence_offset,
                mine,
                activations,
                hops,
                verify_draft_tokens,
                discard_output,
                repetition_penalty,
                penalty_tokens,
                draft_id,
                draft_probs,
                adapter_id,
                early_exit_threshold,
                grammar,
                prompt_token_len,
                wire_dtype,
                terminal_sample,
            },
        )
        .await
    }

    async fn verify(&self, req: VerifyBatchRequest) -> Message {
        if req.batch.tokens.is_empty() || req.batch.tokens.len() > MAX_VERIFY_TOKENS {
            return Message::error(
                RpcErrorCode::BadRequest,
                format!(
                    "verification needs 1..={MAX_VERIFY_TOKENS} draft tokens, got {}",
                    req.batch.tokens.len()
                ),
            );
        }
        let session_id = req.batch.session_id;
        let max_ctx = self.max_context_len();
        let check_seq_plus_offset = req.activations.dtype != DataType::TokenIds;
        let seq_len = match req
            .activations
            .validate_activation(max_ctx, check_seq_plus_offset)
        {
            Ok(s) => s,
            Err(e) => return protocol_error(e),
        };
        let batch_end = if check_seq_plus_offset {
            req.batch.sequence_offset.checked_add(seq_len)
        } else {
            Some(req.batch.sequence_offset)
        };
        if batch_end.is_none_or(|end| end > max_ctx) {
            return protocol_error(ProtocolError::InvalidActivation(format!(
                "VerifyBatchRequest sequence_offset {} + seq_len {seq_len} exceeds max_context_len {max_ctx}",
                req.batch.sequence_offset
            )));
        }
        if let Some(ref aid) = req.adapter_id {
            if let Err(e) = crate::lora_sync::ensure_adapter_loaded(self, aid).await {
                return *e;
            }
        }
        let input = match self.to_engine_input(req.activations).await {
            Ok(p) => p,
            Err(e) => return *e,
        };
        let input =
            match crate::early_exit_handler::tail_verify_input(&input, req.batch.tokens.len()) {
                Ok(sliced) => sliced,
                Err(e) => return *e,
            };
        let state = self.state.lock().await;
        let result = {
            let engine = state.engine.lock().await;
            engine
                .verify_speculative_batch_constrained(
                    req.batch.tokens,
                    input,
                    req.repetition_penalty,
                    req.penalty_tokens,
                    req.grammar.as_ref(),
                    req.prompt_token_len,
                )
                .await
        };
        drop(state);

        self.stats.verifies.fetch_add(1, Ordering::Relaxed);
        match result {
            Ok(result) => Message::VerifyBatchResponse(VerifyBatchResponse { session_id, result }),
            Err(e) => protocol_error(e),
        }
    }

    async fn evict(&self, req: EvictCacheRequest) -> Message {
        let mut state = self.state.lock().await;
        let result = {
            let mut engine = state.engine.lock().await;
            engine
                .evict_kv_cache(req.session_id, req.before_offset)
                .await
        };
        if let Err(e) = result {
            return protocol_error(e);
        }
        // Unknown sessions are fine: eviction is idempotent. Evicting to zero
        // forgets the session entirely (failover reset, audit scratch sessions).
        if req.before_offset == 0 {
            let _ = state.kv.remove_session(req.session_id);
            drop(state);
            self.dedup.lock().await.clear_session(req.session_id);
        } else {
            let _ = state.kv.evict_before(req.session_id, req.before_offset);
        }
        self.stats.evicts.fetch_add(1, Ordering::Relaxed);
        debug!(session = ?req.session_id, offset = req.before_offset, "kv cache rolled back");
        Message::Ack(protocol::Ack)
    }

    /// Answer a federated-RAG query from the local index. The query embedding
    /// is untrusted input: it is dimension- and finiteness-checked by the
    /// store, `top_k` is capped there, and the scan runs off the async runtime.
    async fn rag_query(&self, from: &PeerId, req: RagQueryRequest) -> Message {
        if !self.is_rag_peer_allowed(from) {
            tracing::warn!(
                target: "harmony::security_audit",
                event = "rag_query_rejected",
                peer = %short(from),
                rag_private = self.rag_private,
                "rejected remote QUIC RagQueryRequest — peer is not authorized for RAG reads"
            );
            return Message::error(
                RpcErrorCode::Rejected,
                "remote RAG query rejected: corpus is private or peer is not in --rag-allowed-peers",
            );
        }
        if req
            .query_text
            .as_deref()
            .is_some_and(|qt| qt.len() > knowledge_plane::MAX_RAG_QUERY_TEXT_BYTES)
        {
            return Message::error(
                RpcErrorCode::BadRequest,
                format!(
                    "query_text exceeds {} byte limit",
                    knowledge_plane::MAX_RAG_QUERY_TEXT_BYTES
                ),
            );
        }
        let Some(knowledge) = &self.knowledge else {
            return Message::error(RpcErrorCode::Unsupported, "this node holds no knowledge");
        };
        if req.embedder_id != knowledge.embedder_id() {
            return Message::error(
                RpcErrorCode::BadRequest,
                format!(
                    "embedding model mismatch: node uses {}, query uses {}",
                    knowledge.embedder_id(),
                    req.embedder_id
                ),
            );
        }
        let session_id = req.session_id;
        match knowledge
            .search_hybrid_scoped(
                req.query_embedding,
                req.query_text,
                req.lsh_keys,
                req.top_k,
                req.document_ids,
            )
            .await
        {
            Ok(chunks) => {
                self.stats.rag_queries.fetch_add(1, Ordering::Relaxed);
                Message::RagQueryResponse(RagQueryResponse { session_id, chunks })
            }
            Err(e) => {
                tracing::warn!(error = %e, "rag query failed");
                Message::sanitized_error(RpcErrorCode::BadRequest, e.to_string())
            }
        }
    }

    async fn rag_ingest(&self, from: &PeerId, req: RagIngestRequest) -> Message {
        if !self.allow_remote_rag_write || !self.is_rag_peer_allowed(from) {
            tracing::warn!(
                target: "harmony::security_audit",
                event = "rag_ingest_rejected",
                peer = %short(from),
                allow_remote_rag_write = self.allow_remote_rag_write,
                "rejected remote QUIC RagIngestRequest"
            );
            return Message::error(
                RpcErrorCode::Rejected,
                "remote RAG ingest rejected: pass --allow-remote-rag-write (and authorize peer in --rag-allowed-peers if restricted)",
            );
        }
        const MAX_WIRE_DOC_BYTES: usize = 16 * 1024 * 1024;
        let (Some(knowledge), Some(embedder), Some(net)) =
            (&self.knowledge, &self.embedder, self.network())
        else {
            return Message::error(
                RpcErrorCode::Unsupported,
                "this node cannot host runtime RAG documents",
            );
        };
        let compressed = req.compressed_body;
        let uncompressed_len = req.uncompressed_len;
        let raw_bytes = match tokio::task::spawn_blocking(move || {
            decompress_payload_zstd(&compressed, uncompressed_len, MAX_WIRE_DOC_BYTES)
        })
        .await
        {
            Ok(Ok(bytes)) => bytes,
            Ok(Err(e)) => {
                tracing::warn!(error = %e, "rag ingest decompress failed");
                return Message::sanitized_error(RpcErrorCode::BadRequest, e.to_string());
            }
            Err(e) => {
                tracing::warn!(error = %e, "rag ingest task failed");
                return Message::sanitized_error(RpcErrorCode::Internal, e.to_string());
            }
        };
        match knowledge
            .ingest_two_speed(
                net.clone(),
                embedder.clone(),
                req.filename,
                &raw_bytes,
                None,
                req.tags,
                req.timestamp_ms,
            )
            .await
        {
            Ok(out) => Message::RagIngestResponse(RagIngestResponse {
                document_id: out.document_id,
                blake3_hex: out.blake3_hex,
                deduplicated: out.deduplicated,
                filename: out.filename,
                chunks_indexed: u32::try_from(out.chunks_indexed).unwrap_or(u32::MAX),
                total_documents: u32::try_from(out.total_documents).unwrap_or(u32::MAX),
                owner_peer: net.local_peer_id().clone(),
            }),
            Err(e) => {
                tracing::warn!(error = %e, "rag ingest failed");
                Message::sanitized_error(RpcErrorCode::BadRequest, e.to_string())
            }
        }
    }

    async fn rag_doc_list(&self, from: &PeerId, req: RagDocListRequest) -> Message {
        if !self.is_rag_peer_allowed(from) {
            tracing::warn!(
                target: "harmony::security_audit",
                event = "rag_doc_list_rejected",
                peer = %short(from),
                rag_private = self.rag_private,
                "rejected remote QUIC RagDocListRequest — peer is not authorized for RAG reads"
            );
            return Message::error(
                RpcErrorCode::Rejected,
                "remote RAG document list rejected: corpus is private or peer is not in --rag-allowed-peers",
            );
        }
        let Some(knowledge) = &self.knowledge else {
            return Message::RagDocListResponse(RagDocListResponse {
                documents: Vec::new(),
            });
        };
        match knowledge.list_local_documents(req.tag_filter).await {
            Ok(documents) => Message::RagDocListResponse(RagDocListResponse { documents }),
            Err(e) => {
                tracing::warn!(error = %e, "rag doc list failed");
                Message::sanitized_error(RpcErrorCode::Internal, e.to_string())
            }
        }
    }

    async fn rag_doc_delete(&self, from: &PeerId, req: RagDocDeleteRequest) -> Message {
        if !self.allow_remote_rag_write || !self.is_rag_peer_allowed(from) {
            tracing::warn!(
                target: "harmony::security_audit",
                event = "rag_doc_delete_rejected",
                peer = %short(from),
                allow_remote_rag_write = self.allow_remote_rag_write,
                "rejected remote QUIC RagDocDeleteRequest"
            );
            return Message::error(
                RpcErrorCode::Rejected,
                "remote RAG document deletion rejected: pass --allow-remote-rag-write (and authorize peer in --rag-allowed-peers if restricted)",
            );
        }
        let (Some(knowledge), Some(net)) = (&self.knowledge, self.network()) else {
            return Message::RagDocDeleteResponse(RagDocDeleteResponse {
                deleted: false,
                tag_detached_only: false,
                chunks_removed: 0,
                total_documents: 0,
            });
        };
        match knowledge
            .delete_local_document(&net, req.document_id, req.tag)
            .await
        {
            Ok(out) => Message::RagDocDeleteResponse(RagDocDeleteResponse {
                deleted: out.deleted,
                tag_detached_only: out.tag_detached_only,
                chunks_removed: u32::try_from(out.chunks_removed).unwrap_or(u32::MAX),
                total_documents: u32::try_from(out.total_documents).unwrap_or(u32::MAX),
            }),
            Err(e) => {
                tracing::warn!(error = %e, "rag doc delete failed");
                Message::sanitized_error(RpcErrorCode::Internal, e.to_string())
            }
        }
    }

    /// Answer an RLM sub-query. Inputs are untrusted: sizes are bounded
    /// before anything reaches the model, and the answer runs off the lock.
    async fn sub_query(&self, req: SubQueryRequest) -> Message {
        let Some(answerer) = &self.answerer else {
            return Message::error(
                RpcErrorCode::Unsupported,
                "this node does not answer sub-queries",
            );
        };
        if req.sub_prompt.len() > MAX_SUBQUERY_PROMPT_BYTES
            || req.context_slice.len() > MAX_SUBQUERY_CONTEXT_BYTES
        {
            return Message::error(RpcErrorCode::BadRequest, "sub-query input too large");
        }
        let max_tokens = req.max_tokens.clamp(1, MAX_SUBQUERY_TOKENS);
        match answerer
            .answer(&req.sub_prompt, &req.context_slice, max_tokens)
            .await
        {
            Ok((answer, tokens_used)) => {
                self.stats.subqueries.fetch_add(1, Ordering::Relaxed);
                Message::SubQueryResponse(SubQueryResponse {
                    request_id: req.request_id,
                    answer,
                    tokens_used,
                })
            }
            Err(e) => protocol_error(e),
        }
    }

    /// Forget a finished session's KV state.
    pub async fn end_session(&self, session: SessionId) {
        let mut state = self.state.lock().await;
        let _ = {
            let mut engine = state.engine.lock().await;
            engine.evict_kv_cache(session, 0).await
        };
        let _ = state.kv.remove_session(session);
        drop(state);
        self.dedup.lock().await.clear_session(session);
        self.clear_session_cancel_flag(session);
    }

    async fn cancel_session(&self, req: CancelSessionRequest) -> Message {
        self.session_cancel_flag(req.session_id)
            .store(true, Ordering::Release);
        if let Ok(mut state) = self.state.try_lock() {
            if let Ok(mut engine) = state.engine.try_lock() {
                let _ = engine.evict_kv_cache(req.session_id, 0).await;
            }
            let _ = state.kv.remove_session(req.session_id);
        }
        self.dedup.lock().await.clear_session(req.session_id);
        self.stats.evicts.fetch_add(1, Ordering::Relaxed);
        debug!(session = ?req.session_id, "cancelled session and reclaimed KV cache");
        Message::Ack(protocol::Ack)
    }

    async fn export_kv_snapshot(&self, req: ExportKvSnapshotRequest) -> Message {
        let state = self.state.lock().await;
        let engine = state.engine.lock().await;
        match engine.export_kv_snapshot(req.session_id).await {
            Ok(snapshot) => Message::ExportKvSnapshotResponse(ExportKvSnapshotResponse {
                session_id: req.session_id,
                snapshot,
            }),
            Err(e) => protocol_error(e),
        }
    }

    async fn import_kv_snapshot(&self, req: ImportKvSnapshotRequest) -> Message {
        let seq_len = req.snapshot.seq_len;
        let max_ctx = self.max_context_len();
        if seq_len > max_ctx {
            return protocol_error(ProtocolError::InvalidActivation(format!(
                "snapshot seq_len {seq_len} exceeds max_context_len {max_ctx}"
            )));
        }
        let mut state = self.state.lock().await;
        let res = {
            let mut engine = state.engine.lock().await;
            engine
                .import_kv_snapshot(req.session_id, req.snapshot)
                .await
        };
        match res {
            Ok(()) => {
                if let Ok((_, evicted)) = state
                    .kv
                    .get_or_create_with_evictions(req.session_id, max_ctx)
                {
                    if !evicted.is_empty() {
                        let evicted_count = evicted.len() as u64;
                        let mut engine = state.engine.lock().await;
                        for victim in evicted {
                            let _ = engine.evict_kv_cache(victim, 0).await;
                        }
                        self.stats
                            .evicts
                            .fetch_add(evicted_count, Ordering::Relaxed);
                    }
                }
                let _ = state.kv.evict_before(req.session_id, 0);
                let _ = state.kv.append(req.session_id, seq_len);
                let evicted = state.kv.evict_lru_if_needed(Some(req.session_id));
                if !evicted.is_empty() {
                    let evicted_count = evicted.len() as u64;
                    let mut engine = state.engine.lock().await;
                    for victim in evicted {
                        let _ = engine.evict_kv_cache(victim, 0).await;
                    }
                    self.stats
                        .evicts
                        .fetch_add(evicted_count, Ordering::Relaxed);
                }
                Message::Ack(protocol::Ack)
            }
            Err(e) => protocol_error(e),
        }
    }
}

fn short(peer: &str) -> &str {
    &peer[..peer.len().min(8)]
}

pub(crate) fn protocol_error(e: ProtocolError) -> Message {
    let code = match e {
        ProtocolError::Unsupported(_) => RpcErrorCode::Unsupported,
        ProtocolError::TensorParse(_)
        | ProtocolError::InvalidActivation(_)
        | ProtocolError::UnsupportedDtype(_)
        | ProtocolError::InvalidLayerRange { .. } => RpcErrorCode::BadRequest,
        _ => RpcErrorCode::Internal,
    };
    tracing::warn!(?code, error = %e, "protocol error");
    Message::sanitized_error(code, e.to_string())
}

#[async_trait]
impl RequestHandler for NodeHandler {
    async fn handle(&self, from: &PeerId, request: Message) -> Message {
        match request {
            Message::ForwardRequest(r) => self.forward(from, r).await,
            Message::VerifyBatchRequest(r) => self.verify(r).await,
            Message::EvictCacheRequest(r) => self.evict(r).await,
            Message::DiscoDraftRequest(r) => {
                crate::disco_settlement::handle_disco_draft(self, r).await
            }
            Message::DiscoCommitRequest(r) => {
                crate::disco_settlement::handle_disco_commit(self, r).await
            }
            Message::RagQueryRequest(r) => self.rag_query(from, r).await,
            Message::RagIngestRequest(r) => self.rag_ingest(from, r).await,
            Message::RagDocListRequest(r) => self.rag_doc_list(from, r).await,
            Message::RagDocDeleteRequest(r) => self.rag_doc_delete(from, r).await,
            Message::SubQueryRequest(r) => self.sub_query(r).await,
            Message::CancelSessionRequest(r) => self.cancel_session(r).await,
            Message::ExportKvSnapshotRequest(r) => self.export_kv_snapshot(r).await,
            Message::ImportKvSnapshotRequest(r) => self.import_kv_snapshot(r).await,
            Message::AdapterManifestRequest(r) => {
                crate::lora_sync::handle_manifest_request(self, r)
            }
            Message::AdapterChunkRequest(r) => crate::lora_sync::handle_chunk_request(self, r),
            Message::SplitSliceRequest(r) => {
                crate::rebalance_handler::handle_split_slice_request(self, r).await
            }
            other => Message::error(
                RpcErrorCode::BadRequest,
                format!("{:?} is not a data-plane request", other.message_type()),
            ),
        }
    }
}

#[cfg(test)]
#[path = "handler_tests.rs"]
mod tests;
