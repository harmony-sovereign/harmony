//! Three-tier gateway caching & `singleflight` request coalescing:
//! 1. `SingleflightCoalescer` (fan-out SSE deltas + JSON outcome to N concurrent identical callers)
//! 2. `ExactResponseCache` (BLAKE3 canonical request LRU)
//! 3. `SemanticResponseCache` (opt-in `--semantic-cache-threshold` TurboQuant QJL similarity cache)

use super::scheduler::QueueTier;
use super::tools_json::OpenAiToolCall;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use protocol::{TurboQuantCodec, TurboQuantVector};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{broadcast, mpsc, watch, Mutex, Notify};
use tokio::task::JoinHandle;

/// Cache tier classification returned in `swarm_telemetry.cache_hit`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CacheHitKind {
    Exact,
    Semantic,
    #[default]
    None,
}

impl CacheHitKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Semantic => "semantic",
            Self::None => "none",
        }
    }
}

/// Per-stage compute, network transit, and wire quantization summary included in `swarm_telemetry.stages`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StageTelemetrySummary {
    pub peer_id: String,
    pub layer_range: String,
    pub compute_ms: f64,
    pub network_rtt_ms: f64,
    pub forwards: u64,
    pub wire_dtype: Option<String>,
    pub wire_bytes: u64,
    pub compute_class: String,
    pub host_ip: Option<String>,
    #[serde(default)]
    pub retransmits: u64,
    #[serde(default)]
    pub loss_rate: f32,
    #[serde(default)]
    pub effective_mtu: u16,
    #[serde(default)]
    pub offload_h2d_ms: f32,
    #[serde(default)]
    pub ram_offloaded_layers: u16,
}

/// Cached completion payload shared across exact, semantic, and singleflight tiers.
#[derive(Debug, Clone)]
pub struct CachedCompletion {
    pub text: String,
    pub prompt_tokens: usize,
    pub tokens_generated: usize,
    pub ttft_ms: f64,
    pub total_latency_ms: f64,
    pub compute_latency_ms: f64,
    pub network_latency_ms: f64,
    pub tokens_per_second: f64,
    pub acceptance_rate: f64,
    pub stage_hops: usize,
    pub cross_host_hops: usize,
    pub wire_quant: &'static str,
    pub wire_bytes: u64,
    pub stages: Vec<StageTelemetrySummary>,
    pub kv_quant_mode: &'static str,
    pub kv_compression_ratio: f64,
    pub early_exit_layer: Option<u16>,
    pub active_adapter: Option<String>,
    pub rag_route_peers: Vec<String>,
    pub tool_calls: Option<Vec<OpenAiToolCall>>,
    pub proposed_draft_tokens: u64,
    pub accepted_draft_tokens: u64,
    pub draft_steps: u64,
    pub draft_bypassed_steps: u64,
    pub hop_amortization_ratio: f64,
    pub moe_telemetry: compute_plane::MoeStepTelemetry,
    pub queue_wait_ms: f64,
    pub recovery_ms: f64,
    pub recovery_reason: Option<String>,
    pub replayed_tokens: u32,
    pub relay_fallback_used: bool,
    pub prefill_latency_ms: f64,
    pub decode_latency_ms: f64,
    pub decode_tokens_per_second: f64,
}

/// Error propagated from a singleflight leader execution to coalesced followers.
#[derive(Debug, Clone)]
pub struct SingleflightError {
    pub unavailable: bool,
    pub message: String,
}

/// Deterministic BLAKE3 request key over model, adapter, vocab, sampling params, turns, and format/tools.
#[allow(clippy::too_many_arguments)]
pub fn canonical_request_hash(
    model: &str,
    adapter: Option<&str>,
    vocab_fingerprint: u64,
    max_tokens: u32,
    repetition_penalty: f32,
    temperature: Option<f32>,
    seed: Option<u64>,
    user: Option<&str>,
    cache_nonce: Option<&str>,
    turns: &[(String, String)],
    format_key: Option<&str>,
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"harmony-req-v3");
    h.update(&(model.len() as u64).to_le_bytes());
    h.update(model.as_bytes());
    match adapter {
        Some(a) => {
            h.update(&[1]);
            h.update(&(a.len() as u64).to_le_bytes());
            h.update(a.as_bytes());
        }
        None => {
            h.update(&[0]);
        }
    }
    h.update(&vocab_fingerprint.to_le_bytes());
    h.update(&max_tokens.to_le_bytes());
    let norm_pen = if repetition_penalty == 0.0 {
        0.0f32
    } else {
        repetition_penalty
    };
    h.update(&norm_pen.to_bits().to_le_bytes());
    match temperature {
        Some(t) => {
            let norm_t = if t == 0.0 { 0.0f32 } else { t };
            h.update(&[1]);
            h.update(&norm_t.to_bits().to_le_bytes());
        }
        None => {
            h.update(&[0]);
        }
    }
    match seed {
        Some(s) => {
            h.update(&[1]);
            h.update(&s.to_le_bytes());
        }
        None => {
            h.update(&[0]);
        }
    }
    for opt_str in [user, cache_nonce] {
        match opt_str {
            Some(s) => {
                h.update(&[1]);
                h.update(&(s.len() as u64).to_le_bytes());
                h.update(s.as_bytes());
            }
            None => {
                h.update(&[0]);
            }
        }
    }
    h.update(&(turns.len() as u64).to_le_bytes());
    for (role, content) in turns {
        h.update(&(role.len() as u64).to_le_bytes());
        h.update(role.as_bytes());
        h.update(&(content.len() as u64).to_le_bytes());
        h.update(content.as_bytes());
    }
    if let Some(fk) = format_key {
        h.update(&[1]);
        h.update(&(fk.len() as u64).to_le_bytes());
        h.update(fk.as_bytes());
    } else {
        h.update(&[0]);
    }
    *h.finalize().as_bytes()
}

/// Scope hash for semantic caching: matches model, adapter, vocab, sampling params, format/tools, and prior turns.
#[allow(clippy::too_many_arguments)]
pub fn semantic_scope_hash(
    model: &str,
    adapter: Option<&str>,
    vocab_fingerprint: u64,
    max_tokens: u32,
    repetition_penalty: f32,
    temperature: Option<f32>,
    seed: Option<u64>,
    user: Option<&str>,
    cache_nonce: Option<&str>,
    turns: &[(String, String)],
    format_key: Option<&str>,
) -> [u8; 32] {
    let prior_len = turns.len().saturating_sub(1);
    let mut h = blake3::Hasher::new();
    h.update(b"harmony-sem-scope-v3");
    h.update(&canonical_request_hash(
        model,
        adapter,
        vocab_fingerprint,
        max_tokens,
        repetition_penalty,
        temperature,
        seed,
        user,
        cache_nonce,
        &turns[..prior_len],
        format_key,
    ));
    if let Some((last_role, _)) = turns.last() {
        h.update(&(last_role.len() as u64).to_le_bytes());
        h.update(last_role.as_bytes());
    }
    *h.finalize().as_bytes()
}

/// Bounded LRU cache keyed by canonical BLAKE3 request hash.
pub struct ExactResponseCache {
    cap: usize,
    order: VecDeque<[u8; 32]>,
    entries: HashMap<[u8; 32], CachedCompletion>,
}

impl ExactResponseCache {
    pub fn new(cap: usize) -> Self {
        Self {
            cap,
            order: VecDeque::new(),
            entries: HashMap::new(),
        }
    }

    pub fn get(&mut self, key: &[u8; 32]) -> Option<CachedCompletion> {
        let value = self.entries.get(key)?.clone();
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
            self.order.push_back(*key);
        }
        Some(value)
    }

    pub fn insert(&mut self, key: [u8; 32], value: CachedCompletion) {
        if self.cap == 0 {
            return;
        }
        if let std::collections::hash_map::Entry::Occupied(mut e) = self.entries.entry(key) {
            e.insert(value);
            if let Some(pos) = self.order.iter().position(|k| k == &key) {
                self.order.remove(pos);
            }
            self.order.push_back(key);
            return;
        }
        while self.entries.len() >= self.cap {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.entries.remove(&oldest);
        }
        self.order.push_back(key);
        self.entries.insert(key, value);
    }

    pub fn clear(&mut self) {
        self.order.clear();
        self.entries.clear();
    }
}

struct SemanticEntry {
    scope_hash: [u8; 32],
    sketch: TurboQuantVector,
    completion: CachedCompletion,
}

fn normalize_unit(vec: &[f32]) -> Option<Vec<f32>> {
    if vec.is_empty() || vec.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return None;
    }
    Some(vec.iter().map(|v| v / norm).collect())
}

/// Bounded opt-in semantic cache storing TurboQuant-compressed prompt sketches.
pub struct SemanticResponseCache {
    cap: usize,
    codec: TurboQuantCodec,
    entries: VecDeque<SemanticEntry>,
}

impl SemanticResponseCache {
    pub fn new(cap: usize) -> Self {
        Self {
            cap,
            codec: TurboQuantCodec::default(),
            entries: VecDeque::new(),
        }
    }

    pub fn search(
        &mut self,
        scope_hash: [u8; 32],
        query_embedding: &[f32],
        min_similarity: f32,
    ) -> Option<CachedCompletion> {
        if self.cap == 0 || self.entries.is_empty() {
            return None;
        }
        let unit = normalize_unit(query_embedding)?;
        let prepared = self.codec.prepare_query(&unit);
        let mut best: Option<(usize, f32)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            if entry.scope_hash != scope_hash || entry.sketch.orig_dim as usize != unit.len() {
                continue;
            }
            let sim = self.codec.asymmetric_dot(&prepared, &entry.sketch);
            if sim >= min_similarity && best.is_none_or(|(_, best_sim)| sim > best_sim) {
                best = Some((idx, sim));
            }
        }
        let (idx, _) = best?;
        let entry = self.entries.remove(idx)?;
        let completion = entry.completion.clone();
        self.entries.push_back(entry);
        Some(completion)
    }

    pub fn insert(
        &mut self,
        scope_hash: [u8; 32],
        query_embedding: &[f32],
        completion: CachedCompletion,
    ) {
        if self.cap == 0 {
            return;
        }
        let Some(unit) = normalize_unit(query_embedding) else {
            return;
        };
        let sketch = self.codec.quantize_one(&unit);
        while self.entries.len() >= self.cap {
            self.entries.pop_front();
        }
        self.entries.push_back(SemanticEntry {
            scope_hash,
            sketch,
            completion,
        });
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

struct DeltaLog {
    chunks: Vec<String>,
    closed: bool,
}

/// Shared execution handle coalescing concurrent identical SSE and JSON callers.
pub struct InFlightCall {
    log: std::sync::Mutex<DeltaLog>,
    delta_tx: broadcast::Sender<(usize, String)>,
    result_tx: watch::Sender<Option<std::result::Result<CachedCompletion, SingleflightError>>>,
    result_rx: watch::Receiver<Option<std::result::Result<CachedCompletion, SingleflightError>>>,
    waiters: AtomicUsize,
    all_waiters_gone: Notify,
}

impl InFlightCall {
    pub(super) fn new() -> Arc<Self> {
        let (delta_tx, _) = broadcast::channel(1024);
        let (result_tx, result_rx) = watch::channel(None);
        Arc::new(Self {
            log: std::sync::Mutex::new(DeltaLog {
                chunks: Vec::new(),
                closed: false,
            }),
            delta_tx,
            result_tx,
            result_rx,
            waiters: AtomicUsize::new(0),
            all_waiters_gone: Notify::new(),
        })
    }

    pub fn add_waiter(&self) {
        self.waiters.fetch_add(1, Ordering::AcqRel);
    }

    /// Decrement active waiters; notifies cancellation if the last waiter left before completion.
    pub fn release_waiter(&self) -> usize {
        let remaining = self
            .waiters
            .fetch_sub(1, Ordering::AcqRel)
            .saturating_sub(1);
        if remaining == 0 {
            let closed = self
                .log
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .closed;
            if !closed {
                self.all_waiters_gone.notify_waiters();
            }
        }
        remaining
    }

    /// Resolves when all active waiters drop before the call completes.
    pub async fn wait_all_gone(&self) {
        self.all_waiters_gone.notified().await;
    }

    /// Push a newly decoded UTF-8 delta to all active SSE subscribers.
    pub fn push_delta(&self, delta: String) {
        if delta.is_empty() {
            return;
        }
        let mut guard = self
            .log
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.closed {
            return;
        }
        let idx = guard.chunks.len();
        guard.chunks.push(delta.clone());
        let _ = self.delta_tx.send((idx, delta));
    }

    /// Mark the in-flight execution finished and notify all waiting callers.
    pub fn complete(&self, outcome: std::result::Result<CachedCompletion, SingleflightError>) {
        {
            let mut guard = self
                .log
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.closed = true;
        }
        let _ = self.result_tx.send(Some(outcome));
    }

    /// Snapshot already-emitted deltas and subscribe for subsequent live deltas.
    pub fn subscribe_deltas(&self) -> (Vec<String>, bool, broadcast::Receiver<(usize, String)>) {
        let guard = self
            .log
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (
            guard.chunks.clone(),
            guard.closed,
            self.delta_tx.subscribe(),
        )
    }

    /// Recover missed deltas from `start_idx` if the broadcast ring lagged.
    pub fn read_deltas_from(&self, start_idx: usize) -> (Vec<String>, bool) {
        let guard = self
            .log
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slice = guard
            .chunks
            .get(start_idx..)
            .map(<[String]>::to_vec)
            .unwrap_or_default();
        (slice, guard.closed)
    }

    /// Clone a receiver for the final completion or error outcome.
    pub fn subscribe_result(
        &self,
    ) -> watch::Receiver<Option<std::result::Result<CachedCompletion, SingleflightError>>> {
        self.result_rx.clone()
    }
}

/// Outcome of [`SingleflightCoalescer::acquire`].
pub enum AcquireOutcome {
    Leader(Arc<InFlightCall>),
    Follower(Arc<InFlightCall>),
}

/// Coalesces N concurrent identical requests into one swarm forward pass.
#[derive(Default)]
pub struct SingleflightCoalescer {
    in_flight: Mutex<HashMap<[u8; 32], Arc<InFlightCall>>>,
}

impl SingleflightCoalescer {
    pub fn new() -> Self {
        Self::default()
    }

    pub async fn acquire(&self, key: [u8; 32]) -> AcquireOutcome {
        let mut map = self.in_flight.lock().await;
        if let Some(existing) = map.get(&key) {
            return AcquireOutcome::Follower(existing.clone());
        }
        let call = InFlightCall::new();
        map.insert(key, call.clone());
        AcquireOutcome::Leader(call)
    }

    pub async fn finish(&self, key: &[u8; 32], call: &Arc<InFlightCall>) {
        let mut map = self.in_flight.lock().await;
        if map.get(key).is_some_and(|cur| Arc::ptr_eq(cur, call)) {
            map.remove(key);
        }
    }
}

pub(super) struct StreamChunkContext {
    pub(super) model: String,
    pub(super) id: String,
    pub(super) created: u64,
    pub(super) queue_tier: QueueTier,
    pub(super) receipt_builder:
        Option<(super::HttpApiState, super::receipts::ReceiptRequestContext)>,
}

pub(super) fn attach_harmony_headers(
    resp: &mut Response,
    cache_hit: CacheHitKind,
    stage_hops: Option<usize>,
    cross_host_hops: Option<usize>,
    wire_quant: &str,
    is_sse: bool,
) {
    let headers = resp.headers_mut();
    let cache_val = if cache_hit == CacheHitKind::None {
        axum::http::HeaderValue::from_static("MISS")
    } else {
        axum::http::HeaderValue::from_static("HIT")
    };
    headers.insert("x-harmony-cache", cache_val);
    headers.insert(
        "x-harmony-cache-tier",
        axum::http::HeaderValue::from_static(cache_hit.as_str()),
    );
    if !wire_quant.is_empty() {
        if let Ok(v) = axum::http::HeaderValue::from_str(wire_quant) {
            headers.insert("x-harmony-wire-quant", v);
        }
    }
    if let Some(hops) = stage_hops {
        if let Ok(v) = axum::http::HeaderValue::from_str(&hops.to_string()) {
            headers.insert("x-harmony-stage-hops", v);
        }
    }
    if let Some(cross) = cross_host_hops {
        if let Ok(v) = axum::http::HeaderValue::from_str(&cross.to_string()) {
            headers.insert("x-harmony-cross-host-hops", v);
        }
    }
    if is_sse {
        headers.insert(
            axum::http::header::CACHE_CONTROL,
            axum::http::HeaderValue::from_static("no-cache, no-transform"),
        );
        headers.insert(
            "x-accel-buffering",
            axum::http::HeaderValue::from_static("no"),
        );
    }
}

pub(super) fn telemetry_json(
    c: &CachedCompletion,
    cache_hit: CacheHitKind,
    queue_tier: QueueTier,
) -> Value {
    let is_hit = cache_hit != CacheHitKind::None;
    let retransmits: u64 = c.stages.iter().map(|s| s.retransmits).sum();
    let ram_offloaded_layers: u16 = c.stages.iter().map(|s| s.ram_offloaded_layers).sum();
    let offload_h2d_ms: f32 = c.stages.iter().map(|s| s.offload_h2d_ms).sum();
    let mut obj = json!({
        "ttft_ms": if is_hit { 0.0 } else { c.ttft_ms },
        "total_latency_ms": if is_hit { 0.0 } else { c.total_latency_ms },
        "compute_latency_ms": if is_hit { 0.0 } else { c.compute_latency_ms },
        "network_latency_ms": if is_hit { 0.0 } else { c.network_latency_ms },
        "tokens_per_second": if is_hit { 0.0 } else { c.tokens_per_second },
        "acceptance_rate": c.acceptance_rate,
        "stage_hops": c.stage_hops,
        "cross_host_hops": c.cross_host_hops,
        "wire_quant": c.wire_quant,
        "wire_bytes": c.wire_bytes,
        "retransmits": retransmits,
        "ram_offloaded_layers": ram_offloaded_layers,
        "offload_h2d_ms": offload_h2d_ms,
        "stages": c.stages,
        "kv_quant_mode": c.kv_quant_mode,
        "kv_compression_ratio": c.kv_compression_ratio,
        "cache_hit": cache_hit.as_str(),
        "early_exit_layer": c.early_exit_layer,
        "active_adapter": c.active_adapter,
        "rag_route_peers": c.rag_route_peers,
        "queue_tier": queue_tier.as_str(),
        "proposed_draft_tokens": c.proposed_draft_tokens,
        "accepted_draft_tokens": c.accepted_draft_tokens,
        "draft_steps": c.draft_steps,
        "draft_bypassed_steps": c.draft_bypassed_steps,
        "hop_amortization_ratio": c.hop_amortization_ratio,
        "moe_is_active": c.moe_telemetry.moe_is_active,
        "moe_dense_pinned_bytes": c.moe_telemetry.moe_dense_pinned_bytes,
        "moe_cpu_branch_experts": c.moe_telemetry.moe_cpu_branch_experts,
        "moe_gpu_branch_experts": c.moe_telemetry.moe_gpu_branch_experts,
        "moe_remote_expert_hops": c.moe_telemetry.moe_remote_expert_hops,
        "moe_replicated_hits": c.moe_telemetry.moe_replicated_hits,
        "moe_branch_imbalance_ms": c.moe_telemetry.moe_branch_imbalance_ms,
        "moe_migration_bytes": c.moe_telemetry.moe_migration_bytes,
        "moe_thrash_fallbacks": c.moe_telemetry.moe_thrash_fallbacks,
    });
    if let Some(map) = obj.as_object_mut() {
        map.insert(
            "queue_wait_ms".to_string(),
            json!(if is_hit { 0.0 } else { c.queue_wait_ms }),
        );
        map.insert(
            "recovery_ms".to_string(),
            json!(if is_hit { 0.0 } else { c.recovery_ms }),
        );
        map.insert(
            "recovery_reason".to_string(),
            json!(if is_hit {
                None::<&str>
            } else {
                c.recovery_reason.as_deref()
            }),
        );
        map.insert(
            "replayed_tokens".to_string(),
            json!(if is_hit { 0 } else { c.replayed_tokens }),
        );
        map.insert(
            "relay_fallback_used".to_string(),
            json!(if is_hit { false } else { c.relay_fallback_used }),
        );
        map.insert(
            "prefill_latency_ms".to_string(),
            json!(if is_hit { 0.0 } else { c.prefill_latency_ms }),
        );
        map.insert(
            "decode_latency_ms".to_string(),
            json!(if is_hit { 0.0 } else { c.decode_latency_ms }),
        );
        map.insert(
            "decode_tokens_per_second".to_string(),
            json!(if is_hit {
                0.0
            } else {
                c.decode_tokens_per_second
            }),
        );
    }
    obj
}

pub(super) fn json_completion_response(
    model: &str,
    id: &str,
    created: u64,
    c: &CachedCompletion,
    cache_hit: CacheHitKind,
    queue_tier: QueueTier,
    receipt: Option<protocol::signing::receipt::SignedInferenceReceipt>,
) -> Response {
    let (message, finish_reason) = if let Some(calls) = &c.tool_calls {
        (
            json!({
                "role": "assistant",
                "content": Value::Null,
                "tool_calls": calls,
            }),
            "tool_calls",
        )
    } else {
        (
            json!({
                "role": "assistant",
                "content": c.text,
            }),
            "stop",
        )
    };
    let mut payload = json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": c.prompt_tokens,
            "completion_tokens": c.tokens_generated,
            "total_tokens": c.prompt_tokens + c.tokens_generated,
        },
        "swarm_telemetry": telemetry_json(c, cache_hit, queue_tier),
    });
    super::receipts::attach_receipt_field(&mut payload, receipt);
    let mut resp = Json(payload).into_response();
    attach_harmony_headers(
        &mut resp,
        cache_hit,
        Some(c.stage_hops),
        Some(c.cross_host_hops),
        c.wire_quant,
        false,
    );
    resp
}

fn push_tool_call_sse_events(
    events: &mut Vec<std::result::Result<Event, Infallible>>,
    model: &str,
    id: &str,
    created: u64,
    calls: &[OpenAiToolCall],
) {
    for (idx, tc) in calls.iter().enumerate() {
        events.push(Ok(Event::default().data(
            json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": Value::Null,
                        "tool_calls": [{
                            "index": idx,
                            "id": tc.id,
                            "type": tc.kind,
                            "function": {
                                "name": tc.function.name,
                                "arguments": ""
                            }
                        }]
                    },
                    "finish_reason": Value::Null
                }]
            })
            .to_string(),
        )));
        events.push(Ok(Event::default().data(
            json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {
                        "tool_calls": [{
                            "index": idx,
                            "function": {
                                "arguments": tc.function.arguments
                            }
                        }]
                    },
                    "finish_reason": Value::Null
                }]
            })
            .to_string(),
        )));
    }
}

pub(super) fn cached_sse_response(
    model: String,
    id: String,
    created: u64,
    c: CachedCompletion,
    cache_hit: CacheHitKind,
    queue_tier: QueueTier,
    receipt: Option<protocol::signing::receipt::SignedInferenceReceipt>,
) -> Response {
    let mut events: Vec<std::result::Result<Event, Infallible>> = Vec::with_capacity(4);
    let finish_reason = if let Some(calls) = &c.tool_calls {
        push_tool_call_sse_events(&mut events, &model, &id, created, calls);
        "tool_calls"
    } else {
        if !c.text.is_empty() {
            events.push(Ok(Event::default().data(
                json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": c.text}, "finish_reason": Value::Null}]
                })
                .to_string(),
            )));
        }
        "stop"
    };
    let mut summary_payload = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": c.prompt_tokens,
            "completion_tokens": c.tokens_generated,
            "total_tokens": c.prompt_tokens + c.tokens_generated,
        },
        "swarm_telemetry": telemetry_json(&c, cache_hit, queue_tier),
    });
    super::receipts::attach_receipt_field(&mut summary_payload, receipt);
    events.push(Ok(Event::default().data(summary_payload.to_string())));
    events.push(Ok(Event::default().data("[DONE]")));
    let mut resp = Sse::new(tokio_stream::iter(events))
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("keep-alive"),
        )
        .into_response();
    attach_harmony_headers(
        &mut resp,
        cache_hit,
        Some(c.stage_hops),
        Some(c.cross_host_hops),
        c.wire_quant,
        true,
    );
    resp
}

pub(super) async fn await_call_result(
    call: &InFlightCall,
) -> std::result::Result<CachedCompletion, SingleflightError> {
    let mut rx = call.subscribe_result();
    loop {
        if let Some(res) = rx.borrow().clone() {
            return res;
        }
        if rx.changed().await.is_err() {
            return Err(SingleflightError {
                unavailable: false,
                message: "singleflight execution dropped unexpectedly".to_string(),
            });
        }
    }
}

fn emit_sse_delta(
    tx: &mpsc::UnboundedSender<std::result::Result<Event, Infallible>>,
    ctx: &StreamChunkContext,
    delta: &str,
) {
    if delta.is_empty() {
        return;
    }
    let _ = tx.send(Ok(Event::default().data(
        json!({
            "id": ctx.id,
            "object": "chat.completion.chunk",
            "created": ctx.created,
            "model": ctx.model,
            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": Value::Null}]
        })
        .to_string(),
    )));
}

pub(super) fn spawn_sse_follower(
    call: Arc<InFlightCall>,
    ctx: StreamChunkContext,
    tx: mpsc::UnboundedSender<std::result::Result<Event, Infallible>>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let (backlog, mut closed, mut delta_rx) = call.subscribe_deltas();
        let mut next_idx = backlog.len();
        for delta in &backlog {
            emit_sse_delta(&tx, &ctx, delta);
        }
        let mut result_rx = call.subscribe_result();
        while !closed {
            if result_rx.borrow().is_some() {
                break;
            }
            tokio::select! {
                recv = delta_rx.recv() => match recv {
                    Ok((idx, delta)) => {
                        if idx >= next_idx {
                            emit_sse_delta(&tx, &ctx, &delta);
                            next_idx = idx + 1;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        let (missed, is_closed) = call.read_deltas_from(next_idx);
                        next_idx += missed.len();
                        for delta in missed {
                            emit_sse_delta(&tx, &ctx, &delta);
                        }
                        closed = is_closed;
                    }
                    Err(broadcast::error::RecvError::Closed) => {
                        closed = true;
                    }
                },
                changed = result_rx.changed() => {
                    if changed.is_err() || result_rx.borrow().is_some() {
                        break;
                    }
                }
            }
        }
        let (remaining, _) = call.read_deltas_from(next_idx);
        for delta in remaining {
            emit_sse_delta(&tx, &ctx, &delta);
        }

        match await_call_result(&call).await {
            Ok(c) => {
                let finish_reason = if let Some(calls) = &c.tool_calls {
                    let mut tool_events = Vec::new();
                    push_tool_call_sse_events(
                        &mut tool_events,
                        &ctx.model,
                        &ctx.id,
                        ctx.created,
                        calls,
                    );
                    for ev in tool_events {
                        let _ = tx.send(ev);
                    }
                    "tool_calls"
                } else {
                    "stop"
                };
                let receipt = ctx.receipt_builder.as_ref().and_then(|(state, rctx)| {
                    super::receipts::build_completion_receipt(state, rctx, &ctx.model, &ctx.id, &c)
                });
                let mut summary_payload = json!({
                    "id": ctx.id,
                    "object": "chat.completion.chunk",
                    "created": ctx.created,
                    "model": ctx.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    "usage": {
                        "prompt_tokens": c.prompt_tokens,
                        "completion_tokens": c.tokens_generated,
                        "total_tokens": c.prompt_tokens + c.tokens_generated,
                    },
                    "swarm_telemetry": telemetry_json(&c, CacheHitKind::None, ctx.queue_tier),
                });
                super::receipts::attach_receipt_field(&mut summary_payload, receipt);
                let _ = tx.send(Ok(Event::default().data(summary_payload.to_string())));
            }
            Err(e) => {
                let _ = tx.send(Ok(Event::default().data(
                    json!({
                        "id": ctx.id,
                        "object": "chat.completion.chunk",
                        "created": ctx.created,
                        "model": ctx.model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "error": {"message": e.message, "type": "server_error"}
                    })
                    .to_string(),
                )));
            }
        }
        let _ = tx.send(Ok(Event::default().data("[DONE]")));
    })
}

#[cfg(test)]
#[path = "cache_tests.rs"]
mod tests;
