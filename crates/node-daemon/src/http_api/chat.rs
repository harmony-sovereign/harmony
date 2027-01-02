//! `/v1/chat/completions` endpoint (blocking JSON and SSE streaming),
//! tokenizer-driven ChatML/Llama3/Plain prompt planning, stop-token
//! truncation, multi-turn `PrefixSessionCache` reuse, client-disconnect
//! session cancellation, and three-tier gateway caching + singleflight coalescing.

use super::auth::{
    authorize_and_rate_limit, error_response, resolve_caller_queue_tier,
    target_unavailable_response,
};
use super::cache::{
    attach_harmony_headers, await_call_result, cached_sse_response, canonical_request_hash,
    json_completion_response, semantic_scope_hash, spawn_sse_follower, AcquireOutcome,
    CacheHitKind, CachedCompletion, InFlightCall, SingleflightError, StageTelemetrySummary,
    StreamChunkContext,
};
use super::scheduler::QueueTier;
use super::tools_json::{
    canonical_format_key, extract_tool_calls, resolve_grammar_and_tool_prompt, OpenAiToolCall,
    OpenAiToolSpec, ResponseFormatSpec, ToolPromptResolution,
};
use super::{available_model_ids, completion_id, session_seed, unix_now, HttpApiState};
use crate::client::GenerationTarget;
use anyhow::{anyhow, bail, Context, Result};
use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use compute_plane::{ChatPromptFormat, GrammarConstrainedDrafter, SwarmTokenizer};
use protocol::{DraftGenerator, KvMemoryStats, SessionId};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_stream as stream;
use tracing::warn;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub(crate) struct ChatMessage {
    pub(crate) role: String,
    #[serde(default)]
    pub(crate) content: Option<Value>,
    #[serde(default)]
    pub(crate) tool_calls: Option<Vec<OpenAiToolCall>>,
    #[serde(default)]
    pub(crate) tool_call_id: Option<String>,
    #[serde(default)]
    pub(crate) name: Option<String>,
}

impl ChatMessage {
    pub(crate) fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(Value::String(content.into())),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }
}

#[derive(Debug, Deserialize)]
pub(super) struct ChatCompletionRequest {
    pub(super) model: Option<String>,
    pub(super) messages: Vec<ChatMessage>,
    pub(super) stream: Option<bool>,
    pub(super) max_tokens: Option<u32>,
    pub(super) repetition_penalty: Option<f32>,
    #[serde(default)]
    pub(super) temperature: Option<f32>,
    #[serde(default)]
    pub(super) seed: Option<u64>,
    #[serde(default)]
    pub(super) user: Option<String>,
    #[serde(default)]
    pub(super) cache_nonce: Option<String>,
    #[serde(default)]
    pub(super) tools: Option<Vec<OpenAiToolSpec>>,
    #[serde(default)]
    pub(super) tool_choice: Option<Value>,
    #[serde(default)]
    pub(super) response_format: Option<ResponseFormatSpec>,
}

fn header_is_truthy(headers: &HeaderMap, name: &str) -> bool {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|raw| {
            matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes"
            )
        })
}

fn cache_control_contains(headers: &HeaderMap, directive: &str) -> bool {
    headers
        .get(axum::http::header::CACHE_CONTROL)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|raw| {
            raw.split(',')
                .any(|part| part.trim().eq_ignore_ascii_case(directive))
        })
}

pub(super) fn should_bypass_response_cache(headers: &HeaderMap) -> bool {
    header_is_truthy(headers, "x-harmony-cache-bypass")
        || cache_control_contains(headers, "no-cache")
        || cache_control_contains(headers, "no-store")
}

pub(super) fn should_bypass_singleflight(headers: &HeaderMap) -> bool {
    header_is_truthy(headers, "x-harmony-cache-bypass")
        || cache_control_contains(headers, "no-store")
}

pub(super) fn has_no_store_directive(headers: &HeaderMap) -> bool {
    cache_control_contains(headers, "no-store")
}

fn log_completion_telemetry(c: &CachedCompletion, cache_hit: CacheHitKind) {
    tracing::info!(
        target: "harmony::telemetry",
        event = "chat_completion_finished",
        cache = if cache_hit == CacheHitKind::None { "MISS" } else { "HIT" },
        cache_tier = cache_hit.as_str(),
        ttft_ms = c.ttft_ms,
        total_latency_ms = c.total_latency_ms,
        compute_latency_ms = c.compute_latency_ms,
        network_latency_ms = c.network_latency_ms,
        prefill_latency_ms = c.prefill_latency_ms,
        decode_latency_ms = c.decode_latency_ms,
        queue_wait_ms = c.queue_wait_ms,
        recovery_ms = c.recovery_ms,
        recovery_reason = c.recovery_reason.as_deref().unwrap_or("none"),
        replayed_tokens = c.replayed_tokens,
        relay_fallback_used = c.relay_fallback_used,
        tokens_generated = c.tokens_generated,
        tokens_per_second = c.tokens_per_second,
        decode_tokens_per_second = c.decode_tokens_per_second,
        stage_hops = c.stage_hops,
        cross_host_hops = c.cross_host_hops,
        wire_quant = c.wire_quant,
        wire_bytes = c.wire_bytes,
    );
}

#[derive(Debug)]
pub(crate) struct PromptPlan {
    pub(crate) prompt_tokens: Vec<u32>,
    pub(crate) stop_ids: Vec<u32>,
}

struct WaiterGuard {
    call: Arc<InFlightCall>,
}

impl Drop for WaiterGuard {
    fn drop(&mut self) {
        self.call.release_waiter();
    }
}

struct CancelOnDropStream {
    inner: stream::wrappers::UnboundedReceiverStream<
        std::result::Result<axum::response::sse::Event, Infallible>,
    >,
    _waiter: WaiterGuard,
    task: Option<JoinHandle<()>>,
}

impl tokio_stream::Stream for CancelOnDropStream {
    type Item = std::result::Result<axum::response::sse::Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.inner).poll_next(cx)
    }
}

impl Drop for CancelOnDropStream {
    fn drop(&mut self) {
        if let Some(handle) = self.task.take() {
            handle.abort();
        }
    }
}
/// Parse `"<base-model>:<adapter-name>"` into `(base_model, Some(adapter))`
/// or `(spec, None)` when no adapter suffix is present.
pub(crate) fn parse_model_adapter_spec(spec: &str) -> (&str, Option<&str>) {
    if let Some((base, adapter)) = spec.rsplit_once(':') {
        let base = base.trim();
        let adapter = adapter.trim();
        if !base.is_empty() && !adapter.is_empty() {
            return (base, Some(adapter));
        }
    }
    (spec.trim(), None)
}

pub(super) async fn chat_completions(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let peer_addr = connect_info.map(|Extension(c)| c.0);
    if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, true).await {
        return *resp;
    }
    let queue_tier = resolve_caller_queue_tier(&state, &headers);
    state.record_queue_tier(queue_tier);

    let model_ids = available_model_ids(&state);
    let requested_model = req
        .model
        .clone()
        .unwrap_or_else(|| state.model_ids[0].clone());
    let (base_model, adapter_id) = if model_ids.iter().any(|m| m == &requested_model) {
        (requested_model.clone(), None)
    } else {
        let (base, maybe_adapter) = parse_model_adapter_spec(&requested_model);
        let adapter_ids = super::available_adapter_ids(&state);
        match maybe_adapter {
            Some(aid)
                if model_ids.iter().any(|m| m == base) && adapter_ids.iter().any(|a| a == aid) =>
            {
                (base.to_string(), Some(aid.to_string()))
            }
            _ => {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    format!("unknown model '{requested_model}' for this node"),
                );
            }
        }
    };
    let model = requested_model;

    let stream = req.stream.unwrap_or(false);
    let max_tokens = req.max_tokens.unwrap_or(state.default_max_tokens).max(1);
    let repetition_penalty = req.repetition_penalty.unwrap_or(1.1);
    if !repetition_penalty.is_finite() || repetition_penalty <= 0.0 {
        return error_response(
            StatusCode::BAD_REQUEST,
            format!(
                "repetition_penalty must be a positive finite number, got {repetition_penalty}"
            ),
        );
    }
    let resolution = match resolve_grammar_and_tool_prompt(
        req.tools.as_deref(),
        req.tool_choice.as_ref(),
        req.response_format.as_ref(),
    ) {
        Ok(res) => res,
        Err(msg) => return error_response(StatusCode::BAD_REQUEST, msg),
    };
    let mut turns = normalized_turns(&req.messages);
    if let Some(ref tool_sys) = resolution.tool_system_prompt {
        if let Some(first) = turns.first_mut().filter(|(r, _)| r == "system") {
            first.1 = format!("{}\n\n{tool_sys}", first.1);
        } else {
            turns.insert(0, ("system".to_string(), tool_sys.clone()));
        }
    }
    let plan = match prompt_from_turns_async(&turns, state.tokenizer.clone()).await {
        Ok(plan) => plan,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e.to_string()),
    };

    let format_key = canonical_format_key(
        req.tools.as_deref(),
        req.tool_choice.as_ref(),
        req.response_format.as_ref(),
    );
    let vocab_fingerprint = state.tokenizer.vocab_fingerprint();
    let req_hash = canonical_request_hash(
        &base_model,
        adapter_id.as_deref(),
        vocab_fingerprint,
        max_tokens,
        repetition_penalty,
        req.temperature,
        req.seed,
        req.user.as_deref(),
        req.cache_nonce.as_deref(),
        &turns,
        Some(&format_key),
    );
    let scope_hash = semantic_scope_hash(
        &base_model,
        adapter_id.as_deref(),
        vocab_fingerprint,
        max_tokens,
        repetition_penalty,
        req.temperature,
        req.seed,
        req.user.as_deref(),
        req.cache_nonce.as_deref(),
        &turns,
        Some(&format_key),
    );

    let id = completion_id();
    let created = unix_now();
    let receipt_ctx = super::receipts::extract_receipt_context(&state, &headers);
    let bypass_cache = should_bypass_response_cache(&headers);
    let bypass_singleflight = should_bypass_singleflight(&headers);
    let store_in_cache = !has_no_store_directive(&headers);

    let mut semantic_query_emb: Option<Vec<f32>> = None;
    if !bypass_cache {
        // Tier 1: BLAKE3 canonical exact-match LRU cache.
        if let Some(cached) = state.exact_cache.lock().await.get(&req_hash) {
            state.record_cache_hit(CacheHitKind::Exact);
            state.record_active_adapter(cached.active_adapter.as_deref());
            log_completion_telemetry(&cached, CacheHitKind::Exact);
            let receipt = super::receipts::build_completion_receipt(
                &state,
                &receipt_ctx,
                &model,
                &id,
                &cached,
            );
            return if stream {
                cached_sse_response(
                    model,
                    id,
                    created,
                    cached,
                    CacheHitKind::Exact,
                    queue_tier,
                    receipt,
                )
            } else {
                json_completion_response(
                    &model,
                    &id,
                    created,
                    &cached,
                    CacheHitKind::Exact,
                    queue_tier,
                    receipt,
                )
            };
        }

        // Tier 2: Opt-in TurboQuant QJL semantic similarity cache.
        if let Some(threshold) = state.semantic_cache_threshold {
            let query_text = turns.last().map(|(_, c)| c.clone()).unwrap_or_default();
            if let Ok(mut embs) = state.embedder.embed(&[query_text]).await {
                if let Some(emb) = embs.pop() {
                    if let Some(cached) = state
                        .semantic_cache
                        .lock()
                        .await
                        .search(scope_hash, &emb, threshold)
                    {
                        state.record_cache_hit(CacheHitKind::Semantic);
                        state.record_active_adapter(cached.active_adapter.as_deref());
                        log_completion_telemetry(&cached, CacheHitKind::Semantic);
                        let receipt = super::receipts::build_completion_receipt(
                            &state,
                            &receipt_ctx,
                            &model,
                            &id,
                            &cached,
                        );
                        return if stream {
                            cached_sse_response(
                                model,
                                id,
                                created,
                                cached,
                                CacheHitKind::Semantic,
                                queue_tier,
                                receipt,
                            )
                        } else {
                            json_completion_response(
                                &model,
                                &id,
                                created,
                                &cached,
                                CacheHitKind::Semantic,
                                queue_tier,
                                receipt,
                            )
                        };
                    }
                    semantic_query_emb = Some(emb);
                }
            }
        }
    }

    state.record_cache_hit(CacheHitKind::None);
    state.record_active_adapter(adapter_id.as_deref());

    // Tier 3: Singleflight request coalescing for N concurrent identical callers.
    let (call, is_leader, coalesced) = if bypass_singleflight {
        (InFlightCall::new(), true, false)
    } else {
        match state.singleflight.acquire(req_hash).await {
            AcquireOutcome::Leader(call) => (call, true, true),
            AcquireOutcome::Follower(call) => (call, false, true),
        }
    };
    call.add_waiter();
    let waiter = WaiterGuard { call: call.clone() };

    if is_leader {
        spawn_singleflight_leader(
            state.clone(),
            call.clone(),
            req_hash,
            scope_hash,
            vocab_fingerprint,
            adapter_id,
            plan.prompt_tokens,
            plan.stop_ids,
            max_tokens,
            repetition_penalty,
            turns,
            semantic_query_emb,
            queue_tier,
            resolution,
            coalesced,
            store_in_cache,
        );
    }

    if stream {
        let (tx, rx) = mpsc::unbounded_channel::<
            std::result::Result<axum::response::sse::Event, Infallible>,
        >();
        let chunk_ctx = StreamChunkContext {
            model,
            id,
            created,
            queue_tier,
            receipt_builder: receipt_ctx
                .include_receipt
                .then(|| (state.clone(), receipt_ctx.clone())),
        };
        let task = spawn_sse_follower(call, chunk_ctx, tx);
        let guarded = CancelOnDropStream {
            inner: stream::wrappers::UnboundedReceiverStream::new(rx),
            _waiter: waiter,
            task: Some(task),
        };
        let (pre_stage_hops, pre_cross_host_hops) = state
            .pinned_route
            .lock()
            .ok()
            .and_then(|g| {
                g.pinned_route().map(|route| {
                    let cross = route
                        .windows(2)
                        .filter(|pair| {
                            super::dashboard_metrics::extract_host_ip(&pair[0].listen_addr)
                                != super::dashboard_metrics::extract_host_ip(&pair[1].listen_addr)
                        })
                        .count();
                    (Some(route.len()), Some(cross))
                })
            })
            .unwrap_or((None, None));
        let mut resp = Sse::new(guarded)
            .keep_alive(
                KeepAlive::new()
                    .interval(Duration::from_secs(15))
                    .text("keep-alive"),
            )
            .into_response();
        attach_harmony_headers(
            &mut resp,
            CacheHitKind::None,
            pre_stage_hops,
            pre_cross_host_hops,
            state.client_cfg.wire_quant_mode.canonical_wire_label(),
            true,
        );
        return resp;
    }

    let outcome = await_call_result(&call).await;
    drop(waiter);
    match outcome {
        Ok(c) => {
            let receipt =
                super::receipts::build_completion_receipt(&state, &receipt_ctx, &model, &id, &c);
            json_completion_response(
                &model,
                &id,
                created,
                &c,
                CacheHitKind::None,
                queue_tier,
                receipt,
            )
        }
        Err(e) if e.unavailable => target_unavailable_response(&state.client(), anyhow!(e.message)),
        Err(e) => error_response(StatusCode::BAD_GATEWAY, e.message),
    }
}

fn extract_message_text(msg: &ChatMessage) -> String {
    let mut parts_text = match &msg.content {
        Some(Value::String(s)) => s.trim().to_string(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    };
    if parts_text.is_empty() {
        if let Some(calls) = &msg.tool_calls {
            if let Ok(serialized) = serde_json::to_string(calls) {
                parts_text = serialized;
            }
        }
    }
    if msg.role.trim().eq_ignore_ascii_case("tool") {
        if let Some(name) = msg.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            return format!("[tool:{name}] {parts_text}");
        }
    }
    parts_text
}

fn canonical_chat_role(role: &str) -> String {
    match role.trim().to_ascii_lowercase().as_str() {
        "system" => "system".to_string(),
        "assistant" => "assistant".to_string(),
        "tool" => "tool".to_string(),
        _ => "user".to_string(),
    }
}

fn normalized_turns(messages: &[ChatMessage]) -> Vec<(String, String)> {
    messages
        .iter()
        .filter_map(|m| {
            let content = extract_message_text(m);
            if content.trim().is_empty() {
                None
            } else {
                Some((canonical_chat_role(&m.role), content))
            }
        })
        .collect()
}

pub(crate) async fn prompt_from_messages(
    messages: &[ChatMessage],
    tokenizer: Arc<dyn SwarmTokenizer>,
) -> Result<PromptPlan> {
    let turns = normalized_turns(messages);
    prompt_from_turns_async(&turns, tokenizer).await
}

async fn prompt_from_turns_async(
    turns: &[(String, String)],
    tokenizer: Arc<dyn SwarmTokenizer>,
) -> Result<PromptPlan> {
    if turns.is_empty() {
        bail!("request must include at least one non-empty message");
    }

    let stop_ids = tokenizer.stop_token_ids();
    let owned_turns = turns.to_vec();
    let prompt_tokens = tokio::task::spawn_blocking(move || {
        prompt_tokens_from_turns(&owned_turns, tokenizer.as_ref())
    })
    .await
    .context("tokenizer prompt planning task panicked")??;

    Ok(PromptPlan {
        prompt_tokens,
        stop_ids,
    })
}

fn prompt_tokens_from_turns(
    turns: &[(String, String)],
    tokenizer: &dyn SwarmTokenizer,
) -> Result<Vec<u32>> {
    fn encode(tokenizer: &dyn SwarmTokenizer, text: &str) -> Result<Vec<u32>> {
        tokenizer
            .encode(text)
            .map_err(|e| anyhow!("tokenizer encode failed for {text:?}: {e}"))
    }

    fn encode_untrusted(tokenizer: &dyn SwarmTokenizer, text: &str) -> Result<Vec<u32>> {
        tokenizer
            .encode_untrusted(text)
            .map_err(|e| anyhow!("tokenizer encode_untrusted failed: {e}"))
    }

    fn encode_single_special(tokenizer: &dyn SwarmTokenizer, token: &str) -> Result<u32> {
        let ids = encode(tokenizer, token)?;
        if ids.len() != 1 {
            bail!(
                "{token} must encode as one special token id, got {} ids",
                ids.len()
            );
        }
        Ok(ids[0])
    }

    match tokenizer.chat_prompt_format() {
        ChatPromptFormat::ChatMl => {
            let im_start = encode_single_special(tokenizer, "<|im_start|>")?;
            let im_end = encode_single_special(tokenizer, "<|im_end|>")?;
            let newline = encode(tokenizer, "\n")?;
            let mut out = Vec::new();
            for (role, content) in turns {
                out.push(im_start);
                out.extend(encode_untrusted(tokenizer, role)?);
                out.extend(newline.iter().copied());
                out.extend(encode_untrusted(tokenizer, content)?);
                out.push(im_end);
                out.extend(newline.iter().copied());
            }
            out.push(im_start);
            out.extend(encode(tokenizer, "assistant")?);
            out.extend(newline);
            Ok(out)
        }
        ChatPromptFormat::Llama3 => {
            let begin = encode_single_special(tokenizer, "<|begin_of_text|>")?;
            let start = encode_single_special(tokenizer, "<|start_header_id|>")?;
            let end = encode_single_special(tokenizer, "<|end_header_id|>")?;
            let eot = encode_single_special(tokenizer, "<|eot_id|>")?;
            let two_newlines = encode(tokenizer, "\n\n")?;
            let mut out = vec![begin];
            for (role, content) in turns {
                out.push(start);
                out.extend(encode_untrusted(tokenizer, role)?);
                out.push(end);
                out.extend(two_newlines.iter().copied());
                out.extend(encode_untrusted(tokenizer, content)?);
                out.push(eot);
            }
            out.push(start);
            out.extend(encode(tokenizer, "assistant")?);
            out.push(end);
            out.extend(two_newlines);
            Ok(out)
        }
        ChatPromptFormat::Plain => {
            let mut lines: Vec<String> = Vec::with_capacity(turns.len() + 1);
            for (role, content) in turns {
                let label = match role.as_str() {
                    "user" => "User",
                    "assistant" => "Assistant",
                    "system" => "System",
                    _ => "User",
                };
                let safe_content = compute_plane::sanitize_chat_control_tokens(content);
                lines.push(format!("{label}: {safe_content}"));
            }
            lines.push("Assistant: ".to_string());
            encode_untrusted(tokenizer, &lines.join("\n"))
        }
    }
}

fn stop_index(tokens: &[u32], stop_ids: &[u32]) -> Option<usize> {
    if stop_ids.is_empty() {
        return None;
    }
    tokens.iter().position(|id| stop_ids.contains(id))
}

pub(crate) fn truncate_at_stop(tokens: &mut Vec<u32>, stop_ids: &[u32]) {
    if let Some(idx) = stop_index(tokens, stop_ids) {
        tokens.truncate(idx);
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_singleflight_leader(
    state: HttpApiState,
    call: Arc<InFlightCall>,
    req_hash: [u8; 32],
    scope_hash: [u8; 32],
    vocab_fingerprint: u64,
    adapter_id: Option<String>,
    prompt_tokens: Vec<u32>,
    stop_ids: Vec<u32>,
    max_tokens: u32,
    repetition_penalty: f32,
    turns: Vec<(String, String)>,
    mut semantic_query_emb: Option<Vec<f32>>,
    queue_tier: QueueTier,
    resolution: ToolPromptResolution,
    coalesced: bool,
    store_in_cache: bool,
) {
    tokio::spawn(async move {
        let cancel_target: Arc<std::sync::Mutex<Option<Arc<crate::client::ActiveSessionHandle>>>> =
            Arc::new(std::sync::Mutex::new(None));
        let run = execute_swarm_generation(
            &state,
            vocab_fingerprint,
            adapter_id.as_deref(),
            &prompt_tokens,
            &stop_ids,
            max_tokens,
            repetition_penalty,
            &call,
            &cancel_target,
            queue_tier,
            &resolution,
        );
        tokio::select! {
            res = run => {
                match res {
                    Ok(completion) => {
                        state.record_generation_telemetry(&completion);
                        log_completion_telemetry(&completion, CacheHitKind::None);
                        if store_in_cache {
                            state
                                .exact_cache
                                .lock()
                                .await
                                .insert(req_hash, completion.clone());
                            if state.semantic_cache_threshold.is_some() {
                                if semantic_query_emb.is_none() {
                                    let q = turns.last().map(|(_, c)| c.clone()).unwrap_or_default();
                                    if let Ok(mut embs) = state.embedder.embed(&[q]).await {
                                        semantic_query_emb = embs.pop();
                                    }
                                }
                                if let Some(emb) = semantic_query_emb {
                                    state.semantic_cache.lock().await.insert(
                                        scope_hash,
                                        &emb,
                                        completion.clone(),
                                    );
                                }
                            }
                        }
                        if coalesced {
                            state.singleflight.finish(&req_hash, &call).await;
                        }
                        call.complete(Ok(completion));
                    }
                    Err(err) => {
                        if coalesced {
                            state.singleflight.finish(&req_hash, &call).await;
                        }
                        call.complete(Err(err));
                    }
                }
            }
            _ = call.wait_all_gone() => {
                if coalesced {
                    state.singleflight.finish(&req_hash, &call).await;
                }
                let maybe_handle = cancel_target
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
                if let Some(handle) = maybe_handle {
                    if let Some((target, sessions)) = handle.take_for_cancel() {
                        for session_id in sessions {
                            state.client().broadcast_cancel(&target, session_id).await;
                        }
                    }
                }
                call.complete(Err(SingleflightError {
                    unavailable: false,
                    message: "cancelled after all subscribers disconnected".to_string(),
                }));
            }
        }
    });
}

struct StreamTokenEmitter<'a> {
    tokenizer: &'a dyn SwarmTokenizer,
    stop_ids: &'a [u32],
    call: Option<&'a InFlightCall>,
    streamed_ids: Vec<u32>,
    emitted_text: String,
    hit_stop: bool,
}

impl StreamTokenEmitter<'_> {
    fn reset(&mut self) {
        self.streamed_ids.clear();
        self.emitted_text.clear();
        self.hit_stop = false;
    }

    fn push(&mut self, committed: &[u32]) {
        if self.hit_stop {
            return;
        }
        for &tok in committed {
            if self.stop_ids.contains(&tok) {
                self.hit_stop = true;
                break;
            }
            self.streamed_ids.push(tok);
        }
        if let Ok(full_text) = self.tokenizer.decode(&self.streamed_ids) {
            let trimmed = full_text.trim_start();
            if trimmed.len() > self.emitted_text.len()
                && trimmed.is_char_boundary(self.emitted_text.len())
            {
                let delta = &trimmed[self.emitted_text.len()..];
                if !delta.is_empty() {
                    if let Some(call) = self.call {
                        call.push_delta(delta.to_string());
                    }
                    self.emitted_text = trimmed.to_string();
                }
            }
        }
    }
}

pub(super) async fn complete_once(
    state: &HttpApiState,
    target: &GenerationTarget,
    prompt_tokens: &[u32],
    stop_ids: &[u32],
    max_tokens: u32,
    repetition_penalty: f32,
) -> Result<CachedCompletion> {
    let cancel_target = Arc::new(std::sync::Mutex::new(None));
    let resolution = ToolPromptResolution::default();
    let reused = {
        let mut cache = state.prefix_sessions.lock().await;
        cache.checkout_best_match(state.tokenizer.vocab_fingerprint(), None, prompt_tokens)
    };
    execute_swarm_generation_on_target(
        state,
        target,
        state.tokenizer.vocab_fingerprint(),
        None,
        prompt_tokens,
        stop_ids,
        max_tokens,
        repetition_penalty,
        None,
        &cancel_target,
        &resolution,
        reused,
        0.0,
    )
    .await
    .map_err(|e| anyhow!(e.message))
}

#[allow(clippy::too_many_arguments)]
async fn execute_swarm_generation(
    state: &HttpApiState,
    vocab_fingerprint: u64,
    adapter_id: Option<&str>,
    prompt_tokens: &[u32],
    stop_ids: &[u32],
    max_tokens: u32,
    repetition_penalty: f32,
    call: &InFlightCall,
    cancel_target: &Arc<std::sync::Mutex<Option<Arc<crate::client::ActiveSessionHandle>>>>,
    queue_tier: QueueTier,
    resolution: &ToolPromptResolution,
) -> std::result::Result<CachedCompletion, SingleflightError> {
    if prompt_tokens.is_empty() {
        return Err(SingleflightError {
            unavailable: false,
            message: "tokenizer produced an empty prompt".to_string(),
        });
    }

    let queue_started = std::time::Instant::now();
    let _permit = state
        .scheduler
        .acquire(queue_tier == QueueTier::Contributor)
        .await;
    let queue_wait_ms = queue_started.elapsed().as_secs_f64() * 1000.0;
    let client = state.client_for_generation_with_options(
        repetition_penalty,
        stop_ids,
        adapter_id,
        resolution.grammar.clone(),
        prompt_tokens.len() as u32,
    );
    let checked_out = {
        let mut cache = state.prefix_sessions.lock().await;
        cache.checkout_best_match(vocab_fingerprint, adapter_id, prompt_tokens)
    };
    let pinned_target = match (&checked_out, client.total_layers()) {
        (Some((_, _, route)), Ok(total_layers)) => resolve_pinned_pipeline_target(
            state,
            route,
            total_layers,
            state.client_cfg.spillover_policy,
        ),
        _ => None,
    };
    let (target, _inflight_guard, reused) = if let Some(target) = pinned_target {
        let guard = client.acquire_inflight_guard(&target);
        (target, guard, checked_out)
    } else {
        let (target, guard) = client
            .wait_for_target_for_prompt_guarded(state.swarm_wait, vocab_fingerprint, prompt_tokens)
            .await
            .map_err(|e| SingleflightError {
                unavailable: true,
                message: format!("{e:#}"),
            })?;
        (target, guard, None)
    };
    execute_swarm_generation_on_target(
        state,
        &target,
        vocab_fingerprint,
        adapter_id,
        prompt_tokens,
        stop_ids,
        max_tokens,
        repetition_penalty,
        Some(call),
        cancel_target,
        resolution,
        reused,
        queue_wait_ms,
    )
    .await
}

/// Resolve a pinned `PrefixSessionCache` route into a [`GenerationTarget::Pipeline`]
/// if every peer in `pinned_route` is still healthy, covers `[0, total_layers)`
/// contiguously, and satisfies `spillover`.
pub(super) fn resolve_pinned_pipeline_target(
    state: &HttpApiState,
    pinned_route: &[protocol::PeerId],
    total_layers: u16,
    spillover: protocol::SpilloverPolicy,
) -> Option<GenerationTarget> {
    if pinned_route.is_empty() || total_layers == 0 {
        return None;
    }
    let healthy_infos = state.net.registry().healthy_infos();
    let mut caps = Vec::with_capacity(pinned_route.len());
    for peer_id in pinned_route {
        let info = healthy_infos
            .iter()
            .find(|info| &info.capability.peer_id == peer_id)?;
        if info.capability.execution_mode != protocol::ExecutionMode::TensorSlice
            || !info.capability.layer_range.is_valid()
        {
            return None;
        }
        caps.push(info.capability.clone());
    }

    let mut cursor = 0u16;
    for cap in &caps {
        if cap.layer_range.start != cursor {
            return None;
        }
        cursor = cap.layer_range.end;
    }
    if cursor != total_layers {
        return None;
    }

    let uses_cpu = caps
        .iter()
        .any(|c| c.compute_class() == protocol::ComputeClass::Cpu);
    if uses_cpu {
        match spillover {
            protocol::SpilloverPolicy::GpuOnly => return None,
            protocol::SpilloverPolicy::GpuPreferred => {
                let gpu_caps: Vec<protocol::PeerCapability> = healthy_infos
                    .iter()
                    .filter(|info| {
                        info.capability.execution_mode == protocol::ExecutionMode::TensorSlice
                            && info.capability.layer_range.is_valid()
                            && info.capability.compute_class() == protocol::ComputeClass::Gpu
                    })
                    .map(|info| info.capability.clone())
                    .collect();
                if can_cover_layers(&gpu_caps, total_layers) {
                    return None;
                }
            }
            protocol::SpilloverPolicy::AllowCpuHotPath => {}
        }
    }

    Some(GenerationTarget::Pipeline(caps))
}

fn can_cover_layers(caps: &[protocol::PeerCapability], total_layers: u16) -> bool {
    let mut cursor = 0u16;
    while cursor < total_layers {
        let next_end = caps
            .iter()
            .filter(|c| c.layer_range.start <= cursor && c.layer_range.end > cursor)
            .map(|c| c.layer_range.end)
            .max();
        match next_end {
            Some(end) if end > cursor => cursor = end,
            _ => return false,
        }
    }
    true
}

fn target_peer_ids(target: &GenerationTarget) -> Vec<protocol::PeerId> {
    match target {
        GenerationTarget::Pipeline(route) => route.iter().map(|p| p.peer_id.clone()).collect(),
        GenerationTarget::WholeModel(peer) => vec![peer.peer_id.clone()],
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_swarm_generation_on_target(
    state: &HttpApiState,
    target: &GenerationTarget,
    vocab_fingerprint: u64,
    adapter_id: Option<&str>,
    prompt_tokens: &[u32],
    stop_ids: &[u32],
    max_tokens: u32,
    repetition_penalty: f32,
    call: Option<&InFlightCall>,
    cancel_target: &Arc<std::sync::Mutex<Option<Arc<crate::client::ActiveSessionHandle>>>>,
    resolution: &ToolPromptResolution,
    reused: Option<(SessionId, usize, Vec<protocol::PeerId>)>,
    queue_wait_ms: f64,
) -> std::result::Result<CachedCompletion, SingleflightError> {
    if prompt_tokens.is_empty() {
        return Err(SingleflightError {
            unavailable: false,
            message: "tokenizer produced an empty prompt".to_string(),
        });
    }

    let client = state.client_for_generation_with_options(
        repetition_penalty,
        stop_ids,
        adapter_id,
        resolution.grammar.clone(),
        prompt_tokens.len() as u32,
    );
    let active_drafter: Arc<dyn DraftGenerator> = if let Some(ref g) = resolution.grammar {
        let constrained = GrammarConstrainedDrafter::new(
            state.drafter.clone(),
            g.clone(),
            state.tokenizer.clone(),
            prompt_tokens.len(),
        )
        .map_err(|msg| SingleflightError {
            unavailable: false,
            message: msg,
        })?;
        Arc::new(constrained)
    } else {
        state.drafter.clone()
    };

    let mut used_session = reused
        .as_ref()
        .map_or_else(|| SessionId(session_seed()), |(sid, _, _)| *sid);
    let session_handle = Arc::new(crate::client::ActiveSessionHandle::new(
        target.clone(),
        used_session,
    ));
    if let Ok(mut guard) = cancel_target.lock() {
        *guard = Some(session_handle.clone());
    }

    let mut emitter = StreamTokenEmitter {
        tokenizer: state.tokenizer.as_ref(),
        stop_ids,
        call,
        streamed_ids: Vec::new(),
        emitted_text: String::new(),
        hit_stop: false,
    };

    let emit_content_deltas = call.is_some() && !resolution.suppress_content_deltas;
    let report = if let Some((session_id, cached_prefix_tokens, _pinned_route)) = reused {
        let mut emit_reused = |committed: &[u32]| emitter.push(committed);
        match client
            .generate_with_commit_hook_and_cached_prefix_tracked(
                target,
                session_id,
                prompt_tokens,
                cached_prefix_tokens,
                max_tokens,
                active_drafter.as_ref(),
                emit_content_deltas.then_some(&mut emit_reused as &mut (dyn FnMut(&[u32]) + Send)),
                Some(session_handle.clone()),
            )
            .await
        {
            Ok(report) => report,
            Err(reuse_err) => {
                warn!(error = %reuse_err, "reused KV session failed; retrying with a fresh session");
                used_session = SessionId(session_seed());
                session_handle.rotate_session(used_session);
                emitter.reset();
                let mut emit_fresh = |committed: &[u32]| emitter.push(committed);
                client
                    .generate_with_commit_hook_and_cached_prefix_tracked(
                        target,
                        used_session,
                        prompt_tokens,
                        0,
                        max_tokens,
                        active_drafter.as_ref(),
                        emit_content_deltas
                            .then_some(&mut emit_fresh as &mut (dyn FnMut(&[u32]) + Send)),
                        Some(session_handle.clone()),
                    )
                    .await
                    .map_err(|e| SingleflightError {
                        unavailable: false,
                        message: format!("generation failed after KV reuse fallback: {e:#}"),
                    })?
            }
        }
    } else {
        let mut emit_fresh = |committed: &[u32]| emitter.push(committed);
        client
            .generate_with_commit_hook_and_cached_prefix_tracked(
                target,
                used_session,
                prompt_tokens,
                0,
                max_tokens,
                active_drafter.as_ref(),
                emit_content_deltas.then_some(&mut emit_fresh as &mut (dyn FnMut(&[u32]) + Send)),
                Some(session_handle.clone()),
            )
            .await
            .map_err(|e| SingleflightError {
                unavailable: false,
                message: format!("generation failed: {e:#}"),
            })?
    };

    if report.tokens.is_empty() {
        if let GenerationTarget::WholeModel(peer) = target {
            return Err(SingleflightError {
                unavailable: false,
                message: format!("peer {} produced no tokens", peer.peer_id),
            });
        }
    }
    state
        .failovers_total
        .fetch_add(report.failovers.len() as u64, Ordering::Relaxed);

    let mut cached_prefix = prompt_tokens.to_vec();
    cached_prefix.extend(report.tokens.iter().copied());
    if !cached_prefix.is_empty() {
        cached_prefix.pop();
        let route_peer_ids = target_peer_ids(target);
        let mut cache = state.prefix_sessions.lock().await;
        cache.remember(
            vocab_fingerprint,
            adapter_id.map(str::to_string),
            cached_prefix,
            used_session,
            route_peer_ids,
        );
    }

    let tokenizer = state.tokenizer.clone();
    let mut ids = report.tokens.clone();
    truncate_at_stop(&mut ids, stop_ids);
    let tokens_generated = ids.len();
    let text = tokio::task::spawn_blocking(move || tokenizer.decode(&ids))
        .await
        .map_err(|e| SingleflightError {
            unavailable: false,
            message: format!("tokenizer decode task panicked: {e}"),
        })?
        .map_err(|e| SingleflightError {
            unavailable: false,
            message: e.to_string(),
        })?;
    let kv_stats = if let Some(h) = &state.local_handler {
        h.kv_memory_stats().await
    } else {
        KvMemoryStats::default()
    };

    state.record_early_exit(report.early_exits, report.last_early_exit_layer);
    state.record_active_adapter(adapter_id);

    let trimmed_text = text.trim().to_string();
    let tool_calls = if resolution.tool_mode_active {
        extract_tool_calls(
            &trimmed_text,
            &resolution.allowed_tools,
            resolution.forced_tool_name.as_deref(),
        )
    } else {
        None
    };

    let wire_quant = if report.wire_quant_used.is_empty() {
        state.client_cfg.wire_quant_mode.canonical_wire_label()
    } else {
        report.wire_quant_used
    };
    let stages = report
        .stage_metrics
        .iter()
        .map(|s| StageTelemetrySummary {
            peer_id: s.peer_id.clone(),
            layer_range: format!("[{}..{})", s.layer_range.start, s.layer_range.end),
            compute_ms: s.compute_ms,
            network_rtt_ms: s.network_rtt_ms,
            forwards: s.forwards,
            wire_dtype: s.wire_dtype.map(|d| d.as_str().to_string()),
            wire_bytes: s.wire_bytes,
            compute_class: match s.compute_class {
                protocol::ComputeClass::Gpu => "gpu".to_string(),
                protocol::ComputeClass::Cpu => "cpu".to_string(),
            },
            host_ip: s.host_ip.clone(),
            retransmits: s.retransmits,
            loss_rate: s.loss_rate,
            effective_mtu: s.effective_mtu,
            offload_h2d_ms: s.offload_h2d_ms,
            ram_offloaded_layers: s.ram_offloaded_layers,
        })
        .collect();

    Ok(CachedCompletion {
        text: trimmed_text,
        prompt_tokens: prompt_tokens.len(),
        tokens_generated,
        ttft_ms: report.ttft.as_secs_f64() * 1000.0,
        total_latency_ms: report.elapsed.as_secs_f64() * 1000.0,
        compute_latency_ms: report.total_compute_ms,
        network_latency_ms: report.total_network_ms,
        tokens_per_second: report.tokens_per_sec(),
        acceptance_rate: report.acceptance_rate(),
        stage_hops: report.stages,
        cross_host_hops: report.cross_host_hops,
        wire_quant,
        wire_bytes: report.activation_bytes_wire,
        stages,
        kv_quant_mode: state.client_cfg.kv_quant.as_str(),
        kv_compression_ratio: kv_stats.compression_ratio(),
        early_exit_layer: report.last_early_exit_layer,
        active_adapter: adapter_id.map(str::to_string),
        rag_route_peers: Vec::new(),
        tool_calls,
        proposed_draft_tokens: report.proposed_draft_tokens,
        accepted_draft_tokens: report.accepted_draft_tokens,
        draft_steps: report.draft_steps,
        draft_bypassed_steps: report.draft_bypassed_steps,
        hop_amortization_ratio: report.hop_amortization_ratio(),
        moe_telemetry: report.moe_telemetry,
        queue_wait_ms,
        recovery_ms: report.recovery_ms,
        recovery_reason: report.recovery_reason,
        replayed_tokens: report.replayed_tokens,
        relay_fallback_used: report.relay_fallback_used,
        prefill_latency_ms: report.prefill_latency_ms,
        decode_latency_ms: report.decode_latency_ms,
        decode_tokens_per_second: report.decode_tokens_per_second,
    })
}
