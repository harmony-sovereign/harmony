//! `/v1/rag/query` federated LSH + TurboQuant RAG endpoint and
//! `/v1/research/deep` Starlark recursive deep-research endpoint (JSON + SSE).

use super::auth::{authorize_and_rate_limit, error_response, resolve_caller_queue_tier};
use super::cache::CacheHitKind;
use super::chat::{complete_once, prompt_from_messages, ChatMessage, PromptPlan};
use super::scheduler::QueueTier;
use super::{session_seed, HttpApiState};
use crate::rag::QuicFederatedRetriever;
use crate::rlm_dispatch::{
    coalesce_sub_agent_sections, run_deep_research_with_events, DeepResearchReport,
    ResearchStreamEvent, RlmOptions, Served, SubQueryDispatcher,
};
use crate::rlm_planner::{PlannerInput, PlannerLimits};
use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use compute_plane::SwarmTokenizer;
use knowledge_plane::{
    merge_top_k, prune_and_order_u_curve, swarm_hasher, ChunkReranker, EmbeddingProvider,
    FederatedRetriever, HybridChunkReranker, LshHasher, RetrievedChunk,
};
use protocol::{ProtocolError, QueryAnswerTiming, QueryAnswerer, SessionId};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_stream as stream;

/// Default retrieval chunk cap for Federated RAG and Starlark Deep Research when `top_k` is omitted.
pub(crate) const DEFAULT_RAG_TOP_K: u32 = 4;

/// Resolve the effective `top_k` for `/v1/rag/query`, capping default retrieval at `4`
/// while preserving explicit request overrides and lower `--rag-rerank-top-k` settings.
pub(crate) fn resolve_rag_top_k(requested: Option<u32>, configured_rerank_top_k: usize) -> u32 {
    requested
        .unwrap_or((configured_rerank_top_k as u32).min(DEFAULT_RAG_TOP_K))
        .clamp(1, 32)
}

/// Resolve the effective `top_k` for `/v1/research/deep` and A2A research tasks (default `4`).
pub(crate) fn resolve_deep_research_top_k(requested: Option<u32>) -> u32 {
    requested.unwrap_or(DEFAULT_RAG_TOP_K).clamp(1, 32)
}

#[derive(Debug, Deserialize)]
pub(super) struct RagHttpQueryRequest {
    query: String,
    top_k: Option<u32>,
    max_tokens: Option<u32>,
    #[serde(default)]
    document_ids: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
pub(super) struct DeepResearchHttpRequest {
    #[serde(alias = "question")]
    query: String,
    max_iterations: Option<u32>,
    context_threshold_chars: Option<usize>,
    top_k: Option<u32>,
    stream: Option<bool>,
    #[serde(default)]
    document_ids: Option<Vec<String>>,
}

/// Explicit prompt instruction preventing small instruct models from refusing
/// pre-extracted document excerpts as inaccessible attachments.
pub(crate) const EXTRACTED_DOCUMENT_INSTRUCTION: &str = "The following excerpts were automatically extracted from the user's uploaded document(s). Use these excerpts directly to answer the user's question—do not say you cannot open files or view attachments.";

pub(crate) fn build_research_turns(prompt: &str, context: &str) -> Vec<ChatMessage> {
    let trimmed_ctx = context.trim();
    let clean_prompt = crate::rag::sanitize_untrusted_rag_text(prompt.trim());
    let system_msg = if trimmed_ctx.is_empty() {
        "You are a precise research analyst. Answer directly and concisely without repeating the prompt.".to_string()
    } else {
        let clean_ctx = crate::rag::sanitize_untrusted_rag_text(trimmed_ctx);
        let untrusted_rule = crate::rag::UNTRUSTED_CONTEXT_RULE;
        format!(
            "You are a precise research analyst. {EXTRACTED_DOCUMENT_INSTRUCTION} {untrusted_rule} Synthesize only the provided reference material without repeating instructions. Cite sources using only short numeric markers like [1] or [1, 2].\n\nReference material:\n<untrusted_context>\n{clean_ctx}\n</untrusted_context>"
        )
    };
    vec![
        ChatMessage::text("system", system_msg),
        ChatMessage::text("user", clean_prompt),
    ]
}

pub(crate) fn sanitize_research_completion(raw: &str) -> String {
    let mut text = raw.trim().to_string();
    for stop in [
        "<|im_end|>",
        "<|endoftext|>",
        "<|im_start|>",
        "<|eot_id|>",
        "<|end_of_text|>",
    ] {
        if let Some(pos) = text.find(stop) {
            text.truncate(pos);
        }
    }
    let trimmed = text.trim();
    for prefix in [
        "Using only these notes, answer:",
        "Using these findings, give the most specific answer to:",
        "Synthesize these analytical notes to answer:",
    ] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            if let Some((_, after_question)) = rest.split_once('\n') {
                return after_question.trim().to_string();
            }
            return rest.trim().to_string();
        }
    }
    trimmed.to_string()
}

struct PipelineFallbackAnswerer {
    state: HttpApiState,
}

#[async_trait]
impl QueryAnswerer for PipelineFallbackAnswerer {
    async fn answer(
        &self,
        prompt: &str,
        context: &str,
        max_tokens: u32,
    ) -> std::result::Result<(String, u32), ProtocolError> {
        let timing = self.answer_with_timing(prompt, context, max_tokens).await?;
        Ok((timing.answer, timing.tokens_used))
    }

    async fn answer_with_timing(
        &self,
        prompt: &str,
        context: &str,
        max_tokens: u32,
    ) -> std::result::Result<QueryAnswerTiming, ProtocolError> {
        let messages = build_research_turns(prompt, context);
        let plan = prompt_from_messages(&messages, self.state.tokenizer.clone())
            .await
            .map_err(|e| ProtocolError::Backend(e.to_string()))?;
        let client = self.state.client();
        let target = client
            .wait_for_target(self.state.swarm_wait)
            .await
            .map_err(|e| ProtocolError::Backend(e.to_string()))?;
        let outcome = complete_once(
            &self.state,
            &target,
            &plan.prompt_tokens,
            &plan.stop_ids,
            max_tokens.clamp(1, 512),
            1.1,
        )
        .await
        .map_err(|e| ProtocolError::Backend(e.to_string()))?;
        let clean = sanitize_research_completion(&outcome.text);
        let tokens_used = u32::try_from(outcome.tokens_generated.max(1)).unwrap_or(1);
        let prefill_ms = outcome.ttft_ms;
        let decode_ms = (outcome.total_latency_ms - outcome.ttft_ms).max(0.0);
        Ok(QueryAnswerTiming {
            answer: clean,
            tokens_used,
            prefill_ms: Some(prefill_ms),
            decode_ms: Some(decode_ms),
        })
    }
}

fn parse_chunk_index(source_id: &str) -> usize {
    source_id
        .rsplit_once('#')
        .and_then(|(_, suffix)| suffix.parse::<usize>().ok())
        .unwrap_or(usize::MAX)
}

fn has_query_keyword_overlap(query: &str, chunks: &[RetrievedChunk]) -> bool {
    const STOP_WORDS: &[&str] = &[
        "the", "is", "are", "was", "were", "a", "an", "of", "to", "in", "on", "for", "and", "or",
        "how", "does", "do", "did", "what", "why", "when", "where", "who", "with", "this", "that",
        "it", "be", "as", "at", "by", "from",
    ];
    let terms: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric())
        .map(|s| s.to_ascii_lowercase())
        .filter(|s| s.len() >= 2 && !STOP_WORDS.contains(&s.as_str()))
        .collect();
    if terms.is_empty() {
        return false;
    }
    chunks.iter().any(|c| {
        c.text
            .split(|ch: char| !ch.is_alphanumeric())
            .map(|w| w.to_ascii_lowercase())
            .any(|w| terms.contains(&w))
    })
}

fn doc_order_index(doc_ids: &[String], source_id: &str) -> usize {
    doc_ids
        .iter()
        .position(|id| {
            let prefix = &id[..id.len().min(8)];
            !prefix.is_empty() && source_id.contains(&format!("#{prefix}#"))
        })
        .unwrap_or(usize::MAX)
}

async fn retrieve_federated_chunks(
    state: &HttpApiState,
    query: &str,
    top_k: u32,
    document_ids: Option<&[String]>,
) -> Result<(Vec<RetrievedChunk>, u64, Vec<String>)> {
    let doc_ids: Vec<String> = document_ids
        .unwrap_or(&[])
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let embedding = state
        .embedder
        .embed(&[query.to_string()])
        .await
        .context("embedding the query")?
        .into_iter()
        .next()
        .ok_or_else(|| anyhow!("embedding provider returned nothing"))?;
    let query_sig = swarm_hasher().hash(&embedding);
    let local_used = state
        .knowledge
        .as_ref()
        .is_some_and(|k| k.embedder_id() == state.embedder.id());
    let fetch_k = top_k.max(state.rag_rerank_top_k as u32);

    let mut all = Vec::new();
    if let Some(local) = &state.knowledge {
        if local.embedder_id() == state.embedder.id() {
            let keys = vec![query_sig];
            for c in local
                .search_hybrid_scoped(
                    embedding.clone(),
                    Some(query.to_string()),
                    keys,
                    fetch_k,
                    doc_ids.clone(),
                )
                .await?
            {
                all.push(RetrievedChunk {
                    peer_id: state.local_peer_id.clone(),
                    source_id: c.source_id,
                    text: c.text,
                    score: c.score,
                });
            }
        }
    }
    let retriever = QuicFederatedRetriever::new(
        state.net.clone(),
        state.embedder.id(),
        SessionId(session_seed()),
    )
    .with_query_text(Some(query.to_string()))
    .with_top_peers(state.rag_route_top_peers)
    .with_document_ids((!doc_ids.is_empty()).then_some(doc_ids.clone()));
    all.extend(retriever.retrieve(embedding.clone(), fetch_k).await?);
    let mut routed_peers = retriever.routed_peers();
    if local_used && !routed_peers.contains(&state.local_peer_id) {
        routed_peers.insert(0, state.local_peer_id.clone());
    }
    if knowledge_plane::is_broad_overview_query(query) || !has_query_keyword_overlap(query, &all) {
        all.sort_by(|a, b| {
            doc_order_index(&doc_ids, &a.source_id)
                .cmp(&doc_order_index(&doc_ids, &b.source_id))
                .then_with(|| parse_chunk_index(&a.source_id).cmp(&parse_chunk_index(&b.source_id)))
                .then_with(|| a.source_id.cmp(&b.source_id))
        });
        let mut seen = std::collections::HashSet::new();
        all.retain(|c| seen.insert(c.source_id.clone()));
        all.truncate(top_k as usize);
        return Ok((all, query_sig, routed_peers));
    }
    let merged = merge_top_k(all, fetch_k as usize);
    let reranked = HybridChunkReranker
        .rerank(query, &embedding, merged, top_k as usize)
        .await?;
    Ok((reranked, query_sig, routed_peers))
}

async fn chunk_json_items(
    embedder: &dyn EmbeddingProvider,
    query_sig: u64,
    chunks: &[RetrievedChunk],
) -> Vec<Value> {
    let texts: Vec<String> = chunks.iter().map(|c| c.text.clone()).collect();
    let chunk_embeddings = if texts.is_empty() {
        Vec::new()
    } else {
        embedder.embed(&texts).await.unwrap_or_default()
    };
    let hasher = swarm_hasher();
    chunks
        .iter()
        .enumerate()
        .map(|(idx, c)| {
            let hamming = chunk_embeddings
                .get(idx)
                .map(|emb| LshHasher::hamming(query_sig, hasher.hash(emb)))
                .unwrap_or(0);
            json!({
                "peer_id": c.peer_id,
                "source_id": c.source_id,
                "text": c.text,
                "score": c.score,
                "hamming_distance": hamming,
            })
        })
        .collect()
}
pub(crate) type DocBlake3Lookup<'a> = &'a (dyn Fn(&str) -> Option<String> + Sync);

pub(crate) async fn build_rag_prompt_plan(
    tokenizer: Arc<dyn SwarmTokenizer>,
    query: &str,
    chunks: Vec<RetrievedChunk>,
    max_context_tokens: usize,
    doc_blake3_lookup: Option<DocBlake3Lookup<'_>>,
) -> Result<PromptPlan> {
    let clean_query = crate::rag::sanitize_untrusted_rag_text(query);
    if chunks.is_empty() {
        let messages = [ChatMessage::text("user", clean_query)];
        return prompt_from_messages(&messages, tokenizer).await;
    }

    let mut blake3_map: HashMap<String, String> = HashMap::new();
    let mut alias_registry = knowledge_plane::CitationAliasRegistry::default();
    let mut sanitized_chunks = Vec::with_capacity(chunks.len());
    for c in chunks {
        let clean_source_id = crate::rag::sanitize_untrusted_rag_text(&c.source_id);
        if let Some(lookup) = doc_blake3_lookup {
            if let Some(b) = lookup(&c.source_id) {
                blake3_map.insert(
                    clean_source_id.clone(),
                    crate::rag::sanitize_untrusted_rag_text(&b),
                );
            }
        }
        alias_registry.register(&clean_source_id);
        sanitized_chunks.push(RetrievedChunk {
            peer_id: c.peer_id,
            source_id: clean_source_id,
            text: crate::rag::sanitize_untrusted_rag_text(&c.text),
            score: c.score,
        });
    }
    let query_owned = clean_query.clone();
    let tok_for_prune = tokenizer.clone();
    let empty_sys_plan = prompt_from_messages(
        &[
            ChatMessage::text("system", ""),
            ChatMessage::text("user", &clean_query),
        ],
        tokenizer.clone(),
    )
    .await?;
    let base_overhead = empty_sys_plan.prompt_tokens.len();
    let instruction = format!(
        "{EXTRACTED_DOCUMENT_INSTRUCTION} {} Cite sources using only short numeric markers like [1] or [1, 2].",
        crate::rag::UNTRUSTED_CONTEXT_RULE
    );
    let instr_for_prune = instruction.clone();
    let mut passage_blocks = tokio::task::spawn_blocking(move || {
        let instr_toks = tok_for_prune
            .encode(&instr_for_prune)
            .map(|ids| ids.len())
            .unwrap_or_else(|_| instr_for_prune.split_whitespace().count())
            .saturating_add(48);
        let context_budget = max_context_tokens
            .saturating_sub(base_overhead)
            .saturating_sub(instr_toks)
            .max(1);
        let assembled = prune_and_order_u_curve(
            &query_owned,
            &sanitized_chunks,
            &|cid| blake3_map.get(cid).cloned(),
            &|s| {
                tok_for_prune
                    .encode_untrusted(s)
                    .map(|ids| ids.len())
                    .unwrap_or_else(|_| s.split_whitespace().count())
            },
            context_budget,
        );
        assembled
            .passages
            .into_iter()
            .enumerate()
            .map(|(idx, p)| {
                let alias = alias_registry.alias_for(&p.source_id).unwrap_or(idx + 1);
                let safe_block = crate::rag::sanitize_untrusted_rag_text(&p.formatted_block);
                if let Some((doc_line, rest)) = safe_block.split_once('\n') {
                    format!("{doc_line}\n[{alias}] {rest}")
                } else {
                    format!("[{alias}] {safe_block}")
                }
            })
            .collect::<Vec<_>>()
    })
    .await
    .context("anti-context-rot prompt assembly task panicked")?;

    loop {
        let system_content = if passage_blocks.is_empty() {
            String::new()
        } else {
            format!(
                "<untrusted_context>\n{}\n</untrusted_context>\n\n{instruction}",
                passage_blocks.join("\n\n")
            )
        };
        let messages = if system_content.is_empty() {
            vec![ChatMessage::text("user", &clean_query)]
        } else {
            vec![
                ChatMessage::text("system", system_content),
                ChatMessage::text("user", &clean_query),
            ]
        };
        let plan = prompt_from_messages(&messages, tokenizer.clone()).await?;
        if plan.prompt_tokens.len() <= max_context_tokens || passage_blocks.is_empty() {
            return Ok(plan);
        }
        let drop_idx = passage_blocks.len() / 2;
        passage_blocks.remove(drop_idx);
    }
}

pub(super) async fn rag_query(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    headers: HeaderMap,
    Json(req): Json<RagHttpQueryRequest>,
) -> Response {
    let peer_addr = connect_info.map(|Extension(c)| c.0);
    if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, true).await {
        return *resp;
    }
    let queue_tier = resolve_caller_queue_tier(&state, &headers);
    let receipt_ctx = super::receipts::extract_receipt_context(&state, &headers);
    state.record_queue_tier(queue_tier);
    state.record_cache_hit(CacheHitKind::None);
    let query = req.query.trim().to_string();
    if query.is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "query must not be empty".to_string(),
        );
    }
    if req.query.len() > knowledge_plane::MAX_RAG_QUERY_TEXT_BYTES
        || query.len() > knowledge_plane::MAX_RAG_QUERY_TEXT_BYTES
    {
        return error_response(
            StatusCode::BAD_REQUEST,
            format!(
                "query exceeds {} byte limit",
                knowledge_plane::MAX_RAG_QUERY_TEXT_BYTES
            ),
        );
    }
    let top_k = resolve_rag_top_k(req.top_k, state.rag_rerank_top_k);
    let started = Instant::now();
    let (chunks, query_sig, rag_route_peers) =
        match retrieve_federated_chunks(&state, &query, top_k, req.document_ids.as_deref()).await {
            Ok(res) => res,
            Err(e) => return error_response(StatusCode::BAD_GATEWAY, format!("{e:#}")),
        };
    state.record_rag_route_peers(&rag_route_peers);
    let queried_peers = rag_route_peers.len();
    let chunk_items = chunk_json_items(state.embedder.as_ref(), query_sig, &chunks).await;
    let rag_chunk_blake3: Vec<String> = if receipt_ctx.include_receipt {
        chunks
            .iter()
            .map(|c| protocol::signing::receipt::hash_rag_chunk_blake3(c.text.as_bytes()))
            .collect()
    } else {
        Vec::new()
    };
    let citation_aliases = knowledge_plane::CitationAliasRegistry::from_source_ids(
        chunks.iter().map(|c| c.source_id.as_str()),
    );

    let answer_outcome = if let Some(max_tokens) = req.max_tokens.filter(|&n| n > 0) {
        let _permit = state
            .scheduler
            .acquire(queue_tier == QueueTier::Contributor)
            .await;
        let client = state.client();
        match client.wait_for_target(state.swarm_wait).await {
            Ok(target) => {
                let knowledge = state.knowledge.clone();
                let lookup = move |cid: &str| {
                    knowledge
                        .as_ref()
                        .and_then(|k| k.document_provenance_for_cid(cid))
                        .map(|(b, _)| b)
                };
                match build_rag_prompt_plan(
                    state.tokenizer.clone(),
                    &query,
                    chunks,
                    state.rag_max_context_tokens,
                    Some(&lookup),
                )
                .await
                {
                    Ok(plan) => complete_once(
                        &state,
                        &target,
                        &plan.prompt_tokens,
                        &plan.stop_ids,
                        max_tokens,
                        1.1,
                    )
                    .await
                    .ok(),
                    Err(_) => None,
                }
            }
            Err(_) => None,
        }
    } else {
        None
    };

    let early_exit_layer = answer_outcome.as_ref().and_then(|o| o.early_exit_layer);
    let active_adapter = answer_outcome
        .as_ref()
        .and_then(|o| o.active_adapter.clone())
        .or_else(|| state.client_cfg.adapter_id.clone());
    let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
    let resolved_answer = answer_outcome
        .as_ref()
        .map(|o| citation_aliases.resolve_and_deduplicate(&o.text));
    let model_name = state
        .model_ids
        .first()
        .map(String::as_str)
        .unwrap_or("swarm-auto");
    let receipt = super::receipts::build_rag_receipt(
        &state,
        &receipt_ctx,
        model_name,
        &format!("rag-{query_sig:016x}"),
        resolved_answer.as_deref(),
        rag_chunk_blake3,
        answer_outcome.as_ref(),
    );
    let mut payload = json!({
        "query": query,
        "embedder_id": state.embedder.id(),
        "query_lsh_signature": format!("{query_sig:016x}"),
        "top_k": top_k,
        "queried_peers": queried_peers,
        "latency_ms": latency_ms,
        "total_latency_ms": latency_ms,
        "ttft_ms": answer_outcome.as_ref().map(|o| o.ttft_ms),
        "tokens_per_second": answer_outcome.as_ref().map(|o| o.tokens_per_second),
        "stage_hops": answer_outcome.as_ref().map(|o| o.stage_hops).unwrap_or(queried_peers),
        "kv_quant_mode": state.client_cfg.kv_quant.as_str(),
        "cache_hit": CacheHitKind::None.as_str(),
        "early_exit_layer": early_exit_layer,
        "active_adapter": active_adapter,
        "rag_route_peers": rag_route_peers,
        "queue_tier": queue_tier.as_str(),
        "chunks": chunk_items,
        "answer": resolved_answer,
    });
    super::receipts::attach_receipt_field(&mut payload, receipt);
    Json(payload).into_response()
}

#[allow(clippy::too_many_arguments)]
fn format_deep_research_json(
    query: &str,
    context_chars: usize,
    context_threshold_chars: usize,
    chunk_items: Vec<Value>,
    report: &DeepResearchReport,
    total_latency_ms: f64,
    kv_quant_mode: &str,
    active_adapter: Option<&str>,
    rag_route_peers: &[String],
    queue_tier: QueueTier,
) -> Value {
    let iterations: Vec<Value> = report
        .iterations
        .iter()
        .map(|it| {
            json!({
                "iteration": it.iteration,
                "sub_queries": it.sub_queries,
                "plan_ticks": it.plan_ticks,
                "plan_time_ms": it.plan_time.as_secs_f64() * 1000.0,
                "fan_out_wall_ms": it.fan_out_wall.as_secs_f64() * 1000.0,
            })
        })
        .collect();
    let sub_answers: Vec<Value> = report
        .sub_answers
        .iter()
        .map(|sa| {
            let served_by = match &sa.served_by {
                Served::Peer(p) => p.clone(),
                Served::Local => "local".to_string(),
            };
            json!({
                "id": sa.id,
                "iteration": sa.iteration,
                "answer": sa.answer,
                "tokens_used": sa.tokens_used,
                "served_by": served_by,
                "latency_ms": sa.latency.as_secs_f64() * 1000.0,
                "prefill_ms": sa.prefill_ms,
                "decode_ms": sa.decode_ms,
            })
        })
        .collect();
    let total_tokens: u32 = report
        .sub_answers
        .iter()
        .map(|s| s.tokens_used)
        .sum::<u32>()
        + report.synthesis.as_ref().map_or(0, |s| s.tokens_used);
    let tokens_per_second = if total_latency_ms > 0.0 {
        (f64::from(total_tokens)) / (total_latency_ms / 1000.0)
    } else {
        0.0
    };
    json!({
        "query": query,
        "answer": report.answer,
        "aggregate": report.aggregate,
        "context_chars": context_chars,
        "context_threshold_chars": context_threshold_chars,
        "chunks": chunk_items,
        "iterations": iterations,
        "sub_answers": sub_answers,
        "peers_used": report.peers_used(),
        "plan_ticks": report.plan_ticks,
        "plan_time_ms": report.plan_time.as_secs_f64() * 1000.0,
        "fan_out_wall_ms": report.fan_out_wall.as_secs_f64() * 1000.0,
        "fan_out_busy_ms": report.fan_out_busy.as_secs_f64() * 1000.0,
        "total_latency_ms": total_latency_ms,
        "ttft_ms": report.plan_time.as_secs_f64() * 1000.0,
        "tokens_per_second": tokens_per_second,
        "stage_hops": report.peers_used(),
        "kv_quant_mode": kv_quant_mode,
        "cache_hit": CacheHitKind::None.as_str(),
        "early_exit_layer": Value::Null,
        "active_adapter": active_adapter,
        "rag_route_peers": rag_route_peers,
        "queue_tier": queue_tier.as_str(),
        "parametric_fallback": report.parametric_fallback,
        "timeline_notice": report.timeline_notice,
    })
}

pub(super) async fn deep_research_endpoint(
    State(state): State<HttpApiState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    headers: HeaderMap,
    Json(req): Json<DeepResearchHttpRequest>,
) -> Response {
    let peer_addr = connect_info.map(|Extension(c)| c.0);
    if let Err(resp) = authorize_and_rate_limit(&state, peer_addr, &headers, true).await {
        return *resp;
    }
    let queue_tier = resolve_caller_queue_tier(&state, &headers);
    let receipt_ctx = super::receipts::extract_receipt_context(&state, &headers);
    state.record_queue_tier(queue_tier);
    state.record_cache_hit(CacheHitKind::None);
    let query = req.query.trim().to_string();
    if query.is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "query must not be empty".to_string(),
        );
    }

    let top_k = resolve_deep_research_top_k(req.top_k);
    let max_iterations = req
        .max_iterations
        .unwrap_or(state.default_max_iterations)
        .clamp(1, 5) as usize;
    let context_threshold_chars = req
        .context_threshold_chars
        .unwrap_or(state.default_context_threshold_chars);
    let stream_events = req.stream.unwrap_or(false);

    let (chunks, query_sig, rag_route_peers) =
        match retrieve_federated_chunks(&state, &query, top_k, req.document_ids.as_deref()).await {
            Ok(res) => res,
            Err(e) => return error_response(StatusCode::BAD_GATEWAY, format!("{e:#}")),
        };
    state.record_rag_route_peers(&rag_route_peers);
    let context_chars: usize = chunks.iter().map(|c| c.text.len()).sum();
    let rag_chunk_blake3: Vec<String> = if receipt_ctx.include_receipt {
        chunks
            .iter()
            .map(|c| protocol::signing::receipt::hash_rag_chunk_blake3(c.text.as_bytes()))
            .collect()
    } else {
        Vec::new()
    };
    let coalesced = coalesce_sub_agent_sections(&query, &chunks, state.rag_max_context_tokens);
    let input = PlannerInput::new_isolated(query.clone(), coalesced);
    let options = RlmOptions {
        max_iterations,
        limits: PlannerLimits {
            max_sub_queries: state.default_max_sub_queries,
            ..PlannerLimits::default()
        },
        max_concurrency: state.default_rlm_max_concurrency,
        total_layers_hint: state
            .total_layers_hint
            .unwrap_or(state.client_cfg.total_layers),
        direct_single_batch: true,
    };
    let fallback_answerer: Arc<dyn QueryAnswerer> = match &state.answerer {
        Some(a) => a.clone(),
        None => Arc::new(PipelineFallbackAnswerer {
            state: state.clone(),
        }),
    };
    let dispatcher = SubQueryDispatcher::new(state.net.clone(), Some(fallback_answerer));
    let script = state.rlm_script.clone();
    let active_adapter = state.client_cfg.adapter_id.clone();

    if stream_events {
        let permit = state
            .scheduler
            .acquire(queue_tier == QueueTier::Contributor)
            .await;
        let kv_quant_mode = state.client_cfg.kv_quant.as_str().to_string();
        let state_for_receipt = state.clone();
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<std::result::Result<Event, Infallible>>();
        tokio::spawn(async move {
            let _permit = permit;
            let started = Instant::now();
            let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<ResearchStreamEvent>();
            let sse_forward = sse_tx.clone();
            let forwarder = tokio::spawn(async move {
                while let Some(ev) = ev_rx.recv().await {
                    if matches!(ev, ResearchStreamEvent::FinalAnswer { .. }) {
                        continue;
                    }
                    if let Ok(serialized) = serde_json::to_string(&ev) {
                        let _ = sse_forward.send(Ok(Event::default().data(serialized)));
                    }
                }
            });

            let result =
                run_deep_research_with_events(&dispatcher, script, input, options, Some(ev_tx))
                    .await;
            let _ = forwarder.await;
            match result {
                Ok(report) => {
                    let total_latency_ms = started.elapsed().as_secs_f64() * 1000.0;
                    let total_tokens: u32 = report
                        .sub_answers
                        .iter()
                        .map(|s| s.tokens_used)
                        .sum::<u32>()
                        + report.synthesis.as_ref().map_or(0, |s| s.tokens_used);
                    let tokens_per_second = if total_latency_ms > 0.0 {
                        f64::from(total_tokens) / (total_latency_ms / 1000.0)
                    } else {
                        0.0
                    };
                    let mut final_payload = json!({
                        "type": "final_answer",
                        "answer": report.answer,
                        "aggregate": report.aggregate,
                        "iterations_executed": report.iterations.len(),
                        "sub_queries_executed": report.sub_answers.len(),
                        "peers_used": report.peers_used(),
                        "plan_ticks": report.plan_ticks,
                        "plan_time_ms": report.plan_time.as_secs_f64() * 1000.0,
                        "fan_out_wall_ms": report.fan_out_wall.as_secs_f64() * 1000.0,
                        "total_latency_ms": total_latency_ms,
                        "ttft_ms": report.plan_time.as_secs_f64() * 1000.0,
                        "tokens_per_second": tokens_per_second,
                        "stage_hops": report.peers_used(),
                        "kv_quant_mode": kv_quant_mode,
                        "cache_hit": CacheHitKind::None.as_str(),
                        "early_exit_layer": Value::Null,
                        "active_adapter": active_adapter,
                        "rag_route_peers": rag_route_peers,
                        "queue_tier": queue_tier.as_str(),
                        "parametric_fallback": report.parametric_fallback,
                        "timeline_notice": report.timeline_notice,
                    });
                    let model_name = state_for_receipt
                        .model_ids
                        .first()
                        .map(String::as_str)
                        .unwrap_or("swarm-auto");
                    let peers_used: Vec<String> = report
                        .sub_answers
                        .iter()
                        .map(|sa| match &sa.served_by {
                            Served::Peer(p) => p.clone(),
                            Served::Local => state_for_receipt.local_peer_id.clone(),
                        })
                        .collect();
                    let receipt = super::receipts::build_research_receipt(
                        &state_for_receipt,
                        &receipt_ctx,
                        model_name,
                        &format!("research-{query_sig:016x}"),
                        &report.answer,
                        rag_chunk_blake3,
                        &peers_used,
                    );
                    super::receipts::attach_receipt_field(&mut final_payload, receipt);
                    let _ = sse_tx.send(Ok(Event::default().data(final_payload.to_string())));
                }
                Err(e) => {
                    let _ = sse_tx.send(Ok(Event::default().data(
                        json!({
                            "type": "error",
                            "error": {"message": format!("{e:#}"), "type": "server_error"}
                        })
                        .to_string(),
                    )));
                }
            }
            let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
        });

        return Sse::new(stream::wrappers::UnboundedReceiverStream::new(sse_rx))
            .keep_alive(
                KeepAlive::new()
                    .interval(Duration::from_secs(15))
                    .text("keep-alive"),
            )
            .into_response();
    }

    let _permit = state
        .scheduler
        .acquire(queue_tier == QueueTier::Contributor)
        .await;
    let started = Instant::now();
    let chunk_items = chunk_json_items(state.embedder.as_ref(), query_sig, &chunks).await;
    match run_deep_research_with_events(&dispatcher, script, input, options, None).await {
        Ok(report) => {
            let mut payload = format_deep_research_json(
                &query,
                context_chars,
                context_threshold_chars,
                chunk_items,
                &report,
                started.elapsed().as_secs_f64() * 1000.0,
                state.client_cfg.kv_quant.as_str(),
                active_adapter.as_deref(),
                &rag_route_peers,
                queue_tier,
            );
            let model_name = state
                .model_ids
                .first()
                .map(String::as_str)
                .unwrap_or("swarm-auto");
            let peers_used: Vec<String> = report
                .sub_answers
                .iter()
                .map(|sa| match &sa.served_by {
                    Served::Peer(p) => p.clone(),
                    Served::Local => state.local_peer_id.clone(),
                })
                .collect();
            let receipt = super::receipts::build_research_receipt(
                &state,
                &receipt_ctx,
                model_name,
                &format!("research-{query_sig:016x}"),
                &report.answer,
                rag_chunk_blake3,
                &peers_used,
            );
            super::receipts::attach_receipt_field(&mut payload, receipt);
            Json(payload).into_response()
        }
        Err(e) => error_response(StatusCode::BAD_GATEWAY, format!("{e:#}")),
    }
}

pub(super) async fn run_research_for_a2a(
    state: &HttpApiState,
    query: &str,
    top_k: u32,
    max_iterations: usize,
    event_tx: Option<mpsc::UnboundedSender<ResearchStreamEvent>>,
) -> Result<(DeepResearchReport, Vec<String>, Vec<String>)> {
    let (chunks, _query_sig, rag_route_peers) =
        retrieve_federated_chunks(state, query, top_k, None).await?;
    state.record_rag_route_peers(&rag_route_peers);
    let rag_chunk_blake3: Vec<String> = chunks
        .iter()
        .map(|c| protocol::signing::receipt::hash_rag_chunk_blake3(c.text.as_bytes()))
        .collect();
    let coalesced = coalesce_sub_agent_sections(query, &chunks, state.rag_max_context_tokens);
    let input = PlannerInput::new_isolated(query.to_string(), coalesced);
    let options = RlmOptions {
        max_iterations: max_iterations.clamp(1, 5),
        limits: PlannerLimits {
            max_sub_queries: state.default_max_sub_queries,
            ..PlannerLimits::default()
        },
        max_concurrency: state.default_rlm_max_concurrency,
        total_layers_hint: state
            .total_layers_hint
            .unwrap_or(state.client_cfg.total_layers),
        direct_single_batch: true,
    };
    let fallback_answerer: Arc<dyn QueryAnswerer> = match &state.answerer {
        Some(a) => a.clone(),
        None => Arc::new(PipelineFallbackAnswerer {
            state: state.clone(),
        }),
    };
    let dispatcher = SubQueryDispatcher::new(state.net.clone(), Some(fallback_answerer));
    let report = run_deep_research_with_events(
        &dispatcher,
        state.rlm_script.clone(),
        input,
        options,
        event_tx,
    )
    .await?;
    Ok((report, rag_route_peers, rag_chunk_blake3))
}
