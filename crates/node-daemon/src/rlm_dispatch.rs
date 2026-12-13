//! Fan-out of planner sub-queries across the swarm, and the final synthesis.
//!
//! Sub-queries are spread round-robin over the healthy peers that advertise
//! `answers_subqueries` (least loaded first). A failed sub-query is retried
//! once on a different peer, then on this node's own answerer if it has one.
//! This node is deliberately the last resort rather than a round-robin member:
//! the point of the fan-out is to use other people's spare compute.

use crate::handler::MAX_SUBQUERY_CONTEXT_BYTES;
use crate::rlm_planner::{
    self, HistoryEntry, PlannerInput, PlannerLimits, SubQuerySpec, MAX_RLM_ITERATIONS,
};
use anyhow::{anyhow, bail, Context, Result};
use control_plane::ControlPlaneNetwork;
use protocol::{Message, PeerId, QueryAnswerer, SubQueryRequest};
use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, Semaphore};
use tokio::task::JoinSet;
use tracing::{debug, warn};

/// Bound on one remote sub-query; model latency, not network latency.
pub const SUBQUERY_TIMEOUT: Duration = Duration::from_secs(60);
/// Most sub-queries in flight at once.
const MAX_IN_FLIGHT: usize = 32;
/// Minimum target tokens for a distilled sub-agent finding.
pub const SUB_ANSWER_MIN_TOKENS: u32 = 150;
/// Maximum tokens each isolated sub-agent finding may emit (`150..=250` budget).
pub const SUB_ANSWER_TOKENS: u32 = 220;
/// Hard upper token cap enforced on distilled sub-agent findings.
pub const SUB_ANSWER_MAX_TOKENS: u32 = 250;
/// Parametric timeline status message emitted when 0 knowledge chunks match.
pub const ZERO_CHUNK_PARAMETRIC_NOTICE: &str =
    "0 matching knowledge chunks — running parametric synthesis";
/// Tokens the final synthesis may use.
pub const SYNTHESIS_TOKENS: u32 = 512;

/// Prune each retrieved chunk exclusively for its isolated sub-agent and format it
/// with a compact 1-based numeric marker (`[1]`, `[2]`, ...) without raw `filename#hash#chunk` tags.
pub fn isolate_sub_agent_sections(
    question: &str,
    chunks: &[knowledge_plane::RetrievedChunk],
    max_section_tokens: usize,
) -> Vec<(String, String)> {
    let budget = max_section_tokens.max(1);
    let mut aliases = knowledge_plane::CitationAliasRegistry::default();
    chunks
        .iter()
        .map(|chunk| {
            let source_id = crate::rag::sanitize_untrusted_rag_text(chunk.source_id.trim());
            let clean_chunk = knowledge_plane::RetrievedChunk {
                peer_id: chunk.peer_id.clone(),
                source_id: source_id.clone(),
                text: crate::rag::sanitize_untrusted_rag_text(&chunk.text),
                score: chunk.score,
            };
            let alias = aliases.register(&source_id);
            let assembled = knowledge_plane::prune_and_order_u_curve(
                question,
                std::slice::from_ref(&clean_chunk),
                &|_| None,
                &|s| s.split_whitespace().count(),
                budget,
            );
            let raw_block = assembled
                .passages
                .into_iter()
                .next()
                .map(|p| p.formatted_block)
                .unwrap_or_else(|| clean_chunk.text.clone());
            // Strip `[Doc <hash> | <filename>]\n` line so raw hex hashes are not leaked into sub-agent prompts.
            let stripped = raw_block
                .split_once('\n')
                .and_then(|(first, rest)| first.trim().starts_with("[Doc ").then_some(rest))
                .unwrap_or(&raw_block)
                .trim();
            let isolated = if stripped.starts_with("[doc:") {
                format!("{stripped}\n[{alias}]")
            } else {
                knowledge_plane::CitationAliasRegistry::format_prompt_chunk(alias, stripped)
            };
            (
                source_id,
                crate::rag::sanitize_untrusted_rag_text(&isolated),
            )
        })
        .collect()
}

/// Prune retrieved chunks and coalesce adjacent sections into token-budgeted batches up to
/// `max_batch_tokens` (`--rag-max-context-tokens`), preserving every `[filename#chunk]` citation.
pub fn coalesce_sub_agent_sections(
    question: &str,
    chunks: &[knowledge_plane::RetrievedChunk],
    max_batch_tokens: usize,
) -> Vec<(String, String)> {
    let budget = max_batch_tokens.max(1);
    let isolated = isolate_sub_agent_sections(question, chunks, budget);
    if isolated.is_empty() {
        return Vec::new();
    }
    let mut batches: Vec<(Vec<String>, Vec<String>, usize)> = Vec::new();
    for (citation, text) in isolated {
        let tok_est = text.split_whitespace().count().max(1);
        if let Some((cites, parts, cur_tokens)) = batches.last_mut() {
            if *cur_tokens + tok_est <= budget {
                if !citation.is_empty() {
                    cites.push(citation);
                }
                parts.push(text);
                *cur_tokens += tok_est;
                continue;
            }
        }
        let cites = if citation.is_empty() {
            Vec::new()
        } else {
            vec![citation]
        };
        batches.push((cites, vec![text], tok_est));
    }
    batches
        .into_iter()
        .map(|(cites, parts, _)| (cites.join(", "), parts.join("\n\n")))
        .collect()
}

/// Compute the safe concurrent sub-query semaphore size from the cluster's active replicas
/// and optional `--rlm-max-concurrency` override.
pub fn effective_concurrency_limit(
    net: &ControlPlaneNetwork,
    total_layers_hint: u16,
    override_limit: Option<usize>,
) -> usize {
    if let Some(limit) = override_limit {
        return limit.clamp(1, MAX_IN_FLIGHT);
    }
    let subquery_replicas = net.subquery_peers().len();
    if subquery_replicas > 0 {
        return subquery_replicas.clamp(1, MAX_IN_FLIGHT);
    }
    net.healthy_pipeline_replicas(total_layers_hint)
        .clamp(1, MAX_IN_FLIGHT)
}

/// Enforce `<= 250` whitespace/token cap and append `[<source_id>]` citation tag if missing from a non-empty corpus finding.
pub fn finalize_distilled_finding(raw_answer: &str, citation_id: Option<&str>) -> String {
    let trimmed = raw_answer.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let max_words = SUB_ANSWER_MAX_TOKENS as usize;
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    let tag = citation_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| format!("[{s}]"));
    if let Some(tag_str) = tag {
        let cap = words
            .iter()
            .take(max_words)
            .copied()
            .collect::<Vec<_>>()
            .join(" ");
        if cap.contains(&tag_str) {
            return cap;
        }
        let body = words
            .into_iter()
            .take(max_words.saturating_sub(1))
            .collect::<Vec<_>>()
            .join(" ");
        if body.is_empty() {
            tag_str
        } else {
            format!("{body} {tag_str}")
        }
    } else {
        words
            .into_iter()
            .take(max_words)
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Who produced an answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Served {
    Peer(PeerId),
    Local,
}

#[derive(Debug, Clone)]
pub struct SubAnswer {
    /// Index within its iteration's batch (what the placeholders refer to).
    pub id: usize,
    /// Planner iteration that asked it.
    pub iteration: usize,
    pub answer: String,
    pub tokens_used: u32,
    pub served_by: Served,
    pub latency: Duration,
    pub prefill_ms: f64,
    pub decode_ms: f64,
}

/// One planner iteration.
#[derive(Debug, Clone)]
pub struct IterationReport {
    pub iteration: usize,
    pub sub_queries: usize,
    pub plan_ticks: u64,
    pub plan_time: Duration,
    /// Wall-clock time of this iteration's concurrent fan-out.
    pub fan_out_wall: Duration,
}

#[derive(Debug, Clone)]
pub struct DeepResearchReport {
    pub iterations: Vec<IterationReport>,
    /// Starlark ticks over all iterations.
    pub plan_ticks: u64,
    pub plan_time: Duration,
    /// Every sub-query answered, in the order asked.
    pub sub_answers: Vec<SubAnswer>,
    /// The planner's `final_answer` / `result` with the answers substituted in.
    pub aggregate: String,
    /// Final synthesis over the aggregate; `None` when the script opted out
    /// (`synthesize = False`).
    pub synthesis: Option<SubAnswer>,
    /// What the user gets: the synthesis, or the aggregate when not synthesised.
    pub answer: String,
    /// Wall-clock time of all fan-outs.
    pub fan_out_wall: Duration,
    /// Sum of the individual sub-query latencies (what a sequential run costs).
    pub fan_out_busy: Duration,
    /// True when zero knowledge chunks matched and parametric synthesis ran instead.
    pub parametric_fallback: bool,
    /// Optional timeline notice emitted when parametric fallback was triggered.
    pub timeline_notice: Option<String>,
}

impl DeepResearchReport {
    /// Distinct remote peers that answered at least one sub-query.
    pub fn peers_used(&self) -> usize {
        let mut peers: Vec<&PeerId> = self
            .sub_answers
            .iter()
            .filter_map(|a| match &a.served_by {
                Served::Peer(p) => Some(p),
                Served::Local => None,
            })
            .collect();
        peers.sort();
        peers.dedup();
        peers.len()
    }
}

#[derive(Clone)]
pub struct SubQueryDispatcher {
    net: Arc<ControlPlaneNetwork>,
    local: Option<Arc<dyn QueryAnswerer>>,
    next_request: Arc<AtomicU64>,
}

impl SubQueryDispatcher {
    pub fn new(net: Arc<ControlPlaneNetwork>, local: Option<Arc<dyn QueryAnswerer>>) -> Self {
        Self {
            net,
            local,
            next_request: Arc::new(AtomicU64::new(1)),
        }
    }

    async fn ask_peer(
        &self,
        peer: &PeerId,
        spec: &SubQuerySpec,
        max_tokens: u32,
    ) -> Result<(String, u32)> {
        let request_id = self.next_request.fetch_add(1, Ordering::Relaxed);
        let request = Message::SubQueryRequest(SubQueryRequest {
            request_id,
            sub_prompt: spec.question.clone(),
            context_slice: spec.chunk.clone(),
            max_tokens,
        });
        match self
            .net
            .transport()
            .request_with_timeout(peer, &request, SUBQUERY_TIMEOUT)
            .await?
        {
            Message::SubQueryResponse(r) if r.request_id == request_id => {
                Ok((r.answer, r.tokens_used))
            }
            other => bail!("peer answered a sub-query with {:?}", other.message_type()),
        }
    }

    /// Answer one sub-query: preferred peer, one other peer, then local.
    async fn answer(
        &self,
        spec: &SubQuerySpec,
        peers: &[PeerId],
        preferred: usize,
        max_tokens: u32,
    ) -> Result<SubAnswer> {
        let started = Instant::now();
        let mut last_error = anyhow!("no peer in the swarm answers sub-queries");
        for attempt in 0..peers.len().min(2) {
            let peer = &peers[(preferred + attempt) % peers.len()];
            match self.ask_peer(peer, spec, max_tokens).await {
                Ok((answer, tokens_used)) => {
                    let latency = started.elapsed();
                    let total_ms = latency.as_secs_f64() * 1000.0;
                    return Ok(SubAnswer {
                        id: spec.id,
                        iteration: 0,
                        answer,
                        tokens_used,
                        served_by: Served::Peer(peer.clone()),
                        latency,
                        prefill_ms: 0.0,
                        decode_ms: total_ms,
                    });
                }
                Err(e) => {
                    warn!(sub_query = spec.id, peer = %short(peer), error = %format!("{e:#}"), "sub-query failed; trying another answerer");
                    last_error = e;
                }
            }
        }
        match &self.local {
            Some(local) => {
                let timing = local
                    .answer_with_timing(&spec.question, &spec.chunk, max_tokens)
                    .await
                    .context("local sub-query answerer failed")?;
                let latency = started.elapsed();
                let total_ms = latency.as_secs_f64() * 1000.0;
                let prefill_ms = timing.prefill_ms.unwrap_or(0.0);
                let decode_ms = timing
                    .decode_ms
                    .unwrap_or_else(|| (total_ms - prefill_ms).max(0.0));
                Ok(SubAnswer {
                    id: spec.id,
                    iteration: 0,
                    answer: timing.answer,
                    tokens_used: timing.tokens_used,
                    served_by: Served::Local,
                    latency,
                    prefill_ms,
                    decode_ms,
                })
            }
            None => Err(last_error.context(format!(
                "sub-query {} could not be answered and this node has no local runtime",
                spec.id
            ))),
        }
    }

    /// Run every sub-query concurrently up to `max_concurrency`. Answers come back in id order.
    pub async fn dispatch_bounded(
        &self,
        specs: &[SubQuerySpec],
        max_concurrency: usize,
    ) -> Result<Vec<SubAnswer>> {
        let peers: Vec<PeerId> = self
            .net
            .subquery_peers()
            .into_iter()
            .map(|p| p.peer_id)
            .collect();
        if peers.is_empty() && self.local.is_none() && !specs.is_empty() {
            bail!(
                "no node in the swarm answers sub-queries (they need a mock, llama-server or \
                 Ollama node), and this node has no --local-runtime-url"
            );
        }
        let permits = Arc::new(Semaphore::new(max_concurrency.clamp(1, MAX_IN_FLIGHT)));
        let this = Arc::new(self.clone());
        let peers = Arc::new(peers);

        let mut tasks = JoinSet::new();
        for (i, spec) in specs.iter().cloned().enumerate() {
            let (this, peers, permits) = (this.clone(), peers.clone(), permits.clone());
            tasks.spawn(async move {
                let _permit = permits.acquire().await.map_err(|e| anyhow!("{e}"))?;
                this.answer(&spec, &peers, i, SUB_ANSWER_TOKENS).await
            });
        }
        let mut answers = Vec::with_capacity(specs.len());
        while let Some(done) = tasks.join_next().await {
            answers.push(done.context("sub-query task panicked")??);
        }
        answers.sort_by_key(|a| a.id);
        debug!(
            count = answers.len(),
            max_concurrency, "sub-queries answered"
        );
        Ok(answers)
    }

    /// Run every sub-query concurrently, automatically bounded to active replicas.
    pub async fn dispatch(&self, specs: &[SubQuerySpec]) -> Result<Vec<SubAnswer>> {
        let limit = effective_concurrency_limit(&self.net, 0, None);
        self.dispatch_bounded(specs, limit).await
    }

    /// Final leaf call: answer `question` from the aggregated notes. Not
    /// counted against the planner's sub-query budget.
    pub async fn synthesize(&self, question: &str, aggregate: &str) -> Result<SubAnswer> {
        self.synthesize_with_mode(question, aggregate, false).await
    }

    /// Final leaf synthesis with explicit `parametric_fallback` prompt framing.
    ///
    /// When `parametric_fallback` is `true`, `context_slice` is kept empty so
    /// pipeline/gateway answerers format a clean user turn without a `"Context:"`
    /// block (`"Synthesize these analytical notes to answer: {question}\n\nNotes:\n{aggregate}"`).
    pub async fn synthesize_with_mode(
        &self,
        question: &str,
        aggregate: &str,
        parametric_fallback: bool,
    ) -> Result<SubAnswer> {
        let peers: Vec<PeerId> = self
            .net
            .subquery_peers()
            .into_iter()
            .map(|p| p.peer_id)
            .collect();
        let notes = truncate_utf8(aggregate, MAX_SUBQUERY_CONTEXT_BYTES);
        let spec = if parametric_fallback {
            SubQuerySpec {
                id: usize::MAX,
                chunk: String::new(),
                question: format!(
                    "Synthesize these analytical notes to answer: {question}\n\nNotes:\n{notes}"
                ),
            }
        } else {
            SubQuerySpec {
                id: usize::MAX,
                chunk: notes,
                question: format!("Using only these notes, answer: {question}"),
            }
        };
        self.answer(&spec, &peers, 0, SYNTHESIS_TOKENS).await
    }
}

fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_string()
}

fn short(peer: &str) -> &str {
    &peer[..peer.len().min(8)]
}

/// How a deep-research session may iterate.
#[derive(Debug, Clone)]
pub struct RlmOptions {
    /// Planner iterations, clamped to `1..=`[`MAX_RLM_ITERATIONS`].
    pub max_iterations: usize,
    pub limits: PlannerLimits,
    /// Optional explicit sub-query concurrency cap (`None` auto-sizes to active replicas).
    pub max_concurrency: Option<usize>,
    /// Optional model layer count hint used when auto-sizing pipeline replicas.
    pub total_layers_hint: u16,
    /// When `true` and all retrieved sections coalesce into a single batch, execute one
    /// direct synthesis pass instead of a multi-round Starlark map-reduce loop.
    pub direct_single_batch: bool,
}

impl Default for RlmOptions {
    fn default() -> Self {
        Self {
            max_iterations: 3,
            limits: PlannerLimits::default(),
            max_concurrency: None,
            total_layers_hint: 0,
            direct_single_batch: false,
        }
    }
}

/// Real-time progress event emitted during recursive Starlark deep research.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResearchStreamEvent {
    /// Emitted before `IterationStart` when `chunks.is_empty()` triggers parametric fallback.
    Progress {
        message: String,
        parametric_fallback: bool,
    },
    IterationStart {
        iteration: usize,
        max_iterations: usize,
        sub_queries_planned: usize,
        plan_ticks: u64,
    },
    SubQueryDispatched {
        iteration: usize,
        sub_query_id: usize,
        question: String,
        chunk_preview: String,
    },
    SubQueryCompleted {
        iteration: usize,
        sub_query_id: usize,
        answer: String,
        tokens_used: u32,
        served_by: String,
        latency_ms: f64,
        prefill_ms: f64,
        decode_ms: f64,
    },
    FinalAnswer {
        answer: String,
        aggregate: String,
        iterations_executed: usize,
        sub_queries_executed: usize,
        peers_used: usize,
        plan_ticks: u64,
        plan_time_ms: f64,
        fan_out_wall_ms: f64,
        parametric_fallback: bool,
        timeline_notice: Option<String>,
    },
}

fn served_by_label(served: &Served) -> String {
    match served {
        Served::Peer(peer_id) => peer_id.clone(),
        Served::Local => "local".to_string(),
    }
}

/// Plan with Starlark (off the async runtime), fan each iteration's
/// sub-queries out, feed the answers back as `history`, and repeat until the
/// script finishes or the iteration cap is reached; then synthesise.
pub async fn run_deep_research(
    dispatcher: &SubQueryDispatcher,
    script: String,
    input: PlannerInput,
    options: RlmOptions,
) -> Result<DeepResearchReport> {
    run_deep_research_with_events(dispatcher, script, input, options, None).await
}

/// Like [`run_deep_research`], additionally streaming [`ResearchStreamEvent`]
/// notifications as each Starlark iteration and sub-query completes.
pub async fn run_deep_research_with_events(
    dispatcher: &SubQueryDispatcher,
    script: String,
    input: PlannerInput,
    options: RlmOptions,
    event_tx: Option<mpsc::UnboundedSender<ResearchStreamEvent>>,
) -> Result<DeepResearchReport> {
    let max_iterations = options.max_iterations.clamp(1, MAX_RLM_ITERATIONS);
    let question = input.question.clone();
    let parametric_fallback = input.sections.is_empty();
    let timeline_notice = parametric_fallback.then(|| ZERO_CHUNK_PARAMETRIC_NOTICE.to_string());
    let mut input = input;
    let mut iterations = Vec::new();
    let mut sub_answers: Vec<SubAnswer> = Vec::new();
    let (mut plan_time, mut fan_out_wall) = (Duration::ZERO, Duration::ZERO);

    if let Some(tx) = &event_tx {
        if let Some(notice) = &timeline_notice {
            let _ = tx.send(ResearchStreamEvent::Progress {
                message: notice.clone(),
                parametric_fallback: true,
            });
        }
    }

    if options.direct_single_batch && !parametric_fallback && input.sections.len() == 1 {
        let single_batch = input.sections[0].clone();
        let citation = input
            .section_citations
            .first()
            .map(String::as_str)
            .filter(|s| !s.is_empty());
        if let Some(tx) = &event_tx {
            let _ = tx.send(ResearchStreamEvent::IterationStart {
                iteration: 0,
                max_iterations: 1,
                sub_queries_planned: 1,
                plan_ticks: 0,
            });
            let _ = tx.send(ResearchStreamEvent::SubQueryDispatched {
                iteration: 0,
                sub_query_id: 0,
                question: question.clone(),
                chunk_preview: truncate_utf8(&single_batch, 160),
            });
        }
        let fan_out = Instant::now();
        let mut synth = dispatcher
            .synthesize_with_mode(&question, &single_batch, false)
            .await?;
        let elapsed = fan_out.elapsed();
        synth.id = 0;
        synth.iteration = 0;
        if let Some(tag) = citation {
            if !synth.answer.trim().is_empty() && !synth.answer.contains('[') {
                synth.answer = format!("{} [{tag}]", synth.answer.trim());
            }
        }
        synth.answer = input
            .citation_aliases
            .resolve_and_deduplicate(&synth.answer);
        if let Some(tx) = &event_tx {
            let _ = tx.send(ResearchStreamEvent::SubQueryCompleted {
                iteration: 0,
                sub_query_id: 0,
                answer: synth.answer.clone(),
                tokens_used: synth.tokens_used,
                served_by: served_by_label(&synth.served_by),
                latency_ms: synth.latency.as_secs_f64() * 1000.0,
                prefill_ms: synth.prefill_ms,
                decode_ms: synth.decode_ms,
            });
        }
        let answer = synth.answer.clone();
        let report = DeepResearchReport {
            iterations: vec![IterationReport {
                iteration: 0,
                sub_queries: 1,
                plan_ticks: 0,
                plan_time: Duration::ZERO,
                fan_out_wall: elapsed,
            }],
            plan_ticks: 0,
            plan_time: Duration::ZERO,
            sub_answers: vec![synth.clone()],
            aggregate: single_batch,
            synthesis: Some(synth),
            answer,
            fan_out_wall: elapsed,
            fan_out_busy: elapsed,
            parametric_fallback: false,
            timeline_notice: None,
        };
        if let Some(tx) = &event_tx {
            let _ = tx.send(ResearchStreamEvent::FinalAnswer {
                answer: report.answer.clone(),
                aggregate: report.aggregate.clone(),
                iterations_executed: 1,
                sub_queries_executed: 1,
                peers_used: report.peers_used(),
                plan_ticks: 0,
                plan_time_ms: 0.0,
                fan_out_wall_ms: report.fan_out_wall.as_secs_f64() * 1000.0,
                parametric_fallback: false,
                timeline_notice: None,
            });
        }
        return Ok(report);
    }

    let concurrency_limit = effective_concurrency_limit(
        &dispatcher.net,
        options.total_layers_hint,
        options.max_concurrency,
    );

    for iteration in 0..max_iterations {
        input.iteration = iteration;
        input.sub_queries_used = sub_answers.len();

        let planned = Instant::now();
        let (script, step_input, limits) = (script.clone(), input.clone(), options.limits.clone());
        let plan =
            tokio::task::spawn_blocking(move || rlm_planner::plan(&script, &step_input, &limits))
                .await
                .context("planner task panicked")?
                .with_context(|| format!("planner iteration {iteration}"))?;
        let this_plan_time = planned.elapsed();
        plan_time += this_plan_time;

        if let Some(tx) = &event_tx {
            let _ = tx.send(ResearchStreamEvent::IterationStart {
                iteration,
                max_iterations,
                sub_queries_planned: plan.specs.len(),
                plan_ticks: plan.ticks,
            });
            for spec in &plan.specs {
                let _ = tx.send(ResearchStreamEvent::SubQueryDispatched {
                    iteration,
                    sub_query_id: spec.id,
                    question: spec.question.clone(),
                    chunk_preview: truncate_utf8(&spec.chunk, 160),
                });
            }
        }

        let fan_out = Instant::now();
        let mut answers = dispatcher
            .dispatch_bounded(&plan.specs, concurrency_limit)
            .await?;
        let this_fan_out = fan_out.elapsed();
        fan_out_wall += this_fan_out;
        for (spec, a) in plan.specs.iter().zip(answers.iter_mut()) {
            a.iteration = iteration;
            let citation = if iteration == 0 && !input.section_citations.is_empty() {
                input
                    .sections
                    .iter()
                    .position(|s| s == &spec.chunk)
                    .or_else(|| (spec.id < input.section_citations.len()).then_some(spec.id))
                    .and_then(|idx| input.section_citations.get(idx))
                    .map(String::as_str)
                    .filter(|s| !s.is_empty())
            } else {
                None
            };
            a.answer = finalize_distilled_finding(&a.answer, citation);
            a.answer = input.citation_aliases.resolve_and_deduplicate(&a.answer);
            if let Some(tx) = &event_tx {
                let _ = tx.send(ResearchStreamEvent::SubQueryCompleted {
                    iteration,
                    sub_query_id: a.id,
                    answer: a.answer.clone(),
                    tokens_used: a.tokens_used,
                    served_by: served_by_label(&a.served_by),
                    latency_ms: a.latency.as_secs_f64() * 1000.0,
                    prefill_ms: a.prefill_ms,
                    decode_ms: a.decode_ms,
                });
            }
        }
        iterations.push(IterationReport {
            iteration,
            sub_queries: plan.specs.len(),
            plan_ticks: plan.ticks,
            plan_time: this_plan_time,
            fan_out_wall: this_fan_out,
        });
        let texts: Vec<String> = answers.iter().map(|a| a.answer.clone()).collect();
        for (spec, answer) in plan.specs.iter().zip(&answers) {
            input.history.push(HistoryEntry {
                question: spec.question.clone(),
                chunk: spec.chunk.clone(),
                answer: answer.answer.clone(),
            });
        }
        sub_answers.extend(answers);

        let last = iteration + 1 >= max_iterations;
        let finished = plan.final_answer.is_some() || plan.specs.is_empty() || last;
        if !finished {
            continue;
        }
        let outcome = plan
            .final_answer
            .as_deref()
            .or(plan.result.as_deref())
            .ok_or_else(|| anyhow!("the planner script must assign `result` or `final_answer`"))?;
        let aggregate = plan.fill(outcome, &texts);
        let (synthesis, answer) = if plan.synthesize {
            let mut s = dispatcher
                .synthesize_with_mode(&question, &aggregate, parametric_fallback)
                .await?;
            s.answer = input.citation_aliases.resolve_and_deduplicate(&s.answer);
            let answer = s.answer.clone();
            (Some(s), answer)
        } else {
            (
                None,
                input.citation_aliases.resolve_and_deduplicate(&aggregate),
            )
        };
        let fan_out_busy = sub_answers.iter().map(|a| a.latency).sum();
        let report = DeepResearchReport {
            plan_ticks: iterations.iter().map(|i| i.plan_ticks).sum(),
            iterations,
            plan_time,
            sub_answers,
            aggregate,
            synthesis,
            answer,
            fan_out_wall,
            fan_out_busy,
            parametric_fallback,
            timeline_notice,
        };
        if let Some(tx) = &event_tx {
            let _ = tx.send(ResearchStreamEvent::FinalAnswer {
                answer: report.answer.clone(),
                aggregate: report.aggregate.clone(),
                iterations_executed: report.iterations.len(),
                sub_queries_executed: report.sub_answers.len(),
                peers_used: report.peers_used(),
                plan_ticks: report.plan_ticks,
                plan_time_ms: report.plan_time.as_secs_f64() * 1000.0,
                fan_out_wall_ms: report.fan_out_wall.as_secs_f64() * 1000.0,
                parametric_fallback: report.parametric_fallback,
                timeline_notice: report.timeline_notice.clone(),
            });
        }
        return Ok(report);
    }
    // The loop always finishes on its last iteration.
    bail!("the planner did not finish within {max_iterations} iterations")
}

#[cfg(test)]
#[path = "rlm_dispatch_tests.rs"]
mod tests;
