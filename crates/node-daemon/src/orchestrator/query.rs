//! Federated knowledge retrieval (`query_knowledge`), tokenizer-aware RAG
//! inference (`answer_query`), and Starlark deep-research orchestration
//! (`deep_research`).

use super::{session_seed, Orchestrator, QueryReport, DEEP_RESEARCH_MIN_TOP_K, MAX_CONTEXT_TOKENS};
use crate::client::{ClientConfig, SwarmClient};
use crate::http_api::{
    build_research_turns, prompt_from_messages, sanitize_research_completion, truncate_at_stop,
};
use crate::rag::{self, QuicFederatedRetriever};
use crate::rlm_dispatch::{self, RlmOptions, SubQueryDispatcher};
use crate::rlm_planner::{PlannerInput, PlannerLimits, DEFAULT_SCRIPT};
use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use compute_plane::{ChatPromptFormat, SwarmTokenizer};
use knowledge_plane::{
    merge_top_k, swarm_hasher, ChunkReranker, FederatedRetriever, HybridChunkReranker,
    RetrievedChunk,
};
use latency_engine::AsyncPrefillScheduler;
use protocol::{DraftGenerator, ProtocolError, QueryAnswerTiming, QueryAnswerer, SessionId};
use std::sync::Arc;
use std::time::Duration;
use tracing::{info, warn};

struct OrchestratorPipelineAnswerer {
    client: SwarmClient,
    drafter: Arc<dyn DraftGenerator>,
    tokenizer: Arc<dyn SwarmTokenizer>,
    swarm_wait: Duration,
}

#[async_trait]
impl QueryAnswerer for OrchestratorPipelineAnswerer {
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
        let plan = prompt_from_messages(&messages, self.tokenizer.clone())
            .await
            .map_err(|e| ProtocolError::Backend(e.to_string()))?;
        let target = self
            .client
            .wait_for_target_for_prompt(
                self.swarm_wait,
                self.tokenizer.vocab_fingerprint(),
                &plan.prompt_tokens,
            )
            .await
            .map_err(|e| ProtocolError::Backend(e.to_string()))?;
        let report = self
            .client
            .generate(
                &target,
                SessionId(session_seed()),
                &plan.prompt_tokens,
                max_tokens.clamp(1, 512),
                self.drafter.as_ref(),
            )
            .await
            .map_err(|e| ProtocolError::Backend(e.to_string()))?;
        let prefill_ms = report.ttft.as_secs_f64() * 1000.0;
        let total_ms = report.elapsed.as_secs_f64() * 1000.0;
        let decode_ms = (total_ms - prefill_ms).max(0.0);
        let mut ids = report.tokens;
        truncate_at_stop(&mut ids, &plan.stop_ids);
        let completion_count = u32::try_from(ids.len().max(1)).unwrap_or(1);
        let tokenizer = self.tokenizer.clone();
        let text = tokio::task::spawn_blocking(move || tokenizer.decode(&ids))
            .await
            .map_err(|e| ProtocolError::Backend(format!("detokenize task panicked: {e}")))?
            .map_err(|e| ProtocolError::Backend(e.to_string()))?;
        let clean = sanitize_research_completion(&text);
        Ok(QueryAnswerTiming {
            answer: clean,
            tokens_used: completion_count,
            prefill_ms: Some(prefill_ms),
            decode_ms: Some(decode_ms),
        })
    }
}

impl Orchestrator {
    /// Federated retrieval: embed `text`, search the local index and the
    /// peers whose LSH centroids match, and return the merged top-`top_k`.
    pub async fn query_knowledge(&self, text: &str, top_k: u32) -> Result<Vec<RetrievedChunk>> {
        // Peers learned by gossip right after joining may still be dialing.
        if !self.net.wait_for_discovery(Duration::from_secs(5)).await {
            warn!("peer discovery had not settled after 5s; querying the peers known so far");
        }
        let embedding = self
            .embedder
            .embed(&[text.to_string()])
            .await
            .context("embedding the query")?
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("embedding provider returned nothing"))?;

        let fetch_k = top_k.max(self.config.rag_rerank_top_k as u32);
        let mut all = Vec::new();
        if let Some(local) = &self.knowledge {
            if local.embedder_id() == self.embedder.id() {
                let keys = vec![swarm_hasher().hash(&embedding)];
                for c in local
                    .search_hybrid(embedding.clone(), Some(text.to_string()), keys, fetch_k)
                    .await?
                {
                    all.push(RetrievedChunk {
                        peer_id: self.peer_id().clone(),
                        source_id: c.source_id,
                        text: c.text,
                        score: c.score,
                    });
                }
            }
        }
        let retriever = QuicFederatedRetriever::new(
            self.net.clone(),
            self.embedder.id(),
            SessionId(session_seed()),
        )
        .with_query_text(Some(text.to_string()))
        .with_top_peers(self.config.rag_route_top_peers);
        all.extend(retriever.retrieve(embedding.clone(), fetch_k).await?);
        let merged = merge_top_k(all, fetch_k as usize);
        HybridChunkReranker
            .rerank(text, &embedding, merged, top_k as usize)
            .await
            .map_err(Into::into)
    }

    /// Federated RAG end to end: retrieve context from the swarm, then either
    /// run distributed speculative inference over it, or, for `--deep-research`
    /// and oversized contexts, hand it to the recursive planner.
    pub async fn answer_query(&self, text: &str) -> Result<QueryReport> {
        let top_k = if self.config.deep_research {
            self.config.rag_top_k.max(DEEP_RESEARCH_MIN_TOP_K)
        } else {
            self.config
                .rag_top_k
                .min(self.config.rag_rerank_top_k as u32)
        };
        let chunks = self.query_knowledge(text, top_k).await?;
        let context_chars: usize = chunks.iter().map(|c| c.text.len()).sum();
        if self.config.deep_research || context_chars > self.config.rlm_context_threshold_chars {
            if !self.config.deep_research {
                info!(
                    context_chars,
                    threshold = self.config.rlm_context_threshold_chars,
                    "retrieved context exceeds the threshold; using the recursive planner"
                );
            }
            return self.deep_research(text, chunks).await;
        }

        let is_chat_template = self.tokenizer.chat_prompt_format() != ChatPromptFormat::Plain;
        let max_ctx_tokens = self.config.rag_max_context_tokens.min(MAX_CONTEXT_TOKENS);
        let (prompt_tokens, stop_ids) = if is_chat_template {
            let knowledge = self.knowledge.clone();
            let lookup = move |cid: &str| {
                knowledge
                    .as_ref()
                    .and_then(|k| k.document_provenance_for_cid(cid))
                    .map(|(b, _)| b)
            };
            let plan = crate::http_api::build_rag_prompt_plan(
                self.tokenizer.clone(),
                text,
                chunks.clone(),
                max_ctx_tokens,
                Some(&lookup),
            )
            .await?;
            (plan.prompt_tokens, plan.stop_ids)
        } else {
            let built = rag::build_prompt(
                self.tokenizer.clone(),
                text.to_string(),
                chunks.clone(),
                max_ctx_tokens,
            )
            .await?;
            (built.tokens, self.tokenizer.stop_token_ids())
        };
        let client = self.client_with(|cfg| {
            cfg.stop_tokens = stop_ids.clone();
            cfg.repetition_penalty = 1.1;
        });
        let prefill_chunks = AsyncPrefillScheduler::new(ClientConfig::default().prefill_chunk)
            .plan_prefill_chunks(prompt_tokens.len().saturating_sub(1))
            .len();

        let (generation, answer) = if self.config.generate_tokens > 0 {
            let wait = Duration::from_secs(self.config.swarm_wait_secs);
            let target = client.wait_for_target(wait).await?;
            let report = client
                .generate(
                    &target,
                    SessionId(session_seed()),
                    &prompt_tokens,
                    self.config.generate_tokens,
                    self.drafter.as_ref(),
                )
                .await
                .context("generation over the retrieved context failed")?;
            let tokenizer = self.tokenizer.clone();
            let mut ids = report.tokens.clone();
            crate::http_api::truncate_at_stop(&mut ids, &stop_ids);
            let answer = tokio::task::spawn_blocking(move || tokenizer.decode(&ids))
                .await
                .context("detokenize task panicked")?
                .context("decoding the generated tokens")?;
            (Some(report), Some(answer))
        } else {
            (None, None)
        };
        Ok(QueryReport {
            chunks,
            prompt_tokens: prompt_tokens.len(),
            prefill_chunks,
            generation,
            answer,
            deep_research: None,
        })
    }

    /// Recursive path: a Starlark planner splits the retrieved context into
    /// sub-queries, they run in parallel across the swarm, and a final
    /// synthesis answers the question.
    async fn deep_research(&self, text: &str, chunks: Vec<RetrievedChunk>) -> Result<QueryReport> {
        let script = match &self.config.rlm_script {
            Some(path) => tokio::fs::read_to_string(path)
                .await
                .with_context(|| format!("reading --rlm-script {}", path.display()))?,
            None => DEFAULT_SCRIPT.to_string(),
        };
        let max_ctx = self.config.rag_max_context_tokens.min(MAX_CONTEXT_TOKENS);
        let pipeline_only = self.net.subquery_peers().is_empty();
        let sections = if pipeline_only {
            rlm_dispatch::coalesce_sub_agent_sections(text, &chunks, max_ctx)
        } else {
            rlm_dispatch::isolate_sub_agent_sections(text, &chunks, max_ctx)
        };
        let input = PlannerInput::new_isolated(text, sections);
        let options = RlmOptions {
            max_iterations: self.config.max_rlm_iterations as usize,
            limits: PlannerLimits {
                max_sub_queries: self.config.max_sub_queries,
                ..PlannerLimits::default()
            },
            max_concurrency: self.config.rlm_max_concurrency,
            total_layers_hint: self.total_layers(),
            direct_single_batch: pipeline_only,
        };
        let answerer: Arc<dyn QueryAnswerer> = match &self.answerer {
            Some(a) => a.clone(),
            None => {
                let client = self.client_with(|cfg| {
                    cfg.stop_tokens = self.tokenizer.stop_token_ids();
                    cfg.repetition_penalty = 1.1;
                });
                Arc::new(OrchestratorPipelineAnswerer {
                    client,
                    drafter: self.drafter.clone(),
                    tokenizer: self.tokenizer.clone(),
                    swarm_wait: Duration::from_secs(self.config.swarm_wait_secs),
                })
            }
        };
        let dispatcher = SubQueryDispatcher::new(self.net.clone(), Some(answerer));
        let report = rlm_dispatch::run_deep_research(&dispatcher, script, input, options)
            .await
            .context("deep research failed")?;
        let answer = report.answer.clone();
        Ok(QueryReport {
            chunks,
            prompt_tokens: 0,
            prefill_chunks: 0,
            generation: None,
            answer: Some(answer),
            deep_research: Some(report),
        })
    }
}
