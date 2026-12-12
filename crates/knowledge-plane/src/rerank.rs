//! Gateway-side `ChunkReranker` trait and hybrid lexical-phrase + dense reranker.

use crate::{Result, RetrievedChunk};
use async_trait::async_trait;
use std::collections::HashSet;

/// Gateway-side post-retrieval reranker refining merged chunks before prompt assembly.
#[async_trait]
pub trait ChunkReranker: Send + Sync {
    /// Rerank `candidates` for `query` and return at most `top_k` chunks, best first.
    async fn rerank(
        &self,
        query: &str,
        query_embedding: &[f32],
        candidates: Vec<RetrievedChunk>,
        top_k: usize,
    ) -> Result<Vec<RetrievedChunk>>;
}

/// Deterministic hybrid reranker boosting exact phrase and lexical token coverage
/// on top of retrieved dense/BM25 scores.
#[derive(Debug, Clone, Default)]
pub struct HybridChunkReranker;

fn query_tokens(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() > 1)
        .map(ToOwned::to_owned)
        .collect()
}

#[async_trait]
impl ChunkReranker for HybridChunkReranker {
    async fn rerank(
        &self,
        query: &str,
        _query_embedding: &[f32],
        mut candidates: Vec<RetrievedChunk>,
        top_k: usize,
    ) -> Result<Vec<RetrievedChunk>> {
        if top_k == 0 || candidates.is_empty() {
            return Ok(Vec::new());
        }
        let q_lower = query.trim().to_lowercase();
        let q_tokens = query_tokens(query);
        let q_bigrams: Vec<String> = q_tokens
            .windows(2)
            .map(|w| format!("{} {}", w[0], w[1]))
            .collect();

        for cand in &mut candidates {
            let text_lower = cand.text.to_lowercase();
            let exact_phrase_bonus = if !q_lower.is_empty() && text_lower.contains(&q_lower) {
                2.0f32
            } else {
                0.0f32
            };

            let c_tokens: HashSet<String> = query_tokens(&cand.text).into_iter().collect();
            let token_coverage = if q_tokens.is_empty() {
                0.0
            } else {
                let matched = q_tokens.iter().filter(|t| c_tokens.contains(*t)).count();
                matched as f32 / q_tokens.len() as f32
            };
            let bigram_coverage = if q_bigrams.is_empty() {
                0.0
            } else {
                let matched = q_bigrams
                    .iter()
                    .filter(|bg| text_lower.contains(bg.as_str()))
                    .count();
                matched as f32 / q_bigrams.len() as f32
            };

            cand.score += exact_phrase_bonus + 0.35 * token_coverage + 0.35 * bigram_coverage;
        }

        candidates.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| (&a.peer_id, &a.source_id).cmp(&(&b.peer_id, &b.source_id)))
        });
        candidates.truncate(top_k);
        Ok(candidates)
    }
}

#[cfg(test)]
#[path = "rerank_tests.rs"]
mod tests;
