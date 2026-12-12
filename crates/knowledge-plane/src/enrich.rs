//! Ingestion-time `ChunkEnricher` trait with deterministic structural breadcrumb
//! enrichment and optional local-LLM contextual summary enrichment.

use crate::{KnowledgeError, Result};
use async_trait::async_trait;
use protocol::QueryAnswerer;
use std::sync::Arc;

/// Enriches document chunks at ingestion time with structural or contextual headers.
#[async_trait]
pub trait ChunkEnricher: Send + Sync {
    /// Return one enriched string per input chunk, preserving order and length.
    async fn enrich_chunks(
        &self,
        source_path: &str,
        raw_document: &str,
        chunks: &[String],
    ) -> Result<Vec<String>>;
}

/// Default zero-latency enricher prepending `[doc: <path> | section: <h1 > h2>]`.
#[derive(Debug, Clone, Default)]
pub struct StructuralChunkEnricher;

fn parse_markdown_heading(line: &str) -> Option<(usize, &str)> {
    let trimmed = line.trim_start();
    if !trimmed.starts_with('#') {
        return None;
    }
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = trimmed[hashes..].trim();
    if rest.is_empty() {
        return None;
    }
    Some((hashes, rest))
}

fn push_heading(stack: &mut Vec<(usize, String)>, level: usize, title: &str) {
    while stack.last().is_some_and(|(lvl, _)| *lvl >= level) {
        stack.pop();
    }
    stack.push((level, title.to_string()));
}

fn heading_breadcrumb_for_chunk(
    raw_document: &str,
    chunk: &str,
    search_from: &mut usize,
) -> String {
    let probe = chunk
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    let match_pos = if !probe.is_empty() {
        raw_document[*search_from..]
            .find(probe)
            .map(|rel| *search_from + rel)
            .or_else(|| raw_document.find(probe))
    } else {
        None
    };

    let mut stack: Vec<(usize, String)> = Vec::new();
    if let Some(pos) = match_pos {
        *search_from = pos.saturating_add(probe.len()).min(raw_document.len());
        let prefix = &raw_document[..pos];
        for line in prefix.lines() {
            if let Some((lvl, title)) = parse_markdown_heading(line) {
                push_heading(&mut stack, lvl, title);
            }
        }
    }
    for line in chunk.lines() {
        if let Some((lvl, title)) = parse_markdown_heading(line) {
            push_heading(&mut stack, lvl, title);
        }
    }

    stack
        .into_iter()
        .map(|(_, title)| title)
        .collect::<Vec<_>>()
        .join(" > ")
}

#[async_trait]
impl ChunkEnricher for StructuralChunkEnricher {
    async fn enrich_chunks(
        &self,
        source_path: &str,
        raw_document: &str,
        chunks: &[String],
    ) -> Result<Vec<String>> {
        let mut search_from = 0usize;
        let enriched = chunks
            .iter()
            .map(|chunk| {
                let section = heading_breadcrumb_for_chunk(raw_document, chunk, &mut search_from);
                let section_label = if section.is_empty() {
                    "root"
                } else {
                    section.as_str()
                };
                format!("[doc: {source_path} | section: {section_label}]\n{chunk}")
            })
            .collect();
        Ok(enriched)
    }
}

/// Optional `--rag-contextual-enrichment` enricher summarizing chunk context via `QueryAnswerer`.
pub struct ContextualChunkEnricher {
    answerer: Arc<dyn QueryAnswerer>,
    max_summary_tokens: u32,
}

impl ContextualChunkEnricher {
    /// Construct a contextual enricher backed by `answerer`.
    pub fn new(answerer: Arc<dyn QueryAnswerer>, max_summary_tokens: u32) -> Self {
        Self {
            answerer,
            max_summary_tokens: max_summary_tokens.max(1),
        }
    }
}

#[async_trait]
impl ChunkEnricher for ContextualChunkEnricher {
    async fn enrich_chunks(
        &self,
        source_path: &str,
        raw_document: &str,
        chunks: &[String],
    ) -> Result<Vec<String>> {
        let doc_preview: String = raw_document.chars().take(2000).collect();
        let mut search_from = 0usize;
        let mut out = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let section = heading_breadcrumb_for_chunk(raw_document, chunk, &mut search_from);
            let section_label = if section.is_empty() {
                "root"
            } else {
                section.as_str()
            };
            let prompt = format!(
                "Summarize the situational context of this excerpt from '{source_path}' in one concise sentence."
            );
            let context = format!("Document excerpt:\n{doc_preview}\n\nTarget chunk:\n{chunk}");
            let (summary, _) = self
                .answerer
                .answer(&prompt, &context, self.max_summary_tokens)
                .await
                .map_err(|e| KnowledgeError::Embedding(format!("contextual enrichment: {e}")))?;
            let clean = summary.trim();
            if clean.is_empty() {
                out.push(format!(
                    "[doc: {source_path} | section: {section_label}]\n{chunk}"
                ));
            } else {
                out.push(format!(
                    "[doc: {source_path} | section: {section_label} | context: {clean}]\n{chunk}"
                ));
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
#[path = "enrich_tests.rs"]
mod tests;
