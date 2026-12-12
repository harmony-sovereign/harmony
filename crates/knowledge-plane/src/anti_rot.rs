//! Anti-context-rot retrieval post-processor: query-aware extractive sentence
//! pruning, U-curve primacy/recency passage ordering, and `KVCompass`-aligned
//! canonical `[Doc <blake3_8> | <filename>]` prefix framing.

use crate::RetrievedChunk;
use std::collections::HashSet;

/// Default `--rag-max-context-tokens` budget across retained passages.
pub const DEFAULT_RAG_MAX_CONTEXT_TOKENS: usize = 1500;

/// Single pruned and provenance-framed passage ready for prompt assembly.
#[derive(Debug, Clone, PartialEq)]
pub struct AssembledPassage {
    pub peer_id: String,
    pub source_id: String,
    pub filename: String,
    pub blake3_8: String,
    pub score: f32,
    /// Canonical `[Doc <blake3_8> | <filename>]\n[doc: <filename> | section: <heading>]\n<pruned_body>`.
    pub formatted_block: String,
    pub token_count: usize,
}

/// Result of extractive sentence pruning, token-budget enforcement, and U-curve ordering.
#[derive(Debug, Clone, PartialEq)]
pub struct AssembledRagContext {
    /// Passages ordered via U-curve placement (highest at index 0 and index len-1, lowest in middle).
    pub passages: Vec<AssembledPassage>,
    pub total_context_tokens: usize,
    pub sentences_pruned: usize,
}

fn query_terms(query: &str) -> HashSet<String> {
    const STOP_WORDS: &[&str] = &[
        "the", "is", "are", "was", "were", "a", "an", "of", "to", "in", "on", "for", "and", "or",
        "how", "does", "do", "did", "what", "why", "when", "where", "who", "with", "this", "that",
        "it", "be", "as", "at", "by", "from",
    ];
    let all_tokens: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric())
        .map(|s| s.to_ascii_lowercase())
        .filter(|s| s.len() >= 2)
        .collect();
    let filtered: HashSet<String> = all_tokens
        .iter()
        .filter(|t| !STOP_WORDS.contains(&t.as_str()))
        .cloned()
        .collect();
    if filtered.is_empty() {
        all_tokens.into_iter().collect()
    } else {
        filtered
    }
}

fn extract_provenance_and_body<'a>(source_id: &'a str, text: &'a str) -> (String, String, &'a str) {
    let trimmed = text.trim();
    let fallback_file = source_id
        .rsplit_once('#')
        .map_or(source_id, |(base, _)| base)
        .trim()
        .to_string();
    if let Some((first_line, rest)) = trimmed.split_once('\n') {
        let fl = first_line.trim();
        if fl.starts_with("[doc:") && fl.ends_with(']') {
            let inner = &fl["[doc:".len()..fl.len() - 1];
            let filename = inner
                .split('|')
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(&fallback_file)
                .to_string();
            return (filename, fl.to_string(), rest.trim());
        }
    }
    let header = format!("[doc: {fallback_file} | section: root]");
    (fallback_file, header, trimmed)
}

fn split_sentences(body: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut chars = body.chars().peekable();
    while let Some(ch) = chars.next() {
        current.push(ch);
        let is_terminator =
            matches!(ch, '.' | '!' | '?') && chars.peek().is_none_or(|next| next.is_whitespace());
        if ch == '\n' || is_terminator {
            let s = current.trim();
            if !s.is_empty() {
                out.push(s.to_string());
            }
            current.clear();
        }
    }
    let tail = current.trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

fn sentence_overlap_score(sentence: &str, terms: &HashSet<String>) -> usize {
    if terms.is_empty() {
        return 0;
    }
    sentence
        .split(|c: char| !c.is_alphanumeric())
        .map(|w| w.to_ascii_lowercase())
        .filter(|w| terms.contains(w))
        .count()
}

fn prune_body_sentences(body: &str, terms: &HashSet<String>) -> (String, usize) {
    let sentences = split_sentences(body);
    if sentences.len() <= 1 {
        return (body.to_string(), 0);
    }
    let scores: Vec<usize> = sentences
        .iter()
        .map(|s| sentence_overlap_score(s, terms))
        .collect();
    let has_match = scores.iter().any(|&s| s > 0);
    if !has_match {
        return (body.to_string(), 0);
    }
    let mut kept = Vec::new();
    let mut pruned = 0usize;
    for (sent, score) in sentences.into_iter().zip(scores) {
        if score > 0 {
            kept.push(sent);
        } else {
            pruned += 1;
        }
    }
    (kept.join(" "), pruned)
}

/// Strip distractor sentences with zero query overlap when higher-scoring sentences exist in the chunk,
/// preserving provenance headers (`[doc: ... | section: ...]`) and respecting `max_context_tokens`.
pub fn prune_and_order_u_curve(
    query: &str,
    ranked_chunks: &[RetrievedChunk],
    doc_blake3_lookup: &dyn Fn(&str) -> Option<String>,
    token_counter: &dyn Fn(&str) -> usize,
    max_context_tokens: usize,
) -> AssembledRagContext {
    let budget = max_context_tokens.max(1);
    let overview_mode = crate::is_broad_overview_query(query);
    let terms = query_terms(query);
    let mut any_term_overlap = false;
    let mut retained = Vec::new();
    let mut used_tokens = 0usize;
    let mut total_pruned = 0usize;

    for chunk in ranked_chunks {
        let (filename, provenance_header, body) =
            extract_provenance_and_body(&chunk.source_id, &chunk.text);
        if !terms.is_empty() && sentence_overlap_score(body, &terms) > 0 {
            any_term_overlap = true;
        }
        let (mut pruned_body, pruned_count) = if overview_mode {
            (body.to_string(), 0)
        } else {
            prune_body_sentences(body, &terms)
        };
        total_pruned += pruned_count;

        let blake3_8 = doc_blake3_lookup(&chunk.source_id).unwrap_or_else(|| {
            let hex = blake3::hash(filename.as_bytes()).to_hex();
            hex.as_str()[..8].to_string()
        });
        let doc_prefix = format!("[Doc {blake3_8} | {filename}]\n{provenance_header}");
        let mut formatted_block = if pruned_body.is_empty() {
            doc_prefix.clone()
        } else {
            format!("{doc_prefix}\n{pruned_body}")
        };
        let mut block_tokens = token_counter(&formatted_block);

        if retained.is_empty() && block_tokens > budget {
            let mut words: Vec<String> =
                pruned_body.split_whitespace().map(str::to_string).collect();
            while !words.is_empty() && block_tokens > budget {
                let next_len = (words.len() * 3) / 4;
                words.truncate(next_len);
                pruned_body = words.join(" ");
                formatted_block = if pruned_body.is_empty() {
                    doc_prefix.clone()
                } else {
                    format!("{doc_prefix}\n{pruned_body}")
                };
                block_tokens = token_counter(&formatted_block);
            }
        }

        if used_tokens + block_tokens > budget && !retained.is_empty() {
            continue;
        }
        used_tokens += block_tokens;
        retained.push(AssembledPassage {
            peer_id: chunk.peer_id.clone(),
            source_id: chunk.source_id.clone(),
            filename,
            blake3_8,
            score: chunk.score,
            formatted_block,
            token_count: block_tokens,
        });
    }

    let ordered = if overview_mode || !any_term_overlap {
        retained
    } else {
        u_curve_place(&retained)
    };
    let total_context_tokens = ordered.iter().map(|p| p.token_count).sum();
    AssembledRagContext {
        passages: ordered,
        total_context_tokens,
        sentences_pruned: total_pruned,
    }
}

/// Reorder `ranked` (best-first `P0, P1, P2, P3, P4`) into U-curve positions
/// (`[P0, P2, P4, P3, P1]`) so the top two passages occupy the primacy (top) and recency (bottom) anchors.
pub fn u_curve_place<T: Clone>(ranked: &[T]) -> Vec<T> {
    let mut left = Vec::with_capacity(ranked.len().div_ceil(2));
    let mut right = Vec::with_capacity(ranked.len() / 2);
    for (idx, item) in ranked.iter().enumerate() {
        if idx % 2 == 0 {
            left.push(item.clone());
        } else {
            right.push(item.clone());
        }
    }
    right.reverse();
    left.extend(right);
    left
}

#[cfg(test)]
#[path = "anti_rot_tests.rs"]
mod tests;
