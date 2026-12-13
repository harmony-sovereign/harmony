//! Embedded Tantivy BM25 lexical index and Reciprocal Rank Fusion (RRF) combiner.

use crate::{KnowledgeError, Result};
use protocol::ScoredChunk;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Mutex, PoisonError};
use tantivy::collector::{Count, TopDocs};
use tantivy::directory::MmapDirectory;
use tantivy::query::{BooleanQuery, Occur, Query, TermQuery};
use tantivy::schema::{
    Field, IndexRecordOption, Schema, TextFieldIndexing, TextOptions, Value, STORED, STRING,
};
use tantivy::tokenizer::{Language, LowerCaser, SimpleTokenizer, StopWordFilter, TextAnalyzer};
use tantivy::{doc, Index, IndexReader, IndexWriter, ReloadPolicy, TantivyDocument, Term};

/// Default RRF smoothing constant (`k = 60.0`).
pub const DEFAULT_RRF_K: f32 = 60.0;
/// Maximum unique analyzed query terms expanded into Tantivy BM25 boolean clauses.
pub const MAX_BM25_QUERY_TERMS: usize = 64;
/// Maximum raw `query_text` byte length accepted by RAG query endpoints and QUIC handlers.
pub const MAX_RAG_QUERY_TEXT_BYTES: usize = 16_384;
const MAX_BM25_SCAN_TOKENS: usize = 4_096;
const BM25_TOKENIZER_NAME: &str = "swarm_bm25";
const WRITER_HEAP_BYTES: usize = 15_000_000;

/// Embedded pure-Rust Tantivy BM25 lexical search index for knowledge chunks.
pub struct LexicalBm25Index {
    index: Index,
    writer: Mutex<IndexWriter>,
    reader: IndexReader,
    cid_field: Field,
    source_field: Field,
    body_field: Field,
}

fn build_schema() -> (Schema, Field, Field, Field) {
    let mut builder = Schema::builder();
    let cid_field = builder.add_text_field("cid", STRING | STORED);
    let source_field = builder.add_text_field("source", STRING | STORED);
    let body_opts = TextOptions::default()
        .set_indexing_options(
            TextFieldIndexing::default()
                .set_tokenizer(BM25_TOKENIZER_NAME)
                .set_index_option(IndexRecordOption::WithFreqsAndPositions),
        )
        .set_stored();
    let body_field = builder.add_text_field("body", body_opts);
    (builder.build(), cid_field, source_field, body_field)
}

fn map_tantivy_err(err: tantivy::TantivyError) -> KnowledgeError {
    KnowledgeError::StoreError(format!("tantivy BM25 error: {err}"))
}

fn source_from_cid(cid: &str) -> &str {
    cid.rsplit_once('#').map_or(cid, |(src, _)| src)
}

impl LexicalBm25Index {
    fn from_index(
        index: Index,
        cid_field: Field,
        source_field: Field,
        body_field: Field,
    ) -> Result<Self> {
        let analyzer = match StopWordFilter::new(Language::English) {
            Some(stop_filter) => TextAnalyzer::builder(SimpleTokenizer::default())
                .filter(LowerCaser)
                .filter(stop_filter)
                .build(),
            None => TextAnalyzer::builder(SimpleTokenizer::default())
                .filter(LowerCaser)
                .build(),
        };
        index.tokenizers().register(BM25_TOKENIZER_NAME, analyzer);

        let writer = index.writer(WRITER_HEAP_BYTES).map_err(map_tantivy_err)?;
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()
            .map_err(map_tantivy_err)?;

        Ok(Self {
            index,
            writer: Mutex::new(writer),
            reader,
            cid_field,
            source_field,
            body_field,
        })
    }

    /// Create an in-memory Tantivy BM25 index.
    pub fn new_in_ram() -> Result<Self> {
        let (schema, cid_field, source_field, body_field) = build_schema();
        let index = Index::create_in_ram(schema);
        Self::from_index(index, cid_field, source_field, body_field)
    }

    /// Open or create a persistent memory-mapped Tantivy BM25 index in `dir`.
    pub fn open_in_dir(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir)
            .map_err(|e| KnowledgeError::Persist(format!("creating {}: {e}", dir.display())))?;
        let (schema, cid_field, source_field, body_field) = build_schema();
        let mmap = MmapDirectory::open(dir)
            .map_err(|e| KnowledgeError::Persist(format!("opening {}: {e}", dir.display())))?;
        let index = Index::open_or_create(mmap, schema).map_err(map_tantivy_err)?;
        Self::from_index(index, cid_field, source_field, body_field)
    }
}

impl LexicalBm25Index {
    /// Insert or replace a chunk by its stable `cid` (`"{source}#{n}"`).
    pub fn upsert_chunk(&mut self, cid: &str, text: &str) -> Result<()> {
        let source = source_from_cid(cid);
        {
            let mut writer = self.writer.lock().unwrap_or_else(PoisonError::into_inner);
            writer.delete_term(Term::from_field_text(self.cid_field, cid));
            writer
                .add_document(doc!(
                    self.cid_field => cid,
                    self.source_field => source,
                    self.body_field => text,
                ))
                .map_err(map_tantivy_err)?;
            writer.commit().map_err(map_tantivy_err)?;
        }
        self.reader.reload().map_err(map_tantivy_err)?;
        Ok(())
    }

    /// Upsert a batch of `(cid, body)` chunks in one Tantivy commit + reader reload.
    pub fn upsert_chunks_batch(&mut self, chunks: &[(String, String)]) -> Result<()> {
        if chunks.is_empty() {
            return Ok(());
        }
        {
            let mut writer = self.writer.lock().unwrap_or_else(PoisonError::into_inner);
            for (cid, text) in chunks {
                writer.delete_term(Term::from_field_text(self.cid_field, cid));
                if !text.is_empty() {
                    let source = source_from_cid(cid);
                    writer
                        .add_document(doc!(
                            self.cid_field => cid.as_str(),
                            self.source_field => source,
                            self.body_field => text.as_str(),
                        ))
                        .map_err(map_tantivy_err)?;
                }
            }
            writer.commit().map_err(map_tantivy_err)?;
        }
        self.reader.reload().map_err(map_tantivy_err)?;
        Ok(())
    }

    /// Remove an explicit set of `cid`s in one Tantivy commit + reader reload.
    pub fn remove_cids(&mut self, cids: &[String]) -> Result<usize> {
        if cids.is_empty() {
            return Ok(0);
        }
        let mut removed = 0usize;
        {
            let searcher = self.reader.searcher();
            let mut writer = self.writer.lock().unwrap_or_else(PoisonError::into_inner);
            for cid in cids {
                let term = Term::from_field_text(self.cid_field, cid);
                let q = TermQuery::new(term.clone(), IndexRecordOption::Basic);
                let count = searcher.search(&q, &Count).map_err(map_tantivy_err)?;
                removed += count;
                writer.delete_term(term);
            }
            writer.commit().map_err(map_tantivy_err)?;
        }
        self.reader.reload().map_err(map_tantivy_err)?;
        Ok(removed)
    }

    /// Remove all indexed chunks belonging to `source` and return how many were removed.
    pub fn remove_source(&mut self, source: &str) -> Result<usize> {
        let term = Term::from_field_text(self.source_field, source);
        let count = {
            let searcher = self.reader.searcher();
            let q = TermQuery::new(term.clone(), IndexRecordOption::Basic);
            searcher.search(&q, &Count).map_err(map_tantivy_err)?
        };
        if count > 0 {
            let mut writer = self.writer.lock().unwrap_or_else(PoisonError::into_inner);
            writer.delete_term(term);
            writer.commit().map_err(map_tantivy_err)?;
            drop(writer);
            self.reader.reload().map_err(map_tantivy_err)?;
        }
        Ok(count)
    }

    /// Tokenize `query_text` using the BM25 analyzer, deduplicating terms in order
    /// and capping at [`MAX_BM25_QUERY_TERMS`] (`64`) unique terms.
    pub fn capped_query_terms(&self, query_text: &str) -> Result<Vec<String>> {
        let mut analyzer = self
            .index
            .tokenizers()
            .get(BM25_TOKENIZER_NAME)
            .ok_or_else(|| KnowledgeError::StoreError("missing BM25 tokenizer".into()))?;
        let mut stream = analyzer.token_stream(query_text);
        let mut seen = HashSet::with_capacity(MAX_BM25_QUERY_TERMS);
        let mut terms = Vec::with_capacity(MAX_BM25_QUERY_TERMS);
        let mut scanned = 0usize;
        while stream.advance() {
            scanned += 1;
            let text = stream.token().text.clone();
            if seen.insert(text.clone()) {
                terms.push(text);
                if terms.len() >= MAX_BM25_QUERY_TERMS {
                    break;
                }
            }
            if scanned >= MAX_BM25_SCAN_TOKENS {
                break;
            }
        }
        Ok(terms)
    }

    /// Search the BM25 index for `query_text` and return up to `top_k` scored chunks.
    pub fn search_bm25(&self, query_text: &str, top_k: u32) -> Result<Vec<ScoredChunk>> {
        let trimmed = query_text.trim();
        if trimmed.is_empty() || top_k == 0 {
            return Ok(Vec::new());
        }
        let terms = self.capped_query_terms(trimmed)?;
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let clauses: Vec<(Occur, Box<dyn Query>)> = terms
            .into_iter()
            .map(|term| {
                (
                    Occur::Should,
                    Box::new(TermQuery::new(
                        Term::from_field_text(self.body_field, &term),
                        IndexRecordOption::WithFreqs,
                    )) as Box<dyn Query>,
                )
            })
            .collect();
        let query = BooleanQuery::new(clauses);
        let searcher = self.reader.searcher();
        let top_docs = searcher
            .search(
                &query,
                &TopDocs::with_limit(top_k as usize).order_by_score(),
            )
            .map_err(map_tantivy_err)?;

        let mut results = Vec::with_capacity(top_docs.len());
        for (score, addr) in top_docs {
            let doc: TantivyDocument = searcher.doc(addr).map_err(map_tantivy_err)?;
            let source_id = doc
                .get_first(self.cid_field)
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string();
            let text = doc
                .get_first(self.body_field)
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string();
            if !source_id.is_empty() {
                results.push(ScoredChunk {
                    source_id,
                    text,
                    score,
                });
            }
        }
        results.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.source_id.cmp(&b.source_id))
        });
        Ok(results)
    }
}

/// Reciprocal Rank Fusion: $\text{score}(d) = \sum_r \frac{1}{k_{\text{rrf}} + \text{rank}_r(d)}$ (1-based rank, `k_rrf = 60.0`).
pub fn reciprocal_rank_fusion(
    dense_hits: &[ScoredChunk],
    lexical_hits: &[ScoredChunk],
    rrf_k: f32,
    top_k: usize,
) -> Vec<ScoredChunk> {
    if top_k == 0 {
        return Vec::new();
    }
    let k = if rrf_k.is_finite() && rrf_k > 0.0 {
        rrf_k
    } else {
        DEFAULT_RRF_K
    };
    let mut fused: HashMap<String, (String, f32)> = HashMap::new();
    for list in [dense_hits, lexical_hits] {
        for (idx, hit) in list.iter().enumerate() {
            let rank = (idx + 1) as f32;
            let contrib = 1.0f32 / (k + rank);
            fused
                .entry(hit.source_id.clone())
                .and_modify(|(_, total)| *total += contrib)
                .or_insert_with(|| (hit.text.clone(), contrib));
        }
    }
    let mut merged: Vec<ScoredChunk> = fused
        .into_iter()
        .map(|(source_id, (text, score))| ScoredChunk {
            source_id,
            text,
            score,
        })
        .collect();
    merged.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.source_id.cmp(&b.source_id))
    });
    merged.truncate(top_k);
    merged
}

#[cfg(test)]
#[path = "bm25_tests.rs"]
mod tests;
