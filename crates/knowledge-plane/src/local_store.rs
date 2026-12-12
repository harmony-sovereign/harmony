//! `LocalVectorStore`: a pure-Rust, persistent, cosine-similarity chunk index
//! with LSH signatures.
//!
//! Storage is a flat list of unit-length embeddings, searched by dot product
//! (exact). Past a few hundred chunks the LSH signatures prune candidates
//! before scoring. The index is persisted with `bincode`. The [`VectorStore`]
//! trait stays the seam for swapping in LanceDB later.

use crate::bm25::{reciprocal_rank_fusion, LexicalBm25Index, DEFAULT_RRF_K};
use crate::chunker::chunk_text;
use crate::dedup::{
    compress_chunk_zstd, compute_normalized_blake3, decompress_chunk_zstd, StoredDocumentRecord,
};
use crate::embedding::EmbeddingProvider;
use crate::enrich::ChunkEnricher;
use crate::lsh::{swarm_hasher, LshHasher};
use crate::rag_route::TokenBloomFilter;
use crate::store::VectorStore;
use crate::{KnowledgeError, Result};
use async_trait::async_trait;
use bincode::Options;
use protocol::{PublishCentroids, RagDocumentMetadata, ScoredChunk};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;

pub use crate::knowledge_fs::{
    collect_indexable_files, is_excluded_secret_or_hidden_name, read_contained_knowledge_file,
    DEFAULT_MAX_INDEXABLE_FILES, DEFAULT_MAX_WALK_DEPTH, MAX_INDEXABLE_FILE_BYTES,
};

/// Most chunks any single query may return.
pub const MAX_TOP_K: u32 = 32;
/// Below this many chunks an exact scan is cheaper than pruning.
const PRUNE_THRESHOLD: usize = 512;
/// Chunks farther than this (bits) from every query key are skipped when pruning.
const PRUNE_HAMMING: u32 = 24;
/// Signatures within this many bits are merged into one published centroid.
const CENTROID_RADIUS: u32 = 12;
const MAX_CENTROIDS: usize = 256;
/// Refuse to load an index file larger than this.
const MAX_INDEX_BYTES: u64 = 512 * 1024 * 1024;
const INDEX_MAGIC: u32 = 0x4149_5358; // "AISX"
const INDEX_VERSION: u32 = 3;
/// Chunks embedded per provider call during ingestion.
const EMBED_BATCH: usize = 16;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct StoredChunk {
    cid: String,
    compressed_text: Vec<u8>,
    uncompressed_len: u32,
    /// Unit length (empty when `compressed_only == true` and `sketch` is populated, or before Stage 2).
    embedding: Vec<f32>,
    signature: u64,
    #[serde(default)]
    sketch: Option<protocol::TurboQuantVector>,
}

impl StoredChunk {
    fn decompress_text(&self) -> Result<String> {
        decompress_chunk_zstd(&self.compressed_text, self.uncompressed_len)
    }
}

#[derive(Serialize, Deserialize)]
struct Snapshot {
    magic: u32,
    version: u32,
    embedder_id: String,
    dim: u32,
    chunks: Vec<StoredChunk>,
    /// Content hash per ingested source file, to skip unchanged files.
    sources: BTreeMap<String, u64>,
    #[serde(default)]
    compressed_only: bool,
    #[serde(default)]
    documents: BTreeMap<String, StoredDocumentRecord>,
    #[serde(default)]
    corpus_epoch: u64,
}

/// Outcome of Stage-1 synchronous lexical ingestion in [`LocalVectorStore::commit_lexical_stage_one`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageOneCommitOutcome {
    pub document_id: String,
    pub blake3_hex: String,
    pub blake3_bytes: [u8; 32],
    pub deduplicated: bool,
    pub filename: String,
    pub chunks_indexed: usize,
    pub total_documents: usize,
    /// `(cid, embed_text)` pairs needing background Stage-2 TurboQuant embedding (empty if `deduplicated`).
    pub pending_embed_chunks: Vec<(String, String)>,
}

/// Outcome of deleting or detaching a tag from a document via [`LocalVectorStore::delete_document`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeleteDocumentOutcome {
    pub deleted: bool,
    pub tag_detached_only: bool,
    pub chunks_removed: usize,
    pub total_documents: usize,
}

pub struct LocalVectorStore {
    embedder_id: String,
    dim: usize,
    hasher: LshHasher,
    tq_codec: protocol::TurboQuantCodec,
    compressed_only: bool,
    chunks: Vec<StoredChunk>,
    sources: BTreeMap<String, u64>,
    documents: BTreeMap<String, StoredDocumentRecord>,
    blake3_to_doc: HashMap<String, String>,
    cid_to_doc: HashMap<String, String>,
    corpus_epoch: u64,
    bm25: Option<LexicalBm25Index>,
    bloom: TokenBloomFilter,
}

fn matches_document_id(doc: &StoredDocumentRecord, requested: &str) -> bool {
    let key = requested.trim();
    if key.is_empty() {
        return false;
    }
    doc.document_id == key
        || doc.blake3_hex == key
        || (key.len() >= 8 && doc.blake3_hex.starts_with(key))
        || (key.len() >= 8 && doc.document_id.starts_with(key))
}

/// Return `true` when `query` asks for a broad document overview/summary rather than a narrow fact lookup.
pub fn is_broad_overview_query(query: &str) -> bool {
    let lower = query.to_ascii_lowercase();
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect();
    if tokens.is_empty() {
        return true;
    }
    const OVERVIEW_CUES: &[&str] = &[
        "summarize",
        "summarise",
        "summary",
        "overview",
        "describe",
        "tldr",
        "outline",
        "takeaways",
        "highlights",
    ];
    const OVERVIEW_PHRASES: &[&str] = &[
        "what is this",
        "what s this",
        "what is in",
        "what s in",
        "tell me about",
        "explain this",
        "explain the document",
        "document attached",
        "attached document",
        "attached file",
        "attached pdf",
        "provide context",
        "give context",
        "uploaded document",
        "uploaded file",
        "uploaded pdf",
        "this document",
        "this file",
        "this pdf",
        "entire document",
        "whole document",
        "key points",
        "main points",
    ];
    let normalized_spaces = tokens.join(" ");
    let has_cue = tokens.iter().any(|t| OVERVIEW_CUES.contains(t))
        || OVERVIEW_PHRASES
            .iter()
            .any(|p| normalized_spaces.contains(p));
    if !has_cue {
        return false;
    }
    const GENERIC_WORDS: &[&str] = &[
        "the",
        "a",
        "an",
        "this",
        "that",
        "these",
        "those",
        "is",
        "are",
        "was",
        "were",
        "be",
        "about",
        "for",
        "of",
        "in",
        "on",
        "to",
        "with",
        "from",
        "and",
        "or",
        "me",
        "please",
        "can",
        "you",
        "could",
        "would",
        "what",
        "whats",
        "s",
        "does",
        "do",
        "did",
        "how",
        "say",
        "says",
        "attached",
        "attach",
        "attachment",
        "uploaded",
        "document",
        "documents",
        "doc",
        "docs",
        "file",
        "files",
        "pdf",
        "pdfs",
        "text",
        "paper",
        "report",
        "summarize",
        "summarise",
        "summary",
        "overview",
        "describe",
        "explain",
        "outline",
        "tldr",
        "highlights",
        "takeaways",
        "key",
        "main",
        "points",
        "content",
        "contents",
        "tell",
        "give",
        "provide",
        "all",
        "entire",
        "whole",
        "it",
        "its",
        "briefly",
        "brief",
        "tl",
        "dr",
    ];
    let specific_terms = tokens.iter().filter(|t| !GENERIC_WORDS.contains(t)).count();
    specific_terms <= 1
}

fn normalized(mut v: Vec<f32>) -> Result<Vec<f32>> {
    if v.iter().any(|x| !x.is_finite()) {
        return Err(KnowledgeError::StoreError(
            "embedding has non-finite values".into(),
        ));
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
    Ok(v)
}

fn codec() -> impl Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_little_endian()
        .with_limit(MAX_INDEX_BYTES)
}

impl LocalVectorStore {
    pub fn new(embedder_id: impl Into<String>, dim: usize) -> Self {
        Self {
            embedder_id: embedder_id.into(),
            dim,
            hasher: swarm_hasher(),
            tq_codec: protocol::TurboQuantCodec::default(),
            compressed_only: false,
            chunks: Vec::new(),
            sources: BTreeMap::new(),
            documents: BTreeMap::new(),
            blake3_to_doc: HashMap::new(),
            cid_to_doc: HashMap::new(),
            corpus_epoch: 0,
            bm25: LexicalBm25Index::new_in_ram().ok(),
            bloom: TokenBloomFilter::new(),
        }
    }

    /// Create a TurboQuant-compressed local vector store (~3.5 bits/dim PolarQuant + 1-bit QJL)
    /// that drops raw `f32` vectors in RAM while retaining high-recall unbiased inner-product search.
    pub fn new_turboquant(embedder_id: impl Into<String>, dim: usize) -> Self {
        Self {
            embedder_id: embedder_id.into(),
            dim,
            hasher: swarm_hasher(),
            tq_codec: protocol::TurboQuantCodec::default(),
            compressed_only: true,
            chunks: Vec::new(),
            sources: BTreeMap::new(),
            documents: BTreeMap::new(),
            blake3_to_doc: HashMap::new(),
            cid_to_doc: HashMap::new(),
            corpus_epoch: 0,
            bm25: LexicalBm25Index::new_in_ram().ok(),
            bloom: TokenBloomFilter::new(),
        }
    }

    /// Total compressed chunk text bytes across all indexed documents.
    pub fn compressed_text_bytes(&self) -> usize {
        self.chunks.iter().map(|c| c.compressed_text.len()).sum()
    }

    /// Number of deduplicated documents currently registered in the store.
    pub fn total_documents(&self) -> usize {
        self.documents.len()
    }

    /// Monotonic corpus mutation epoch.
    pub fn corpus_epoch(&self) -> u64 {
        self.corpus_epoch
    }

    /// Look up the 8-char BLAKE3 prefix and canonical filename for a chunk `cid`.
    pub fn document_provenance_for_cid(&self, cid: &str) -> Option<(String, String)> {
        let doc_id = self.cid_to_doc.get(cid)?;
        let doc = self.documents.get(doc_id)?;
        let prefix = doc.blake3_hex.get(..8).unwrap_or(&doc.blake3_hex);
        Some((prefix.to_string(), doc.filename.clone()))
    }

    /// Total in-RAM vector bytes consumed across all stored chunks.
    pub fn vector_memory_bytes(&self) -> usize {
        self.chunks
            .iter()
            .map(|c| {
                if self.compressed_only {
                    c.sketch.as_ref().map_or(0, |s| s.wire_bytes())
                } else {
                    c.embedding.len() * 4
                }
            })
            .sum()
    }

    pub fn embedder_id(&self) -> &str {
        &self.embedder_id
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// LSH routing signature for a query embedding.
    pub fn signature(&self, embedding: &[f32]) -> u64 {
        self.hasher.hash(embedding)
    }

    /// Add (or replace, by `cid`) a chunk.
    pub fn add_chunk(&mut self, cid: String, text: String, embedding: Vec<f32>) -> Result<()> {
        if embedding.len() != self.dim {
            return Err(KnowledgeError::StoreError(format!(
                "embedding has {} dimensions, store expects {}",
                embedding.len(),
                self.dim
            )));
        }
        let embedding = normalized(embedding)?;
        let signature = self.hasher.hash(&embedding);
        let sketch = Some(self.tq_codec.quantize_one(&embedding));
        let stored_embedding = if self.compressed_only {
            Vec::new()
        } else {
            embedding
        };
        let (compressed_text, uncompressed_len) = compress_chunk_zstd(&text)?;
        let chunk = StoredChunk {
            signature,
            cid: cid.clone(),
            compressed_text,
            uncompressed_len,
            embedding: stored_embedding,
            sketch,
        };
        let replaced = match self.chunks.iter_mut().find(|c| c.cid == chunk.cid) {
            Some(existing) => {
                *existing = chunk;
                true
            }
            None => {
                self.chunks.push(chunk);
                false
            }
        };
        if !text.is_empty() {
            if let Some(bm25) = &mut self.bm25 {
                bm25.upsert_chunk(&cid, &text)?;
            }
            if replaced {
                self.rebuild_bloom();
            } else {
                self.bloom.insert_text(&text);
            }
        } else if replaced {
            if let Some(bm25) = &mut self.bm25 {
                let _ = bm25.upsert_chunk(&cid, "");
            }
            self.rebuild_bloom();
        }
        Ok(())
    }

    fn rebuild_bloom(&mut self) {
        let mut bloom = TokenBloomFilter::new();
        for chunk in &self.chunks {
            if let Ok(text) = chunk.decompress_text() {
                if !text.is_empty() {
                    bloom.insert_text(&text);
                }
            }
        }
        self.bloom = bloom;
    }

    /// Stage 1 (< 15 ms): normalize & BLAKE3-deduplicate; on cache miss, zstd-compress chunks,
    /// batch-commit Tantivy BM25, update lexical Bloom filter, and queue Stage-2 dense backfill.
    /// On BLAKE3 hit, attach `tags` + `filename` alias without re-chunking or re-indexing.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_lexical_stage_one(
        &mut self,
        filename: &str,
        normalized_text: &str,
        display_chunks: &[String],
        embed_chunks: &[String],
        tags: &[String],
        source_peer: &str,
        timestamp_ms: u64,
    ) -> Result<StageOneCommitOutcome> {
        if display_chunks.len() != embed_chunks.len() {
            return Err(KnowledgeError::StoreError(
                "display_chunks and embed_chunks lengths must match".into(),
            ));
        }
        if normalized_text.trim().is_empty() || display_chunks.is_empty() {
            return Err(KnowledgeError::StoreError(
                "document content must not be empty".into(),
            ));
        }
        let (document_id, blake3_hex, blake3_bytes) = compute_normalized_blake3(normalized_text);
        let canonical_name = filename.trim();
        let canonical_name = if canonical_name.is_empty() {
            format!("{document_id}.txt")
        } else {
            canonical_name.to_string()
        };

        if let Some(existing_id) = self.blake3_to_doc.get(&blake3_hex).cloned() {
            if let Some(doc) = self.documents.get_mut(&existing_id) {
                doc.aliases.insert(canonical_name);
                for tag in tags {
                    let clean = tag.trim();
                    if !clean.is_empty() {
                        doc.tags.insert(clean.to_string());
                    }
                }
                self.corpus_epoch = self.corpus_epoch.saturating_add(1);
                return Ok(StageOneCommitOutcome {
                    document_id: doc.document_id.clone(),
                    blake3_hex,
                    blake3_bytes,
                    deduplicated: true,
                    filename: doc.filename.clone(),
                    chunks_indexed: 0,
                    total_documents: self.documents.len(),
                    pending_embed_chunks: Vec::new(),
                });
            }
        }

        let doc_prefix = &document_id[..8];
        let mut new_chunks = Vec::with_capacity(display_chunks.len());
        let mut bm25_batch = Vec::with_capacity(display_chunks.len());
        let mut pending_embed_chunks = Vec::with_capacity(display_chunks.len());
        let mut chunk_cids = Vec::with_capacity(display_chunks.len());
        let mut compressed_bytes = 0usize;

        for (idx, (disp, emb_text)) in display_chunks.iter().zip(embed_chunks.iter()).enumerate() {
            let cid = format!("{canonical_name}#{doc_prefix}#{idx}");
            let (compressed_text, uncompressed_len) = compress_chunk_zstd(disp)?;
            compressed_bytes = compressed_bytes.saturating_add(compressed_text.len());
            new_chunks.push(StoredChunk {
                cid: cid.clone(),
                compressed_text,
                uncompressed_len,
                embedding: Vec::new(),
                signature: 0,
                sketch: None,
            });
            bm25_batch.push((cid.clone(), emb_text.clone()));
            pending_embed_chunks.push((cid.clone(), emb_text.clone()));
            chunk_cids.push(cid);
        }

        if let Some(bm25) = &mut self.bm25 {
            bm25.upsert_chunks_batch(&bm25_batch)?;
        }
        for (_, emb_text) in &bm25_batch {
            if !emb_text.is_empty() {
                self.bloom.insert_text(emb_text);
            }
        }
        for cid in &chunk_cids {
            self.cid_to_doc.insert(cid.clone(), document_id.clone());
        }
        self.chunks.extend(new_chunks);

        let mut tag_set = BTreeSet::new();
        for tag in tags {
            let clean = tag.trim();
            if !clean.is_empty() {
                tag_set.insert(clean.to_string());
            }
        }
        let mut aliases = BTreeSet::new();
        aliases.insert(canonical_name.clone());

        self.documents.insert(
            document_id.clone(),
            StoredDocumentRecord {
                document_id: document_id.clone(),
                blake3_hex: blake3_hex.clone(),
                blake3_bytes,
                filename: canonical_name.clone(),
                aliases,
                tags: tag_set,
                chunk_cids: chunk_cids.clone(),
                compressed_bytes,
                raw_bytes: normalized_text.len(),
                source_peer: source_peer.to_string(),
                timestamp_ms,
                vectors_ready: false,
            },
        );
        self.blake3_to_doc
            .insert(blake3_hex.clone(), document_id.clone());
        self.corpus_epoch = self.corpus_epoch.saturating_add(1);

        Ok(StageOneCommitOutcome {
            document_id,
            blake3_hex,
            blake3_bytes,
            deduplicated: false,
            filename: canonical_name,
            chunks_indexed: chunk_cids.len(),
            total_documents: self.documents.len(),
            pending_embed_chunks,
        })
    }
    /// Stage 2: attach `TurboQuantVector` sketches and 64-bit LSH signatures to committed chunks,
    /// mark `vectors_ready = true`, and bump `corpus_epoch`. Returns `true` if document still existed.
    pub fn apply_dense_backfill(
        &mut self,
        document_id: &str,
        embeddings: Vec<Vec<f32>>,
    ) -> Result<bool> {
        let Some(cids) = self
            .documents
            .get(document_id)
            .map(|doc| doc.chunk_cids.clone())
        else {
            return Ok(false);
        };
        if embeddings.len() != cids.len() {
            return Err(KnowledgeError::Embedding(format!(
                "expected {} embeddings for document {}, got {}",
                cids.len(),
                document_id,
                embeddings.len()
            )));
        }
        let mut unit_vecs = Vec::with_capacity(embeddings.len());
        for emb in embeddings {
            if emb.len() != self.dim {
                return Err(KnowledgeError::StoreError(format!(
                    "embedding has {} dimensions, store expects {}",
                    emb.len(),
                    self.dim
                )));
            }
            unit_vecs.push(normalized(emb)?);
        }

        let mut updates: HashMap<&str, Vec<f32>> = cids
            .iter()
            .zip(unit_vecs)
            .map(|(cid, unit)| (cid.as_str(), unit))
            .collect();
        for chunk in &mut self.chunks {
            if let Some(unit) = updates.remove(chunk.cid.as_str()) {
                let sig = self.hasher.hash(&unit);
                let sketch = Some(self.tq_codec.quantize_one(&unit));
                let stored = if self.compressed_only {
                    Vec::new()
                } else {
                    unit
                };
                chunk.signature = sig;
                chunk.sketch = sketch;
                chunk.embedding = stored;
            }
        }
        if let Some(doc) = self.documents.get_mut(document_id) {
            doc.vectors_ready = true;
        }
        self.corpus_epoch = self.corpus_epoch.saturating_add(1);
        Ok(true)
    }

    /// List all stored documents (optionally filtered by `tag`), sorted by `timestamp_ms` desc then `document_id`.
    pub fn list_documents(&self, tag_filter: Option<&str>) -> Vec<RagDocumentMetadata> {
        let filter = tag_filter.map(str::trim).filter(|s| !s.is_empty());
        let mut docs: Vec<RagDocumentMetadata> = self
            .documents
            .values()
            .filter(|doc| filter.is_none_or(|t| doc.tags.contains(t)))
            .map(|doc| RagDocumentMetadata {
                document_id: doc.document_id.clone(),
                blake3_hex: doc.blake3_hex.clone(),
                filename: doc.filename.clone(),
                chunks: u32::try_from(doc.chunk_cids.len()).unwrap_or(u32::MAX),
                compressed_bytes: doc.compressed_bytes as u64,
                source_peer: doc.source_peer.clone(),
                timestamp_ms: doc.timestamp_ms,
                tags: doc.tags.iter().cloned().collect(),
                vectors_ready: doc.vectors_ready,
            })
            .collect();
        docs.sort_by(|a, b| {
            b.timestamp_ms
                .cmp(&a.timestamp_ms)
                .then_with(|| a.document_id.cmp(&b.document_id))
        });
        docs
    }

    /// Delete by `document_id` or full `blake3_hex`. When `tag` is `Some(t)` and other tags remain,
    /// detaches only `t`; otherwise removes all chunks, BM25 entries, and rebuilds Bloom + centroids.
    pub fn delete_document(
        &mut self,
        id_or_blake3: &str,
        tag: Option<&str>,
    ) -> Result<DeleteDocumentOutcome> {
        let key = id_or_blake3.trim();
        let Some(doc_id) = (if self.documents.contains_key(key) {
            Some(key.to_string())
        } else {
            self.blake3_to_doc.get(key).cloned()
        }) else {
            return Ok(DeleteDocumentOutcome {
                deleted: false,
                tag_detached_only: false,
                chunks_removed: 0,
                total_documents: self.documents.len(),
            });
        };

        if let Some(tag_val) = tag.map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(doc) = self.documents.get_mut(&doc_id) {
                if doc.tags.contains(tag_val) && doc.tags.len() > 1 {
                    doc.tags.remove(tag_val);
                    self.corpus_epoch = self.corpus_epoch.saturating_add(1);
                    return Ok(DeleteDocumentOutcome {
                        deleted: true,
                        tag_detached_only: true,
                        chunks_removed: 0,
                        total_documents: self.documents.len(),
                    });
                }
                if !doc.tags.is_empty() && !doc.tags.contains(tag_val) {
                    return Ok(DeleteDocumentOutcome {
                        deleted: false,
                        tag_detached_only: false,
                        chunks_removed: 0,
                        total_documents: self.documents.len(),
                    });
                }
            }
        }

        let Some(doc) = self.documents.remove(&doc_id) else {
            return Ok(DeleteDocumentOutcome {
                deleted: false,
                tag_detached_only: false,
                chunks_removed: 0,
                total_documents: self.documents.len(),
            });
        };
        self.blake3_to_doc.remove(&doc.blake3_hex);
        let cid_set: HashSet<&str> = doc.chunk_cids.iter().map(String::as_str).collect();
        let before = self.chunks.len();
        self.chunks.retain(|c| !cid_set.contains(c.cid.as_str()));
        let chunks_removed = before - self.chunks.len();
        for cid in &doc.chunk_cids {
            self.cid_to_doc.remove(cid);
        }
        if let Some(bm25) = &mut self.bm25 {
            bm25.remove_cids(&doc.chunk_cids)?;
        }
        self.rebuild_bloom();
        self.corpus_epoch = self.corpus_epoch.saturating_add(1);

        Ok(DeleteDocumentOutcome {
            deleted: true,
            tag_detached_only: false,
            chunks_removed,
            total_documents: self.documents.len(),
        })
    }

    /// Remove every chunk of `source` (cids are `"{source}#{n}"`); returns how many.
    pub fn remove_source(&mut self, source: &str) -> usize {
        let prefix = format!("{source}#");
        let before = self.chunks.len();
        self.chunks.retain(|c| !c.cid.starts_with(&prefix));
        self.sources.remove(source);
        let removed = before - self.chunks.len();
        if removed > 0 {
            if let Some(bm25) = &mut self.bm25 {
                let _ = bm25.remove_source(source);
            }
            self.rebuild_bloom();
        }
        removed
    }

    pub fn source_hash(&self, source: &str) -> Option<u64> {
        self.sources.get(source).copied()
    }

    pub fn set_source_hash(&mut self, source: &str, hash: u64) {
        self.sources.insert(source.to_string(), hash);
    }

    /// Names of the sources currently indexed.
    pub fn sources(&self) -> Vec<String> {
        self.sources.keys().cloned().collect()
    }

    /// Top-`k` chunks by cosine similarity. `lsh_keys` (query signatures) let
    /// large stores skip far-away chunks; small stores are scanned exactly.
    pub fn search(&self, query: &[f32], lsh_keys: &[u64], k: u32) -> Result<Vec<ScoredChunk>> {
        if query.len() != self.dim {
            return Err(KnowledgeError::RetrievalError(format!(
                "query has {} dimensions, store holds {}",
                query.len(),
                self.dim
            )));
        }
        let k = k.clamp(1, MAX_TOP_K) as usize;
        let query = normalized(query.to_vec())?;

        let near = |c: &&StoredChunk| {
            lsh_keys
                .iter()
                .any(|&key| LshHasher::hamming(key, c.signature) <= PRUNE_HAMMING)
        };
        let mut candidates: Vec<&StoredChunk> = Vec::new();
        if self.chunks.len() >= PRUNE_THRESHOLD && !lsh_keys.is_empty() {
            candidates = self.chunks.iter().filter(near).collect();
        }
        // Pruning must never starve the result: fall back to an exact scan.
        if candidates.len() < k {
            candidates = self.chunks.iter().collect();
        }

        let prepared_q = self
            .compressed_only
            .then(|| self.tq_codec.prepare_query(&query));
        let mut scored: Vec<(f32, &StoredChunk)> = candidates
            .into_iter()
            .map(|c| {
                let sim = if !c.embedding.is_empty() {
                    c.embedding.iter().zip(&query).map(|(a, b)| a * b).sum()
                } else if let (Some(prep), Some(sk)) = (prepared_q.as_ref(), c.sketch.as_ref()) {
                    self.tq_codec.asymmetric_dot(prep, sk)
                } else {
                    0.0
                };
                (sim, c)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cid.cmp(&b.1.cid)));
        Ok(scored
            .into_iter()
            .take(k)
            .map(|(score, c)| ScoredChunk {
                source_id: c.cid.clone(),
                text: c.decompress_text().unwrap_or_default(),
                score,
            })
            .collect())
    }

    /// Hybrid dense cosine / TurboQuant + Tantivy BM25 search fused with Reciprocal Rank Fusion (`k = 60`).
    ///
    /// Falls back to ascending chunk order (`0..k`) when `query_text` is a broad overview/summary
    /// query or matches zero BM25 keywords across the corpus.
    pub fn search_hybrid(
        &self,
        query: &[f32],
        query_text: Option<&str>,
        lsh_keys: &[u64],
        k: u32,
    ) -> Result<Vec<ScoredChunk>> {
        let k_clamped = k.clamp(1, MAX_TOP_K) as usize;
        let trimmed_qt = query_text.map(str::trim).filter(|s| !s.is_empty());
        if let Some(qt) = trimmed_qt {
            if is_broad_overview_query(qt) {
                return self.sequential_chunks(k_clamped);
            }
        }
        let dense_hits = self.search(query, lsh_keys, MAX_TOP_K)?;
        let Some(qt) = trimmed_qt else {
            return Ok(dense_hits.into_iter().take(k_clamped).collect());
        };
        let Some(bm25) = &self.bm25 else {
            return Ok(dense_hits.into_iter().take(k_clamped).collect());
        };
        let lexical_hits = bm25.search_bm25(qt, MAX_TOP_K)?;
        if lexical_hits.is_empty() {
            return self.sequential_chunks(k_clamped);
        }

        let dense_scores: HashMap<&str, f32> = dense_hits
            .iter()
            .map(|c| (c.source_id.as_str(), c.score))
            .collect();
        let mut fused =
            reciprocal_rank_fusion(&dense_hits, &lexical_hits, DEFAULT_RRF_K, k_clamped);
        let max_rrf = 2.0f32 / (DEFAULT_RRF_K + 1.0);
        for chunk in &mut fused {
            let dense_s = dense_scores
                .get(chunk.source_id.as_str())
                .copied()
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
            let norm_rrf = (chunk.score / max_rrf).clamp(0.0, 1.0);
            chunk.score = 0.35 * dense_s + 0.65 * norm_rrf;
        }
        fused.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.source_id.cmp(&b.source_id))
        });
        Ok(fused)
    }

    /// Return chunks `0..limit` across ingested documents in ascending `(document, chunk_index)` order.
    pub fn sequential_chunks(&self, limit: usize) -> Result<Vec<ScoredChunk>> {
        if limit == 0 || self.chunks.is_empty() {
            return Ok(Vec::new());
        }
        let cap = limit.clamp(1, MAX_TOP_K as usize);
        if !self.documents.is_empty() {
            let mut docs: Vec<&StoredDocumentRecord> = self.documents.values().collect();
            docs.sort_by(|a, b| {
                a.timestamp_ms
                    .cmp(&b.timestamp_ms)
                    .then_with(|| a.document_id.cmp(&b.document_id))
            });
            let doc_ids: Vec<String> = docs.into_iter().map(|d| d.document_id.clone()).collect();
            return self.chunks_for_documents(&doc_ids, cap);
        }
        let mut ordered: Vec<(String, usize, &StoredChunk)> = self
            .chunks
            .iter()
            .enumerate()
            .map(|(idx, c)| {
                let (name, _, parsed_idx) = crate::parse_source_id(&c.cid);
                (name, parsed_idx.unwrap_or(idx), c)
            })
            .collect();
        ordered.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cid.cmp(&b.2.cid))
        });
        Ok(ordered
            .into_iter()
            .take(cap)
            .enumerate()
            .map(|(rank, (_, _, c))| ScoredChunk {
                source_id: c.cid.clone(),
                text: c.decompress_text().unwrap_or_default(),
                score: (1.0 - (rank as f32) * 0.001).max(0.05),
            })
            .collect())
    }

    /// Return chunks belonging to `document_ids` (matching `document_id` or `blake3_hex`)
    /// ordered by `(document_order, chunk_index)` ascending up to `limit`.
    pub fn chunks_for_documents(
        &self,
        document_ids: &[String],
        limit: usize,
    ) -> Result<Vec<ScoredChunk>> {
        if limit == 0 || document_ids.is_empty() {
            return Ok(Vec::new());
        }
        let cap = limit.clamp(1, MAX_TOP_K as usize);
        let chunk_map: HashMap<&str, &StoredChunk> =
            self.chunks.iter().map(|c| (c.cid.as_str(), c)).collect();
        let mut matched_docs: Vec<&StoredDocumentRecord> = Vec::new();
        let mut seen_docs: HashSet<&str> = HashSet::new();
        for req_id in document_ids {
            for doc in self.documents.values() {
                if matches_document_id(doc, req_id) && seen_docs.insert(doc.document_id.as_str()) {
                    matched_docs.push(doc);
                }
            }
        }
        let mut out = Vec::new();
        for doc in matched_docs {
            let mut cids: Vec<(&str, usize)> = doc
                .chunk_cids
                .iter()
                .enumerate()
                .map(|(fallback_idx, cid)| {
                    let parsed = cid
                        .rsplit_once('#')
                        .and_then(|(_, suffix)| suffix.parse::<usize>().ok())
                        .unwrap_or(fallback_idx);
                    (cid.as_str(), parsed)
                })
                .collect();
            cids.sort_by_key(|&(_, idx)| idx);
            for (cid, _) in cids {
                if out.len() >= cap {
                    break;
                }
                if let Some(chunk) = chunk_map.get(cid) {
                    let rank = out.len();
                    out.push(ScoredChunk {
                        source_id: chunk.cid.clone(),
                        text: chunk.decompress_text().unwrap_or_default(),
                        score: (1.0 - (rank as f32) * 0.001).max(0.05),
                    });
                }
            }
            if out.len() >= cap {
                break;
            }
        }
        Ok(out)
    }

    /// Scoped hybrid retrieval: when `document_ids` is non-empty, restricts candidates to those
    /// documents and returns `chunk_index`-ordered chunks on broad overview queries or 0-BM25 overlap.
    pub fn search_hybrid_scoped(
        &self,
        query: &[f32],
        query_text: Option<&str>,
        lsh_keys: &[u64],
        k: u32,
        document_ids: &[String],
    ) -> Result<Vec<ScoredChunk>> {
        if document_ids.is_empty() {
            return self.search_hybrid(query, query_text, lsh_keys, k);
        }
        if query.len() != self.dim {
            return Err(KnowledgeError::RetrievalError(format!(
                "query has {} dimensions, store holds {}",
                query.len(),
                self.dim
            )));
        }
        let unit_query = normalized(query.to_vec())?;
        let k_clamped = k.clamp(1, MAX_TOP_K) as usize;

        let mut allowed_cids: HashSet<&str> = HashSet::new();
        for req_id in document_ids {
            for doc in self.documents.values() {
                if matches_document_id(doc, req_id) {
                    for cid in &doc.chunk_cids {
                        allowed_cids.insert(cid.as_str());
                    }
                }
            }
        }
        if allowed_cids.is_empty() {
            return Ok(Vec::new());
        }

        let trimmed_qt = query_text.map(str::trim).filter(|s| !s.is_empty());
        if trimmed_qt.is_none_or(is_broad_overview_query) {
            return self.chunks_for_documents(document_ids, k_clamped);
        }
        let qt = trimmed_qt.unwrap_or_default();

        let prepared_q = self
            .compressed_only
            .then(|| self.tq_codec.prepare_query(&unit_query));
        let mut dense_scored: Vec<(f32, &StoredChunk)> = self
            .chunks
            .iter()
            .filter(|c| allowed_cids.contains(c.cid.as_str()))
            .map(|c| {
                let sim = if !c.embedding.is_empty() {
                    c.embedding
                        .iter()
                        .zip(&unit_query)
                        .map(|(a, b)| a * b)
                        .sum()
                } else if let (Some(prep), Some(sk)) = (prepared_q.as_ref(), c.sketch.as_ref()) {
                    self.tq_codec.asymmetric_dot(prep, sk)
                } else {
                    0.0
                };
                (sim, c)
            })
            .collect();
        dense_scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cid.cmp(&b.1.cid)));
        let dense_hits: Vec<ScoredChunk> = dense_scored
            .into_iter()
            .map(|(score, c)| ScoredChunk {
                source_id: c.cid.clone(),
                text: c.decompress_text().unwrap_or_default(),
                score,
            })
            .collect();

        let Some(bm25) = &self.bm25 else {
            return Ok(dense_hits.into_iter().take(k_clamped).collect());
        };
        let lexical_hits: Vec<ScoredChunk> = bm25
            .search_bm25(qt, MAX_TOP_K)?
            .into_iter()
            .filter(|h| allowed_cids.contains(h.source_id.as_str()))
            .collect();
        if lexical_hits.is_empty() {
            return self.chunks_for_documents(document_ids, k_clamped);
        }

        let dense_scores: HashMap<&str, f32> = dense_hits
            .iter()
            .map(|c| (c.source_id.as_str(), c.score))
            .collect();
        let mut fused =
            reciprocal_rank_fusion(&dense_hits, &lexical_hits, DEFAULT_RRF_K, k_clamped);
        let max_rrf = 2.0f32 / (DEFAULT_RRF_K + 1.0);
        for chunk in &mut fused {
            let dense_s = dense_scores
                .get(chunk.source_id.as_str())
                .copied()
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
            let norm_rrf = (chunk.score / max_rrf).clamp(0.0, 1.0);
            chunk.score = 0.35 * dense_s + 0.65 * norm_rrf;
        }
        fused.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.source_id.cmp(&b.source_id))
        });
        Ok(fused)
    }

    /// Coarse description of what this store contains, for the swarm.
    pub fn advert(&self) -> PublishCentroids {
        let signatures: Vec<u64> = self
            .chunks
            .iter()
            .filter(|c| !c.embedding.is_empty() || c.sketch.is_some())
            .map(|c| c.signature)
            .collect();
        let bucket_keys = LshHasher::cluster_centroids(&signatures, CENTROID_RADIUS, MAX_CENTROIDS);
        let mut centroid_sketches = Vec::with_capacity(bucket_keys.len());
        for &centroid_sig in &bucket_keys {
            let mut mean = vec![0.0f32; self.dim];
            let mut count = 0usize;
            for chunk in &self.chunks {
                if chunk.embedding.is_empty() && chunk.sketch.is_none() {
                    continue;
                }
                if LshHasher::hamming(centroid_sig, chunk.signature) <= CENTROID_RADIUS {
                    if !chunk.embedding.is_empty() {
                        for (m, &v) in mean.iter_mut().zip(&chunk.embedding) {
                            *m += v;
                        }
                        count += 1;
                    } else if let Some(sk) = &chunk.sketch {
                        let approx = self.tq_codec.dequantize_one(sk);
                        for (m, v) in mean.iter_mut().zip(approx) {
                            *m += v;
                        }
                        count += 1;
                    }
                }
            }
            if count > 0 {
                if let Ok(unit) = normalized(mean) {
                    centroid_sketches.push(self.tq_codec.quantize_one(&unit));
                }
            }
        }
        let token_bloom_filter = if self.chunks.is_empty() {
            Vec::new()
        } else {
            self.bloom.to_words()
        };
        PublishCentroids {
            embedder_id: self.embedder_id.clone(),
            bucket_keys,
            num_chunks: u32::try_from(self.chunks.len()).unwrap_or(u32::MAX),
            embedding_dim: u16::try_from(self.dim).unwrap_or(u16::MAX),
            centroid_sketches,
            token_bloom_filter,
            num_documents: u32::try_from(self.documents.len()).unwrap_or(u32::MAX),
            corpus_epoch: self.corpus_epoch,
        }
    }

    /// Write the index atomically (temp file + rename). Blocking I/O: call
    /// from `spawn_blocking` in async code.
    pub fn save(&self, path: &Path) -> Result<()> {
        let snapshot = Snapshot {
            magic: INDEX_MAGIC,
            version: INDEX_VERSION,
            embedder_id: self.embedder_id.clone(),
            dim: u32::try_from(self.dim)
                .map_err(|_| KnowledgeError::Persist("dimension too large".into()))?,
            chunks: self.chunks.clone(),
            sources: self.sources.clone(),
            compressed_only: self.compressed_only,
            documents: self.documents.clone(),
            corpus_epoch: self.corpus_epoch,
        };
        let bytes = codec()
            .serialize(&snapshot)
            .map_err(|e| KnowledgeError::Persist(e.to_string()))?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| KnowledgeError::Persist(e.to_string()))?;
        }
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, &bytes)
            .map_err(|e| KnowledgeError::Persist(format!("{}: {e}", tmp.display())))?;
        std::fs::rename(&tmp, path)
            .map_err(|e| KnowledgeError::Persist(format!("{}: {e}", path.display())))
    }

    /// Load an index written by [`Self::save`]. Blocking I/O.
    pub fn load(path: &Path) -> Result<Self> {
        let meta = std::fs::metadata(path)
            .map_err(|e| KnowledgeError::Persist(format!("{}: {e}", path.display())))?;
        if meta.len() > MAX_INDEX_BYTES {
            return Err(KnowledgeError::Persist(format!(
                "index {} is larger than {MAX_INDEX_BYTES} bytes",
                path.display()
            )));
        }
        let bytes = std::fs::read(path)
            .map_err(|e| KnowledgeError::Persist(format!("{}: {e}", path.display())))?;
        let snapshot: Snapshot = codec().deserialize(&bytes).map_err(|e| {
            KnowledgeError::Persist(format!("corrupt index {}: {e}", path.display()))
        })?;
        if snapshot.magic != INDEX_MAGIC || snapshot.version != INDEX_VERSION {
            return Err(KnowledgeError::Persist(format!(
                "{} is not a version-{INDEX_VERSION} index",
                path.display()
            )));
        }
        let dim = snapshot.dim as usize;
        let mut pending_cids: HashSet<&str> = HashSet::new();
        let mut blake3_to_doc = HashMap::new();
        let mut cid_to_doc = HashMap::new();
        for (doc_id, doc) in &snapshot.documents {
            blake3_to_doc.insert(doc.blake3_hex.clone(), doc_id.clone());
            for cid in &doc.chunk_cids {
                cid_to_doc.insert(cid.clone(), doc_id.clone());
                if !doc.vectors_ready {
                    pending_cids.insert(cid.as_str());
                }
            }
        }
        if snapshot.chunks.iter().any(|c| {
            if pending_cids.contains(c.cid.as_str()) {
                c.sketch
                    .as_ref()
                    .is_some_and(|s| s.orig_dim as usize != dim)
            } else if snapshot.compressed_only {
                c.sketch.as_ref().is_none_or(|s| s.orig_dim as usize != dim)
            } else {
                c.embedding.len() != dim
            }
        }) {
            return Err(KnowledgeError::Persist(
                "index contains chunks of the wrong dimension".into(),
            ));
        }
        let mut bm25 = LexicalBm25Index::new_in_ram().ok();
        let mut bloom = TokenBloomFilter::new();
        let mut bm25_batch = Vec::with_capacity(snapshot.chunks.len());
        for chunk in &snapshot.chunks {
            if let Ok(text) = chunk.decompress_text() {
                if !text.is_empty() {
                    bm25_batch.push((chunk.cid.clone(), text.clone()));
                    bloom.insert_text(&text);
                }
            }
        }
        if let Some(idx) = &mut bm25 {
            let _ = idx.upsert_chunks_batch(&bm25_batch);
        }
        Ok(Self {
            embedder_id: snapshot.embedder_id,
            dim,
            hasher: swarm_hasher(),
            tq_codec: protocol::TurboQuantCodec::default(),
            compressed_only: snapshot.compressed_only,
            chunks: snapshot.chunks,
            sources: snapshot.sources,
            documents: snapshot.documents,
            blake3_to_doc,
            cid_to_doc,
            corpus_epoch: snapshot.corpus_epoch,
            bm25,
            bloom,
        })
    }
}

#[async_trait]
impl VectorStore for LocalVectorStore {
    async fn store_chunk(&mut self, cid: String, embedding: Vec<f32>) -> Result<()> {
        self.add_chunk(cid, String::new(), embedding)
    }

    async fn top_k(&self, query_embedding: Vec<f32>, k: u32) -> Result<Vec<String>> {
        Ok(self
            .search(&query_embedding, &[], k)?
            .into_iter()
            .map(|c| c.source_id)
            .collect())
    }
}

/// Chunk `text`, embed it in batches, and (re)index it under `source`.
/// Existing chunks of the same source are replaced. Returns the chunk count.
pub async fn ingest_document(
    store: &mut LocalVectorStore,
    embedder: &dyn EmbeddingProvider,
    source: &str,
    text: &str,
    max_chunk_chars: usize,
) -> Result<usize> {
    let chunks = chunk_text(text, max_chunk_chars);
    ingest_prepared_chunks(store, embedder, source, &chunks, &chunks).await
}

/// Chunk `text`, enrich each chunk with `enricher`, embed enriched chunks in batches,
/// and (re)index them under `source`. Returns the chunk count.
pub async fn ingest_document_with_enricher(
    store: &mut LocalVectorStore,
    embedder: &dyn EmbeddingProvider,
    enricher: &dyn ChunkEnricher,
    source: &str,
    text: &str,
    max_chunk_chars: usize,
) -> Result<usize> {
    let raw_chunks = chunk_text(text, max_chunk_chars);
    let enriched = enricher.enrich_chunks(source, text, &raw_chunks).await?;
    ingest_prepared_chunks(store, embedder, source, &enriched, &enriched).await
}

/// Index `stored_chunks` (displayed text) while embedding and BM25-indexing `embed_chunks`.
pub async fn ingest_prepared_chunks(
    store: &mut LocalVectorStore,
    embedder: &dyn EmbeddingProvider,
    source: &str,
    embed_chunks: &[String],
    stored_chunks: &[String],
) -> Result<usize> {
    if embed_chunks.len() != stored_chunks.len() {
        return Err(KnowledgeError::StoreError(
            "embed_chunks and stored_chunks lengths must match".into(),
        ));
    }
    let mut embeddings = Vec::with_capacity(embed_chunks.len());
    for batch in embed_chunks.chunks(EMBED_BATCH) {
        embeddings.extend(embedder.embed(batch).await?);
    }
    if embeddings.len() != embed_chunks.len() {
        return Err(KnowledgeError::Embedding(
            "provider returned the wrong number of embeddings".into(),
        ));
    }
    // Only touch the store once everything embedded successfully.
    store.remove_source(source);
    for (i, (chunk, embedding)) in stored_chunks.iter().zip(embeddings).enumerate() {
        store.add_chunk(format!("{source}#{i}"), chunk.clone(), embedding)?;
    }
    Ok(stored_chunks.len())
}

#[cfg(test)]
#[path = "local_store_tests.rs"]
mod tests;
