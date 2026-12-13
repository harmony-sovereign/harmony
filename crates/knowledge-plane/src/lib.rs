//! Knowledge plane for federated RAG: chunking, embeddings, a persistent
//! local vector index, LSH routing keys, and peer-ranking helpers.
//!
//! Everything here is pure Rust (no C++ build). The [`VectorStore`] trait
//! keeps [`LocalVectorStore`] swappable for LanceDB later.
//!
//! This crate knows nothing about the network: `node-daemon` connects it to
//! the control plane over QUIC and implements [`FederatedRetriever`].
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod anti_rot;
pub mod bm25;
pub mod chunker;
pub mod citations;
pub mod dedup;
pub mod embedding;
pub mod enrich;
pub mod hrw;
pub mod knowledge_fs;
pub mod local_store;
pub mod lsh;
pub mod modality;
pub mod rag_route;
pub mod rerank;
pub mod retriever;
pub mod store;

pub use anti_rot::{
    prune_and_order_u_curve, u_curve_place, AssembledPassage, AssembledRagContext,
    DEFAULT_RAG_MAX_CONTEXT_TOKENS,
};
pub use bm25::{
    reciprocal_rank_fusion, LexicalBm25Index, DEFAULT_RRF_K, MAX_BM25_QUERY_TERMS,
    MAX_RAG_QUERY_TEXT_BYTES,
};
pub use chunker::{chunk_text, is_knowledge_file, DEFAULT_CHUNK_CHARS};
pub use citations::{parse_source_id, CitationAliasRegistry, SourceCitationEntry};
pub use dedup::{
    compress_chunk_zstd, compress_payload_zstd, compute_normalized_blake3, decompress_chunk_zstd,
    decompress_payload_zstd, normalize_document_text, StoredDocumentRecord, DEFAULT_ZSTD_LEVEL,
    MAX_DECOMPRESSED_CHUNK_BYTES,
};
pub use embedding::{
    fnv1a64, DeterministicHashEmbedder, EmbeddingApi, EmbeddingProvider, HttpEmbeddingProvider,
};
pub use enrich::{ChunkEnricher, ContextualChunkEnricher, StructuralChunkEnricher};
pub use hrw::{hrw_select_owners, hrw_weight};
pub use knowledge_fs::{
    collect_indexable_files, is_excluded_secret_or_hidden_name, read_contained_knowledge_file,
    DEFAULT_MAX_INDEXABLE_FILES, DEFAULT_MAX_WALK_DEPTH, MAX_INDEXABLE_FILE_BYTES,
};
pub use local_store::{
    ingest_document, ingest_document_with_enricher, ingest_prepared_chunks,
    is_broad_overview_query, DeleteDocumentOutcome, LocalVectorStore, StageOneCommitOutcome,
    MAX_TOP_K,
};
pub use lsh::{swarm_hasher, LshHasher};
pub use modality::{
    chunk_extracted_document, DocumentModality, ExtractedDocument, ExtractedSection,
    MediaCaptionHook, ModalityExtractor, ModalityRegistry,
};
pub use protocol::turboquant;
pub use rag_route::{
    route_rag_silos, RagRoutePeer, TokenBloomFilter, BLOOM_NUM_HASHES, BLOOM_WORDS_U64,
};
pub use rerank::{ChunkReranker, HybridChunkReranker};
pub use retriever::{
    merge_top_k, rank_peers, rank_peers_with_sketches, FederatedRetriever, RetrievedChunk,
};
pub use store::VectorStore;

use thiserror::Error;

#[derive(Error, Debug)]
pub enum KnowledgeError {
    #[error("Vector store error: {0}")]
    StoreError(String),
    #[error("LSH hashing error: {0}")]
    LshError(String),
    #[error("Retrieval error: {0}")]
    RetrievalError(String),
    #[error("Embedding error: {0}")]
    Embedding(String),
    #[error("Index persistence error: {0}")]
    Persist(String),
}

pub type Result<T> = std::result::Result<T, KnowledgeError>;
