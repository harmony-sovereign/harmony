//! Embeddable Apache-2.0 Rust SDK for contributing local and in-memory
//! documents to a Harmony Sovereign federated RAG mesh in-process over mutual-TLS QUIC.
//!
//! External Rust applications can embed [`SwarmContributorNode`] directly
//! without spawning a separate `harmony` sidecar process.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use control_plane::{
    async_trait, AdmissionConfig, ControlPlaneNetwork, LayerPlan, NetworkConfig, RequestHandler,
};
use knowledge_plane::{
    collect_indexable_files, fnv1a64, ingest_document, read_contained_knowledge_file,
    DeterministicHashEmbedder, EmbeddingProvider, KnowledgeError, LocalVectorStore,
    DEFAULT_CHUNK_CHARS,
};
use protocol::{
    ExecutionMode, LayerRange, Message, NodeRole, PeerCapability, PeerId, PublishCentroids,
    RagQueryRequest, RagQueryResponse, RpcErrorCode,
};
use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, RwLock};
use std::time::Duration;
use thiserror::Error;
use tracing::{debug, info, warn};

/// Default offline hash-embedding dimensionality matching the swarm default.
pub const DEFAULT_EMBEDDING_DIM: usize = 256;
const INDEX_RELATIVE_PATH: &str = ".harmony/index.bin";
const MAX_KNOWLEDGE_FILE_BYTES: u64 = 5 * 1024 * 1024;
const MAX_WALK_DEPTH: usize = 8;
const MAX_FILES: usize = 10_000;

/// Errors returned when building, re-indexing, or shutting down a [`SwarmContributorNode`].
#[derive(Error, Debug)]
pub enum SwarmNodeError {
    /// Local filesystem or directory traversal error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Chunking, embedding, or vector index error.
    #[error("knowledge plane error: {0}")]
    Knowledge(#[from] KnowledgeError),

    /// Control-plane QUIC bind, dial, or registration error.
    #[error("control-plane network error: {0}")]
    Network(String),

    /// All configured bootstrap peers rejected or failed the connection attempt.
    #[error("failed to connect and register with bootstrap peers: {0}")]
    BootstrapUnreachable(String),

    /// Blocking worker task panicked.
    #[error("background blocking task failed: {0}")]
    TaskJoin(String),
}

/// Live telemetry snapshot for an embedded [`SwarmContributorNode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeStats {
    /// Total vector chunks currently indexed on this node.
    pub indexed_chunks: usize,
    /// Coarse 64-bit LSH centroids advertised to the swarm.
    pub lsh_centroids: usize,
    /// Cumulative `RagQueryRequest` RPCs answered over QUIC.
    pub served_rag_queries: u64,
}

struct SharedIndex {
    store: RwLock<LocalVectorStore>,
    served_queries: AtomicU64,
}

impl SharedIndex {
    fn new(store: LocalVectorStore) -> Self {
        Self {
            store: RwLock::new(store),
            served_queries: AtomicU64::new(0),
        }
    }

    fn advert(&self) -> PublishCentroids {
        self.store
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .advert()
    }

    fn chunk_count(&self) -> usize {
        self.store
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    fn stats(&self) -> NodeStats {
        let store = self.store.read().unwrap_or_else(PoisonError::into_inner);
        let ad = store.advert();
        NodeStats {
            indexed_chunks: store.len(),
            lsh_centroids: ad.bucket_keys.len(),
            served_rag_queries: self.served_queries.load(Ordering::Relaxed),
        }
    }
}

struct ContributorRequestHandler {
    index: Arc<SharedIndex>,
}

#[async_trait]
impl RequestHandler for ContributorRequestHandler {
    async fn handle(&self, _from: &PeerId, request: Message) -> Message {
        match request {
            Message::RagQueryRequest(RagQueryRequest {
                session_id,
                embedder_id,
                query_embedding,
                lsh_keys,
                top_k,
                query_text,
                document_ids,
            }) => {
                let expected_embedder = {
                    let store = self
                        .index
                        .store
                        .read()
                        .unwrap_or_else(PoisonError::into_inner);
                    store.embedder_id().to_string()
                };
                if embedder_id != expected_embedder {
                    return Message::error(
                        RpcErrorCode::BadRequest,
                        format!(
                            "embedder mismatch: node uses '{expected_embedder}', query asked for '{embedder_id}'"
                        ),
                    );
                }

                let index = self.index.clone();
                let search_res = tokio::task::spawn_blocking(move || {
                    let store = index.store.read().unwrap_or_else(PoisonError::into_inner);
                    store.search_hybrid_scoped(
                        &query_embedding,
                        query_text.as_deref(),
                        &lsh_keys,
                        top_k,
                        &document_ids,
                    )
                })
                .await;

                match search_res {
                    Ok(Ok(chunks)) => {
                        self.index.served_queries.fetch_add(1, Ordering::Relaxed);
                        Message::RagQueryResponse(RagQueryResponse { session_id, chunks })
                    }
                    Ok(Err(err)) => {
                        tracing::warn!(error = %err, "embedded knowledge search failed");
                        Message::sanitized_error(RpcErrorCode::BadRequest, err.to_string())
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "embedded knowledge search task panicked");
                        Message::sanitized_error(
                            RpcErrorCode::Internal,
                            format!("knowledge search task panicked: {err}"),
                        )
                    }
                }
            }
            _ => Message::error(
                RpcErrorCode::Unsupported,
                "embedded knowledge contributor serves RagQueryRequest only",
            ),
        }
    }
}

async fn collect_markdown_and_text_files(
    dir: &Path,
) -> Result<Vec<(String, PathBuf)>, SwarmNodeError> {
    let dir_owned = dir.to_path_buf();
    let files = tokio::task::spawn_blocking(move || {
        collect_indexable_files(
            &dir_owned,
            MAX_WALK_DEPTH,
            MAX_FILES,
            MAX_KNOWLEDGE_FILE_BYTES,
        )
    })
    .await
    .map_err(|e| SwarmNodeError::TaskJoin(e.to_string()))??;
    Ok(files)
}

async fn build_store_snapshot(
    knowledge_dir: Option<&Path>,
    in_memory_docs: &[(String, String)],
    embedder: &dyn EmbeddingProvider,
) -> Result<LocalVectorStore, SwarmNodeError> {
    let probe = embedder.embed(&["dimension probe".to_string()]).await?;
    let dim = probe.first().map_or(0, Vec::len);
    if dim == 0 {
        return Err(SwarmNodeError::Knowledge(KnowledgeError::Embedding(
            "embedding provider returned an empty vector".to_string(),
        )));
    }

    let mut store = if let Some(dir) = knowledge_dir {
        let index_path = dir.join(INDEX_RELATIVE_PATH);
        if tokio::fs::try_exists(&index_path).await.unwrap_or(false) {
            let load_path = index_path.clone();
            match tokio::task::spawn_blocking(move || LocalVectorStore::load(&load_path)).await {
                Ok(Ok(existing)) if existing.embedder_id() == embedder.id() => existing,
                _ => LocalVectorStore::new(embedder.id(), dim),
            }
        } else {
            LocalVectorStore::new(embedder.id(), dim)
        }
    } else {
        LocalVectorStore::new(embedder.id(), dim)
    };

    let mut valid_sources = BTreeSet::new();
    if let Some(dir) = knowledge_dir {
        let meta = tokio::fs::metadata(dir).await?;
        if !meta.is_dir() {
            return Err(SwarmNodeError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("{} is not a directory", dir.display()),
            )));
        }
        let files = collect_markdown_and_text_files(dir).await?;
        for (source, path) in &files {
            valid_sources.insert(source.clone());
            let root_owned = dir.to_path_buf();
            let path_owned = path.clone();
            let bytes = tokio::task::spawn_blocking(move || {
                read_contained_knowledge_file(&root_owned, &path_owned, MAX_KNOWLEDGE_FILE_BYTES)
            })
            .await
            .map_err(|e| SwarmNodeError::TaskJoin(e.to_string()))??;
            let hash = fnv1a64(&bytes);
            if store.source_hash(source) == Some(hash) {
                continue;
            }
            let Ok(text) = String::from_utf8(bytes) else {
                warn!(file = %path.display(), "skipping non-UTF-8 file");
                continue;
            };
            ingest_document(&mut store, embedder, source, &text, DEFAULT_CHUNK_CHARS).await?;
            store.set_source_hash(source, hash);
        }
    }

    for (doc_id, content) in in_memory_docs {
        let source = format!("mem:{doc_id}");
        valid_sources.insert(source.clone());
        let hash = fnv1a64(content.as_bytes());
        if store.source_hash(&source) != Some(hash) {
            ingest_document(&mut store, embedder, &source, content, DEFAULT_CHUNK_CHARS).await?;
            store.set_source_hash(&source, hash);
        }
    }

    for existing_source in store.sources() {
        if !valid_sources.contains(&existing_source) {
            store.remove_source(&existing_source);
        }
    }

    if let Some(dir) = knowledge_dir {
        let index_path = dir.join(INDEX_RELATIVE_PATH);
        let (returned_store, save_res) = tokio::task::spawn_blocking(move || {
            let saved = store.save(&index_path);
            (store, saved)
        })
        .await
        .map_err(|e| SwarmNodeError::TaskJoin(e.to_string()))?;
        if let Err(err) = save_res {
            debug!(error = %err, "persisting .harmony/index.bin cache skipped");
        }
        store = returned_store;
    }

    Ok(store)
}

/// Builder for configuring and launching an in-process [`SwarmContributorNode`].
pub struct SwarmNodeBuilder {
    listen_addr: SocketAddr,
    bootstrap_peers: Vec<String>,
    dns_seeds: Vec<String>,
    cluster_secret: Option<zeroize::Zeroizing<String>>,
    allow_unauthenticated_cluster: bool,
    knowledge_dir: Option<PathBuf>,
    in_memory_docs: Vec<(String, String)>,
    embedder: Option<Arc<dyn EmbeddingProvider>>,
}

impl std::fmt::Debug for SwarmNodeBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwarmNodeBuilder")
            .field("listen_addr", &self.listen_addr)
            .field("bootstrap_peers", &self.bootstrap_peers)
            .field("dns_seeds", &self.dns_seeds)
            .field(
                "cluster_secret",
                &self.cluster_secret.as_ref().map(|_| "[REDACTED]"),
            )
            .field(
                "allow_unauthenticated_cluster",
                &self.allow_unauthenticated_cluster,
            )
            .field("knowledge_dir", &self.knowledge_dir)
            .field("in_memory_docs_len", &self.in_memory_docs.len())
            .field("has_embedder", &self.embedder.is_some())
            .finish()
    }
}

impl Default for SwarmNodeBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SwarmNodeBuilder {
    /// Create a new contributor node builder bound to `127.0.0.1:0` by default.
    pub fn new() -> Self {
        Self {
            listen_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            bootstrap_peers: Vec::new(),
            dns_seeds: Vec::new(),
            cluster_secret: None,
            allow_unauthenticated_cluster: false,
            knowledge_dir: None,
            in_memory_docs: Vec::new(),
            embedder: None,
        }
    }

    /// Set the local UDP QUIC socket address to bind.
    pub fn listen_addr(mut self, addr: SocketAddr) -> Self {
        self.listen_addr = addr;
        self
    }

    /// Configure bootstrap peer addresses (`"host:port"` or pinned `"peer_id@host:port"`).
    pub fn bootstrap_peers(mut self, peers: Vec<String>) -> Self {
        self.bootstrap_peers = peers;
        self
    }

    /// Add a Kubernetes headless service or SRV DNS seed for automatic peer discovery.
    pub fn dns_seed(mut self, seed: impl Into<String>) -> Self {
        self.dns_seeds.push(seed.into());
        self
    }

    /// Require and present a shared cluster admission secret during QUIC peer registration.
    pub fn cluster_secret(mut self, secret: impl Into<String>) -> Self {
        let trimmed = secret.into().trim().to_string();
        if !trimmed.is_empty() {
            self.cluster_secret = Some(zeroize::Zeroizing::new(trimmed));
        }
        self
    }

    /// Explicitly permit binding a non-loopback socket without a shared `cluster_secret`.
    /// Not recommended outside isolated local testing.
    pub fn allow_unauthenticated_cluster(mut self, allow: bool) -> Self {
        self.allow_unauthenticated_cluster = allow;
        self
    }

    /// Index all `.md` and `.txt` files under `dir` and support hot-reloading via [`SwarmContributorNode::reindex`].
    pub fn knowledge_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.knowledge_dir = Some(dir.into());
        self
    }

    /// Add an in-memory document (`id`, `content`) to the local vector index without touching disk.
    pub fn add_in_memory_document(
        mut self,
        id: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        self.in_memory_docs.push((id.into(), content.into()));
        self
    }

    /// Supply a custom [`EmbeddingProvider`] (defaults to [`DeterministicHashEmbedder`] with 256 dims).
    pub fn embedder(mut self, embedder: Arc<dyn EmbeddingProvider>) -> Self {
        self.embedder = Some(embedder);
        self
    }

    /// Build the local vector store, bind the QUIC endpoint, authenticate with bootstrap peers,
    /// and advertise LSH centroids to the swarm.
    pub async fn build(self) -> Result<SwarmContributorNode, SwarmNodeError> {
        if !self.listen_addr.ip().is_loopback()
            && self.cluster_secret.is_none()
            && !self.allow_unauthenticated_cluster
        {
            return Err(SwarmNodeError::Network(format!(
                "refusing to bind non-loopback address {} without .cluster_secret(...) or explicit .allow_unauthenticated_cluster(true)",
                self.listen_addr
            )));
        }
        let embedder: Arc<dyn EmbeddingProvider> = self
            .embedder
            .unwrap_or_else(|| Arc::new(DeterministicHashEmbedder::new(DEFAULT_EMBEDDING_DIM)));

        let store = build_store_snapshot(
            self.knowledge_dir.as_deref(),
            &self.in_memory_docs,
            embedder.as_ref(),
        )
        .await?;
        let index = Arc::new(SharedIndex::new(store));
        let handler = Arc::new(ContributorRequestHandler {
            index: index.clone(),
        });

        let net_cfg = NetworkConfig {
            listen_addr: self.listen_addr,
            plan: LayerPlan {
                total_layers: 0,
                layer_mem_mb: 512,
                max_slice_layers: 8,
                vocab_fingerprint: 0,
            },
            ping_interval: Duration::from_secs(2),
            heartbeat_interval: Duration::from_secs(2),
            stale_after: Duration::from_secs(10),
            role: NodeRole::KnowledgeContributor,
            lan_discovery: false,
            admission: self
                .cluster_secret
                .as_deref()
                .map(|s| AdmissionConfig::from_secret(s.as_str())),
            dns_seeds: self.dns_seeds,
            ..NetworkConfig::default()
        };

        let net = ControlPlaneNetwork::start(net_cfg, handler)
            .await
            .map_err(|e| SwarmNodeError::Network(e.to_string()))?;
        let bound_addr = net
            .local_addr()
            .map_err(|e| SwarmNodeError::Network(e.to_string()))?;

        let capability = PeerCapability {
            peer_id: net.local_peer_id().clone(),
            available_ram_mb: 512,
            available_vram_mb: 0,
            compute_score: 0.0,
            rtt_bucket_ms: 0,
            layer_range: LayerRange { start: 0, end: 0 },
            quantization_capable: false,
            uptime_pct: 100.0,
            execution_mode: ExecutionMode::TensorSlice,
            listen_addr: String::new(),
            vocab_fingerprint: 0,
            answers_subqueries: false,
            token_input: false,
            total_layers: None,
            advertised_models: Vec::new(),
            specialization: protocol::ComputeSpecialization::default(),
            advertised_adapters: Vec::new(),
            activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
            build_sha: None,
            compiled_backends: Vec::new(),
        };
        net.set_local_capability(capability);
        net.set_local_knowledge(Some(index.advert()));

        if !self.bootstrap_peers.is_empty() {
            let mut dial_ok = 0usize;
            let mut last_err = String::new();
            for spec in &self.bootstrap_peers {
                match net.connect_bootstrap(spec).await {
                    Ok(_) => dial_ok += 1,
                    Err(e) => last_err = e.to_string(),
                }
            }
            if dial_ok == 0 {
                net.shutdown().await;
                return Err(SwarmNodeError::BootstrapUnreachable(last_err));
            }

            match net.register_with_bootstrap().await {
                Ok(accepted) if accepted > 0 => {
                    let _ = net.publish_knowledge().await;
                }
                Ok(_) => {
                    net.shutdown().await;
                    return Err(SwarmNodeError::BootstrapUnreachable(
                        "bootstrap peers rejected registration".to_string(),
                    ));
                }
                Err(e) => {
                    net.shutdown().await;
                    return Err(SwarmNodeError::BootstrapUnreachable(e.to_string()));
                }
            }
        }

        info!(
            peer_id = %net.local_peer_id(),
            %bound_addr,
            chunks = index.chunk_count(),
            "embedded SwarmContributorNode online"
        );

        Ok(SwarmContributorNode {
            net,
            bound_addr,
            index,
            embedder,
            knowledge_dir: self.knowledge_dir,
            in_memory_docs: self.in_memory_docs,
        })
    }
}

/// Running in-process Harmony Sovereign knowledge-contributor node.
pub struct SwarmContributorNode {
    net: Arc<ControlPlaneNetwork>,
    bound_addr: SocketAddr,
    index: Arc<SharedIndex>,
    embedder: Arc<dyn EmbeddingProvider>,
    knowledge_dir: Option<PathBuf>,
    in_memory_docs: Vec<(String, String)>,
}

impl SwarmContributorNode {
    /// Start configuring a new [`SwarmContributorNode`].
    pub fn builder() -> SwarmNodeBuilder {
        SwarmNodeBuilder::new()
    }

    /// Return this node's mutual-TLS certificate SHA-256 [`PeerId`].
    pub fn peer_id(&self) -> PeerId {
        self.net.local_peer_id().clone()
    }

    /// Return the bound local UDP QUIC [`SocketAddr`].
    pub fn local_addr(&self) -> SocketAddr {
        self.bound_addr
    }

    /// Hot-reload `.md` and `.txt` documents from disk (plus configured in-memory documents)
    /// and republish updated LSH centroids to connected swarm peers without restarting.
    pub async fn reindex(&self) -> Result<NodeStats, SwarmNodeError> {
        let updated_store = build_store_snapshot(
            self.knowledge_dir.as_deref(),
            &self.in_memory_docs,
            self.embedder.as_ref(),
        )
        .await?;
        let advert = updated_store.advert();
        {
            let mut guard = self
                .index
                .store
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            *guard = updated_store;
        }
        self.net.set_local_knowledge(Some(advert));
        let _ = self.net.publish_knowledge().await;
        Ok(self.stats())
    }

    /// Return current chunk count, advertised LSH centroid count, and served `RagQuery` count.
    pub fn stats(&self) -> NodeStats {
        self.index.stats()
    }

    /// Gracefully close all QUIC streams and background discovery loops.
    pub async fn shutdown(self) -> Result<(), SwarmNodeError> {
        self.net.shutdown().await;
        Ok(())
    }
}

#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;
