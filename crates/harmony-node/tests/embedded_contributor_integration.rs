//! End-to-end localhost QUIC mTLS + `--cluster-secret` + federated RAG integration test
//! for the embeddable `harmony-node` Rust crate.

use control_plane::{
    async_trait, AdmissionConfig, ControlPlaneNetwork, LayerPlan, NetworkConfig, RequestHandler,
};
use harmony_node::{SwarmContributorNode, SwarmNodeBuilder};
use knowledge_plane::{swarm_hasher, DeterministicHashEmbedder, EmbeddingProvider};
use protocol::{
    ExecutionMode, LayerRange, Message, NodeRole, PeerCapability, PeerId, RagQueryRequest,
    RpcErrorCode, SessionId,
};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

struct NoopHandler;

#[async_trait]
impl RequestHandler for NoopHandler {
    async fn handle(&self, _from: &PeerId, _request: Message) -> Message {
        Message::error(RpcErrorCode::Unsupported, "querier hosts no data plane")
    }
}

fn fresh_temp_dir(label: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "harmony-node-test-{}-{}-{label}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp knowledge dir");
    dir
}

async fn start_seed_querier(secret: &str) -> Arc<ControlPlaneNetwork> {
    let cfg = NetworkConfig {
        listen_addr: "127.0.0.1:0".parse().unwrap(),
        plan: LayerPlan {
            total_layers: 28,
            layer_mem_mb: 16,
            max_slice_layers: 14,
            vocab_fingerprint: 0,
        },
        role: NodeRole::ClientEdge,
        lan_discovery: false,
        admission: Some(AdmissionConfig::from_secret(secret)),
        ..NetworkConfig::default()
    };
    let net = ControlPlaneNetwork::start(cfg, Arc::new(NoopHandler))
        .await
        .expect("start seed querier");
    net.set_local_capability(PeerCapability {
        peer_id: net.local_peer_id().clone(),
        available_ram_mb: 1024,
        available_vram_mb: 0,
        compute_score: 1.0,
        rtt_bucket_ms: 1,
        layer_range: LayerRange { start: 0, end: 0 },
        quantization_capable: true,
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
    });
    net
}

#[tokio::test]
async fn test_embedded_contributor_quic_mtls_rag_reindex_and_shutdown() {
    let secret = "enterprise-cluster-secret-42";
    let seed = start_seed_querier(secret).await;
    let seed_bootstrap = format!("{}@{}", seed.local_peer_id(), seed.local_addr().unwrap());

    // 1. Node with WRONG cluster secret must fail to join bootstrap peer
    let bad_attempt = SwarmNodeBuilder::new()
        .listen_addr("127.0.0.1:0".parse::<SocketAddr>().unwrap())
        .bootstrap_peers(vec![seed_bootstrap.clone()])
        .cluster_secret("wrong-secret")
        .add_in_memory_document("mem.md", "Confidential document")
        .build()
        .await;
    assert!(
        bad_attempt.is_err(),
        "mismatched cluster secret must be rejected during registration"
    );

    // 2. Start valid embedded SwarmContributorNode with both disk .md and in-memory docs
    let dir = fresh_temp_dir("docs");
    std::fs::write(
        dir.join("runbook.md"),
        "# Incident Response\n\nZero-trust QUIC mutual TLS pins SHA-256 certificate digests.",
    )
    .expect("write runbook.md");

    let contributor: SwarmContributorNode = SwarmContributorNode::builder()
        .listen_addr("127.0.0.1:0".parse::<SocketAddr>().unwrap())
        .bootstrap_peers(vec![seed_bootstrap])
        .cluster_secret(secret)
        .knowledge_dir(dir.clone())
        .add_in_memory_document(
            "sla.md",
            "Enterprise failover reconstructs KV cache state in under 1.5 seconds.",
        )
        .build()
        .await
        .expect("build embedded contributor node");

    assert!(!contributor.peer_id().is_empty());
    assert_ne!(contributor.local_addr().port(), 0);
    let initial_stats = contributor.stats();
    assert!(initial_stats.indexed_chunks >= 2);
    assert!(initial_stats.lsh_centroids >= 1);
    assert_eq!(initial_stats.served_rag_queries, 0);

    // 3. Verify seed received LSH centroid advertisement from contributor
    let embedder = DeterministicHashEmbedder::new(256);
    let mut ads = Vec::new();
    for _ in 0..40 {
        ads = seed.knowledge_peers(&embedder.id());
        if ads.iter().any(|(peer, _)| peer == &contributor.peer_id()) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        ads.iter()
            .any(|(peer, ad)| peer == &contributor.peer_id() && !ad.bucket_keys.is_empty()),
        "seed must observe published LSH centroids from embedded contributor"
    );

    // 4. Send RagQueryRequest over QUIC from seed to embedded contributor
    let q_emb = embedder
        .embed(&["SHA-256 certificate mutual TLS".to_string()])
        .await
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    let lsh_key = swarm_hasher().hash(&q_emb);
    let reply = seed
        .transport()
        .request_with_timeout(
            &contributor.peer_id(),
            &Message::RagQueryRequest(RagQueryRequest {
                session_id: SessionId(77),
                embedder_id: embedder.id(),
                query_embedding: q_emb,
                lsh_keys: vec![lsh_key],
                top_k: 2,
                query_text: Some("SHA-256 certificate mutual TLS".into()),
                document_ids: Vec::new(),
            }),
            Duration::from_secs(3),
        )
        .await
        .expect("RagQuery RPC over QUIC");

    match reply {
        Message::RagQueryResponse(res) => {
            assert!(!res.chunks.is_empty());
            assert!(res.chunks.iter().any(|c| c.text.contains("SHA-256")));
        }
        other => panic!("expected RagQueryResponse, got {:?}", other.message_type()),
    }
    assert_eq!(contributor.stats().served_rag_queries, 1);

    // 5. Hot-reload (.reindex().await) after writing a new Markdown file on disk
    std::fs::write(
        dir.join("postmortem.md"),
        "Starlark recursive planning bounds ticks, heap bytes, and callstack depth.",
    )
    .expect("write postmortem.md");
    contributor.reindex().await.expect("hot reindex");
    assert!(contributor.stats().indexed_chunks > initial_stats.indexed_chunks);

    let q2_emb = embedder
        .embed(&["Starlark recursive planning ticks heap".to_string()])
        .await
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    let reply2 = seed
        .transport()
        .request_with_timeout(
            &contributor.peer_id(),
            &Message::RagQueryRequest(RagQueryRequest {
                session_id: SessionId(78),
                embedder_id: embedder.id(),
                query_embedding: q2_emb,
                lsh_keys: Vec::new(),
                top_k: 3,
                query_text: Some("Starlark recursive planning".into()),
                document_ids: Vec::new(),
            }),
            Duration::from_secs(3),
        )
        .await
        .expect("second RagQuery RPC");

    match reply2 {
        Message::RagQueryResponse(res) => {
            assert!(res.chunks.iter().any(|c| c.text.contains("Starlark")));
        }
        other => panic!("expected RagQueryResponse, got {:?}", other.message_type()),
    }
    assert_eq!(contributor.stats().served_rag_queries, 2);

    // 6. Graceful shutdown
    contributor
        .shutdown()
        .await
        .expect("graceful QUIC shutdown");
    seed.shutdown().await;
    let _ = std::fs::remove_dir_all(&dir);
}
