//! Federated RAG over real localhost QUIC.
//!
//! * Node B ingests a markdown knowledge file locally and publishes only LSH
//!   centroids; node C holds unrelated (cooking) notes.
//! * A querying client dials *only* the seed, discovers B and C by gossip,
//!   and retrieves the relevant chunks from B over QUIC. No document is ever
//!   copied to the seed or the client.
//! * `answer_query` then prefills the retrieved context in chunks and runs
//!   distributed speculative inference on it.

use compute_plane::reference_token;
use knowledge_plane::DeterministicHashEmbedder;
use node_daemon::rag::{HASH_EMBEDDING_DIM, INDEX_FILE};
use node_daemon::{Config, NodeMode, Orchestrator};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

const QUIC_NOTES: &str = "\
# Failover and cache recovery

When a peer drops mid-session the swarm rebuilds the KV cache on a warm standby node. The standby \
replays the recorded activation history for the session, so the cache is reconstructed \
deterministically and the active inference session continues without losing tokens. The recovery \
target is under one and a half seconds. Every stage keeps a ring buffer of recent sequence offsets, \
and the coordinator tells the standby which offset to resume from. Shadow nodes hold the same layer \
range as the primary so no weights have to move during failover, and the failed peer is evicted from \
the registry as soon as its heartbeats stop arriving at the other nodes in the mesh network.

# Transport

Nodes talk over QUIC. Every request and response uses its own bidirectional stream, so many RPCs are \
multiplexed on one connection without head-of-line blocking. Peer identities are certificate hashes \
and connections are mutually authenticated with ephemeral self-signed certificates. Frames carry a \
four byte length prefix, a protocol version byte and a message type tag. Connections are pooled per \
peer, each hop has its own timeout, and a transient connection loss is retried once on a fresh \
connection before the error reaches the caller. Peers learn about each other through gossip.

# Speculative decoding

A small local draft model proposes several candidate tokens. The distributed target pipeline \
verifies the whole batch in one forward pass, which cuts network round trips on slow wide-area links. \
Rejected draft tokens are rolled back out of every stage cache so each stage offset always matches \
the next request. Longer drafts amortize the latency of the pipeline hops, but each rejection wastes \
the tokens drafted after it, so the draft length trades throughput against wasted work on every \
round trip across the wide area network between the stages of the pipeline.
";

const COOKING_NOTES: &str = "\
# Weeknight tomato sauce

Slow-roast ripe tomatoes with garlic, olive oil and basil until they collapse. Simmer the sauce \
gently, season with salt and a pinch of sugar, and toss it through fresh pasta. Finish with grated \
parmesan and a drizzle of oil.

# Sourdough basics

Feed the starter, mix flour and water, fold the dough every thirty minutes and bake in a hot dutch \
oven until the crust is deeply golden.
";

fn node_config(mode: NodeMode) -> Config {
    Config {
        mode,
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        quic_timeout_ms: 2000,
        probe_environment: false,
        contribute_ram_gb: Some(1.0),
        layer_mem_mb: 16,
        total_layers: Some(32),
        generate_tokens: 20,
        swarm_wait_secs: 10,
        rag_top_k: 3,
        ..Config::default()
    }
}

/// A fresh directory per call: tests in this binary run in parallel.
fn knowledge_dir(name: &str, file: &str, content: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "harmony-e2e-{}-{}-{name}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create knowledge dir");
    std::fs::write(dir.join(file), content).expect("write knowledge file");
    dir
}

fn pinned(node: &Orchestrator) -> String {
    format!("{}@{}", node.peer_id(), node.local_addr().expect("addr"))
}

async fn wait_until(what: &str, mut cond: impl FnMut() -> bool) {
    for _ in 0..200 {
        if cond() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("timed out waiting for: {what}");
}

struct RagSwarm {
    seed: Orchestrator,
    quic_node: Orchestrator,
    cooking_node: Orchestrator,
    querier: Orchestrator,
    dirs: Vec<PathBuf>,
}

impl RagSwarm {
    /// seed (inference only, no documents) + two knowledge contributors + a querying client.
    async fn spawn() -> RagSwarm {
        let mut seed_cfg = node_config(NodeMode::SwarmNode);
        seed_cfg.layers = Some((0, 32));
        let seed = Orchestrator::start(seed_cfg).await.expect("seed");

        let quic_dir = knowledge_dir("quic", "failover.md", QUIC_NOTES);
        let mut b_cfg = node_config(NodeMode::Client);
        b_cfg.bootstrap_peers = vec![pinned(&seed)];
        b_cfg.knowledge_dir = Some(quic_dir.clone());
        let quic_node = Orchestrator::start(b_cfg)
            .await
            .expect("quic knowledge node");

        let cooking_dir = knowledge_dir("cooking", "recipes.txt", COOKING_NOTES);
        let mut c_cfg = node_config(NodeMode::Client);
        c_cfg.bootstrap_peers = vec![pinned(&seed)];
        c_cfg.knowledge_dir = Some(cooking_dir.clone());
        let cooking_node = Orchestrator::start(c_cfg)
            .await
            .expect("cooking knowledge node");

        // The querier knows only the seed.
        let mut a_cfg = node_config(NodeMode::Client);
        a_cfg.bootstrap_peers = vec![pinned(&seed)];
        let querier = Orchestrator::start(a_cfg).await.expect("querier");

        let embedder_id = querier.embedder_id();
        wait_until("querier learns about both knowledge peers", || {
            querier.network().knowledge_peers(&embedder_id).len() == 2
        })
        .await;
        RagSwarm {
            seed,
            quic_node,
            cooking_node,
            querier,
            dirs: vec![quic_dir, cooking_dir],
        }
    }

    async fn shutdown(self) {
        self.querier.shutdown().await;
        self.cooking_node.shutdown().await;
        self.quic_node.shutdown().await;
        self.seed.shutdown().await;
        for dir in self.dirs {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

const QUERY: &str = "How does the swarm rebuild the KV cache after a peer drops?";

#[tokio::test]
async fn query_retrieves_relevant_chunks_from_a_peer_without_centralizing_documents() {
    let swarm = RagSwarm::spawn().await;

    // Only the owner holds content; nobody else has a copy of any document.
    assert!(swarm.quic_node.local_chunk_count() > 0);
    assert!(swarm.cooking_node.local_chunk_count() > 0);
    assert_eq!(
        swarm.seed.local_chunk_count(),
        0,
        "the seed never receives documents"
    );
    assert_eq!(
        swarm.querier.local_chunk_count(),
        0,
        "the querier holds no documents either"
    );

    // 3 sections on the QUIC peer + 1 cooking chunk = 4 candidates in total.
    let chunks = swarm
        .querier
        .query_knowledge(QUERY, 4)
        .await
        .expect("federated query");
    assert_eq!(chunks.len(), 4);

    let best = &chunks[0];
    assert_eq!(
        &best.peer_id,
        swarm.quic_node.peer_id(),
        "best chunk comes from the QUIC notes peer"
    );
    assert_eq!(
        best.source_id, "failover.md#0",
        "the failover section outranks the transport and decoding sections"
    );
    assert!(best.text.contains("KV cache"), "{}", best.text);
    let from_quic_node: Vec<_> = chunks
        .iter()
        .filter(|c| &c.peer_id == swarm.quic_node.peer_id())
        .collect();
    assert_eq!(
        from_quic_node.len(),
        3,
        "all three sections of the notes were returned, ranked"
    );
    assert!(from_quic_node.windows(2).all(|w| w[0].score >= w[1].score));
    assert!(best.score > 0.2, "score {}", best.score);
    assert!(
        chunks.iter().all(|c| c.score <= best.score),
        "merged results are sorted best first"
    );
    // Relevant knowledge outranks unrelated knowledge from the other peer.
    for c in chunks
        .iter()
        .filter(|c| &c.peer_id == swarm.cooking_node.peer_id())
    {
        assert!(c.score < best.score);
    }
    assert!(
        swarm
            .quic_node
            .handler_stats()
            .rag_queries
            .load(Ordering::Relaxed)
            >= 1
    );

    // The query crossed real QUIC: the querier holds a direct link to the owner,
    // which it was never told about directly.
    assert!(swarm
        .querier
        .network()
        .transport()
        .is_connected(swarm.quic_node.peer_id()));
    assert_eq!(swarm.querier.network().bootstrap_peers().len(), 1);

    println!("\n=== federated RAG ===");
    for c in &chunks {
        println!("[{:.3}] {} from {}", c.score, c.source_id, &c.peer_id[..8]);
    }
    swarm.shutdown().await;
}

#[tokio::test]
async fn an_unrelated_query_finds_the_other_peers_knowledge() {
    let swarm = RagSwarm::spawn().await;
    let chunks = swarm
        .querier
        .query_knowledge("slow roast tomatoes with garlic for pasta sauce", 2)
        .await
        .expect("federated query");
    assert_eq!(&chunks[0].peer_id, swarm.cooking_node.peer_id());
    assert!(chunks[0].text.contains("tomatoes"));
    swarm.shutdown().await;
}

#[tokio::test]
async fn rag_answer_prefills_retrieved_context_and_runs_distributed_inference() {
    let swarm = RagSwarm::spawn().await;

    let report = swarm.querier.answer_query(QUERY).await.expect("RAG answer");
    assert!(report
        .chunks
        .iter()
        .any(|c| &c.peer_id == swarm.quic_node.peer_id()));
    assert!(
        report.prompt_tokens > 256,
        "retrieved context spans several prefill chunks: {}",
        report.prompt_tokens
    );

    // Generated ids are decoded back to readable text (mock ids are printable ASCII bytes).
    let answer = report.answer.as_deref().expect("decoded answer");
    assert_eq!(answer.chars().count(), 20, "{answer:?}");
    assert!(
        answer.chars().all(|c| (' '..='~').contains(&c)),
        "{answer:?}"
    );

    let generation = report.generation.expect("generation ran");
    assert_eq!(generation.tokens.len(), 20);
    for (i, token) in generation.tokens.iter().enumerate() {
        // The prompt length decides the positions the target model continues from.
        assert_eq!(
            *token,
            reference_token(report.prompt_tokens as u32 + i as u32),
            "token {i}"
        );
    }
    // The context was split by the prefill scheduler and every chunk reached the stage.
    assert_eq!(
        report.prefill_chunks,
        (report.prompt_tokens - 1).div_ceil(256)
    );
    assert!(report.prefill_chunks >= 2);
    assert_eq!(generation.prefill_chunks as usize, report.prefill_chunks);
    let forwards = swarm.seed.handler_stats().forwards.load(Ordering::Relaxed);
    assert_eq!(
        forwards,
        u64::from(generation.rounds) + report.prefill_chunks as u64
    );

    println!(
        "\n=== RAG answer ===\n{} chunks, {} prompt tokens in {} prefill chunk(s)\n{}",
        report.chunks.len(),
        report.prompt_tokens,
        report.prefill_chunks,
        generation.summary()
    );
    swarm.shutdown().await;
}

#[tokio::test]
async fn knowledge_index_is_persisted_and_reused_across_restarts() {
    let dir = knowledge_dir("restart", "notes.md", QUIC_NOTES);

    let mut cfg = node_config(NodeMode::Client);
    cfg.knowledge_dir = Some(dir.clone());
    let first = Orchestrator::start(cfg.clone()).await.expect("first start");
    let chunks = first.local_chunk_count();
    assert!(chunks > 0);
    first.shutdown().await;
    assert!(dir.join(INDEX_FILE).is_file());

    // Corrupt nothing; edit the file so the second start must re-embed only it.
    std::fs::write(
        dir.join("notes.md"),
        "A completely different note about sourdough.",
    )
    .expect("rewrite");
    let second = Orchestrator::start(cfg).await.expect("second start");
    assert_eq!(
        second.local_chunk_count(),
        1,
        "old chunks were replaced, not accumulated"
    );
    let hits = second
        .query_knowledge("sourdough note", 1)
        .await
        .expect("local query");
    assert_eq!(
        hits[0].text,
        "[doc: notes.md | section: root]\nA completely different note about sourdough."
    );
    assert_eq!(
        &hits[0].peer_id,
        second.peer_id(),
        "served from the local index"
    );
    second.shutdown().await;

    let embedder = DeterministicHashEmbedder::new(HASH_EMBEDDING_DIM);
    assert_eq!(embedder.dim(), HASH_EMBEDDING_DIM);
    assert!(Path::new(&dir).exists());
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn a_query_issued_right_after_joining_waits_for_peer_discovery() {
    let mut seed_cfg = node_config(NodeMode::SwarmNode);
    seed_cfg.layers = Some((0, 32));
    let seed = Orchestrator::start(seed_cfg).await.expect("seed");

    let dir = knowledge_dir("immediate", "failover.md", QUIC_NOTES);
    let mut b_cfg = node_config(NodeMode::Client);
    b_cfg.bootstrap_peers = vec![pinned(&seed)];
    b_cfg.knowledge_dir = Some(dir.clone());
    let knowledge = Orchestrator::start(b_cfg).await.expect("knowledge node");

    // This is what `--query` does: join, then query at once, with no manual waiting.
    let mut a_cfg = node_config(NodeMode::Client);
    a_cfg.bootstrap_peers = vec![pinned(&seed)];
    let querier = Orchestrator::start(a_cfg).await.expect("querier");
    let chunks = querier.query_knowledge(QUERY, 1).await.expect("query");
    assert_eq!(
        chunks.len(),
        1,
        "the knowledge peer was discovered before the query ran"
    );
    assert_eq!(&chunks[0].peer_id, knowledge.peer_id());

    querier.shutdown().await;
    knowledge.shutdown().await;
    seed.shutdown().await;
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn test_hybrid_bm25_turboquant_rag_route_queries_only_top_silo_peers() {
    let mut seed_cfg = node_config(NodeMode::SwarmNode);
    seed_cfg.layers = Some((0, 32));
    let seed = Orchestrator::start(seed_cfg).await.expect("seed");

    let target_doc = "\
# QUIC Error Recovery

When ERR_QUIC_0x9F4A appears on a pooled stream, close the stale handle and open a fresh stream.";
    let distractor_docs = [
        (
            "cook1.md",
            "Sourdough starter hydration ratio and dutch oven crust baking.",
        ),
        (
            "cook2.md",
            "Roasted garlic tomato pasta sauce simmered with fresh basil.",
        ),
        (
            "astro1.md",
            "Exoplanet transit photometry and radial velocity spectroscopy.",
        ),
        (
            "music1.md",
            "Baroque counterpoint voice leading and figured bass harmony.",
        ),
    ];

    let target_dir = knowledge_dir("hybrid-target", "quic_err.md", target_doc);
    let mut target_cfg = node_config(NodeMode::Client);
    target_cfg.bootstrap_peers = vec![pinned(&seed)];
    target_cfg.knowledge_dir = Some(target_dir.clone());
    let target_worker = Orchestrator::start(target_cfg)
        .await
        .expect("target worker");

    let mut workers = Vec::new();
    let mut dirs = vec![target_dir];
    for (idx, (fname, content)) in distractor_docs.iter().enumerate() {
        let d = knowledge_dir(&format!("hybrid-dist-{idx}"), fname, content);
        let mut cfg = node_config(NodeMode::Client);
        cfg.bootstrap_peers = vec![pinned(&seed)];
        cfg.knowledge_dir = Some(d.clone());
        let w = Orchestrator::start(cfg).await.expect("distractor worker");
        workers.push(w);
        dirs.push(d);
    }

    let mut gw_cfg = node_config(NodeMode::Client);
    gw_cfg.bootstrap_peers = vec![pinned(&seed)];
    gw_cfg.rag_route_top_peers = 2;
    gw_cfg.rag_rerank_top_k = 3;
    let gateway = Orchestrator::start(gw_cfg).await.expect("gateway");

    let embedder_id = gateway.embedder_id();
    wait_until("gateway learns about all 5 knowledge peers", || {
        gateway.network().knowledge_peers(&embedder_id).len() == 5
    })
    .await;

    let chunks = gateway
        .query_knowledge("ERR_QUIC_0x9F4A pooled stream recovery", 3)
        .await
        .expect("hybrid routed query");

    assert!(!chunks.is_empty());
    assert!(chunks.len() <= 3);
    assert_eq!(chunks[0].peer_id, *target_worker.peer_id());
    assert!(chunks[0].text.contains("ERR_QUIC_0x9F4A"));

    let mut queried_workers = 0usize;
    if target_worker
        .handler_stats()
        .rag_queries
        .load(Ordering::Relaxed)
        > 0
    {
        queried_workers += 1;
    }
    for w in &workers {
        if w.handler_stats().rag_queries.load(Ordering::Relaxed) > 0 {
            queried_workers += 1;
        }
    }
    assert!(
        (1..=2).contains(&queried_workers),
        "expected RAGRoute to query at most 2 of 5 workers, queried {queried_workers}"
    );

    gateway.shutdown().await;
    for w in workers {
        w.shutdown().await;
    }
    target_worker.shutdown().await;
    seed.shutdown().await;
    for dir in dirs {
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[tokio::test]
async fn rag_private_suppresses_centroids_and_enforces_quic_acl_while_blocking_remote_writes() {
    use knowledge_plane::compress_payload_zstd;
    use protocol::{
        Message, RagDocDeleteRequest, RagDocListRequest, RagIngestRequest, RagQueryRequest,
        RpcErrorCode, SessionId,
    };

    let mut seed_cfg = node_config(NodeMode::SwarmNode);
    seed_cfg.layers = Some((0, 32));
    let seed = Orchestrator::start(seed_cfg).await.expect("seed");

    // Allowed querier joins seed first so we know its PeerId for `--rag-allowed-peers`.
    let mut allowed_cfg = node_config(NodeMode::Client);
    allowed_cfg.bootstrap_peers = vec![pinned(&seed)];
    let allowed_querier = Orchestrator::start(allowed_cfg)
        .await
        .expect("allowed querier");

    let mut rogue_cfg = node_config(NodeMode::Client);
    rogue_cfg.bootstrap_peers = vec![pinned(&seed)];
    let rogue_peer = Orchestrator::start(rogue_cfg).await.expect("rogue peer");

    // Private RAG node: `--rag-private` with `--rag-allowed-peers <allowed_querier>`.
    let priv_dir = knowledge_dir("private", "secret.md", QUIC_NOTES);
    let mut priv_cfg = node_config(NodeMode::Client);
    priv_cfg.bootstrap_peers = vec![pinned(&seed)];
    priv_cfg.knowledge_dir = Some(priv_dir.clone());
    priv_cfg.rag_private = true;
    priv_cfg.rag_private_explicit = true;
    priv_cfg.rag_allowed_peers = vec![allowed_querier.peer_id().clone()];
    let private_node = Orchestrator::start(priv_cfg).await.expect("private node");

    wait_until("rogue and allowed peers connect to seed", || {
        seed.network().registry().registered().len() >= 3
    })
    .await;
    tokio::time::sleep(Duration::from_millis(250)).await;

    // 1. `--rag-private` must NOT publish LSH centroids or Bloom filters.
    let embedder_id = allowed_querier.embedder_id();
    assert!(allowed_querier
        .network()
        .knowledge_peers(&embedder_id)
        .is_empty());
    assert!(rogue_peer
        .network()
        .knowledge_peers(&embedder_id)
        .is_empty());

    let priv_spec = pinned(&private_node);
    rogue_peer
        .network()
        .connect_bootstrap(&priv_spec)
        .await
        .expect("rogue connects to private node");
    allowed_querier
        .network()
        .connect_bootstrap(&priv_spec)
        .await
        .expect("allowed connects to private node");

    // 2. Rogue peer is rejected on Query, DocList, Ingest, and DocDelete.
    let query_msg = Message::RagQueryRequest(RagQueryRequest {
        session_id: SessionId(42),
        embedder_id: embedder_id.clone(),
        query_embedding: vec![0.1; HASH_EMBEDDING_DIM],
        lsh_keys: vec![0],
        top_k: 2,
        query_text: Some("failover".into()),
        document_ids: Vec::new(),
    });
    let list_msg = Message::RagDocListRequest(RagDocListRequest { tag_filter: None });
    let (compressed, uncompressed_len) = compress_payload_zstd(b"poisoned doc").unwrap();
    let ingest_msg = Message::RagIngestRequest(RagIngestRequest {
        filename: "poison.md".into(),
        compressed_body: bytes::Bytes::from(compressed),
        uncompressed_len,
        tags: vec![],
        timestamp_ms: 1_700_000_000_000,
    });
    let del_msg = Message::RagDocDeleteRequest(RagDocDeleteRequest {
        document_id: "any-id".into(),
        tag: None,
    });

    for (label, msg) in [
        ("query", &query_msg),
        ("list", &list_msg),
        ("ingest", &ingest_msg),
        ("delete", &del_msg),
    ] {
        let res = rogue_peer
            .network()
            .transport()
            .request(private_node.peer_id(), msg)
            .await;
        assert!(
            matches!(
                res,
                Err(control_plane::TransportError::Remote {
                    code: RpcErrorCode::Rejected,
                    ..
                })
            ),
            "expected Rejected for rogue {label}, got {res:?}"
        );
    }

    // Even an allowed-read peer is rejected for writes without `--allow-remote-rag-write`.
    for (label, msg) in [("ingest", &ingest_msg), ("delete", &del_msg)] {
        let res = allowed_querier
            .network()
            .transport()
            .request(private_node.peer_id(), msg)
            .await;
        assert!(
            matches!(
                res,
                Err(control_plane::TransportError::Remote {
                    code: RpcErrorCode::Rejected,
                    ..
                })
            ),
            "expected Rejected for allowed-read peer {label}, got {res:?}"
        );
    }

    // 3. Allowed peer can read (`RagQueryRequest` + `RagDocListRequest`) over QUIC.
    let ok_q = allowed_querier
        .network()
        .transport()
        .request(private_node.peer_id(), &query_msg)
        .await
        .expect("allowed RagQueryRequest");
    assert!(matches!(ok_q, Message::RagQueryResponse(r) if !r.chunks.is_empty()));

    let ok_l = allowed_querier
        .network()
        .transport()
        .request(private_node.peer_id(), &list_msg)
        .await
        .expect("allowed RagDocListRequest");
    assert!(matches!(ok_l, Message::RagDocListResponse(_)));

    private_node.shutdown().await;
    rogue_peer.shutdown().await;
    allowed_querier.shutdown().await;
    seed.shutdown().await;
    let _ = std::fs::remove_dir_all(priv_dir);
}

#[tokio::test]
async fn gateway_local_corpus_defaults_to_private_and_does_not_publish_centroids() {
    use node_daemon::http_api::spawn_http_api;
    use protocol::{Message, RagDocListRequest, RagQueryRequest, RpcErrorCode, SessionId};
    use std::net::TcpListener;
    use tokio::sync::watch;

    let mut worker_cfg = node_config(NodeMode::SwarmNode);
    worker_cfg.layers = Some((0, 32));
    let worker = Orchestrator::start(worker_cfg).await.expect("worker");

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let http_addr = listener.local_addr().unwrap();
    drop(listener);

    let mut gw_cfg = node_config(NodeMode::Client);
    gw_cfg.serve_http = true;
    gw_cfg.http_listen_addr = http_addr.to_string();
    gw_cfg.bootstrap_peers = vec![pinned(&worker)];
    let gw = Orchestrator::start(gw_cfg).await.expect("gateway");

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server = spawn_http_api(gw.http_api_state(), http_addr, shutdown_rx);
    let http = reqwest::Client::new();
    let base_url = format!("http://{http_addr}");
    for _ in 0..40 {
        if http.get(format!("{base_url}/readyz")).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    // Upload a confidential document via HTTP `/v1/rag/documents`.
    let resp = http
        .post(format!("{base_url}/v1/rag/documents"))
        .json(&serde_json::json!({
            "filename": "confidential.md",
            "content": "Internal M&A roadmap for Project Orion."
        }))
        .send()
        .await
        .expect("upload confidential doc");
    assert_eq!(resp.status().as_u16(), 200);
    tokio::time::sleep(Duration::from_millis(250)).await;

    // Worker must NOT see published centroids from the gateway's private corpus.
    let embedder_id = gw.embedder_id();
    assert!(
        worker.network().knowledge_peers(&embedder_id).is_empty(),
        "gateway-only local corpus must default to rag_private and not publish centroids"
    );

    // Worker attempting direct QUIC RagQueryRequest / RagDocListRequest against gateway is rejected.
    let q = Message::RagQueryRequest(RagQueryRequest {
        session_id: SessionId(77),
        embedder_id,
        query_embedding: vec![0.1; HASH_EMBEDDING_DIM],
        lsh_keys: vec![0],
        top_k: 3,
        query_text: Some("Project Orion".into()),
        document_ids: Vec::new(),
    });
    let q_res = worker.network().transport().request(gw.peer_id(), &q).await;
    assert!(matches!(
        q_res,
        Err(control_plane::TransportError::Remote {
            code: RpcErrorCode::Rejected,
            ..
        })
    ));

    let l = Message::RagDocListRequest(RagDocListRequest { tag_filter: None });
    let l_res = worker.network().transport().request(gw.peer_id(), &l).await;
    assert!(matches!(
        l_res,
        Err(control_plane::TransportError::Remote {
            code: RpcErrorCode::Rejected,
            ..
        })
    ));

    let _ = shutdown_tx.send(true);
    let _ = server.await;
    gw.shutdown().await;
    worker.shutdown().await;
}
