use super::*;

#[tokio::test]
async fn test_standalone_in_memory_builder_and_shutdown() {
    let node = SwarmNodeBuilder::new()
        .listen_addr(SocketAddr::from(([127, 0, 0, 1], 0)))
        .add_in_memory_document(
            "intro",
            "Harmony Sovereign embeds federated RAG inside Rust services.",
        )
        .build()
        .await
        .expect("build standalone node");

    assert!(!node.peer_id().is_empty());
    assert_ne!(node.local_addr().port(), 0);
    let stats = node.stats();
    assert_eq!(stats.indexed_chunks, 1);
    assert_eq!(stats.lsh_centroids, 1);
    assert_eq!(stats.served_rag_queries, 0);

    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn test_builder_defaults_to_loopback_127_0_0_1_ephemeral_port() {
    let node = SwarmNodeBuilder::new()
        .add_in_memory_document("doc", "Loopback default check")
        .build()
        .await
        .expect("default builder should bind loopback 127.0.0.1:0");

    assert!(
        node.local_addr().ip().is_loopback(),
        "default SwarmNodeBuilder must bind loopback, got {}",
        node.local_addr()
    );
    assert_ne!(node.local_addr().port(), 0);
    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn test_builder_non_loopback_requires_cluster_secret_or_explicit_opt_in() {
    let rejected = SwarmNodeBuilder::new()
        .listen_addr(SocketAddr::from(([0, 0, 0, 0], 0)))
        .add_in_memory_document("doc", "Unauthenticated non-loopback")
        .build()
        .await;
    assert!(
        rejected.is_err(),
        "non-loopback SwarmNodeBuilder without cluster_secret or opt-in must fail"
    );

    let opted_in = SwarmNodeBuilder::new()
        .listen_addr(SocketAddr::from(([0, 0, 0, 0], 0)))
        .allow_unauthenticated_cluster(true)
        .add_in_memory_document("doc", "Explicitly opted in")
        .build()
        .await
        .expect("explicit allow_unauthenticated_cluster(true) must allow non-loopback bind");
    opted_in.shutdown().await.expect("shutdown opted_in");

    let authenticated = SwarmNodeBuilder::new()
        .listen_addr(SocketAddr::from(([0, 0, 0, 0], 0)))
        .cluster_secret("shared-enterprise-secret")
        .add_in_memory_document("doc", "Authenticated non-loopback")
        .build()
        .await
        .expect("non-loopback SwarmNodeBuilder with cluster_secret must succeed");
    authenticated
        .shutdown()
        .await
        .expect("shutdown authenticated");
}

#[test]
fn test_swarm_node_builder_redacts_cluster_secret_in_debug() {
    let builder = SwarmNodeBuilder::new()
        .listen_addr(SocketAddr::from(([127, 0, 0, 1], 0)))
        .cluster_secret("top-secret-node-token");
    let dbg = format!("{builder:?}");
    assert!(!dbg.contains("top-secret-node-token"), "{dbg}");
    assert!(dbg.contains("[REDACTED]"), "{dbg}");
}
