//! Runnable example showing how to embed a Harmony Sovereign knowledge contributor
//! directly inside an existing Rust service.
//!
//! Run with:
//!   cargo run -p harmony-node --example embedded_knowledge_node

use harmony_node::{SwarmContributorNode, SwarmNodeError};
use std::net::SocketAddr;

#[tokio::main]
async fn main() -> Result<(), SwarmNodeError> {
    let listen: SocketAddr = "127.0.0.1:0".parse().expect("valid loopback addr");

    let node = SwarmContributorNode::builder()
        .listen_addr(listen)
        .cluster_secret("demo-cluster-secret")
        .add_in_memory_document(
            "architecture-overview.md",
            "Harmony Sovereign partitions transformer layers over mutual-TLS QUIC and routes RAG queries via LSH centroids.",
        )
        .build()
        .await?;

    let stats = node.stats();
    println!(
        "Embedded contributor online: peer_id={} addr={} chunks={} centroids={}",
        node.peer_id(),
        node.local_addr(),
        stats.indexed_chunks,
        stats.lsh_centroids,
    );

    node.shutdown().await?;
    Ok(())
}
