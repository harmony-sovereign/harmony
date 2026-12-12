# `harmony-node`

Embeddable **Apache-2.0** Rust SDK for joining a **Harmony Sovereign** cluster in-process as a mutual-TLS QUIC federated RAG knowledge contributor—without running a separate sidecar binary or inheriting AGPL-3.0 obligations.

## Features

- Wraps `control-plane` (mutual-TLS QUIC, `--cluster-secret` keyed BLAKE3 admission, DNS seeds) and `knowledge-plane` (chunking, embeddings, local vector store, LSH centroid routing).
- Indexes `.md` / `.txt` directories and/or purely in-memory documents.
- Supports zero-downtime hot-reloading via `.reindex().await?`.
- Exposes live node telemetry (`indexed_chunks`, `lsh_centroids`, `served_rag_queries`) and graceful QUIC departure (`.shutdown().await?`).

## Quickstart

```rust
use harmony_node::{SwarmContributorNode, SwarmNodeError};
use std::net::SocketAddr;

#[tokio::main]
async fn main() -> Result<(), SwarmNodeError> {
    let node = SwarmContributorNode::builder()
        .listen_addr("0.0.0.0:0".parse::<SocketAddr>().unwrap())
        .bootstrap_peers(vec!["192.168.1.10:7777".to_string()])
        .cluster_secret("shared-enterprise-secret")
        .knowledge_dir("./docs")
        .add_in_memory_document("runbook.md", "Zero-trust QUIC pins SHA-256 certificate digests.")
        .build()
        .await?;

    println!("Online as peer {} on {}", node.peer_id(), node.local_addr());

    // Hot-reload newly added Markdown/text files without restarting:
    let stats = node.reindex().await?;
    println!("Indexed {} chunks ({} LSH centroids)", stats.indexed_chunks, stats.lsh_centroids);

    node.shutdown().await?;
    Ok(())
}
```

Run the included example:

```bash
cargo run -p harmony-node --example embedded_knowledge_node
```

Licensed under **Apache-2.0** (see [LICENSE-APACHE](./LICENSE-APACHE)).
