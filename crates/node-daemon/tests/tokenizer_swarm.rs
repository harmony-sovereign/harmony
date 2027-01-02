//! Tokenizer consistency across a swarm, and readable `--query` output.
//!
//! Token ids only mean something under one vocabulary, so every node reports a
//! fingerprint of its tokenizer and the registry refuses layer hosts (and
//! clients) whose fingerprint differs from the swarm's. Text-only runtimes
//! never touch token ids and are exempt.

use compute_plane::MockBackend;
use node_daemon::orchestrator::EngineKind;
use node_daemon::{Config, NodeMode, Orchestrator};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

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
        generate_tokens: 0,
        // The mismatched-vocabulary peer re-registers the same `16..32` slice as
        // its honest twin, so this swarm needs the overlap opt-in to reach the
        // `vocab_fingerprint` refusal the test asserts.
        allow_layer_overlap: true,
        ..Config::default()
    }
}

/// A minimal HuggingFace `tokenizer.json`: a three-word WordLevel vocabulary.
fn tokenizer_file(name: &str, words: &[&str]) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let vocab: Vec<String> = words
        .iter()
        .enumerate()
        .map(|(i, w)| format!("\"{w}\":{i}"))
        .collect();
    let json = format!(
        "{{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[],\
         \"normalizer\":null,\"pre_tokenizer\":{{\"type\":\"Whitespace\"}},\"post_processor\":null,\
         \"decoder\":null,\"model\":{{\"type\":\"WordLevel\",\"vocab\":{{{}}},\"unk_token\":\"[UNK]\"}}}}",
        vocab.join(",")
    );
    let path = std::env::temp_dir().join(format!(
        "harmony-tok-{}-{}-{name}.json",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, json).expect("write tokenizer");
    path
}

fn pinned(node: &Orchestrator) -> String {
    format!("{}@{}", node.peer_id(), node.local_addr().expect("addr"))
}

#[tokio::test]
async fn nodes_with_a_different_vocabulary_are_refused_at_registration() {
    let tok_a = tokenizer_file("a", &["[UNK]", "hello", "world"]);
    let tok_b = tokenizer_file("b", &["[UNK]", "hello", "there"]);

    let mut seed_cfg = node_config(NodeMode::SwarmNode);
    seed_cfg.layers = Some((0, 16));
    seed_cfg.tokenizer_path = Some(tok_a.clone());
    let seed = Orchestrator::start(seed_cfg).await.expect("seed");

    // Same vocabulary: accepted, and routable.
    let mut same_cfg = node_config(NodeMode::SwarmNode);
    same_cfg.layers = Some((16, 32));
    same_cfg.tokenizer_path = Some(tok_a.clone());
    same_cfg.bootstrap_peers = vec![pinned(&seed)];
    let same = Orchestrator::start(same_cfg)
        .await
        .expect("same vocab joins");
    assert!(seed.network().route(32).is_ok());

    // A different vocabulary would corrupt every generation: refused, with the reason.
    let mut other_cfg = node_config(NodeMode::SwarmNode);
    other_cfg.layers = Some((16, 32));
    other_cfg.tokenizer_path = Some(tok_b.clone());
    other_cfg.bootstrap_peers = vec![pinned(&seed)];
    let err = Orchestrator::start(other_cfg)
        .await
        .err()
        .expect("a different vocabulary must be refused");
    assert!(
        format!("{err:#}").contains("vocabulary mismatch"),
        "{err:#}"
    );

    // So is the default byte-level tokenizer against a custom-vocab swarm.
    let mut default_cfg = node_config(NodeMode::Client);
    default_cfg.bootstrap_peers = vec![pinned(&seed)];
    let err = Orchestrator::start(default_cfg)
        .await
        .err()
        .expect("byte-level client against a custom vocabulary");
    assert!(
        format!("{err:#}").contains("vocabulary mismatch"),
        "{err:#}"
    );

    // A text-only runtime exchanges no token ids, so it may join regardless.
    let mut text_cfg = node_config(NodeMode::SwarmNode);
    text_cfg.bootstrap_peers = vec![pinned(&seed)];
    let text_only = Orchestrator::start_with_engine(
        text_cfg,
        Box::new(MockBackend::new()),
        EngineKind::TextOnly,
    )
    .await
    .expect("text-only node joins");
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(seed.network().registry().contains(text_only.peer_id()));

    // The refused nodes left no trace in the registry.
    assert_eq!(seed.network().registry().registered().len(), 3);

    for node in [text_only, same, seed] {
        node.shutdown().await;
    }
    for path in [tok_a, tok_b] {
        let _ = std::fs::remove_file(path);
    }
}

#[tokio::test]
async fn a_missing_or_broken_tokenizer_file_stops_startup_with_a_clear_error() {
    let mut cfg = node_config(NodeMode::Client);
    cfg.tokenizer_path = Some(PathBuf::from("/nonexistent/tokenizer.json"));
    let err = Orchestrator::start(cfg).await.err().expect("must fail");
    assert!(format!("{err:#}").contains("tokenizer"), "{err:#}");

    let broken =
        std::env::temp_dir().join(format!("harmony-tok-{}-broken.json", std::process::id()));
    std::fs::write(&broken, "{ not json").expect("write");
    let mut cfg = node_config(NodeMode::Client);
    cfg.tokenizer_path = Some(broken.clone());
    let err = Orchestrator::start(cfg).await.err().expect("must fail");
    assert!(format!("{err:#}").contains("tokenizer"), "{err:#}");
    let _ = std::fs::remove_file(broken);
}
