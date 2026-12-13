use super::*;
use crate::embedding::{DeterministicHashEmbedder, EmbeddingProvider};
use crate::local_store::LocalVectorStore;
use crate::lsh::swarm_hasher;

#[test]
fn test_token_bloom_filter_zero_false_negatives_and_overlap() {
    let mut bloom = TokenBloomFilter::new();
    let tokens = [
        "quic",
        "failover",
        "turboquant",
        "err_quic_0x9f4a",
        "tantivy",
    ];
    bloom.insert_text("QUIC failover uses TurboQuant, Tantivy, and ERR_QUIC_0x9F4A.");

    for tok in tokens {
        assert!(
            bloom.contains_token(tok),
            "Bloom filter must have zero false negatives for '{tok}'"
        );
    }

    let matching_ratio = bloom.query_overlap_ratio("quic failover tantivy");
    let disjoint_ratio = bloom.query_overlap_ratio("sourdough pasta tomatoes");
    assert!(
        matching_ratio > 0.99,
        "expected full overlap, got {matching_ratio}"
    );
    assert!(
        disjoint_ratio < 0.01,
        "expected near-zero overlap on disjoint query, got {disjoint_ratio}"
    );

    let roundtrip = TokenBloomFilter::from_words(&bloom.to_words());
    assert_eq!(roundtrip, bloom);
}

#[tokio::test]
async fn test_route_rag_silos_prunes_to_top_n_matching_peers() {
    let embedder = DeterministicHashEmbedder::new(128);
    let hasher = swarm_hasher();

    let topics = [
        (
            "peer-quic-1",
            "QUIC failover recovery and speculative decoding KV cache replay",
        ),
        (
            "peer-quic-2",
            "QUIC transport stream multiplexing and failover session migration",
        ),
        (
            "peer-quic-3",
            "QUIC mTLS peer identity pinning and failover standby priming",
        ),
        (
            "peer-cook-1",
            "Roasted tomato pasta sauce with fresh garlic and olive oil",
        ),
        (
            "peer-cook-2",
            "Sourdough bread starter hydration and dutch oven baking",
        ),
        (
            "peer-astro-1",
            "Planetary orbits, exoplanet spectroscopy, and telescope optics",
        ),
    ];

    let mut ads = Vec::new();
    for (peer_id, doc) in topics {
        let mut store = LocalVectorStore::new(embedder.id(), 128);
        let emb = embedder.embed_one(doc);
        store
            .add_chunk(format!("{peer_id}#0"), doc.into(), emb)
            .unwrap();
        ads.push((peer_id.to_string(), store.advert()));
    }

    let query_text = "QUIC failover KV cache recovery";
    let query_emb = embedder.embed_one(query_text);
    let query_sig = hasher.hash(&query_emb);

    let routed = route_rag_silos(&query_emb, Some(query_text), query_sig, &ads, 3, 64);
    assert_eq!(routed.len(), 3);
    assert!(routed.windows(2).all(|w| w[0].score >= w[1].score));
    for peer in &routed {
        assert!(
            peer.peer_id.starts_with("peer-quic-"),
            "expected only QUIC silos in top 3, got {:?}",
            routed
        );
    }
}
