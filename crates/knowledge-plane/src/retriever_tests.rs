use super::*;

fn ad(keys: &[u64]) -> PublishCentroids {
    PublishCentroids {
        embedder_id: "e".into(),
        bucket_keys: keys.to_vec(),
        num_chunks: 1,
        embedding_dim: 8,
        centroid_sketches: Vec::new(),
        token_bloom_filter: Vec::new(),
        num_documents: 0,
        corpus_epoch: 0,
    }
}

fn chunk(peer: &str, id: &str, text: &str, score: f32) -> RetrievedChunk {
    RetrievedChunk {
        peer_id: peer.into(),
        source_id: id.into(),
        text: text.into(),
        score,
    }
}

#[tokio::test]
async fn test_mock_federated_retriever() {
    let results = MockFederatedRetriever.retrieve(vec![0.0], 5).await.unwrap();
    assert_eq!(results.len(), 5);
    assert!(results.windows(2).all(|w| w[0].score >= w[1].score));
}

#[test]
fn peers_are_ranked_by_nearest_centroid_and_capped() {
    let q = 0u64;
    let ads = vec![
        ("far".to_string(), ad(&[u64::MAX])),
        ("near".to_string(), ad(&[0b1, u64::MAX])),
        ("mid".to_string(), ad(&[0xFF])),
        ("empty".to_string(), ad(&[])),
    ];
    assert_eq!(rank_peers(q, &ads, 10, 64), ["near", "mid", "far"]);
    assert_eq!(rank_peers(q, &ads, 2, 64), ["near", "mid"]);
    assert_eq!(
        rank_peers(q, &ads, 10, 8),
        ["near", "mid"],
        "max_hamming filters"
    );
    assert!(rank_peers(q, &ads, 0, 64).is_empty());
    assert!(rank_peers(q, &[], 5, 64).is_empty());
}

#[test]
fn merge_sorts_dedupes_and_truncates() {
    let merged = merge_top_k(
        vec![
            chunk("b", "1", "same text", 0.5),
            chunk("a", "9", "best", 0.9),
            chunk("a", "2", "same text", 0.7),
            chunk("c", "3", "third", 0.1),
        ],
        3,
    );
    let texts: Vec<_> = merged
        .iter()
        .map(|c| (c.text.as_str(), c.peer_id.as_str()))
        .collect();
    assert_eq!(texts, [("best", "a"), ("same text", "a"), ("third", "c")]);
    assert_eq!(merge_top_k(vec![chunk("a", "1", "x", 1.0)], 0).len(), 0);
    assert!(merge_top_k(vec![], 3).is_empty());
}
#[test]
fn test_turboquant_sketch_reranking_improves_top_k_recall_over_lsh_only() {
    use crate::local_store::LocalVectorStore;
    use crate::lsh::swarm_hasher;

    let dim = 128;
    let hasher = swarm_hasher();
    let make_vec = |seed: u64| -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut v = Vec::with_capacity(dim);
        for _ in 0..dim {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            v.push(((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0);
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.into_iter().map(|x| x / norm).collect()
    };

    let mut exact_store = LocalVectorStore::new("embed-128", dim);
    let mut tq_store = LocalVectorStore::new_turboquant("embed-128", dim);
    let mut lsh_index: Vec<(String, u64)> = Vec::new();

    for i in 0..160u64 {
        let emb = make_vec(100 + i);
        let cid = format!("doc#{i}");
        lsh_index.push((cid.clone(), hasher.hash(&emb)));
        exact_store
            .add_chunk(cid.clone(), format!("chunk {i}"), emb.clone())
            .unwrap();
        tq_store.add_chunk(cid, format!("chunk {i}"), emb).unwrap();
    }

    // Verify TurboQuant index uses >= 4.5x less vector RAM than FP16
    assert!(
        tq_store.vector_memory_bytes() * 9 < exact_store.vector_memory_bytes() * 2,
        "expected TurboQuant store to cut FP32 vector memory >4.5x (i.e. >2.25x vs FP16)"
    );

    // Evaluate Recall@5 across 24 queries (moderately perturbed from ground-truth items)
    let top_k = 5usize;
    let mut lsh_hits = 0usize;
    let mut tq_hits = 0usize;
    for q_idx in 0..24u64 {
        let base = make_vec(100 + q_idx * 5);
        let noise = make_vec(5000 + q_idx);
        let query: Vec<f32> = base
            .iter()
            .zip(noise.iter())
            .map(|(b, n)| 0.62 * b + 0.38 * n)
            .collect();
        let q_sig = hasher.hash(&query);

        let truth: std::collections::HashSet<String> = exact_store
            .search(&query, &[], top_k as u32)
            .unwrap()
            .into_iter()
            .map(|c| c.source_id)
            .collect();

        let mut by_lsh = lsh_index.clone();
        by_lsh.sort_by_key(|(cid, sig)| (LshHasher::hamming(q_sig, *sig), cid.clone()));
        for (cid, _) in by_lsh.into_iter().take(top_k) {
            if truth.contains(&cid) {
                lsh_hits += 1;
            }
        }

        let tq_res = tq_store.search(&query, &[q_sig], top_k as u32).unwrap();
        for c in tq_res {
            if truth.contains(&c.source_id) {
                tq_hits += 1;
            }
        }
    }

    assert!(
        tq_hits > lsh_hits,
        "expected TurboQuant QJL sketch reranking recall ({tq_hits}/120) to beat 64-bit LSH ({lsh_hits}/120)"
    );
    assert!(
        tq_hits >= 95,
        "expected high top-5 recall from TurboQuant sketches, got {tq_hits}/120"
    );

    // Also verify peer-level hybrid ranking with centroid_sketches beats pure Hamming ties
    let peer_a_vec = make_vec(777);
    let peer_b_vec = make_vec(888);
    let mut s_a = LocalVectorStore::new_turboquant("embed-128", dim);
    s_a.add_chunk("a#0".into(), "alpha".into(), peer_a_vec.clone())
        .unwrap();
    let mut s_b = LocalVectorStore::new_turboquant("embed-128", dim);
    s_b.add_chunk("b#0".into(), "beta".into(), peer_b_vec)
        .unwrap();

    let ads = vec![
        ("peer-b".to_string(), s_b.advert()),
        ("peer-a".to_string(), s_a.advert()),
    ];
    let ranked = rank_peers_with_sketches(&peer_a_vec, hasher.hash(&peer_a_vec), &ads, 1, 64);
    assert_eq!(ranked, vec!["peer-a".to_string()]);
}
