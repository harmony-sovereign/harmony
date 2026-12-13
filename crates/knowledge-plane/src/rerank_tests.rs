use super::*;

#[tokio::test]
async fn test_hybrid_chunk_reranker_promotes_exact_phrase_match_and_caps_top_k() {
    let candidates = (0..8)
        .map(|i| {
            let text = if i == 6 {
                "Detailed steps for distributed KV cache failover recovery in under 1.5s."
                    .to_string()
            } else {
                format!("Generic background note {i} with high initial score.")
            };
            RetrievedChunk {
                peer_id: format!("peer-{i}"),
                source_id: format!("doc.md#{i}"),
                text,
                score: 0.90 - (i as f32) * 0.05,
            }
        })
        .collect();

    let reranked = HybridChunkReranker
        .rerank("distributed KV cache failover", &[], candidates, 5)
        .await
        .unwrap();

    assert_eq!(reranked.len(), 5);
    assert_eq!(reranked[0].source_id, "doc.md#6");
    assert!(reranked.windows(2).all(|w| w[0].score >= w[1].score));
}
