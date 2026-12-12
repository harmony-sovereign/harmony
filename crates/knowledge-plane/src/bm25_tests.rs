use super::*;

#[test]
fn test_tantivy_bm25_retrieves_exact_identifier_missed_by_dense() {
    let mut index = LexicalBm25Index::new_in_ram().unwrap();
    index
        .upsert_chunk(
            "runbook.md#0",
            "General cluster networking overview and heartbeat intervals.",
        )
        .unwrap();
    index
        .upsert_chunk(
            "runbook.md#1",
            "When QUIC stream reset occurs with ERR_QUIC_0x9F4A, reconnect the pooled session.",
        )
        .unwrap();
    index
        .upsert_chunk(
            "runbook.md#2",
            "Check memory limits and KV cache eviction thresholds.",
        )
        .unwrap();

    let hits = index.search_bm25("ERR_QUIC_0x9F4A", 3).unwrap();
    assert!(!hits.is_empty(), "expected BM25 hit for exact error code");
    assert_eq!(hits[0].source_id, "runbook.md#1");
    assert!(hits[0].text.contains("ERR_QUIC_0x9F4A"));
}

#[test]
fn test_reciprocal_rank_fusion_matches_rrf_60_formula() {
    let chunk = |id: &str, score: f32| ScoredChunk {
        source_id: id.into(),
        text: format!("text for {id}"),
        score,
    };
    let dense = vec![chunk("A", 0.9), chunk("B", 0.8), chunk("C", 0.7)];
    let lexical = vec![chunk("B", 12.0), chunk("D", 9.0), chunk("A", 5.0)];

    let fused = reciprocal_rank_fusion(&dense, &lexical, DEFAULT_RRF_K, 4);
    assert_eq!(fused[0].source_id, "B");
    let expected_b = 1.0f32 / 62.0 + 1.0f32 / 61.0;
    assert!(
        (fused[0].score - expected_b).abs() < 1e-6,
        "expected {expected_b}, got {}",
        fused[0].score
    );
    assert_eq!(fused.len(), 4);
}
