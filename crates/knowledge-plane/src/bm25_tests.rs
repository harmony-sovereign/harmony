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

#[test]
fn test_bm25_caps_unique_query_terms_at_64_and_handles_50k_term_query() {
    let mut index = LexicalBm25Index::new_in_ram().unwrap();
    index
        .upsert_chunk(
            "runbook.md#0",
            "alpha0 cluster recovery requires deterministic checkpointing",
        )
        .unwrap();

    // Duplicates are deduplicated and unique terms are capped at MAX_BM25_QUERY_TERMS (64).
    let unique_terms: Vec<String> = (0..120).map(|i| format!("alpha{i}")).collect();
    let repeated_query = format!(
        "{} {} {}",
        unique_terms.join(" "),
        unique_terms.join(" "),
        "the and of"
    );
    let capped = index.capped_query_terms(&repeated_query).unwrap();
    assert_eq!(capped.len(), MAX_BM25_QUERY_TERMS);
    assert_eq!(capped[0], "alpha0");
    assert_eq!(capped[63], "alpha63");

    let hits = index.search_bm25(&repeated_query, 3).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].source_id, "runbook.md#0");

    // 50,000-term query string must execute cleanly without Tantivy boolean clause blowup.
    let huge_query = (0..50_000)
        .map(|i| format!("term{}", i % 500))
        .collect::<Vec<_>>()
        .join(" ");
    let huge_capped = index.capped_query_terms(&huge_query).unwrap();
    assert_eq!(huge_capped.len(), MAX_BM25_QUERY_TERMS);
    assert!(index.search_bm25(&huge_query, 3).is_ok());
}
