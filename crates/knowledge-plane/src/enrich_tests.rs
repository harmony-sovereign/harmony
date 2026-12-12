use super::*;
use async_trait::async_trait;
use protocol::ProtocolError;
use std::sync::atomic::{AtomicUsize, Ordering};

struct MockQueryAnswerer {
    calls: AtomicUsize,
}

#[async_trait]
impl QueryAnswerer for MockQueryAnswerer {
    async fn answer(
        &self,
        _sub_prompt: &str,
        context_slice: &str,
        max_tokens: u32,
    ) -> std::result::Result<(String, u32), ProtocolError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let first_word = context_slice.split_whitespace().next().unwrap_or("chunk");
        Ok((format!("Summary ({max_tokens}t) for {first_word}"), 8))
    }
}

#[tokio::test]
async fn test_structural_chunk_enricher_prepends_file_and_markdown_headers() {
    let raw = "\
# Architecture

High-level swarm overview.

## Failover

Standby nodes replay activation history to rebuild KV state.";
    let chunks = vec![
        "# Architecture\n\nHigh-level swarm overview.".to_string(),
        "## Failover\n\nStandby nodes replay activation history to rebuild KV state.".to_string(),
    ];

    let enricher = StructuralChunkEnricher;
    let enriched = enricher
        .enrich_chunks("docs/guide.md", raw, &chunks)
        .await
        .unwrap();

    assert_eq!(enriched.len(), 2);
    assert!(
        enriched[0].starts_with("[doc: docs/guide.md | section: Architecture]"),
        "{}",
        enriched[0]
    );
    assert!(
        enriched[1].starts_with("[doc: docs/guide.md | section: Architecture > Failover]"),
        "{}",
        enriched[1]
    );
}

#[tokio::test]
async fn test_contextual_chunk_enricher_invokes_query_answerer() {
    let answerer = Arc::new(MockQueryAnswerer {
        calls: AtomicUsize::new(0),
    });
    let enricher = ContextualChunkEnricher::new(answerer.clone(), 48);
    let chunks = vec![
        "Alpha chunk body".to_string(),
        "Beta chunk body".to_string(),
    ];
    let enriched = enricher
        .enrich_chunks("notes.md", "Alpha chunk body\n\nBeta chunk body", &chunks)
        .await
        .unwrap();

    assert_eq!(answerer.calls.load(Ordering::Relaxed), 2);
    assert_eq!(enriched.len(), 2);
    assert!(enriched[0].contains("Summary (48t)"), "{}", enriched[0]);
    assert!(enriched[0].contains("Alpha chunk body"), "{}", enriched[0]);
}
