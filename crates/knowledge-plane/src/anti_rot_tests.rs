use super::*;

#[test]
fn test_extractive_sentence_pruning_strips_unrelated_distractors_within_budget() {
    let chunk = RetrievedChunk {
        peer_id: "peer-1".to_string(),
        source_id: "notes.md#0".to_string(),
        text:
            "[doc: notes.md | section: Failover]\n\
               QUIC failover replays activation history to restore KV sessions cleanly. \
               Monday cafeteria serves tomato soup and grilled cheese sandwiches. \
               Tuesday lunch special features baked salmon with lemon herbs. \
               Wednesday dessert bar offers chocolate brownies and vanilla ice cream. \
               Thursday breakfast includes oatmeal with blueberries and maple syrup. \
               Friday pizza station bakes margherita and pepperoni slices. \
               Saturday brunch serves waffles with whipped cream. \
               During QUIC failover, standby peers rehydrate cached state within 1500 milliseconds."
                .to_string(),
        score: 0.92,
    };

    let assembled = prune_and_order_u_curve(
        "How does QUIC failover restore sessions?",
        &[chunk],
        &|_| Some("a1b2c3d4".to_string()),
        &|s| s.split_whitespace().count(),
        64,
    );

    assert_eq!(assembled.passages.len(), 1);
    assert!(
        assembled.sentences_pruned >= 5,
        "expected >= 5 distractor sentences pruned, got {}",
        assembled.sentences_pruned
    );
    assert!(
        assembled.total_context_tokens <= 64,
        "budget exceeded: {}",
        assembled.total_context_tokens
    );
    let block = &assembled.passages[0].formatted_block;
    assert!(block.contains("[Doc a1b2c3d4 | notes.md]"), "{block}");
    assert!(
        block.contains("[doc: notes.md | section: Failover]"),
        "{block}"
    );
    assert!(block.contains("QUIC failover"), "{block}");
    assert!(!block.contains("tomato soup"), "{block}");
}

#[test]
fn test_u_curve_placement_orders_top_passages_at_extremes_and_lowest_in_middle() {
    let ranked = vec!["P0", "P1", "P2", "P3", "P4"];
    assert_eq!(u_curve_place(&ranked), vec!["P0", "P2", "P4", "P3", "P1"]);
}

#[test]
fn test_prune_and_order_preserves_full_sentences_and_chunk_order_on_overview_query() {
    let chunks = vec![
        RetrievedChunk {
            peer_id: "peer-1".to_string(),
            source_id: "report.pdf#abcd1234#0".to_string(),
            text: "[doc: report.pdf | section: Page 1]\n\
                   First sentence introduces the attached document architecture. \
                   Second sentence covers QUIC mTLS transport guarantees without repeating boilerplate. \
                   Third sentence summarizes TurboQuant KV savings."
                .to_string(),
            score: 0.90,
        },
        RetrievedChunk {
            peer_id: "peer-1".to_string(),
            source_id: "report.pdf#abcd1234#1".to_string(),
            text: "[doc: report.pdf | section: Page 2]\nFourth sentence explains failover."
                .to_string(),
            score: 0.89,
        },
        RetrievedChunk {
            peer_id: "peer-1".to_string(),
            source_id: "report.pdf#abcd1234#2".to_string(),
            text: "[doc: report.pdf | section: Page 3]\nFifth sentence concludes the specification."
                .to_string(),
            score: 0.88,
        },
    ];

    let assembled = prune_and_order_u_curve(
        "describe the document attached",
        &chunks,
        &|_| Some("abcd1234".to_string()),
        &|s| s.split_whitespace().count(),
        512,
    );

    assert_eq!(assembled.sentences_pruned, 0);
    assert_eq!(assembled.passages.len(), 3);
    assert_eq!(assembled.passages[0].source_id, "report.pdf#abcd1234#0");
    assert_eq!(assembled.passages[1].source_id, "report.pdf#abcd1234#1");
    assert_eq!(assembled.passages[2].source_id, "report.pdf#abcd1234#2");
    assert!(assembled.passages[0]
        .formatted_block
        .contains("Second sentence covers QUIC mTLS"));
    assert!(assembled.passages[0]
        .formatted_block
        .contains("Third sentence summarizes TurboQuant KV savings."));
}
