use super::*;

#[test]
fn test_parse_source_id_extracts_name_hash_and_chunk_index() {
    assert_eq!(
        parse_source_id("Karl Timmins - Curriculum Vitae.pdf#a1b2c3d4#0"),
        (
            "Karl Timmins - Curriculum Vitae.pdf".to_string(),
            Some("a1b2c3d4".to_string()),
            Some(0)
        )
    );
    assert_eq!(
        parse_source_id("notes.md#3"),
        ("notes.md".to_string(), None, Some(3))
    );
    assert_eq!(
        parse_source_id("Section 0 (notes)"),
        ("Section 0 (notes)".to_string(), None, None)
    );
}

#[test]
fn test_registry_assigns_one_based_numeric_markers_and_formats_prompt_without_hashes() {
    let mut reg = CitationAliasRegistry::default();
    let a1 = reg.register("Karl Timmins - Curriculum Vitae.pdf#a1b2c3d4#0");
    let a2 = reg.register("Karl Timmins - Curriculum Vitae.pdf#a1b2c3d4#1");
    let a3 = reg.register("architecture.md#deadbeef#2");
    assert_eq!((a1, a2, a3), (1, 2, 3));
    // Re-registering returns existing alias
    assert_eq!(
        reg.register("Karl Timmins - Curriculum Vitae.pdf#a1b2c3d4#0"),
        1
    );

    let formatted =
        CitationAliasRegistry::format_prompt_chunk(a1, "Worked on distributed systems.");
    assert_eq!(formatted, "[1] Worked on distributed systems.");
    assert!(!formatted.contains("a1b2c3d4"));
    assert!(!formatted.contains("#0"));
}

#[test]
fn test_resolve_and_deduplicate_collapses_same_document_chunks_and_strips_out_of_range() {
    let reg = CitationAliasRegistry::from_source_ids([
        "Karl Timmins - Curriculum Vitae.pdf#a1b2c3d4#0",
        "Karl Timmins - Curriculum Vitae.pdf#a1b2c3d4#1",
        "architecture.md#deadbeef#0",
    ]);

    // Multiple chunks from the same PDF in one marker group collapse to one filename
    let resolved_group = reg.resolve_and_deduplicate("Built Rust pipelines [1, 2].");
    assert_eq!(
        resolved_group,
        "Built Rust pipelines [Karl Timmins - Curriculum Vitae.pdf]."
    );

    // Repeated citations across the same response collapse to one citation per document
    let resolved_multi =
        reg.resolve_and_deduplicate("Led engineering [1] and scaled QUIC [2] via [3].");
    assert_eq!(
        resolved_multi,
        "Led engineering [Karl Timmins - Curriculum Vitae.pdf] and scaled QUIC via [architecture.md]."
    );

    // Legacy filename#hash#chunk tags also resolve and deduplicate cleanly without hashes
    let resolved_legacy = reg.resolve_and_deduplicate(
        "Summary [Karl Timmins - Curriculum Vitae.pdf#a1b2c3d4#0, Karl Timmins - Curriculum Vitae.pdf#a1b2c3d4#1].",
    );
    assert_eq!(
        resolved_legacy,
        "Summary [Karl Timmins - Curriculum Vitae.pdf]."
    );

    // Out-of-range markers like [0] and [99] are stripped cleanly
    let resolved_oob = reg.resolve_and_deduplicate("Unknown claim [99] and zero [0], valid [1].");
    assert_eq!(
        resolved_oob,
        "Unknown claim and zero, valid [Karl Timmins - Curriculum Vitae.pdf]."
    );
}
