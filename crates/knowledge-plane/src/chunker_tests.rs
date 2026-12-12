use super::*;

#[test]
fn supported_extensions_are_case_insensitive() {
    for ok in [
        "a.md",
        "b.TXT",
        "c.Markdown",
        "dir/d.md",
        "data.JSON",
        "table.csv",
        "src/lib.rs",
        "paper.PDF",
        "arch.png",
        "audio.wav",
    ] {
        assert!(is_knowledge_file(Path::new(ok)), "{ok}");
    }
    for bad in ["a.bin", "b", "c.exe", ".md.bak"] {
        assert!(!is_knowledge_file(Path::new(bad)), "{bad}");
    }
}

#[test]
fn small_paragraphs_merge_and_empty_input_yields_nothing() {
    assert!(chunk_text("", 100).is_empty());
    assert!(chunk_text("  \n\n \n\n", 100).is_empty());
    let chunks = chunk_text("one\n\ntwo\n\nthree", 100);
    assert_eq!(chunks, vec!["one\n\ntwo\n\nthree"]);
}

#[test]
fn headings_stay_attached_to_the_text_they_introduce() {
    let body = "x".repeat(60);
    let text = format!("# One\n\n{body}\n\n# Two\n\n{body}\n\n# Dangling");
    let chunks = chunk_text(&text, 70);
    assert_eq!(chunks.len(), 3);
    assert!(chunks[0].starts_with("# One\n\n"), "{:?}", chunks[0]);
    assert!(chunks[1].starts_with("# Two\n\n"), "{:?}", chunks[1]);
    assert_eq!(chunks[2], "# Dangling", "a trailing heading is kept");
    // Stacked headings are kept together too.
    assert_eq!(
        chunk_text("# A\n\n## B\n\ntext", 100),
        vec!["# A\n## B\n\ntext"]
    );
}

#[test]
fn chunks_stay_under_the_limit_and_split_at_paragraphs() {
    let text = ["a".repeat(40), "b".repeat(40), "c".repeat(40)].join("\n\n");
    let chunks = chunk_text(&text, 90);
    assert_eq!(chunks.len(), 2);
    assert!(chunks.iter().all(|c| char_len(c) <= 90));
    assert_eq!(chunks[1], "c".repeat(40));
}

#[test]
fn oversized_paragraphs_become_overlapping_windows_without_losing_words() {
    let words: Vec<String> = (0..300).map(|i| format!("w{i}")).collect();
    let chunks = chunk_text(&words.join(" "), 200);
    assert!(chunks.len() > 3);
    assert!(
        chunks.iter().all(|c| char_len(c) <= 200),
        "all within limit"
    );

    // Consecutive windows share boundary words (overlap) and cover everything.
    let last_of_first = chunks[0].split(' ').next_back().unwrap();
    assert!(chunks[1].split(' ').any(|w| w == last_of_first));
    for w in &words {
        assert!(
            chunks.iter().any(|c| c.split(' ').any(|x| x == w)),
            "{w} lost"
        );
    }
}

#[test]
fn pathological_inputs_terminate() {
    let chunks = chunk_text(&"x".repeat(5000), 100);
    assert_eq!(
        chunks.len(),
        67,
        "pieces of 75 chars (100 minus the overlap budget)"
    );
    assert!(chunks.iter().all(|c| char_len(c) <= 100));
    assert_eq!(chunk_text("héllo wörld ünïcode", 8).len(), 3);
    assert_eq!(chunk_text("abc", 0).len(), 3, "max_chars is clamped to 1");
}
