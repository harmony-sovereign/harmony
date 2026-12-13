use super::*;
use crate::embedding::DeterministicHashEmbedder;

fn unit(dim: usize, hot: usize) -> Vec<f32> {
    let mut v = vec![0.0; dim];
    v[hot] = 1.0;
    v
}

#[test]
fn search_ranks_by_cosine_and_returns_text() {
    let mut s = LocalVectorStore::new("t", 4);
    s.add_chunk("a#0".into(), "alpha".into(), vec![1.0, 0.0, 0.0, 0.0])
        .unwrap();
    s.add_chunk("b#0".into(), "beta".into(), vec![0.8, 0.6, 0.0, 0.0])
        .unwrap();
    s.add_chunk("c#0".into(), "gamma".into(), vec![0.0, 0.0, 1.0, 0.0])
        .unwrap();

    let hits = s.search(&[2.0, 0.0, 0.0, 0.0], &[], 2).unwrap();
    assert_eq!(
        hits.iter()
            .map(|h| h.source_id.as_str())
            .collect::<Vec<_>>(),
        ["a#0", "b#0"]
    );
    assert_eq!(hits[0].text, "alpha");
    assert!(
        (hits[0].score - 1.0).abs() < 1e-6 && (hits[1].score - 0.8).abs() < 1e-6,
        "scale-invariant cosine"
    );
}

#[test]
fn invalid_input_is_rejected() {
    let mut s = LocalVectorStore::new("t", 3);
    assert!(
        s.add_chunk("x".into(), "t".into(), vec![1.0, 2.0]).is_err(),
        "wrong dim"
    );
    assert!(s
        .add_chunk("x".into(), "t".into(), vec![1.0, f32::NAN, 0.0])
        .is_err());
    assert!(s.search(&[1.0, 0.0], &[], 1).is_err());
    assert!(s.search(&[1.0, f32::INFINITY, 0.0], &[], 1).is_err());
    assert!(
        s.search(&[1.0, 0.0, 0.0], &[], 5).unwrap().is_empty(),
        "empty store is fine"
    );
}

#[test]
fn same_cid_replaces_and_top_k_is_capped() {
    let mut s = LocalVectorStore::new("t", 2);
    s.add_chunk("x#0".into(), "old".into(), vec![1.0, 0.0])
        .unwrap();
    s.add_chunk("x#0".into(), "new".into(), vec![0.0, 1.0])
        .unwrap();
    assert_eq!(s.len(), 1);
    assert_eq!(s.search(&[0.0, 1.0], &[], 1).unwrap()[0].text, "new");

    for i in 0..100 {
        s.add_chunk(format!("n#{i}"), String::new(), vec![1.0, i as f32])
            .unwrap();
    }
    assert_eq!(
        s.search(&[1.0, 0.0], &[], 1000).unwrap().len(),
        MAX_TOP_K as usize
    );
    assert_eq!(
        s.search(&[1.0, 0.0], &[], 0).unwrap().len(),
        1,
        "k is at least 1"
    );
}

#[test]
fn remove_source_drops_only_that_sources_chunks() {
    let mut s = LocalVectorStore::new("t", 2);
    for (cid, v) in [
        ("a.md#0", [1.0, 0.0]),
        ("a.md#1", [0.0, 1.0]),
        ("a.md.bak#0", [1.0, 1.0]),
    ] {
        s.add_chunk(cid.into(), String::new(), v.to_vec()).unwrap();
    }
    s.set_source_hash("a.md", 7);
    assert_eq!(s.remove_source("a.md"), 2);
    assert_eq!(s.len(), 1, "a.md.bak is a different source");
    assert_eq!(s.source_hash("a.md"), None);
}

#[test]
fn large_stores_prune_by_lsh_but_never_starve_the_result() {
    let dim = 64;
    let mut s = LocalVectorStore::new("t", dim);
    // Many near-identical "filler" chunks share one signature.
    for i in 0..700 {
        let mut v = unit(dim, 9);
        v[10] = i as f32 * 1e-4;
        s.add_chunk(format!("filler#{i}"), String::new(), v)
            .unwrap();
    }
    let target = unit(dim, 5);
    s.add_chunk("target#0".into(), "needle".into(), target.clone())
        .unwrap();

    let key = s.signature(&target);
    let filler_sig = s.signature(&unit(dim, 9));
    assert!(
        LshHasher::hamming(key, filler_sig) > PRUNE_HAMMING,
        "test premise: filler is outside the prune radius"
    );

    // Pruned to the lone near chunk, which is enough for k = 1.
    assert_eq!(
        s.search(&target, &[key], 1).unwrap()[0].source_id,
        "target#0"
    );
    // Only 1 candidate for k = 3: the exact scan fallback fills the result.
    let hits = s.search(&target, &[key], 3).unwrap();
    assert_eq!(hits.len(), 3);
    assert_eq!(hits[0].source_id, "target#0");
    // A key near nothing prunes every chunk; the fallback still finds the target.
    assert_eq!(
        s.search(&target, &[!key], 3).unwrap()[0].source_id,
        "target#0"
    );
}
#[test]
fn advert_summarizes_without_exposing_content() {
    let mut s = LocalVectorStore::new("hash-v1-8", 8);
    for i in 0..40 {
        s.add_chunk(format!("d#{i}"), format!("secret text {i}"), unit(8, i % 8))
            .unwrap();
    }
    let ad = s.advert();
    assert_eq!(
        (ad.num_chunks, ad.embedding_dim, ad.embedder_id.as_str()),
        (40, 8, "hash-v1-8")
    );
    assert!(
        !ad.bucket_keys.is_empty() && ad.bucket_keys.len() <= 8,
        "40 chunks, 8 distinct directions"
    );
    assert!(LocalVectorStore::new("e", 8)
        .advert()
        .bucket_keys
        .is_empty());
}

fn temp_path(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("harmony-store-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir.join("index.bin")
}

#[test]
fn persistence_round_trips_and_survives_reload() {
    let path = temp_path("roundtrip");
    let mut s = LocalVectorStore::new("e1", 3);
    s.add_chunk("a.md#0".into(), "hello".into(), vec![1.0, 2.0, 3.0])
        .unwrap();
    s.set_source_hash("a.md", 42);
    s.save(&path).unwrap();

    let loaded = LocalVectorStore::load(&path).unwrap();
    assert_eq!(
        (loaded.embedder_id(), loaded.dim(), loaded.len()),
        ("e1", 3, 1)
    );
    assert_eq!(loaded.source_hash("a.md"), Some(42));
    let a = s.search(&[1.0, 2.0, 3.0], &[], 1).unwrap();
    assert_eq!(a, loaded.search(&[1.0, 2.0, 3.0], &[], 1).unwrap());
    assert_eq!(loaded.advert(), s.advert());
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn corrupt_or_foreign_files_fail_cleanly() {
    let path = temp_path("corrupt");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    assert!(LocalVectorStore::load(&path).is_err(), "missing file");
    std::fs::write(&path, b"definitely not an index").unwrap();
    assert!(LocalVectorStore::load(&path).is_err());
    // A huge declared length must hit the codec limit, not allocate.
    std::fs::write(&path, [0xFFu8; 64]).unwrap();
    assert!(LocalVectorStore::load(&path).is_err());
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[tokio::test]
async fn vector_store_trait_round_trips() {
    let mut s = LocalVectorStore::new("t", 2);
    VectorStore::store_chunk(&mut s, "cid-1".into(), vec![1.0, 0.0])
        .await
        .unwrap();
    VectorStore::store_chunk(&mut s, "cid-2".into(), vec![0.0, 1.0])
        .await
        .unwrap();
    assert_eq!(
        s.top_k(vec![0.1, 1.0], 1).await.unwrap(),
        vec!["cid-2".to_string()]
    );
}

#[tokio::test]
async fn ingest_chunks_embeds_and_replaces_by_source() {
    let embedder = DeterministicHashEmbedder::new(128);
    let mut s = LocalVectorStore::new(embedder.id(), 128);
    let doc = "QUIC failover keeps sessions alive.\n\nThe cache is rebuilt by replay.";

    let n = ingest_document(&mut s, &embedder, "notes.md", doc, 40)
        .await
        .unwrap();
    assert!(n >= 2);
    assert_eq!(s.len(), n);
    // Re-ingesting replaces rather than duplicates.
    let again = ingest_document(&mut s, &embedder, "notes.md", "just one short line", 1000)
        .await
        .unwrap();
    assert_eq!((again, s.len()), (1, 1));

    let q = embedder.embed_one("short line");
    assert_eq!(s.search(&q, &[], 1).unwrap()[0].source_id, "notes.md#0");
}

#[test]
fn test_multi_party_duplicate_upload_attaches_tags_without_reindexing() {
    let embedder = DeterministicHashEmbedder::new(64);
    let mut store = LocalVectorStore::new_turboquant(embedder.id(), 64);

    let doc_a = "QUIC failover keeps distributed inference sessions alive.\n\n\
                 TurboQuant compresses KV caches by nearly five times.";
    let norm_a = crate::dedup::normalize_document_text(doc_a);
    let chunks_a = vec![
        "QUIC failover keeps distributed inference sessions alive.".to_string(),
        "TurboQuant compresses KV caches by nearly five times.".to_string(),
    ];
    let first = store
        .commit_lexical_stage_one(
            "guide.md",
            &norm_a,
            &chunks_a,
            &chunks_a,
            &["tenant:alice".to_string()],
            "peer-local",
            1_730_000_001_000,
        )
        .unwrap();
    assert!(!first.deduplicated);
    assert_eq!(first.chunks_indexed, 2);
    assert_eq!(first.total_documents, 1);
    assert_eq!(first.pending_embed_chunks.len(), 2);

    let doc_b = " \u{FEFF}QUIC failover keeps distributed inference sessions alive.  \r\n\r\n\
                 TurboQuant compresses KV caches by nearly five times.\r\n";
    let norm_b = crate::dedup::normalize_document_text(doc_b);
    let second = store
        .commit_lexical_stage_one(
            "copy.md",
            &norm_b,
            &chunks_a,
            &chunks_a,
            &["tenant:bob".to_string()],
            "peer-local",
            1_730_000_002_000,
        )
        .unwrap();
    assert!(second.deduplicated);
    assert_eq!(second.document_id, first.document_id);
    assert_eq!(second.chunks_indexed, 0);
    assert_eq!(second.total_documents, 1);
    assert!(second.pending_embed_chunks.is_empty());

    let listed = store.list_documents(None);
    assert_eq!(listed.len(), 1);
    assert!(listed[0].tags.contains(&"tenant:alice".to_string()));
    assert!(listed[0].tags.contains(&"tenant:bob".to_string()));

    let detach = store
        .delete_document(&first.document_id, Some("tenant:alice"))
        .unwrap();
    assert!(detach.deleted);
    assert!(detach.tag_detached_only);
    assert_eq!(detach.chunks_removed, 0);
    assert_eq!(detach.total_documents, 1);
    assert_eq!(store.len(), 2);

    let full_delete = store
        .delete_document(&first.document_id, Some("tenant:bob"))
        .unwrap();
    assert!(full_delete.deleted);
    assert!(!full_delete.tag_detached_only);
    assert_eq!(full_delete.chunks_removed, 2);
    assert_eq!(full_delete.total_documents, 0);
    assert!(store.is_empty());
    assert!(store.advert().token_bloom_filter.is_empty());
}

#[tokio::test]
async fn test_two_speed_stage_one_bm25_queryable_before_dense_backfill() {
    let embedder = DeterministicHashEmbedder::new(64);
    let mut store = LocalVectorStore::new_turboquant(embedder.id(), 64);
    let doc = "ERR_QUIC_0x9F4A occurs when a WAN link drops mid-batch.";
    let norm = crate::dedup::normalize_document_text(doc);
    let chunks = vec![doc.to_string()];

    let started = std::time::Instant::now();
    let stage1 = store
        .commit_lexical_stage_one(
            "wan_errors.md",
            &norm,
            &chunks,
            &chunks,
            &[],
            "peer-local",
            1_730_000_003_000,
        )
        .unwrap();
    let elapsed = started.elapsed();
    assert!(
        elapsed < std::time::Duration::from_millis(150),
        "stage 1 lexical commit took {elapsed:?}"
    );

    let q_emb = embedder.embed_one("ERR_QUIC_0x9F4A");
    let hits = store
        .search_hybrid(&q_emb, Some("ERR_QUIC_0x9F4A"), &[], 3)
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert!(hits[0].text.contains("ERR_QUIC_0x9F4A"));
    assert!(!store.list_documents(None)[0].vectors_ready);

    // Simulate slow 200ms background embedder before Stage-2 dense backfill.
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let texts: Vec<String> = stage1
        .pending_embed_chunks
        .iter()
        .map(|(_, t)| t.clone())
        .collect();
    let embs = embedder.embed(&texts).await.unwrap();
    assert!(store
        .apply_dense_backfill(&stage1.document_id, embs)
        .unwrap());
    assert!(store.list_documents(None)[0].vectors_ready);
    assert!(!store.advert().centroid_sketches.is_empty());
}

#[test]
fn test_search_hybrid_scoped_returns_ascending_chunks_for_broad_overview_query() {
    let embedder = DeterministicHashEmbedder::new(64);
    let mut store = LocalVectorStore::new_turboquant(embedder.id(), 64);

    let attached_chunks = vec![
        "[doc: brief.pdf | section: Page 1]\nIntroduction to Hydrogen distributed swarm."
            .to_string(),
        "[doc: brief.pdf | section: Page 2]\nTurboQuant KV compression reduces memory 4.8x."
            .to_string(),
        "[doc: brief.pdf | section: Page 3]\nDISCO speculative verification accelerates decoding."
            .to_string(),
    ];
    let attached_norm = crate::dedup::normalize_document_text(&attached_chunks.join("\n\n"));
    let attached = store
        .commit_lexical_stage_one(
            "brief.pdf",
            &attached_norm,
            &attached_chunks,
            &attached_chunks,
            &[],
            "peer-local",
            1_730_000_010_000,
        )
        .unwrap();

    let other_chunks = vec![
        "[doc: unrelated.md | section: root]\nUnrelated cafeteria schedule for Tuesday."
            .to_string(),
    ];
    let other_norm = crate::dedup::normalize_document_text(&other_chunks[0]);
    let _other = store
        .commit_lexical_stage_one(
            "unrelated.md",
            &other_norm,
            &other_chunks,
            &other_chunks,
            &[],
            "peer-local",
            1_730_000_011_000,
        )
        .unwrap();

    let q_emb = embedder.embed_one("describe the document attached");
    let hits = store
        .search_hybrid_scoped(
            &q_emb,
            Some("describe the document attached"),
            &[],
            10,
            std::slice::from_ref(&attached.document_id),
        )
        .unwrap();

    assert_eq!(hits.len(), 3);
    assert!(hits[0].source_id.ends_with("#0"));
    assert!(hits[1].source_id.ends_with("#1"));
    assert!(hits[2].source_id.ends_with("#2"));
    assert!(hits.iter().all(|h| h.source_id.starts_with("brief.pdf#")));
}

#[test]
fn test_search_hybrid_scoped_isolates_attached_document_ids_from_other_corpus_docs() {
    let embedder = DeterministicHashEmbedder::new(64);
    let mut store = LocalVectorStore::new_turboquant(embedder.id(), 64);

    let doc1_chunks =
        vec!["[doc: attached.md | section: Notes]\nAlpha protocol uses QUIC streams.".to_string()];
    let doc1 = store
        .commit_lexical_stage_one(
            "attached.md",
            &doc1_chunks[0],
            &doc1_chunks,
            &doc1_chunks,
            &[],
            "peer-local",
            1_730_000_020_000,
        )
        .unwrap();

    let doc2_chunks = vec![
        "[doc: noise.md | section: Noise]\nAlpha protocol alpha protocol alpha protocol."
            .to_string(),
    ];
    let _doc2 = store
        .commit_lexical_stage_one(
            "noise.md",
            &doc2_chunks[0],
            &doc2_chunks,
            &doc2_chunks,
            &[],
            "peer-local",
            1_730_000_021_000,
        )
        .unwrap();

    let q_emb = embedder.embed_one("alpha protocol");
    let scoped = store
        .search_hybrid_scoped(
            &q_emb,
            Some("alpha protocol"),
            &[],
            5,
            std::slice::from_ref(&doc1.document_id),
        )
        .unwrap();
    assert_eq!(scoped.len(), 1);
    assert!(scoped[0].source_id.starts_with("attached.md#"));

    let unknown = store
        .search_hybrid_scoped(
            &q_emb,
            Some("alpha protocol"),
            &[],
            5,
            &["nonexistent0000".to_string()],
        )
        .unwrap();
    assert!(unknown.is_empty());
}

#[test]
fn test_search_hybrid_zero_bm25_and_summary_prompts_return_ascending_chunks_from_zero() {
    let mut store = LocalVectorStore::new("custom-4", 4);

    let chunks: Vec<String> = (0..6)
        .map(|i| {
            format!(
                "[doc: brief.pdf | section: Section {i}]\nChunk {i} details distributed tensor inference."
            )
        })
        .collect();
    let norm = crate::dedup::normalize_document_text(&chunks.join("\n\n"));
    let doc = store
        .commit_lexical_stage_one(
            "brief.pdf",
            &norm,
            &chunks,
            &chunks,
            &[],
            "peer-local",
            1_730_000_030_000,
        )
        .unwrap();
    // Make chunk #5 artificially have highest dense cosine similarity to q_emb ([1, 0, 0, 0]).
    let embs = vec![
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.1, 0.9, 0.0, 0.0],
        vec![0.2, 0.8, 0.0, 0.0],
        vec![0.3, 0.7, 0.0, 0.0],
        vec![0.4, 0.6, 0.0, 0.0],
        vec![1.0, 0.0, 0.0, 0.0],
    ];
    assert!(store.apply_dense_backfill(&doc.document_id, embs).unwrap());
    let q_emb = vec![1.0, 0.0, 0.0, 0.0];

    for prompt in [
        "summarize the attached document",
        "provide context on the attached document",
        "xylophone nebula quasar",
    ] {
        let unscoped = store.search_hybrid(&q_emb, Some(prompt), &[], 3).unwrap();
        assert_eq!(unscoped.len(), 3, "prompt={prompt}");
        assert!(unscoped[0].source_id.ends_with("#0"), "{unscoped:?}");
        assert!(unscoped[1].source_id.ends_with("#1"), "{unscoped:?}");
        assert!(unscoped[2].source_id.ends_with("#2"), "{unscoped:?}");

        let scoped = store
            .search_hybrid_scoped(
                &q_emb,
                Some(prompt),
                &[],
                3,
                std::slice::from_ref(&doc.document_id),
            )
            .unwrap();
        assert_eq!(scoped.len(), 3, "scoped prompt={prompt}");
        assert!(scoped[0].source_id.ends_with("#0"), "{scoped:?}");
        assert!(scoped[1].source_id.ends_with("#1"), "{scoped:?}");
        assert!(scoped[2].source_id.ends_with("#2"), "{scoped:?}");
    }
}

#[cfg(unix)]
fn try_symlink_file(target: &Path, link: &Path) -> bool {
    std::os::unix::fs::symlink(target, link).is_ok()
}

#[cfg(windows)]
fn try_symlink_file(target: &Path, link: &Path) -> bool {
    std::os::windows::fs::symlink_file(target, link).is_ok()
}

#[cfg(unix)]
fn try_symlink_dir(target: &Path, link: &Path) -> bool {
    std::os::unix::fs::symlink(target, link).is_ok()
}

#[cfg(windows)]
fn try_symlink_dir(target: &Path, link: &Path) -> bool {
    std::os::windows::fs::symlink_dir(target, link).is_ok()
}

#[test]
fn collect_indexable_files_enforces_containment_skips_symlinks_secrets_and_oversized() {
    let root = std::env::temp_dir().join(format!("harmony-kfs-sec-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let kb_dir = root.join("kb");
    let outside_dir = root.join("outside");
    std::fs::create_dir_all(kb_dir.join("nested")).unwrap();
    std::fs::create_dir_all(kb_dir.join(".hidden")).unwrap();
    std::fs::create_dir_all(&outside_dir).unwrap();

    // Valid files.
    std::fs::write(kb_dir.join("guide.md"), b"Swarm guide").unwrap();
    std::fs::write(kb_dir.join("nested/notes.txt"), b"Nested notes").unwrap();

    // Dotfiles, secret extensions, SSH key names, and oversized file.
    std::fs::write(kb_dir.join(".env"), b"SECRET=1").unwrap();
    std::fs::write(kb_dir.join(".hidden/ignored.md"), b"Hidden").unwrap();
    std::fs::write(kb_dir.join("prod.env"), b"SECRET=2").unwrap();
    std::fs::write(kb_dir.join("tls.key"), b"PRIVATE KEY").unwrap();
    std::fs::write(kb_dir.join("cert.pem"), b"CERT").unwrap();
    std::fs::write(kb_dir.join("id_rsa"), b"SSH KEY").unwrap();
    std::fs::write(kb_dir.join("id_ed25519"), b"SSH KEY").unwrap();
    std::fs::write(kb_dir.join("id_ed25519.txt"), b"SSH KEY").unwrap();
    std::fs::write(kb_dir.join("oversized.md"), vec![b'x'; 2048]).unwrap();

    // External secret + symlink tests (when OS allows symlinks).
    let outside_secret = outside_dir.join("secret.md");
    std::fs::write(&outside_secret, b"Top secret outside root").unwrap();
    let _ = try_symlink_file(&outside_secret, &kb_dir.join("escape.md"));
    let _ = try_symlink_dir(&outside_dir, &kb_dir.join("escape_dir"));

    let files = collect_indexable_files(&kb_dir, 8, 1000, 1024).unwrap();
    let rels: Vec<&str> = files.iter().map(|(r, _)| r.as_str()).collect();
    assert_eq!(rels, vec!["guide.md", "nested/notes.txt"]);

    // Direct containment guard rejects external files and oversized files on all platforms.
    let err = read_contained_knowledge_file(&kb_dir, &outside_secret, 1024)
        .expect_err("reading outside root must fail");
    assert!(err.to_string().contains("escapes root"), "{err}");

    let err_oversized = read_contained_knowledge_file(&kb_dir, &kb_dir.join("oversized.md"), 1024)
        .expect_err("reading oversized file must fail");
    assert!(
        err_oversized.to_string().contains("exceeds"),
        "{err_oversized}"
    );

    let _ = std::fs::remove_dir_all(&root);
}
