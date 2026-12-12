use super::*;
use axum::{extract::Path as AxumPath, http::StatusCode, routing::get, Router};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn temp_dir(name: &str) -> PathBuf {
    let stamp = format!("{}-{}-{}", name, std::process::id(), chrono_like_now());
    std::env::temp_dir().join(stamp)
}

fn chrono_like_now() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

#[tokio::test]
async fn assigned_middle_slice_downloads_only_needed_shards() {
    let repo = "Qwen/Qwen2.5-1.5B-Instruct";
    let requests = Arc::new(Mutex::new(Vec::<String>::new()));

    let config = serde_json::json!({
        "model_type": "qwen2",
        "vocab_size": 32000,
        "hidden_size": 512,
        "intermediate_size": 1536,
        "num_hidden_layers": 28,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_position_embeddings": 4096,
        "attention_bias": true
    })
    .to_string();

    let index = serde_json::json!({
        "weight_map": {
            "model.embed_tokens.weight": "model-00001-of-00003.safetensors",
            "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00003.safetensors",
            "model.layers.7.self_attn.q_proj.weight": "model-00001-of-00003.safetensors",
            "model.layers.8.self_attn.q_proj.weight": "model-00002-of-00003.safetensors",
            "model.layers.15.self_attn.q_proj.weight": "model-00002-of-00003.safetensors",
            "model.layers.16.self_attn.q_proj.weight": "model-00003-of-00003.safetensors",
            "model.layers.27.self_attn.q_proj.weight": "model-00003-of-00003.safetensors",
            "model.norm.weight": "model-00003-of-00003.safetensors",
            "lm_head.weight": "model-00003-of-00003.safetensors"
        }
    })
    .to_string();

    let files: Arc<HashMap<String, Vec<u8>>> = Arc::new(HashMap::from([
        (
            format!("{repo}/resolve/main/config.json"),
            config.into_bytes(),
        ),
        (
            format!("{repo}/resolve/main/tokenizer.json"),
            b"{\"model\":{}}".to_vec(),
        ),
        (
            format!("{repo}/resolve/main/model.safetensors.index.json"),
            index.into_bytes(),
        ),
        (
            format!("{repo}/resolve/main/model-00001-of-00003.safetensors"),
            b"shard1".to_vec(),
        ),
        (
            format!("{repo}/resolve/main/model-00002-of-00003.safetensors"),
            b"shard2".to_vec(),
        ),
        (
            format!("{repo}/resolve/main/model-00003-of-00003.safetensors"),
            b"shard3".to_vec(),
        ),
    ]));

    let app = {
        let files = files.clone();
        let requests = requests.clone();
        Router::new().route(
            "/{*path}",
            get(move |AxumPath(path): AxumPath<String>| {
                let files = files.clone();
                let requests = requests.clone();
                async move {
                    lock(&requests).push(path.clone());
                    if let Some(body) = files.get(&path) {
                        (StatusCode::OK, body.clone())
                    } else {
                        (StatusCode::NOT_FOUND, Vec::new())
                    }
                }
            }),
        )
    };

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let cache = temp_dir("hf-fetch-test");
    let range = LayerRange { start: 8, end: 16 };
    let base = format!("http://{addr}");
    let out = fetch_slice_artifacts_with_base(repo, Some(&cache), range, 28, &base, false)
        .await
        .unwrap();

    let calls = lock(&requests).clone();
    assert!(
        calls.contains(&format!("{repo}/resolve/main/config.json")),
        "missing config fetch: {calls:?}"
    );
    assert!(
        calls.contains(&format!("{repo}/resolve/main/tokenizer.json")),
        "missing tokenizer fetch: {calls:?}"
    );
    assert!(
        calls.contains(&format!("{repo}/resolve/main/model.safetensors.index.json")),
        "missing index fetch: {calls:?}"
    );
    assert!(
        calls.contains(&format!(
            "{repo}/resolve/main/model-00002-of-00003.safetensors"
        )),
        "missing middle shard fetch: {calls:?}"
    );
    assert!(
        !calls.contains(&format!(
            "{repo}/resolve/main/model-00001-of-00003.safetensors"
        )),
        "unexpected first shard fetch: {calls:?}"
    );
    assert!(
        !calls.contains(&format!(
            "{repo}/resolve/main/model-00003-of-00003.safetensors"
        )),
        "unexpected final shard fetch: {calls:?}"
    );

    assert!(out.ends_with(sanitize_repo_id(repo).unwrap()));
    let _ = std::fs::remove_dir_all(cache);
    server.abort();
}

#[test]
fn needed_shards_includes_head_shard_only_when_early_exit_enabled() {
    let index = serde_json::json!({
        "weight_map": {
            "model.embed_tokens.weight": "shard1.safetensors",
            "model.layers.0.self_attn.q_proj.weight": "shard1.safetensors",
            "model.layers.15.self_attn.q_proj.weight": "shard2.safetensors",
            "model.layers.27.self_attn.q_proj.weight": "shard3.safetensors",
            "model.norm.weight": "shard3.safetensors",
            "lm_head.weight": "shard3.safetensors"
        }
    })
    .to_string();

    let mid = LayerRange { start: 8, end: 16 };
    let without = needed_shards_for_range(&index, mid, 28, false).unwrap();
    assert_eq!(without, vec!["shard2.safetensors"]);

    let with_exit = needed_shards_for_range(&index, mid, 28, true).unwrap();
    assert_eq!(with_exit, vec!["shard2.safetensors", "shard3.safetensors"]);
}

#[test]
fn repo_id_validation_rejects_traversal_and_malformed_ids() {
    assert!(validate_repo_id("Qwen/Qwen2.5-1.5B-Instruct").is_ok());
    assert!(validate_repo_id("gpt2").is_ok());
    assert!(validate_repo_id("meta-llama/Llama-3.1_8B-Instruct").is_ok());
    assert_eq!(
        sanitize_repo_id("Qwen/Qwen2.5-1.5B-Instruct").unwrap(),
        "Qwen-Qwen2.5-1.5B-Instruct"
    );

    for bad in [
        "",
        "   ",
        ".",
        "..",
        "../bar",
        "foo/..",
        "foo/../../bar",
        "/etc/passwd",
        "org/model/extra",
        "org/",
        "/model",
        "org//model",
        "org\\model",
        "org/model\0",
        " org/model",
    ] {
        assert!(
            validate_repo_id(bad).is_err(),
            "expected validate_repo_id to reject '{bad}'"
        );
        assert!(
            sanitize_repo_id(bad).is_err(),
            "expected sanitize_repo_id to reject '{bad}'"
        );
        assert!(
            model_cache_dir(bad, None).is_err(),
            "expected model_cache_dir to reject '{bad}'"
        );
    }
}

#[test]
fn needed_shards_rejects_traversal_and_invalid_shard_names() {
    let mid = LayerRange { start: 8, end: 16 };
    for bad_shard in [
        "../escape.safetensors",
        "../../etc/passwd",
        "/etc/passwd",
        "/tmp/evil.safetensors",
        "sub/model-00001.safetensors",
        "..\\escape.safetensors",
        ".hidden.safetensors",
        "model..safetensors",
        "weights.bin",
    ] {
        let index = serde_json::json!({
            "weight_map": {
                "model.layers.8.self_attn.q_proj.weight": bad_shard,
            }
        })
        .to_string();
        assert!(
            needed_shards_for_range(&index, mid, 28, false).is_err(),
            "expected needed_shards_for_range to reject shard '{bad_shard}'"
        );
    }
}

#[tokio::test]
async fn fetch_and_prepare_reject_traversal_repo_ids_and_malicious_weight_map() {
    let root = temp_dir("hf-sec-031");
    let cache_root = root.join("cache");
    std::fs::create_dir_all(&cache_root).unwrap();

    for bad_repo in ["..", ".", "foo/../../bar", "/etc/passwd"] {
        assert!(
            prepare_model_metadata_with_base(bad_repo, Some(&cache_root), "http://127.0.0.1:1")
                .await
                .is_err(),
            "prepare_model_metadata_with_base must reject '{bad_repo}'"
        );
        assert!(
            fetch_slice_artifacts_with_base(
                bad_repo,
                Some(&cache_root),
                LayerRange { start: 0, end: 1 },
                2,
                "http://127.0.0.1:1",
                false,
            )
            .await
            .is_err(),
            "fetch_slice_artifacts_with_base must reject '{bad_repo}'"
        );
    }

    let config = serde_json::json!({
        "model_type": "qwen2",
        "vocab_size": 32000,
        "hidden_size": 512,
        "intermediate_size": 1536,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_position_embeddings": 4096,
        "attention_bias": true
    })
    .to_string();

    let evil_index = serde_json::json!({
        "weight_map": {
            "model.embed_tokens.weight": "../escape.safetensors",
            "model.layers.0.self_attn.q_proj.weight": "../escape.safetensors"
        }
    })
    .to_string();

    let repo = "Qwen/Evil-Index-Test";
    let requests = Arc::new(Mutex::new(Vec::<String>::new()));
    let files: Arc<HashMap<String, Vec<u8>>> = Arc::new(HashMap::from([
        (
            format!("{repo}/resolve/main/config.json"),
            config.into_bytes(),
        ),
        (
            format!("{repo}/resolve/main/tokenizer.json"),
            b"{\"model\":{}}".to_vec(),
        ),
        (
            format!("{repo}/resolve/main/model.safetensors.index.json"),
            evil_index.into_bytes(),
        ),
        (
            format!("{repo}/resolve/main/../escape.safetensors"),
            b"pwned".to_vec(),
        ),
    ]));

    let app = {
        let files = files.clone();
        let requests = requests.clone();
        Router::new().route(
            "/{*path}",
            get(move |AxumPath(path): AxumPath<String>| {
                let files = files.clone();
                let requests = requests.clone();
                async move {
                    lock(&requests).push(path.clone());
                    if let Some(body) = files.get(&path) {
                        (StatusCode::OK, body.clone())
                    } else {
                        (StatusCode::NOT_FOUND, Vec::new())
                    }
                }
            }),
        )
    };

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let base = format!("http://{addr}");
    let res = fetch_slice_artifacts_with_base(
        repo,
        Some(&cache_root),
        LayerRange { start: 0, end: 2 },
        4,
        &base,
        false,
    )
    .await;
    assert!(
        res.is_err(),
        "expected fetch_slice_artifacts_with_base to reject traversal weight_map"
    );
    assert!(
        !cache_root.join("escape.safetensors").exists(),
        "traversal shard must never be written outside repo cache dir"
    );
    let calls = lock(&requests).clone();
    assert!(
        !calls.iter().any(|c| c.contains("escape.safetensors")),
        "traversal shard URL must never be requested: {calls:?}"
    );

    server.abort();
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn air_gapped_rejects_uncached_hf_fetch_before_any_http_request() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let hits = Arc::new(AtomicUsize::new(0));
    let hits_srv = hits.clone();
    let app = Router::new().route(
        "/{*path}",
        get(move || {
            let hits = hits_srv.clone();
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                (StatusCode::OK, Vec::<u8>::new())
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let root = temp_dir("hf-air-gapped");
    std::fs::create_dir_all(&root).unwrap();
    let base = format!("http://{addr}");

    let err = prepare_model_metadata_with_base_and_air_gapped(
        "Qwen/Qwen2.5-1.5B-Instruct",
        Some(&root),
        &base,
        true,
    )
    .await
    .expect_err("air-gapped mode must reject uncached HF metadata fetch");
    assert!(
        format!("{err:#}").contains("--air-gapped"),
        "expected clear offline error, got: {err:#}"
    );
    assert_eq!(
        hits.load(Ordering::SeqCst),
        0,
        "air-gapped mode must block before any HTTP request"
    );

    let err2 = fetch_slice_artifacts_with_p2p_and_base_and_air_gapped(
        "Qwen/Qwen2.5-1.5B-Instruct",
        Some(&root),
        LayerRange { start: 0, end: 2 },
        4,
        &base,
        false,
        None,
        true,
    )
    .await
    .expect_err("air-gapped mode must reject uncached HF shard fetch");
    assert!(format!("{err2:#}").contains("--air-gapped"), "{err2:#}");
    assert_eq!(hits.load(Ordering::SeqCst), 0);

    server.abort();
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn hf_redirect_policy_allows_only_https_hf_domains_and_blocks_ssrf() {
    use axum::http::header::LOCATION;
    use std::sync::atomic::{AtomicUsize, Ordering};

    for allowed in [
        "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/main/config.json",
        "https://cdn-lfs.huggingface.co/repos/foo",
        "https://cas-bridge.xethub.hf.co/xet-bridge-us/abc",
        "https://hf.co/Qwen/model",
    ] {
        let url = reqwest::Url::parse(allowed).unwrap();
        assert!(
            is_allowed_hf_redirect_url(&url),
            "expected allow: {allowed}"
        );
    }
    for blocked in [
        "http://huggingface.co/foo",
        "http://cdn-lfs.hf.co/foo",
        "https://169.254.169.254/latest/meta-data/",
        "https://127.0.0.1:8080/secret",
        "https://[::1]/secret",
        "https://evil.example/payload",
        "https://evilhuggingface.co/payload",
        "https://not-hf.co/payload",
        "https://user:pass@huggingface.co/foo",
    ] {
        let url = reqwest::Url::parse(blocked).unwrap();
        assert!(
            !is_allowed_hf_redirect_url(&url),
            "expected block: {blocked}"
        );
    }

    let trap_hits = Arc::new(AtomicUsize::new(0));
    let trap_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let trap_addr = trap_listener.local_addr().unwrap();
    let trap_hits_srv = trap_hits.clone();
    let trap_app = Router::new().route(
        "/exfil",
        get(move || {
            let hits = trap_hits_srv.clone();
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                "trap"
            }
        }),
    );
    let trap_server = tokio::spawn(async move {
        let _ = axum::serve(trap_listener, trap_app).await;
    });

    let loc = format!("http://{trap_addr}/exfil");
    let redir_app = Router::new().route(
        "/{*path}",
        get(move || {
            let loc = loc.clone();
            async move { (StatusCode::TEMPORARY_REDIRECT, [(LOCATION, loc)], "") }
        }),
    );
    let redir_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let redir_addr = redir_listener.local_addr().unwrap();
    let redir_server = tokio::spawn(async move {
        let _ = axum::serve(redir_listener, redir_app).await;
    });

    let root = temp_dir("hf-redir-block");
    std::fs::create_dir_all(&root).unwrap();
    let err = prepare_model_metadata_with_base(
        "Qwen/Qwen2.5-1.5B-Instruct",
        Some(&root),
        &format!("http://{redir_addr}"),
    )
    .await
    .expect_err("redirect to non-HF host must be blocked");
    assert!(
        format!("{err:#}").contains("disallowed target"),
        "expected redirect block error, got: {err:#}"
    );
    assert_eq!(trap_hits.load(Ordering::SeqCst), 0);

    redir_server.abort();
    trap_server.abort();
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn hf_revision_and_model_spec_pinning_works_and_rejects_conflicts() {
    let sha = "0123456789abcdef0123456789abcdef01234567";
    assert!(is_commit_sha_hex(sha));
    assert!(!is_commit_sha_hex("main"));

    assert_eq!(
        parse_hf_model_spec(&format!("Qwen/Qwen2.5-1.5B-Instruct@{sha}"), None).unwrap(),
        (
            "Qwen/Qwen2.5-1.5B-Instruct".to_string(),
            Some(sha.to_string())
        )
    );
    assert_eq!(
        parse_hf_model_spec("Qwen/Qwen2.5-1.5B-Instruct", Some(sha)).unwrap(),
        (
            "Qwen/Qwen2.5-1.5B-Instruct".to_string(),
            Some(sha.to_string())
        )
    );
    assert!(
        parse_hf_model_spec(&format!("Qwen/Qwen2.5-1.5B-Instruct@{sha}"), Some("main")).is_err()
    );
    assert!(parse_hf_model_spec("Qwen/Qwen2.5-1.5B-Instruct@../evil", None).is_err());
    assert!(parse_hf_model_spec("Qwen/Qwen2.5-1.5B-Instruct@foo/bar", None).is_err());
}

#[tokio::test]
async fn hf_fetch_pins_revision_verifies_x_linked_etag_and_enforces_require_checksums() {
    use axum::http::header::HeaderName;

    let sha = "abcdef0123456789abcdef0123456789abcdef01";
    let repo = "Qwen/Qwen2.5-Pinned";
    let config_bytes = serde_json::json!({
        "model_type": "qwen2",
        "vocab_size": 32000,
        "hidden_size": 512,
        "intermediate_size": 1536,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_position_embeddings": 4096,
        "attention_bias": true
    })
    .to_string()
    .into_bytes();
    let tok_bytes = b"{\"model\":{}}".to_vec();
    let index_bytes = serde_json::json!({
        "weight_map": {
            "model.embed_tokens.weight": "model-00001-of-00001.safetensors",
            "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00001.safetensors"
        }
    })
    .to_string()
    .into_bytes();
    let shard_bytes = b"verified-shard-bytes".to_vec();
    let shard_digest = compute_plane::sha256_bytes_hex(&shard_bytes);
    let cfg_digest = compute_plane::sha256_bytes_hex(&config_bytes);
    let tok_digest = compute_plane::sha256_bytes_hex(&tok_bytes);
    let idx_digest = compute_plane::sha256_bytes_hex(&index_bytes);

    let files: Arc<HashMap<String, (Vec<u8>, String)>> = Arc::new(HashMap::from([
        (
            format!("{repo}/resolve/{sha}/config.json"),
            (config_bytes, cfg_digest),
        ),
        (
            format!("{repo}/resolve/{sha}/tokenizer.json"),
            (tok_bytes, tok_digest),
        ),
        (
            format!("{repo}/resolve/{sha}/model.safetensors.index.json"),
            (index_bytes, idx_digest),
        ),
        (
            format!("{repo}/resolve/{sha}/model-00001-of-00001.safetensors"),
            (shard_bytes, shard_digest),
        ),
    ]));

    let corrupt_shard = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let app = {
        let files = files.clone();
        let corrupt = corrupt_shard.clone();
        Router::new().route(
            "/{*path}",
            get(move |AxumPath(path): AxumPath<String>| {
                let files = files.clone();
                let corrupt = corrupt.clone();
                async move {
                    let Some((body, digest)) = files.get(&path) else {
                        return (
                            StatusCode::NOT_FOUND,
                            [(HeaderName::from_static("x-linked-etag"), String::new())],
                            Vec::new(),
                        );
                    };
                    let out_body = if path.ends_with(".safetensors")
                        && corrupt.load(std::sync::atomic::Ordering::SeqCst)
                    {
                        b"tampered-shard-bytes".to_vec()
                    } else {
                        body.clone()
                    };
                    (
                        StatusCode::OK,
                        [(
                            HeaderName::from_static("x-linked-etag"),
                            format!("\"{digest}\""),
                        )],
                        out_body,
                    )
                }
            }),
        )
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let cache_root = temp_dir("hf-sha256");
    let base = format!("http://{addr}");
    let opts = HfFetchOptions {
        revision: Some(sha),
        allow_symlinks: false,
        require_checksums: true,
        air_gapped: false,
    };

    let err = fetch_slice_artifacts_with_p2p_and_base_and_options(
        repo,
        Some(&cache_root),
        LayerRange { start: 0, end: 2 },
        4,
        &base,
        false,
        None,
        opts.clone(),
    )
    .await
    .expect_err("SHA-256 mismatch against X-Linked-Etag must reject tampered download");
    assert!(format!("{err:#}").contains("SHA-256 mismatch"), "{err:#}");
    let rev_dir = model_cache_dir_for_revision(repo, Some(sha), Some(&cache_root)).unwrap();
    assert!(!rev_dir.join("model-00001-of-00001.safetensors").exists());
    assert!(!rev_dir
        .join("model-00001-of-00001.safetensors.part")
        .exists());

    corrupt_shard.store(false, std::sync::atomic::Ordering::SeqCst);
    let out = fetch_slice_artifacts_with_p2p_and_base_and_options(
        &format!("{repo}@{sha}"),
        Some(&cache_root),
        LayerRange { start: 0, end: 2 },
        4,
        &base,
        false,
        None,
        opts,
    )
    .await
    .unwrap();
    assert_eq!(out, rev_dir);
    assert!(out.join("model-00001-of-00001.safetensors").is_file());

    server.abort();
    let _ = std::fs::remove_dir_all(cache_root);
}
