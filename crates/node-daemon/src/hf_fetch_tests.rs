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
        gguf_file: None,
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

async fn spawn_tls_mock_server<F>(
    handler: F,
) -> (
    std::net::SocketAddr,
    reqwest::Certificate,
    tokio::task::JoinHandle<()>,
)
where
    F: Fn(&str, &str) -> (u16, Vec<(String, String)>, Vec<u8>) + Send + Sync + 'static,
{
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let cert = rcgen::generate_simple_self_signed(vec![
        "huggingface.co".to_string(),
        "us.aws.cdn.hf.co".to_string(),
    ])
    .unwrap();
    let cert_der = cert.cert.der().to_vec();
    let reqwest_cert = reqwest::Certificate::from_der(&cert_der).unwrap();
    let key_der = rustls::pki_types::PrivateKeyDer::Pkcs8(
        rustls::pki_types::PrivatePkcs8KeyDer::from(cert.key_pair.serialize_der()),
    );
    let mut tls_cfg = rustls::ServerConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .unwrap()
    .with_no_client_auth()
    .with_single_cert(
        vec![rustls::pki_types::CertificateDer::from(cert_der)],
        key_der,
    )
    .unwrap();
    tls_cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
    let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(tls_cfg));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handler = Arc::new(handler);

    let task = tokio::spawn(async move {
        while let Ok((tcp, _)) = listener.accept().await {
            let acceptor = acceptor.clone();
            let handler = handler.clone();
            tokio::spawn(async move {
                let Ok(mut tls) = acceptor.accept(tcp).await else {
                    return;
                };
                let mut buf = Vec::with_capacity(4096);
                let mut tmp = [0u8; 1024];
                while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
                    match tls.read(&mut tmp).await {
                        Ok(0) | Err(_) => return,
                        Ok(n) => buf.extend_from_slice(&tmp[..n]),
                    }
                    if buf.len() > 64 * 1024 {
                        return;
                    }
                }
                let req_text = String::from_utf8_lossy(&buf);
                let mut lines = req_text.lines();
                let req_line = lines.next().unwrap_or("");
                let path = req_line.split_whitespace().nth(1).unwrap_or("/");
                let host = lines
                    .find_map(|line| {
                        let (k, v) = line.split_once(':')?;
                        if k.eq_ignore_ascii_case("host") {
                            Some(v.trim().to_string())
                        } else {
                            None
                        }
                    })
                    .unwrap_or_default();

                let (status, headers, body) = handler(&host, path);
                let reason = match status {
                    200 => "OK",
                    302 => "Found",
                    404 => "Not Found",
                    _ => "Status",
                };
                let mut head = format!(
                    "HTTP/1.1 {status} {reason}\r\nContent-Length: {}\r\nConnection: close\r\n",
                    body.len()
                );
                for (k, v) in headers {
                    head.push_str(&format!("{k}: {v}\r\n"));
                }
                head.push_str("\r\n");
                let _ = tls.write_all(head.as_bytes()).await;
                let _ = tls.write_all(&body).await;
                let _ = tls.shutdown().await;
            });
        }
    });

    (addr, reqwest_cert, task)
}

fn build_test_hf_client(addr: std::net::SocketAddr, cert: reqwest::Certificate) -> reqwest::Client {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .resolve("huggingface.co", addr)
        .resolve("us.aws.cdn.hf.co", addr)
        .add_root_certificate(cert)
        .build()
        .unwrap()
}

#[tokio::test]
async fn hf_xet_redirect_preserves_302_x_linked_etag_over_cdn_200_xet_etag() {
    let shard_bytes = b"simulated-xet-shard-payload-bytes".to_vec();
    let real_sha = compute_plane::sha256_bytes_hex(&shard_bytes);
    let xet_cas_etag =
        "b6cf5fd60123456789abcdef0123456789abcdef0123456789abcdef01234567".to_string();
    assert_ne!(real_sha, xet_cas_etag);

    let (addr, cert, server) = spawn_tls_mock_server({
        let real_sha = real_sha.clone();
        let xet_cas_etag = xet_cas_etag.clone();
        let shard_bytes = shard_bytes.clone();
        move |host, path| {
            if host.starts_with("huggingface.co") && path.ends_with("/model.safetensors") {
                (
                    302,
                    vec![
                        ("x-linked-etag".into(), format!("\"{real_sha}\"")),
                        (
                            "location".into(),
                            format!(
                                "https://us.aws.cdn.hf.co:{}/xet-bridge-us/model.safetensors",
                                host.split(':').nth(1).unwrap_or("443")
                            ),
                        ),
                    ],
                    Vec::new(),
                )
            } else if host.starts_with("us.aws.cdn.hf.co")
                && path == "/xet-bridge-us/model.safetensors"
            {
                (
                    200,
                    vec![("etag".into(), format!("\"{xet_cas_etag}\""))],
                    shard_bytes.clone(),
                )
            } else {
                (404, Vec::new(), Vec::new())
            }
        }
    })
    .await;

    let client = build_test_hf_client(addr, cert);
    let cache = temp_dir("hf-xet-redirect-ok");
    let sec = compute_plane::ModelLoadSecurity {
        allow_symlinks: false,
        require_checksums: true,
        ..Default::default()
    };
    let ok = super::io::download_if_missing_with_options(
        Some(&client),
        &format!("https://huggingface.co:{}", addr.port()),
        "Qwen/Qwen2.5-Test",
        Some("main"),
        "model.safetensors",
        &cache,
        false,
        &sec,
        None,
    )
    .await
    .unwrap();
    assert!(ok);
    assert_eq!(
        std::fs::read(cache.join("model.safetensors")).unwrap(),
        shard_bytes
    );
    let lock_text = std::fs::read_to_string(cache.join(".harmony-sha256.lock")).unwrap();
    assert!(lock_text.contains(&real_sha), "lock: {lock_text}");
    assert!(!lock_text.contains(&xet_cas_etag), "lock: {lock_text}");

    server.abort();
    let _ = std::fs::remove_dir_all(cache);
}

#[tokio::test]
async fn hf_redirect_without_hub_digest_ignores_cdn_200_etag_and_enforces_require_checksums() {
    let shard_bytes = b"cdn-bytes-without-hub-digest".to_vec();
    let fake_cdn_etag =
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_string();

    let (addr, cert, server) = spawn_tls_mock_server({
        let shard_bytes = shard_bytes.clone();
        let fake_cdn_etag = fake_cdn_etag.clone();
        move |host, path| {
            if host.starts_with("huggingface.co") && path.ends_with("/model.safetensors") {
                (
                    302,
                    vec![(
                        "location".into(),
                        format!(
                            "https://us.aws.cdn.hf.co:{}/xet-bridge-us/model.safetensors",
                            host.split(':').nth(1).unwrap_or("443")
                        ),
                    )],
                    Vec::new(),
                )
            } else if host.starts_with("us.aws.cdn.hf.co")
                && path == "/xet-bridge-us/model.safetensors"
            {
                (
                    200,
                    vec![("etag".into(), format!("\"{fake_cdn_etag}\""))],
                    shard_bytes.clone(),
                )
            } else {
                (404, Vec::new(), Vec::new())
            }
        }
    })
    .await;

    let client = build_test_hf_client(addr, cert);
    let cache_strict = temp_dir("hf-redir-strict");
    let sec_strict = compute_plane::ModelLoadSecurity {
        allow_symlinks: false,
        require_checksums: true,
        ..Default::default()
    };
    let err = super::io::download_if_missing_with_options(
        Some(&client),
        &format!("https://huggingface.co:{}", addr.port()),
        "Qwen/Qwen2.5-Test",
        Some("main"),
        "model.safetensors",
        &cache_strict,
        false,
        &sec_strict,
        None,
    )
    .await
    .expect_err("require_checksums must reject redirected download without Hub digest");
    assert!(
        format!("{err:#}").contains("without SHA-256 digest"),
        "unexpected error: {err:#}"
    );

    let cache_opt = temp_dir("hf-redir-opt");
    let sec_opt = compute_plane::ModelLoadSecurity {
        allow_symlinks: false,
        require_checksums: false,
        ..Default::default()
    };
    let ok = super::io::download_if_missing_with_options(
        Some(&client),
        &format!("https://huggingface.co:{}", addr.port()),
        "Qwen/Qwen2.5-Test",
        Some("main"),
        "model.safetensors",
        &cache_opt,
        false,
        &sec_opt,
        None,
    )
    .await
    .unwrap();
    assert!(ok);
    assert!(!cache_opt.join(".harmony-sha256.lock").exists());

    server.abort();
    let _ = std::fs::remove_dir_all(cache_strict);
    let _ = std::fs::remove_dir_all(cache_opt);
}

#[tokio::test]
async fn hf_direct_200_preserves_etag_verification_manifest_conflict_and_hop_cap() {
    let direct_bytes = b"direct-200-payload".to_vec();
    let direct_sha = compute_plane::sha256_bytes_hex(&direct_bytes);
    let other_sha = "1111111111111111111111111111111111111111111111111111111111111111".to_string();

    let (addr, cert, server) = spawn_tls_mock_server({
        let direct_bytes = direct_bytes.clone();
        let direct_sha = direct_sha.clone();
        move |host, path| {
            let port = host.split(':').nth(1).unwrap_or("443");
            if host.starts_with("huggingface.co") && path.ends_with("/config.json") {
                (
                    200,
                    vec![("etag".into(), format!("\"{direct_sha}\""))],
                    direct_bytes.clone(),
                )
            } else if host.starts_with("huggingface.co") && path.ends_with("/model.safetensors") {
                (
                    302,
                    vec![
                        ("x-linked-etag".into(), format!("\"{direct_sha}\"")),
                        (
                            "location".into(),
                            format!("https://us.aws.cdn.hf.co:{port}/cdn/model.safetensors"),
                        ),
                    ],
                    Vec::new(),
                )
            } else if host.starts_with("us.aws.cdn.hf.co") && path == "/cdn/model.safetensors" {
                (200, Vec::new(), direct_bytes.clone())
            } else if path.ends_with("/tokenizer.json") {
                (
                    302,
                    vec![(
                        "location".into(),
                        format!(
                            "https://huggingface.co:{port}/Qwen/Qwen2.5-Test/resolve/main/tokenizer.json"
                        ),
                    )],
                    Vec::new(),
                )
            } else {
                (404, Vec::new(), Vec::new())
            }
        }
    })
    .await;

    let client = build_test_hf_client(addr, cert);
    let cache = temp_dir("hf-direct-and-caps");
    let sec = compute_plane::ModelLoadSecurity {
        allow_symlinks: false,
        require_checksums: true,
        ..Default::default()
    };
    let base = format!("https://huggingface.co:{}", addr.port());

    let ok = super::io::download_if_missing_with_options(
        Some(&client),
        &base,
        "Qwen/Qwen2.5-Test",
        Some("main"),
        "config.json",
        &cache,
        false,
        &sec,
        None,
    )
    .await
    .unwrap();
    assert!(ok);
    let lock_text = std::fs::read_to_string(cache.join(".harmony-sha256.lock")).unwrap();
    assert!(lock_text.contains(&direct_sha));

    let manifest = HashMap::from([("model.safetensors".to_string(), other_sha)]);
    let conflict_err = super::io::download_if_missing_with_options(
        Some(&client),
        &base,
        "Qwen/Qwen2.5-Test",
        Some("main"),
        "model.safetensors",
        &cache,
        false,
        &sec,
        Some(&manifest),
    )
    .await
    .expect_err("conflicting manifest vs Hub x-linked-etag must fail");
    assert!(
        format!("{conflict_err:#}").contains("conflicting SHA-256 digests"),
        "unexpected conflict error: {conflict_err:#}"
    );

    let hop_err = super::io::download_if_missing_with_options(
        Some(&client),
        &base,
        "Qwen/Qwen2.5-Test",
        Some("main"),
        "tokenizer.json",
        &cache,
        false,
        &sec,
        None,
    )
    .await
    .expect_err("redirect loop > 10 hops must fail");
    assert!(
        format!("{hop_err:#}").contains("too many Hugging Face redirects"),
        "unexpected hop error: {hop_err:#}"
    );

    server.abort();
    let _ = std::fs::remove_dir_all(cache);
}

fn sha256_hex(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn has_any_part_files(dir: &Path) -> bool {
    std::fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|name| name.ends_with(".part"))
        })
}

fn minimal_qwen_config_json(num_layers: u16) -> String {
    serde_json::json!({
        "model_type": "qwen2",
        "vocab_size": 32000,
        "hidden_size": 512,
        "intermediate_size": 1536,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_position_embeddings": 4096,
        "attention_bias": true
    })
    .to_string()
}

fn axum_ok_with_etag(body: Vec<u8>, sha256_etag: Option<&str>) -> axum::response::Response {
    let mut builder = axum::http::Response::builder().status(StatusCode::OK);
    if let Some(etag) = sha256_etag {
        builder = builder.header("x-linked-etag", format!("\"{etag}\""));
    }
    builder.body(axum::body::Body::from(body)).unwrap()
}

#[tokio::test]
async fn test_concurrent_tasks_sharing_cache_dir_download_shard_only_once() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let repo = "Qwen/Qwen2.5-LockTest";
    let shard_bytes = b"concurrent-shard-payload-1234567890".to_vec();
    let shard_sha = sha256_hex(&shard_bytes);
    let shard_hits = Arc::new(AtomicUsize::new(0));
    let config = minimal_qwen_config_json(4);

    let app = {
        let shard_hits = Arc::clone(&shard_hits);
        let shard_bytes = shard_bytes.clone();
        let shard_sha = shard_sha.clone();
        let config = config.clone();
        Router::new().route(
            "/{*path}",
            get(move |AxumPath(path): AxumPath<String>| {
                let shard_hits = Arc::clone(&shard_hits);
                let shard_bytes = shard_bytes.clone();
                let shard_sha = shard_sha.clone();
                let config = config.clone();
                async move {
                    if path.ends_with("/config.json") {
                        axum_ok_with_etag(config.into_bytes(), None)
                    } else if path.ends_with("/tokenizer.json") {
                        axum_ok_with_etag(b"{\"model\":{}}".to_vec(), None)
                    } else if path.ends_with("/model.safetensors") {
                        shard_hits.fetch_add(1, Ordering::SeqCst);
                        tokio::time::sleep(std::time::Duration::from_millis(150)).await;
                        axum_ok_with_etag(shard_bytes, Some(&shard_sha))
                    } else {
                        axum::http::Response::builder()
                            .status(StatusCode::NOT_FOUND)
                            .body(axum::body::Body::empty())
                            .unwrap()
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

    let cache = temp_dir("hf-concurrent-tasks");
    let base = format!("http://{addr}");
    let range = LayerRange { start: 0, end: 4 };

    let mut handles = Vec::new();
    for _ in 0..4 {
        let cache_c = cache.clone();
        let base_c = base.clone();
        handles.push(tokio::spawn(async move {
            fetch_slice_artifacts_with_base(repo, Some(&cache_c), range, 4, &base_c, false).await
        }));
    }

    let mut model_dir = None;
    for h in handles {
        let dir = h.await.unwrap().unwrap();
        model_dir = Some(dir);
    }
    let model_dir = model_dir.unwrap();

    assert_eq!(
        shard_hits.load(Ordering::SeqCst),
        1,
        "4 concurrent tasks must download model.safetensors exactly once"
    );
    let lock_text = std::fs::read_to_string(model_dir.join(".harmony-sha256.lock")).unwrap();
    assert!(lock_text.contains(&shard_sha));
    assert!(!has_any_part_files(&model_dir));

    server.abort();
    let _ = std::fs::remove_dir_all(cache);
}

#[tokio::test]
async fn subprocess_concurrent_hf_fetch_worker() {
    if std::env::var_os("HARMONY_TEST_SUBPROC_FETCH").is_none() {
        return;
    }
    let base = std::env::var("HARMONY_TEST_HF_BASE").unwrap();
    let cache = PathBuf::from(std::env::var("HARMONY_TEST_HF_CACHE").unwrap());
    let repo = "Qwen/Qwen2.5-SubprocTest";
    let range = LayerRange { start: 0, end: 4 };
    fetch_slice_artifacts_with_base(repo, Some(&cache), range, 4, &base, false)
        .await
        .expect("subprocess hf_fetch must succeed without os error 2");
}

#[tokio::test]
async fn test_two_subprocesses_concurrent_hf_fetch_zero_rename_collision() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let shard_bytes = b"subproc-shared-shard-payload-987654321".to_vec();
    let shard_sha = sha256_hex(&shard_bytes);
    let shard_hits = Arc::new(AtomicUsize::new(0));
    let config = minimal_qwen_config_json(4);

    let app = {
        let shard_hits = Arc::clone(&shard_hits);
        let shard_bytes = shard_bytes.clone();
        let shard_sha = shard_sha.clone();
        let config = config.clone();
        Router::new().route(
            "/{*path}",
            get(move |AxumPath(path): AxumPath<String>| {
                let shard_hits = Arc::clone(&shard_hits);
                let shard_bytes = shard_bytes.clone();
                let shard_sha = shard_sha.clone();
                let config = config.clone();
                async move {
                    if path.ends_with("/config.json") {
                        axum_ok_with_etag(config.into_bytes(), None)
                    } else if path.ends_with("/tokenizer.json") {
                        axum_ok_with_etag(b"{\"model\":{}}".to_vec(), None)
                    } else if path.ends_with("/model.safetensors") {
                        shard_hits.fetch_add(1, Ordering::SeqCst);
                        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                        axum_ok_with_etag(shard_bytes, Some(&shard_sha))
                    } else {
                        axum::http::Response::builder()
                            .status(StatusCode::NOT_FOUND)
                            .body(axum::body::Body::empty())
                            .unwrap()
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

    let cache = temp_dir("hf-subproc-race");
    std::fs::create_dir_all(&cache).unwrap();
    let base = format!("http://{addr}");
    let exe = std::env::current_exe().unwrap();

    let mut children = Vec::new();
    for _ in 0..2 {
        let child = tokio::process::Command::new(&exe)
            .arg("--exact")
            .arg("hf_fetch::tests::subprocess_concurrent_hf_fetch_worker")
            .arg("--nocapture")
            .env("HARMONY_TEST_SUBPROC_FETCH", "1")
            .env("HARMONY_TEST_HF_BASE", &base)
            .env("HARMONY_TEST_HF_CACHE", &cache)
            .output();
        children.push(child);
    }

    let out1 = children.remove(0).await.unwrap();
    let out2 = children.remove(0).await.unwrap();
    assert!(
        out1.status.success(),
        "child 1 failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out1.stdout),
        String::from_utf8_lossy(&out1.stderr)
    );
    assert!(
        out2.status.success(),
        "child 2 failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out2.stdout),
        String::from_utf8_lossy(&out2.stderr)
    );

    assert_eq!(
        shard_hits.load(Ordering::SeqCst),
        1,
        "2 concurrent subprocesses must download model.safetensors only once"
    );
    let model_dir = cache.join("Qwen-Qwen2.5-SubprocTest");
    assert!(!has_any_part_files(&model_dir));

    server.abort();
    let _ = std::fs::remove_dir_all(cache);
}

#[tokio::test]
async fn test_aborted_download_cleans_up_scoped_part_file() {
    let repo = "Qwen/Qwen2.5-Abort";
    let config = minimal_qwen_config_json(4);
    let wrong_sha = "f".repeat(64);

    let app = {
        let config = config.clone();
        let wrong_sha = wrong_sha.clone();
        Router::new().route(
            "/{*path}",
            get(move |AxumPath(path): AxumPath<String>| {
                let config = config.clone();
                let wrong_sha = wrong_sha.clone();
                async move {
                    if path.ends_with("/config.json") {
                        axum_ok_with_etag(config.into_bytes(), None)
                    } else if path.ends_with("/tokenizer.json") {
                        axum_ok_with_etag(b"{\"model\":{}}".to_vec(), None)
                    } else if path.ends_with("/model.safetensors") {
                        axum_ok_with_etag(b"corrupted-payload".to_vec(), Some(&wrong_sha))
                    } else {
                        axum::http::Response::builder()
                            .status(StatusCode::NOT_FOUND)
                            .body(axum::body::Body::empty())
                            .unwrap()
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

    let cache = temp_dir("hf-abort-part");
    let base = format!("http://{addr}");
    let err = fetch_slice_artifacts_with_base(
        repo,
        Some(&cache),
        LayerRange { start: 0, end: 4 },
        4,
        &base,
        false,
    )
    .await
    .expect_err("SHA-256 mismatch must fail");
    assert!(
        format!("{err:#}").contains("SHA-256 mismatch"),
        "unexpected error: {err:#}"
    );
    let model_dir = cache.join("Qwen-Qwen2.5-Abort");
    assert!(!model_dir.join("model.safetensors").exists());
    assert!(!has_any_part_files(&model_dir));

    server.abort();
    let _ = std::fs::remove_dir_all(cache);
}

#[tokio::test]
async fn test_concurrent_distinct_shards_preserve_all_verified_lock_entries() {
    let repo = "Qwen/Qwen2.5-MultiShard";
    let shard1_bytes = b"shard-one-bytes".to_vec();
    let shard2_bytes = b"shard-two-bytes".to_vec();
    let sha1 = sha256_hex(&shard1_bytes);
    let sha2 = sha256_hex(&shard2_bytes);
    let config = minimal_qwen_config_json(4);
    let index = serde_json::json!({
        "weight_map": {
            "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
            "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.1.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.2.self_attn.q_proj.weight": "model-00002-of-00002.safetensors",
            "model.layers.3.self_attn.q_proj.weight": "model-00002-of-00002.safetensors",
            "model.norm.weight": "model-00002-of-00002.safetensors",
            "lm_head.weight": "model-00002-of-00002.safetensors"
        }
    })
    .to_string();

    let app = {
        let s1 = shard1_bytes.clone();
        let s2 = shard2_bytes.clone();
        let h1 = sha1.clone();
        let h2 = sha2.clone();
        Router::new().route(
            "/{*path}",
            get(move |AxumPath(path): AxumPath<String>| {
                let s1 = s1.clone();
                let s2 = s2.clone();
                let h1 = h1.clone();
                let h2 = h2.clone();
                let config = config.clone();
                let index = index.clone();
                async move {
                    if path.ends_with("/config.json") {
                        axum_ok_with_etag(config.into_bytes(), None)
                    } else if path.ends_with("/tokenizer.json") {
                        axum_ok_with_etag(b"{\"model\":{}}".to_vec(), None)
                    } else if path.ends_with("/model.safetensors.index.json") {
                        axum_ok_with_etag(index.into_bytes(), None)
                    } else if path.ends_with("/model-00001-of-00002.safetensors") {
                        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
                        axum_ok_with_etag(s1, Some(&h1))
                    } else if path.ends_with("/model-00002-of-00002.safetensors") {
                        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
                        axum_ok_with_etag(s2, Some(&h2))
                    } else {
                        axum::http::Response::builder()
                            .status(StatusCode::NOT_FOUND)
                            .body(axum::body::Body::empty())
                            .unwrap()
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

    let cache = temp_dir("hf-distinct-shards");
    let base = format!("http://{addr}");
    let t1 = fetch_slice_artifacts_with_base(
        repo,
        Some(&cache),
        LayerRange { start: 0, end: 2 },
        4,
        &base,
        false,
    );
    let t2 = fetch_slice_artifacts_with_base(
        repo,
        Some(&cache),
        LayerRange { start: 2, end: 4 },
        4,
        &base,
        false,
    );
    let (r1, r2) = tokio::join!(t1, t2);
    let dir1 = r1.unwrap();
    r2.unwrap();

    let lock_text = std::fs::read_to_string(dir1.join(".harmony-sha256.lock")).unwrap();
    assert!(
        lock_text.contains(&sha1) && lock_text.contains(&sha2),
        "both shard digests must be preserved in .harmony-sha256.lock: {lock_text}"
    );
    assert!(!has_any_part_files(&dir1));

    server.abort();
    let _ = std::fs::remove_dir_all(cache);
}

#[tokio::test]
async fn hf_fetch_gguf_file_prepares_metadata_without_config_json() {
    let dir = temp_dir("hf-gguf-src");
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("tiny-q8.gguf");
    let mut cfg = compute_plane::CandleConfig::tiny();
    cfg.n_layers = 2;
    let emb = candle_core::Tensor::zeros(
        (cfg.vocab_size, cfg.hidden_size),
        candle_core::DType::F32,
        &candle_core::Device::Cpu,
    )
    .unwrap();
    let qt =
        candle_core::quantized::QTensor::quantize(&emb, candle_core::quantized::GgmlDType::Q8_0)
            .unwrap();
    let md = [
        (
            "general.architecture",
            candle_core::quantized::gguf_file::Value::String("llama".into()),
        ),
        (
            "llama.block_count",
            candle_core::quantized::gguf_file::Value::U32(2),
        ),
        (
            "llama.embedding_length",
            candle_core::quantized::gguf_file::Value::U32(cfg.hidden_size as u32),
        ),
        (
            "llama.feed_forward_length",
            candle_core::quantized::gguf_file::Value::U32(cfg.intermediate_size as u32),
        ),
        (
            "llama.attention.head_count",
            candle_core::quantized::gguf_file::Value::U32(cfg.n_heads as u32),
        ),
        (
            "llama.attention.head_count_kv",
            candle_core::quantized::gguf_file::Value::U32(cfg.n_kv_heads as u32),
        ),
    ];
    let md_refs: Vec<(&str, &candle_core::quantized::gguf_file::Value)> =
        md.iter().map(|(k, v)| (*k, v)).collect();
    let tensor_refs = vec![("token_embd.weight", &qt)];
    candle_core::quantized::gguf_file::write(
        &mut std::fs::File::create(&gguf_path).unwrap(),
        &md_refs,
        &tensor_refs,
    )
    .unwrap();
    let gguf_bytes = std::fs::read(&gguf_path).unwrap();

    let app = axum::Router::new().route(
        "/org/repo/resolve/main/tiny-q8.gguf",
        axum::routing::get({
            let bytes = gguf_bytes.clone();
            move || {
                let b = bytes.clone();
                async move { b }
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let cache_root = temp_dir("hf-gguf-cache");
    let opts = HfFetchOptions {
        gguf_file: Some("tiny-q8.gguf"),
        ..HfFetchOptions::default()
    };
    let meta = prepare_model_metadata_with_base_and_options(
        "org/repo",
        Some(&cache_root),
        &format!("http://{addr}"),
        opts,
    )
    .await
    .unwrap();
    assert_eq!(meta.total_layers, 2);
    assert_eq!(meta.vocab_size, cfg.vocab_size);
    assert_eq!(meta.gguf_file.as_deref(), Some("tiny-q8.gguf"));
    assert!(!meta.has_index);

    let shards = resolve_needed_shards(
        &meta,
        &compute_plane::ModelLoadSecurity::default(),
        LayerRange { start: 0, end: 2 },
        2,
        false,
    )
    .await
    .unwrap();
    assert_eq!(shards, vec!["tiny-q8.gguf".to_string()]);

    server.abort();
    let _ = std::fs::remove_dir_all(dir);
    let _ = std::fs::remove_dir_all(cache_root);
}
