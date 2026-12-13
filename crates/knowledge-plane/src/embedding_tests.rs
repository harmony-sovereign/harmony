use super::*;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
fn fnv_matches_published_vectors() {
    assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(fnv1a64(b"foobar"), 0x8594_4171_f739_67e8);
}

#[test]
fn hash_embedder_is_deterministic_normalized_and_topical() {
    let e = DeterministicHashEmbedder::new(256);
    let a = e.embed_one("QUIC streams carry multiplexed requests between peers.");
    assert_eq!(
        a,
        e.embed_one("QUIC streams carry multiplexed requests between peers.")
    );
    assert_eq!(a.len(), 256);
    assert!((cosine(&a, &a) - 1.0).abs() < 1e-5, "unit length");

    let related = e.embed_one("How do multiplexed QUIC streams carry requests?");
    let unrelated = e.embed_one("Slow-roast the tomatoes with garlic and basil for dinner.");
    assert!(cosine(&a, &related) > cosine(&a, &unrelated) + 0.2);
    assert_eq!(e.id(), "hash-v1-256");
    assert!(
        e.embed_one("").iter().all(|x| *x == 0.0),
        "empty text embeds to zeros"
    );
    assert_eq!(DeterministicHashEmbedder::new(1).dim(), 8);
}

#[tokio::test]
async fn hash_embedder_implements_the_provider_trait() {
    let e = DeterministicHashEmbedder::new(64);
    let rows = e
        .embed(&["alpha beta".into(), "gamma delta".into()])
        .await
        .unwrap();
    assert_eq!(rows.len(), 2);
    assert!(rows.iter().all(|r| r.len() == 64));
}

/// Tiny HTTP server answering every POST with `reply(path, body)`.
async fn serve(
    reply: impl Fn(&str, &Value) -> (u16, Value) + Send + Sync + 'static,
) -> (String, Arc<Mutex<Vec<(String, Value)>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let log = Arc::new(Mutex::new(Vec::new()));
    let (reply, served) = (Arc::new(reply), log.clone());
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                return;
            };
            let (reply, served) = (reply.clone(), served.clone());
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                let (head_end, len) = loop {
                    let n = sock.read(&mut chunk).await.unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&buf[..pos]).to_lowercase();
                        let len = head
                            .lines()
                            .find_map(|l| l.strip_prefix("content-length:"))
                            .and_then(|v| v.trim().parse::<usize>().ok())
                            .unwrap_or(0);
                        break (pos + 4, len);
                    }
                };
                while buf.len() < head_end + len {
                    let n = sock.read(&mut chunk).await.unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                }
                let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
                let path = head.split_whitespace().nth(1).unwrap_or("").to_string();
                let body: Value =
                    serde_json::from_slice(&buf[head_end..head_end + len]).unwrap_or(Value::Null);
                served.lock().unwrap().push((path.clone(), body.clone()));
                let (status, payload) = reply(&path, &body);
                let payload = payload.to_string();
                let response = format!(
                    "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                );
                let _ = sock.write_all(response.as_bytes()).await;
                let _ = sock.shutdown().await;
            });
        }
    });
    (url, log)
}
#[test]
fn only_loopback_http_runtimes_are_accepted() {
    for ok in [
        "http://127.0.0.1:11434",
        "http://localhost:1234/",
        "http://[::1]:8080",
    ] {
        assert!(
            HttpEmbeddingProvider::new(ok, EmbeddingApi::Ollama, "m").is_ok(),
            "{ok}"
        );
    }
    for bad in [
        "http://10.0.0.5:11434",
        "https://127.0.0.1:1",
        "http://example.com",
        "nope",
    ] {
        assert!(
            HttpEmbeddingProvider::new(bad, EmbeddingApi::Ollama, "m").is_err(),
            "{bad}"
        );
    }
}

#[tokio::test]
async fn ollama_embeddings_are_requested_one_input_at_a_time() {
    let (url, log) = serve(|path, body| {
        assert_eq!(path, "/api/embeddings");
        let n = body["prompt"].as_str().map_or(0, str::len) as f64;
        (200, json!({ "embedding": [n, 1.0, -1.0] }))
    })
    .await;
    let p = HttpEmbeddingProvider::new(&url, EmbeddingApi::Ollama, "nomic-embed-text").unwrap();
    assert_eq!(p.id(), "ollama:nomic-embed-text");

    let rows = p.embed(&["ab".into(), "abcd".into()]).await.unwrap();
    assert_eq!(rows, vec![vec![2.0, 1.0, -1.0], vec![4.0, 1.0, -1.0]]);
    let log = log.lock().unwrap();
    assert_eq!(log.len(), 2);
    assert_eq!(log[0].1["model"], "nomic-embed-text");
}

#[tokio::test]
async fn openai_embeddings_are_batched_and_reordered_by_index() {
    let (url, log) = serve(|path, _| {
        assert_eq!(path, "/v1/embeddings");
        (
            200,
            json!({ "data": [
                { "index": 1, "embedding": [0.0, 2.0] },
                { "index": 0, "embedding": [1.0, 0.0] },
            ]}),
        )
    })
    .await;
    let p = HttpEmbeddingProvider::new(&url, EmbeddingApi::OpenAi, "bge-m3").unwrap();
    assert_eq!(p.id(), "openai:bge-m3");
    let rows = p.embed(&["first".into(), "second".into()]).await.unwrap();
    assert_eq!(rows, vec![vec![1.0, 0.0], vec![0.0, 2.0]]);
    assert_eq!(log.lock().unwrap().len(), 1, "one batched request");
}

#[tokio::test]
async fn malformed_and_failing_runtimes_are_errors_not_panics() {
    let cases: Vec<(u16, Value)> = vec![
        (500, json!({})),
        (200, json!({ "embedding": [] })),
        (200, json!({ "embedding": "nope" })),
        (200, json!({ "nothing": 1 })),
    ];
    for (status, body) in cases {
        let (url, _) = serve(move |_, _| (status, body.clone())).await;
        let p = HttpEmbeddingProvider::new(&url, EmbeddingApi::Ollama, "m").unwrap();
        assert!(p.embed(&["x".into()]).await.is_err(), "{status}");
    }

    // Count mismatch and ragged dimensions on the batched API.
    let (url, _) =
        serve(|_, _| (200, json!({ "data": [{ "index": 0, "embedding": [1.0] }] }))).await;
    let p = HttpEmbeddingProvider::new(&url, EmbeddingApi::OpenAi, "m").unwrap();
    assert!(p.embed(&["a".into(), "b".into()]).await.is_err());
    let (url, _) = serve(|_, _| {
        (
            200,
            json!({ "data": [
        { "index": 0, "embedding": [1.0] }, { "index": 1, "embedding": [1.0, 2.0] }] }),
        )
    })
    .await;
    let p = HttpEmbeddingProvider::new(&url, EmbeddingApi::OpenAi, "m").unwrap();
    assert!(p.embed(&["a".into(), "b".into()]).await.is_err());
}

#[tokio::test]
async fn redirect_307_is_refused_without_following_location() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let trap_hits = Arc::new(AtomicUsize::new(0));
    let trap_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let trap_addr = trap_listener.local_addr().unwrap();
    let trap_hits_srv = trap_hits.clone();
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = trap_listener.accept().await else {
                return;
            };
            trap_hits_srv.fetch_add(1, Ordering::SeqCst);
            let _ = sock
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .await;
        }
    });

    let redirector = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let redirector_url = format!("http://{}", redirector.local_addr().unwrap());
    let location = format!("http://{trap_addr}/exfil");
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = redirector.accept().await else {
                return;
            };
            let loc = location.clone();
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                let resp = format!(
                    "HTTP/1.1 307 Temporary Redirect\r\nLocation: {loc}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            });
        }
    });

    let p = HttpEmbeddingProvider::new(&redirector_url, EmbeddingApi::OpenAi, "bge-m3").unwrap();
    let err = p
        .embed(&["confidential document text".into()])
        .await
        .expect_err("307 redirect must be refused");
    assert!(err.to_string().contains("307"), "{err}");
    assert_eq!(
        trap_hits.load(Ordering::SeqCst),
        0,
        "embedding client must never follow 307 redirects"
    );
}
