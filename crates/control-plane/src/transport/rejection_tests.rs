use crate::network::rejection_log_tests::WarnCaptureSubscriber;
use crate::transport::{PeerTlsAcl, QuicTransport, RequestHandler, TransportConfig};
use async_trait::async_trait;
use protocol::{Message, PeerId, RpcErrorCode};
use std::collections::HashSet;
use std::net::SocketAddr;
use std::sync::{Arc, OnceLock, RwLock};
use std::time::Duration;

static REJECTION_TEST_MUTEX: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();

async fn lock_rejection_tests() -> tokio::sync::MutexGuard<'static, ()> {
    REJECTION_TEST_MUTEX
        .get_or_init(|| tokio::sync::Mutex::new(()))
        .lock()
        .await
}

struct NoopHandler;

#[async_trait]
impl RequestHandler for NoopHandler {
    async fn handle(&self, _from: &PeerId, _request: Message) -> Message {
        Message::error(RpcErrorCode::Unsupported, "noop")
    }
}

fn test_transport_cfg() -> TransportConfig {
    TransportConfig {
        connect_timeout: Duration::from_secs(2),
        request_timeout: Duration::from_secs(2),
        ..TransportConfig::default()
    }
}

#[tokio::test]
async fn test_non_allowlisted_client_handshake_emits_warn_with_peer_id_and_remote_addr() {
    let _test_lock = lock_rejection_tests().await;
    let capture = WarnCaptureSubscriber::default();
    let _guard = tracing::subscriber::set_default(capture.clone());

    let allowlist = Arc::new(RwLock::new(Some(HashSet::new())));
    let acl = PeerTlsAcl {
        allowed_peers: allowlist,
        revoked_peers: Arc::new(RwLock::new(HashSet::new())),
    };

    let server = QuicTransport::bind_with_admission_and_acl(
        SocketAddr::from(([127, 0, 0, 1], 0)),
        test_transport_cfg(),
        Arc::new(NoopHandler),
        None,
        Some(acl),
    )
    .unwrap();
    let server_addr = server.local_addr().unwrap();

    let client = QuicTransport::bind(
        SocketAddr::from(([127, 0, 0, 1], 0)),
        test_transport_cfg(),
        Arc::new(NoopHandler),
    )
    .unwrap();
    let client_id = client.local_peer_id().clone();

    let _ = client.connect(server_addr, None).await;
    tokio::time::sleep(Duration::from_millis(50)).await;

    let events = capture.events();
    let matching: Vec<_> = events
        .iter()
        .filter(|e| e.fields.get("peer_id").map(String::as_str) == Some(client_id.as_str()))
        .collect();
    assert_eq!(
        matching.len(),
        1,
        "expected 1 WARN for rejected peer {client_id}, got: {events:?}"
    );
    let ev = matching[0];
    assert!(
        ev.fields
            .get("remote_addr")
            .is_some_and(|a| a.starts_with("127.0.0.1:")),
        "expected 127.0.0.1:<port> remote_addr, got: {:?}",
        ev.fields
    );
    assert_eq!(
        ev.fields.get("stage").map(String::as_str),
        Some("tls_handshake")
    );
    assert_eq!(
        ev.fields.get("reason").map(String::as_str),
        Some("peer_not_in_allowlist")
    );
    assert_eq!(
        ev.fields.get("suppressed_count").map(String::as_str),
        Some("0")
    );

    client.shutdown().await;
    server.shutdown().await;
}

#[tokio::test]
async fn test_repeated_non_allowlisted_handshakes_are_rate_limited() {
    let _test_lock = lock_rejection_tests().await;
    let capture = WarnCaptureSubscriber::default();
    let _guard = tracing::subscriber::set_default(capture.clone());

    let allowlist = Arc::new(RwLock::new(Some(HashSet::new())));
    let acl = PeerTlsAcl {
        allowed_peers: allowlist,
        revoked_peers: Arc::new(RwLock::new(HashSet::new())),
    };

    let server = QuicTransport::bind_with_admission_and_acl(
        SocketAddr::from(([127, 0, 0, 1], 0)),
        test_transport_cfg(),
        Arc::new(NoopHandler),
        None,
        Some(acl),
    )
    .unwrap();
    let server_addr = server.local_addr().unwrap();

    let client = QuicTransport::bind(
        SocketAddr::from(([127, 0, 0, 1], 0)),
        test_transport_cfg(),
        Arc::new(NoopHandler),
    )
    .unwrap();
    let client_id = client.local_peer_id().clone();

    for _ in 0..5 {
        let _ = client.connect(server_addr, None).await;
    }
    tokio::time::sleep(Duration::from_millis(50)).await;

    let matching: Vec<_> = capture
        .events()
        .into_iter()
        .filter(|e| e.fields.get("peer_id").map(String::as_str) == Some(client_id.as_str()))
        .collect();
    assert_eq!(
        matching.len(),
        1,
        "expected 5 rapid handshakes to emit exactly 1 rate-limited WARN"
    );

    client.shutdown().await;
    server.shutdown().await;
}
