//! Tests for `WebhookGuard` (`R-07`: SSRF CIDR blocking, redirect rejection,
//! DNS pinning, `--air-gapped`/`--a2a-webhooks` gating, and TTL `jti` replay cache).

use super::*;
use crate::http_api::a2a_types::A2aV1TaskState;
use control_plane::network::jws_identity::NodeEd25519Signer;
use ed25519_dalek::SigningKey;
use serde_json::json;
use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

struct MockDns {
    records: HashMap<String, Vec<IpAddr>>,
    calls: AtomicUsize,
}

impl MockDns {
    fn new(records: Vec<(&str, Vec<IpAddr>)>) -> Self {
        Self {
            records: records
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
            calls: AtomicUsize::new(0),
        }
    }
}

#[async_trait::async_trait]
impl DnsResolver for MockDns {
    async fn resolve_ips(&self, host: &str, _port: u16) -> Result<Vec<IpAddr>, WebhookError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.records
            .get(host)
            .cloned()
            .ok_or_else(|| WebhookError::DnsResolutionFailed(format!("unknown host: {host}")))
    }
}

struct MockClock {
    now_ms: AtomicU64,
}

impl MockClock {
    fn new(initial_ms: u64) -> Self {
        Self {
            now_ms: AtomicU64::new(initial_ms),
        }
    }

    fn advance_ms(&self, delta: u64) {
        self.now_ms.fetch_add(delta, Ordering::SeqCst);
    }
}

impl Clock for MockClock {
    fn now_ms(&self) -> u64 {
        self.now_ms.load(Ordering::SeqCst)
    }
}

fn test_signer() -> NodeEd25519Signer {
    let sk = SigningKey::from_bytes(&[7u8; 32]);
    let peer = "ab".repeat(32);
    NodeEd25519Signer::new(&peer, sk)
}

#[tokio::test]
async fn webhook_guard_blocks_userinfo_non_https_and_localhost() {
    let dns = Arc::new(MockDns::new(vec![(
        "hooks.example.com",
        vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))],
    )]));
    let clock = Arc::new(MockClock::new(1_700_000_000_000));
    let guard = WebhookGuard::new(true, false, dns, clock);

    assert!(matches!(
        guard.validate_url("http://hooks.example.com/cb").await,
        Err(WebhookError::InsecureScheme(_))
    ));
    assert!(matches!(
        guard.validate_url("ftp://hooks.example.com/cb").await,
        Err(WebhookError::InsecureScheme(_))
    ));
    assert!(matches!(
        guard
            .validate_url("https://user:pass@hooks.example.com/cb")
            .await,
        Err(WebhookError::UserinfoNotAllowed)
    ));
    assert!(matches!(
        guard
            .validate_url("https://user@hooks.example.com/cb")
            .await,
        Err(WebhookError::UserinfoNotAllowed)
    ));
    assert!(matches!(
        guard.validate_url("https://localhost/cb").await,
        Err(WebhookError::BlockedHost(_))
    ));
    assert!(matches!(
        guard.validate_url("https://sub.localhost./cb").await,
        Err(WebhookError::BlockedHost(_))
    ));
}

#[tokio::test]
async fn webhook_guard_blocks_all_ssrf_ipv4_and_ipv6_cidrs_literal_and_dns() {
    let blocked_ips: Vec<IpAddr> = vec![
        "10.0.0.1".parse().unwrap(),
        "172.16.5.1".parse().unwrap(),
        "192.168.1.1".parse().unwrap(),
        "127.0.0.1".parse().unwrap(),
        "169.254.169.254".parse().unwrap(),
        "0.0.0.0".parse().unwrap(),
        "100.64.0.1".parse().unwrap(),
        "192.0.0.1".parse().unwrap(),
        "224.0.0.1".parse().unwrap(),
        "240.0.0.1".parse().unwrap(),
        "255.255.255.255".parse().unwrap(),
        "::1".parse().unwrap(),
        "::".parse().unwrap(),
        "fc00::1".parse().unwrap(),
        "fd12::1".parse().unwrap(),
        "fe80::1".parse().unwrap(),
        "ff02::1".parse().unwrap(),
        "64:ff9b::1".parse().unwrap(),
        "::ffff:127.0.0.1".parse().unwrap(),
        "::ffff:8.8.8.8".parse().unwrap(),
    ];

    for (idx, ip) in blocked_ips.iter().enumerate() {
        let host = format!("evil-{idx}.example.com");
        let dns = Arc::new(MockDns::new(vec![(&host, vec![*ip])]));
        let clock = Arc::new(MockClock::new(1_700_000_000_000));
        let guard = WebhookGuard::new(true, false, dns, clock);

        let url = format!("https://{host}/webhook");
        let res = guard.validate_url(&url).await;
        assert!(
            matches!(res, Err(WebhookError::BlockedIp(_))),
            "expected BlockedIp for DNS {host} -> {ip}, got {res:?}"
        );

        let literal_url = match ip {
            IpAddr::V4(v4) => format!("https://{v4}/webhook"),
            IpAddr::V6(v6) => format!("https://[{v6}]/webhook"),
        };
        let lit_res = guard.validate_url(&literal_url).await;
        assert!(
            matches!(lit_res, Err(WebhookError::BlockedIp(_))),
            "expected BlockedIp for literal {literal_url}, got {lit_res:?}"
        );
    }

    let dns = Arc::new(MockDns::new(vec![(
        "rebind.example.com",
        vec![
            IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)),
            IpAddr::V4(Ipv4Addr::new(10, 0, 0, 2)),
        ],
    )]));
    let clock = Arc::new(MockClock::new(1_700_000_000_000));
    let guard = WebhookGuard::new(true, false, dns, clock);
    assert!(matches!(
        guard.validate_url("https://rebind.example.com/hook").await,
        Err(WebhookError::BlockedIp(_))
    ));

    let dns_ok = Arc::new(MockDns::new(vec![(
        "hooks.example.com",
        vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))],
    )]));
    let guard_ok = WebhookGuard::new(
        true,
        false,
        dns_ok,
        Arc::new(MockClock::new(1_700_000_000_000)),
    );
    let validated = guard_ok
        .validate_url("https://hooks.example.com:8443/hook")
        .await
        .expect("public webhook URL must pass");
    assert_eq!(validated.host, "hooks.example.com");
    assert_eq!(validated.port, 8443);
    assert_eq!(
        validated.addrs,
        vec![std::net::SocketAddr::new(
            IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)),
            8443
        )]
    );
}

#[tokio::test]
async fn webhook_guard_rejects_redirects_without_following_location() {
    for code in [301u16, 302, 307, 308] {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let imds_hits = Arc::new(AtomicUsize::new(0));
        let imds_hits_clone = imds_hits.clone();

        let server = tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 1024];
                let _ = sock.read(&mut buf).await;
                let resp = format!(
                    "HTTP/1.1 {code} Redirect\r\nLocation: http://169.254.169.254/latest/meta-data/\r\nContent-Length: 0\r\n\r\n"
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                imds_hits_clone.fetch_add(1, Ordering::SeqCst);
            }
        });

        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap();
        let res = send_webhook_request(
            &client,
            &format!("http://{addr}/hook"),
            "dummy-jwt",
            &json!({"taskId": "t1"}),
        )
        .await;
        assert!(
            matches!(res, Err(WebhookError::RedirectBlocked(c)) if c == code),
            "expected RedirectBlocked({code}), got {res:?}"
        );
        let _ = server.await;
        assert_eq!(imds_hits.load(Ordering::SeqCst), 1);
    }
}

#[test]
fn outbound_jwt_mints_unique_uuidv4_jti_and_replay_cache_enforces_ttl_and_cap() {
    let clock = Arc::new(MockClock::new(1_700_000_000_000));
    let signer = test_signer();

    let (jwt1, jti1) = mint_webhook_jwt(&signer, "task-1", clock.now_ms(), 300).expect("mint jwt1");
    let (jwt2, jti2) = mint_webhook_jwt(&signer, "task-1", clock.now_ms(), 300).expect("mint jwt2");
    assert_ne!(jti1, jti2);
    assert_ne!(jwt1, jwt2);
    assert_eq!(jti1.len(), 36);
    assert_eq!(jwt1.split('.').count(), 3);

    let cache = JtiReplayCache::new(2, 5_000, clock.clone());
    cache.check_and_insert(&jti1).expect("first jti1 ok");
    assert!(matches!(
        cache.check_and_insert(&jti1),
        Err(WebhookError::ReplayDetected(_))
    ));

    cache.check_and_insert(&jti2).expect("jti2 ok");
    cache.check_and_insert("jti-3").expect("jti3 ok");
    assert_eq!(cache.len(), 2);

    clock.advance_ms(5_001);
    cache
        .check_and_insert(&jti2)
        .expect("jti2 accepted after TTL");
}

#[tokio::test]
async fn webhook_guard_disabled_when_flag_false_or_air_gapped() {
    let dns = Arc::new(MockDns::new(vec![(
        "hooks.example.com",
        vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))],
    )]));
    let clock = Arc::new(MockClock::new(1_700_000_000_000));
    let signer = test_signer();

    let disabled_guard = WebhookGuard::new(false, false, dns.clone(), clock.clone());
    assert!(matches!(
        disabled_guard
            .validate_url("https://hooks.example.com/cb")
            .await,
        Err(WebhookError::Disabled)
    ));
    assert!(matches!(
        disabled_guard
            .deliver_task_update(
                &signer,
                "https://hooks.example.com/cb",
                "task-1",
                A2aV1TaskState::Completed,
                None,
            )
            .await,
        Err(WebhookError::Disabled)
    ));

    let air_gapped_guard = WebhookGuard::new(true, true, dns.clone(), clock);
    assert!(matches!(
        air_gapped_guard
            .validate_url("https://hooks.example.com/cb")
            .await,
        Err(WebhookError::Disabled)
    ));
    assert_eq!(dns.calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn webhook_guard_inbound_jti_pinned_client_and_edge_errors() {
    let dns = Arc::new(MockDns::new(vec![
        (
            "hooks.example.com",
            vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))],
        ),
        ("empty.example.com", vec![]),
    ]));
    let clock = Arc::new(MockClock::new(1_700_000_000_000));
    let guard = WebhookGuard::new(true, false, dns, clock);

    assert!(guard.is_enabled());
    assert!(matches!(
        guard.validate_inbound_jti("   "),
        Err(WebhookError::InvalidJti(_))
    ));
    guard.validate_inbound_jti("inbound-jti-1").unwrap();
    assert!(matches!(
        guard.validate_inbound_jti("inbound-jti-1"),
        Err(WebhookError::ReplayDetected(_))
    ));

    assert!(matches!(
        guard.validate_url("not a url").await,
        Err(WebhookError::InvalidUrl(_))
    ));
    assert!(matches!(
        guard.validate_url("https://empty.example.com/cb").await,
        Err(WebhookError::EmptyDnsResult(_))
    ));

    let target = guard
        .validate_url("https://hooks.example.com/cb")
        .await
        .unwrap();
    let _client = guard.build_pinned_client(&target).unwrap();

    let sys_clock = SystemClock;
    assert!(sys_clock.now_ms() > 1_000_000_000_000);

    let real_dns = TokioDnsResolver;
    let localhost_ips = real_dns.resolve_ips("localhost", 443).await.unwrap();
    assert!(!localhost_ips.is_empty());
    assert!(localhost_ips.into_iter().all(is_blocked_ip));
    assert!(matches!(
        real_dns.resolve_ips("nonexistent.invalid.", 443).await,
        Err(WebhookError::DnsResolutionFailed(_))
    ));
}

#[tokio::test]
async fn webhook_guard_deliver_to_target_and_jti_partial_sweep() {
    let clock = Arc::new(MockClock::new(1_700_000_000_000));
    let cache = JtiReplayCache::new(4, 10_000, clock.clone());
    cache.check_and_insert("jti-a").unwrap();
    clock.advance_ms(6_000);
    cache.check_and_insert("jti-b").unwrap();
    clock.advance_ms(5_000);
    cache.check_and_insert("jti-a").unwrap();
    assert!(matches!(
        cache.check_and_insert("jti-b"),
        Err(WebhookError::ReplayDetected(_))
    ));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let captured = Arc::new(std::sync::Mutex::new(String::new()));
    let captured_clone = captured.clone();

    let server = tokio::spawn(async move {
        if let Ok((mut sock, _)) = listener.accept().await {
            let mut buf = [0u8; 2048];
            let n = sock.read(&mut buf).await.unwrap_or(0);
            *captured_clone.lock().unwrap() = String::from_utf8_lossy(&buf[..n]).to_string();
            let _ = sock
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
                .await;
        }
        if let Ok((mut sock, _)) = listener.accept().await {
            let mut buf = [0u8; 1024];
            let _ = sock.read(&mut buf).await;
            let _ = sock
                .write_all(b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\n")
                .await;
        }
    });

    let dns = Arc::new(MockDns::new(vec![]));
    let guard = WebhookGuard::new(true, false, dns, clock);
    let signer = test_signer();
    let target = ValidatedWebhookTarget {
        url: format!("http://{addr}/hook"),
        host: addr.ip().to_string(),
        port: addr.port(),
        addrs: vec![addr],
    };

    let jti = guard
        .deliver_to_target(
            &signer,
            &target,
            "task-99",
            A2aV1TaskState::Completed,
            Some("secret-tok"),
        )
        .await
        .expect("200 OK delivery");
    assert_eq!(jti.len(), 36);
    assert!(matches!(
        guard.validate_inbound_jti(&jti),
        Err(WebhookError::ReplayDetected(_))
    ));

    let req_raw = captured.lock().unwrap().clone();
    assert!(
        req_raw.contains("authorization: Bearer ") || req_raw.contains("Authorization: Bearer ")
    );
    assert!(req_raw.contains("task-99"));
    assert!(req_raw.contains("secret-tok"));

    let err_500 = guard
        .deliver_to_target(&signer, &target, "task-100", A2aV1TaskState::Failed, None)
        .await;
    assert!(matches!(err_500, Err(WebhookError::DeliveryFailed(_))));
    let _ = server.await;

    // Closed port triggers network DeliveryFailed on send_webhook_request.
    let closed_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let closed_addr = closed_listener.local_addr().unwrap();
    drop(closed_listener);
    let closed_target = ValidatedWebhookTarget {
        url: format!("http://{closed_addr}/hook"),
        host: closed_addr.ip().to_string(),
        port: closed_addr.port(),
        addrs: vec![closed_addr],
    };
    let err_conn = guard
        .deliver_to_target(
            &signer,
            &closed_target,
            "task-101",
            A2aV1TaskState::Failed,
            None,
        )
        .await;
    assert!(matches!(err_conn, Err(WebhookError::DeliveryFailed(_))));
}
