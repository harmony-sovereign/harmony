use super::admission::parse_allowed_peers_text;
use super::lan_dns::prune_dns_connected;
use super::*;
use hickory_resolver::config::{ResolverConfig, ResolverOpts};
use hickory_resolver::net::runtime::TokioRuntimeProvider;
use hickory_resolver::TokioResolver;
use protocol::{LayerRange, PeerDirectorySync, RpcErrorCode, SessionId, WorkReceipt};
use std::net::IpAddr;

struct Unsupported;

#[async_trait]
impl RequestHandler for Unsupported {
    async fn handle(&self, _from: &PeerId, _request: Message) -> Message {
        Message::error(RpcErrorCode::Unsupported, "no data plane in this test")
    }
}

pub(super) fn fast_cfg() -> NetworkConfig {
    NetworkConfig {
        listen_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
        ping_interval: Duration::from_millis(5_000),
        heartbeat_interval: Duration::from_millis(50),
        stale_after: Duration::from_millis(400),
        ..NetworkConfig::default()
    }
}

fn free_udp_port() -> u16 {
    let socket = std::net::UdpSocket::bind("127.0.0.1:0").expect("bind udp port");
    socket.local_addr().expect("udp addr").port()
}

pub(super) async fn start_with(cfg: NetworkConfig) -> Arc<ControlPlaneNetwork> {
    ControlPlaneNetwork::start(cfg, Arc::new(Unsupported))
        .await
        .unwrap()
}

async fn start() -> Arc<ControlPlaneNetwork> {
    start_with(fast_cfg()).await
}

pub(super) fn capability(id: &str, range: LayerRange) -> PeerCapability {
    PeerCapability {
        peer_id: id.to_string(),
        available_ram_mb: 4096,
        available_vram_mb: 0,
        compute_score: 1.0,
        rtt_bucket_ms: 0,
        layer_range: range,
        quantization_capable: true,
        uptime_pct: 100.0,
        execution_mode: ExecutionMode::TensorSlice,
        listen_addr: String::new(),
        vocab_fingerprint: 0,
        answers_subqueries: false,
        token_input: false,
        total_layers: Some(32),
        advertised_models: Vec::new(),
        specialization: protocol::ComputeSpecialization::default(),
        advertised_adapters: Vec::new(),
        activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
        build_sha: None,
        compiled_backends: Vec::new(),
    }
}

fn whole_model(id: &str) -> PeerCapability {
    let mut c = capability(id, LayerRange { start: 0, end: 32 });
    c.execution_mode = ExecutionMode::WholeModelToken;
    c
}

pub(super) fn seed_addr(net: &ControlPlaneNetwork) -> String {
    net.local_addr().unwrap().to_string()
}

async fn wait_until(what: &str, mut cond: impl FnMut() -> bool) {
    for _ in 0..100 {
        if cond() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("timed out waiting for: {what}");
}

/// Join `net` to `seed` and register `range` as a tensor stage.
async fn join(net: &Arc<ControlPlaneNetwork>, seed: &Arc<ControlPlaneNetwork>, range: LayerRange) {
    net.connect_bootstrap(&seed_addr(seed)).await.unwrap();
    net.set_local_capability(capability(net.local_peer_id(), range));
    if range.start != range.end {
        net.enable_local_hosting().unwrap();
    }
    net.register_with_bootstrap().await.unwrap();
}

#[test]
fn parses_pinned_and_plain_addresses() {
    assert_eq!(
        parse_peer_addr("abc@127.0.0.1:7777").unwrap(),
        (Some("abc".to_string()), "127.0.0.1:7777".to_string())
    );
    assert_eq!(
        parse_peer_addr("host:1").unwrap(),
        (None, "host:1".to_string())
    );
    assert!(parse_peer_addr("@host:1").is_err());
    assert!(parse_peer_addr("").is_err());
}

#[test]
fn listen_addresses_are_normalized_and_validated() {
    let seen: SocketAddr = "10.1.2.3:55555".parse().unwrap();
    assert_eq!(
        normalize_listen_addr("0.0.0.0:7777", Some(seen)),
        "10.1.2.3:7777"
    );
    assert_eq!(
        normalize_listen_addr("192.168.0.9:7777", Some(seen)),
        "192.168.0.9:7777"
    );
    assert_eq!(normalize_listen_addr("", Some(seen)), "10.1.2.3:55555");
    assert_eq!(normalize_listen_addr("0.0.0.0:7777", None), "0.0.0.0:7777");

    assert!(dialable_addr("127.0.0.1:7777").is_some());
    for bad in [
        "0.0.0.0:7777",
        "127.0.0.1:0",
        "224.0.0.1:5",
        "not-an-addr",
        "host:80",
        "",
    ] {
        assert!(dialable_addr(bad).is_none(), "{bad}");
    }
}

#[tokio::test]
async fn worker_claims_registers_and_is_routable() {
    let boot = start().await;
    let mut worker = start().await;

    worker.bootstrap(vec![seed_addr(&boot)]).await.unwrap();
    let boot_id = worker.bootstrap_peers()[0].clone();
    assert_eq!(&boot_id, boot.local_peer_id());

    let claim = worker
        .claim_layers(&boot_id, 8192, 0, ExecutionMode::TensorSlice)
        .await
        .unwrap();
    let range = claim.range.unwrap();
    assert_eq!((range.start, range.end, claim.total_layers), (0, 8, 32));

    // Reserved but not yet registered: not routable.
    assert!(boot.registry().registered().is_empty());

    worker
        .publish_capability(capability(worker.local_peer_id(), range))
        .await
        .unwrap();
    let found = boot.find_peers_by_layer(0, 8).await.unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(&found[0].peer_id, worker.local_peer_id());
    assert_eq!(
        found[0].listen_addr,
        seed_addr(&worker),
        "address is advertised"
    );

    worker.shutdown().await;
    boot.shutdown().await;
}

#[tokio::test]
async fn registration_with_spoofed_peer_id_is_rejected() {
    let boot = start().await;
    let worker = start().await;
    worker.connect_bootstrap(&seed_addr(&boot)).await.unwrap();
    worker.set_local_capability(capability("someone-else", LayerRange { start: 0, end: 8 }));
    assert!(worker.register_with_bootstrap().await.is_err());
    assert!(boot.registry().registered().is_empty());
    worker.shutdown().await;
    boot.shutdown().await;
}
#[tokio::test]
async fn rtt_is_measured_and_fed_into_registry() {
    let boot = start().await;
    let worker = start().await;
    join(&worker, &boot, LayerRange { start: 0, end: 8 }).await;

    // Registration itself triggers a probe over the worker's inbound
    // connection, well before the first periodic ping tick (5 s here).
    tokio::time::sleep(Duration::from_millis(30)).await;
    let (latest, ewma) = boot.peer_rtt(worker.local_peer_id()).expect("rtt sampled");
    assert!(latest < Duration::from_millis(100) && ewma < Duration::from_millis(100));
    assert!(boot.registry().registered()[0].rtt_bucket_ms >= 1);

    worker.shutdown().await;
    boot.shutdown().await;
}

#[tokio::test]
async fn heartbeats_keep_peer_alive_and_silence_evicts_it() {
    let boot = start().await;
    let worker = start().await;
    join(&worker, &boot, LayerRange { start: 0, end: 8 }).await;

    // Well past `stale_after`, still registered thanks to heartbeats.
    tokio::time::sleep(Duration::from_millis(900)).await;
    assert!(boot.registry().contains(worker.local_peer_id()));

    worker.shutdown().await;
    tokio::time::sleep(Duration::from_millis(1200)).await;
    assert!(
        !boot.registry().contains(worker.local_peer_id()),
        "dead worker must be evicted"
    );
    boot.shutdown().await;
}

#[tokio::test]
async fn unreachable_bootstrap_reports_error() {
    let node = start().await;
    let dead = {
        let s = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        s.local_addr().unwrap().to_string()
    };
    assert!(node.connect_bootstrap(&dead).await.is_err());
    assert!(node.bootstrap_peers().is_empty());
    node.shutdown().await;
}

#[tokio::test]
async fn locally_hosted_layers_count_toward_claims_and_stay_fresh() {
    let boot = start().await;
    boot.set_local_capability(capability(
        boot.local_peer_id(),
        LayerRange { start: 0, end: 8 },
    ));
    boot.enable_local_hosting().unwrap();

    // A joining worker is steered to the next uncovered slice.
    let worker = start().await;
    worker.connect_bootstrap(&seed_addr(&boot)).await.unwrap();
    let id = worker.bootstrap_peers()[0].clone();
    let range = worker
        .claim_layers(&id, 8192, 0, ExecutionMode::TensorSlice)
        .await
        .unwrap()
        .range
        .unwrap();
    assert_eq!((range.start, range.end), (8, 16));

    // Well past `stale_after` with no remote heartbeats, the local entry survives.
    tokio::time::sleep(Duration::from_millis(900)).await;
    assert_eq!(boot.registry().registered().len(), 1);

    worker.shutdown().await;
    boot.shutdown().await;
}

#[tokio::test]
async fn route_follows_registered_pipeline() {
    let boot = start().await;
    let mut workers = Vec::new();
    for _ in 0..4 {
        let w = start().await;
        w.connect_bootstrap(&seed_addr(&boot)).await.unwrap();
        let id = w.bootstrap_peers()[0].clone();
        let range = w
            .claim_layers(&id, 8192, 0, ExecutionMode::TensorSlice)
            .await
            .unwrap()
            .range
            .unwrap();
        w.set_local_capability(capability(w.local_peer_id(), range));
        w.register_with_bootstrap().await.unwrap();
        workers.push(w);
    }
    let route = boot.route(32).unwrap();
    let spans: Vec<(u16, u16)> = route
        .iter()
        .map(|c| (c.layer_range.start, c.layer_range.end))
        .collect();
    assert_eq!(spans, vec![(0, 8), (8, 16), (16, 24), (24, 32)]);

    for w in workers {
        w.shutdown().await;
    }
    boot.shutdown().await;
}

#[tokio::test]
async fn peers_discover_each_other_through_a_single_seed() {
    let seed = start().await;
    let b = start().await;
    let c = start().await;
    seed.set_local_capability(capability(
        seed.local_peer_id(),
        LayerRange { start: 0, end: 16 },
    ));
    seed.enable_local_hosting().unwrap();

    join(&b, &seed, LayerRange { start: 16, end: 32 }).await;
    // C is a client that only ever dials the seed.
    join(&c, &seed, LayerRange { start: 0, end: 0 }).await;

    wait_until("client discovers the second stage", || c.route(32).is_ok()).await;
    let route = c.route(32).unwrap();
    assert_eq!(
        route.iter().map(|p| p.peer_id.clone()).collect::<Vec<_>>(),
        vec![seed.local_peer_id().clone(), b.local_peer_id().clone()]
    );
    // The discovered stage carries its own, dialable, authoritative record.
    assert_eq!(route[1].listen_addr, seed_addr(&b));
    assert!(
        c.transport().is_connected(b.local_peer_id()),
        "direct QUIC link to the discovered peer"
    );
    assert!(c.mesh_peers().contains(b.local_peer_id()));
    assert!(
        !c.bootstrap_peers().contains(b.local_peer_id()),
        "only the seed was given"
    );
    // And the discovered peer learned about the client in return.
    assert!(b.registry().contains(c.local_peer_id()));

    for n in [&c, &b, &seed] {
        n.shutdown().await;
    }
}

#[tokio::test]
async fn lan_discovery_finds_peers_without_bootstrap() {
    let port = free_udp_port();
    let mut cfg_a = fast_cfg();
    cfg_a.lan_discovery = true;
    cfg_a.lan_discovery_port = port;
    cfg_a.lan_discovery_interval = Duration::from_millis(250);
    let mut cfg_b = fast_cfg();
    cfg_b.lan_discovery = true;
    cfg_b.lan_discovery_port = port;
    cfg_b.lan_discovery_interval = Duration::from_millis(250);

    let a = start_with(cfg_a).await;
    let b = start_with(cfg_b).await;

    a.set_local_capability(capability(
        a.local_peer_id(),
        LayerRange { start: 0, end: 16 },
    ));
    b.set_local_capability(capability(
        b.local_peer_id(),
        LayerRange { start: 16, end: 32 },
    ));
    a.enable_local_hosting().unwrap();
    b.enable_local_hosting().unwrap();

    wait_until("LAN peers discover each other", || {
        a.route(32).is_ok() && b.route(32).is_ok()
    })
    .await;

    let route_a = a.route(32).unwrap();
    let route_b = b.route(32).unwrap();
    assert_eq!(route_a.len(), 2);
    assert_eq!(route_b.len(), 2);
    assert!(a.transport().is_connected(b.local_peer_id()));
    assert!(b.transport().is_connected(a.local_peer_id()));

    b.shutdown().await;
    a.shutdown().await;
}

#[tokio::test]
async fn wait_for_discovery_returns_only_after_gossip_joins_finish() {
    let seed = start().await;
    let b = start().await;
    let c = start().await;
    join(&b, &seed, LayerRange { start: 0, end: 32 }).await;
    join(&c, &seed, LayerRange { start: 0, end: 0 }).await;

    // No polling: once discovery reports settled, the discovered peer is routable.
    assert!(c.wait_for_discovery(Duration::from_secs(5)).await);
    assert!(c.route(32).is_ok());
    assert!(c.transport().is_connected(b.local_peer_id()));
    // Nothing left to wait for.
    assert!(c.wait_for_discovery(Duration::from_millis(1)).await);

    for n in [&c, &b, &seed] {
        n.shutdown().await;
    }
}

#[tokio::test]
async fn late_joiners_are_learned_through_heartbeat_gossip() {
    let seed = start().await;
    let early = start().await;
    join(&early, &seed, LayerRange { start: 0, end: 16 }).await;

    // Joins after `early` is already connected; early only hears via heartbeats.
    let late = start().await;
    join(&late, &seed, LayerRange { start: 16, end: 32 }).await;

    wait_until("early peer learns the late joiner", || {
        early.route(32).is_ok()
    })
    .await;
    assert!(early.registry().contains(late.local_peer_id()));

    for n in [&late, &early, &seed] {
        n.shutdown().await;
    }
}

#[tokio::test]
async fn gossip_is_a_dial_hint_not_a_trusted_record() {
    let seed = start().await;
    let attacker = start().await;
    join(&attacker, &seed, LayerRange { start: 0, end: 0 }).await;

    // The attacker gossips a fabricated peer claiming the whole model.
    let dead = {
        let s = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        s.local_addr().unwrap().to_string()
    };
    let mut fake = capability("f".repeat(64).as_str(), LayerRange { start: 0, end: 32 });
    fake.listen_addr = dead;
    let sync = Message::PeerDirectorySync(PeerDirectorySync {
        peers: vec![PeerRecord {
            capability: fake,
            role: NodeRole::ComputeWorker,
            knowledge: None,
        }],
    });
    seed.set_local_capability(capability(
        seed.local_peer_id(),
        LayerRange { start: 0, end: 0 },
    ));
    attacker
        .transport()
        .request(seed.local_peer_id(), &sync)
        .await
        .unwrap();

    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(seed
        .registry()
        .registered()
        .iter()
        .all(|c| c.peer_id != "f".repeat(64)));
    assert!(
        seed.route(32).is_err(),
        "fabricated coverage must not become routable"
    );

    attacker.shutdown().await;
    seed.shutdown().await;
}

#[tokio::test]
async fn whole_model_peers_are_isolated_from_tensor_routing() {
    let seed = start().await;
    let tensor = start().await;
    let token = start().await;
    join(&tensor, &seed, LayerRange { start: 0, end: 32 }).await;

    // A whole-model worker claims the full range without consuming slices.
    token.connect_bootstrap(&seed_addr(&seed)).await.unwrap();
    let claim = token
        .claim_layers(
            &token.bootstrap_peers()[0],
            1,
            0,
            ExecutionMode::WholeModelToken,
        )
        .await
        .unwrap();
    assert_eq!(claim.range, Some(LayerRange { start: 0, end: 32 }));
    token.set_local_capability(whole_model(token.local_peer_id()));
    token.register_with_bootstrap().await.unwrap();

    // The tensor pipeline contains only the tensor stage; the verifier is the token worker.
    let route = seed.route(32).unwrap();
    assert_eq!(route.len(), 1);
    assert_eq!(&route[0].peer_id, tensor.local_peer_id());
    assert_eq!(
        &seed.select_whole_model_peer().unwrap().peer_id,
        token.local_peer_id()
    );

    // A whole-model worker may not register a partial range.
    let mut partial = whole_model(token.local_peer_id());
    partial.layer_range = LayerRange { start: 0, end: 8 };
    token.set_local_capability(partial);
    assert!(token.register_with_bootstrap().await.is_err());

    for n in [&token, &tensor, &seed] {
        n.shutdown().await;
    }
}

#[tokio::test]
async fn knowledge_adverts_are_published_to_the_mesh() {
    let seed = start().await;
    let contributor = start().await;
    join(&contributor, &seed, LayerRange { start: 0, end: 0 }).await;
    assert!(seed.knowledge_peers("e1").is_empty());

    contributor.set_local_knowledge(Some(PublishCentroids {
        embedder_id: "e1".into(),
        bucket_keys: vec![1, 2, 3],
        num_chunks: 7,
        embedding_dim: 16,
        centroid_sketches: Vec::new(),
        token_bloom_filter: Vec::new(),
        num_documents: 0,
        corpus_epoch: 0,
    }));
    assert_eq!(contributor.publish_knowledge().await.unwrap(), 1);

    let peers = seed.knowledge_peers("e1");
    assert_eq!(peers.len(), 1);
    assert_eq!(&peers[0].0, contributor.local_peer_id());
    assert_eq!(peers[0].1.num_chunks, 7);
    assert!(seed.knowledge_peers("other-embedder").is_empty());
    // Never lists itself as a remote knowledge peer.
    assert!(contributor.knowledge_peers("e1").is_empty());

    contributor.shutdown().await;
    seed.shutdown().await;
}

#[tokio::test]
async fn peers_with_wrong_cluster_secret_are_rejected() {
    let mut seed_cfg = fast_cfg();
    seed_cfg.admission = Some(AdmissionConfig {
        secret_key: [7u8; 32],
        max_clock_skew: Duration::from_secs(30),
    });
    let seed = start_with(seed_cfg).await;

    let mut bad_cfg = fast_cfg();
    bad_cfg.admission = Some(AdmissionConfig {
        secret_key: [9u8; 32],
        max_clock_skew: Duration::from_secs(30),
    });
    let bad = start_with(bad_cfg).await;
    bad.connect_bootstrap(&seed_addr(&seed)).await.unwrap();
    bad.set_local_capability(capability(
        bad.local_peer_id(),
        LayerRange { start: 0, end: 8 },
    ));
    bad.enable_local_hosting().unwrap();
    assert!(bad.register_with_bootstrap().await.is_err());
    assert!(!seed.registry().contains(bad.local_peer_id()));

    let mut good_cfg = fast_cfg();
    good_cfg.admission = Some(AdmissionConfig {
        secret_key: [7u8; 32],
        max_clock_skew: Duration::from_secs(30),
    });
    let good = start_with(good_cfg).await;
    join(&good, &seed, LayerRange { start: 8, end: 16 }).await;
    assert!(seed.registry().contains(good.local_peer_id()));

    bad.shutdown().await;
    good.shutdown().await;
    seed.shutdown().await;
}

#[tokio::test]
async fn allowlist_blocks_unlisted_peers() {
    let worker = start().await;
    let mut seed_cfg = fast_cfg();
    let mut peers = HashSet::new();
    peers.insert("not-the-worker".to_string());
    seed_cfg.allowlist = Some(AllowlistConfig {
        peers,
        file_path: None,
        reload_interval: Duration::from_secs(2),
    });
    let seed = start_with(seed_cfg).await;

    let connected = worker.connect_bootstrap(&seed_addr(&seed)).await;
    worker.set_local_capability(capability(
        worker.local_peer_id(),
        LayerRange { start: 0, end: 8 },
    ));
    worker.enable_local_hosting().unwrap();
    if connected.is_ok() {
        assert!(worker.register_with_bootstrap().await.is_err());
    }
    assert!(!seed.registry().contains(worker.local_peer_id()));
    assert!(!seed.transport().is_connected(worker.local_peer_id()));

    worker.shutdown().await;
    seed.shutdown().await;
}

#[test]
fn allowlist_text_parser_skips_comments_and_blank_lines() {
    let peer_a = "1111111111111111111111111111111111111111111111111111111111111111";
    let peer_b = "2222222222222222222222222222222222222222222222222222222222222222";
    let peer_c = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
    let input = format!(
        "\n# comment\nsha256:{peer_a}\n  {peer_b}  \nSHA256:{peer_c}\nnot-valid-hex\n1234\nsha256:zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz\n\n"
    );
    let parsed = parse_allowed_peers_text(&input);
    assert_eq!(parsed.len(), 3);
    assert!(parsed.contains(peer_a));
    assert!(parsed.contains(peer_b));
    assert!(parsed.contains(&peer_c.to_ascii_lowercase()));
}

#[test]
fn dns_seed_host_port_parsing_and_self_filtering() {
    use super::lan_dns::{is_self_dns_candidate, parse_dns_seed};

    assert_eq!(
        parse_dns_seed("harmony-headless.default.svc.cluster.local:7777").unwrap(),
        (
            "harmony-headless.default.svc.cluster.local".to_string(),
            7777
        )
    );
    assert_eq!(
        parse_dns_seed("harmony-headless.default.svc.cluster.local").unwrap(),
        (
            "harmony-headless.default.svc.cluster.local".to_string(),
            DEFAULT_QUIC_PORT
        )
    );
    assert_eq!(
        parse_dns_seed("_quic._udp.harmony-headless.default.svc.cluster.local").unwrap(),
        (
            "_quic._udp.harmony-headless.default.svc.cluster.local".to_string(),
            DEFAULT_QUIC_PORT
        )
    );
    assert_eq!(
        parse_dns_seed("[::1]:7778").unwrap(),
        ("::1".to_string(), 7778)
    );
    assert!(parse_dns_seed("").is_err());
    assert!(parse_dns_seed("svc.local:0").is_err());
    assert!(parse_dns_seed("svc.local:notaport").is_err());

    let local_wildcard: SocketAddr = "0.0.0.0:7777".parse().unwrap();
    let local_ip: IpAddr = "10.42.0.15".parse().unwrap();
    assert!(is_self_dns_candidate(
        "10.42.0.15:7777".parse().unwrap(),
        Some(local_wildcard),
        |ip| ip == local_ip
    ));
    assert!(is_self_dns_candidate(
        "127.0.0.1:7777".parse().unwrap(),
        Some(local_wildcard),
        |_| false
    ));
    assert!(!is_self_dns_candidate(
        "10.42.0.16:7777".parse().unwrap(),
        Some(local_wildcard),
        |ip| ip == local_ip
    ));
    assert!(!is_self_dns_candidate(
        "10.42.0.15:7778".parse().unwrap(),
        Some(local_wildcard),
        |ip| ip == local_ip
    ));
}

#[tokio::test]
async fn persistent_identity_dir_keeps_peer_id_across_restarts() {
    let dir = std::env::temp_dir().join(format!(
        "harmony-persist-id-{}-{}",
        std::process::id(),
        now_unix_ms()
    ));
    let _ = std::fs::remove_dir_all(&dir);

    let mut cfg1 = fast_cfg();
    cfg1.transport.identity_dir = Some(dir.clone());
    let net1 = start_with(cfg1).await;
    let id1 = net1.local_peer_id().clone();
    net1.shutdown().await;

    let mut cfg2 = fast_cfg();
    cfg2.transport.identity_dir = Some(dir.clone());
    let net2 = start_with(cfg2).await;
    let id2 = net2.local_peer_id().clone();
    net2.shutdown().await;

    assert_eq!(id1, id2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dns_connected_pruning_tracks_dynamic_membership() {
    let a1: SocketAddr = "10.0.0.1:7777".parse().unwrap();
    let a2: SocketAddr = "10.0.0.2:7777".parse().unwrap();
    let mut connected = HashMap::new();
    connected.insert(a1, "peer-a".to_string());
    connected.insert(a2, "peer-b".to_string());

    let mut candidates = HashSet::new();
    candidates.insert(a2);
    prune_dns_connected(&mut connected, &candidates, |peer| peer == "peer-b");

    assert_eq!(connected.len(), 1);
    assert_eq!(connected.get(&a2).map(String::as_str), Some("peer-b"));
}

#[tokio::test]
async fn dns_seed_literal_socketaddr_is_supported() {
    let mut resolver_builder = TokioResolver::builder_with_config(
        ResolverConfig::from_parts(None, Vec::new(), Vec::new()),
        TokioRuntimeProvider::default(),
    );
    *resolver_builder.options_mut() = ResolverOpts::default();
    let resolver = resolver_builder.build().unwrap();
    let addrs = ControlPlaneNetwork::resolve_seed_addrs(&resolver, "127.0.0.1:7777")
        .await
        .unwrap();
    assert_eq!(addrs, vec!["127.0.0.1:7777".parse().unwrap()]);
}

#[tokio::test]
async fn work_receipt_worker_drains_buffered_receipts_on_shutdown() {
    let seed = start().await;
    let worker = start().await;
    join(&worker, &seed, LayerRange { start: 0, end: 8 }).await;

    let seen = Arc::new(Mutex::new(Vec::<WorkReceipt>::new()));
    let seen_clone = seen.clone();
    seed.set_work_receipt_observer(Some(Arc::new(move |r| {
        lock(&seen_clone).push(r);
    })));

    assert!(seed.record_work_receipt(
        worker.local_peer_id(),
        SessionId(42),
        LayerRange { start: 0, end: 8 },
        5,
    ));
    // Shut down immediately without sleeping so only shutdown draining guarantees delivery.
    seed.shutdown().await;
    let delivered = lock(&seen).clone();
    assert_eq!(delivered.len(), 1);
    assert_eq!(delivered[0].verified_tokens, 5);
    assert!(delivered[0].verify(&seed.receipt_verifying_key));

    worker.shutdown().await;
}

#[tokio::test]
async fn effective_wan_rtt_ignores_single_cold_start_spike() {
    let node = start().await;
    let peer = "peer-rtt-test";

    // Single 25ms cold-start spike should not trigger WAN mode.
    node.record_rtt(peer, Duration::from_millis(25));
    assert_eq!(node.effective_wan_rtt_ms(peer), 0.0);

    // Once a normal 1ms sample arrives, latest < 15ms keeps effective RTT low.
    node.record_rtt(peer, Duration::from_millis(1));
    assert!(node.effective_wan_rtt_ms(peer) < 2.0);

    // Sustained WAN RTT (>15ms across >=2 samples) activates WAN mode.
    for _ in 0..8 {
        node.record_rtt(peer, Duration::from_millis(40));
    }
    assert!(node.effective_wan_rtt_ms(peer) > 15.0);

    node.shutdown().await;
}

#[tokio::test]
async fn gossip_discovered_peer_remains_healthy_past_stale_window_without_direct_traffic() {
    let cfg = || NetworkConfig {
        listen_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
        // Disable periodic ping_loop for the duration of the test so only
        // gossip announcements + gossip-triggered probes keep the peer fresh.
        ping_interval: Duration::from_secs(60),
        heartbeat_interval: Duration::from_millis(60),
        stale_after: Duration::from_millis(350),
        ..NetworkConfig::default()
    };
    let boot = start_with(cfg()).await;
    let gossip_peer = start_with(cfg()).await;
    join(&gossip_peer, &boot, LayerRange { start: 8, end: 16 }).await;

    let gateway = start_with(cfg()).await;
    join(&gateway, &boot, LayerRange { start: 0, end: 8 }).await;

    let gossip_id = gossip_peer.local_peer_id().clone();
    let deadline = Instant::now() + Duration::from_secs(3);
    while !gateway.registry().contains(&gossip_id) {
        assert!(
            Instant::now() < deadline,
            "gateway did not discover gossip peer"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // Drop the direct link so there is no direct heartbeat/ping traffic.
    gateway.transport().disconnect(&gossip_id);

    // Advance well past 3x `stale_after` (~15s equivalent) and verify the gossip
    // peer is never evicted and re-added.
    for step in 0..24 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            gateway.registry().contains(&gossip_id),
            "gossip peer was evicted at step {step} ({} ms)",
            (step + 1) * 50
        );
        assert!(
            gateway
                .registry()
                .registered()
                .iter()
                .any(|p| p.peer_id == gossip_id),
            "gossip peer became unhealthy at step {step}"
        );
    }

    gateway.shutdown().await;
    gossip_peer.shutdown().await;
    boot.shutdown().await;
}

#[test]
fn constant_time_tag_eq_checks_full_length_and_bit_flips() {
    use super::admission::constant_time_tag_eq;

    let expected = [0x5Au8; 32];
    assert!(constant_time_tag_eq(&expected, &expected));

    let mut flipped = expected;
    flipped[31] ^= 0x01;
    assert!(!constant_time_tag_eq(&flipped, &expected));
    assert!(!constant_time_tag_eq(&expected[..31], &expected));
    assert!(!constant_time_tag_eq(&[], &expected));
}

#[tokio::test]
async fn unauthenticated_peer_blocked_from_claim_layers_directory_sync_and_data_rpcs() {
    use protocol::{ForwardRequest, RagQueryRequest, ShardManifestRequest, TensorPayload};

    let mut seed_cfg = fast_cfg();
    seed_cfg.admission = Some(AdmissionConfig {
        secret_key: [11u8; 32],
        max_clock_skew: Duration::from_secs(30),
    });
    let seed = start_with(seed_cfg).await;

    // Peer with NO admission config tries to claim layers, sync directory, or send data RPCs.
    let rogue = start().await;
    rogue.connect_bootstrap(&seed_addr(&seed)).await.unwrap();
    let seed_id = seed.local_peer_id().clone();

    let claim_err = rogue
        .claim_layers(&seed_id, 8192, 0, ExecutionMode::TensorSlice)
        .await
        .expect_err("unadmitted peer must not reserve layers");
    assert!(
        claim_err.to_string().contains("cluster key")
            || claim_err.to_string().contains("Rejected")
            || claim_err.to_string().contains("connection lost")
            || claim_err.to_string().contains("stream I/O"),
        "{claim_err}"
    );
    assert!(seed.registry().infos().is_empty());

    // Re-connect and attempt PeerDirectorySync / ShardManifestRequest / ForwardRequest directly.
    rogue.connect_bootstrap(&seed_addr(&seed)).await.unwrap();
    let dir_err = rogue
        .transport()
        .request(
            &seed_id,
            &Message::PeerDirectorySync(PeerDirectorySync { peers: Vec::new() }),
        )
        .await
        .expect_err("unadmitted peer must not read peer directory");
    assert!(
        matches!(dir_err, TransportError::Io(_))
            || dir_err.to_string().contains("cluster key")
            || dir_err.to_string().contains("Rejected"),
        "{dir_err}"
    );

    rogue.connect_bootstrap(&seed_addr(&seed)).await.unwrap();
    let shard_err = rogue
        .transport()
        .request(
            &seed_id,
            &Message::ShardManifestRequest(ShardManifestRequest {
                model_id: "m".into(),
                shard_name: "model.safetensors".into(),
            }),
        )
        .await
        .expect_err("unadmitted peer must not request shard manifests");
    assert!(
        matches!(shard_err, TransportError::Io(_))
            || shard_err.to_string().contains("cluster key")
            || shard_err.to_string().contains("Rejected"),
        "{shard_err}"
    );

    rogue.connect_bootstrap(&seed_addr(&seed)).await.unwrap();
    let fwd_err = rogue
        .transport()
        .request(
            &seed_id,
            &Message::ForwardRequest(ForwardRequest {
                session_id: SessionId(1),
                sequence_offset: protocol::SequenceOffset(0),
                layer_range: LayerRange { start: 0, end: 8 },
                activations: TensorPayload::from_f32(vec![1, 1], &[0.0]),
                remaining_hops: Vec::new(),
                verify_draft_tokens: None,
                discard_output: false,
                repetition_penalty: 1.0,
                penalty_tokens: Vec::new(),
                draft_id: None,
                draft_probs: Vec::new(),
                adapter_id: None,
                early_exit_threshold: 1.0,
                grammar: None,
                prompt_token_len: 0,
                wire_dtype: None,
                terminal_sample: None,
            }),
        )
        .await
        .expect_err("unadmitted peer must not invoke ForwardRequest");
    assert!(
        matches!(fwd_err, TransportError::Io(_))
            || fwd_err.to_string().contains("cluster key")
            || fwd_err.to_string().contains("Rejected"),
        "{fwd_err}"
    );

    rogue.connect_bootstrap(&seed_addr(&seed)).await.unwrap();
    let rag_err = rogue
        .transport()
        .request(
            &seed_id,
            &Message::RagQueryRequest(RagQueryRequest {
                session_id: SessionId(2),
                embedder_id: "e".into(),
                query_embedding: vec![0.0; 4],
                lsh_keys: vec![1],
                top_k: 1,
                query_text: None,
                document_ids: vec![],
            }),
        )
        .await
        .expect_err("unadmitted peer must not invoke RagQueryRequest");
    assert!(
        matches!(rag_err, TransportError::Io(_))
            || rag_err.to_string().contains("cluster key")
            || rag_err.to_string().contains("Rejected"),
        "{rag_err}"
    );

    // Unadmitted peer sending a 1 MiB frame must be disconnected before payload allocation.
    rogue.connect_bootstrap(&seed_addr(&seed)).await.unwrap();
    let before_bytes = seed.transport().bytes_received();
    let big_payload = TensorPayload::new(
        vec![1, 1, 262_144],
        protocol::DataType::Fp32,
        vec![0u8; 1024 * 1024],
    );
    let big_err = rogue
        .transport()
        .request(
            &seed_id,
            &Message::ForwardRequest(ForwardRequest {
                session_id: SessionId(3),
                sequence_offset: protocol::SequenceOffset(0),
                layer_range: LayerRange { start: 0, end: 8 },
                activations: big_payload,
                remaining_hops: Vec::new(),
                verify_draft_tokens: None,
                discard_output: false,
                repetition_penalty: 1.0,
                penalty_tokens: Vec::new(),
                draft_id: None,
                draft_probs: Vec::new(),
                adapter_id: None,
                early_exit_threshold: 1.0,
                grammar: None,
                prompt_token_len: 0,
                wire_dtype: None,
                terminal_sample: None,
            }),
        )
        .await
        .expect_err("1 MiB frame from unadmitted peer must fail");
    assert!(matches!(big_err, TransportError::Io(_)), "{big_err}");
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        seed.transport().bytes_received() - before_bytes < 1024,
        "1 MiB frame must be rejected before payload read"
    );
    assert!(!rogue.transport().is_connected(&seed_id));

    rogue.shutdown().await;
    seed.shutdown().await;
}

#[tokio::test]
async fn three_node_mesh_authenticates_mutually_and_rejects_unauthenticated_seed() {
    let mut cfg_seed = fast_cfg();
    cfg_seed.admission = Some(AdmissionConfig {
        secret_key: [42u8; 32],
        max_clock_skew: Duration::from_secs(30),
    });
    let seed = start_with(cfg_seed).await;
    seed.set_local_capability(capability(
        seed.local_peer_id(),
        LayerRange { start: 0, end: 16 },
    ));
    seed.enable_local_hosting().unwrap();

    let mut cfg_w2 = fast_cfg();
    cfg_w2.admission = Some(AdmissionConfig {
        secret_key: [42u8; 32],
        max_clock_skew: Duration::from_secs(30),
    });
    let w2 = start_with(cfg_w2).await;
    w2.connect_bootstrap(&seed_addr(&seed)).await.unwrap();
    let claim2 = w2
        .claim_layers(seed.local_peer_id(), 8192, 0, ExecutionMode::TensorSlice)
        .await
        .expect("matching key pre-claim + claim succeeds");
    assert_eq!(claim2.range, Some(LayerRange { start: 16, end: 24 }));
    w2.set_local_capability(capability(w2.local_peer_id(), claim2.range.unwrap()));
    w2.enable_local_hosting().unwrap();
    w2.register_with_bootstrap().await.unwrap();

    let mut cfg_w3 = fast_cfg();
    cfg_w3.admission = Some(AdmissionConfig {
        secret_key: [42u8; 32],
        max_clock_skew: Duration::from_secs(30),
    });
    let w3 = start_with(cfg_w3).await;
    w3.connect_bootstrap(&seed_addr(&seed)).await.unwrap();
    let claim3 = w3
        .claim_layers(seed.local_peer_id(), 8192, 0, ExecutionMode::TensorSlice)
        .await
        .expect("3rd node matching key claim succeeds");
    assert_eq!(claim3.range, Some(LayerRange { start: 24, end: 32 }));
    w3.set_local_capability(capability(w3.local_peer_id(), claim3.range.unwrap()));
    w3.enable_local_hosting().unwrap();
    w3.register_with_bootstrap().await.unwrap();

    wait_until("3-node authenticated mesh forms", || {
        seed.route(32).is_ok() && w3.registry().contains(w2.local_peer_id())
    })
    .await;

    // A joining node requiring key [42u8; 32] must reject an unauthenticated rogue seed.
    let rogue_seed = start().await;
    let mut cfg_strict_joiner = fast_cfg();
    cfg_strict_joiner.admission = Some(AdmissionConfig {
        secret_key: [42u8; 32],
        max_clock_skew: Duration::from_secs(30),
    });
    let strict_joiner = start_with(cfg_strict_joiner).await;
    strict_joiner
        .connect_bootstrap(&seed_addr(&rogue_seed))
        .await
        .unwrap();
    strict_joiner.set_local_capability(capability(
        strict_joiner.local_peer_id(),
        LayerRange { start: 0, end: 8 },
    ));
    let ack_err = strict_joiner
        .register_with_bootstrap()
        .await
        .expect_err("joiner with cluster key must reject unauthenticated seed ack");
    assert!(ack_err.to_string().contains("cluster key"), "{ack_err}");

    strict_joiner.shutdown().await;
    rogue_seed.shutdown().await;
    w3.shutdown().await;
    w2.shutdown().await;
    seed.shutdown().await;
}

#[tokio::test]
async fn control_handler_reject_if_unadmitted_fails_closed_when_network_unset() {
    use protocol::{ForwardRequest, PeerHeartbeat, PeerRegister, TensorPayload};

    let registry = Arc::new(PeerRegistry::new(LayerPlan::default()));
    let handler_required = ControlHandler {
        registry: registry.clone(),
        data: Arc::new(Unsupported),
        admission_required: true,
        net: OnceLock::new(),
    };

    let err_msg = handler_required
        .reject_if_unadmitted("unadmitted-peer-id")
        .expect("admission_required with unset network must fail closed");
    match err_msg {
        Message::Error(err) => assert_eq!(err.code, RpcErrorCode::Rejected),
        other => panic!("expected Rejected error, got {:?}", other.message_type()),
    }

    // Verify full dispatch path also fails closed on ClaimLayers, Heartbeat, Forward, and PeerRegister.
    let claim_resp = handler_required
        .handle(
            &"unadmitted-peer-id".to_string(),
            Message::ClaimLayersRequest(ClaimLayersRequest {
                pledged_ram_mb: 1024,
                pledged_vram_mb: 0,
                execution_mode: ExecutionMode::TensorSlice,
                allow_rebalance_split: false,
            }),
        )
        .await;
    assert!(matches!(
        claim_resp,
        Message::Error(ref e) if e.code == RpcErrorCode::Rejected
    ));

    let hb_resp = handler_required
        .handle(
            &"unadmitted-peer-id".to_string(),
            Message::PeerHeartbeat(PeerHeartbeat {
                capability: capability("unadmitted-peer-id", LayerRange { start: 0, end: 8 }),
                load: LoadMetrics::default(),
                kv_prefix_bloom: Vec::new(),
                kv_block_tokens: 0,
                hardware: None,
                link_rtt_ms: None,
            }),
        )
        .await;
    assert!(matches!(
        hb_resp,
        Message::Error(ref e) if e.code == RpcErrorCode::Rejected
    ));

    let fwd_resp = handler_required
        .handle(
            &"unadmitted-peer-id".to_string(),
            Message::ForwardRequest(ForwardRequest {
                session_id: SessionId(99),
                sequence_offset: protocol::SequenceOffset(0),
                layer_range: LayerRange { start: 0, end: 8 },
                activations: TensorPayload::from_f32(vec![1, 1], &[0.0]),
                remaining_hops: Vec::new(),
                verify_draft_tokens: None,
                discard_output: false,
                repetition_penalty: 1.0,
                penalty_tokens: Vec::new(),
                draft_id: None,
                draft_probs: Vec::new(),
                adapter_id: None,
                early_exit_threshold: 1.0,
                grammar: None,
                prompt_token_len: 0,
                wire_dtype: None,
                terminal_sample: None,
            }),
        )
        .await;
    assert!(matches!(
        fwd_resp,
        Message::Error(ref e) if e.code == RpcErrorCode::Rejected
    ));

    let reg_resp = handler_required
        .handle(
            &"unadmitted-peer-id".to_string(),
            Message::PeerRegister(PeerRegister {
                admission: None,
                capability: capability("unadmitted-peer-id", LayerRange { start: 0, end: 8 }),
                role: NodeRole::ComputeWorker,
                load: LoadMetrics::default(),
                knowledge: None,
                kv_prefix_bloom: Vec::new(),
                kv_block_tokens: 0,
                allocation_request: protocol::AllocationRequest::Auto,
                hardware: None,
                link_rtt_ms: None,
                wire_quant: None,
            }),
        )
        .await;
    assert!(matches!(
        reg_resp,
        Message::Error(ref e) if e.code == RpcErrorCode::Rejected
    ));
    assert!(!registry.contains("unadmitted-peer-id"));

    // When admission_required is false and network is unset, reject_if_unadmitted permits through.
    let handler_optional = ControlHandler {
        registry,
        data: Arc::new(Unsupported),
        admission_required: false,
        net: OnceLock::new(),
    };
    assert!(handler_optional
        .reject_if_unadmitted("unadmitted-peer-id")
        .is_none());
}

#[tokio::test]
async fn lan_beacon_mac_binds_listen_port_and_is_domain_separated_from_peer_register() {
    use super::admission::{admission_tag, hex_encode, lan_beacon_tag};
    use super::lan_dns::LanBeacon;
    use protocol::serialization::WIRE_VERSION;

    let mut cfg = fast_cfg();
    cfg.admission = Some(AdmissionConfig {
        secret_key: [55u8; 32],
        max_clock_skew: Duration::from_secs(30),
    });
    let sender = start_with(cfg.clone()).await;
    sender.set_local_capability(capability(
        sender.local_peer_id(),
        LayerRange { start: 0, end: 8 },
    ));
    let verifier = start_with(cfg).await;

    let beacon = sender.local_lan_beacon().expect("local beacon");
    assert!(
        verifier.verify_lan_beacon_admission(&beacon),
        "untampered beacon must verify"
    );

    // Mutating listen_port on a signed beacon must fail MAC verification.
    let mut tampered_port = beacon.clone();
    tampered_port.listen_port = if tampered_port.listen_port == 65534 {
        65533
    } else {
        65534
    };
    let encoded_tampered = tampered_port.encode();
    let decoded_tampered = LanBeacon::decode(&encoded_tampered).expect("decodes structurally");
    assert!(
        !verifier.verify_lan_beacon_admission(&decoded_tampered),
        "mutated listen_port must fail beacon MAC verification"
    );

    // Cross-protocol domain separation: PeerRegister tag must not verify as LanBeacon, and vice versa.
    let reg = sender.local_register().expect("local register");
    let reg_proof = reg.admission.as_ref().expect("admission proof");
    let cross_beacon = LanBeacon {
        peer_id: sender.local_peer_id().clone(),
        listen_port: sender.local_addr().unwrap().port(),
        wire_version: WIRE_VERSION,
        vocab_fingerprint: reg.capability.vocab_fingerprint,
        timestamp_ms: reg_proof.timestamp_ms,
        nonce: reg_proof.nonce,
        admission_tag_hex: Some(hex_encode(&reg_proof.tag)),
    };
    assert!(
        !verifier.verify_lan_beacon_admission(&cross_beacon),
        "PeerRegister tag must not verify as LanBeacon"
    );

    let mut cross_reg = reg.clone();
    cross_reg.admission.as_mut().unwrap().tag = lan_beacon_tag(
        &[55u8; 32],
        sender.local_peer_id(),
        sender.local_addr().unwrap().port(),
        WIRE_VERSION,
        cross_reg.capability.vocab_fingerprint,
        reg_proof.timestamp_ms,
        reg_proof.nonce + 10,
    )
    .to_vec();
    cross_reg.admission.as_mut().unwrap().nonce = reg_proof.nonce + 10;
    assert!(
        verifier
            .verify_registration_admission(sender.local_peer_id(), &cross_reg)
            .is_err(),
        "LanBeacon tag must not verify as PeerRegister"
    );

    // Mutating listen_addr on a signed PeerRegister must also fail MAC verification.
    let mut tampered_reg = sender.local_register().expect("fresh register");
    tampered_reg.capability.listen_addr = "10.99.99.99:65534".to_string();
    assert!(
        verifier
            .verify_registration_admission(sender.local_peer_id(), &tampered_reg)
            .is_err(),
        "mutated listen_addr must fail PeerRegister MAC verification"
    );

    // Fresh unmodified PeerRegister verifies once, confirming admission_tag matches.
    let valid_reg = sender.local_register().expect("valid register");
    let expected_tag = admission_tag(
        &[55u8; 32],
        sender.local_peer_id(),
        &valid_reg.capability.listen_addr,
        WIRE_VERSION,
        valid_reg.capability.vocab_fingerprint,
        valid_reg.admission.as_ref().unwrap().timestamp_ms,
        valid_reg.admission.as_ref().unwrap().nonce,
    );
    assert_eq!(valid_reg.admission.as_ref().unwrap().tag, expected_tag);
    assert!(verifier
        .verify_registration_admission(sender.local_peer_id(), &valid_reg)
        .is_ok());

    verifier.shutdown().await;
    sender.shutdown().await;
}

#[tokio::test]
async fn sweep_lan_beacons_accepts_valid_beacon_and_rejects_mutated_listen_port() {
    use super::admission::{hex_encode, lan_beacon_tag};
    use super::lan_dns::{sweep_lan_beacons, LanBeacon};
    use protocol::serialization::WIRE_VERSION;

    let port = free_udp_port();
    let secret_key = [61u8; 32];
    let now = now_unix_ms();

    let good_peer = "a".repeat(64);
    let good_port = 17777;
    let good_beacon = LanBeacon {
        peer_id: good_peer.clone(),
        listen_port: good_port,
        wire_version: WIRE_VERSION,
        vocab_fingerprint: 0,
        timestamp_ms: now,
        nonce: 1,
        admission_tag_hex: Some(hex_encode(&lan_beacon_tag(
            &secret_key,
            &good_peer,
            good_port,
            WIRE_VERSION,
            0,
            now,
            1,
        ))),
    };

    let tampered_peer = "b".repeat(64);
    let mut tampered_beacon = LanBeacon {
        peer_id: tampered_peer.clone(),
        listen_port: 18888,
        wire_version: WIRE_VERSION,
        vocab_fingerprint: 0,
        timestamp_ms: now,
        nonce: 2,
        admission_tag_hex: Some(hex_encode(&lan_beacon_tag(
            &secret_key,
            &tampered_peer,
            18888,
            WIRE_VERSION,
            0,
            now,
            2,
        ))),
    };
    tampered_beacon.listen_port = 65534;

    let target: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
    let sender = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let sweep_task = tokio::spawn(async move {
        sweep_lan_beacons(port, Duration::from_millis(250), Some(&secret_key)).await
    });

    tokio::time::sleep(Duration::from_millis(40)).await;
    sender
        .send_to(tampered_beacon.encode().as_bytes(), target)
        .await
        .unwrap();
    sender
        .send_to(good_beacon.encode().as_bytes(), target)
        .await
        .unwrap();

    let results = sweep_task.await.unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].peer_id, good_peer);
    assert_eq!(results[0].addr.port(), good_port);
}

#[tokio::test]
async fn peer_register_and_lan_beacon_replay_proofs_are_rejected() {
    let mut cfg = fast_cfg();
    cfg.admission = Some(AdmissionConfig {
        secret_key: [33u8; 32],
        max_clock_skew: Duration::from_secs(30),
    });
    let seed = start_with(cfg.clone()).await;
    let worker = start_with(cfg).await;

    worker.connect_bootstrap(&seed_addr(&seed)).await.unwrap();
    worker.set_local_capability(capability(
        worker.local_peer_id(),
        LayerRange { start: 0, end: 8 },
    ));
    let reg = worker.local_register().expect("worker register");

    let first = worker
        .transport()
        .request(seed.local_peer_id(), &Message::PeerRegister(reg.clone()))
        .await
        .expect("initial PeerRegister succeeds");
    assert!(matches!(first, Message::RegisterAck(ref a) if a.accepted));

    // Replaying the exact same PeerRegister proof must be rejected.
    let replay_err = worker
        .transport()
        .request(seed.local_peer_id(), &Message::PeerRegister(reg))
        .await
        .expect_err("replayed PeerRegister proof must be rejected");
    assert!(
        replay_err.to_string().contains("replayed") || replay_err.to_string().contains("Rejected"),
        "{replay_err}"
    );

    // Replaying an identical LanBeacon proof must also be rejected.
    let beacon = worker.local_lan_beacon().expect("worker beacon");
    assert!(seed.verify_lan_beacon_admission(&beacon));
    assert!(
        !seed.verify_lan_beacon_admission(&beacon),
        "replayed LanBeacon proof must be rejected"
    );

    worker.shutdown().await;
    seed.shutdown().await;
}

#[tokio::test]
async fn admission_replay_cache_is_bounded_and_evicts_after_two_clock_skews() {
    let mut cfg = fast_cfg();
    cfg.admission = Some(AdmissionConfig {
        secret_key: [44u8; 32],
        max_clock_skew: Duration::from_secs(30),
    });
    let node = start_with(cfg).await;
    let skew = Duration::from_secs(30);

    // Within 2 * max_clock_skew (60_000 ms), duplicate proof is rejected.
    assert!(node.record_admission_nonce_at("peer-1", 100_000, 1, skew, 100_000));
    assert!(!node.record_admission_nonce_at("peer-1", 100_000, 1, skew, 159_999));
    // Past 2 * max_clock_skew, the old entry is evicted.
    assert!(node.record_admission_nonce_at("peer-1", 100_000, 1, skew, 160_001));

    // Cache size stays bounded at MAX_ADMISSION_REPLAY_CACHE.
    for i in 0..(MAX_ADMISSION_REPLAY_CACHE as u64 + 128) {
        assert!(node.record_admission_nonce_at("peer-flood", 200_000, i, skew, 200_000));
    }
    assert_eq!(
        lock(&node.admission_replay_cache).len(),
        MAX_ADMISSION_REPLAY_CACHE
    );

    node.shutdown().await;
}

#[tokio::test]
async fn live_connected_peer_ignores_spoofed_lan_beacon_address() {
    use super::lan_dns::LanBeacon;
    use protocol::serialization::WIRE_VERSION;

    let port = free_udp_port();
    let mut seed_cfg = fast_cfg();
    seed_cfg.lan_discovery = true;
    seed_cfg.lan_discovery_port = port;
    seed_cfg.lan_discovery_interval = Duration::from_millis(250);
    let seed = start_with(seed_cfg).await;
    seed.set_local_capability(capability(
        seed.local_peer_id(),
        LayerRange { start: 0, end: 16 },
    ));
    seed.enable_local_hosting().unwrap();

    let peer_a = start().await;
    join(&peer_a, &seed, LayerRange { start: 16, end: 32 }).await;

    let peer_a_id = peer_a.local_peer_id().clone();
    let orig_remote = seed
        .transport()
        .remote_addr(&peer_a_id)
        .expect("live QUIC remote addr");
    let orig_listen = seed
        .registry()
        .capability_of(&peer_a_id)
        .expect("registered capability")
        .listen_addr;
    assert!(seed.should_ignore_lan_beacon_peer(&peer_a_id));

    // Send a spoofed UDP beacon claiming peer_a moved to port 65534.
    let spoofed = LanBeacon {
        peer_id: peer_a_id.clone(),
        listen_port: 65534,
        wire_version: WIRE_VERSION,
        vocab_fingerprint: 0,
        timestamp_ms: now_unix_ms(),
        nonce: 999,
        admission_tag_hex: None,
    };
    let sender = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let target: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
    sender
        .send_to(spoofed.encode().as_bytes(), target)
        .await
        .unwrap();

    tokio::time::sleep(Duration::from_millis(150)).await;
    assert!(seed.transport().is_connected(&peer_a_id));
    assert_eq!(seed.transport().remote_addr(&peer_a_id), Some(orig_remote));
    assert_eq!(
        seed.registry()
            .capability_of(&peer_a_id)
            .expect("still registered")
            .listen_addr,
        orig_listen
    );

    peer_a.shutdown().await;
    seed.shutdown().await;
}

#[tokio::test]
async fn lan_discovery_with_admission_finds_peers_and_rejects_wrong_secret() {
    let port = free_udp_port();
    let make_cfg = |key: u8| {
        let mut cfg = fast_cfg();
        cfg.lan_discovery = true;
        cfg.lan_discovery_port = port;
        cfg.lan_discovery_interval = Duration::from_millis(250);
        cfg.admission = Some(AdmissionConfig {
            secret_key: [key; 32],
            max_clock_skew: Duration::from_secs(30),
        });
        cfg
    };

    let a = start_with(make_cfg(77)).await;
    let b = start_with(make_cfg(77)).await;
    let rogue = start_with(make_cfg(88)).await;

    a.set_local_capability(capability(
        a.local_peer_id(),
        LayerRange { start: 0, end: 16 },
    ));
    b.set_local_capability(capability(
        b.local_peer_id(),
        LayerRange { start: 16, end: 32 },
    ));
    rogue.set_local_capability(capability(
        rogue.local_peer_id(),
        LayerRange { start: 0, end: 32 },
    ));
    a.enable_local_hosting().unwrap();
    b.enable_local_hosting().unwrap();
    rogue.enable_local_hosting().unwrap();

    wait_until("authenticated LAN peers discover each other", || {
        a.route(32).is_ok() && b.route(32).is_ok()
    })
    .await;

    assert!(a.transport().is_connected(b.local_peer_id()));
    assert!(!a.registry().contains(rogue.local_peer_id()));
    assert!(!b.registry().contains(rogue.local_peer_id()));
    assert!(!rogue.registry().contains(a.local_peer_id()));

    rogue.shutdown().await;
    b.shutdown().await;
    a.shutdown().await;
}

#[tokio::test]
async fn lan_discovery_with_rogue_bound_first_still_connects_authenticated_peers() {
    let port = free_udp_port();
    let make_cfg = |key: u8| {
        let mut cfg = fast_cfg();
        cfg.lan_discovery = true;
        cfg.lan_discovery_port = port;
        cfg.lan_discovery_interval = Duration::from_millis(250);
        cfg.admission = Some(AdmissionConfig {
            secret_key: [key; 32],
            max_clock_skew: Duration::from_secs(30),
        });
        cfg
    };

    // Start the rogue node first and yield so it binds the shared UDP discovery
    // port before either authenticated peer.
    let rogue = start_with(make_cfg(88)).await;
    assert!(rogue.local_lan_beacon().is_none());
    rogue.set_local_capability(capability(
        rogue.local_peer_id(),
        LayerRange { start: 0, end: 32 },
    ));
    assert!(rogue.local_lan_beacon().is_some());
    rogue.enable_local_hosting().unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;

    let a = start_with(make_cfg(77)).await;
    let b = start_with(make_cfg(77)).await;
    a.set_local_capability(capability(
        a.local_peer_id(),
        LayerRange { start: 0, end: 16 },
    ));
    b.set_local_capability(capability(
        b.local_peer_id(),
        LayerRange { start: 16, end: 32 },
    ));
    a.enable_local_hosting().unwrap();
    b.enable_local_hosting().unwrap();

    wait_until(
        "authenticated LAN peers discover each other even if rogue bound first",
        || a.route(32).is_ok() && b.route(32).is_ok(),
    )
    .await;

    assert!(a.transport().is_connected(b.local_peer_id()));
    assert!(!a.registry().contains(rogue.local_peer_id()));
    assert!(!b.registry().contains(rogue.local_peer_id()));
    assert!(!rogue.registry().contains(a.local_peer_id()));

    rogue.shutdown().await;
    b.shutdown().await;
    a.shutdown().await;
}

#[test]
fn admission_config_zeroizes_secret_key_on_zeroize_and_drop() {
    use zeroize::Zeroize;

    let mut cfg = AdmissionConfig::from_secret("super-sensitive-cluster-passphrase");
    assert_ne!(cfg.secret_key, [0u8; 32]);
    let expected_skew = cfg.max_clock_skew;

    cfg.zeroize();
    assert_eq!(cfg.secret_key, [0u8; 32]);
    assert_eq!(cfg.max_clock_skew, expected_skew);

    // Confirm ZeroizeOnDrop compiles and runs cleanly for AdmissionConfig.
    fn assert_zeroize_on_drop<T: zeroize::ZeroizeOnDrop>() {}
    assert_zeroize_on_drop::<AdmissionConfig>();
}

#[test]
fn build_dns_resolver_never_falls_back_to_public_dns_on_os_config_failure() {
    use super::lan_dns::build_dns_resolver_with;

    let err = match build_dns_resolver_with(|| {
        Err::<
            hickory_resolver::ResolverBuilder<hickory_resolver::net::runtime::TokioRuntimeProvider>,
            _,
        >("missing /etc/resolv.conf")
    }) {
        Ok(_) => panic!("OS DNS config failure must not fall back to 8.8.8.8"),
        Err(err) => err,
    };
    assert!(
        err.contains("refusing public DNS fallback") && err.contains("missing /etc/resolv.conf"),
        "unexpected error: {err}"
    );

    let ok = build_dns_resolver_with(|| {
        Ok::<_, std::convert::Infallible>(TokioResolver::builder_with_config(
            ResolverConfig::from_parts(None, Vec::new(), Vec::new()),
            TokioRuntimeProvider::default(),
        ))
    });
    assert!(ok.is_ok());
}

#[tokio::test]
async fn security_audit_logs_emit_structured_events_for_admission_denial_and_quarantine() {
    use super::handler::ControlHandler;
    use crate::transport::RequestHandler;
    use std::sync::{Arc, Mutex, OnceLock};

    #[derive(Default)]
    struct AuditFieldVisitor {
        event: Option<String>,
        peer_or_ip: Option<String>,
    }
    impl tracing::field::Visit for AuditFieldVisitor {
        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            if field.name() == "event" {
                self.event = Some(value.to_string());
            } else if field.name() == "peer_or_ip" {
                self.peer_or_ip = Some(value.to_string());
            }
        }
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            let rendered = format!("{value:?}");
            let trimmed = rendered.trim_matches('"').to_string();
            if field.name() == "event" {
                self.event = Some(trimmed);
            } else if field.name() == "peer_or_ip" {
                self.peer_or_ip = Some(trimmed);
            }
        }
    }

    type AuditRecords = Arc<Mutex<Vec<(String, Option<String>)>>>;

    #[derive(Clone, Default)]
    struct AuditCapture {
        records: AuditRecords,
    }
    impl tracing::Subscriber for AuditCapture {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            metadata.target() == "harmony::security_audit"
        }
        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            if event.metadata().target() != "harmony::security_audit" {
                return;
            }
            let mut visitor = AuditFieldVisitor::default();
            event.record(&mut visitor);
            if let Some(ev) = visitor.event {
                self.records.lock().unwrap().push((ev, visitor.peer_or_ip));
            }
        }
        fn enter(&self, _span: &tracing::span::Id) {}
        fn exit(&self, _span: &tracing::span::Id) {}
    }

    let capture = AuditCapture::default();
    let _guard = tracing::subscriber::set_default(capture.clone());

    let handler = ControlHandler {
        registry: Arc::new(PeerRegistry::new(LayerPlan::default())),
        data: Arc::new(Unsupported),
        admission_required: true,
        net: OnceLock::new(),
    };
    let denied = handler
        .handle(
            &"rogue-peer-123456".to_string(),
            Message::ClaimLayersRequest(ClaimLayersRequest {
                pledged_ram_mb: 1024,
                pledged_vram_mb: 0,
                execution_mode: ExecutionMode::TensorSlice,
                allow_rebalance_split: false,
            }),
        )
        .await;
    assert!(matches!(denied, Message::Error(_)));

    let net = start_with(fast_cfg()).await;
    net.quarantine_peer("faulted-peer-999999");

    let events = capture.records.lock().unwrap().clone();
    assert!(events
        .iter()
        .any(|(e, p)| e == "peer_admission_denied" && p.as_deref().is_some()));
    assert!(events
        .iter()
        .any(|(e, p)| e == "peer_quarantined" && p.as_deref().is_some()));

    net.shutdown().await;
}

#[tokio::test]
async fn gateway_absorbs_warming_worker_and_recovers_across_persistent_id_restarts() {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let worker_id_dir = std::env::temp_dir().join(format!(
        "harmony-worker-restart-{}-{stamp}",
        std::process::id()
    ));

    let admission = AdmissionConfig {
        secret_key: [42u8; 32],
        max_clock_skew: Duration::from_secs(30),
    };

    let mut gw_cfg = fast_cfg();
    gw_cfg.plan = LayerPlan {
        total_layers: 28,
        ..LayerPlan::default()
    };
    gw_cfg.role = NodeRole::ClientEdge;
    gw_cfg.admission = Some(admission.clone());
    gw_cfg.allowlist = Some(AllowlistConfig {
        peers: HashSet::new(),
        file_path: None,
        reload_interval: Duration::from_secs(60),
    });
    let gateway = start_with(gw_cfg).await;

    let mut wk_cfg = fast_cfg();
    wk_cfg.plan = LayerPlan {
        total_layers: 28,
        ..LayerPlan::default()
    };
    wk_cfg.role = NodeRole::ComputeWorker;
    wk_cfg.admission = Some(admission.clone());
    wk_cfg.transport.identity_dir = Some(worker_id_dir.clone());
    wk_cfg.allowlist = Some(AllowlistConfig {
        peers: HashSet::new(),
        file_path: None,
        reload_interval: Duration::from_secs(60),
    });
    let mut worker = start_with(wk_cfg.clone()).await;

    let gateway_id = gateway.local_peer_id().clone();
    let worker_id = worker.local_peer_id().clone();
    let allowed = HashSet::from([gateway_id.clone(), worker_id.clone()]);
    gateway.registry().set_allowed_peers(Some(allowed.clone()));
    worker.registry().set_allowed_peers(Some(allowed.clone()));

    // Phase 1 (Warmup): gateway connects & registers while worker.local_record() is None.
    gateway
        .connect_bootstrap(&seed_addr(&worker))
        .await
        .unwrap();
    let mut gw_cap = capability(&gateway_id, LayerRange { start: 0, end: 0 });
    gw_cap.total_layers = Some(28);
    gateway.set_local_capability(gw_cap);
    gateway.register_with_bootstrap().await.unwrap();

    assert!(worker.local_record().is_none());
    assert_eq!(gateway.mesh_peers().len(), 1);
    assert!(gateway.registry().registered().is_empty());

    // Phase 2 (Weights ready): worker publishes capability; gateway heartbeat absorbs it.
    let mut wk_cap = capability(&worker_id, LayerRange { start: 0, end: 28 });
    wk_cap.total_layers = Some(28);
    worker.set_local_capability(wk_cap.clone());
    worker.enable_local_hosting().unwrap();

    wait_until("gateway absorbs warming worker", || {
        gateway.registry().contains(&worker_id) && gateway.route(28).is_ok()
    })
    .await;

    // Phase 3 (Two worker restarts with persistent PeerId).
    for _ in 0..2 {
        let worker_addr = worker.local_addr().unwrap();
        worker.shutdown().await;
        drop(worker);
        tokio::time::sleep(Duration::from_millis(50)).await;

        let mut restarted_cfg = wk_cfg.clone();
        restarted_cfg.listen_addr = worker_addr;
        worker = start_with(restarted_cfg).await;
        assert_eq!(worker.local_peer_id(), &worker_id);
        worker.registry().set_allowed_peers(Some(allowed.clone()));

        let mut restarted_cap = wk_cap.clone();
        restarted_cap.listen_addr = worker.local_addr().unwrap().to_string();
        worker.set_local_capability(restarted_cap);
        worker.enable_local_hosting().unwrap();

        wait_until("gateway re-dials and re-registers restarted worker", || {
            gateway.transport().is_connected(&worker_id)
                && gateway.registry().contains(&worker_id)
                && gateway.route(28).is_ok()
        })
        .await;
    }

    worker.shutdown().await;
    gateway.shutdown().await;
    let _ = std::fs::remove_dir_all(worker_id_dir);
}

#[tokio::test]
async fn test_wrong_cluster_secret_registration_emits_rate_limited_warn() {
    use super::rejection_log_tests::WarnCaptureSubscriber;

    let capture = WarnCaptureSubscriber::default();
    let _guard = tracing::subscriber::set_default(capture.clone());

    let mut seed_cfg = fast_cfg();
    seed_cfg.admission = Some(AdmissionConfig::from_secret("super-secret-seed-token"));
    let seed = start_with(seed_cfg).await;

    let mut rogue_cfg = fast_cfg();
    rogue_cfg.admission = Some(AdmissionConfig::from_secret("wrong-cluster-secret-xyz"));
    let rogue = start_with(rogue_cfg).await;
    let rogue_id = rogue.local_peer_id().clone();

    rogue.connect_bootstrap(&seed_addr(&seed)).await.unwrap();
    rogue.set_local_capability(capability(&rogue_id, LayerRange { start: 0, end: 16 }));
    assert!(rogue.register_with_bootstrap().await.is_err());
    // Reconnect and retry to confirm rate limiting suppresses the second WARN.
    let _ = rogue.connect_bootstrap(&seed_addr(&seed)).await;
    let _ = rogue.register_with_bootstrap().await;
    tokio::time::sleep(Duration::from_millis(50)).await;

    let matching: Vec<_> = capture
        .events()
        .into_iter()
        .filter(|e| {
            e.fields.get("peer_id").map(String::as_str) == Some(rogue_id.as_str())
                && e.fields.get("stage").map(String::as_str) == Some("rpc_admission")
        })
        .collect();
    assert_eq!(
        matching.len(),
        1,
        "expected 1 rate-limited rpc_admission WARN, got: {matching:?}"
    );
    let ev = &matching[0];
    assert_eq!(
        ev.fields.get("reason").map(String::as_str),
        Some("admission_proof_invalid")
    );
    assert_eq!(
        ev.fields.get("suppressed_count").map(String::as_str),
        Some("0")
    );
    for val in ev.fields.values() {
        assert!(!val.contains("super-secret-seed-token"));
        assert!(!val.contains("wrong-cluster-secret-xyz"));
    }

    rogue.shutdown().await;
    seed.shutdown().await;
}

#[tokio::test]
async fn test_revoked_peer_rpc_emits_warn_with_peer_id() {
    use super::rejection_log_tests::WarnCaptureSubscriber;

    let capture = WarnCaptureSubscriber::default();
    let _guard = tracing::subscriber::set_default(capture.clone());

    let seed = start().await;
    let worker = start().await;
    let worker_id = worker.local_peer_id().clone();

    join(&worker, &seed, LayerRange { start: 0, end: 16 }).await;
    seed.registry().revoke_peer(&worker_id);

    let err = worker
        .claim_layers(seed.local_peer_id(), 1024, 0, ExecutionMode::TensorSlice)
        .await;
    assert!(err.is_err(), "revoked peer ClaimLayers should be rejected");
    tokio::time::sleep(Duration::from_millis(50)).await;

    let matching: Vec<_> = capture
        .events()
        .into_iter()
        .filter(|e| {
            e.fields.get("peer_id").map(String::as_str) == Some(worker_id.as_str())
                && e.fields.get("stage").map(String::as_str) == Some("rpc_allowlist")
        })
        .collect();
    assert_eq!(
        matching.len(),
        1,
        "expected 1 rpc_allowlist WARN for revoked peer, got: {matching:?}"
    );
    assert_eq!(
        matching[0].fields.get("reason").map(String::as_str),
        Some("peer_revoked")
    );

    worker.shutdown().await;
    seed.shutdown().await;
}

#[tokio::test]
async fn test_disallowed_lan_beacon_emits_single_warn_not_flood() {
    use super::lan_dns::LanBeacon;
    use super::rejection_log_tests::WarnCaptureSubscriber;

    let capture = WarnCaptureSubscriber::default();
    let _guard = tracing::subscriber::set_default(capture.clone());

    let port = free_udp_port();
    let mut cfg = fast_cfg();
    cfg.lan_discovery = true;
    cfg.lan_discovery_port = port;
    cfg.lan_discovery_interval = Duration::from_secs(60);
    cfg.allowlist = Some(AllowlistConfig {
        peers: HashSet::new(),
        file_path: None,
        reload_interval: Duration::from_secs(60),
    });
    let seed = start_with(cfg).await;
    seed.set_local_capability(capability(
        seed.local_peer_id(),
        LayerRange { start: 0, end: 16 },
    ));
    tokio::time::sleep(Duration::from_millis(50)).await;

    let rogue_id = "deadbeef".repeat(8);
    let beacon = LanBeacon {
        peer_id: rogue_id.clone(),
        listen_port: 7777,
        wire_version: protocol::serialization::WIRE_VERSION,
        vocab_fingerprint: 0,
        timestamp_ms: super::now_unix_ms(),
        nonce: 1,
        admission_tag_hex: None,
    }
    .encode();

    let sock = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    let target = SocketAddr::from(([127, 0, 0, 1], port));
    for _ in 0..4 {
        sock.send_to(beacon.as_bytes(), target).unwrap();
    }
    tokio::time::sleep(Duration::from_millis(100)).await;

    let matching: Vec<_> = capture
        .events()
        .into_iter()
        .filter(|e| {
            e.fields.get("peer_id").map(String::as_str) == Some(rogue_id.as_str())
                && e.fields.get("stage").map(String::as_str) == Some("lan_beacon")
        })
        .collect();
    assert_eq!(
        matching.len(),
        1,
        "expected 4 disallowed LAN beacons to emit 1 rate-limited WARN, got: {matching:?}"
    );
    assert_eq!(
        matching[0].fields.get("reason").map(String::as_str),
        Some("peer_not_in_allowlist")
    );
    assert!(
        matching[0]
            .fields
            .get("remote_addr")
            .is_some_and(|a| a.starts_with("127.0.0.1:")),
        "expected remote_addr on LAN beacon WARN, got: {:?}",
        matching[0].fields
    );

    seed.shutdown().await;
}

#[tokio::test]
async fn quic_claim_layers_separates_vram_and_cpu_workers() {
    let mut seed_cfg = fast_cfg();
    seed_cfg.plan = LayerPlan {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 8,
        ..LayerPlan::default()
    };
    let seed = start_with(seed_cfg).await;
    let seed_id = seed.local_peer_id().clone();

    let cpu_worker = start().await;
    cpu_worker
        .connect_bootstrap(&seed_addr(&seed))
        .await
        .unwrap();
    let cpu_claim = cpu_worker
        .claim_layers(&seed_id, 7168, 0, ExecutionMode::TensorSlice)
        .await
        .unwrap();
    assert_eq!(cpu_claim.range, Some(LayerRange { start: 0, end: 8 }));

    // GPU worker supersedes CPU-only [0, 8) and expands past default max_slice_layers=8.
    let gpu0 = start().await;
    gpu0.connect_bootstrap(&seed_addr(&seed)).await.unwrap();
    let gpu0_claim = gpu0
        .claim_layers(&seed_id, 16384, 12 * 512, ExecutionMode::TensorSlice)
        .await
        .unwrap();
    assert_eq!(gpu0_claim.range, Some(LayerRange { start: 0, end: 12 }));

    let gpu1 = start().await;
    gpu1.connect_bootstrap(&seed_addr(&seed)).await.unwrap();
    let gpu1_claim = gpu1
        .claim_layers(&seed_id, 16384, 16 * 512, ExecutionMode::TensorSlice)
        .await
        .unwrap();
    assert_eq!(gpu1_claim.range, Some(LayerRange { start: 12, end: 28 }));

    gpu1.shutdown().await;
    gpu0.shutdown().await;
    cpu_worker.shutdown().await;
    seed.shutdown().await;
}

#[tokio::test]
async fn wire_quant_mismatch_fails_fast_at_peer_register() {
    let mut seed_cfg = fast_cfg();
    seed_cfg.wire_quant = Some(protocol::WireQuantMode::Fp16);
    let seed = start_with(seed_cfg).await;
    let seed_id = seed.local_peer_id().clone();
    seed.set_local_capability(capability(&seed_id, LayerRange { start: 0, end: 8 }));

    let mut worker_cfg = fast_cfg();
    worker_cfg.wire_quant = Some(protocol::WireQuantMode::Int8);
    let worker = start_with(worker_cfg).await;
    let worker_id = worker.local_peer_id().clone();
    worker.set_local_capability(capability(&worker_id, LayerRange { start: 8, end: 16 }));

    worker.connect_bootstrap(&seed_addr(&seed)).await.unwrap();
    let err = worker
        .register_with(&seed_id)
        .await
        .expect_err("aswt-int8 worker joining fp16 seed must fail fast at PeerRegister");
    let msg = err.to_string();
    assert!(
        msg.contains("wire_quant policy mismatch")
            && msg.contains("fp16")
            && msg.contains("aswt-int8"),
        "unexpected mismatch error: {msg}"
    );

    worker.shutdown().await;
    seed.shutdown().await;
}
