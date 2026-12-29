//! Integration tests for live `PeerCertVerifier` allowlist hot-reloading,
//! persistent peer revocation (`revoked-peers.txt`), and time-bounded signed invites.

use async_trait::async_trait;
use control_plane::{
    sign_swarm_invite, AdmissionConfig, AllowlistConfig, ControlPlaneNetwork, NetworkConfig,
    RequestHandler, REVOKED_PEERS_FILENAME,
};
use protocol::{ExecutionMode, LayerRange, Message, PeerCapability, PeerId, Ping, RpcErrorCode};
use std::collections::HashSet;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

struct Unsupported;

#[async_trait]
impl RequestHandler for Unsupported {
    async fn handle(&self, _from: &PeerId, _request: Message) -> Message {
        Message::error(RpcErrorCode::Unsupported, "no data plane in this test")
    }
}

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "harmony_cp_acl_{tag}_{}_{nanos}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn capability(id: &str, range: LayerRange) -> PeerCapability {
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

fn fast_cfg() -> NetworkConfig {
    NetworkConfig {
        listen_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
        ping_interval: Duration::from_millis(5_000),
        heartbeat_interval: Duration::from_millis(50),
        stale_after: Duration::from_millis(600),
        ..NetworkConfig::default()
    }
}

async fn wait_until(desc: &str, mut cond: impl FnMut() -> bool) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while !cond() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for: {desc}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn live_allowlist_reload_accepts_added_peer_and_rejects_removed_peer_at_tls() {
    let dir = temp_dir("allowlist_reload");
    let allowlist_path = dir.join("allowed-peers.txt");
    let initial_peer = "a".repeat(64);
    std::fs::write(&allowlist_path, format!("{initial_peer}\n")).expect("write initial allowlist");

    let mut seed_cfg = fast_cfg();
    seed_cfg.allowlist = Some(AllowlistConfig {
        peers: HashSet::new(),
        file_path: Some(allowlist_path.clone()),
        reload_interval: Duration::from_millis(50),
    });
    let seed = ControlPlaneNetwork::start(seed_cfg, Arc::new(Unsupported))
        .await
        .expect("start seed");
    let seed_addr = seed.local_addr().expect("seed addr");
    let seed_id = seed.local_peer_id().clone();

    let worker = ControlPlaneNetwork::start(fast_cfg(), Arc::new(Unsupported))
        .await
        .expect("start worker");
    let worker_id = worker.local_peer_id().clone();

    // 1. Before worker is added to allowed-peers.txt, TLS / RPC fails and worker is not connected.
    let probe_before = worker.transport().connect(seed_addr, Some(&seed_id)).await;
    if probe_before.is_ok() {
        let ping_res = worker
            .transport()
            .request(&seed_id, &Message::Ping(Ping { nonce: 1 }))
            .await;
        assert!(
            ping_res.is_err(),
            "unlisted peer must be rejected at TLS handshake"
        );
    }
    assert!(!seed.transport().is_connected(&worker_id));

    // 2. Append worker's PeerId to allowed-peers.txt on disk without restarting `seed`.
    std::fs::write(&allowlist_path, format!("{initial_peer}\n{worker_id}\n"))
        .expect("append worker to allowlist");
    wait_until("seed reloads allowed-peers.txt to include worker", || {
        seed.registry().is_allowed_peer(&worker_id)
    })
    .await;

    // Fresh worker dial + registration succeeds immediately without server restart!
    worker
        .connect_bootstrap(&format!("{seed_id}@{seed_addr}"))
        .await
        .expect("dial succeeds after live allowlist reload");
    worker.set_local_capability(capability(&worker_id, LayerRange { start: 0, end: 16 }));
    worker.enable_local_hosting().expect("local host");
    worker
        .register_with_bootstrap()
        .await
        .expect("registration succeeds after live allowlist reload");
    assert!(seed.registry().contains(&worker_id));
    assert!(seed.transport().is_connected(&worker_id));

    // 3. Remove worker from allowed-peers.txt -> immediate disconnect, eviction, and TLS rejection.
    std::fs::write(&allowlist_path, format!("{initial_peer}\n"))
        .expect("remove worker from allowlist");
    wait_until(
        "seed disconnects and evicts removed peer after reload",
        || {
            !seed.registry().is_allowed_peer(&worker_id)
                && !seed.registry().contains(&worker_id)
                && !seed.transport().is_connected(&worker_id)
        },
    )
    .await;

    let probe_after = worker.transport().connect(seed_addr, Some(&seed_id)).await;
    if probe_after.is_ok() {
        assert!(
            worker
                .transport()
                .request(&seed_id, &Message::Ping(Ping { nonce: 2 }))
                .await
                .is_err(),
            "removed peer must be rejected at TLS handshake"
        );
    }
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!seed.transport().is_connected(&worker_id));

    worker.shutdown().await;
    seed.shutdown().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn revoke_peer_disconnects_persists_denylist_and_blocks_tls_across_restarts() {
    let dir = temp_dir("revoke_persist");
    let revoked_file = dir.join(REVOKED_PEERS_FILENAME);

    let mut seed_cfg = fast_cfg();
    seed_cfg.transport.identity_dir = Some(dir.clone());
    seed_cfg.revoked_peers_file = Some(revoked_file.clone());
    seed_cfg.admission = Some(AdmissionConfig::from_secret(
        "cluster-secret-for-revoke-test",
    ));
    let seed = ControlPlaneNetwork::start(seed_cfg, Arc::new(Unsupported))
        .await
        .expect("start seed");
    let seed_addr = seed.local_addr().expect("seed addr");
    let seed_id = seed.local_peer_id().clone();

    let mut worker_cfg = fast_cfg();
    worker_cfg.admission = Some(AdmissionConfig::from_secret(
        "cluster-secret-for-revoke-test",
    ));
    let worker = ControlPlaneNetwork::start(worker_cfg, Arc::new(Unsupported))
        .await
        .expect("start worker");
    let worker_id = worker.local_peer_id().clone();

    worker
        .connect_bootstrap(&format!("{seed_id}@{seed_addr}"))
        .await
        .expect("worker connects");
    worker.set_local_capability(capability(&worker_id, LayerRange { start: 0, end: 16 }));
    worker.enable_local_hosting().expect("enable local");
    worker
        .register_with_bootstrap()
        .await
        .expect("worker registers");
    assert!(seed.registry().contains(&worker_id));
    assert!(seed.transport().is_connected(&worker_id));

    assert!(seed.revoke_peer(&worker_id).expect("revoke active peer"));
    assert!(!seed.registry().contains(&worker_id));
    assert!(!seed.transport().is_connected(&worker_id));
    assert!(revoked_file.is_file());
    let persisted = std::fs::read_to_string(&revoked_file).expect("read revoked-peers.txt");
    assert!(persisted.contains(&worker_id));

    assert!(!seed.revoke_peer(&worker_id).expect("idempotent revoke"));

    let dial = worker.transport().connect(seed_addr, Some(&seed_id)).await;
    if dial.is_ok() {
        assert!(worker
            .transport()
            .request(&seed_id, &Message::Ping(Ping { nonce: 9 }))
            .await
            .is_err());
    }
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!seed.transport().is_connected(&worker_id));

    seed.shutdown().await;

    let mut seed2_cfg = fast_cfg();
    seed2_cfg.transport.identity_dir = Some(dir.clone());
    seed2_cfg.revoked_peers_file = Some(revoked_file.clone());
    seed2_cfg.admission = Some(AdmissionConfig::from_secret(
        "cluster-secret-for-revoke-test",
    ));
    let seed2 = ControlPlaneNetwork::start(seed2_cfg, Arc::new(Unsupported))
        .await
        .expect("restart seed");
    let seed2_addr = seed2.local_addr().expect("seed2 addr");
    assert_eq!(seed2.local_peer_id(), &seed_id);
    assert!(seed2.registry().is_revoked_peer(&worker_id));

    let dial2 = worker.transport().connect(seed2_addr, Some(&seed_id)).await;
    if dial2.is_ok() {
        assert!(worker
            .transport()
            .request(seed2.local_peer_id(), &Message::Ping(Ping { nonce: 10 }))
            .await
            .is_err());
    }
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!seed2.transport().is_connected(&worker_id));

    worker.shutdown().await;
    seed2.shutdown().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn signed_expiring_invite_admits_valid_invite_and_rejects_expired_or_tampered() {
    let cluster_secret = "master-cluster-secret-never-shared-in-invite";
    let master_admission = AdmissionConfig::from_secret(cluster_secret);

    let mut seed_cfg = fast_cfg();
    seed_cfg.admission = Some(master_admission.clone());
    let seed = ControlPlaneNetwork::start(seed_cfg, Arc::new(Unsupported))
        .await
        .expect("start seed");
    let seed_addr = seed.local_addr().expect("seed addr");
    let seed_id = seed.local_peer_id().clone();

    let now_sec = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_secs();

    let valid_exp = now_sec + 3600;
    let valid_sig = sign_swarm_invite(&master_admission.secret_key, valid_exp);
    let mut valid_cfg = fast_cfg();
    valid_cfg.admission = Some(AdmissionConfig::from_invite_sig(&valid_sig).expect("valid sig"));
    valid_cfg.invite_exp_sec = Some(valid_exp);
    let valid_worker = ControlPlaneNetwork::start(valid_cfg, Arc::new(Unsupported))
        .await
        .expect("start valid invite worker");
    valid_worker
        .connect_bootstrap(&format!("{seed_id}@{seed_addr}"))
        .await
        .expect("connect with valid invite");
    valid_worker.set_local_capability(capability(
        valid_worker.local_peer_id(),
        LayerRange { start: 0, end: 16 },
    ));
    valid_worker
        .register_with_bootstrap()
        .await
        .expect("valid expiring invite must register and verify mutual RegisterAck");
    assert!(seed.registry().contains(valid_worker.local_peer_id()));

    let expired_exp = now_sec.saturating_sub(60);
    let expired_sig = sign_swarm_invite(&master_admission.secret_key, expired_exp);
    let mut expired_cfg = fast_cfg();
    expired_cfg.admission =
        Some(AdmissionConfig::from_invite_sig(&expired_sig).expect("valid hex sig"));
    expired_cfg.invite_exp_sec = Some(expired_exp);
    let expired_worker = ControlPlaneNetwork::start(expired_cfg, Arc::new(Unsupported))
        .await
        .expect("start expired invite worker");
    expired_worker
        .connect_bootstrap(&format!("{seed_id}@{seed_addr}"))
        .await
        .expect("connect transport");
    expired_worker.set_local_capability(capability(
        expired_worker.local_peer_id(),
        LayerRange { start: 16, end: 24 },
    ));
    let exp_err = expired_worker
        .register_with_bootstrap()
        .await
        .expect_err("expired invite must be rejected");
    assert!(exp_err.to_string().contains("expired"), "{exp_err}");

    let mut tampered_cfg = fast_cfg();
    tampered_cfg.admission = Some(AdmissionConfig::from_invite_sig(&valid_sig).expect("sig"));
    tampered_cfg.invite_exp_sec = Some(valid_exp + 7200);
    let tampered_worker = ControlPlaneNetwork::start(tampered_cfg, Arc::new(Unsupported))
        .await
        .expect("start tampered invite worker");
    tampered_worker
        .connect_bootstrap(&format!("{seed_id}@{seed_addr}"))
        .await
        .expect("connect transport");
    tampered_worker.set_local_capability(capability(
        tampered_worker.local_peer_id(),
        LayerRange { start: 24, end: 32 },
    ));
    let tamp_err = tampered_worker
        .register_with_bootstrap()
        .await
        .expect_err("tampered invite exp must be rejected");
    assert!(tamp_err.to_string().contains("mismatch"), "{tamp_err}");

    tampered_worker.shutdown().await;
    expired_worker.shutdown().await;
    valid_worker.shutdown().await;
    seed.shutdown().await;
}
