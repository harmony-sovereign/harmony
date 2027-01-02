//! End-to-end multi-node tests verifying mandatory 256-bit shared-key cluster admission,
//! `--join` Join URI parsing, one-time secret redaction, and rejection of unauthenticated
//! or mismatched worker nodes.

use clap::Parser;
use node_daemon::cli::{CliArgs, Config, NodeMode};
use node_daemon::orchestrator::scanner::{
    load_cluster_secret_from_profile, load_credentials_revealed, mark_credentials_revealed,
};
use node_daemon::Orchestrator;
use std::net::TcpListener;
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const TOTAL_LAYERS: u16 = 32;

fn free_addr() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind port");
    listener.local_addr().expect("local addr").to_string()
}

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "harmony_cluster_adm_{tag}_{}_{nanos}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[tokio::test]
async fn seed_auto_generates_256_bit_key_admits_2nd_and_3rd_nodes_and_rejects_missing_or_wrong_keys(
) {
    let seed_dir = temp_dir("seed");
    let w2_dir = temp_dir("w2");
    let w3_dir = temp_dir("w3");
    let bad_dir = temp_dir("bad");
    let missing_dir = temp_dir("missing");

    // 1. Seed/gateway node starts with probe_environment: true and no explicit HARMONY_CLUSTER_SECRET.
    let http_addr = free_addr();
    let seed = Orchestrator::start(Config {
        mode: NodeMode::Hybrid,
        layers: Some((0, 16)),
        total_layers: Some(TOTAL_LAYERS),
        listen_addr: "127.0.0.1:0".into(),
        serve_http: true,
        http_listen_addr: http_addr.clone(),
        data_dir: Some(seed_dir.clone()),
        // 32 MB per layer keeps the 8-layer auto slices inside the default RAM
        // pledge regardless of how much RAM the host happens to advertise.
        layer_mem_mb: 32,
        probe_environment: true,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("start seed");

    let secret = seed
        .cluster_secret()
        .expect("seed must auto-generate 256-bit cluster secret")
        .to_string();
    assert_eq!(secret.len(), 64);
    assert!(secret.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(
        load_cluster_secret_from_profile(&seed_dir)
            .expect("load profile secret")
            .as_deref(),
        Some(secret.as_str())
    );
    assert!(seed.initial_credentials_reveal());

    let join_uri = seed.join_uri().expect("seed must expose Join URI");
    assert!(join_uri.starts_with("swarm://"));
    assert!(join_uri.contains(&format!("?token={secret}")));

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(seed_dir.join("node-profile.json"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
    }

    // Wait for HTTP gateway and verify one-time reveal includes cluster_secret, then ack redacts it.
    let client = reqwest::Client::new();
    let base_url = format!("http://{http_addr}");
    for _ in 0..80 {
        if client
            .get(format!("{base_url}/healthz"))
            .send()
            .await
            .is_ok_and(|r| r.status().is_success())
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let api_key = seed.api_key().expect("api key").to_string();
    let reveal_json: serde_json::Value = client
        .post(format!("{base_url}/v1/swarm/credentials/reveal"))
        .bearer_auth(&api_key)
        .send()
        .await
        .expect("reveal")
        .json()
        .await
        .expect("reveal json");
    assert_eq!(
        reveal_json["cluster_secret"].as_str(),
        Some(secret.as_str())
    );
    assert_eq!(reveal_json["join_uri"].as_str(), Some(join_uri.as_str()));

    let ack = client
        .post(format!("{base_url}/v1/swarm/credentials/ack"))
        .bearer_auth(&api_key)
        .send()
        .await
        .expect("ack");
    assert_eq!(ack.status(), reqwest::StatusCode::OK);
    assert!(load_credentials_revealed(&seed_dir).unwrap());

    let status_json: serde_json::Value = client
        .get(format!("{base_url}/v1/swarm/status?format=json"))
        .bearer_auth(&api_key)
        .send()
        .await
        .expect("status")
        .json()
        .await
        .expect("status json");
    assert!(!serde_json::to_string(&status_json)
        .unwrap()
        .contains(&secret));
    assert_eq!(
        status_json["credentials"]["has_cluster_secret"].as_bool(),
        Some(true)
    );
    // 2. 2nd node joins via `--join <Join_URI>` CLI flag -> admitted and assigned 16..24.
    let w2_args = CliArgs::try_parse_from([
        "harmony",
        "--data-dir",
        w2_dir.to_str().unwrap(),
        "--listen-addr",
        "127.0.0.1:0",
        "--layers",
        "auto",
        "--total-layers",
        "32",
        "--layer-mem-mb",
        "32",
        "--join",
        &join_uri,
        "contribute",
    ])
    .expect("parse --join args");
    let mut w2_cfg = Config::from(w2_args);
    w2_cfg.probe_environment = true;
    w2_cfg.lan_discovery = false;
    let w2 = Orchestrator::start(w2_cfg)
        .await
        .expect("2nd node with matching Join URI must join");
    assert_eq!(
        w2.assigned_layers(),
        Some(protocol::LayerRange { start: 16, end: 24 })
    );

    // 3. 3rd node joins with matching `--cluster-secret` -> admitted and assigned 24..32.
    let seed_spec = format!("{}@{}", seed.peer_id(), seed.local_addr().unwrap());
    let w3 = Orchestrator::start(Config {
        mode: NodeMode::SwarmNode,
        auto_assign_layers: true,
        total_layers: Some(TOTAL_LAYERS),
        listen_addr: "127.0.0.1:0".into(),
        bootstrap_peers: vec![seed_spec.clone()],
        cluster_secret: Some(secret.clone().into()),
        layer_mem_mb: 32,
        data_dir: Some(w3_dir.clone()),
        probe_environment: true,
        ..Config::default()
    })
    .await
    .expect("3rd node with matching cluster secret must join");
    assert_eq!(
        w3.assigned_layers(),
        Some(protocol::LayerRange { start: 24, end: 32 })
    );

    // 4. Node without a key is rejected pre-dial with actionable instructions.
    let missing_err = Orchestrator::start(Config {
        mode: NodeMode::SwarmNode,
        auto_assign_layers: true,
        total_layers: Some(TOTAL_LAYERS),
        listen_addr: "127.0.0.1:0".into(),
        bootstrap_peers: vec![seed_spec.clone()],
        data_dir: Some(missing_dir.clone()),
        probe_environment: true,
        ..Config::default()
    })
    .await
    .err()
    .expect("joining without a cluster key must fail");
    assert!(
        missing_err.to_string().contains("cluster secret")
            && missing_err.to_string().contains("--join"),
        "unexpected error: {missing_err}"
    );

    // 5. Node with a wrong 256-bit key is rejected over QUIC with actionable mismatch message.
    let wrong_secret = "f".repeat(64);
    let bad_err = Orchestrator::start(Config {
        mode: NodeMode::SwarmNode,
        auto_assign_layers: true,
        total_layers: Some(TOTAL_LAYERS),
        listen_addr: "127.0.0.1:0".into(),
        bootstrap_peers: vec![seed_spec],
        cluster_secret: Some(wrong_secret.into()),
        data_dir: Some(bad_dir.clone()),
        probe_environment: true,
        ..Config::default()
    })
    .await
    .err()
    .expect("joining with mismatched cluster key must be rejected");
    assert!(
        bad_err
            .to_string()
            .contains("Join rejected: cluster key mismatch"),
        "unexpected error: {bad_err}"
    );

    w3.shutdown().await;
    w2.shutdown().await;
    seed.shutdown().await;

    // 6. Subsequent boot of seed keeps credentials_revealed = true and never re-reveals plaintext.
    let _ = mark_credentials_revealed(&seed_dir);
    let seed_reboot = Orchestrator::start(Config {
        mode: NodeMode::Hybrid,
        layers: Some((0, 16)),
        total_layers: Some(TOTAL_LAYERS),
        listen_addr: "127.0.0.1:0".into(),
        serve_http: true,
        http_listen_addr: free_addr(),
        data_dir: Some(seed_dir.clone()),
        probe_environment: true,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("reboot seed");
    assert_eq!(seed_reboot.cluster_secret(), Some(secret.as_str()));
    assert!(!seed_reboot.initial_credentials_reveal());
    seed_reboot.shutdown().await;

    // 7. Non-HTTP contribute seed also auto-generates and enforces a 256-bit key.
    let contrib_seed_dir = temp_dir("contrib_seed");
    let contrib_seed = Orchestrator::start(Config {
        mode: NodeMode::SwarmNode,
        layers: Some((0, 16)),
        total_layers: Some(TOTAL_LAYERS),
        listen_addr: "127.0.0.1:0".into(),
        serve_http: false,
        data_dir: Some(contrib_seed_dir.clone()),
        probe_environment: true,
        ..Config::default()
    })
    .await
    .expect("start non-http contribute seed");
    let contrib_secret = contrib_seed
        .cluster_secret()
        .expect("contribute seed must auto-generate 256-bit key")
        .to_string();
    assert_eq!(contrib_secret.len(), 64);
    assert!(contrib_seed.network().has_admission_control());
    contrib_seed.shutdown().await;

    // 8. HARMONY_ALLOW_UNAUTHENTICATED_SWARM=1 is strictly rejected.
    std::env::set_var("HARMONY_ALLOW_UNAUTHENTICATED_SWARM", "1");
    let bypass_err = Orchestrator::start(Config {
        mode: NodeMode::SwarmNode,
        layers: Some((0, 16)),
        total_layers: Some(TOTAL_LAYERS),
        listen_addr: "127.0.0.1:0".into(),
        probe_environment: true,
        ..Config::default()
    })
    .await
    .err()
    .expect("HARMONY_ALLOW_UNAUTHENTICATED_SWARM=1 must be rejected");
    std::env::remove_var("HARMONY_ALLOW_UNAUTHENTICATED_SWARM");
    assert!(
        bypass_err
            .to_string()
            .contains("HARMONY_ALLOW_UNAUTHENTICATED_SWARM is disabled"),
        "unexpected bypass error: {bypass_err}"
    );

    // 9. Expiring signed invite URI (`?exp=&sig=`) admits a temporary worker without sharing `cluster_secret`.
    let invite_seed_dir = temp_dir("invite_seed");
    let invite_worker_dir = temp_dir("invite_worker");
    let invite_seed = Orchestrator::start(Config {
        mode: NodeMode::Hybrid,
        layers: Some((0, 16)),
        total_layers: Some(TOTAL_LAYERS),
        listen_addr: "127.0.0.1:0".into(),
        data_dir: Some(invite_seed_dir.clone()),
        probe_environment: true,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("start invite seed");
    let invite_master_secret = invite_seed
        .cluster_secret()
        .expect("invite seed cluster secret")
        .to_string();
    let invite_seed_addr = invite_seed.local_addr().unwrap();
    let expiring_uri = node_daemon::cli::swarm_config::build_expiring_invite_uri(
        invite_seed.peer_id(),
        &invite_seed_addr.ip().to_string(),
        invite_seed_addr.port(),
        &invite_master_secret,
        3600,
    )
    .expect("build expiring invite")
    .format_swarm_uri();
    assert!(!expiring_uri.contains(&invite_master_secret));
    assert!(expiring_uri.contains("?exp="));
    assert!(expiring_uri.contains("&sig="));

    let invite_args = CliArgs::try_parse_from([
        "harmony",
        "--data-dir",
        invite_worker_dir.to_str().unwrap(),
        "--listen-addr",
        "127.0.0.1:0",
        "--layers",
        "auto",
        "--total-layers",
        "32",
        "--join",
        &expiring_uri,
        "contribute",
    ])
    .expect("parse expiring --join args");
    let mut invite_cfg = Config::from(invite_args);
    invite_cfg.probe_environment = false;
    invite_cfg.lan_discovery = false;
    let invite_worker = Orchestrator::start(invite_cfg)
        .await
        .expect("worker with valid expiring invite must join");
    assert!(invite_worker.cluster_secret().is_none());
    assert!(invite_seed
        .network()
        .registry()
        .contains(invite_worker.peer_id()));

    invite_worker.shutdown().await;
    invite_seed.shutdown().await;

    for dir in [
        seed_dir,
        w2_dir,
        w3_dir,
        bad_dir,
        missing_dir,
        contrib_seed_dir,
        invite_seed_dir,
        invite_worker_dir,
    ] {
        let _ = std::fs::remove_dir_all(dir);
    }
}
