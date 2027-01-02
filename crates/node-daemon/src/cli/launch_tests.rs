use super::*;
use axum::routing::get;
use axum::Router;
use std::time::Duration;

#[test]
fn dashboard_and_healthz_urls_normalize_wildcard_hosts() {
    assert_eq!(
        build_dashboard_url("0.0.0.0:8787"),
        "http://127.0.0.1:8787/dashboard"
    );
    assert_eq!(
        build_dashboard_url("127.0.0.1:9000"),
        "http://127.0.0.1:9000/dashboard"
    );
    assert_eq!(
        build_dashboard_url("[::]:8787"),
        "http://127.0.0.1:8787/dashboard"
    );
    assert_eq!(
        build_healthz_url("0.0.0.0:8787"),
        "http://127.0.0.1:8787/healthz"
    );
    assert_eq!(
        build_dashboard_url_with_tls("0.0.0.0:8787", true),
        "https://127.0.0.1:8787/dashboard"
    );
    assert_eq!(
        build_http_base_url_with_tls("0.0.0.0:8443", true),
        "https://127.0.0.1:8443"
    );
    assert_eq!(
        build_http_base_url_with_tls("127.0.0.1:8787", false),
        "http://127.0.0.1:8787"
    );
}

#[test]
fn ready_banner_includes_dashboard_and_copyable_join_uri() {
    let uri = format!(
        "swarm://{}@192.168.1.42:7777?token=deadbeef",
        "a".repeat(64)
    );
    let banner = format_ready_banner(
        "http://127.0.0.1:8787/dashboard",
        Some(&uri),
        "0.0.0.0:7777",
    );
    assert!(banner.contains("http://127.0.0.1:8787/dashboard"));
    assert!(banner.contains(&uri));
    assert!(banner.contains("0.0.0.0:7777"));

    let gw_only = format_ready_banner("http://127.0.0.1:8787/dashboard", None, "0.0.0.0:7777");
    assert!(gw_only.contains("http://127.0.0.1:8787/dashboard"));
    assert!(!gw_only.contains("swarm://"));
    assert!(!gw_only.contains("API Token:"));

    let with_token = format_ready_banner_with_token(
        "http://127.0.0.1:8787/dashboard",
        Some("deadbeef01234567"),
        None,
        "0.0.0.0:7777",
    );
    let lines: Vec<&str> = with_token.lines().collect();
    let dash_idx = lines
        .iter()
        .position(|l| *l == "Dashboard: http://127.0.0.1:8787/dashboard")
        .expect("dashboard line");
    assert_eq!(
        lines.get(dash_idx + 1),
        Some(&"API Token: deadbeef01234567")
    );
    assert!(with_token.contains(ONE_TIME_REVEAL_NOTICE));

    let redacted = format_ready_banner_with_credentials(
        "http://127.0.0.1:8787/dashboard",
        BannerCredentials {
            api_token: Some("0123456789abcdef7788"),
            cluster_secret: Some("supersecret9999"),
            join_uri: Some("swarm://peer@192.168.1.2:7777?token=supersecret9999"),
            reveal_secrets: false,
        },
        "0.0.0.0:7777",
    );
    assert!(!redacted.contains("0123456789abcdef7788"));
    assert!(!redacted.contains("supersecret9999"));
    assert!(redacted
        .contains("API Token: ••••••••7788 (already revealed; run --rotate-token to regenerate)"));
    assert!(redacted.contains(
        "Cluster Secret: ••••••••9999 (already revealed; run --rotate-all-secrets to regenerate)"
    ));
    assert!(redacted.contains("?token=••••••••9999"));
}

#[test]
fn export_credentials_file_writes_env_and_json_formats() {
    let dir = std::env::temp_dir().join(format!("harmony_export_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let env_path = dir.join("creds.env");
    let json_path = dir.join("creds.json");

    export_credentials_file(
        &env_path,
        "tok123",
        Some("cs456"),
        Some("swarm://p@127.0.0.1:7777?token=cs456"),
        "peer1",
        "http://127.0.0.1:8787",
    )
    .unwrap();
    let env_text = std::fs::read_to_string(&env_path).unwrap();
    assert!(env_text.contains("HARMONY_API_KEY=tok123"));
    assert!(env_text.contains("HARMONY_GATEWAY_URL=http://127.0.0.1:8787"));
    assert!(env_text.contains("HARMONY_CLUSTER_SECRET=cs456"));
    assert!(env_text.contains("HARMONY_JOIN_URI=swarm://p@127.0.0.1:7777?token=cs456"));

    export_credentials_file(
        &json_path,
        "tok123",
        Some("cs456"),
        Some("swarm://p@127.0.0.1:7777?token=cs456"),
        "peer1",
        "http://127.0.0.1:8787",
    )
    .unwrap();
    let json_val: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_path).unwrap()).unwrap();
    assert_eq!(json_val["api_key"], "tok123");
    assert_eq!(json_val["peer_id"], "peer1");
    assert_eq!(json_val["gateway_url"], "http://127.0.0.1:8787");
    assert!(!dir.join("creds.env.part").exists());
    assert!(!dir.join("creds.json.part").exists());

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for path in [&env_path, &json_path] {
            let mode = std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "{} must have 0600 permissions", path.display());
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn browser_command_matches_target_os() {
    let (prog, args) = browser_command_for_os("http://127.0.0.1:8787/dashboard");
    #[cfg(target_os = "windows")]
    {
        assert_eq!(prog, "rundll32");
        assert_eq!(
            args,
            vec![
                "url.dll,FileProtocolHandler".to_string(),
                "http://127.0.0.1:8787/dashboard".to_string()
            ]
        );
    }
    #[cfg(target_os = "macos")]
    {
        assert_eq!(prog, "open");
        assert_eq!(args, vec!["http://127.0.0.1:8787/dashboard".to_string()]);
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        assert_eq!(prog, "xdg-open");
        assert_eq!(args, vec!["http://127.0.0.1:8787/dashboard".to_string()]);
    }
}

#[tokio::test]
async fn wait_for_healthz_detects_ready_http_server() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = Router::new().route("/healthz", get(|| async { "ok" }));
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    assert!(wait_for_healthz(&addr.to_string(), Duration::from_secs(2)).await);
    server.abort();
}

#[tokio::test]
async fn wait_for_healthz_returns_false_on_timeout() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    assert!(!wait_for_healthz(&addr.to_string(), Duration::from_millis(120)).await);
}

#[test]
fn active_local_swarm_detection_identifies_occupied_port_and_isolates_data_dir() {
    use crate::cli::swarm_config::{
        ensure_cluster_secret, resolve_identity_for_port, ModelSourceConfig, SavedSwarmConfig,
        SwarmRole, WizardResourcePreset,
    };
    use std::net::UdpSocket;

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "harmony_launch_collision_{}_{nanos}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&dir);

    let occupied = UdpSocket::bind("0.0.0.0:0").unwrap();
    let busy_port = occupied.local_addr().unwrap().port();
    assert!(is_udp_port_in_use(occupied.local_addr().unwrap()));

    let (secret_path, _) = ensure_cluster_secret(&dir).unwrap();
    let (id_path, seed_peer_id) = resolve_identity_for_port(&dir, 7777).unwrap();

    let saved = SavedSwarmConfig {
        schema_version: 1,
        role: SwarmRole::GatewayWorker,
        listen_addr: format!("0.0.0.0:{busy_port}"),
        http_listen_addr: "127.0.0.1:8787".to_string(),
        identity_file: id_path,
        cluster_secret_file: secret_path.clone(),
        bootstrap_peers: Vec::new(),
        model_source: ModelSourceConfig::HuggingFace {
            repo_id: "Qwen/Qwen2.5-1.5B-Instruct".to_string(),
        },
        layers: "auto".to_string(),
        resource_preset: WizardResourcePreset::Balanced,
        contribute_ram_gb: 8.0,
        contribute_vram_gb: 0.0,
        air_gapped: false,
        wire_quant: None,
        mtu_upper_bound: None,
        spillover_policy: None,
        kv_quant: None,
        vram_budget_mb: None,
        moe_cpu_repack: None,
        gpu_keepalive: None,
        updated_at_unix_ms: 1_700_000_000_000,
    };

    let active = detect_active_local_swarm_seed(&saved)
        .unwrap()
        .expect("occupied saved port must detect active local swarm");
    assert_eq!(active.occupied_port, busy_port);
    assert!(active.next_port > busy_port);
    assert_eq!(
        active.bootstrap_peer,
        format!("{seed_peer_id}@127.0.0.1:{busy_port}")
    );
    assert_eq!(active.cluster_secret_file, secret_path);

    assert_eq!(
        isolated_worker_data_dir(&dir, active.next_port),
        dir.join("nodes").join(format!("port-{}", active.next_port))
    );

    drop(occupied);
    assert!(!is_udp_port_in_use(
        format!("0.0.0.0:{busy_port}").parse().unwrap()
    ));
    assert!(detect_active_local_swarm_seed(&saved).unwrap().is_none());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn all_14_harmony_frames_have_uniform_10_rows_and_exact_canvas_width() {
    assert_eq!(HARMONY_FRAMES.len(), HARMONY_FRAME_COUNT);
    assert_eq!(HARMONY_FRAME_COUNT, 14);
    assert_eq!(DEFAULT_HARMONY_FRAME_DELAY, Duration::from_millis(100));

    for (idx, frame) in HARMONY_FRAMES.iter().enumerate() {
        let lines: Vec<&str> = frame.lines().collect();
        assert_eq!(
            lines.len(),
            HARMONY_FRAME_HEIGHT,
            "frame {idx} expected {HARMONY_FRAME_HEIGHT} lines, got {}",
            lines.len()
        );
        for (row, line) in lines.iter().enumerate() {
            assert_eq!(
                display_columns(line),
                CANVAS_WIDTH,
                "frame {idx} row {row} width mismatch: '{line}'"
            );
        }
    }

    let final_frame = HARMONY_FRAMES.last().unwrap();
    for required in [
        "[LAPTOP]",
        "[DESKTOP]",
        "[MINI-PC]",
        "[GPU-NODE]",
        "[0..14]",
        "[14..28]",
        "━━◈━━",
        "HARMONY SOVEREIGN",
        "Nodes Unified · QUIC mTLS Mesh · Federated Local RAG",
    ] {
        assert!(
            final_frame.contains(required),
            "final frame missing '{required}'"
        );
    }
}

#[test]
fn harmony_frames_center_cleanly_across_terminal_widths() {
    for (cols, expected_pad) in [(67usize, 0usize), (80, 6), (120, 26), (48, 0)] {
        for (idx, frame) in HARMONY_FRAMES.iter().enumerate() {
            for (row, line) in frame.lines().enumerate() {
                let centered = center_frame_line(line, cols);
                let leading_spaces = centered.bytes().take_while(|&b| b == b' ').count();
                assert_eq!(
                    leading_spaces, expected_pad,
                    "cols={cols} frame={idx} row={row} pad mismatch"
                );
                assert_eq!(
                    display_columns(&centered),
                    CANVAS_WIDTH + expected_pad,
                    "cols={cols} frame={idx} row={row} total width mismatch"
                );
                if cols > CANVAS_WIDTH {
                    assert!(
                        display_columns(&centered) < cols,
                        "line must stay strictly < terminal_cols ({cols}) to prevent autowrap"
                    );
                }
            }
        }
    }
}

#[test]
fn harmony_animation_predicate_and_static_vs_tty_rendering() {
    use std::sync::atomic::AtomicBool;

    assert!(should_animate_harmony(
        false,
        true,
        false,
        false,
        Duration::from_millis(100)
    ));
    assert!(!should_animate_harmony(
        true,
        true,
        false,
        false,
        Duration::from_millis(100)
    ));
    assert!(!should_animate_harmony(
        false,
        false,
        false,
        false,
        Duration::from_millis(100)
    ));
    assert!(!should_animate_harmony(
        false,
        true,
        true,
        false,
        Duration::from_millis(100)
    ));
    assert!(!should_animate_harmony(
        false,
        true,
        false,
        true,
        Duration::from_millis(100)
    ));

    // Static fallback writes 10 centered lines with zero cursor-hide/rewrite ANSI codes.
    let mut static_out = Vec::new();
    render_harmony_animation(
        &mut static_out,
        HarmonyAnimOptions {
            animate: false,
            frame_delay: Duration::ZERO,
            terminal_cols: 80,
        },
    )
    .unwrap();
    let static_text = String::from_utf8(static_out).unwrap();
    assert!(!static_text.contains("\x1b[?25l"));
    assert!(!static_text.contains("\x1b[10A"));
    assert_eq!(static_text.lines().count(), HARMONY_FRAME_HEIGHT);
    assert!(static_text
        .lines()
        .all(|l| l.starts_with("      ┌") || l.starts_with("      │") || l.starts_with("      └")));

    // Animated TTY playback hides cursor, rewrites 13 times, and restores cursor.
    let mut anim_out = Vec::new();
    render_harmony_animation(
        &mut anim_out,
        HarmonyAnimOptions {
            animate: true,
            frame_delay: Duration::from_nanos(1),
            terminal_cols: 100,
        },
    )
    .unwrap();
    let anim_text = String::from_utf8(anim_out).unwrap();
    assert!(anim_text.starts_with("\x1b[?25l"));
    assert!(anim_text.ends_with("\x1b[?25h"));
    assert_eq!(anim_text.matches("\x1b[10A").count(), 13);

    // Pre-cancelled playback still restores cursor cleanly via RAII guard.
    let cancelled = AtomicBool::new(true);
    let mut cancel_out = Vec::new();
    render_harmony_animation_with_cancel(
        &mut cancel_out,
        HarmonyAnimOptions {
            animate: true,
            frame_delay: Duration::from_nanos(1),
            terminal_cols: 80,
        },
        Some(&cancelled),
    )
    .unwrap();
    let cancel_text = String::from_utf8(cancel_out).unwrap();
    assert!(cancel_text.starts_with("\x1b[?25l"));
    assert!(cancel_text.ends_with("\x1b[?25h"));
}

#[tokio::test]
async fn wait_for_healthz_refuses_307_redirects() {
    use axum::http::{header::LOCATION, StatusCode};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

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
                "ok"
            }
        }),
    );
    let trap_server = tokio::spawn(async move {
        let _ = axum::serve(trap_listener, trap_app).await;
    });

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let loc = format!("http://{trap_addr}/exfil");
    let app = Router::new().route(
        "/healthz",
        get(move || {
            let loc = loc.clone();
            async move { (StatusCode::TEMPORARY_REDIRECT, [(LOCATION, loc)], "") }
        }),
    );
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    assert!(!wait_for_healthz(&addr.to_string(), Duration::from_millis(180)).await);
    assert_eq!(trap_hits.load(Ordering::SeqCst), 0);

    server.abort();
    trap_server.abort();
}

#[test]
fn resolve_dashboard_urls_handles_wildcard_lan_and_loopback_binds() {
    let lan_ip: IpAddr = "192.168.0.10".parse().unwrap();
    let urls = resolve_dashboard_urls("0.0.0.0:8787", Some(lan_ip), false);
    assert_eq!(
        urls.lan_url.as_deref(),
        Some("http://192.168.0.10:8787/dashboard")
    );
    assert_eq!(urls.loopback_url, "http://127.0.0.1:8787/dashboard");
    assert!(urls.ssh_forward_hint);
    assert!(urls.plaintext_lan_warning.is_some());

    let banner = format_ready_banner_with_urls(&urls, BannerCredentials::default(), "0.0.0.0:7777");
    assert!(banner.contains("Dashboard (LAN):  http://192.168.0.10:8787/dashboard"));
    assert!(banner.contains("Dashboard (SSH):  http://127.0.0.1:8787/dashboard"));
    assert!(banner.contains("unencrypted on the LAN"));

    // TLS enabled suppresses the plaintext HTTP warning.
    let tls_urls = resolve_dashboard_urls("0.0.0.0:8787", Some(lan_ip), true);
    assert_eq!(
        tls_urls.lan_url.as_deref(),
        Some("https://192.168.0.10:8787/dashboard")
    );
    assert!(tls_urls.plaintext_lan_warning.is_none());

    // Explicit loopback bind omits LAN URL and LAN warning.
    let lo_urls = resolve_dashboard_urls("127.0.0.1:8787", Some(lan_ip), false);
    assert!(lo_urls.lan_url.is_none());
    assert_eq!(lo_urls.loopback_url, "http://127.0.0.1:8787/dashboard");
    assert!(!lo_urls.ssh_forward_hint);
    assert!(lo_urls.plaintext_lan_warning.is_none());
    let lo_banner =
        format_ready_banner_with_urls(&lo_urls, BannerCredentials::default(), "127.0.0.1:7777");
    assert!(lo_banner.contains("Dashboard: http://127.0.0.1:8787/dashboard"));
    assert!(!lo_banner.contains("unencrypted on the LAN"));
}
