//! Post-startup `/healthz` readiness polling, copyable join URI + dashboard
//! banner formatting, and safe cross-platform browser auto-launch.

pub use super::launch_anim::{
    center_frame_line, detect_terminal_columns, display_columns, enable_windows_vt,
    render_harmony_animation, render_harmony_animation_with_cancel, should_animate_harmony,
    HarmonyAnimOptions, CANVAS_WIDTH, DEFAULT_HARMONY_FRAME_DELAY, DEFAULT_TERMINAL_COLS,
    HARMONY_FRAMES, HARMONY_FRAME_COUNT, HARMONY_FRAME_HEIGHT,
};
use super::swarm_config::{probe_available_udp_port, SavedSwarmConfig, SwarmRole};
use crate::orchestrator::scanner::{
    mark_credentials_revealed, mask_secret_last4, write_profile_bytes_restricted,
};
use anyhow::{Context, Result};
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Metadata describing an active local swarm node occupying the saved UDP port.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveLocalSwarmSeed {
    pub occupied_port: u16,
    pub next_port: u16,
    pub bootstrap_peer: String,
    pub cluster_secret_file: PathBuf,
}

/// Return `true` when `addr` is already bound locally by another UDP listener.
pub fn is_udp_port_in_use(addr: SocketAddr) -> bool {
    probe_available_udp_port(addr.ip(), addr.port(), 0).is_err()
}

/// Resolve an isolated data directory (`<base_data_dir>/nodes/port-<PORT>`) for
/// co-located secondary workers so they never collide on `config.toml`, identity,
/// or Tantivy RAG files.
pub fn isolated_worker_data_dir(base_data_dir: &Path, port: u16) -> PathBuf {
    base_data_dir.join("nodes").join(format!("port-{port}"))
}

/// Detect whether `saved.listen_addr` is already bound by a running local swarm node,
/// returning the next free port and pre-filled `<SAVED_PEER_ID>@127.0.0.1:<PORT>` seed.
pub fn detect_active_local_swarm_seed(
    saved: &SavedSwarmConfig,
) -> Result<Option<ActiveLocalSwarmSeed>> {
    let Ok(sock) = saved.listen_addr.parse::<SocketAddr>() else {
        return Ok(None);
    };
    if !is_udp_port_in_use(sock) {
        return Ok(None);
    }
    let start_next = sock.port().saturating_add(1).max(1);
    let next_port = probe_available_udp_port(sock.ip(), start_next, 32)?;
    let bootstrap_peer = if saved.role == SwarmRole::WorkerOnly && !saved.bootstrap_peers.is_empty()
    {
        saved.bootstrap_peers[0].clone()
    } else {
        let peer_id = control_plane::load_or_create_identity_file(&saved.identity_file)
            .with_context(|| {
                format!(
                    "reading saved identity file {} for local swarm bootstrap",
                    saved.identity_file.display()
                )
            })?;
        format!("{peer_id}@127.0.0.1:{}", sock.port())
    };
    Ok(Some(ActiveLocalSwarmSeed {
        occupied_port: sock.port(),
        next_port,
        bootstrap_peer,
        cluster_secret_file: saved.cluster_secret_file.clone(),
    }))
}

fn normalize_http_connect_host_port(http_listen_addr: &str) -> String {
    let trimmed = http_listen_addr.trim();
    if let Ok(sock) = trimmed.parse::<SocketAddr>() {
        let host = if sock.ip().is_unspecified() {
            "127.0.0.1".to_string()
        } else {
            sock.ip().to_string()
        };
        return format!("{host}:{}", sock.port());
    }
    if let Some(rest) = trimmed.strip_prefix("0.0.0.0:") {
        return format!("127.0.0.1:{rest}");
    }
    if let Some(rest) = trimmed.strip_prefix("[::]:") {
        return format!("127.0.0.1:{rest}");
    }
    trimmed.to_string()
}

/// Build the local browser URL for the Web Dashboard (`/dashboard`), using `https://` when TLS is enabled.
pub fn build_dashboard_url_with_tls(http_listen_addr: &str, tls_enabled: bool) -> String {
    let scheme = if tls_enabled { "https" } else { "http" };
    format!(
        "{scheme}://{}/dashboard",
        normalize_http_connect_host_port(http_listen_addr)
    )
}

/// Build the local browser URL for the Web Dashboard (`/dashboard`).
pub fn build_dashboard_url(http_listen_addr: &str) -> String {
    build_dashboard_url_with_tls(http_listen_addr, false)
}

/// Resolved dashboard URLs for startup banner display.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DashboardUrls {
    pub lan_url: Option<String>,
    pub loopback_url: String,
    pub ssh_forward_hint: bool,
    pub plaintext_lan_warning: Option<String>,
}

fn format_host_port(ip: IpAddr, port: u16) -> String {
    match ip {
        IpAddr::V4(v4) => format!("{v4}:{port}"),
        IpAddr::V6(v6) => format!("[{v6}]:{port}"),
    }
}

/// Resolve LAN and loopback dashboard URLs from `http_listen_addr` and an
/// optional advertised LAN IP (typically `detect_primary_lan_ip()`).
pub fn resolve_dashboard_urls(
    http_listen_addr: &str,
    advertised_ip: Option<IpAddr>,
    tls_enabled: bool,
) -> DashboardUrls {
    let scheme = if tls_enabled { "https" } else { "http" };
    let trimmed = http_listen_addr.trim();
    let parsed = trimmed.parse::<SocketAddr>().ok();
    let port = parsed
        .map(|s| s.port())
        .or_else(|| {
            trimmed
                .rsplit_once(':')
                .and_then(|(_, p)| p.parse::<u16>().ok())
        })
        .unwrap_or(8787);
    let is_unspecified = parsed.is_some_and(|s| s.ip().is_unspecified())
        || trimmed.starts_with("0.0.0.0:")
        || trimmed.starts_with("[::]:");
    let is_loopback = parsed.is_some_and(|s| s.ip().is_loopback())
        || trimmed
            .split_once(':')
            .is_some_and(|(h, _)| h.eq_ignore_ascii_case("localhost"));

    let loopback_url = format!("{scheme}://127.0.0.1:{port}/dashboard");
    let warning = (!tls_enabled).then(|| {
        "Note: HTTP is unencrypted on the LAN and Bearer tokens travel in plaintext; use an SSH tunnel or --http-tls-cert/--http-tls-key outside trusted LANs.".to_string()
    });

    if is_unspecified {
        let lan_ip = advertised_ip.filter(|ip| !ip.is_unspecified() && !ip.is_loopback());
        if let Some(ip) = lan_ip {
            let lan_url = format!("{scheme}://{}/dashboard", format_host_port(ip, port));
            return DashboardUrls {
                lan_url: Some(lan_url),
                loopback_url,
                ssh_forward_hint: true,
                plaintext_lan_warning: warning,
            };
        }
        return DashboardUrls {
            lan_url: None,
            loopback_url,
            ssh_forward_hint: false,
            plaintext_lan_warning: None,
        };
    }

    if is_loopback {
        return DashboardUrls {
            lan_url: None,
            loopback_url,
            ssh_forward_hint: false,
            plaintext_lan_warning: None,
        };
    }

    DashboardUrls {
        lan_url: Some(build_dashboard_url_with_tls(http_listen_addr, tls_enabled)),
        loopback_url,
        ssh_forward_hint: false,
        plaintext_lan_warning: warning,
    }
}

/// Format the dashboard URL section of the startup banner.
pub fn format_dashboard_banner_lines(urls: &DashboardUrls) -> String {
    let mut out = String::new();
    if let Some(lan) = &urls.lan_url {
        if urls.ssh_forward_hint {
            out.push_str(&format!("Dashboard (LAN):  {lan}\n"));
            out.push_str(&format!(
                "Dashboard (SSH):  {} (if forwarding via ssh -L)\n",
                urls.loopback_url
            ));
        } else {
            out.push_str(&format!("Dashboard:        {lan}\n"));
        }
        if let Some(warn) = &urls.plaintext_lan_warning {
            out.push_str(&format!("{warn}\n"));
        }
    } else {
        out.push_str(&format!("Dashboard: {}\n", urls.loopback_url));
    }
    out
}

/// Build the local HTTP `/healthz` readiness probe URL.
pub fn build_healthz_url(http_listen_addr: &str) -> String {
    format!(
        "http://{}/healthz",
        normalize_http_connect_host_port(http_listen_addr)
    )
}

/// Credentials displayed in the startup banner, subject to one-time reveal.
#[derive(Debug, Clone, Copy, Default)]
pub struct BannerCredentials<'a> {
    pub api_token: Option<&'a str>,
    pub cluster_secret: Option<&'a str>,
    pub join_uri: Option<&'a str>,
    /// When `true`, plaintext secrets are displayed with a one-time notice;
    /// when `false`, secrets are redacted in terminal output.
    pub reveal_secrets: bool,
}

/// One-time-reveal notice printed beneath newly generated / rotated credentials.
pub const ONE_TIME_REVEAL_NOTICE: &str =
    "Save or download these keys now — they will not be displayed again unless rotated via --rotate-token or the Dashboard.";

/// Build the local gateway base URL (`http://<host>:<port>` or `https://<host>:<port>`).
pub fn build_http_base_url_with_tls(http_listen_addr: &str, tls_enabled: bool) -> String {
    let scheme = if tls_enabled { "https" } else { "http" };
    format!(
        "{scheme}://{}",
        normalize_http_connect_host_port(http_listen_addr)
    )
}

/// Build the local HTTP gateway base URL (`http://<host>:<port>`).
pub fn build_http_base_url(http_listen_addr: &str) -> String {
    build_http_base_url_with_tls(http_listen_addr, false)
}

/// Export credentials to `.env` or `.json` (when `path` ends with `.json`) with `0600`
/// permissions on Unix.
pub fn export_credentials_file(
    path: &Path,
    api_key: &str,
    cluster_secret: Option<&str>,
    join_uri: Option<&str>,
    peer_id: &str,
    gateway_url: &str,
) -> Result<()> {
    let is_json = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    let exported_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let payload: zeroize::Zeroizing<Vec<u8>> = zeroize::Zeroizing::new(if is_json {
        serde_json::to_vec_pretty(&serde_json::json!({
            "api_key": api_key,
            "cluster_secret": cluster_secret,
            "join_uri": join_uri,
            "peer_id": peer_id,
            "gateway_url": gateway_url,
            "exported_at_unix": exported_at,
        }))
        .context("serializing credentials JSON")?
    } else {
        let mut env_text = String::new();
        env_text.push_str("# Harmony Sovereign generated credentials (keep secret)\n");
        env_text.push_str(&format!("HARMONY_API_KEY={api_key}\n"));
        env_text.push_str(&format!("HARMONY_GATEWAY_URL={gateway_url}\n"));
        if let Some(secret) = cluster_secret.map(str::trim).filter(|s| !s.is_empty()) {
            env_text.push_str(&format!("HARMONY_CLUSTER_SECRET={secret}\n"));
        }
        if let Some(uri) = join_uri.map(str::trim).filter(|s| !s.is_empty()) {
            env_text.push_str(&format!("HARMONY_JOIN_URI={uri}\n"));
        }
        env_text.into_bytes()
    });
    write_profile_bytes_restricted(path, &payload)
}

/// Format the copyable post-startup banner using resolved [`DashboardUrls`],
/// credentials, QUIC bind address, and optional `swarm://` join URI.
pub fn format_ready_banner_with_urls(
    urls: &DashboardUrls,
    creds: BannerCredentials<'_>,
    listen_addr: &str,
) -> String {
    let mut out = String::new();
    out.push_str("\n=== Harmony Sovereign Ready ===\n");
    out.push_str(&format_dashboard_banner_lines(urls));
    append_ready_banner_credentials(&mut out, creds, listen_addr);
    out
}

/// Format the copyable post-startup banner showing the dashboard URL, credentials
/// (revealed once on creation/rotation or redacted on subsequent launches),
/// QUIC bind address, and optional `swarm://` join URI.
pub fn format_ready_banner_with_credentials(
    dashboard_url: &str,
    creds: BannerCredentials<'_>,
    listen_addr: &str,
) -> String {
    let mut out = String::new();
    out.push_str("\n=== Harmony Sovereign Ready ===\n");
    out.push_str(&format!("Dashboard: {dashboard_url}\n"));
    append_ready_banner_credentials(&mut out, creds, listen_addr);
    out
}

fn append_ready_banner_credentials(
    out: &mut String,
    creds: BannerCredentials<'_>,
    listen_addr: &str,
) {
    let mut revealed_any = false;
    if let Some(token) = creds.api_token.map(str::trim).filter(|t| !t.is_empty()) {
        if creds.reveal_secrets {
            out.push_str(&format!("API Token: {token}\n"));
            revealed_any = true;
        } else {
            let (masked, _) = mask_secret_last4(token);
            out.push_str(&format!(
                "API Token: {masked} (already revealed; run --rotate-token to regenerate)\n"
            ));
        }
    }
    if let Some(secret) = creds
        .cluster_secret
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if creds.reveal_secrets {
            out.push_str(&format!("Cluster Secret: {secret}\n"));
            revealed_any = true;
        } else {
            let (masked, _) = mask_secret_last4(secret);
            out.push_str(&format!(
                "Cluster Secret: {masked} (already revealed; run --rotate-all-secrets to regenerate)\n"
            ));
        }
    }
    out.push_str(&format!("QUIC Mesh: {listen_addr}\n"));
    if let Some(uri) = creds.join_uri.map(str::trim).filter(|u| !u.is_empty()) {
        if creds.reveal_secrets {
            out.push_str(&format!("Join URI:  {uri}\n"));
            revealed_any = true;
        } else {
            let redacted_uri = uri
                .split_once("?token=")
                .map(|(prefix, tok)| {
                    let (masked, _) = mask_secret_last4(tok);
                    format!("{prefix}?token={masked}")
                })
                .unwrap_or_else(|| uri.to_string());
            out.push_str(&format!("Join URI:  {redacted_uri}\n"));
        }
        out.push_str(
            "Next node: run `harmony` on another terminal/machine and choose [2] Join an existing Swarm.\n",
        );
    }
    if revealed_any {
        out.push_str(&format!("{ONE_TIME_REVEAL_NOTICE}\n"));
    }
}

/// Format the copyable post-startup banner showing the dashboard URL, optional
/// active Dashboard API token, QUIC bind address, and (when acting as gateway/seed)
/// the `swarm://` join URI.
pub fn format_ready_banner_with_token(
    dashboard_url: &str,
    api_token: Option<&str>,
    join_uri: Option<&str>,
    listen_addr: &str,
) -> String {
    format_ready_banner_with_credentials(
        dashboard_url,
        BannerCredentials {
            api_token,
            cluster_secret: None,
            join_uri,
            reveal_secrets: true,
        },
        listen_addr,
    )
}

/// Format the copyable post-startup banner showing the dashboard URL, QUIC bind
/// address, and (when acting as gateway/seed) the `swarm://` join URI.
pub fn format_ready_banner(
    dashboard_url: &str,
    join_uri: Option<&str>,
    listen_addr: &str,
) -> String {
    format_ready_banner_with_credentials(
        dashboard_url,
        BannerCredentials {
            join_uri,
            reveal_secrets: true,
            ..BannerCredentials::default()
        },
        listen_addr,
    )
}

/// Return the OS-appropriate non-blocking browser launch command + arguments.
pub fn browser_command_for_os(url: &str) -> (&'static str, Vec<String>) {
    #[cfg(target_os = "windows")]
    {
        (
            "rundll32",
            vec!["url.dll,FileProtocolHandler".to_string(), url.to_string()],
        )
    }
    #[cfg(target_os = "macos")]
    {
        ("open", vec![url.to_string()])
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        ("xdg-open", vec![url.to_string()])
    }
}

/// Spawn the system default browser in the background; never fails daemon startup.
pub fn open_browser_best_effort(url: &str) {
    let (prog, args) = browser_command_for_os(url);
    let _ = Command::new(prog)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

/// Poll `GET /healthz` until HTTP 200 OK or `timeout` expires.
pub async fn wait_for_healthz(http_listen_addr: &str, timeout: Duration) -> bool {
    let url = build_healthz_url(http_listen_addr);
    let Ok(client) = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_millis(400))
        .build()
    else {
        return false;
    };
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok(resp) = client.get(&url).send().await {
            if resp.status().is_success() {
                return true;
            }
        }
        if Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// Poll TCP readiness on `http_listen_addr` when TLS is enabled (or `GET /healthz` over HTTP).
pub async fn wait_for_http_ready(
    http_listen_addr: &str,
    tls_enabled: bool,
    timeout: Duration,
) -> bool {
    if !tls_enabled {
        return wait_for_healthz(http_listen_addr, timeout).await;
    }
    let target = normalize_http_connect_host_port(http_listen_addr);
    let deadline = Instant::now() + timeout;
    loop {
        if tokio::time::timeout(
            Duration::from_millis(400),
            tokio::net::TcpStream::connect(&target),
        )
        .await
        .is_ok_and(|res| res.is_ok())
        {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// Wait for `/healthz` (or TLS TCP readiness), print the ready banner (redacting secrets after initial reveal),
/// mark `credentials_revealed = true` on disk if newly revealed, and optionally auto-open the dashboard.
#[allow(clippy::too_many_arguments)]
pub fn spawn_dashboard_ready_watcher_with_tls(
    http_listen_addr: String,
    listen_addr: String,
    api_token: Option<String>,
    cluster_secret: Option<String>,
    join_uri: Option<String>,
    reveal_secrets: bool,
    mark_revealed_dir: Option<PathBuf>,
    auto_open: bool,
    tls_enabled: bool,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let ready =
            wait_for_http_ready(&http_listen_addr, tls_enabled, Duration::from_secs(15)).await;
        if !ready {
            return;
        }
        let advertised_ip = Some(super::swarm_config::detect_primary_lan_ip());
        let urls = resolve_dashboard_urls(&http_listen_addr, advertised_ip, tls_enabled);
        let banner = format_ready_banner_with_urls(
            &urls,
            BannerCredentials {
                api_token: api_token.as_deref(),
                cluster_secret: cluster_secret.as_deref(),
                join_uri: join_uri.as_deref(),
                reveal_secrets,
            },
            &listen_addr,
        );
        println!("{banner}");
        if reveal_secrets {
            if let Some(dir) = mark_revealed_dir {
                let _ = mark_credentials_revealed(&dir);
            }
        }
        if auto_open {
            open_browser_best_effort(&urls.loopback_url);
        }
    })
}

/// Wait for `/healthz`, print the ready banner (redacting secrets after initial reveal),
/// mark `credentials_revealed = true` on disk if newly revealed, and optionally auto-open the dashboard.
#[allow(clippy::too_many_arguments)]
pub fn spawn_dashboard_ready_watcher(
    http_listen_addr: String,
    listen_addr: String,
    api_token: Option<String>,
    cluster_secret: Option<String>,
    join_uri: Option<String>,
    reveal_secrets: bool,
    mark_revealed_dir: Option<PathBuf>,
    auto_open: bool,
) -> tokio::task::JoinHandle<()> {
    spawn_dashboard_ready_watcher_with_tls(
        http_listen_addr,
        listen_addr,
        api_token,
        cluster_secret,
        join_uri,
        reveal_secrets,
        mark_revealed_dir,
        auto_open,
        false,
    )
}

#[cfg(test)]
#[path = "launch_tests.rs"]
mod tests;
