//! Persistent CLI wizard configuration (`~/.harmony/config.toml`), cluster secret
//! management, deterministic per-port identity resolution, LAN IP probing, and
//! `swarm://<PEER_ID>@<HOST>:<PORT>?token=<HEX_SECRET>` pairing URIs.

use super::{parse_layer_spec, CliArgs, Config, LayerSpec, NodeMode};
use crate::orchestrator::model_catalog::WorkloadKind;
use crate::orchestrator::scanner::{save_node_profile, NodeProfile, ResourcePreset};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::io::ErrorKind;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use url::Url;

/// Filename for persisted interactive CLI wizard configuration inside `<data_dir>`.
pub const CONFIG_TOML_FILENAME: &str = "config.toml";
/// Filename for persisted cluster admission secret inside `<data_dir>`.
pub const CLUSTER_SECRET_FILENAME: &str = "cluster.secret";

/// Parsed components of a `swarm://<PEER_ID>@<HOST>:<PORT>?token=<HEX_SECRET>`
/// or time-bounded `swarm://<PEER_ID>@<HOST>:<PORT>?exp=<UNIX_SEC>&sig=<BLAKE3_HEX>` URI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwarmJoinUri {
    pub peer_id: String,
    pub host: String,
    pub port: u16,
    pub token: String,
    pub exp: Option<u64>,
    pub sig: Option<String>,
}

impl SwarmJoinUri {
    /// Format as a copyable `swarm://` URI (`?token=...` or `?exp=...&sig=...`).
    pub fn format_swarm_uri(&self) -> String {
        if let (Some(exp), Some(sig)) = (self.exp, self.sig.as_deref()) {
            format!(
                "swarm://{}@{}:{}?exp={exp}&sig={sig}",
                self.peer_id, self.host, self.port
            )
        } else {
            format!(
                "swarm://{}@{}:{}?token={}",
                self.peer_id, self.host, self.port, self.token
            )
        }
    }

    /// Format as a `--bootstrap-peers` target (`<PEER_ID>@<HOST>:<PORT>`).
    pub fn to_bootstrap_peer(&self) -> String {
        format!("{}@{}:{}", self.peer_id, self.host, self.port)
    }
}

/// Current Unix timestamp in whole seconds.
pub fn now_unix_sec() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Parse a human-friendly invite TTL (`15m`, `1h`, `24h`, `7d`, or integer seconds).
pub fn parse_invite_ttl(raw: &str) -> Result<u64> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        bail!("invite TTL must not be empty");
    }
    let (digits, multiplier) = if let Some(num) = trimmed.strip_suffix('s') {
        (num, 1u64)
    } else if let Some(num) = trimmed.strip_suffix('m') {
        (num, 60u64)
    } else if let Some(num) = trimmed.strip_suffix('h') {
        (num, 3600u64)
    } else if let Some(num) = trimmed.strip_suffix('d') {
        (num, 86_400u64)
    } else {
        (trimmed.as_str(), 1u64)
    };
    let count: u64 = digits.trim().parse().with_context(|| {
        format!("invalid invite TTL '{raw}' (expected e.g. 15m, 1h, 7d, or seconds)")
    })?;
    if count == 0 {
        bail!("invite TTL must be greater than zero");
    }
    count
        .checked_mul(multiplier)
        .context("invite TTL overflows u64 seconds")
}

/// Build a time-bounded signed `swarm://` invite URI without exposing the raw cluster secret.
pub fn build_expiring_invite_uri(
    peer_id: &str,
    host: &str,
    port: u16,
    cluster_secret: &str,
    ttl_secs: u64,
) -> Result<SwarmJoinUri> {
    if ttl_secs == 0 {
        bail!("invite TTL must be greater than zero");
    }
    let trimmed_peer = peer_id.trim().to_ascii_lowercase();
    if trimmed_peer.len() != 64 || !trimmed_peer.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("peer_id must be a 64-character hex digest");
    }
    let trimmed_secret = cluster_secret.trim();
    if crate::orchestrator::scanner::is_placeholder_secret(trimmed_secret) {
        bail!("cannot sign invite with an empty or placeholder cluster secret");
    }
    let exp = now_unix_sec()
        .checked_add(ttl_secs)
        .context("invite expiration timestamp overflows u64")?;
    let secret_key = control_plane::AdmissionConfig::from_secret(trimmed_secret).secret_key;
    let sig = control_plane::sign_swarm_invite(&secret_key, exp);
    Ok(SwarmJoinUri {
        peer_id: trimmed_peer,
        host: host.trim().to_string(),
        port,
        token: String::new(),
        exp: Some(exp),
        sig: Some(sig),
    })
}

/// Parse and validate a `swarm://<PEER_ID>@<HOST>:<PORT>?token=<HEX_SECRET>`
/// or `swarm://<PEER_ID>@<HOST>:<PORT>?exp=<UNIX_SEC>&sig=<BLAKE3_HEX>` join URI.
pub fn parse_swarm_uri(raw: &str) -> Result<SwarmJoinUri> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("swarm URI must not be empty");
    }
    let parsed = Url::parse(trimmed).with_context(|| format!("invalid swarm URI '{trimmed}'"))?;
    if parsed.scheme() != "swarm" {
        bail!("expected 'swarm://' scheme, got '{}://'", parsed.scheme());
    }
    let peer_id = parsed.username().trim().to_ascii_lowercase();
    if peer_id.len() != 64 || !peer_id.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!(
            "swarm URI peer id must be a 64-character hex digest (got '{}')",
            parsed.username()
        );
    }
    let host = parsed
        .host_str()
        .map(str::trim)
        .filter(|h| !h.is_empty())
        .context("swarm URI is missing host")?
        .to_string();
    let port = parsed
        .port()
        .filter(|&p| p > 0)
        .context("swarm URI is missing a valid non-zero port")?;

    let mut token: Option<String> = None;
    let mut exp: Option<u64> = None;
    let mut sig: Option<String> = None;
    for (k, v) in parsed.query_pairs() {
        match k.as_ref() {
            "token" | "secret" => {
                let val = v.trim().to_string();
                if !crate::orchestrator::scanner::is_placeholder_secret(&val) {
                    token = Some(val);
                } else {
                    bail!("swarm URI '?{k}=' must not be empty or a placeholder");
                }
            }
            "exp" => {
                let parsed_exp: u64 = v
                    .trim()
                    .parse()
                    .with_context(|| format!("invalid swarm URI '?exp=' value '{v}'"))?;
                if parsed_exp == 0 {
                    bail!("swarm URI '?exp=' must be positive");
                }
                exp = Some(parsed_exp);
            }
            "sig" => {
                let trimmed_sig = v.trim().to_ascii_lowercase();
                if control_plane::parse_invite_sig_hex(&trimmed_sig).is_none() {
                    bail!("swarm URI '?sig=' must be a 64-character hex BLAKE3 invite signature");
                }
                sig = Some(trimmed_sig);
            }
            _ => {}
        }
    }

    match (token, exp, sig) {
        (Some(tok), None, None) => Ok(SwarmJoinUri {
            peer_id,
            host,
            port,
            token: tok,
            exp: None,
            sig: None,
        }),
        (None, Some(exp_sec), Some(sig_hex)) => {
            if now_unix_sec() > exp_sec {
                bail!("swarm invite URI has expired (exp={exp_sec})");
            }
            Ok(SwarmJoinUri {
                peer_id,
                host,
                port,
                token: String::new(),
                exp: Some(exp_sec),
                sig: Some(sig_hex),
            })
        }
        (Some(_), Some(_), _) | (Some(_), _, Some(_)) => {
            bail!("swarm URI cannot combine '?token=' with '?exp='/'?sig='")
        }
        (None, Some(_), None) | (None, None, Some(_)) => {
            bail!("expiring swarm invite URI requires both '?exp=' and '?sig='")
        }
        (None, None, None) => {
            bail!("swarm URI is missing '?token=<HEX_SECRET>' or '?exp=<UNIX_SEC>&sig=<HEX>'")
        }
    }
}

/// Normalize a probed local interface IP, falling back to `127.0.0.1` when
/// offline, unspecified, multicast, or non-IPv4.
pub fn select_lan_ip(probed: Option<IpAddr>) -> IpAddr {
    match probed {
        Some(IpAddr::V4(v4)) if !v4.is_unspecified() && !v4.is_multicast() && !v4.is_loopback() => {
            IpAddr::V4(v4)
        }
        _ => IpAddr::V4(Ipv4Addr::LOCALHOST),
    }
}

/// Detect this machine's primary non-loopback LAN IPv4 address using a non-blocking
/// OS routing-table UDP connect probe (falls back to `127.0.0.1` offline).
pub fn detect_primary_lan_ip() -> IpAddr {
    let probed = (|| -> Option<IpAddr> {
        let sock = UdpSocket::bind(SocketAddr::from(([0, 0, 0, 0], 0))).ok()?;
        sock.connect("192.0.2.1:80").ok()?;
        sock.local_addr().ok().map(|addr| addr.ip())
    })();
    select_lan_ip(probed)
}

/// Probe UDP ports starting at `start_port` and return the first bindable port
/// within `start_port..=start_port.saturating_add(max_offset)`.
pub fn probe_available_udp_port(host: IpAddr, start_port: u16, max_offset: u16) -> Result<u16> {
    for offset in 0..=max_offset {
        let Some(port) = start_port.checked_add(offset) else {
            break;
        };
        if port == 0 {
            continue;
        }
        if UdpSocket::bind(SocketAddr::new(host, port)).is_ok() {
            return Ok(port);
        }
    }
    bail!(
        "no available UDP port in range {}..={}",
        start_port,
        start_port.saturating_add(max_offset)
    )
}

fn atomic_write_restricted(path: &Path, content: &[u8]) -> Result<()> {
    control_plane::write_secret_file_atomic(path, content)
        .with_context(|| format!("writing restricted config {}", path.display()))
}

/// Load `<data_dir>/cluster.secret` (or `node-profile.json` `cluster_secret`) if present and non-placeholder,
/// or generate and persist a fresh 32-byte CSPRNG hex secret (`0o600` on Unix) in both `node-profile.json` and `cluster.secret`.
/// Returns `(path, secret, created)`.
pub fn ensure_cluster_secret_with_status(data_dir: &Path) -> Result<(PathBuf, String, bool)> {
    let state = crate::orchestrator::scanner::load_or_create_cluster_secret_state(data_dir)?;
    Ok((
        data_dir.join(CLUSTER_SECRET_FILENAME),
        state.token,
        state.created,
    ))
}

/// Load `<data_dir>/cluster.secret` if present and non-empty, or generate and
/// persist a fresh 32-byte CSPRNG hex secret (`0o600` on Unix).
pub fn ensure_cluster_secret(data_dir: &Path) -> Result<(PathBuf, String)> {
    let (path, secret, _) = ensure_cluster_secret_with_status(data_dir)?;
    Ok((path, secret))
}

/// Generate and persist a brand-new 256-bit OS CSPRNG cluster secret in `<data_dir>/node-profile.json` and `<data_dir>/cluster.secret`.
pub fn rotate_cluster_secret(data_dir: &Path) -> Result<(PathBuf, String)> {
    let (_, secret) = crate::orchestrator::scanner::rotate_cluster_secret_in_profile(data_dir)?;
    Ok((data_dir.join(CLUSTER_SECRET_FILENAME), secret))
}

/// Persist an explicit cluster secret token (from a `swarm://` join URI) into `<data_dir>/node-profile.json` and `<data_dir>/cluster.secret`.
pub fn write_cluster_secret(data_dir: &Path, secret: &str) -> Result<PathBuf> {
    crate::orchestrator::scanner::save_cluster_secret_to_profile(data_dir, secret)?;
    Ok(data_dir.join(CLUSTER_SECRET_FILENAME))
}

/// Resolve the persistent identity file for `port` (`identity.key` for primary `:7777`,
/// `identity-<PORT>.key` for co-located secondary ports) and return `(path, peer_id)`.
pub fn resolve_identity_for_port(data_dir: &Path, port: u16) -> Result<(PathBuf, String)> {
    let filename = if port == 7777 {
        "identity.key".to_string()
    } else {
        format!("identity-{port}.key")
    };
    let path = data_dir.join(filename);
    let peer_id = control_plane::load_or_create_identity_file(&path)
        .with_context(|| format!("loading or creating node identity at {}", path.display()))?;
    Ok((path, peer_id))
}

/// Node topology role chosen in the interactive CLI wizard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SwarmRole {
    GatewayWorker,
    WorkerOnly,
    GatewayOnly,
}

/// Model source chosen in the interactive CLI wizard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelSourceConfig {
    Local {
        candle_model: PathBuf,
        tokenizer_path: PathBuf,
    },
    HuggingFace {
        repo_id: String,
    },
}

/// Resource preset chosen in the interactive CLI wizard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WizardResourcePreset {
    Balanced,
    Maximum,
    Custom,
}

/// Complete persisted configuration saved to `~/.harmony/config.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SavedSwarmConfig {
    pub schema_version: u32,
    pub role: SwarmRole,
    pub listen_addr: String,
    pub http_listen_addr: String,
    pub identity_file: PathBuf,
    pub cluster_secret_file: PathBuf,
    #[serde(default)]
    pub bootstrap_peers: Vec<String>,
    pub model_source: ModelSourceConfig,
    pub layers: String,
    pub resource_preset: WizardResourcePreset,
    pub contribute_ram_gb: f64,
    pub contribute_vram_gb: f64,
    #[serde(default)]
    pub air_gapped: bool,
    #[serde(default)]
    pub wire_quant: Option<protocol::WireQuantMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtu_upper_bound: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spillover_policy: Option<protocol::SpilloverPolicy>,
    pub updated_at_unix_ms: u64,
}

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// Load `<data_dir>/config.toml` if present (`Ok(None)` when absent).
pub fn load_swarm_config(data_dir: &Path) -> Result<Option<SavedSwarmConfig>> {
    let path = data_dir.join(CONFIG_TOML_FILENAME);
    let raw = match std::fs::read_to_string(&path) {
        Ok(raw) => raw,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| format!("reading wizard config {}", path.display()));
        }
    };
    let parsed: SavedSwarmConfig =
        toml::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
    Ok(Some(parsed))
}

/// Atomically persist `cfg` to `<data_dir>/config.toml`.
pub fn save_swarm_config(data_dir: &Path, cfg: &SavedSwarmConfig) -> Result<PathBuf> {
    let path = data_dir.join(CONFIG_TOML_FILENAME);
    let encoded = toml::to_string_pretty(cfg).context("serializing wizard config to TOML")?;
    atomic_write_restricted(&path, encoded.as_bytes())?;
    Ok(path)
}

/// Synchronize `<data_dir>/node-profile.json` from a saved wizard configuration so
/// the web dashboard onboarding state reflects the configured node.
pub fn sync_node_profile_from_saved(
    data_dir: &Path,
    cfg: &SavedSwarmConfig,
    physical_cores: u32,
) -> Result<PathBuf> {
    let (selected_model_id, repo_id) = match &cfg.model_source {
        ModelSourceConfig::Local { candle_model, .. } => {
            let name = candle_model
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("local-model")
                .to_string();
            (name.clone(), name)
        }
        ModelSourceConfig::HuggingFace { repo_id } => (repo_id.clone(), repo_id.clone()),
    };
    let preset = match cfg.resource_preset {
        WizardResourcePreset::Balanced | WizardResourcePreset::Custom => ResourcePreset::Balanced,
        WizardResourcePreset::Maximum => ResourcePreset::Dedicated,
    };
    let (provider_id, trusted_providers) = if cfg.air_gapped {
        match &cfg.model_source {
            ModelSourceConfig::Local { .. } => (
                "local-mirror".to_string(),
                crate::cli::config::sanitize_air_gapped_providers(&["local-mirror".to_string()]),
            ),
            ModelSourceConfig::HuggingFace { .. } => ("huggingface".to_string(), Vec::new()),
        }
    } else {
        ("huggingface".to_string(), vec!["huggingface".to_string()])
    };
    let profile = NodeProfile {
        schema_version: 1,
        updated_at_unix_ms: cfg.updated_at_unix_ms,
        workload: WorkloadKind::AllRounder,
        preset,
        selected_model_id,
        provider_id,
        repo_id,
        contribute_ram_gb: cfg.contribute_ram_gb,
        contribute_vram_gb: cfg.contribute_vram_gb,
        rayon_num_threads: physical_cores.max(1),
        layers: Some(cfg.layers.clone()),
        rag_max_context_tokens: 1500,
        max_knowledge_gb: 2.0,
        trusted_providers,
        api_token: None,
        cluster_secret: None,
        credentials_revealed: None,
    };
    save_node_profile(data_dir, &profile)
}

/// Convert a persisted [`SavedSwarmConfig`] into a validated runtime [`Config`]
/// with full operational flag parity.
pub fn build_runtime_config(saved: &SavedSwarmConfig, base_args: &CliArgs) -> Result<Config> {
    let mut cfg = Config::from(base_args.clone());
    match saved.role {
        SwarmRole::GatewayWorker => {
            cfg.mode = NodeMode::Hybrid;
            cfg.serve_http = true;
            cfg.http_listen_addr = saved.http_listen_addr.clone();
        }
        SwarmRole::WorkerOnly => {
            cfg.mode = NodeMode::SwarmNode;
            cfg.serve_http = false;
        }
        SwarmRole::GatewayOnly => {
            cfg.mode = NodeMode::Client;
            cfg.serve_http = true;
            cfg.http_listen_addr = saved.http_listen_addr.clone();
        }
    }
    cfg.listen_addr = saved.listen_addr.clone();
    // Port 7778 is the default LAN discovery UDP port; disable LAN beacon bind when
    // QUIC itself auto-incremented onto 7778 on a co-located host.
    if saved
        .listen_addr
        .parse::<SocketAddr>()
        .is_ok_and(|sock| sock.port() == 7778)
    {
        cfg.lan_discovery = false;
    }
    cfg.identity_file = Some(saved.identity_file.clone());
    cfg.cluster_secret_file = Some(saved.cluster_secret_file.clone());
    cfg.bootstrap_peers = saved.bootstrap_peers.clone();
    cfg.contribute_ram_gb = Some(saved.contribute_ram_gb);
    cfg.contribute_vram_gb = Some(saved.contribute_vram_gb);

    match &saved.model_source {
        ModelSourceConfig::Local {
            candle_model,
            tokenizer_path,
        } => {
            cfg.candle_model = Some(candle_model.clone());
            cfg.tokenizer_path = Some(tokenizer_path.clone());
            cfg.hf_model = None;
        }
        ModelSourceConfig::HuggingFace { repo_id } => {
            cfg.hf_model = Some(repo_id.clone());
            cfg.candle_model = None;
        }
    }

    if saved.role == SwarmRole::GatewayOnly {
        cfg.layers = None;
        cfg.auto_assign_layers = false;
    } else {
        match parse_layer_spec(&saved.layers).map_err(anyhow::Error::msg)? {
            LayerSpec::Auto => {
                cfg.layers = None;
                cfg.auto_assign_layers = true;
            }
            LayerSpec::Range(start, end) => {
                cfg.layers = Some((start, end));
                cfg.auto_assign_layers = false;
            }
        }
    }
    if saved.air_gapped || cfg.air_gapped {
        cfg.air_gapped = true;
        cfg.lan_discovery = false;
        cfg.trusted_providers =
            crate::cli::config::sanitize_air_gapped_providers(&cfg.trusted_providers);
        if !cfg.rag_private_explicit {
            cfg.rag_private = true;
        }
    }
    if cfg.serve_http && cfg.knowledge_dir.is_none() && !cfg.rag_private_explicit {
        cfg.rag_private = true;
    }
    if !cfg.wire_quant_explicit && !cfg.wire_dtype_explicit && cfg.enable_quantization {
        if let Some(wq) = saved.wire_quant {
            cfg.wire_quant_mode = wq;
            cfg.wire_quant_explicit = true;
            cfg.wire_dtype = cfg.effective_wire_dtype();
        }
    }
    if !cfg.spillover_policy_explicit {
        if let Some(sp) = saved.spillover_policy {
            cfg.spillover_policy = sp;
            cfg.spillover_policy_explicit = true;
        }
    }
    if base_args.mtu_upper_bound.is_none() {
        if let Some(mtu) = saved.mtu_upper_bound {
            if mtu != 0 && !(1200..=65527).contains(&mtu) {
                bail!("saved config.toml mtu_upper_bound must be 0 or 1200..=65527, got {mtu}");
            }
            cfg.mtu_upper_bound = mtu;
        }
    }
    Ok(cfg)
}

#[cfg(test)]
#[path = "swarm_config_tests.rs"]
mod tests;
