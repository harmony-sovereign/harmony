//! Pluggable trusted model source registry (`ModelSourceProvider`, `ProviderRegistry`).
//!
//! Ships `HuggingFaceProvider` as the sole default enabled provider while offering
//! opt-in extension hooks (`LocalMirrorProvider`, `OllamaProvider`, `NvidiaNgcProvider`)
//! activated only when explicitly listed in `--trusted-providers`.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::path::{Component, Path};
use std::sync::Arc;
use url::{Host, Url};

/// Validate a remote or local-mirror HTTP(S) provider URL against SSRF and scheme-confusion risks.
///
/// - Rejects control characters (`\r`, `\n`, `\0`, etc.), embedded `user:pass@` credentials,
///   and non-HTTP(S) schemes (`file://`, `javascript:`, `ftp:`, etc.).
/// - Requires `https://` when `allow_private_network` is `false` (remote providers).
/// - Blocks cloud metadata IPs (`169.254.0.0/16`, `metadata.google.internal`), unspecified
///   addresses (`0.0.0.0`, `::`), and multicast addresses.
/// - Permits loopback and RFC1918 private addresses *only* when `allow_private_network` is `true`
///   (explicitly configured local/air-gap mirrors or Ollama).
pub fn validate_provider_url(raw: &str, allow_private_network: bool) -> Result<Url> {
    if raw.chars().any(|c| c.is_control()) {
        bail!("provider URL contains invalid control characters");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("provider URL must not be empty");
    }
    let parsed = Url::parse(trimmed).map_err(|e| anyhow::anyhow!("invalid provider URL: {e}"))?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        bail!("provider URL must not contain embedded credentials");
    }
    match parsed.scheme() {
        "https" => {}
        "http" if allow_private_network => {}
        "http" => bail!("remote model providers must use HTTPS"),
        other => bail!("unsupported provider URL scheme '{other}'"),
    }

    let Some(host) = parsed.host() else {
        bail!("provider URL must include a host");
    };
    match host {
        Host::Domain(domain) => {
            let lower = domain.to_ascii_lowercase();
            if lower == "metadata.google.internal"
                || lower.ends_with(".metadata.google.internal")
                || lower == "metadata.goog"
            {
                bail!("provider URL targets blocked cloud metadata host '{domain}'");
            }
            if !allow_private_network && (lower == "localhost" || lower.ends_with(".localhost")) {
                bail!("remote provider URL must not target localhost");
            }
        }
        Host::Ipv4(ip) => validate_ipv4_ssrf(ip, allow_private_network)?,
        Host::Ipv6(ip) => validate_ipv6_ssrf(ip, allow_private_network)?,
    }
    Ok(parsed)
}

fn validate_ipv4_ssrf(ip: Ipv4Addr, allow_private_network: bool) -> Result<()> {
    if ip.is_unspecified() || ip.is_multicast() || ip.is_broadcast() {
        bail!("provider URL targets blocked IPv4 address {ip}");
    }
    if ip.is_link_local() {
        // Includes 169.254.169.254 cloud metadata endpoint.
        bail!("provider URL targets blocked link-local/metadata IPv4 address {ip}");
    }
    if !allow_private_network && (ip.is_loopback() || ip.is_private()) {
        bail!("remote provider URL must not target loopback/private IPv4 address {ip}");
    }
    Ok(())
}

fn validate_ipv6_ssrf(ip: Ipv6Addr, allow_private_network: bool) -> Result<()> {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return validate_ipv4_ssrf(v4, allow_private_network);
    }
    if ip.is_unspecified() || ip.is_multicast() {
        bail!("provider URL targets blocked IPv6 address {ip}");
    }
    let seg0 = ip.segments()[0];
    if (seg0 & 0xffc0) == 0xfe80 {
        bail!("provider URL targets blocked link-local IPv6 address {ip}");
    }
    let is_unique_local = (seg0 & 0xfe00) == 0xfc00;
    if !allow_private_network && (ip.is_loopback() || is_unique_local) {
        bail!("remote provider URL must not target loopback/private IPv6 address {ip}");
    }
    let _ = IpAddr::V6(ip);
    Ok(())
}

/// Validate a local filesystem GGUF/mirror directory path against traversal (`..`) and symlinks.
pub fn validate_local_mirror_path(path: &Path) -> Result<()> {
    let raw = path.to_string_lossy();
    if raw.trim().is_empty() {
        bail!("local mirror path must not be empty");
    }
    if raw.chars().any(|c| c.is_control()) {
        bail!("local mirror path contains invalid control characters");
    }
    for comp in path.components() {
        if matches!(comp, Component::ParentDir) {
            bail!("local mirror path must not contain '..' traversal components");
        }
    }
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            bail!("local mirror path must not be a symlink");
        }
    }
    Ok(())
}

/// Default provider allowlist when `--trusted-providers` is omitted.
pub const DEFAULT_TRUSTED_PROVIDERS: &[&str] = &["huggingface"];

/// Verification tier surfaced as a UI/CLI trust badge on model recommendations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrustTier {
    /// Official upstream model hub with verified organization namespaces.
    VerifiedOfficial,
    /// Enterprise-curated container/artifact registry (e.g., NVIDIA NGC).
    EnterpriseCurated,
    /// Loopback community runtime bridge (e.g., Ollama).
    CommunityRuntime,
    /// User-managed local or air-gapped HTTP/filesystem mirror.
    LocalFilesystem,
}

impl TrustTier {
    /// Human-readable badge text rendered in CLI tables and Web UI pills.
    pub fn badge_label(self) -> &'static str {
        match self {
            Self::VerifiedOfficial => "Verified Official",
            Self::EnterpriseCurated => "Enterprise Curated",
            Self::CommunityRuntime => "Local Runtime",
            Self::LocalFilesystem => "Local Mirror",
        }
    }
}

/// Pluggable upstream or local source capable of supplying model artifacts.
pub trait ModelSourceProvider: Send + Sync {
    /// Canonical lowercase slug (e.g., `"huggingface"`, `"ollama"`).
    fn id(&self) -> &'static str;
    /// Human-readable provider title (e.g., `"Hugging Face"`).
    fn display_name(&self) -> &'static str;
    /// Root URL or filesystem prefix for artifact resolution.
    fn base_url(&self) -> &str;
    /// Security/provenance classification for UI and CLI badges.
    fn trust_tier(&self) -> TrustTier;
    /// Construct a browsable or resolvable model URL for `repo_id`.
    fn build_repo_url(&self, repo_id: &str) -> String;
    /// Generate exact `harmony` CLI flags loading `repo_id` from this provider.
    fn cli_source_args(&self, repo_id: &str) -> Vec<String>;
}

/// Official Hugging Face Hub provider (sole default enabled provider).
#[derive(Debug, Clone)]
pub struct HuggingFaceProvider {
    base_url: String,
}

impl Default for HuggingFaceProvider {
    fn default() -> Self {
        Self {
            base_url: "https://huggingface.co".to_string(),
        }
    }
}

impl ModelSourceProvider for HuggingFaceProvider {
    fn id(&self) -> &'static str {
        "huggingface"
    }

    fn display_name(&self) -> &'static str {
        "Hugging Face"
    }

    fn base_url(&self) -> &str {
        &self.base_url
    }

    fn trust_tier(&self) -> TrustTier {
        TrustTier::VerifiedOfficial
    }

    fn build_repo_url(&self, repo_id: &str) -> String {
        format!(
            "{}/{}",
            self.base_url.trim_end_matches('/'),
            repo_id.trim_matches('/')
        )
    }

    fn cli_source_args(&self, repo_id: &str) -> Vec<String> {
        vec!["--hf-model".to_string(), repo_id.to_string()]
    }
}

/// Opt-in local directory or air-gapped HTTP mirror provider.
#[derive(Debug, Clone)]
pub struct LocalMirrorProvider {
    base_url: String,
}

impl LocalMirrorProvider {
    /// True when the configured mirror points to a local filesystem directory rather than HTTP(S).
    pub fn is_local_filesystem(&self) -> bool {
        let lower = self.base_url.trim().to_ascii_lowercase();
        !lower.starts_with("http://") && !lower.starts_with("https://")
    }
}

impl Default for LocalMirrorProvider {
    fn default() -> Self {
        let base_url = std::env::var("HARMONY_LOCAL_MIRROR")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "./models".to_string());
        Self { base_url }
    }
}

impl ModelSourceProvider for LocalMirrorProvider {
    fn id(&self) -> &'static str {
        "local-mirror"
    }

    fn display_name(&self) -> &'static str {
        "Local / Air-Gapped Mirror"
    }

    fn base_url(&self) -> &str {
        &self.base_url
    }

    fn trust_tier(&self) -> TrustTier {
        TrustTier::LocalFilesystem
    }

    fn build_repo_url(&self, repo_id: &str) -> String {
        format!(
            "{}/{}",
            self.base_url.trim_end_matches('/'),
            repo_id.trim_matches('/')
        )
    }

    fn cli_source_args(&self, repo_id: &str) -> Vec<String> {
        vec![
            "--candle-model".to_string(),
            format!(
                "{}/{}",
                self.base_url.trim_end_matches('/'),
                repo_id.trim_matches('/')
            ),
        ]
    }
}

/// Opt-in loopback Ollama runtime bridge provider.
#[derive(Debug, Clone)]
pub struct OllamaProvider {
    base_url: String,
}

impl Default for OllamaProvider {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:11434".to_string(),
        }
    }
}

impl ModelSourceProvider for OllamaProvider {
    fn id(&self) -> &'static str {
        "ollama"
    }

    fn display_name(&self) -> &'static str {
        "Ollama"
    }

    fn base_url(&self) -> &str {
        &self.base_url
    }

    fn trust_tier(&self) -> TrustTier {
        TrustTier::CommunityRuntime
    }

    fn build_repo_url(&self, repo_id: &str) -> String {
        format!("https://ollama.com/library/{}", repo_id.trim_matches('/'))
    }

    fn cli_source_args(&self, repo_id: &str) -> Vec<String> {
        vec![
            "--local-runtime-url".to_string(),
            self.base_url.clone(),
            "--draft-model".to_string(),
            repo_id.to_string(),
        ]
    }
}

/// Opt-in enterprise-curated NVIDIA NGC model catalog provider.
#[derive(Debug, Clone)]
pub struct NvidiaNgcProvider {
    base_url: String,
}

impl Default for NvidiaNgcProvider {
    fn default() -> Self {
        Self {
            base_url: "https://catalog.ngc.nvidia.com".to_string(),
        }
    }
}

impl ModelSourceProvider for NvidiaNgcProvider {
    fn id(&self) -> &'static str {
        "nvidia-ngc"
    }

    fn display_name(&self) -> &'static str {
        "NVIDIA NGC"
    }

    fn base_url(&self) -> &str {
        &self.base_url
    }

    fn trust_tier(&self) -> TrustTier {
        TrustTier::EnterpriseCurated
    }

    fn build_repo_url(&self, repo_id: &str) -> String {
        format!(
            "{}/orgs/nvidia/models/{}",
            self.base_url.trim_end_matches('/'),
            repo_id.trim_matches('/')
        )
    }

    fn cli_source_args(&self, repo_id: &str) -> Vec<String> {
        vec!["--candle-model".to_string(), repo_id.to_string()]
    }
}

/// Registry of known and allowlisted [`ModelSourceProvider`] implementations.
#[derive(Clone)]
pub struct ProviderRegistry {
    providers: BTreeMap<String, Arc<dyn ModelSourceProvider>>,
    enabled_ids: BTreeSet<String>,
}

impl Default for ProviderRegistry {
    fn default() -> Self {
        let mut providers: BTreeMap<String, Arc<dyn ModelSourceProvider>> = BTreeMap::new();
        let builtins: [Arc<dyn ModelSourceProvider>; 4] = [
            Arc::new(HuggingFaceProvider::default()),
            Arc::new(LocalMirrorProvider::default()),
            Arc::new(OllamaProvider::default()),
            Arc::new(NvidiaNgcProvider::default()),
        ];
        for p in builtins {
            providers.insert(p.id().to_string(), p);
        }
        let mut enabled_ids = BTreeSet::new();
        for id in DEFAULT_TRUSTED_PROVIDERS {
            enabled_ids.insert((*id).to_string());
        }
        Self {
            providers,
            enabled_ids,
        }
    }
}

impl ProviderRegistry {
    /// Construct a registry with all built-in provider definitions and zero enabled providers.
    pub fn empty() -> Self {
        let mut registry = Self::default();
        registry.enabled_ids.clear();
        registry
    }

    /// Construct a registry enabling only the given trusted provider IDs.
    pub fn with_trusted_providers<I, S>(trusted: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut registry = Self::default();
        let normalized: Vec<String> = trusted
            .into_iter()
            .map(|s| s.as_ref().trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        if normalized.is_empty() {
            registry.enabled_ids.clear();
            return Ok(registry);
        }
        let valid: Vec<&str> = registry.providers.keys().map(String::as_str).collect();
        let mut enabled = BTreeSet::new();
        for slug in normalized {
            if !registry.providers.contains_key(&slug) {
                bail!(
                    "unknown model provider '{}'; valid providers: {}",
                    slug,
                    valid.join(", ")
                );
            }
            enabled.insert(slug);
        }
        registry.enabled_ids = enabled;
        Ok(registry)
    }

    /// Register an additional custom or enterprise provider.
    pub fn register_provider(&mut self, provider: Arc<dyn ModelSourceProvider>, enable: bool) {
        let id = provider.id().trim().to_ascii_lowercase();
        self.providers.insert(id.clone(), provider);
        if enable {
            self.enabled_ids.insert(id);
        }
    }

    /// Return `true` when `id` is registered and allowlisted.
    pub fn is_enabled(&self, id: &str) -> bool {
        let key = id.trim().to_ascii_lowercase();
        self.enabled_ids.contains(&key) && self.providers.contains_key(&key)
    }

    /// Return the provider if registered and allowlisted.
    pub fn get_enabled(&self, id: &str) -> Option<&Arc<dyn ModelSourceProvider>> {
        let key = id.trim().to_ascii_lowercase();
        if self.enabled_ids.contains(&key) {
            self.providers.get(&key)
        } else {
            None
        }
    }

    /// Sorted list of enabled provider slugs.
    pub fn enabled_ids(&self) -> Vec<String> {
        self.enabled_ids.iter().cloned().collect()
    }
}

#[cfg(test)]
#[path = "model_providers_tests.rs"]
mod tests;
