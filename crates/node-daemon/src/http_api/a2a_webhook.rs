//! A2A v1.0 (`H-02`) push-notification `WebhookGuard` (SSRF CIDR block,
//! DNS pinning, redirect blocking, outbound EdDSA JWT, and bounded TTL `jti` cache).

use super::a2a_types::{generate_uuid_v4, A2aV1TaskState};
use protocol::signing::base64url_encode;
use protocol::signing::jcs::canonicalize_jcs;
use protocol::signing::jws::JwsSigner;
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use thiserror::Error;
use url::Url;

const WEBHOOK_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const WEBHOOK_JWT_TTL_SECS: u64 = 300;
pub(super) const DEFAULT_JTI_CACHE_CAP: usize = 4_096;
pub(super) const DEFAULT_JTI_TTL_MS: u64 = 5 * 60 * 1_000;

/// Errors returned by [`WebhookGuard`] and [`JtiReplayCache`].
#[derive(Debug, Error)]
pub enum WebhookError {
    #[error("A2A webhooks are disabled (--a2a-webhooks is false or --air-gapped is active)")]
    Disabled,
    #[error("invalid webhook URL: {0}")]
    InvalidUrl(String),
    #[error("webhook URL must use https scheme, got '{0}'")]
    InsecureScheme(String),
    #[error("webhook URL must not contain userinfo")]
    UserinfoNotAllowed,
    #[error("webhook host '{0}' is blocked")]
    BlockedHost(String),
    #[error("webhook resolved to blocked IP address {0}")]
    BlockedIp(IpAddr),
    #[error("DNS resolution failed for webhook host: {0}")]
    DnsResolutionFailed(String),
    #[error("DNS resolution returned no addresses for webhook host '{0}'")]
    EmptyDnsResult(String),
    #[error("webhook HTTP redirect ({0}) blocked")]
    RedirectBlocked(u16),
    #[error("webhook JWT jti '{0}' replay detected")]
    ReplayDetected(String),
    #[error("invalid webhook jti: {0}")]
    InvalidJti(String),
    #[error("webhook JWT signing failed: {0}")]
    SigningFailed(String),
    #[error("webhook delivery failed: {0}")]
    DeliveryFailed(String),
}

/// Injectable async DNS resolver for SSRF validation and IP pinning.
#[async_trait::async_trait]
pub trait DnsResolver: Send + Sync {
    /// Resolve `host:port` into one or more IP addresses.
    async fn resolve_ips(&self, host: &str, port: u16) -> Result<Vec<IpAddr>, WebhookError>;
}

/// Production [`DnsResolver`] backed by `tokio::net::lookup_host`.
#[derive(Debug, Default, Clone, Copy)]
pub struct TokioDnsResolver;

#[async_trait::async_trait]
impl DnsResolver for TokioDnsResolver {
    async fn resolve_ips(&self, host: &str, port: u16) -> Result<Vec<IpAddr>, WebhookError> {
        let addrs = tokio::net::lookup_host((host, port))
            .await
            .map_err(|e| WebhookError::DnsResolutionFailed(e.to_string()))?;
        Ok(addrs.map(|sa| sa.ip()).collect())
    }
}

/// Injectable millisecond clock for deterministic `jti` TTL tests.
pub trait Clock: Send + Sync {
    /// Current Unix epoch time in milliseconds.
    fn now_ms(&self) -> u64;
}

/// Production [`Clock`] backed by [`SystemTime::now`].
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis().min(u128::from(u64::MAX)) as u64)
            .unwrap_or(0)
    }
}

fn is_blocked_ipv4(v4: Ipv4Addr) -> bool {
    let o = v4.octets();
    o[0] == 0 // 0.0.0.0/8
        || o[0] == 10 // 10.0.0.0/8
        || (o[0] == 100 && (o[1] & 0b1100_0000) == 64) // 100.64.0.0/10
        || o[0] == 127 // 127.0.0.0/8
        || (o[0] == 169 && o[1] == 254) // 169.254.0.0/16
        || (o[0] == 172 && (16..=31).contains(&o[1])) // 172.16.0.0/12
        || (o[0] == 192 && o[1] == 0 && o[2] == 0) // 192.0.0.0/24
        || (o[0] == 192 && o[1] == 168) // 192.168.0.0/16
        || (o[0] & 0xf0) == 224 // 224.0.0.0/4 multicast
        || o[0] >= 240 // 240.0.0.0/4 reserved & broadcast
}

fn is_blocked_ipv6(v6: Ipv6Addr) -> bool {
    let s = v6.segments();
    v6.is_loopback() // ::1
        || v6.is_unspecified() // ::
        || (s[0] & 0xfe00) == 0xfc00 // fc00::/7 ULA
        || (s[0] & 0xffc0) == 0xfe80 // fe80::/10 link-local
        || (s[0] & 0xff00) == 0xff00 // ff00::/8 multicast
        || (s[0] == 0x0064 && s[1] == 0xff9b && s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0) // 64:ff9b::/96 NAT64
        || (s[0] == 0 && s[1] == 0 && s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0xffff)
    // ::ffff:0:0/96 IPv4-mapped
}

/// Return `true` if `ip` falls in any SSRF-prohibited IPv4 or IPv6 range.
pub fn is_blocked_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_blocked_ipv4(v4),
        IpAddr::V6(v6) => is_blocked_ipv6(v6),
    }
}

/// Validated HTTPS webhook target with DNS-pinned socket addresses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedWebhookTarget {
    pub url: String,
    pub host: String,
    pub port: u16,
    pub addrs: Vec<SocketAddr>,
}

#[derive(Debug, Default)]
struct JtiCacheInner {
    order: VecDeque<(String, u64)>,
    active: HashMap<String, u64>,
}

/// Bounded-capacity, TTL-expiring `jti` replay cache.
pub struct JtiReplayCache<C: Clock> {
    max_entries: usize,
    ttl_ms: u64,
    clock: Arc<C>,
    inner: Mutex<JtiCacheInner>,
}

impl<C: Clock> JtiReplayCache<C> {
    /// Create a new `JtiReplayCache` with capacity `max_entries` and `ttl_ms` expiry.
    pub fn new(max_entries: usize, ttl_ms: u64, clock: Arc<C>) -> Self {
        Self {
            max_entries: max_entries.max(1),
            ttl_ms,
            clock,
            inner: Mutex::new(JtiCacheInner::default()),
        }
    }

    fn sweep_expired(inner: &mut JtiCacheInner, now_ms: u64) {
        while inner.order.front().is_some_and(|(_, exp)| now_ms >= *exp) {
            if let Some((expired_jti, exp_at)) = inner.order.pop_front() {
                if inner.active.get(&expired_jti).copied() == Some(exp_at) {
                    inner.active.remove(&expired_jti);
                }
            }
        }
    }

    /// Validate `jti` is non-empty and unseen within its TTL, then record it.
    pub fn check_and_insert(&self, jti: &str) -> Result<(), WebhookError> {
        let trimmed = jti.trim();
        if trimmed.is_empty() {
            return Err(WebhookError::InvalidJti(
                "jti must not be empty".to_string(),
            ));
        }
        let now_ms = self.clock.now_ms();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::sweep_expired(&mut inner, now_ms);
        if inner.active.contains_key(trimmed) {
            return Err(WebhookError::ReplayDetected(trimmed.to_string()));
        }
        while inner.active.len() >= self.max_entries {
            if let Some((oldest_jti, oldest_exp)) = inner.order.pop_front() {
                if inner.active.get(&oldest_jti).copied() == Some(oldest_exp) {
                    inner.active.remove(&oldest_jti);
                }
            }
        }
        let expires_at = now_ms.saturating_add(self.ttl_ms);
        inner.order.push_back((trimmed.to_string(), expires_at));
        inner.active.insert(trimmed.to_string(), expires_at);
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .active
            .len()
    }
}

/// Mint an EdDSA (`Ed25519`) compact JWT with a fresh RFC 9562 UUIDv4 `jti` claim.
pub fn mint_webhook_jwt(
    signer: &dyn JwsSigner,
    task_id: &str,
    now_ms: u64,
    ttl_secs: u64,
) -> Result<(String, String), WebhookError> {
    let jti = generate_uuid_v4().map_err(|e| WebhookError::SigningFailed(e.to_string()))?;
    let now_secs = now_ms / 1_000;
    let claims = json!({
        "iss": signer.kid(),
        "sub": task_id,
        "jti": jti,
        "iat": now_secs,
        "exp": now_secs.saturating_add(ttl_secs),
    });
    let canonical_claims =
        canonicalize_jcs(&claims).map_err(|e| WebhookError::SigningFailed(e.to_string()))?;
    let jws = signer
        .sign_jcs(&canonical_claims)
        .map_err(|e| WebhookError::SigningFailed(e.to_string()))?;
    let payload_b64 = base64url_encode(&canonical_claims);
    Ok((
        format!("{}.{}.{}", jws.protected, payload_b64, jws.signature),
        jti,
    ))
}

/// Send an HTTP POST webhook request using a pre-configured no-redirect client.
pub(super) async fn send_webhook_request(
    client: &reqwest::Client,
    url: &str,
    jwt: &str,
    payload: &Value,
) -> Result<(), WebhookError> {
    let resp = client
        .post(url)
        .bearer_auth(jwt)
        .json(payload)
        .send()
        .await
        .map_err(|e| WebhookError::DeliveryFailed(e.to_string()))?;
    let status = resp.status();
    if status.is_redirection() {
        return Err(WebhookError::RedirectBlocked(status.as_u16()));
    }
    if !status.is_success() {
        return Err(WebhookError::DeliveryFailed(format!(
            "webhook endpoint returned HTTP {}",
            status.as_u16()
        )));
    }
    Ok(())
}

/// SSRF-hardened outbound A2A push-notification guard with DNS pinning,
/// redirect blocking, and bounded TTL `jti` replay protection.
pub struct WebhookGuard<R: DnsResolver, C: Clock> {
    enabled: bool,
    air_gapped: bool,
    dns: Arc<R>,
    clock: Arc<C>,
    jti_cache: JtiReplayCache<C>,
}

impl<R: DnsResolver, C: Clock> WebhookGuard<R, C> {
    /// Construct a new [`WebhookGuard`]. Outbound delivery is hard-blocked unless
    /// `enabled && !air_gapped`.
    pub fn new(enabled: bool, air_gapped: bool, dns: Arc<R>, clock: Arc<C>) -> Self {
        let jti_cache =
            JtiReplayCache::new(DEFAULT_JTI_CACHE_CAP, DEFAULT_JTI_TTL_MS, clock.clone());
        Self {
            enabled,
            air_gapped,
            dns,
            clock,
            jti_cache,
        }
    }

    /// Return `true` only when `--a2a-webhooks` is enabled and `--air-gapped` is false.
    pub fn is_enabled(&self) -> bool {
        self.enabled && !self.air_gapped
    }

    /// Validate an inbound callback `jti` against the bounded TTL replay cache.
    pub fn validate_inbound_jti(&self, jti: &str) -> Result<(), WebhookError> {
        self.jti_cache.check_and_insert(jti)
    }

    /// Validate a webhook URL (HTTPS, no userinfo, non-localhost, all DNS IPs public).
    pub async fn validate_url(
        &self,
        raw_url: &str,
    ) -> Result<ValidatedWebhookTarget, WebhookError> {
        if !self.is_enabled() {
            return Err(WebhookError::Disabled);
        }
        let parsed =
            Url::parse(raw_url.trim()).map_err(|e| WebhookError::InvalidUrl(e.to_string()))?;
        if parsed.scheme() != "https" {
            return Err(WebhookError::InsecureScheme(parsed.scheme().to_string()));
        }
        if !parsed.username().is_empty() || parsed.password().is_some() {
            return Err(WebhookError::UserinfoNotAllowed);
        }
        let Some(raw_host) = parsed.host_str() else {
            return Err(WebhookError::InvalidUrl("missing host".to_string()));
        };
        let host = raw_host
            .trim_start_matches('[')
            .trim_end_matches(']')
            .trim_end_matches('.')
            .to_ascii_lowercase();
        if host.is_empty() || host == "localhost" || host.ends_with(".localhost") {
            return Err(WebhookError::BlockedHost(raw_host.to_string()));
        }
        let port = parsed.port_or_known_default().unwrap_or(443);

        let ips = if let Ok(literal_ip) = host.parse::<IpAddr>() {
            vec![literal_ip]
        } else {
            self.dns.resolve_ips(&host, port).await?
        };
        if ips.is_empty() {
            return Err(WebhookError::EmptyDnsResult(host));
        }
        let mut addrs = Vec::with_capacity(ips.len());
        for ip in ips {
            if is_blocked_ip(ip) {
                return Err(WebhookError::BlockedIp(ip));
            }
            addrs.push(SocketAddr::new(ip, port));
        }
        Ok(ValidatedWebhookTarget {
            url: parsed.to_string(),
            host,
            port,
            addrs,
        })
    }

    /// Build a `reqwest::Client` pinned to `target.addrs` with redirects and proxies disabled.
    pub fn build_pinned_client(
        &self,
        target: &ValidatedWebhookTarget,
    ) -> Result<reqwest::Client, WebhookError> {
        let mut builder = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(WEBHOOK_REQUEST_TIMEOUT);
        if target.host.parse::<IpAddr>().is_err() {
            builder = builder.resolve_to_addrs(&target.host, &target.addrs);
        }
        builder
            .build()
            .map_err(|e| WebhookError::DeliveryFailed(e.to_string()))
    }

    /// Validate `raw_url`, mint a fresh EdDSA JWT (`jti`), and POST the task update.
    pub async fn deliver_task_update(
        &self,
        signer: &dyn JwsSigner,
        raw_url: &str,
        task_id: &str,
        state: A2aV1TaskState,
        notification_token: Option<&str>,
    ) -> Result<String, WebhookError> {
        let target = self.validate_url(raw_url).await?;
        self.deliver_to_target(signer, &target, task_id, state, notification_token)
            .await
    }

    pub(super) async fn deliver_to_target(
        &self,
        signer: &dyn JwsSigner,
        target: &ValidatedWebhookTarget,
        task_id: &str,
        state: A2aV1TaskState,
        notification_token: Option<&str>,
    ) -> Result<String, WebhookError> {
        let client = self.build_pinned_client(target)?;
        let (jwt, jti) =
            mint_webhook_jwt(signer, task_id, self.clock.now_ms(), WEBHOOK_JWT_TTL_SECS)?;
        self.jti_cache.check_and_insert(&jti)?;
        let mut payload = json!({
            "taskId": task_id,
            "state": state,
        });
        if let Some(tok) = notification_token {
            payload["token"] = Value::String(tok.to_string());
        }
        send_webhook_request(&client, &target.url, &jwt, &payload).await?;
        Ok(jti)
    }
}

#[cfg(test)]
#[path = "a2a_webhook_tests.rs"]
mod tests;
