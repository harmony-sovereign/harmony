//! Bearer-token authentication, per-socket-IP sliding-window RPM rate limiting,
//! trusted-proxy CIDR forwarding resolution, failed-auth brute-force throttling,
//! and OpenAI-formatted error responses for the HTTP gateway.

use super::scheduler::QueueTier;
use super::HttpApiState;
use crate::client::SwarmClient;
use anyhow::{bail, Result};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;
use std::collections::{HashMap, VecDeque};
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};
use subtle::ConstantTimeEq;

/// Maximum distinct client IP buckets tracked in memory per rate limiter.
pub(super) const MAX_RATE_LIMIT_BUCKETS: usize = 10_000;

/// Strict per-IP failed authentication limit (attempts per minute), enforced
/// even when `--rate-limit-rpm` is unset.
pub(super) const FAILED_AUTH_MAX_RPM: u32 = 30;

/// Sliding window duration for rate limiting and failed-auth throttling.
pub(super) const RATE_LIMIT_WINDOW: Duration = Duration::from_secs(60);

/// Parsed IPv4 or IPv6 CIDR network block used for `--trusted-proxies`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IpCidr {
    network: IpAddr,
    prefix_len: u8,
}

fn normalize_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(v6) => v6
            .to_ipv4_mapped()
            .map(IpAddr::V4)
            .unwrap_or(IpAddr::V6(v6)),
        v4 @ IpAddr::V4(_) => v4,
    }
}

impl IpCidr {
    /// Parse a CIDR block (e.g. `"10.0.0.0/8"`, `"fd00::/8"`) or single IP (`"127.0.0.1"`).
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            bail!("trusted proxy CIDR must not be empty");
        }
        if let Some((ip_part, prefix_part)) = trimmed.split_once('/') {
            let parsed_ip: IpAddr = ip_part
                .trim()
                .parse()
                .map_err(|e| anyhow::anyhow!("invalid IP in CIDR '{trimmed}': {e}"))?;
            let prefix: u8 = prefix_part
                .trim()
                .parse()
                .map_err(|e| anyhow::anyhow!("invalid prefix length in CIDR '{trimmed}': {e}"))?;
            match parsed_ip {
                IpAddr::V4(v4) => {
                    if prefix > 32 {
                        bail!("IPv4 CIDR prefix length must be <= 32 in '{trimmed}'");
                    }
                    Ok(Self {
                        network: IpAddr::V4(v4),
                        prefix_len: prefix,
                    })
                }
                IpAddr::V6(v6) => {
                    if prefix > 128 {
                        bail!("IPv6 CIDR prefix length must be <= 128 in '{trimmed}'");
                    }
                    if let Some(v4) = v6.to_ipv4_mapped() {
                        if prefix >= 96 {
                            return Ok(Self {
                                network: IpAddr::V4(v4),
                                prefix_len: prefix - 96,
                            });
                        }
                    }
                    Ok(Self {
                        network: IpAddr::V6(v6),
                        prefix_len: prefix,
                    })
                }
            }
        } else {
            let parsed_ip: IpAddr = trimmed
                .parse()
                .map_err(|e| anyhow::anyhow!("invalid IP address '{trimmed}': {e}"))?;
            let normalized = normalize_ip(parsed_ip);
            let prefix_len = match normalized {
                IpAddr::V4(_) => 32,
                IpAddr::V6(_) => 128,
            };
            Ok(Self {
                network: normalized,
                prefix_len,
            })
        }
    }

    /// Return true when `ip` falls inside this CIDR range.
    pub fn contains(&self, ip: IpAddr) -> bool {
        let candidate = normalize_ip(ip);
        match (self.network, candidate) {
            (IpAddr::V4(net), IpAddr::V4(addr)) => {
                let shift = 32u32.saturating_sub(u32::from(self.prefix_len));
                let mask = if self.prefix_len == 0 {
                    0u32
                } else {
                    u32::MAX.checked_shl(shift).unwrap_or(0)
                };
                (u32::from(net) & mask) == (u32::from(addr) & mask)
            }
            (IpAddr::V6(net), IpAddr::V6(addr)) => {
                let shift = 128u32.saturating_sub(u32::from(self.prefix_len));
                let mask = if self.prefix_len == 0 {
                    0u128
                } else {
                    u128::MAX.checked_shl(shift).unwrap_or(0)
                };
                (u128::from(net) & mask) == (u128::from(addr) & mask)
            }
            _ => false,
        }
    }
}

/// Parse and validate a list of `--trusted-proxies` CIDR/IP strings.
pub fn parse_trusted_proxies(raw: &[String]) -> Result<Vec<IpCidr>> {
    let mut out = Vec::new();
    for item in raw {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cidr = IpCidr::parse(trimmed)?;
        if !out.contains(&cidr) {
            out.push(cidr);
        }
    }
    Ok(out)
}

/// Bounded per-IP sliding-window timestamp tracker.
#[derive(Debug)]
pub(super) struct SlidingWindowRateLimiter {
    buckets: HashMap<String, VecDeque<Instant>>,
    max_buckets: usize,
    window: Duration,
}

impl SlidingWindowRateLimiter {
    pub(super) fn new(max_buckets: usize, window: Duration) -> Self {
        Self {
            buckets: HashMap::new(),
            max_buckets: max_buckets.max(1),
            window,
        }
    }

    #[cfg(test)]
    pub(super) fn bucket_count(&self) -> usize {
        self.buckets.len()
    }

    fn prune_queue(queue: &mut VecDeque<Instant>, window: Duration, now: Instant) {
        while queue
            .front()
            .is_some_and(|seen| now.saturating_duration_since(*seen) > window)
        {
            let _ = queue.pop_front();
        }
    }

    fn ensure_capacity_for(&mut self, incoming_key: &str, now: Instant) {
        if self.buckets.contains_key(incoming_key) || self.buckets.len() < self.max_buckets {
            return;
        }
        let window = self.window;
        self.buckets.retain(|_, queue| {
            Self::prune_queue(queue, window, now);
            !queue.is_empty()
        });
        while self.buckets.len() >= self.max_buckets {
            let Some(oldest_key) = self
                .buckets
                .iter()
                .min_by_key(|(_, queue)| queue.back().copied())
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            self.buckets.remove(&oldest_key);
        }
    }

    pub(super) fn is_limited(&mut self, key: &str, limit: u32, now: Instant) -> bool {
        let Some(queue) = self.buckets.get_mut(key) else {
            return false;
        };
        Self::prune_queue(queue, self.window, now);
        if queue.is_empty() {
            self.buckets.remove(key);
            return false;
        }
        queue.len() >= limit as usize
    }

    pub(super) fn record_and_check(&mut self, key: &str, limit: u32, now: Instant) -> bool {
        self.ensure_capacity_for(key, now);
        let queue = self.buckets.entry(key.to_string()).or_default();
        Self::prune_queue(queue, self.window, now);
        if queue.len() >= limit as usize {
            return false;
        }
        queue.push_back(now);
        true
    }

    pub(super) fn record_event(&mut self, key: &str, now: Instant) {
        self.ensure_capacity_for(key, now);
        let queue = self.buckets.entry(key.to_string()).or_default();
        Self::prune_queue(queue, self.window, now);
        queue.push_back(now);
    }
}

/// Resolve the rate-limiting client IP key strictly from the peer TCP `SocketAddr`,
/// trusting `X-Forwarded-For` / `X-Real-IP` **only** when `peer_addr` matches `trusted_proxies`.
pub(super) fn resolve_client_ip(
    trusted_proxies: &[IpCidr],
    peer_addr: Option<SocketAddr>,
    headers: &HeaderMap,
) -> String {
    let Some(sock) = peer_addr else {
        return "local-unknown".to_string();
    };
    let socket_ip = normalize_ip(sock.ip());
    if !trusted_proxies.iter().any(|cidr| cidr.contains(socket_ip)) {
        return socket_ip.to_string();
    }

    if let Some(xff) = headers.get("x-forwarded-for").and_then(|v| v.to_str().ok()) {
        let parsed: Vec<IpAddr> = xff
            .split(',')
            .filter_map(|part| part.trim().parse::<IpAddr>().ok().map(normalize_ip))
            .collect();
        if let Some(untrusted) = parsed
            .iter()
            .rev()
            .find(|ip| !trusted_proxies.iter().any(|cidr| cidr.contains(**ip)))
        {
            return untrusted.to_string();
        }
        if let Some(first) = parsed.first() {
            return first.to_string();
        }
    }

    if let Some(real_ip) = headers
        .get("x-real-ip")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<IpAddr>().ok())
        .map(normalize_ip)
    {
        return real_ip.to_string();
    }

    socket_ip.to_string()
}

pub(super) fn error_response(status: StatusCode, message: String) -> Response {
    openai_error_response(status, message, "invalid_request_error", None)
}

pub(super) fn openai_error_response(
    status: StatusCode,
    message: String,
    error_type: &str,
    code: Option<&str>,
) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message,
                "type": error_type,
                "code": code,
            }
        })),
    )
        .into_response()
}

pub(super) fn target_unavailable_response(client: &SwarmClient, err: anyhow::Error) -> Response {
    let missing_desc = match client.missing_layer_ranges() {
        Ok(ranges) if !ranges.is_empty() => {
            let formatted: Vec<String> = ranges
                .iter()
                .map(|r| format!("{}..{}", r.start, r.end))
                .collect();
            format!(
                "Incomplete swarm layer coverage: missing layer slice(s) [{}]. Start worker(s) with `--layers auto` or explicit slice ranges.",
                formatted.join(", ")
            )
        }
        _ => format!("No ready target in the swarm: {err:#}"),
    };
    openai_error_response(
        StatusCode::SERVICE_UNAVAILABLE,
        missing_desc,
        "service_unavailable_error",
        Some("incomplete_layer_coverage"),
    )
}

fn bearer_token(headers: &HeaderMap) -> Option<&str> {
    let value = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())?;
    value.strip_prefix("Bearer ")
}

/// Compare two bearer tokens in constant time over fixed-length BLAKE3 digests
/// using `subtle::ConstantTimeEq`, preventing length-oracle side-channel leaks.
pub(super) fn constant_time_token_eq(provided: &str, expected: &str) -> bool {
    let provided_digest = blake3::hash(provided.as_bytes());
    let expected_digest = blake3::hash(expected.as_bytes());
    bool::from(provided_digest.as_bytes().ct_eq(expected_digest.as_bytes()))
}

pub(super) async fn authorize_and_rate_limit(
    state: &HttpApiState,
    peer_addr: Option<SocketAddr>,
    headers: &HeaderMap,
    count_request: bool,
) -> std::result::Result<(), Box<Response>> {
    let client_key = resolve_client_ip(&state.trusted_proxies, peer_addr, headers);
    let now = Instant::now();
    let expected_api_key = state.current_api_key();

    if expected_api_key.is_some() {
        let mut failed = state.failed_auth_limiter.lock().await;
        if failed.is_limited(&client_key, FAILED_AUTH_MAX_RPM, now) {
            tracing::warn!(
                target: "harmony::security_audit",
                event = "auth_rate_limited",
                peer_or_ip = %client_key,
                limit_rpm = FAILED_AUTH_MAX_RPM,
                "blocked HTTP request after failed-authentication burst"
            );
            return Err(Box::new(openai_error_response(
                StatusCode::TOO_MANY_REQUESTS,
                format!(
                    "Too many failed authentication attempts: max {FAILED_AUTH_MAX_RPM} per minute"
                ),
                "rate_limit_error",
                Some("rate_limit_exceeded"),
            )));
        }
    }

    if let Some(limit) = state.rate_limit_rpm {
        let mut limiter = state.rate_limiter.lock().await;
        if !limiter.record_and_check(&client_key, limit, now) {
            tracing::warn!(
                target: "harmony::security_audit",
                event = "rate_limit_exceeded",
                peer_or_ip = %client_key,
                limit_rpm = limit,
                "HTTP request rate limit exceeded"
            );
            return Err(Box::new(openai_error_response(
                StatusCode::TOO_MANY_REQUESTS,
                format!("Rate limit exceeded: max {limit} requests per minute"),
                "rate_limit_error",
                Some("rate_limit_exceeded"),
            )));
        }
    }

    if let Some(expected) = expected_api_key {
        let Some(got) = bearer_token(headers) else {
            state
                .failed_auth_limiter
                .lock()
                .await
                .record_event(&client_key, now);
            tracing::warn!(
                target: "harmony::security_audit",
                event = "auth_failed",
                peer_or_ip = %client_key,
                reason = "missing_bearer_token",
                "rejected HTTP request without Bearer token"
            );
            return Err(Box::new(openai_error_response(
                StatusCode::UNAUTHORIZED,
                "Missing bearer token".to_string(),
                "invalid_request_error",
                Some("invalid_api_key"),
            )));
        };
        if !constant_time_token_eq(got, &expected) {
            state
                .failed_auth_limiter
                .lock()
                .await
                .record_event(&client_key, now);
            tracing::warn!(
                target: "harmony::security_audit",
                event = "auth_failed",
                peer_or_ip = %client_key,
                reason = "invalid_bearer_token",
                "rejected HTTP request with invalid Bearer token"
            );
            return Err(Box::new(openai_error_response(
                StatusCode::UNAUTHORIZED,
                "Incorrect API key provided".to_string(),
                "invalid_request_error",
                Some("invalid_api_key"),
            )));
        }
    }

    if count_request {
        state.requests_total.fetch_add(1, Ordering::Relaxed);
    }

    Ok(())
}

/// Authenticate `X-Swarm-Peer-Id` against `PeerRegistry::is_verified_contributor`
/// to prevent unverified header spoofing of contributor queue priority.
pub(super) fn resolve_caller_queue_tier(state: &HttpApiState, headers: &HeaderMap) -> QueueTier {
    let maybe_peer = headers
        .get("x-swarm-peer-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if maybe_peer.is_some_and(|peer_id| state.net.registry().is_verified_contributor(peer_id)) {
        QueueTier::Contributor
    } else {
        QueueTier::Consumer
    }
}
