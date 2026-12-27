//! Multi-candidate direct route resolution for Stage `i -> i+1` chaining.
//!
//! Resolves ordered dial candidates for a target peer across loopback
//! multi-GPU shortcuts, explicit `--advertise-addr` / `HARMONY_ADVERTISE_ADDR`
//! endpoints, hop-carried `PipelineHop.listen_addr` hints (avoiding
//! gossip-before-inference races), and observed socket addresses.

use super::dialable_addr;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::time::Duration;

/// Default bounded dial timeout for direct Stage `i -> i+1` hops.
///
/// Long enough for cold Wi-Fi / K3s CNI handshakes while staying well below
/// [`crate::transport::TransportConfig::request_timeout`].
pub const DEFAULT_HOP_DIAL_TIMEOUT: Duration = Duration::from_millis(1500);

/// Resolves ordered, deduplicated [`SocketAddr`] candidates for direct peer-to-peer
/// stage chaining.
#[derive(Debug, Clone)]
pub struct DirectRouteResolver {
    local_listen_addr: SocketAddr,
    advertise_addr: Option<SocketAddr>,
    hop_dial_timeout: Duration,
}

impl DirectRouteResolver {
    /// Create a new resolver from the node's bound listen address, optional
    /// `--advertise-addr`, and bounded hop dial timeout.
    pub fn new(
        local_listen_addr: SocketAddr,
        advertise_addr: Option<SocketAddr>,
        hop_dial_timeout: Duration,
    ) -> Self {
        Self {
            local_listen_addr,
            advertise_addr,
            hop_dial_timeout: hop_dial_timeout.max(Duration::from_millis(100)),
        }
    }

    /// Configured bounded dial timeout for direct stage hops.
    pub fn hop_dial_timeout(&self) -> Duration {
        self.hop_dial_timeout
    }

    /// Effective local host IP used to detect same-host multi-GPU peers.
    fn local_host_ips(&self) -> Vec<IpAddr> {
        let mut ips = Vec::new();
        if let Some(adv) = self.advertise_addr {
            if !adv.ip().is_unspecified() {
                ips.push(adv.ip());
            }
        }
        if !self.local_listen_addr.ip().is_unspecified()
            && !ips.contains(&self.local_listen_addr.ip())
        {
            ips.push(self.local_listen_addr.ip());
        }
        ips
    }

    /// Return `true` when `addr` targets the same host as this node.
    fn is_same_host(&self, addr: SocketAddr) -> bool {
        if addr.ip().is_loopback() {
            return true;
        }
        self.local_host_ips().contains(&addr.ip())
    }

    /// Resolve ordered, deduplicated dial candidates for a downstream hop.
    ///
    /// Priority order:
    /// 1. Same-host loopback shortcut (`127.0.0.1:<port>` or `[::1]:<port>`) when
    ///    any candidate shares our host IP or is already loopback.
    /// 2. Registered `PeerCapability.listen_addr` (if dialable).
    /// 3. Hop-carried `PipelineHop.listen_addr` (avoids gossip-before-inference race).
    /// 4. Observed QUIC `remote_addr` or explicit `bootstrap_addr`.
    pub fn resolve_candidates(
        &self,
        registered_listen_addr: Option<&str>,
        hop_listen_addr: Option<&str>,
        observed_remote_addr: Option<SocketAddr>,
        bootstrap_addr: Option<SocketAddr>,
    ) -> Vec<SocketAddr> {
        let mut raw_candidates = Vec::new();
        if let Some(addr) = registered_listen_addr.and_then(dialable_addr) {
            raw_candidates.push(addr);
        }
        if let Some(addr) = hop_listen_addr.and_then(dialable_addr) {
            raw_candidates.push(addr);
        }
        if let Some(addr) = observed_remote_addr
            .filter(|a| a.port() != 0 && !a.ip().is_unspecified() && !a.ip().is_multicast())
        {
            raw_candidates.push(addr);
        }
        if let Some(addr) = bootstrap_addr
            .filter(|a| a.port() != 0 && !a.ip().is_unspecified() && !a.ip().is_multicast())
        {
            raw_candidates.push(addr);
        }

        let mut ordered = Vec::with_capacity(raw_candidates.len() + 1);
        for &cand in &raw_candidates {
            if self.is_same_host(cand) {
                let loopback = match cand {
                    SocketAddr::V4(v4) => {
                        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), v4.port())
                    }
                    SocketAddr::V6(v6) => {
                        SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), v6.port())
                    }
                };
                if !ordered.contains(&loopback) {
                    ordered.push(loopback);
                }
            }
        }
        for cand in raw_candidates {
            if !ordered.contains(&cand) {
                ordered.push(cand);
            }
        }
        ordered
    }
}

#[cfg(test)]
#[path = "direct_route_tests.rs"]
mod tests;
