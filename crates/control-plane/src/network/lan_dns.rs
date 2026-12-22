//! Zero-config LAN UDP broadcast discovery beacons and Kubernetes/SRV/A/AAAA
//! DNS seed peer resolution loops.
//!
//! Both discovery paths produce unauthenticated dial hints only: peers must
//! still pass pinned-identity TLS, admission proofs, and allowlist validation.

use super::admission::{constant_time_tag_eq, hex_decode, hex_encode, lan_beacon_tag};
use super::rejection_log::{RejectionReason, RejectionStage};
use super::{
    lock, now_unix_ms, short, ControlPlaneNetwork, DEFAULT_QUIC_PORT, DIAL_BACKOFF,
    LAN_BEACON_MAGIC,
};
use crate::discovery::{DiscoveryError, Result as DiscoveryResult};
use hickory_resolver::config::ResolverOpts;
use hickory_resolver::TokioResolver;
use protocol::serialization::WIRE_VERSION;
use protocol::PeerId;
use std::collections::{HashMap, HashSet};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::UdpSocket;
use tokio::sync::watch;
use tokio::task::JoinSet;
use tracing::{debug, warn};

#[derive(Debug, Clone)]
pub(super) struct LanBeacon {
    pub(super) peer_id: PeerId,
    pub(super) listen_port: u16,
    pub(super) wire_version: u8,
    pub(super) vocab_fingerprint: u64,
    pub(super) timestamp_ms: u64,
    pub(super) nonce: u64,
    pub(super) admission_tag_hex: Option<String>,
}

impl LanBeacon {
    pub(super) fn encode(&self) -> String {
        let tag = self.admission_tag_hex.as_deref().unwrap_or("");
        format!(
            "{LAN_BEACON_MAGIC}|{}|{}|{}|{}|{}|{}|{}",
            self.peer_id,
            self.listen_port,
            self.wire_version,
            self.vocab_fingerprint,
            self.timestamp_ms,
            self.nonce,
            tag
        )
    }

    pub(super) fn decode(payload: &str) -> Option<Self> {
        let mut parts = payload.trim().split('|');
        if parts.next()? != LAN_BEACON_MAGIC {
            return None;
        }
        let peer_id = parts.next()?.to_string();
        let listen_port = parts.next()?.parse().ok()?;
        let wire_version = parts.next()?.parse().ok()?;
        let vocab_fingerprint = parts.next()?.parse().ok()?;
        let timestamp_ms = parts.next()?.parse().ok()?;
        let nonce = parts.next()?.parse().ok()?;
        let admission_tag_hex = parts
            .next()
            .map(str::trim)
            .filter(|tag| !tag.is_empty())
            .map(ToOwned::to_owned);
        if parts.next().is_some() || peer_id.is_empty() || listen_port == 0 {
            return None;
        }
        Some(Self {
            peer_id,
            listen_port,
            wire_version,
            vocab_fingerprint,
            timestamp_ms,
            nonce,
            admission_tag_hex,
        })
    }
}

pub(super) fn bind_lan_socket(port: u16) -> std::io::Result<std::net::UdpSocket> {
    use socket2::{Domain, Protocol, Socket, Type};

    let socket = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
    socket.set_reuse_address(true)?;
    #[cfg(unix)]
    socket.set_reuse_port(true)?;
    socket.set_broadcast(true)?;
    socket.bind(&SocketAddr::from(([0, 0, 0, 0], port)).into())?;
    socket.set_nonblocking(true)?;
    Ok(socket.into())
}

fn bind_loopback_beacon_sender() -> std::io::Result<UdpSocket> {
    let std_sock = std::net::UdpSocket::bind(SocketAddr::from(([127, 0, 0, 1], 0)))?;
    std_sock.set_broadcast(true)?;
    std_sock.set_nonblocking(true)?;
    UdpSocket::from_std(std_sock)
}

/// Summary of an active peer observed on a read-only LAN discovery beacon sweep.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LanBeaconSummary {
    pub peer_id: PeerId,
    pub addr: SocketAddr,
    pub wire_version: u8,
    pub vocab_fingerprint: u64,
}

/// Perform a bounded read-only UDP sweep for LAN discovery beacons on `port`.
///
/// Any bind failure (such as an existing daemon holding the port exclusively) is
/// logged at `debug` level and returns an empty list rather than failing scans.
pub async fn sweep_lan_beacons(
    port: u16,
    duration: Duration,
    admission_secret: Option<&[u8; 32]>,
) -> Vec<LanBeaconSummary> {
    let std_socket = match bind_lan_socket(port) {
        Ok(sock) => sock,
        Err(e) => {
            debug!(port, error = %e, "LAN sweep skipped: cannot bind UDP beacon socket");
            return Vec::new();
        }
    };
    let socket = match UdpSocket::from_std(std_socket) {
        Ok(sock) => sock,
        Err(e) => {
            debug!(port, error = %e, "LAN sweep skipped: cannot wrap UDP socket");
            return Vec::new();
        }
    };

    let deadline = tokio::time::Instant::now() + duration;
    let mut seen: HashMap<PeerId, LanBeaconSummary> = HashMap::new();
    let mut buf = [0u8; 512];

    while tokio::time::Instant::now() < deadline {
        let Ok(recv) = tokio::time::timeout_at(deadline, socket.recv_from(&mut buf)).await else {
            break;
        };
        let Ok((len, from)) = recv else {
            break;
        };
        let Ok(text) = std::str::from_utf8(&buf[..len]) else {
            continue;
        };
        let Some(beacon) = LanBeacon::decode(text) else {
            continue;
        };
        if beacon.wire_version != WIRE_VERSION {
            continue;
        }
        if let Some(secret_key) = admission_secret {
            let age = now_unix_ms().abs_diff(beacon.timestamp_ms);
            if age > 30_000 {
                continue;
            }
            let Some(tag_hex) = beacon.admission_tag_hex.as_deref() else {
                continue;
            };
            let Some(decoded) = hex_decode(tag_hex) else {
                continue;
            };
            let expected = lan_beacon_tag(
                secret_key,
                &beacon.peer_id,
                beacon.listen_port,
                beacon.wire_version,
                beacon.vocab_fingerprint,
                beacon.timestamp_ms,
                beacon.nonce,
            );
            if !constant_time_tag_eq(&decoded, &expected) {
                continue;
            }
        }
        let addr = SocketAddr::new(from.ip(), beacon.listen_port);
        seen.entry(beacon.peer_id.clone())
            .or_insert(LanBeaconSummary {
                peer_id: beacon.peer_id,
                addr,
                wire_version: beacon.wire_version,
                vocab_fingerprint: beacon.vocab_fingerprint,
            });
    }

    let mut out: Vec<LanBeaconSummary> = seen.into_values().collect();
    out.sort_by(|a, b| a.peer_id.cmp(&b.peer_id));
    out
}

pub(super) fn prune_dns_connected(
    connected: &mut HashMap<SocketAddr, PeerId>,
    candidates: &HashSet<SocketAddr>,
    mut peer_is_connected: impl FnMut(&str) -> bool,
) {
    connected.retain(|addr, peer| candidates.contains(addr) && peer_is_connected(peer));
}

pub(super) fn parse_dns_seed(seed: &str) -> DiscoveryResult<(String, u16)> {
    let trimmed = seed.trim();
    if trimmed.is_empty() {
        return Err(DiscoveryError::BootstrapFailed("empty DNS seed".into()));
    }
    if let Ok(sock) = trimmed.parse::<SocketAddr>() {
        return Ok((sock.ip().to_string(), sock.port()));
    }
    if let Ok(ip) = trimmed.parse::<IpAddr>() {
        return Ok((ip.to_string(), DEFAULT_QUIC_PORT));
    }
    if let Some(rest) = trimmed.strip_prefix('[') {
        let (ip_part, after) = rest.split_once(']').ok_or_else(|| {
            DiscoveryError::BootstrapFailed(format!("invalid DNS seed '{trimmed}'"))
        })?;
        if ip_part.is_empty() {
            return Err(DiscoveryError::BootstrapFailed(format!(
                "invalid DNS seed '{trimmed}'"
            )));
        }
        if after.is_empty() {
            return Ok((ip_part.to_string(), DEFAULT_QUIC_PORT));
        }
        let port_str = after.strip_prefix(':').ok_or_else(|| {
            DiscoveryError::BootstrapFailed(format!("invalid DNS seed '{trimmed}'"))
        })?;
        let port: u16 = port_str.parse().map_err(|_| {
            DiscoveryError::BootstrapFailed(format!("invalid DNS seed port in '{trimmed}'"))
        })?;
        if port == 0 {
            return Err(DiscoveryError::BootstrapFailed(format!(
                "DNS seed port must be non-zero in '{trimmed}'"
            )));
        }
        return Ok((ip_part.to_string(), port));
    }
    if let Some((host, port_str)) = trimmed.rsplit_once(':') {
        if !host.contains(':') {
            let host = host.trim();
            let port: u16 = port_str.trim().parse().map_err(|_| {
                DiscoveryError::BootstrapFailed(format!("invalid DNS seed port in '{trimmed}'"))
            })?;
            if host.is_empty() || port == 0 {
                return Err(DiscoveryError::BootstrapFailed(format!(
                    "invalid DNS seed '{trimmed}'"
                )));
            }
            return Ok((host.to_string(), port));
        }
    }
    Ok((trimmed.to_string(), DEFAULT_QUIC_PORT))
}

pub(super) fn is_self_dns_candidate(
    addr: SocketAddr,
    local_addr: Option<SocketAddr>,
    mut is_local_ip: impl FnMut(IpAddr) -> bool,
) -> bool {
    if Some(addr) == local_addr {
        return true;
    }
    if let Some(local) = local_addr {
        if local.port() == addr.port() && local.ip().is_unspecified() {
            return addr.ip().is_loopback() || is_local_ip(addr.ip());
        }
    }
    false
}

fn can_bind_local_ip(ip: IpAddr) -> bool {
    std::net::UdpSocket::bind(SocketAddr::new(ip, 0)).is_ok()
}

pub(super) fn build_dns_resolver_with<F, E>(load_system_builder: F) -> Result<TokioResolver, String>
where
    F: FnOnce() -> Result<
        hickory_resolver::ResolverBuilder<hickory_resolver::net::runtime::TokioRuntimeProvider>,
        E,
    >,
    E: std::fmt::Display,
{
    let mut builder = load_system_builder().map_err(|e| {
        format!("OS DNS configuration unavailable (refusing public DNS fallback): {e}")
    })?;
    *builder.options_mut() = ResolverOpts::default();
    builder.build().map_err(|e| e.to_string())
}

pub(super) fn build_dns_resolver() -> Result<TokioResolver, String> {
    build_dns_resolver_with(TokioResolver::builder_tokio)
}
impl ControlPlaneNetwork {
    pub(super) fn local_lan_beacon(&self) -> Option<LanBeacon> {
        let local = self.local.read().ok()?;
        let capability = local.capability.as_ref()?;
        let vocab_fingerprint = capability.vocab_fingerprint;
        let port = self.transport.local_addr().ok()?.port();
        let timestamp_ms = now_unix_ms();
        let nonce = self.nonce.fetch_add(1, Ordering::Relaxed);
        let admission_tag_hex = self.admission.as_ref().map(|admission| {
            let tag = lan_beacon_tag(
                &admission.secret_key,
                self.local_peer_id(),
                port,
                WIRE_VERSION,
                vocab_fingerprint,
                timestamp_ms,
                nonce,
            );
            hex_encode(&tag)
        });
        Some(LanBeacon {
            peer_id: self.local_peer_id().clone(),
            listen_port: port,
            wire_version: WIRE_VERSION,
            vocab_fingerprint,
            timestamp_ms,
            nonce,
            admission_tag_hex,
        })
    }

    pub(super) fn verify_lan_beacon_admission(&self, beacon: &LanBeacon) -> bool {
        let Some(admission) = self.admission.as_ref() else {
            return true;
        };
        let now = now_unix_ms();
        let age = now.abs_diff(beacon.timestamp_ms);
        if age > admission.max_clock_skew.as_millis() as u64 {
            return false;
        }
        let Some(tag_hex) = beacon.admission_tag_hex.as_deref() else {
            return false;
        };
        let Some(decoded) = hex_decode(tag_hex) else {
            return false;
        };
        let expected = lan_beacon_tag(
            &admission.secret_key,
            &beacon.peer_id,
            beacon.listen_port,
            beacon.wire_version,
            beacon.vocab_fingerprint,
            beacon.timestamp_ms,
            beacon.nonce,
        );
        if !constant_time_tag_eq(&decoded, &expected) {
            return false;
        }
        self.record_admission_nonce_at(
            &beacon.peer_id,
            beacon.timestamp_ms,
            beacon.nonce,
            admission.max_clock_skew,
            now,
        )
    }

    pub(super) fn should_ignore_lan_beacon_peer(&self, peer_id: &str) -> bool {
        self.local_register().is_none()
            || self.transport.is_connected(peer_id)
            || self.registry.contains(peer_id)
            || lock(&self.mesh).contains(peer_id)
            || !self.registry.is_allowed_peer(peer_id)
    }

    fn try_claim_dns_dial(&self, addr: SocketAddr) -> bool {
        let mut attempts = lock(&self.dns_dial_attempts);
        match attempts.get(&addr) {
            Some(last) if last.elapsed() < DIAL_BACKOFF => false,
            _ => {
                attempts.insert(addr, Instant::now());
                true
            }
        }
    }

    pub(super) async fn resolve_seed_addrs(
        resolver: &TokioResolver,
        seed: &str,
    ) -> DiscoveryResult<Vec<SocketAddr>> {
        if let Ok(addr) = seed.trim().parse::<SocketAddr>() {
            return Ok(vec![addr]);
        }
        let (host, port) = parse_dns_seed(seed)?;

        let mut out = Vec::new();
        if host.starts_with('_') {
            let srv = resolver
                .srv_lookup(host.as_str())
                .await
                .map_err(|e| DiscoveryError::DhtError(format!("SRV lookup {host}: {e}")))?;
            for record in srv.answers() {
                let hickory_resolver::proto::rr::RData::SRV(srv_data) = &record.data else {
                    continue;
                };
                let target = srv_data.target.to_utf8();
                let srv_port = if srv_data.port == 0 {
                    port
                } else {
                    srv_data.port
                };
                let ips = resolver.lookup_ip(target.as_str()).await.map_err(|e| {
                    DiscoveryError::DhtError(format!("SRV target lookup {target}: {e}"))
                })?;
                for ip in ips {
                    out.push(SocketAddr::new(ip, srv_port));
                }
            }
        } else {
            let ips = resolver
                .lookup_ip(host.as_str())
                .await
                .map_err(|e| DiscoveryError::DhtError(format!("A/AAAA lookup {host}: {e}")))?;
            for ip in ips {
                out.push(SocketAddr::new(ip, port));
            }
        }

        let mut dedup = HashSet::new();
        out.retain(|addr| dedup.insert(*addr));
        Ok(out)
    }

    /// Resolve configured `--dns-seed` entries once at startup, dial non-self peers,
    /// and add connected peers to the bootstrap list for layer claiming / registration.
    pub async fn bootstrap_dns_seeds(self: &Arc<Self>) -> usize {
        if self.cfg.dns_seeds.is_empty() {
            return 0;
        }
        let resolver = match build_dns_resolver() {
            Ok(resolver) => resolver,
            Err(error) => {
                debug!(%error, "failed to initialize DNS resolver");
                return 0;
            }
        };
        let mut candidates = HashSet::new();
        for seed in &self.cfg.dns_seeds {
            match Self::resolve_seed_addrs(&resolver, seed).await {
                Ok(addrs) => candidates.extend(addrs),
                Err(e) => debug!(seed = %seed, error = %e, "initial DNS seed resolution failed"),
            }
        }

        let local_addr = self.local_addr().ok();
        let mut joins = JoinSet::new();
        for addr in candidates {
            if is_self_dns_candidate(addr, local_addr, can_bind_local_ip) {
                continue;
            }
            let net_clone = self.clone();
            joins.spawn(async move {
                let connect_timeout = net_clone.cfg.transport.connect_timeout;
                let peer = net_clone
                    .transport
                    .connect_within(addr, None, connect_timeout)
                    .await
                    .map_err(DiscoveryError::from)?;
                if &peer == net_clone.local_peer_id() {
                    return Ok::<Option<(SocketAddr, PeerId)>, DiscoveryError>(None);
                }
                if !net_clone.registry.is_allowed_peer(&peer) {
                    net_clone.transport.disconnect(&peer);
                    return Err(DiscoveryError::Rejected(
                        "DNS discovered peer is not in the allowlist".into(),
                    ));
                }
                Ok(Some((addr, peer)))
            });
        }

        let mut connected = 0usize;
        while let Some(done) = joins.join_next().await {
            match done {
                Ok(Ok(Some((addr, peer)))) => {
                    lock(&self.dns_dial_attempts).insert(addr, Instant::now());
                    lock(&self.bootstrap_addrs).insert(peer.clone(), addr);
                    {
                        let mut known = lock(&self.bootstrap);
                        if !known.contains(&peer) {
                            known.push(peer.clone());
                        }
                    }
                    let _ = self.ping_peer(&peer).await;
                    connected += 1;
                }
                Ok(Ok(None)) => {}
                Ok(Err(e)) => debug!(error = %e, "initial DNS seed dial failed"),
                Err(e) => debug!(error = %e, "initial DNS seed dial task failed"),
            }
        }
        connected
    }
    pub(super) async fn lan_discovery_loop(net: Arc<Self>, mut shutdown: watch::Receiver<bool>) {
        let std_socket = match bind_lan_socket(net.cfg.lan_discovery_port) {
            Ok(sock) => sock,
            Err(e) => {
                warn!(
                    port = net.cfg.lan_discovery_port,
                    error = %e,
                    "LAN discovery disabled: cannot bind UDP beacon socket"
                );
                return;
            }
        };
        let socket = match UdpSocket::from_std(std_socket) {
            Ok(sock) => sock,
            Err(e) => {
                warn!(error = %e, "LAN discovery disabled: cannot use UDP beacon socket");
                return;
            }
        };
        let broadcast_target =
            SocketAddr::new(IpAddr::V4(Ipv4Addr::BROADCAST), net.cfg.lan_discovery_port);
        let loopback_broadcast_target =
            SocketAddr::from(([127, 255, 255, 255], net.cfg.lan_discovery_port));
        let loopback_target = SocketAddr::from(([127, 0, 0, 1], net.cfg.lan_discovery_port));
        let mut ticker = tokio::time::interval(
            net.cfg
                .lan_discovery_interval
                .max(Duration::from_millis(250)),
        );
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut buf = [0u8; 512];

        loop {
            tokio::select! {
                _ = ticker.tick() => {
                    if !net.cfg.listen_addr.ip().is_loopback() {
                        if let Some(beacon) = net.local_lan_beacon() {
                            let payload = beacon.encode();
                            if let Err(e) = socket.send_to(payload.as_bytes(), broadcast_target).await {
                                debug!(error = %e, "LAN beacon send failed");
                            }
                        }
                    }
                    if let Some(beacon) = net.local_lan_beacon() {
                        // Send loopback beacons from a fresh ephemeral socket so SO_REUSEPORT
                        // (Linux) distributes packets across listeners instead of pinning all
                        // nodes onto one 4-tuple hash bucket, and also target 127.255.255.255
                        // so Winsock (Windows) delivers to every co-located socket rather than
                        // only the first-bound listener.
                        match bind_loopback_beacon_sender() {
                            Ok(sender) => {
                                let bcast_payload = beacon.encode();
                                if let Err(e) = sender
                                    .send_to(bcast_payload.as_bytes(), loopback_broadcast_target)
                                    .await
                                {
                                    debug!(error = %e, "LAN loopback broadcast beacon send failed");
                                }
                                if let Some(unicast_beacon) = net.local_lan_beacon() {
                                    let unicast_payload = unicast_beacon.encode();
                                    if let Err(e) = sender
                                        .send_to(unicast_payload.as_bytes(), loopback_target)
                                        .await
                                    {
                                        debug!(error = %e, "LAN loopback beacon send failed");
                                    }
                                }
                            }
                            Err(e) => {
                                debug!(error = %e, "LAN loopback beacon sender bind failed");
                                let payload = beacon.encode();
                                if let Err(err) = socket.send_to(payload.as_bytes(), loopback_target).await {
                                    debug!(error = %err, "LAN loopback beacon send failed");
                                }
                            }
                        }
                    }
                }
                recv = socket.recv_from(&mut buf) => {
                    let (len, from) = match recv {
                        Ok(v) => v,
                        Err(e) => {
                            debug!(error = %e, "LAN beacon receive failed");
                            continue;
                        }
                    };
                    let Ok(text) = std::str::from_utf8(&buf[..len]) else {
                        continue;
                    };
                    let Some(beacon) = LanBeacon::decode(text) else {
                        continue;
                    };
                    if beacon.wire_version != WIRE_VERSION || beacon.peer_id == *net.local_peer_id() {
                        continue;
                    }
                    if !net.registry.is_allowed_peer(&beacon.peer_id) {
                        let reason = if net.is_peer_revoked(&beacon.peer_id) {
                            RejectionReason::PeerRevoked
                        } else {
                            RejectionReason::PeerNotInAllowlist
                        };
                        net.rejection_limiter.emit_rejection_warn(
                            Some(&beacon.peer_id),
                            Some(from),
                            RejectionStage::LanBeacon,
                            reason,
                        );
                        continue;
                    }
                    if net.should_ignore_lan_beacon_peer(&beacon.peer_id) {
                        continue;
                    }
                    if !net.verify_lan_beacon_admission(&beacon) {
                        net.rejection_limiter.emit_rejection_warn(
                            Some(&beacon.peer_id),
                            Some(from),
                            RejectionStage::LanBeacon,
                            RejectionReason::AdmissionProofInvalid,
                        );
                        continue;
                    }

                    let local_vocab = net
                        .local
                        .read()
                        .ok()
                        .and_then(|l| l.capability.as_ref().map(|c| c.vocab_fingerprint))
                        .unwrap_or(net.cfg.plan.vocab_fingerprint);
                    if local_vocab != 0
                        && beacon.vocab_fingerprint != 0
                        && beacon.vocab_fingerprint != local_vocab
                    {
                        continue;
                    }
                    if !net.try_claim_dial(&beacon.peer_id) {
                        continue;
                    }

                    // LAN beacons are dial hints only; pinned TLS identity + PeerRegister authenticate.
                    let addr = SocketAddr::new(from.ip(), beacon.listen_port);
                    net.joins_in_flight.fetch_add(1, Ordering::SeqCst);
                    let net_clone = net.clone();
                    tokio::spawn(async move {
                        let joined = net_clone.clone().join_peer(beacon.peer_id.clone(), addr).await;
                        net_clone.joins_in_flight.fetch_sub(1, Ordering::SeqCst);
                        if let Err(e) = joined {
                            debug!(peer = %short(&beacon.peer_id), %addr, error = %e, "LAN discovered peer join failed");
                        }
                    });
                }
                _ = shutdown.changed() => return,
            }
        }
    }

    pub(super) async fn dns_discovery_loop(net: Arc<Self>, mut shutdown: watch::Receiver<bool>) {
        let resolver = match build_dns_resolver() {
            Ok(resolver) => resolver,
            Err(error) => {
                debug!(%error, "failed to initialize DNS resolver");
                return;
            }
        };
        let mut ticker = tokio::time::interval(
            net.cfg
                .dns_discovery_interval
                .max(Duration::from_millis(250)),
        );
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

        loop {
            tokio::select! {
                _ = ticker.tick() => {}
                _ = shutdown.changed() => return,
            }
            if net.local_register().is_none() {
                continue;
            }

            let mut candidates = HashSet::new();
            for seed in &net.cfg.dns_seeds {
                match Self::resolve_seed_addrs(&resolver, seed).await {
                    Ok(addrs) => candidates.extend(addrs),
                    Err(e) => debug!(seed = %seed, error = %e, "DNS seed resolution failed"),
                }
            }

            {
                let mut connected = lock(&net.dns_connected_addrs);
                prune_dns_connected(&mut connected, &candidates, |peer| {
                    net.transport.is_connected(peer) && net.registry.contains(peer)
                });
            }

            let local_addr = net.local_addr().ok();
            let mut joins = JoinSet::new();
            for addr in candidates {
                if is_self_dns_candidate(addr, local_addr, can_bind_local_ip) {
                    continue;
                }
                if lock(&net.dns_connected_addrs)
                    .get(&addr)
                    .is_some_and(|peer| {
                        net.transport.is_connected(peer) && net.registry.contains(peer)
                    })
                {
                    continue;
                }
                if !net.try_claim_dns_dial(addr) {
                    continue;
                }

                let net_clone = net.clone();
                joins.spawn(async move {
                    let connect_timeout = net_clone.cfg.transport.connect_timeout;
                    let peer = net_clone
                        .transport
                        .connect_within(addr, None, connect_timeout)
                        .await
                        .map_err(DiscoveryError::from)?;
                    if &peer == net_clone.local_peer_id() {
                        return Ok::<(), DiscoveryError>(());
                    }
                    if !net_clone.registry.is_allowed_peer(&peer) {
                        net_clone.transport.disconnect(&peer);
                        return Err(DiscoveryError::Rejected(
                            "peer is not in the allowlist".into(),
                        ));
                    }
                    if net_clone.local_register().is_some() {
                        net_clone.register_with(&peer).await?;
                        if net_clone.registry.contains(&peer) {
                            lock(&net_clone.dns_connected_addrs).insert(addr, peer);
                        }
                    }
                    Ok::<(), DiscoveryError>(())
                });
            }

            while let Some(done) = joins.join_next().await {
                if let Err(e) = done.unwrap_or_else(|join_err| {
                    Err(DiscoveryError::Transport(format!(
                        "dns discovery task failed: {join_err}"
                    )))
                }) {
                    debug!(error = %e, "DNS discovered peer join failed");
                }
            }
        }
    }
}
