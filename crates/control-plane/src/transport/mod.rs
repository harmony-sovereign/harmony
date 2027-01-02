//! Real QUIC transport (`quinn`) with mutual, certificate-pinned peer identity.
//!
//! * Every node generates an ephemeral self-signed certificate at startup;
//!   a node's [`PeerId`] is the lowercase hex SHA-256 of that certificate.
//! * Both sides present a certificate (mutual TLS 1.3). There is no CA: the
//!   verifier accepts any certificate but still verifies the handshake
//!   signature, so a peer must hold the private key behind the identity it
//!   claims. Callers may pin an expected `PeerId` when dialing; otherwise the
//!   first contact is trust-on-first-use.
//! * One request/response per bidirectional stream (pooled for warm reuse), so
//!   independent RPCs are multiplexed without head-of-line blocking.
//! * Connections (inbound and outbound) are pooled per `PeerId`; a peer that
//!   dialed us can be called back over the same connection.

pub mod rejection;
pub mod scheduler;
mod sim;
mod socket;
pub mod stats;
mod tls;

pub use scheduler::{
    classify_transport_error, is_offset_mismatch_message, is_worker_overload_timeout_message,
    jittered_retry_delay, parse_offset_mismatch_cache_holds, MtuProfile, StreamClass,
    TransportFaultClass, BLACKHOLE_FLOOR_MTU, TRANSIENT_RETRY_BACKOFFS_MS,
};
pub use stats::PeerPathSnapshot;

#[cfg(test)]
mod tests;

use async_trait::async_trait;
use bytes::{Bytes, BytesMut};
use protocol::serialization::{
    decode_frame_body_bytes, decode_frame_body_bytes_with_limit, encode_frame_chunks,
    parse_frame_len, parse_frame_len_with_limit, HEADER_BYTES, LEN_PREFIX_BYTES, MAX_FRAME_LEN,
    MAX_UNADMITTED_FRAME_LEN, WIRE_VERSION,
};
use protocol::{
    AswtWireSnapshot, AswtWireTelemetry, Message, MessageType, PeerId, ProtocolError, RpcError,
    RpcErrorCode,
};
use scheduler::PriorityStreamPools;
use sim::{FaultySocket, WanSim};
use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;
use thiserror::Error;
use tls::{build_identity, peer_id_of, SERVER_NAME};
pub use tls::{load_or_create_identity_dir, load_or_create_identity_file, PeerTlsAcl};
use tokio::task::JoinHandle;
use tracing::{debug, warn};

/// Safe cross-platform DPLPMTUD upper bound (1500 Ethernet/Wi-Fi MTU minus IPv4/IPv6,
/// UDP, and VXLAN/PPPoE overhead), preventing 5100-byte initial probes from triggering
/// Windows Winsock 10040 (`WSAEMSGSIZE`) or blackholing on non-jumbo paths.
pub const DEFAULT_MTU_DISCOVERY_UPPER_BOUND: u16 = 1452;

/// Minimum QUIC UDP payload size mandated by RFC 9000.
pub const MIN_QUIC_MTU_UPPER_BOUND: u16 = 1200;

/// Maximum UDP payload size (`65535 - 8` IPv4 UDP header bytes).
pub const MAX_QUIC_MTU_UPPER_BOUND: u16 = 65527;

/// Validate a DPLPMTUD `mtu_discovery_upper_bound` value.
///
/// * `0` explicitly disables DPLPMTUD probing (pins QUIC packets to the RFC 9000 `1200`-byte minimum).
/// * `1200..=65527` enables DPLPMTUD probing up to the specified UDP payload bound.
/// * `1..=1199` and `65528..=u16::MAX` are rejected with an actionable error.
pub fn validate_mtu_discovery_upper_bound(bound: u16) -> std::result::Result<u16, String> {
    if bound == 0 || (MIN_QUIC_MTU_UPPER_BOUND..=MAX_QUIC_MTU_UPPER_BOUND).contains(&bound) {
        Ok(bound)
    } else {
        Err(format!(
            "--mtu-upper-bound must be 0 (disable DPLPMTUD) or >= {MIN_QUIC_MTU_UPPER_BOUND} (RFC 9000 QUIC minimum, max {MAX_QUIC_MTU_UPPER_BOUND}), got {bound}"
        ))
    }
}

/// Errors returned by QUIC endpoint binding, dialing, framing, or remote RPC replies.
#[derive(Error, Debug)]
pub enum TransportError {
    #[error("failed to bind QUIC endpoint: {0}")]
    Bind(String),
    #[error("failed to connect: {0}")]
    Connect(String),
    #[error("{op} timed out after {after:?}")]
    Timeout { op: &'static str, after: Duration },
    #[error("peer identity mismatch: expected {expected}, got {actual}")]
    PeerIdMismatch { expected: String, actual: String },
    #[error("no live connection to peer {0}")]
    NoConnection(String),
    #[error("stream I/O error: {0}")]
    Io(String),
    #[error("TLS setup error: {0}")]
    Tls(String),
    #[error("wire protocol error: {0}")]
    Codec(#[from] ProtocolError),
    #[error("remote error {code:?}: {message}")]
    Remote { code: RpcErrorCode, message: String },
    #[error("transport is shut down")]
    Closed,
}

impl TransportError {
    /// Classify this error for transient-retry vs. codec-downgrade vs. hard-failover handling.
    pub fn fault_class(&self) -> TransportFaultClass {
        classify_transport_error(self)
    }
}

impl From<RpcError> for TransportError {
    fn from(e: RpcError) -> Self {
        TransportError::Remote {
            code: e.code,
            message: e.message,
        }
    }
}

/// Convenience result alias using [`TransportError`].
pub type TransportResult<T> = std::result::Result<T, TransportError>;

/// Tuning knobs for QUIC handshakes, stream pooling, idle failure detection, and WAN simulation.
#[derive(Debug, Clone)]
pub struct TransportConfig {
    /// Bound on QUIC + TLS handshake.
    pub connect_timeout: Duration,
    /// Default per-hop bound on one request/response exchange, and on reading
    /// a request frame server-side.
    pub request_timeout: Duration,
    /// Bound on a server-side handler. Longer than `request_timeout` because
    /// a handler may itself fan out (chained stage forwarding, sub-queries).
    pub handler_timeout: Duration,
    /// Bound on re-dialing a pooled peer whose connection died. Kept short so
    /// a vanished peer is reported in well under the failover budget.
    pub redial_timeout: Duration,
    /// A connection that hears nothing for this long is dropped. This is how a
    /// peer that vanished without a `CONNECTION_CLOSE` (crash, power loss,
    /// unplugged cable) is detected, so it bounds silent-failure detection time.
    pub max_idle_timeout: Duration,
    /// QUIC PING interval keeping idle connections alive. Must stay well under
    /// `max_idle_timeout` (several pings fit in one window), or healthy idle
    /// peers would be dropped.
    pub keep_alive_interval: Duration,
    pub max_concurrent_streams: u32,
    /// Enable BBR congestion control for high-BDP WAN/Tailscale links.
    pub enable_bbr: bool,
    /// Per-stream QUIC receive flow-control window (default: 8 MiB).
    pub stream_receive_window_bytes: u32,
    /// Connection-wide QUIC receive flow-control window (default: 32 MiB).
    pub connection_receive_window_bytes: u32,
    /// Connection-wide QUIC send window (default: 32 MiB).
    pub send_window_bytes: u64,
    /// Initial RTT estimate before first sample arrives (default: 10 ms).
    pub initial_rtt: Duration,
    /// Target UDP `SO_RCVBUF` size in bytes (default: 16 MiB).
    pub udp_recv_buffer_bytes: usize,
    /// Target UDP `SO_SNDBUF` size in bytes (default: 16 MiB).
    pub udp_send_buffer_bytes: usize,
    /// Linux `SO_BUSY_POLL` microsecond hint (`0` = disabled, default: `50`).
    pub udp_busy_poll_us: u32,
    /// DPLPMTUD maximum UDP payload probe bound (`0` = disabled, default: `1452`).
    pub mtu_discovery_upper_bound: u16,
    /// Simulated WAN round-trip added to every outbound request (0 = off).
    pub simulated_rtt_ms: u64,
    /// Peak-to-peak jitter spread around each simulated half-RTT.
    pub simulated_jitter_ms: u64,
    /// Optional directory for persisting this node's TLS identity (`node-identity.{cert,key}.der`).
    /// When `None`, an ephemeral identity is generated at startup.
    pub identity_dir: Option<std::path::PathBuf>,
    /// Optional single-file TLS identity store (`~/.harmony/identity.key`) containing
    /// both the X.509 certificate DER and PKCS#8 private key DER. Takes precedence over
    /// `identity_dir` when set.
    pub identity_file: Option<std::path::PathBuf>,
}
impl Default for TransportConfig {
    fn default() -> Self {
        Self {
            connect_timeout: Duration::from_secs(3),
            request_timeout: Duration::from_secs(5),
            handler_timeout: Duration::from_secs(30),
            redial_timeout: Duration::from_millis(500),
            max_idle_timeout: Duration::from_millis(5000),
            keep_alive_interval: Duration::from_millis(1000),
            max_concurrent_streams: 256,
            enable_bbr: true,
            stream_receive_window_bytes: 8 * 1024 * 1024,
            connection_receive_window_bytes: 32 * 1024 * 1024,
            send_window_bytes: 32 * 1024 * 1024,
            initial_rtt: Duration::from_millis(10),
            udp_recv_buffer_bytes: 16 * 1024 * 1024,
            udp_send_buffer_bytes: 16 * 1024 * 1024,
            udp_busy_poll_us: 50,
            mtu_discovery_upper_bound: DEFAULT_MTU_DISCOVERY_UPPER_BOUND,
            simulated_rtt_ms: 0,
            simulated_jitter_ms: 0,
            identity_dir: None,
            identity_file: None,
        }
    }
}

impl TransportConfig {
    /// WAN-optimized profile with 5s NAT-pinning keep-alive, 20s idle tolerance,
    /// BBR congestion control, and 8 MiB / 32 MiB flow-control windows.
    pub fn wan_profile() -> Self {
        Self {
            keep_alive_interval: Duration::from_secs(5),
            max_idle_timeout: Duration::from_secs(20),
            ..Self::default()
        }
    }
}

/// Predicate evaluated before allocating/deserializing an inbound request frame to
/// determine whether `peer` has completed cluster admission.
pub type AdmissionGate = Arc<dyn Fn(&PeerId) -> bool + Send + Sync>;

/// Server-side request handler. Must never block the async runtime: CPU or
/// GPU work belongs on `spawn_blocking`.
#[async_trait]
pub trait RequestHandler: Send + Sync + 'static {
    /// `from` is the authenticated identity of the calling peer.
    async fn handle(&self, from: &PeerId, request: Message) -> Message;
}

pub(super) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn io_err(e: impl std::fmt::Display) -> TransportError {
    TransportError::Io(e.to_string())
}

pub(super) fn tls_err(e: impl std::fmt::Display) -> TransportError {
    TransportError::Tls(e.to_string())
}

type IdleStreamPool = Arc<Mutex<PriorityStreamPools>>;

struct PeerLink {
    /// Dial address, known only for outbound connections (enables re-dial).
    addr: Option<SocketAddr>,
    conn: quinn::Connection,
    idle_streams: IdleStreamPool,
}

async fn read_framed_body_bytes(
    recv: &mut quinn::RecvStream,
) -> Result<Option<Bytes>, TransportError> {
    let mut prefix = [0u8; LEN_PREFIX_BYTES];
    match recv.read_exact(&mut prefix).await {
        Ok(()) => {}
        Err(quinn::ReadExactError::FinishedEarly(0)) => return Ok(None),
        Err(e) => return Err(io_err(e)),
    }
    let body_len = parse_frame_len(prefix)?;
    let mut body = BytesMut::zeroed(body_len);
    recv.read_exact(&mut body).await.map_err(io_err)?;
    Ok(Some(body.freeze()))
}

async fn read_inbound_frame_bytes(
    recv: &mut quinn::RecvStream,
    peer: &PeerId,
    admission_gate: Option<&AdmissionGate>,
) -> Result<Option<(Bytes, usize)>, TransportError> {
    let mut prefix = [0u8; LEN_PREFIX_BYTES];
    match recv.read_exact(&mut prefix).await {
        Ok(()) => {}
        Err(quinn::ReadExactError::FinishedEarly(0)) => return Ok(None),
        Err(e) => return Err(io_err(e)),
    }
    // Evaluate admission state when the frame actually arrives (not while the pooled
    // stream was idle) and enforce the frame cap before any allocation.
    let admitted = admission_gate.is_none_or(|gate| gate(peer));
    let max_frame_len = if admitted {
        MAX_FRAME_LEN
    } else {
        MAX_UNADMITTED_FRAME_LEN
    };
    let body_len = parse_frame_len_with_limit(prefix, max_frame_len)?;
    let mut header = [0u8; HEADER_BYTES];
    recv.read_exact(&mut header).await.map_err(io_err)?;
    let [version, tag] = header;
    if !admitted {
        if version != WIRE_VERSION {
            return Err(TransportError::Codec(ProtocolError::Frame(format!(
                "unsupported wire version {version} (expected {WIRE_VERSION})"
            ))));
        }
        let allowed_pre_admission = matches!(
            MessageType::from_u8(tag),
            Some(MessageType::Ping | MessageType::PeerRegister)
        );
        if !allowed_pre_admission {
            return Err(TransportError::Codec(ProtocolError::Frame(format!(
                "message type tag {tag} rejected before cluster admission"
            ))));
        }
    }
    let mut body = BytesMut::zeroed(body_len);
    body[..HEADER_BYTES].copy_from_slice(&header);
    if body_len > HEADER_BYTES {
        recv.read_exact(&mut body[HEADER_BYTES..])
            .await
            .map_err(io_err)?;
    }
    Ok(Some((body.freeze(), max_frame_len)))
}

struct Shared {
    local_id: PeerId,
    cfg: TransportConfig,
    pool: Mutex<HashMap<PeerId, PeerLink>>,
    /// Peers whose current connection ended because *they* hung up on purpose.
    /// Node identities are ephemeral, so such a peer is gone for good.
    departed: Mutex<HashSet<PeerId>>,
    handler: Arc<dyn RequestHandler>,
    admission_gate: Option<AdmissionGate>,
    bytes_sent: AtomicU64,
    bytes_received: AtomicU64,
    reused_streams: AtomicU64,
    aswt_telemetry: AswtWireTelemetry,
    path_tracker: Mutex<stats::PathStatsTracker>,
    path_stats: Mutex<HashMap<PeerId, PeerPathSnapshot>>,
}

impl Shared {
    fn sample_path_stats(&self) {
        let conns: Vec<(PeerId, quinn::Connection)> = lock(&self.pool)
            .iter()
            .filter(|(_, link)| link.conn.close_reason().is_none())
            .map(|(peer, link)| (peer.clone(), link.conn.clone()))
            .collect();
        let active_peers: Vec<PeerId> = conns.iter().map(|(p, _)| p.clone()).collect();
        let mut tracker = lock(&self.path_tracker);
        let mut next_map = HashMap::with_capacity(conns.len());
        for (peer, conn) in conns {
            let input = stats::PathStatsInput::from_quinn(&conn.stats());
            let snap = tracker.record_sample(&peer, input);
            next_map.insert(peer, snap);
        }
        tracker.retain_peers(&active_peers);
        drop(tracker);
        *lock(&self.path_stats) = next_map;
    }
    fn record_aswt_outbound(&self, msg: &Message) {
        match msg {
            Message::ForwardRequest(r) => self.aswt_telemetry.record_outbound(&r.activations),
            Message::ForwardResponse(r) => self.aswt_telemetry.record_outbound(&r.activations),
            Message::VerifyBatchRequest(r) => self.aswt_telemetry.record_outbound(&r.activations),
            _ => {}
        }
    }

    fn register_connection(
        self: &Arc<Self>,
        peer: PeerId,
        addr: Option<SocketAddr>,
        conn: quinn::Connection,
    ) {
        lock(&self.departed).remove(&peer);
        let mut pool = lock(&self.pool);
        if let Some(old) = pool.get(&peer) {
            let live_duplicate =
                old.conn.close_reason().is_none() && old.conn.stable_id() != conn.stable_id();
            // Two peers dialing each other at once create two connections.
            // Both sides must keep the *same* one or both get closed: keep
            // the connection dialed by the lexicographically smaller peer id.
            if live_duplicate
                && !self.new_connection_wins(&peer, old.addr.is_some(), addr.is_some())
            {
                drop(pool);
                conn.close(0u32.into(), b"duplicate");
                return;
            }
        }
        let previous = pool.insert(
            peer.clone(),
            PeerLink {
                addr,
                conn: conn.clone(),
                idle_streams: Arc::new(Mutex::new(PriorityStreamPools::default())),
            },
        );
        drop(pool);
        if let Some(old) = previous {
            if old.conn.stable_id() != conn.stable_id() {
                old.conn.close(0u32.into(), b"superseded");
            }
        }
        let shared = self.clone();
        tokio::spawn(async move { shared.serve_connection(peer, conn).await });
    }

    /// Whether a new connection beats an existing live one to `peer`.
    /// `*_dialed_locally` tells who opened each connection.
    fn new_connection_wins(
        &self,
        peer: &PeerId,
        old_dialed_locally: bool,
        new_dialed_locally: bool,
    ) -> bool {
        if old_dialed_locally == new_dialed_locally {
            return true; // same dialer re-dialed: the newer connection wins
        }
        // Symmetric tie-break: both sides agree to keep the connection opened by
        // whichever PeerId is lexicographically smaller.
        let dialer = |locally: bool| if locally { &self.local_id } else { peer };
        dialer(new_dialed_locally) < dialer(old_dialed_locally)
    }

    fn is_peer_admitted(&self, peer: &PeerId) -> bool {
        self.admission_gate.as_ref().is_none_or(|gate| gate(peer))
    }

    fn close_rejected_connection(
        &self,
        peer: &str,
        conn: &quinn::Connection,
        reason: &[u8],
        error: Option<&TransportError>,
    ) {
        let reason_text = String::from_utf8_lossy(reason);
        match error {
            Some(err) => warn!(
                target: "harmony::security_audit",
                event = "peer_admission_denied",
                peer_or_ip = %short(peer),
                local = %short(&self.local_id),
                reason = %reason_text,
                error = %err,
                "closing rejected pre-admission connection"
            ),
            None => warn!(
                target: "harmony::security_audit",
                event = "peer_admission_denied",
                peer_or_ip = %short(peer),
                local = %short(&self.local_id),
                reason = %reason_text,
                "closing rejected pre-admission connection"
            ),
        }
        conn.close(1u32.into(), reason);
        let mut pool = lock(&self.pool);
        if pool
            .get(peer)
            .is_some_and(|l| l.conn.stable_id() == conn.stable_id())
        {
            pool.remove(peer);
        }
    }

    async fn serve_connection(self: Arc<Self>, peer: PeerId, conn: quinn::Connection) {
        while let Ok((send, recv)) = conn.accept_bi().await {
            let shared = self.clone();
            let peer = peer.clone();
            let conn_ref = conn.clone();
            tokio::spawn(async move {
                if let Err(e) = shared.serve_stream(&peer, &conn_ref, send, recv).await {
                    debug!(peer = %short(&peer), error = %e, "inbound stream failed");
                }
            });
        }
        let mut pool = lock(&self.pool);
        if pool
            .get(&peer)
            .is_some_and(|l| l.conn.stable_id() == conn.stable_id())
        {
            pool.remove(&peer);
            if matches!(
                conn.close_reason(),
                Some(quinn::ConnectionError::ApplicationClosed(ref frame))
                    if frame.error_code == 0u32.into()
            ) || matches!(
                conn.close_reason(),
                Some(quinn::ConnectionError::ConnectionClosed(_))
            ) {
                lock(&self.departed).insert(peer);
            }
        }
    }

    async fn serve_stream(
        &self,
        peer: &PeerId,
        conn: &quinn::Connection,
        mut send: quinn::SendStream,
        mut recv: quinn::RecvStream,
    ) -> TransportResult<()> {
        let timeout = self.cfg.request_timeout;
        let gate = self.admission_gate.as_ref();
        loop {
            let (body, max_frame_len) = match tokio::time::timeout(
                timeout,
                read_inbound_frame_bytes(&mut recv, peer, gate),
            )
            .await
            {
                Ok(Ok(Some(frame))) => frame,
                Ok(Ok(None)) => {
                    let _ = send.finish();
                    return Ok(());
                }
                Ok(Err(e)) => {
                    if !self.is_peer_admitted(peer) {
                        if matches!(e, TransportError::Io(_)) && conn.close_reason().is_some() {
                            return Err(e);
                        }
                        let _ = recv.stop(1u32.into());
                        let _ = send.reset(1u32.into());
                        self.close_rejected_connection(
                            peer,
                            conn,
                            b"pre-admission frame rejected",
                            Some(&e),
                        );
                    }
                    return Err(e);
                }
                // Idle pooled stream: wait passively for admitted peers; disconnect idle unadmitted peers.
                Err(_) => {
                    if !self.is_peer_admitted(peer) {
                        let _ = recv.stop(1u32.into());
                        let _ = send.reset(1u32.into());
                        self.close_rejected_connection(
                            peer,
                            conn,
                            b"pre-admission stream timed out",
                            None,
                        );
                        return Err(TransportError::Timeout {
                            op: "pre-admission request",
                            after: timeout,
                        });
                    }
                    match read_inbound_frame_bytes(&mut recv, peer, gate).await {
                        Ok(Some(frame)) => frame,
                        Ok(None) => {
                            let _ = send.finish();
                            return Ok(());
                        }
                        Err(e) => {
                            if !self.is_peer_admitted(peer) {
                                if matches!(e, TransportError::Io(_))
                                    && conn.close_reason().is_some()
                                {
                                    return Err(e);
                                }
                                let _ = recv.stop(1u32.into());
                                let _ = send.reset(1u32.into());
                                self.close_rejected_connection(
                                    peer,
                                    conn,
                                    b"pre-admission frame rejected",
                                    Some(&e),
                                );
                            }
                            return Err(e);
                        }
                    }
                }
            };
            self.bytes_received
                .fetch_add((LEN_PREFIX_BYTES + body.len()) as u64, Ordering::Relaxed);

            let response = match decode_frame_body_bytes_with_limit(body, max_frame_len) {
                Ok(request) => tokio::time::timeout(
                    self.cfg.handler_timeout.max(timeout),
                    self.handler.handle(peer, request),
                )
                .await
                .unwrap_or_else(|_| Message::error(RpcErrorCode::Internal, "handler timed out")),
                Err(e) => Message::error(RpcErrorCode::BadRequest, e.to_string()),
            };

            let mut chunks: Vec<Bytes> = encode_frame_chunks(&response)?;
            let sent_len: usize = chunks.iter().map(Bytes::len).sum();
            send.write_all_chunks(&mut chunks).await.map_err(io_err)?;
            self.bytes_sent
                .fetch_add(sent_len as u64, Ordering::Relaxed);
            self.record_aswt_outbound(&response);
        }
    }
}

/// Outcome of one request attempt: whether it is safe to try again.
enum Attempt {
    /// Failed before the request could have been delivered (safe to retry idempotently).
    Retry(TransportError),
    Fatal(TransportError),
}

impl Attempt {
    fn into_error(self) -> TransportError {
        match self {
            Attempt::Retry(e) | Attempt::Fatal(e) => e,
        }
    }
}

fn short(peer: &str) -> &str {
    &peer[..peer.len().min(8)]
}

/// QUIC endpoint that both serves and dials.
pub struct QuicTransport {
    wan: Option<WanSim>,
    endpoint: quinn::Endpoint,
    shared: Arc<Shared>,
    client_cfg: quinn::ClientConfig,
    accept_task: Mutex<Option<JoinHandle<()>>>,
    stats_task: Mutex<Option<JoinHandle<()>>>,
    blackhole: Arc<AtomicBool>,
    packet_loss_pct: Arc<AtomicU8>,
    mtu_cap: Arc<AtomicU16>,
}

impl QuicTransport {
    /// Bind a UDP socket and start accepting connections. Use port 0 for an
    /// ephemeral port (see [`Self::local_addr`]).
    pub fn bind(
        listen: SocketAddr,
        cfg: TransportConfig,
        handler: Arc<dyn RequestHandler>,
    ) -> TransportResult<Self> {
        Self::bind_with_admission_gate(listen, cfg, handler, None)
    }

    /// Bind a UDP socket with an optional pre-admission peer gate applied before
    /// allocating or deserializing inbound request frames.
    pub fn bind_with_admission_gate(
        listen: SocketAddr,
        cfg: TransportConfig,
        handler: Arc<dyn RequestHandler>,
        admission_gate: Option<AdmissionGate>,
    ) -> TransportResult<Self> {
        Self::bind_with_admission_and_acl(listen, cfg, handler, admission_gate, None)
    }

    /// Bind a UDP socket with an optional pre-admission peer gate and live TLS
    /// allowlist/revocation ACL shared with the control-plane registry.
    pub fn bind_with_admission_and_acl(
        listen: SocketAddr,
        cfg: TransportConfig,
        handler: Arc<dyn RequestHandler>,
        admission_gate: Option<AdmissionGate>,
        acl: Option<PeerTlsAcl>,
    ) -> TransportResult<Self> {
        validate_mtu_discovery_upper_bound(cfg.mtu_discovery_upper_bound)
            .map_err(TransportError::Bind)?;
        let identity = build_identity(&cfg, acl)?;
        let bind_err = |e: std::io::Error| TransportError::Bind(e.to_string());
        let (udp, _sock_stats) = socket::bind_tuned_udp_socket(
            listen,
            cfg.udp_recv_buffer_bytes,
            cfg.udp_send_buffer_bytes,
            cfg.udp_busy_poll_us,
        )?;
        let runtime: Arc<dyn quinn::Runtime> = Arc::new(quinn::TokioRuntime);
        let inner: Arc<dyn quinn::AsyncUdpSocket> =
            runtime.wrap_udp_socket(udp).map_err(bind_err)?;
        let blackhole = Arc::new(AtomicBool::new(false));
        let packet_loss_pct = Arc::new(AtomicU8::new(0));
        let mtu_cap = Arc::new(AtomicU16::new(0));
        let socket = Arc::new(FaultySocket {
            inner,
            blackhole: blackhole.clone(),
            packet_loss_pct: packet_loss_pct.clone(),
            mtu_cap: mtu_cap.clone(),
            rng: Mutex::new(0x9E37_79B9_7F4A_7C15),
        });
        let mut endpoint_cfg = quinn::EndpointConfig::default();
        if cfg.mtu_discovery_upper_bound >= 1200 {
            endpoint_cfg
                .max_udp_payload_size(cfg.mtu_discovery_upper_bound)
                .map_err(|e| TransportError::Bind(format!("invalid max_udp_payload_size: {e}")))?;
        }
        let mut endpoint = quinn::Endpoint::new_with_abstract_socket(
            endpoint_cfg,
            Some(identity.server),
            socket,
            runtime,
        )
        .map_err(bind_err)?;
        endpoint.set_default_client_config(identity.client.clone());

        let shared = Arc::new(Shared {
            local_id: identity.peer_id,
            cfg,
            pool: Mutex::new(HashMap::new()),
            departed: Mutex::new(HashSet::new()),
            handler,
            admission_gate,
            bytes_sent: AtomicU64::new(0),
            bytes_received: AtomicU64::new(0),
            reused_streams: AtomicU64::new(0),
            aswt_telemetry: AswtWireTelemetry::default(),
            path_tracker: Mutex::new(stats::PathStatsTracker::default()),
            path_stats: Mutex::new(HashMap::new()),
        });

        let accept_endpoint = endpoint.clone();
        let accept_shared = shared.clone();
        let accept_task = tokio::spawn(async move {
            while let Some(incoming) = accept_endpoint.accept().await {
                let shared = accept_shared.clone();
                tokio::spawn(async move {
                    let remote_addr = incoming.remote_address();
                    let timeout = shared.cfg.connect_timeout;
                    let conn = match tokio::time::timeout(timeout, incoming).await {
                        Ok(Ok(conn)) => conn,
                        Ok(Err(e)) => {
                            rejection::notify_handshake_failed(Some(remote_addr), &e);
                            debug!(error = %e, "inbound handshake failed");
                            return;
                        }
                        Err(_) => {
                            debug!("inbound handshake timed out");
                            return;
                        }
                    };
                    match peer_id_of(&conn) {
                        Ok(peer) if peer != shared.local_id => {
                            shared.register_connection(peer, None, conn)
                        }
                        Ok(_) => conn.close(0u32.into(), b"self-connection"),
                        Err(e) => {
                            warn!(error = %e, "rejecting inbound peer");
                            conn.close(1u32.into(), b"no identity");
                        }
                    }
                });
            }
        });

        let stats_shared = shared.clone();
        let stats_task = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_millis(500));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                ticker.tick().await;
                stats_shared.sample_path_stats();
            }
        });

        Ok(Self {
            wan: WanSim::from_config(&shared.cfg),
            endpoint,
            shared,
            client_cfg: identity.client,
            accept_task: Mutex::new(Some(accept_task)),
            stats_task: Mutex::new(Some(stats_task)),
            blackhole,
            packet_loss_pct,
            mtu_cap,
        })
    }

    /// Fault injection: configure deterministic outbound packet loss (`0..=100%`)
    /// and an optional overlay MTU cap (`>= 1200`, or `0` to disable) for chaos tests.
    pub fn set_fault_injection(&self, loss_pct: u8, mtu_cap: u16) {
        self.packet_loss_pct
            .store(loss_pct.min(100), Ordering::Relaxed);
        self.mtu_cap.store(mtu_cap, Ordering::Relaxed);
    }

    /// Fault injection: make this endpoint go completely silent, as a crashed
    /// or unplugged machine would. Every datagram in and out is dropped from
    /// now on, so peers receive no `CONNECTION_CLOSE` and can only notice
    /// through their idle timeout ([`TransportConfig::max_idle_timeout`]).
    /// Irreversible; intended for chaos tests.
    pub fn simulate_crash(&self) {
        self.blackhole.store(true, Ordering::Relaxed);
    }

    pub fn local_peer_id(&self) -> &PeerId {
        &self.shared.local_id
    }

    pub fn local_addr(&self) -> TransportResult<SocketAddr> {
        self.endpoint.local_addr().map_err(io_err)
    }

    /// Bytes of QUIC stream payload (frames) sent and received so far.
    pub fn bytes_sent(&self) -> u64 {
        self.shared.bytes_sent.load(Ordering::Relaxed)
    }

    pub fn bytes_received(&self) -> u64 {
        self.shared.bytes_received.load(Ordering::Relaxed)
    }

    /// Count of outbound RPC exchanges that reused a warm pooled bidirectional stream.
    pub fn reused_streams(&self) -> u64 {
        self.shared.reused_streams.load(Ordering::Relaxed)
    }

    /// Configured simulated WAN RTT in milliseconds (`0` when disabled).
    pub fn simulated_rtt_ms(&self) -> u64 {
        self.shared.cfg.simulated_rtt_ms
    }

    /// Snapshot of outbound `ASWT` binary activation wire telemetry.
    pub fn wire_telemetry(&self) -> AswtWireSnapshot {
        self.shared.aswt_telemetry.snapshot()
    }

    /// Record an automatic per-hop fallback from `Int8PerToken` to `Fp16`.
    pub fn record_aswt_fp16_fallback(&self) {
        self.shared.aswt_telemetry.record_fp16_fallback();
    }

    /// True if `peer` is local or connected over a loopback socket address.
    pub fn is_peer_loopback(&self, peer: &str) -> bool {
        if peer == self.shared.local_id {
            return true;
        }
        lock(&self.shared.pool)
            .get(peer)
            .is_some_and(|link| link.conn.remote_address().ip().is_loopback())
    }

    /// Peers with a live pooled connection.
    pub fn connected_peers(&self) -> Vec<PeerId> {
        lock(&self.shared.pool)
            .iter()
            .filter(|(_, l)| l.conn.close_reason().is_none())
            .map(|(id, _)| id.clone())
            .collect()
    }

    /// Dial `addr`. If `expected` is set the remote identity must match.
    /// Returns the remote's authenticated `PeerId`.
    pub async fn connect(
        &self,
        addr: SocketAddr,
        expected: Option<&str>,
    ) -> TransportResult<PeerId> {
        self.connect_within(addr, expected, self.shared.cfg.connect_timeout)
            .await
    }

    /// Like [`connect`](Self::connect) with an explicit handshake bound.
    pub async fn connect_within(
        &self,
        addr: SocketAddr,
        expected: Option<&str>,
        timeout: Duration,
    ) -> TransportResult<PeerId> {
        let connecting = self
            .endpoint
            .connect_with(self.client_cfg.clone(), addr, SERVER_NAME)
            .map_err(|e| TransportError::Connect(e.to_string()))?;
        let conn = tokio::time::timeout(timeout, connecting)
            .await
            .map_err(|_| TransportError::Timeout {
                op: "connect",
                after: timeout,
            })?
            .map_err(|e| TransportError::Connect(e.to_string()))?;

        let peer = peer_id_of(&conn)?;
        if let Some(expected) = expected {
            if expected != peer {
                conn.close(2u32.into(), b"identity mismatch");
                return Err(TransportError::PeerIdMismatch {
                    expected: expected.to_string(),
                    actual: peer,
                });
            }
        }
        if peer == self.shared.local_id {
            conn.close(0u32.into(), b"self-connection");
            return Err(TransportError::Connect(
                "refusing to connect to self".into(),
            ));
        }
        self.shared
            .register_connection(peer.clone(), Some(addr), conn);
        Ok(peer)
    }

    async fn connection_for(
        &self,
        peer: &str,
    ) -> TransportResult<(quinn::Connection, IdleStreamPool)> {
        let known = lock(&self.shared.pool)
            .get(peer)
            .map(|l| (l.addr, l.conn.clone(), l.idle_streams.clone()));
        match known {
            Some((_, conn, streams)) if conn.close_reason().is_none() => Ok((conn, streams)),
            // The peer hung up on purpose (shutdown, quarantine). Node
            // identities are ephemeral, so a redial could never reach the same
            // peer again: report it gone immediately instead of burning the
            // failover budget on a doomed handshake.
            Some((_, conn, _))
                if matches!(
                    conn.close_reason(),
                    Some(
                        quinn::ConnectionError::ApplicationClosed(_)
                            | quinn::ConnectionError::ConnectionClosed(_)
                    )
                ) =>
            {
                Err(TransportError::NoConnection(peer.to_string()))
            }
            Some((Some(addr), _, _)) => {
                let timeout = self.shared.cfg.redial_timeout;
                self.connect_within(addr, Some(peer), timeout).await?;
                lock(&self.shared.pool)
                    .get(peer)
                    .map(|l| (l.conn.clone(), l.idle_streams.clone()))
                    .ok_or_else(|| TransportError::NoConnection(peer.to_string()))
            }
            _ => Err(TransportError::NoConnection(peer.to_string())),
        }
    }

    /// The default per-hop request bound this transport was configured with.
    pub fn request_timeout(&self) -> Duration {
        self.shared.cfg.request_timeout
    }

    /// Send `msg` and await the response using the default per-hop timeout.
    pub async fn request(&self, peer: &str, msg: &Message) -> TransportResult<Message> {
        self.request_with_timeout(peer, msg, self.shared.cfg.request_timeout)
            .await
    }

    /// Send `msg` on a pooled warm bidirectional stream (or open one if none is idle)
    /// and await the response, bounded by `timeout`.
    /// A remote `Message::Error` is surfaced as `TransportError::Remote`.
    pub async fn request_with_timeout(
        &self,
        peer: &str,
        msg: &Message,
        timeout: Duration,
    ) -> TransportResult<Message> {
        let stream_class = StreamClass::for_message(msg);
        let chunks = encode_frame_chunks(msg)?;
        let sent_len: usize = chunks.iter().map(Bytes::len).sum();
        let exchange = async {
            if let Some(wan) = &self.wan {
                tokio::time::sleep(wan.leg()).await;
            }
            // A pooled stream or connection can be superseded or closed between pooling and use;
            // retry on fresh stream/connection when Attempt::Retry proves no bytes were delivered.
            let mut result = self.exchange_once(peer, &chunks, stream_class, true).await;
            if let Err(Attempt::Retry(first_err)) = result {
                debug!(peer = %short(peer), ?stream_class, "retrying request on a fresh stream/connection");
                tokio::time::sleep(jittered_retry_delay(0, sent_len as u64)).await;
                result = match self.exchange_once(peer, &chunks, stream_class, false).await {
                    Err(Attempt::Fatal(TransportError::NoConnection(_))) => {
                        Err(Attempt::Fatal(first_err))
                    }
                    other => other,
                };
            }
            let body = result.map_err(Attempt::into_error)?;
            if let Some(wan) = &self.wan {
                tokio::time::sleep(wan.leg()).await;
            }
            Ok::<_, TransportError>(body)
        };
        let body = tokio::time::timeout(timeout, exchange)
            .await
            .map_err(|_| TransportError::Timeout {
                op: "request",
                after: timeout,
            })??;

        self.shared
            .bytes_sent
            .fetch_add(sent_len as u64, Ordering::Relaxed);
        self.shared.record_aswt_outbound(msg);
        self.shared
            .bytes_received
            .fetch_add((LEN_PREFIX_BYTES + body.len()) as u64, Ordering::Relaxed);

        match decode_frame_body_bytes(body)? {
            Message::Error(e) => Err(e.into()),
            reply => Ok(reply),
        }
    }

    async fn exchange_once(
        &self,
        peer: &str,
        chunks: &[Bytes],
        stream_class: StreamClass,
        allow_pooled_stream: bool,
    ) -> Result<Bytes, Attempt> {
        let (conn, stream_pool) = self.connection_for(peer).await.map_err(Attempt::Fatal)?;
        let pooled = if allow_pooled_stream {
            lock(&stream_pool).pop(stream_class)
        } else {
            None
        };

        let (mut send, mut recv, was_reused) = match pooled {
            Some((s, r)) => (s, r, true),
            None => {
                let (s, r) = conn
                    .open_bi()
                    .await
                    .map_err(|e| Attempt::Retry(io_err(e)))?;
                let _ = s.set_priority(stream_class.priority());
                (s, r, false)
            }
        };

        let mut write_buf = chunks.to_vec();
        send.write_all_chunks(&mut write_buf)
            .await
            .map_err(|e| Attempt::Retry(io_err(e)))?;

        let body = match read_framed_body_bytes(&mut recv).await {
            Ok(Some(body)) => body,
            Ok(None) if was_reused => {
                return Err(Attempt::Retry(io_err("pooled stream closed before reply")));
            }
            Ok(None) => {
                return Err(Attempt::Fatal(io_err("remote closed stream without reply")));
            }
            Err(e) if was_reused && e.fault_class() == TransportFaultClass::TransientTransport => {
                return Err(Attempt::Retry(e));
            }
            Err(e) => return Err(Attempt::Fatal(e)),
        };

        if was_reused {
            self.shared.reused_streams.fetch_add(1, Ordering::Relaxed);
        }
        let mut guard = lock(&stream_pool);
        if conn.close_reason().is_none() {
            guard.push(stream_class, send, recv);
        }
        Ok(body)
    }

    /// Observed remote address of a live connection to `peer`.
    pub fn remote_addr(&self, peer: &str) -> Option<SocketAddr> {
        lock(&self.shared.pool)
            .get(peer)
            .filter(|l| l.conn.close_reason().is_none())
            .map(|l| l.conn.remote_address())
    }

    /// Whether `peer` closed its connection to us on purpose (it shut down or
    /// Returns `true` if `peer` is marked as having departed.
    pub fn has_departed(&self, peer: &str) -> bool {
        lock(&self.shared.departed).contains(peer)
    }

    /// Clear any departed marker for `peer` prior to an intentional on-demand redial.
    pub fn clear_departed(&self, peer: &str) {
        lock(&self.shared.departed).remove(peer);
    }

    /// Whether a live pooled connection to `peer` exists.
    pub fn is_connected(&self, peer: &str) -> bool {
        lock(&self.shared.pool)
            .get(peer)
            .is_some_and(|l| l.conn.close_reason().is_none())
    }

    /// Stable QUIC connection ID for the live pooled connection to `peer`, if any.
    pub(crate) fn connection_stable_id(&self, peer: &str) -> Option<usize> {
        lock(&self.shared.pool)
            .get(peer)
            .filter(|l| l.conn.close_reason().is_none())
            .map(|l| l.conn.stable_id())
    }

    /// Drop the pooled connection to `peer`, if any.
    pub fn disconnect(&self, peer: &str) {
        if let Some(link) = lock(&self.shared.pool).remove(peer) {
            link.conn.close(0u32.into(), b"disconnect");
        }
    }

    /// Latest per-peer QUIC path telemetry snapshots (`quinn::Connection::stats()`).
    /// Non-blocking: reads the latest 500ms background sampler snapshot.
    pub fn peer_link_stats(&self) -> HashMap<PeerId, PeerPathSnapshot> {
        lock(&self.shared.path_stats).clone()
    }

    /// Latest QUIC path telemetry snapshot for a single `peer`, if available.
    pub fn peer_link_stat(&self, peer: &str) -> Option<PeerPathSnapshot> {
        lock(&self.shared.path_stats).get(peer).copied()
    }

    /// Force an immediate path-stats sample across all live pooled connections.
    pub fn refresh_peer_link_stats(&self) {
        self.shared.sample_path_stats();
    }

    /// Close every connection and stop accepting. Idempotent.
    pub async fn shutdown(&self) {
        self.endpoint.close(0u32.into(), b"shutdown");
        lock(&self.shared.pool).clear();
        if let Some(task) = lock(&self.stats_task).take() {
            task.abort();
        }
        let task = lock(&self.accept_task).take();
        if let Some(task) = task {
            let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
        }
        let _ = tokio::time::timeout(Duration::from_secs(2), self.endpoint.wait_idle()).await;
    }
}

impl Drop for QuicTransport {
    fn drop(&mut self) {
        if let Some(task) = lock(&self.stats_task).take() {
            task.abort();
        }
        self.endpoint.close(0u32.into(), b"dropped");
    }
}
