//! `ControlPlaneNetwork`: binds a QUIC listener, joins seed peers, registers
//! this node's capability, gossips the peer directory, and keeps live RTT
//! measurements.
//!
//! # Mesh discovery
//!
//! A node needs just one seed. Registration replies and heartbeat replies
//! carry the responder's peer directory. Entries are **dial hints only**:
//! for every unknown peer the node dials the advertised address with the
//! advertised identity *pinned*, registers itself, and takes the peer's own
//! authenticated `self_record`. A malicious peer can therefore make us dial
//! an address, but can never inject a capability into our routing table.
//!
//! Control messages (register, heartbeat, ping, claims, knowledge adverts,
//! directory sync) are handled here. Everything else (forward / verify /
//! evict / RAG query) is delegated to the `RequestHandler` supplied by
//! `node-daemon`, which keeps this crate free of any dependency on the
//! compute and knowledge planes.

mod admission;
pub mod direct_route;
mod handler;
pub mod jws_identity;
mod lan_dns;
pub mod p2p_weights;
mod receipt_key;
pub mod rejection_log;
mod rtt_receipts;

#[cfg(test)]
pub(crate) mod rejection_log_tests;
#[cfg(test)]
mod tests;

pub use admission::{
    derive_invite_key, parse_allowed_peer_id, parse_allowed_peers_text, parse_invite_sig_hex,
    sign_swarm_invite, AdmissionConfig, AllowlistConfig,
};
pub use direct_route::{DirectRouteResolver, DEFAULT_HOP_DIAL_TIMEOUT};
pub use lan_dns::{sweep_lan_beacons, LanBeaconSummary};
pub use p2p_weights::{is_valid_shard_name, LocalShardCatalog, P2P_SHARD_CHUNK_BYTES};

use crate::discovery::{DiscoveryError, NetworkDiscovery, Result as DiscoveryResult};
use crate::registry::{LayerPlan, PeerRegistry};
use crate::router::{PipelineRouter, StageAssignment};
use crate::transport::{
    AdmissionGate, PeerTlsAcl, QuicTransport, RequestHandler, TransportConfig, TransportError,
};
use async_trait::async_trait;
use bytes::Bytes;
use ed25519_dalek::{SigningKey, VerifyingKey};
use handler::ControlHandler;
use protocol::serialization::{encode_frame_chunks, LEN_PREFIX_BYTES, MAX_UNADMITTED_FRAME_LEN};
use protocol::{
    ClaimLayersRequest, ClaimLayersResponse, ExecutionMode, LayerRange, LoadMetrics, Message,
    NodeRole, PeerCapability, PeerId, PeerRecord, PeerRegister, PublishCentroids, RegisterAck,
};
use rtt_receipts::{spawn_receipt_worker, PendingWorkReceipt, RttStats, WorkReceiptObserver};
use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, watch};
use tokio::task::{JoinHandle, JoinSet};
use tracing::{debug, info, warn};

/// Consecutive failed pings before a peer is considered gone.
pub(super) const MAX_PING_FAILURES: u32 = 3;
/// Peers a node keeps registered connections to via gossip.
const MAX_MESH_PEERS: usize = 128;
/// New dials started per directory sync, bounding gossip-driven fan-out.
const MAX_DIALS_PER_SYNC: usize = 16;
/// Records returned per directory reply.
pub(super) const MAX_RECORDS_PER_REPLY: usize = 256;
/// Minimum gap between dial attempts to the same peer.
pub(super) const DIAL_BACKOFF: Duration = Duration::from_secs(5);
/// Largest centroid list accepted in an advertisement.
pub(super) const MAX_BUCKET_KEYS: usize = 1024;
/// Port used by the LAN discovery beacon listener.
const DEFAULT_LAN_DISCOVERY_PORT: u16 = 7778;
/// Default QUIC service port used for DNS A/AAAA seeds.
pub(super) const DEFAULT_QUIC_PORT: u16 = 7777;
/// Wire header for LAN beacon payloads.
pub(super) const LAN_BEACON_MAGIC: &str = "harmony-lan-v2";
/// Filename for persisted revoked-peer identities inside `<data_dir>`.
pub const REVOKED_PEERS_FILENAME: &str = "revoked-peers.txt";
/// Maximum `(peer_id, timestamp_ms, nonce)` entries retained in the admission replay cache.
pub(super) const MAX_ADMISSION_REPLAY_CACHE: usize = 4096;

/// Full configuration for [`ControlPlaneNetwork::start`].
#[derive(Debug, Clone)]
pub struct NetworkConfig {
    pub listen_addr: SocketAddr,
    pub transport: TransportConfig,
    pub plan: LayerPlan,
    pub ping_interval: Duration,
    pub heartbeat_interval: Duration,
    /// Registered peers silent for longer than this are evicted.
    pub stale_after: Duration,
    pub role: NodeRole,
    /// Enable local-network UDP discovery beacons.
    pub lan_discovery: bool,
    /// UDP port bound and targeted by LAN discovery beacons.
    pub lan_discovery_port: u16,
    /// Interval between LAN discovery beacons.
    pub lan_discovery_interval: Duration,
    /// Optional shared-secret cluster admission enforcement.
    pub admission: Option<AdmissionConfig>,
    /// Optional Unix expiration timestamp (seconds) when authenticating via a signed expiring invite.
    pub invite_exp_sec: Option<u64>,
    /// Optional identity allowlist for enterprise deployments.
    pub allowlist: Option<AllowlistConfig>,
    /// Optional persistent denylist file of revoked peer IDs (`<data_dir>/revoked-peers.txt`).
    pub revoked_peers_file: Option<std::path::PathBuf>,
    /// DNS seeds (headless service names or SRV names).
    pub dns_seeds: Vec<String>,
    /// Poll cadence for DNS seed refresh.
    pub dns_discovery_interval: Duration,
    /// Optional explicit `--advertise-addr` for multi-host / K3s CNI / NAT direct routing.
    pub advertise_addr: Option<SocketAddr>,
    /// Bounded dial timeout for direct Stage `i -> i+1` hops.
    pub hop_dial_timeout: Duration,
    /// Cluster wire quantization policy enforced on join (`None` = unspecified/legacy).
    pub wire_quant: Option<protocol::WireQuantMode>,
}

impl Default for NetworkConfig {
    fn default() -> Self {
        Self {
            listen_addr: SocketAddr::from(([0, 0, 0, 0], 7777)),
            transport: TransportConfig::default(),
            plan: LayerPlan::default(),
            ping_interval: Duration::from_secs(2),
            heartbeat_interval: Duration::from_secs(2),
            stale_after: Duration::from_secs(10),
            role: NodeRole::Hybrid,
            lan_discovery: false,
            lan_discovery_port: DEFAULT_LAN_DISCOVERY_PORT,
            lan_discovery_interval: Duration::from_secs(2),
            admission: None,
            invite_exp_sec: None,
            allowlist: None,
            revoked_peers_file: None,
            dns_seeds: Vec::new(),
            dns_discovery_interval: Duration::from_secs(5),
            advertise_addr: None,
            hop_dial_timeout: DEFAULT_HOP_DIAL_TIMEOUT,
            wire_quant: None,
        }
    }
}
pub(super) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(super) fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

impl From<TransportError> for DiscoveryError {
    fn from(e: TransportError) -> Self {
        match e {
            TransportError::Remote { message, .. } => DiscoveryError::Rejected(message),
            other => DiscoveryError::Transport(other.to_string()),
        }
    }
}

/// Parse `addr` and reject anything we should not dial: unspecified or
/// multicast IPs and port 0.
pub fn dialable_addr(addr: &str) -> Option<SocketAddr> {
    let parsed: SocketAddr = addr.parse().ok()?;
    let ip = parsed.ip();
    (parsed.port() != 0 && !ip.is_unspecified() && !ip.is_multicast()).then_some(parsed)
}

/// Make an advertised address dialable by others: an unspecified IP
/// (`0.0.0.0:7777`) or an unparsable value is replaced with what we observed.
pub fn normalize_listen_addr(advertised: &str, observed: Option<SocketAddr>) -> String {
    match (advertised.parse::<SocketAddr>(), observed) {
        (Ok(a), Some(o)) if a.ip().is_unspecified() => {
            SocketAddr::new(o.ip(), a.port()).to_string()
        }
        (Ok(a), _) => a.to_string(),
        (Err(_), Some(o)) => o.to_string(),
        (Err(_), None) => advertised.to_string(),
    }
}

pub(super) struct LocalState {
    pub(super) capability: Option<PeerCapability>,
    pub(super) knowledge: Option<PublishCentroids>,
    pub(super) listen_addr: String,
    pub(super) load: LoadMetrics,
    pub(super) kv_prefix_bloom: Vec<u64>,
    pub(super) kv_block_tokens: u16,
    /// Hardware telemetry advertised on this node's own registration.
    ///
    /// The coordinator only learns a peer's capacity from the registration
    /// payload, so a node that hosts layers locally must publish its own
    /// telemetry or the cluster plan will not reserve (or size) its slice.
    pub(super) hardware: Option<protocol::WorkerHardwareTelemetry>,
    /// Allocation request this node advertises for its own slice
    /// (`Manual { start, end }` for an explicit `--layers` reservation).
    pub(super) allocation_request: protocol::AllocationRequest,
}

/// Self-organizing P2P mesh network managing peer discovery, capability registration,
/// RTT telemetry, admission enforcement, and pipeline routing.
pub struct ControlPlaneNetwork {
    transport: QuicTransport,
    registry: Arc<PeerRegistry>,
    cfg: NetworkConfig,
    local: RwLock<LocalState>,
    rtts: RwLock<HashMap<PeerId, RttStats>>,
    /// Seeds given explicitly; never dropped for being unresponsive.
    bootstrap: Mutex<Vec<PeerId>>,
    /// Where each seed was dialed, so a dropped link to it can be re-made.
    /// Other peers are rediscovered through gossip instead.
    bootstrap_addrs: Mutex<HashMap<PeerId, SocketAddr>>,
    /// Every peer we have registered with (seeds and gossip-discovered).
    mesh: Mutex<HashSet<PeerId>>,
    /// Connection `stable_id` on which `register_with` last succeeded for each peer.
    mesh_conn_ids: Mutex<HashMap<PeerId, usize>>,
    dial_attempts: Mutex<HashMap<PeerId, Instant>>,
    dns_dial_attempts: Mutex<HashMap<SocketAddr, Instant>>,
    dns_connected_addrs: Mutex<HashMap<SocketAddr, PeerId>>,
    last_allowed_file_modified: Mutex<Option<SystemTime>>,
    last_allowed_file_digest: Mutex<Option<[u8; 32]>>,
    admission: Option<AdmissionConfig>,
    admitted_peers: Arc<Mutex<HashSet<PeerId>>>,
    admission_replay_cache: Mutex<HashMap<(PeerId, u64, u64), u64>>,
    pub(super) rejection_limiter: Arc<rejection_log::RejectionLogLimiter>,
    receipt_signing_key: SigningKey,
    receipt_verifying_key: VerifyingKey,
    work_receipt_observer: RwLock<Option<WorkReceiptObserver>>,
    receipt_tx: mpsc::Sender<PendingWorkReceipt>,
    nonce: AtomicU64,
    /// Gossip-driven joins currently running; zero means discovery has settled.
    joins_in_flight: AtomicUsize,
    host_locally: AtomicBool,
    shard_catalog: Arc<LocalShardCatalog>,
    shutdown_tx: watch::Sender<bool>,
    tasks: Mutex<Vec<JoinHandle<()>>>,
}

/// Split `[peer_id@]host:port` into an optional pinned identity and an address.
pub fn parse_peer_addr(spec: &str) -> DiscoveryResult<(Option<String>, String)> {
    let spec = spec.trim();
    if spec.is_empty() {
        return Err(DiscoveryError::BootstrapFailed("empty peer address".into()));
    }
    match spec.split_once('@') {
        Some((id, addr)) if !id.is_empty() && !addr.is_empty() => {
            Ok((Some(id.to_string()), addr.to_string()))
        }
        Some(_) => Err(DiscoveryError::BootstrapFailed(format!(
            "malformed peer address '{spec}'"
        ))),
        None => Ok((None, spec.to_string())),
    }
}

pub(super) fn short(peer: &str) -> &str {
    &peer[..peer.len().min(8)]
}

impl ControlPlaneNetwork {
    /// Bind the listener and start background RTT / heartbeat / eviction loops.
    /// `data_handler` serves forward / verify / evict / RAG requests.
    pub async fn start(
        cfg: NetworkConfig,
        data_handler: Arc<dyn RequestHandler>,
    ) -> DiscoveryResult<Arc<Self>> {
        let registry = Arc::new(PeerRegistry::new(cfg.plan));
        if let Some(allowlist) = cfg.allowlist.as_ref() {
            let mut initial = allowlist.peers.clone();
            if let Some(path) = allowlist.file_path.as_deref() {
                if let Ok(text) = std::fs::read_to_string(path) {
                    initial.extend(parse_allowed_peers_text(&text));
                }
            }
            registry.set_allowed_peers(Some(initial));
        }
        if let Some(revoked_path) = cfg.revoked_peers_file.as_deref() {
            match std::fs::read_to_string(revoked_path) {
                Ok(text) => {
                    registry.set_revoked_peers(parse_allowed_peers_text(&text));
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    return Err(DiscoveryError::Transport(format!(
                        "reading revoked peers file {}: {err}",
                        revoked_path.display()
                    )));
                }
            }
        }
        let handler = Arc::new(ControlHandler {
            registry: registry.clone(),
            data: data_handler,
            admission_required: cfg.admission.is_some(),
            net: OnceLock::new(),
        });
        let admitted_peers = Arc::new(Mutex::new(HashSet::new()));
        let admission_gate: Option<AdmissionGate> = cfg.admission.as_ref().map(|_| {
            let admitted = admitted_peers.clone();
            Arc::new(move |peer: &PeerId| lock(&admitted).contains(peer)) as AdmissionGate
        });
        let receipt_signing_key =
            receipt_key::load_or_create_receipt_signing_key(cfg.transport.identity_dir.as_deref())?;
        let receipt_verifying_key = receipt_signing_key.verifying_key();
        let tls_acl = PeerTlsAcl {
            allowed_peers: registry.allowed_peers_handle(),
            revoked_peers: registry.revoked_peers_handle(),
        };
        let transport = QuicTransport::bind_with_admission_and_acl(
            cfg.listen_addr,
            cfg.transport.clone(),
            handler.clone(),
            admission_gate,
            Some(tls_acl),
        )?;
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (receipt_tx, receipt_rx) = mpsc::channel::<PendingWorkReceipt>(256);

        let net = Arc::new(Self {
            transport,
            registry,
            local: RwLock::new(LocalState {
                capability: None,
                knowledge: None,
                listen_addr: String::new(),
                load: LoadMetrics::default(),
                kv_prefix_bloom: Vec::new(),
                kv_block_tokens: 0,
                hardware: None,
                allocation_request: protocol::AllocationRequest::Auto,
            }),
            rtts: RwLock::new(HashMap::new()),
            bootstrap: Mutex::new(Vec::new()),
            bootstrap_addrs: Mutex::new(HashMap::new()),
            mesh: Mutex::new(HashSet::new()),
            mesh_conn_ids: Mutex::new(HashMap::new()),
            dial_attempts: Mutex::new(HashMap::new()),
            dns_dial_attempts: Mutex::new(HashMap::new()),
            dns_connected_addrs: Mutex::new(HashMap::new()),
            last_allowed_file_modified: Mutex::new(None),
            last_allowed_file_digest: Mutex::new(None),
            admission: cfg.admission.clone(),
            admitted_peers,
            admission_replay_cache: Mutex::new(HashMap::new()),
            rejection_limiter: Arc::new(rejection_log::RejectionLogLimiter::default()),
            receipt_signing_key,
            receipt_verifying_key,
            work_receipt_observer: RwLock::new(None),
            receipt_tx,
            nonce: AtomicU64::new(1),
            joins_in_flight: AtomicUsize::new(0),
            host_locally: AtomicBool::new(false),
            shard_catalog: Arc::new(LocalShardCatalog::new()),
            shutdown_tx,
            tasks: Mutex::new(Vec::new()),
            cfg,
        });
        // The handler only holds a weak reference, so it cannot keep the network alive.
        let _ = handler.net.set(Arc::downgrade(&net));

        let receipt_worker =
            spawn_receipt_worker(net.clone(), receipt_rx, net.shutdown_tx.subscribe());
        lock(&net.tasks).push(receipt_worker);

        let addr = net.transport.local_addr()?;
        if let Ok(mut local) = net.local.write() {
            local.listen_addr = net
                .cfg
                .advertise_addr
                .map_or_else(|| addr.to_string(), |a| a.to_string());
        }
        info!(peer_id = %net.local_peer_id(), %addr, "control plane listening");

        let handles = vec![
            tokio::spawn(Self::ping_loop(net.clone(), shutdown_rx.clone())),
            tokio::spawn(Self::heartbeat_loop(net.clone(), shutdown_rx.clone())),
            tokio::spawn(Self::eviction_loop(net.clone(), shutdown_rx)),
        ];
        lock(&net.tasks).extend(handles);
        if net.cfg.lan_discovery {
            lock(&net.tasks).push(tokio::spawn(Self::lan_discovery_loop(
                net.clone(),
                net.shutdown_tx.subscribe(),
            )));
        }
        if !net.cfg.dns_seeds.is_empty() {
            lock(&net.tasks).push(tokio::spawn(Self::dns_discovery_loop(
                net.clone(),
                net.shutdown_tx.subscribe(),
            )));
        }
        if net
            .cfg
            .allowlist
            .as_ref()
            .and_then(|cfg| cfg.file_path.clone())
            .is_some()
        {
            lock(&net.tasks).push(tokio::spawn(Self::allowlist_reload_loop(
                net.clone(),
                net.shutdown_tx.subscribe(),
            )));
        }
        Ok(net)
    }
    pub fn local_peer_id(&self) -> &PeerId {
        self.transport.local_peer_id()
    }

    pub fn local_addr(&self) -> DiscoveryResult<SocketAddr> {
        Ok(self.transport.local_addr()?)
    }

    pub fn transport(&self) -> &QuicTransport {
        &self.transport
    }

    pub fn registry(&self) -> &Arc<PeerRegistry> {
        &self.registry
    }

    /// True when shared cluster-secret admission control (`--cluster-secret`) is enabled.
    pub fn has_admission_control(&self) -> bool {
        self.admission.is_some()
    }

    pub(super) fn is_peer_admitted(&self, peer_id: &str) -> bool {
        lock(&self.admitted_peers).contains(peer_id)
    }

    pub(super) fn mark_peer_admitted(&self, peer_id: &str) {
        lock(&self.admitted_peers).insert(peer_id.to_string());
    }

    pub(super) fn revoke_peer_admission(&self, peer_id: &str) {
        lock(&self.admitted_peers).remove(peer_id);
    }

    pub(super) fn is_peer_revoked(&self, peer_id: &str) -> bool {
        self.registry
            .revoked_peers_handle()
            .read()
            .is_ok_and(|revoked| revoked.contains(peer_id))
    }

    /// Dial one bootstrap peer (`[peer_id@]host:port`), take an initial RTT
    /// sample, and remember it for registration and heartbeats.
    pub async fn connect_bootstrap(&self, spec: &str) -> DiscoveryResult<PeerId> {
        let (pinned, addr) = parse_peer_addr(spec)?;
        let timeout = self.cfg.transport.connect_timeout;
        let resolved = tokio::time::timeout(timeout, tokio::net::lookup_host(addr.clone()))
            .await
            .map_err(|_| DiscoveryError::BootstrapFailed(format!("resolving {addr} timed out")))?
            .map_err(|e| DiscoveryError::BootstrapFailed(format!("resolving {addr}: {e}")))?
            .next()
            .ok_or_else(|| {
                DiscoveryError::BootstrapFailed(format!("{addr} resolved to nothing"))
            })?;

        let peer = self.transport.connect(resolved, pinned.as_deref()).await?;
        if !self.registry.is_allowed_peer(&peer) {
            self.transport.disconnect(&peer);
            return Err(DiscoveryError::Rejected(
                "bootstrap peer is not in the allowlist".into(),
            ));
        }
        lock(&self.bootstrap_addrs).insert(peer.clone(), resolved);
        {
            let mut known = lock(&self.bootstrap);
            if !known.contains(&peer) {
                known.push(peer.clone());
            }
        }
        if let Err(e) = self.ping_peer(&peer).await {
            warn!(error = %e, "initial ping to bootstrap peer failed");
        }
        Ok(peer)
    }

    pub fn bootstrap_peers(&self) -> Vec<PeerId> {
        lock(&self.bootstrap).clone()
    }

    /// Peers this node has registered with (seeds plus discovered).
    pub fn mesh_peers(&self) -> Vec<PeerId> {
        let mut peers: Vec<PeerId> = lock(&self.mesh).iter().cloned().collect();
        peers.sort();
        peers
    }

    /// Ask `peer`'s router for the best uncovered layer slice for our budget.
    pub async fn claim_layers(
        &self,
        peer: &str,
        pledged_ram_mb: u32,
        pledged_vram_mb: u32,
        execution_mode: ExecutionMode,
    ) -> DiscoveryResult<ClaimLayersResponse> {
        self.claim_layers_with_rebalance(
            peer,
            pledged_ram_mb,
            pledged_vram_mb,
            execution_mode,
            false,
        )
        .await
    }

    /// Build a [`DirectRouteResolver`] configured with this node's bound listen
    /// address, optional `--advertise-addr`, and bounded hop dial timeout.
    pub fn direct_route_resolver(&self) -> DirectRouteResolver {
        let local_addr = self.transport.local_addr().unwrap_or(self.cfg.listen_addr);
        DirectRouteResolver::new(
            local_addr,
            self.cfg.advertise_addr,
            self.cfg.hop_dial_timeout,
        )
    }

    /// Ensure `peer_id` has an active QUIC connection **and** has completed
    /// `PeerRegister` cluster admission before sending any data-plane RPC
    /// (such as `ForwardRequest`) directly to it.
    ///
    /// Resolves multi-candidate dial addresses via [`DirectRouteResolver`]
    /// (loopback shortcut -> registered capability -> `hop_listen_addr` hint ->
    /// observed/bootstrap address), avoiding gossip-before-inference races and
    /// unadmitted dial poisoning.
    pub async fn ensure_authenticated_peer(
        self: &Arc<Self>,
        peer_id: &str,
        hop_listen_addr: &str,
    ) -> DiscoveryResult<()> {
        if peer_id == self.local_peer_id() {
            return Err(DiscoveryError::Rejected("cannot dial self".into()));
        }
        if !self.registry.is_allowed_peer(peer_id) {
            return Err(DiscoveryError::Rejected(
                "peer is not in the allowlist".into(),
            ));
        }

        if !self.transport.is_connected(peer_id) {
            if self.transport.has_departed(peer_id) {
                return Err(DiscoveryError::Transport(
                    "the peer closed its connection".into(),
                ));
            }
            let registered_addr = self.registry.capability_of(peer_id).map(|c| c.listen_addr);
            let observed = self.transport.remote_addr(peer_id);
            let bootstrap = lock(&self.bootstrap_addrs).get(peer_id).copied();
            let resolver = self.direct_route_resolver();
            let candidates = resolver.resolve_candidates(
                registered_addr.as_deref(),
                (!hop_listen_addr.is_empty()).then_some(hop_listen_addr),
                observed,
                bootstrap,
            );
            if candidates.is_empty() {
                return Err(DiscoveryError::Transport(format!(
                    "no dialable address for peer {}",
                    short(peer_id)
                )));
            }

            let dial_timeout = resolver.hop_dial_timeout();
            let mut last_err = None;
            for addr in candidates {
                match self
                    .transport
                    .connect_within(addr, Some(peer_id), dial_timeout)
                    .await
                {
                    Ok(_) => {
                        last_err = None;
                        break;
                    }
                    Err(e) => {
                        debug!(
                            peer = %short(peer_id),
                            %addr,
                            error = %e,
                            "direct stage hop dial candidate failed"
                        );
                        last_err = Some(e);
                    }
                }
            }
            if let Some(err) = last_err {
                return Err(err.into());
            }
        }

        if self.has_admission_control() && !self.is_peer_admitted(peer_id) {
            if self.local_register().is_some() {
                self.register_with(peer_id).await?;
            } else {
                self.authenticate_pre_claim(peer_id).await?;
            }
        }
        Ok(())
    }

    async fn authenticate_pre_claim(&self, peer: &str) -> DiscoveryResult<()> {
        if !self.has_admission_control() || self.is_peer_admitted(peer) {
            return Ok(());
        }
        let peer_id = self.local_peer_id().clone();
        let listen_addr = self
            .local
            .read()
            .map(|l| l.listen_addr.clone())
            .unwrap_or_default();
        let pre_reg = PeerRegister {
            admission: self.admission_proof_for(&peer_id, &listen_addr, 0),
            capability: PeerCapability {
                peer_id,
                available_ram_mb: 0,
                available_vram_mb: 0,
                compute_score: 0.0,
                rtt_bucket_ms: 0,
                layer_range: LayerRange { start: 0, end: 0 },
                quantization_capable: true,
                uptime_pct: 100.0,
                execution_mode: ExecutionMode::TensorSlice,
                listen_addr,
                vocab_fingerprint: 0,
                answers_subqueries: false,
                token_input: false,
                total_layers: None,
                advertised_models: Vec::new(),
                specialization: protocol::ComputeSpecialization::default(),
                advertised_adapters: Vec::new(),
                activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
                build_sha: None,
                compiled_backends: Vec::new(),
            },
            role: self.cfg.role,
            load: LoadMetrics::default(),
            knowledge: None,
            kv_prefix_bloom: Vec::new(),
            kv_block_tokens: 0,
            allocation_request: protocol::AllocationRequest::Auto,
            hardware: None,
            link_rtt_ms: None,
            wire_quant: self.cfg.wire_quant,
        };
        let request_nonce = pre_reg.admission.as_ref().map_or(0, |a| a.nonce);
        match self
            .transport
            .request(peer, &Message::PeerRegister(pre_reg))
            .await?
        {
            Message::RegisterAck(ack) if ack.accepted => {
                if let Err(reason) =
                    self.verify_register_ack_admission(peer, request_nonce, &ack.reason)
                {
                    self.transport.disconnect(peer);
                    return Err(DiscoveryError::Rejected(reason));
                }
                if self.local_hosts_layers() {
                    if let (Some(local), Some(remote)) = (self.cfg.wire_quant, ack.wire_quant) {
                        if local != remote {
                            self.transport.disconnect(peer);
                            return Err(DiscoveryError::Rejected(format!(
                                "wire_quant policy mismatch: cluster uses '{}', but this node requested '{}'. Restart with `--wire-quant {}`.",
                                remote.canonical_wire_label(),
                                local.canonical_wire_label(),
                                remote.canonical_wire_label(),
                            )));
                        }
                    }
                }
                self.mark_peer_admitted(peer);
                Ok(())
            }
            other => Err(DiscoveryError::Rejected(format!(
                "pre-claim admission answered with {:?}",
                other.message_type()
            ))),
        }
    }

    /// Ask `peer`'s router for the best uncovered layer slice for our budget, optionally
    /// allowing live overload slice splitting when `0..total_layers` is already covered.
    pub async fn claim_layers_with_rebalance(
        &self,
        peer: &str,
        pledged_ram_mb: u32,
        pledged_vram_mb: u32,
        execution_mode: ExecutionMode,
        allow_rebalance_split: bool,
    ) -> DiscoveryResult<ClaimLayersResponse> {
        self.authenticate_pre_claim(peer).await?;
        let request = Message::ClaimLayersRequest(ClaimLayersRequest {
            pledged_ram_mb,
            pledged_vram_mb,
            execution_mode,
            allow_rebalance_split,
        });
        match self.transport.request(peer, &request).await? {
            Message::ClaimLayersResponse(r) => Ok(r),
            other => Err(DiscoveryError::Rejected(format!(
                "unexpected reply {:?}",
                other.message_type()
            ))),
        }
    }

    /// Ask the coordinator `peer` for this worker's global cluster layer assignment.
    pub async fn request_cluster_assignment(
        &self,
        peer: &str,
        req: protocol::GetClusterAssignmentRequest,
    ) -> DiscoveryResult<protocol::ClusterAssignmentResponse> {
        self.authenticate_pre_claim(peer).await?;
        let request = Message::GetClusterAssignmentRequest(req);
        match self.transport.request(peer, &request).await? {
            Message::ClusterAssignmentResponse(r) => Ok(r),
            Message::Error(e) => Err(DiscoveryError::Rejected(e.message)),
            other => Err(DiscoveryError::Rejected(format!(
                "unexpected reply {:?}",
                other.message_type()
            ))),
        }
    }

    /// Return a snapshot of this node's currently advertised capability.
    pub fn local_capability(&self) -> Option<PeerCapability> {
        self.local.read().ok().and_then(|g| g.capability.clone())
    }

    /// Update the capability advertised in registrations and heartbeats.
    /// An empty `listen_addr` is filled with this node's bound address.
    pub fn set_local_capability(&self, mut capability: PeerCapability) {
        if let Ok(mut local) = self.local.write() {
            if capability.listen_addr.is_empty() {
                capability.listen_addr = local.listen_addr.clone();
            }
            local.capability = Some(capability);
        }
    }

    pub fn set_local_load(&self, load: LoadMetrics) {
        if let Ok(mut local) = self.local.write() {
            local.load = load;
        }
    }

    /// Declare how this node's own slice should be planned: its hardware telemetry
    /// and the allocation request advertised in its self-registration.
    ///
    /// A node that hosts layers locally is a first-class input to the cluster plan.
    /// Without this, the coordinator plans from remote workers only and will hand a
    /// joining worker layers that this node already serves (rejected by the
    /// overlap guard). Passing [`AllocationRequest::Manual`] pins the exact
    /// `--layers` span so the planner reserves it instead of re-partitioning it.
    pub fn set_local_plan_context(
        &self,
        hardware: Option<protocol::WorkerHardwareTelemetry>,
        allocation_request: protocol::AllocationRequest,
    ) {
        if let Ok(mut local) = self.local.write() {
            local.hardware = hardware;
            local.allocation_request = allocation_request;
        }
    }

    /// Update the advertised `KVCompass` 1024-bit PrefixKV Bloom filter and block token size.
    pub fn set_local_kv_prefix_bloom(&self, kv_prefix_bloom: Vec<u64>, kv_block_tokens: u16) {
        if let Ok(mut local) = self.local.write() {
            local.kv_prefix_bloom = kv_prefix_bloom;
            local.kv_block_tokens = kv_block_tokens;
        }
    }

    /// Set (or clear) the federated-RAG advertisement; call
    /// [`Self::publish_knowledge`] to push it to the mesh.
    pub fn set_local_knowledge(&self, knowledge: Option<PublishCentroids>) {
        if let Ok(mut local) = self.local.write() {
            local.knowledge = knowledge;
        }
    }

    /// This node's own authoritative record, if a capability is set.
    pub fn local_record(&self) -> Option<PeerRecord> {
        let local = self.local.read().ok()?;
        Some(PeerRecord {
            capability: local.capability.clone()?,
            role: self.cfg.role,
            knowledge: local.knowledge.clone(),
        })
    }

    /// `true` when this node's advertised capability serves layers (and therefore
    /// takes part in the cluster's inter-stage wire-quant contract).
    ///
    /// Gateways and clients advertise an empty range: their hop dtype is negotiated
    /// per request, so the cluster policy does not bind them.
    fn local_hosts_layers(&self) -> bool {
        self.local_capability().is_some_and(|cap| {
            cap.execution_mode == protocol::ExecutionMode::WholeModelToken
                || cap.layer_range.start < cap.layer_range.end
        })
    }

    pub(super) fn local_register(&self) -> Option<PeerRegister> {
        let local = self.local.read().ok()?;
        let capability = local.capability.clone()?;
        Some(PeerRegister {
            admission: self.admission_proof_for(
                &capability.peer_id,
                &capability.listen_addr,
                capability.vocab_fingerprint,
            ),
            capability,
            role: self.cfg.role,
            load: local.load.clone(),
            knowledge: local.knowledge.clone(),
            kv_prefix_bloom: local.kv_prefix_bloom.clone(),
            kv_block_tokens: local.kv_block_tokens,
            allocation_request: local.allocation_request,
            hardware: local.hardware.clone(),
            link_rtt_ms: None,
            wire_quant: self.cfg.wire_quant,
        })
    }

    /// Count this node's own layers in its own registry, so layer claims and
    /// routes see them. The entry is kept fresh by the heartbeat loop.
    pub fn enable_local_hosting(&self) -> DiscoveryResult<()> {
        let register = self.local_register().ok_or_else(|| {
            DiscoveryError::DhtError("local capability not set; call set_local_capability".into())
        })?;
        self.registry
            .register(self.local_peer_id(), register)
            .map_err(DiscoveryError::Rejected)?;
        self.host_locally.store(true, Ordering::Relaxed);
        Ok(())
    }

    /// Transition this node out of active layer hosting (e.g. when demoted to
    /// `Standby`), clearing its local registry slice to `[0, 0)` so incoming
    /// gossip slices never collide with a stale pre-demotion self-entry.
    pub fn disable_local_hosting(&self) {
        self.host_locally.store(false, Ordering::Relaxed);
        if let Some(mut cap) = self.local_capability() {
            cap.layer_range = LayerRange { start: 0, end: 0 };
            cap.token_input = false;
            cap.total_layers = None;
            self.set_local_capability(cap);
        }
        self.registry.set_local_standby(self.local_peer_id());
    }

    /// Register with `peer` (must be connected), absorb its directory, and
    /// remember it as a mesh member.
    pub async fn register_with(self: &Arc<Self>, peer: &str) -> DiscoveryResult<()> {
        let register = self.local_register().ok_or_else(|| {
            DiscoveryError::DhtError("local capability not set; call set_local_capability".into())
        })?;
        if self.has_admission_control() && !self.is_peer_admitted(peer) {
            let msg = Message::PeerRegister(register.clone());
            let body_len = encode_frame_chunks(&msg)
                .map_err(TransportError::Codec)?
                .iter()
                .map(Bytes::len)
                .sum::<usize>()
                .saturating_sub(LEN_PREFIX_BYTES);
            if body_len > MAX_UNADMITTED_FRAME_LEN {
                self.authenticate_pre_claim(peer).await?;
            }
        }
        let request_nonce = register.admission.as_ref().map_or(0, |a| a.nonce);
        match self
            .transport
            .request(peer, &Message::PeerRegister(register))
            .await?
        {
            Message::RegisterAck(ack) if ack.accepted => {
                if let Err(reason) =
                    self.verify_register_ack_admission(peer, request_nonce, &ack.reason)
                {
                    self.revoke_peer_admission(peer);
                    self.transport.disconnect(peer);
                    return Err(DiscoveryError::Rejected(reason));
                }
                if self.local_hosts_layers() {
                    if let (Some(local), Some(remote)) = (self.cfg.wire_quant, ack.wire_quant) {
                        if local != remote {
                            self.revoke_peer_admission(peer);
                            self.transport.disconnect(peer);
                            return Err(DiscoveryError::Rejected(format!(
                                "wire_quant policy mismatch: cluster uses '{}', but this node requested '{}'. Restart with `--wire-quant {}`.",
                                remote.canonical_wire_label(),
                                local.canonical_wire_label(),
                                remote.canonical_wire_label(),
                            )));
                        }
                    }
                }
                self.mark_peer_admitted(peer);
                lock(&self.mesh).insert(peer.to_string());
                if let Some(cid) = self.transport.connection_stable_id(peer) {
                    lock(&self.mesh_conn_ids).insert(peer.to_string(), cid);
                }
                debug!(peer = %short(peer), known_peers = ack.peers.len(), "registered");
                self.absorb(peer, ack);
                Ok(())
            }
            other => Err(DiscoveryError::Rejected(format!(
                "registration answered with {:?}",
                other.message_type()
            ))),
        }
    }

    /// Register with every seed; returns how many accepted.
    pub async fn register_with_bootstrap(self: &Arc<Self>) -> DiscoveryResult<usize> {
        if self.local_register().is_none() {
            return Err(DiscoveryError::DhtError(
                "local capability not set; call set_local_capability".into(),
            ));
        }
        let peers = self.bootstrap_peers();
        if peers.is_empty() {
            return Err(DiscoveryError::BootstrapFailed(
                "no bootstrap peers connected".into(),
            ));
        }

        let mut accepted = 0;
        let mut last_error = String::new();
        for peer in peers {
            match self.register_with(&peer).await {
                Ok(()) => accepted += 1,
                Err(e) => {
                    warn!(peer = %short(&peer), error = %e, "registration failed");
                    last_error = e.to_string();
                }
            }
        }
        if accepted == 0 {
            return Err(DiscoveryError::Rejected(format!(
                "no bootstrap peer accepted registration: {last_error}"
            )));
        }
        Ok(accepted)
    }

    /// Push this node's updated capability registration to all bootstrap, mesh, and
    /// currently connected peers (e.g. after live slice narrowing).
    pub async fn broadcast_updated_registration(self: &Arc<Self>) -> usize {
        if self.local_register().is_none() {
            return 0;
        }
        let mut targets = HashSet::new();
        for peer in self
            .bootstrap_peers()
            .into_iter()
            .chain(self.mesh_peers())
            .chain(self.transport.connected_peers())
        {
            if &peer != self.local_peer_id() {
                targets.insert(peer);
            }
        }
        let mut tasks = JoinSet::new();
        for peer in targets {
            let net = self.clone();
            tasks.spawn(async move { net.register_with(&peer).await.is_ok() });
        }
        let mut acked = 0usize;
        while let Some(done) = tasks.join_next().await {
            if done.unwrap_or(false) {
                acked += 1;
            }
        }
        acked
    }

    /// Take a registration reply: its `self_record` is authoritative for
    /// `peer`; the directory is only a set of dial hints.
    fn absorb(self: &Arc<Self>, peer: &str, ack: RegisterAck) {
        if let Some(record) = ack.self_record {
            if record.capability.peer_id == peer {
                let mut capability = record.capability;
                capability.listen_addr = normalize_listen_addr(
                    &capability.listen_addr,
                    self.transport.remote_addr(peer),
                );
                let registration = PeerRegister {
                    admission: None,
                    capability,
                    role: record.role,
                    load: LoadMetrics::default(),
                    knowledge: record.knowledge,
                    kv_prefix_bloom: Vec::new(),
                    kv_block_tokens: 0,
                    allocation_request: protocol::AllocationRequest::Auto,
                    hardware: None,
                    link_rtt_ms: None,
                    wire_quant: None,
                };
                if let Err(reason) = self.registry.register(peer, registration) {
                    warn!(peer = %short(peer), %reason, "ignoring invalid peer record");
                }
            } else {
                warn!(peer = %short(peer), "peer sent a self record for another identity");
            }
        }
        self.discover(ack.peers);
    }

    /// Start joining peers we have heard of but do not know yet, and refresh
    /// liveness / probe already-registered peers announced via gossip.
    pub fn discover(self: &Arc<Self>, records: Vec<PeerRecord>) {
        if self.local_register().is_none() {
            return; // cannot register back yet
        }
        let mut started = 0;
        for record in records {
            let id = record.capability.peer_id;
            if id == *self.local_peer_id() || record.role == NodeRole::ClientEdge {
                continue;
            }
            if self.registry.contains(&id) {
                // Keep gossip-announced peers from flapping out of the registry
                // when there is no direct inference traffic, and trigger a
                // direct RTT probe (or refresh registration if layer_range changed).
                self.registry.touch(&id);
                let range_changed = self
                    .registry
                    .capability_of(&id)
                    .is_some_and(|c| c.layer_range != record.capability.layer_range);
                if self.transport.is_connected(&id) {
                    if self.try_claim_dial(&id) {
                        let net = self.clone();
                        tokio::spawn(async move {
                            if range_changed {
                                let _ = net.register_with(&id).await;
                            } else {
                                let _ = net.ping_peer(&id).await;
                            }
                        });
                    }
                    continue;
                }
                if self.transport.has_departed(&id) {
                    continue;
                }
                let Some(addr) = dialable_addr(&record.capability.listen_addr) else {
                    continue;
                };
                if started >= MAX_DIALS_PER_SYNC || !self.try_claim_dial(&id) {
                    continue;
                }
                started += 1;
                let net = self.clone();
                tokio::spawn(async move {
                    if let Err(e) = net.join_peer(id.clone(), addr).await {
                        debug!(peer = %short(&id), %addr, error = %e, "could not refresh discovered peer");
                    }
                });
                continue;
            }
            let Some(addr) = dialable_addr(&record.capability.listen_addr)
                .or_else(|| self.transport.remote_addr(&id))
                .or_else(|| lock(&self.bootstrap_addrs).get(&id).copied())
            else {
                continue;
            };
            if started >= MAX_DIALS_PER_SYNC || lock(&self.mesh).len() + started >= MAX_MESH_PEERS {
                break;
            }
            if !self.try_claim_dial(&id) {
                continue;
            }
            started += 1;
            // Counted before the task starts so a caller that just registered
            // can never observe "settled" while a join is still pending.
            self.joins_in_flight.fetch_add(1, Ordering::SeqCst);
            let net = self.clone();
            tokio::spawn(async move {
                let joined = net.clone().join_peer(id.clone(), addr).await;
                net.joins_in_flight.fetch_sub(1, Ordering::SeqCst);
                if let Err(e) = joined {
                    debug!(peer = %short(&id), %addr, error = %e, "could not join discovered peer");
                }
            });
        }
    }

    /// Wait until no gossip-driven join is running (every peer learned so far
    /// has been dialed and registered, transitively). Returns `false` if
    /// `max_wait` elapsed first. Call after registering to avoid querying a
    /// mesh that is still being discovered.
    pub async fn wait_for_discovery(&self, max_wait: Duration) -> bool {
        let deadline = Instant::now() + max_wait;
        while self.joins_in_flight.load(Ordering::SeqCst) > 0 {
            if Instant::now() >= deadline {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        true
    }

    pub(super) fn try_claim_dial(&self, peer: &str) -> bool {
        let backoff = DIAL_BACKOFF.min((self.cfg.stale_after / 2).max(Duration::from_millis(50)));
        let mut attempts = lock(&self.dial_attempts);
        match attempts.get(peer) {
            Some(last) if last.elapsed() < backoff => false,
            _ => {
                attempts.insert(peer.to_string(), Instant::now());
                true
            }
        }
    }

    /// Dial `addr` pinned to `peer`'s identity, register, and probe RTT.
    pub(super) async fn join_peer(
        self: Arc<Self>,
        peer: PeerId,
        addr: SocketAddr,
    ) -> DiscoveryResult<()> {
        if !self.registry.is_allowed_peer(&peer) {
            return Err(DiscoveryError::Rejected(
                "peer is not in the allowlist".into(),
            ));
        }
        if !self.transport.is_connected(&peer) {
            self.transport.connect(addr, Some(&peer)).await?;
        }
        self.register_with(&peer).await?;
        let _ = self.ping_peer(&peer).await;
        info!(peer = %short(&peer), %addr, "joined peer discovered via gossip");
        Ok(())
    }

    /// Push the local knowledge advertisement to every mesh peer; returns how
    /// many acknowledged. Also refreshes this node's own registry entry.
    pub async fn publish_knowledge(self: &Arc<Self>) -> DiscoveryResult<usize> {
        let ad = self
            .local
            .read()
            .ok()
            .and_then(|l| l.knowledge.clone())
            .ok_or_else(|| DiscoveryError::DhtError("no local knowledge to publish".into()))?;
        if self.host_locally.load(Ordering::Relaxed) {
            let _ = self
                .registry
                .set_knowledge(self.local_peer_id(), ad.clone());
        }

        let mut sends = JoinSet::new();
        for peer in self.mesh_peers() {
            let request = Message::PublishCentroids(ad.clone());
            let net = self.clone();
            sends.spawn(async move { net.transport.request(&peer, &request).await.is_ok() });
        }
        let mut acked = 0;
        while let Some(done) = sends.join_next().await {
            if done.unwrap_or(false) {
                acked += 1;
            }
        }
        Ok(acked)
    }

    /// Ordered tensor pipeline over confirmed peers.
    pub fn route(&self, total_layers: u16) -> DiscoveryResult<Vec<PeerCapability>> {
        self.registry
            .resolve_pipeline_route(total_layers)
            .map_err(DiscoveryError::DhtError)
    }

    /// Number of complete healthy pipeline replicas currently routable (`0` if uncovered).
    pub fn healthy_pipeline_replicas(&self, total_layers: u16) -> usize {
        self.registry.healthy_pipeline_replicas(total_layers)
    }

    /// Ordered tensor pipeline with, for every stage, warm standbys serving the
    /// identical layer range.
    pub fn route_with_backups(&self, total_layers: u16) -> DiscoveryResult<Vec<StageAssignment>> {
        PipelineRouter::new(self.registry.registered()).select_pipeline_with_backups(total_layers)
    }

    /// Best healthy peer serving exactly `range`, skipping `exclude`.
    pub fn replacement_for(&self, range: LayerRange, exclude: &[&str]) -> Option<PeerCapability> {
        PipelineRouter::new(self.registry.registered()).replacement_for(range, exclude)
    }

    /// Remote healthy peers that answer sub-queries, least loaded first.
    pub fn subquery_peers(&self) -> Vec<PeerCapability> {
        let mut peers = self.registry.subquery_peers();
        peers.retain(|p| p.peer_id != *self.local_peer_id());
        peers
    }

    /// Keep `peer` out of routing for a cooldown after a failed RPC.
    pub fn mark_peer_unhealthy(&self, peer: &str) {
        self.registry.mark_unhealthy(peer);
    }

    /// Ban `peer` for returning results that failed an audit and hang up.
    pub fn quarantine_peer(&self, peer: &str) {
        tracing::warn!(
            target: "harmony::security_audit",
            event = "peer_quarantined",
            peer_or_ip = %short(peer),
            "quarantined peer after audit fault"
        );
        self.registry.quarantine(peer);
        self.forget_peer(peer);
    }

    /// Permanently revoke `peer_id` across the TLS handshake verifier, registry,
    /// active QUIC sessions, and optional `<data_dir>/revoked-peers.txt` denylist.
    /// Returns `Ok(true)` if `peer_id` was newly revoked, `Ok(false)` if already revoked.
    pub fn revoke_peer(&self, peer_id: &str) -> DiscoveryResult<bool> {
        let Some(normalized) = parse_allowed_peer_id(peer_id) else {
            return Err(DiscoveryError::Rejected(
                "invalid peer_id (expected 64-character hex SHA-256 digest)".into(),
            ));
        };
        if normalized == *self.local_peer_id() {
            return Err(DiscoveryError::Rejected(
                "cannot revoke the local node's own peer_id".into(),
            ));
        }
        let newly_revoked = self.registry.revoke_peer(&normalized);
        self.forget_peer(&normalized);
        lock(&self.bootstrap).retain(|p| p != &normalized);
        lock(&self.bootstrap_addrs).remove(&normalized);
        if let Some(path) = self.cfg.revoked_peers_file.as_deref() {
            let mut sorted: Vec<String> = self.registry.revoked_peers().into_iter().collect();
            sorted.sort();
            let mut body = sorted.join("\n");
            if !body.is_empty() {
                body.push('\n');
            }
            crate::secret_fs::write_secret_file_atomic(path, body.as_bytes()).map_err(|e| {
                DiscoveryError::Transport(format!(
                    "persisting revoked peers file {}: {e}",
                    path.display()
                ))
            })?;
        }
        Ok(newly_revoked)
    }

    /// Load-balanced whole-model token verifier, never a tensor stage.
    pub fn select_whole_model_peer(&self) -> DiscoveryResult<PeerCapability> {
        self.registry
            .select_whole_model_peer()
            .ok_or_else(|| DiscoveryError::DhtError("no whole-model token peer available".into()))
    }

    /// Lowest-RTT whole-model token verifier serving `0..total_layers`.
    pub fn select_whole_model_peer_for(
        &self,
        total_layers: u16,
    ) -> DiscoveryResult<PeerCapability> {
        PipelineRouter::new(self.registry.registered()).select_whole_model_peer(total_layers)
    }

    /// Remote peers (never this node) advertising knowledge for `embedder_id`.
    pub fn knowledge_peers(&self, embedder_id: &str) -> Vec<(PeerId, PublishCentroids)> {
        let mut peers = self.registry.knowledge_peers(embedder_id);
        peers.retain(|(id, _)| id != self.local_peer_id());
        peers
    }

    pub(super) fn forget_peer(&self, peer: &str) {
        self.revoke_peer_admission(peer);
        self.registry.remove(peer);
        lock(&self.mesh).remove(peer);
        lock(&self.mesh_conn_ids).remove(peer);
        self.transport.disconnect(peer);
    }

    /// Stop background loops and close the endpoint.
    pub async fn shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
        let handles: Vec<_> = lock(&self.tasks).drain(..).collect();
        for handle in handles {
            let _ = tokio::time::timeout(Duration::from_secs(2), handle).await;
        }
        self.transport.shutdown().await;
    }
}

#[async_trait]
impl NetworkDiscovery for Arc<ControlPlaneNetwork> {
    /// Connect to the given bootstrap peers; succeeds if at least one answers.
    async fn bootstrap(&mut self, bootstrap_addrs: Vec<String>) -> DiscoveryResult<()> {
        if bootstrap_addrs.is_empty() {
            return Ok(());
        }
        let mut last_error = None;
        let mut connected = 0;
        for addr in &bootstrap_addrs {
            match self.connect_bootstrap(addr).await {
                Ok(_) => connected += 1,
                Err(e) => {
                    warn!(%addr, error = %e, "bootstrap peer unreachable");
                    last_error = Some(e);
                }
            }
        }
        match (connected, last_error) {
            (0, Some(e)) => Err(e),
            _ => Ok(()),
        }
    }

    async fn publish_capability(&self, capability: PeerCapability) -> DiscoveryResult<()> {
        self.set_local_capability(capability);
        if self.bootstrap_peers().is_empty() {
            return Ok(());
        }
        self.register_with_bootstrap().await.map(|_| ())
    }

    async fn find_peers_by_layer(
        &self,
        start: u16,
        end: u16,
    ) -> DiscoveryResult<Vec<PeerCapability>> {
        Ok(self.registry.find_by_layer(start, end))
    }

    async fn health_check(&self) -> DiscoveryResult<()> {
        let peers = self.bootstrap_peers();
        if peers.is_empty() {
            return Ok(());
        }
        for peer in peers {
            if self.ping_peer(&peer).await.is_ok() {
                return Ok(());
            }
        }
        Err(DiscoveryError::Transport(
            "no bootstrap peer responded to ping".into(),
        ))
    }
}
