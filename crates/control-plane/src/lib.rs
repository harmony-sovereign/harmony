//! Control plane for P2P discovery, peer capability exchange, and pipeline routing.
//!
//! Responsibilities:
//! - Real QUIC transport with certificate-derived peer identity (`transport`)
//! - Peer registration, RTT tracking and layer auto-assignment (`network`, `registry`)
//! - Geo-aware RTT-based pipeline routing (`router`)
//! - `MockNetworkDiscovery` for fast, network-free unit tests (`discovery`)
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod discovery;
pub mod network;
pub mod registry;
pub mod router;
pub mod secret_fs;
pub mod transport;

pub use async_trait::async_trait;
pub use discovery::{DiscoveryError, MockNetworkDiscovery, NetworkDiscovery};
pub use network::{
    derive_invite_key, dialable_addr, is_valid_shard_name, normalize_listen_addr,
    parse_allowed_peer_id, parse_allowed_peers_text, parse_invite_sig_hex, sign_swarm_invite,
    AdmissionConfig, AllowlistConfig, ControlPlaneNetwork, DirectRouteResolver, LocalShardCatalog,
    NetworkConfig, DEFAULT_HOP_DIAL_TIMEOUT, P2P_SHARD_CHUNK_BYTES, REVOKED_PEERS_FILENAME,
};
pub use registry::{
    plan_overload_slice_split, LayerPlan, PeerHealthState, PeerRegistry, PeerReputation,
    PlannedSliceSplit, StageHealth, UNHEALTHY_COOLDOWN,
};
pub use router::{PipelineRouter, StageAssignment};
pub use secret_fs::{ensure_secret_parent_dir, open_secret_append_file, write_secret_file_atomic};
pub use transport::{
    classify_transport_error, is_offset_mismatch_message, is_worker_overload_timeout_message,
    jittered_retry_delay, load_or_create_identity_dir, load_or_create_identity_file,
    parse_offset_mismatch_cache_holds, MtuProfile, PeerPathSnapshot, PeerTlsAcl, QuicTransport,
    RequestHandler, StreamClass, TransportConfig, TransportError, TransportFaultClass,
    BLACKHOLE_FLOOR_MTU, TRANSIENT_RETRY_BACKOFFS_MS,
};
