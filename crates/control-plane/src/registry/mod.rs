//! In-memory peer registry kept by every node.
//!
//! The registry is the source of truth for "who hosts which layers" and
//! "who contributes which knowledge". Layer claims are reserved atomically
//! under one lock so two nodes joining at the same time are never handed the
//! same slice. Only *authoritative* entries (registered by the peer itself
//! over its authenticated connection) are routable; gossip is never inserted
//! directly.

pub mod allocation;
pub mod cluster_planner;
pub mod coordinator;
mod planner;
pub mod rebalance;
pub mod reputation;

#[cfg(test)]
mod planner_tests;
#[cfg(test)]
mod tests;

pub use planner::{
    HardwareAwarePlanner, LayerPlacementPlanner, PlacementDecision, PlacementRequest,
};
pub use rebalance::{
    plan_overload_slice_split, plan_overload_slice_split_with_policy, PlannedSliceSplit,
};
pub use reputation::PeerReputation;

use crate::router::PipelineRouter;
use coordinator::{ClusterPlanCoordinator, CoordinatorStatusSnapshot};
use planner::recommend_from_capabilities;
use protocol::{
    ClaimLayersResponse, ClusterAssignmentResponse, ClusterModelSpec, ExecutionMode,
    GetClusterAssignmentRequest, LayerRange, LoadMetrics, NodeRole, PeerCapability, PeerHeartbeat,
    PeerId, PeerRecord, PeerRegister, PublishCentroids, SpilloverPolicy, KV_COMPASS_BLOOM_WORDS,
};
use std::collections::{HashMap, HashSet};
use std::net::IpAddr;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};
use std::time::{Duration, Instant};

/// Shape of the model being served; drives layer auto-assignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerPlan {
    pub total_layers: u16,
    /// Estimated memory one layer needs (weights + KV headroom), in MB.
    pub layer_mem_mb: u32,
    /// Upper bound on how many layers a single node is asked to host.
    pub max_slice_layers: u16,
    /// Fingerprint of the swarm's tokenizer vocabulary. Peers that host layers
    /// must report the same value; `0` means "unset" (tests, text-only nodes).
    pub vocab_fingerprint: u64,
}

impl Default for LayerPlan {
    fn default() -> Self {
        Self {
            total_layers: 32,
            layer_mem_mb: 512,
            max_slice_layers: 8,
            vocab_fingerprint: 0,
        }
    }
}

/// Hardware-aware placement policy for [`PeerRegistry`] layer claiming.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HardwarePlanPolicy {
    /// Whether `max_slice_layers` was explicitly configured by the operator.
    /// When `false`, GPU claimants may expand past the default `8`-layer cap.
    pub max_slice_explicit: bool,
    /// Policy governing whether CPU-only workers may participate in the active hot path.
    pub spillover_policy: SpilloverPolicy,
    /// Optional explicit pipeline stage count override for testing or forced splits.
    pub force_stages: Option<u16>,
}

impl Default for HardwarePlanPolicy {
    fn default() -> Self {
        Self {
            max_slice_explicit: false,
            spillover_policy: SpilloverPolicy::GpuPreferred,
            force_stages: None,
        }
    }
}

#[derive(Debug, Clone)]
struct Entry {
    capability: PeerCapability,
    role: NodeRole,
    load: LoadMetrics,
    /// Locally measured RTT EWMA in milliseconds.
    rtt_ms: Option<f64>,
    knowledge: Option<PublishCentroids>,
    last_seen: Instant,
    /// Reserved by a layer claim but not yet confirmed by `PeerRegister`.
    provisional: bool,
    /// Excluded from routing until this instant (failed an RPC recently).
    unhealthy_until: Option<Instant>,
    /// Signed verification-token credits attributed to this peer.
    verified_tokens: u64,
    /// Gateway-tracked forward passes executed on this peer between heartbeats.
    gateway_forward_steps: u64,
    /// `KVCompass` 1024-bit Bloom filter of cached Stage-0 PrefixKV blocks.
    kv_prefix_bloom: Vec<u64>,
    /// Tokens per PrefixKV block on this peer (`0` = none).
    kv_block_tokens: u16,
}

/// Operational health state of a swarm peer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum PeerHealthState {
    Healthy,
    Degraded,
    Quarantined,
}

/// Ordered pipeline stage health and forward-step telemetry snapshot.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StageHealth {
    pub stage_index: usize,
    pub peer_id: PeerId,
    pub listen_addr: String,
    pub layer_range: LayerRange,
    pub status: PeerHealthState,
    pub rtt_ms: Option<f64>,
    pub forward_steps: u64,
    pub verified_tokens: u64,
    pub forwarded_tokens: u64,
    pub active_sessions: u32,
    pub queue_depth: u32,
}

fn sanitize_kv_bloom(bloom: Vec<u64>, block_tokens: u16) -> (Vec<u64>, u16) {
    if block_tokens > 0 && bloom.len() == KV_COMPASS_BLOOM_WORDS {
        (bloom, block_tokens)
    } else {
        (Vec::new(), 0)
    }
}

/// How long a peer that failed an RPC is kept out of routing before it may be
/// selected again (a fresh registration or heartbeat clears it sooner).
pub const UNHEALTHY_COOLDOWN: Duration = Duration::from_secs(10);

impl Entry {
    fn is_healthy(&self) -> bool {
        self.unhealthy_until.is_none_or(|t| Instant::now() >= t)
    }
}

/// Snapshot of one registry entry.
#[derive(Debug, Clone)]
pub struct PeerInfo {
    pub capability: PeerCapability,
    pub role: NodeRole,
    pub load: LoadMetrics,
    pub rtt_ms: Option<f64>,
    pub knowledge: Option<PublishCentroids>,
    pub provisional: bool,
    pub kv_prefix_bloom: Vec<u64>,
    pub kv_block_tokens: u16,
}

/// Thread-safe peer capability, layer-slice, health, and knowledge registry.
pub struct PeerRegistry {
    plan: RwLock<LayerPlan>,
    hardware_policy: RwLock<HardwarePlanPolicy>,
    placement_planner: RwLock<Arc<dyn LayerPlacementPlanner + Send + Sync>>,
    peers: Mutex<HashMap<PeerId, Entry>>,
    /// Local gateway in-flight request count per peer, bridging the heartbeat interval.
    gateway_inflight: Mutex<HashMap<PeerId, u32>>,
    /// Most recent gateway-observed `(stored_bytes, fp16_equiv_bytes)` across traversed stages
    /// before worker heartbeats publish `LoadMetrics.kv_*`.
    gateway_kv_snapshot: Mutex<Option<(u64, u64)>>,
    /// Serializes synchronous route solve + in-flight acquisition across concurrent gateway callers.
    route_selection_lock: Mutex<()>,
    /// Per-peer reputation ledger surviving transient disconnects and quarantine.
    reputations: Mutex<HashMap<PeerId, PeerReputation>>,
    /// Peers banned for failing an audit; they can never re-register.
    quarantined: Mutex<HashSet<PeerId>>,
    /// Optional allowlist of exact peer ids. `None` means unrestricted.
    allowed_peers: Arc<RwLock<Option<HashSet<PeerId>>>>,
    /// Explicitly revoked peer ids rejected across TLS handshakes and routing.
    revoked_peers: Arc<RwLock<HashSet<PeerId>>>,
    /// Coordinator-owned global cluster assignment state machine.
    coordinator: Mutex<ClusterPlanCoordinator>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn host_ip_from_listen_addr(addr: &str) -> String {
    if let Ok(sock) = addr.parse::<std::net::SocketAddr>() {
        return sock.ip().to_string();
    }
    addr.rsplit_once(':')
        .map(|(h, _)| h.trim_matches(|c| c == '[' || c == ']'))
        .unwrap_or(addr)
        .to_string()
}
impl PeerRegistry {
    pub fn new(plan: LayerPlan) -> Self {
        Self {
            plan: RwLock::new(plan),
            hardware_policy: RwLock::new(HardwarePlanPolicy::default()),
            placement_planner: RwLock::new(Arc::new(HardwareAwarePlanner)),
            peers: Mutex::new(HashMap::new()),
            gateway_inflight: Mutex::new(HashMap::new()),
            gateway_kv_snapshot: Mutex::new(None),
            route_selection_lock: Mutex::new(()),
            reputations: Mutex::new(HashMap::new()),
            quarantined: Mutex::new(HashSet::new()),
            allowed_peers: Arc::new(RwLock::new(None)),
            revoked_peers: Arc::new(RwLock::new(HashSet::new())),
            coordinator: Mutex::new(ClusterPlanCoordinator::default()),
        }
    }

    pub fn set_coordinator_model_spec(&self, spec: ClusterModelSpec) {
        lock(&self.coordinator).set_model_spec(spec);
    }

    pub fn set_coordinator_objective(&self, objective: allocation::AllocationObjective) {
        lock(&self.coordinator).set_objective(objective);
    }

    pub fn sync_coordinator_host_ip(&self, peer_id: &str, host_ip: String) {
        if host_ip.is_empty() {
            return;
        }
        lock(&self.coordinator).upsert_peer_telemetry(
            peer_id,
            host_ip,
            protocol::AllocationRequest::Auto,
            None,
            None,
        );
    }

    pub fn configure_coordinator(
        &self,
        expected_peers: Option<usize>,
        plan_debounce_ms: u64,
        rebalance_on_join: bool,
        allow_layer_overlap: bool,
    ) {
        lock(&self.coordinator).configure(
            expected_peers,
            plan_debounce_ms,
            rebalance_on_join,
            allow_layer_overlap,
        );
    }

    pub fn set_coordinator_wire_quant(&self, wire_quant: Option<protocol::WireQuantMode>) {
        lock(&self.coordinator).set_wire_quant(wire_quant);
    }

    /// Cap how many layers the coordinator may assign to a single stage.
    pub fn set_coordinator_max_slice_layers(&self, max_slice_layers: u16) {
        lock(&self.coordinator).set_max_slice_layers(max_slice_layers);
    }

    /// Publish the coordinator's expected per-shard BLAKE3 roots to joining peers
    /// (`ClusterModelSpec::expected_shard_roots`, echoed in every
    /// `ClusterAssignmentResponse`). An empty set leaves P2P shard transfers unpinned.
    pub fn set_coordinator_shard_pins(&self, pins: Vec<protocol::ShardRootPin>) {
        lock(&self.coordinator).set_shard_pins(pins);
    }

    pub fn handle_cluster_assignment(
        &self,
        req: GetClusterAssignmentRequest,
        host_ip: String,
    ) -> ClusterAssignmentResponse {
        lock(&self.coordinator).handle_assignment_request(req, host_ip, Instant::now())
    }

    pub fn coordinator_snapshot(&self) -> CoordinatorStatusSnapshot {
        lock(&self.coordinator).snapshot()
    }

    /// Record latest gateway-observed `(stored_bytes, fp16_equiv_bytes)` from forward responses.
    pub fn record_gateway_kv_snapshot(&self, stored: u64, fp16_equiv: u64) {
        if fp16_equiv > 0 || stored > 0 {
            *lock(&self.gateway_kv_snapshot) = Some((stored, fp16_equiv));
        }
    }

    /// Return the latest gateway-observed `(stored_bytes, fp16_equiv_bytes)` snapshot, if any.
    pub fn gateway_kv_snapshot(&self) -> Option<(u64, u64)> {
        *lock(&self.gateway_kv_snapshot)
    }

    /// Increment gateway-tracked forward passes for `peer_id`.
    pub fn record_stage_forward(&self, peer_id: &str, steps: u64) {
        if steps == 0 {
            return;
        }
        if let Some(entry) = lock(&self.peers).get_mut(peer_id) {
            entry.gateway_forward_steps = entry.gateway_forward_steps.saturating_add(steps);
        }
    }

    /// Forward passes executed by `peer_id` (max of worker heartbeat and gateway tracking).
    pub fn forward_steps(&self, peer_id: &str) -> u64 {
        lock(&self.peers).get(peer_id).map_or(0, |e| {
            e.load.forward_steps_total.max(e.gateway_forward_steps)
        })
    }

    /// Return the current health state (`HEALTHY`, `DEGRADED`, or `QUARANTINED`) for `peer_id`.
    pub fn peer_health_state(&self, peer_id: &str) -> PeerHealthState {
        if self.is_quarantined(peer_id) {
            return PeerHealthState::Quarantined;
        }
        match lock(&self.peers).get(peer_id) {
            Some(entry) if !entry.is_healthy() => PeerHealthState::Degraded,
            _ => PeerHealthState::Healthy,
        }
    }

    /// Sorted list of quarantined peer IDs.
    pub fn quarantined_peers(&self) -> Vec<PeerId> {
        let mut out: Vec<PeerId> = lock(&self.quarantined).iter().cloned().collect();
        out.sort();
        out
    }

    /// Ordered pipeline stage health snapshot across confirmed layer-hosting peers.
    pub fn stage_health_snapshot(&self, total_layers: u16) -> Vec<StageHealth> {
        let peers = lock(&self.peers);
        let inflight = lock(&self.gateway_inflight);
        let reps = lock(&self.reputations);
        let quarantined = lock(&self.quarantined);

        let mut layer_entries: Vec<&Entry> = peers
            .values()
            .filter(|e| {
                !e.provisional
                    && e.capability.layer_range.start < e.capability.layer_range.end
                    && (total_layers == 0 || e.capability.layer_range.start < total_layers)
            })
            .collect();
        layer_entries.sort_by(|a, b| {
            (
                a.capability.layer_range.start,
                a.capability.layer_range.end,
                &a.capability.peer_id,
            )
                .cmp(&(
                    b.capability.layer_range.start,
                    b.capability.layer_range.end,
                    &b.capability.peer_id,
                ))
        });

        layer_entries
            .into_iter()
            .enumerate()
            .map(|(stage_index, e)| {
                let peer_id = e.capability.peer_id.clone();
                let status = if quarantined.contains(&peer_id) {
                    PeerHealthState::Quarantined
                } else if !e.is_healthy() {
                    PeerHealthState::Degraded
                } else {
                    PeerHealthState::Healthy
                };
                let gw_q = inflight.get(&peer_id).copied().unwrap_or(0);
                let forwarded_tokens = reps.get(&peer_id).map_or(0, |r| r.forwarded_tokens);
                StageHealth {
                    stage_index,
                    peer_id,
                    listen_addr: e.capability.listen_addr.clone(),
                    layer_range: e.capability.layer_range,
                    status,
                    rtt_ms: e.rtt_ms,
                    forward_steps: e.load.forward_steps_total.max(e.gateway_forward_steps),
                    verified_tokens: e.verified_tokens,
                    forwarded_tokens,
                    active_sessions: e.load.active_sessions,
                    queue_depth: e.load.queue_depth.max(gw_q),
                }
            })
            .collect()
    }

    /// Increment gateway-tracked in-flight request depth for `peer_ids`.
    pub fn acquire_inflight(&self, peer_ids: &[PeerId]) {
        let mut inflight = lock(&self.gateway_inflight);
        for id in peer_ids {
            let count = inflight.entry(id.clone()).or_insert(0);
            *count = count.saturating_add(1);
        }
    }

    /// Decrement gateway-tracked in-flight request depth for `peer_ids`.
    pub fn release_inflight(&self, peer_ids: &[PeerId]) {
        let mut inflight = lock(&self.gateway_inflight);
        for id in peer_ids {
            if let Some(count) = inflight.get_mut(id) {
                if *count <= 1 {
                    inflight.remove(id);
                } else {
                    *count -= 1;
                }
            }
        }
    }

    /// Effective queue depth combining heartbeat telemetry with immediate gateway in-flight tracking.
    pub fn effective_queue_depth(&self, peer_id: &str) -> u32 {
        let hb_depth = lock(&self.peers)
            .get(peer_id)
            .map_or(0, |e| e.load.queue_depth);
        let gw_depth = lock(&self.gateway_inflight)
            .get(peer_id)
            .copied()
            .unwrap_or(0);
        hb_depth.max(gw_depth)
    }

    /// Synchronize atomic route selection and [`Self::acquire_inflight`] across concurrent callers.
    pub fn route_selection_guard(&self) -> MutexGuard<'_, ()> {
        lock(&self.route_selection_lock)
    }

    /// Replace the active allowlist. `None` disables allowlist filtering.
    pub fn set_allowed_peers(&self, allowed: Option<HashSet<PeerId>>) {
        if let Ok(mut slot) = self.allowed_peers.write() {
            *slot = allowed;
        }
    }

    /// Current allowlist snapshot. `None` means unrestricted.
    pub fn allowed_peers(&self) -> Option<HashSet<PeerId>> {
        self.allowed_peers.read().ok().and_then(|v| v.clone())
    }

    /// Shared handle to the live peer allowlist for TLS certificate verification.
    pub fn allowed_peers_handle(&self) -> Arc<RwLock<Option<HashSet<PeerId>>>> {
        self.allowed_peers.clone()
    }

    /// Shared handle to the live peer revocation denylist for TLS certificate verification.
    pub fn revoked_peers_handle(&self) -> Arc<RwLock<HashSet<PeerId>>> {
        self.revoked_peers.clone()
    }

    /// Replace the active revoked-peer denylist.
    pub fn set_revoked_peers(&self, revoked: HashSet<PeerId>) {
        if let Ok(mut slot) = self.revoked_peers.write() {
            *slot = revoked;
        }
    }

    /// Permanently add `peer_id` to the live revocation denylist and remove it from active routing.
    /// Returns `true` if `peer_id` was newly added.
    pub fn revoke_peer(&self, peer_id: &str) -> bool {
        let newly_revoked = match self.revoked_peers.write() {
            Ok(mut slot) => slot.insert(peer_id.to_string()),
            Err(_) => false,
        };
        lock(&self.peers).remove(peer_id);
        newly_revoked
    }

    /// Snapshot of all revoked peer IDs.
    pub fn revoked_peers(&self) -> HashSet<PeerId> {
        self.revoked_peers
            .read()
            .map(|slot| slot.clone())
            .unwrap_or_default()
    }

    /// Returns `true` if `peer_id` has been explicitly revoked (fails closed on lock poison).
    pub fn is_revoked_peer(&self, peer_id: &str) -> bool {
        match self.revoked_peers.read() {
            Ok(revoked) => revoked.contains(peer_id),
            Err(_) => true,
        }
    }

    pub fn is_allowed_peer(&self, peer_id: &str) -> bool {
        if self.is_revoked_peer(peer_id) {
            return false;
        }
        match self.allowed_peers.read() {
            Ok(allowed) => allowed.as_ref().is_none_or(|set| set.contains(peer_id)),
            Err(_) => false,
        }
    }

    pub fn plan(&self) -> LayerPlan {
        *self.plan.read().unwrap_or_else(PoisonError::into_inner)
    }

    /// Current hardware-aware layer placement policy.
    pub fn hardware_policy(&self) -> HardwarePlanPolicy {
        *self
            .hardware_policy
            .read()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Update the hardware-aware layer placement policy.
    pub fn set_hardware_policy(&self, policy: HardwarePlanPolicy) {
        *self
            .hardware_policy
            .write()
            .unwrap_or_else(PoisonError::into_inner) = policy;
    }

    /// Replace the active [`LayerPlacementPlanner`] implementation (e.g. with a
    /// [`HaldaPlacementPlanner`]-backed adapter from `node-daemon`).
    pub fn set_placement_planner(&self, planner: Arc<dyn LayerPlacementPlanner + Send + Sync>) {
        *self
            .placement_planner
            .write()
            .unwrap_or_else(PoisonError::into_inner) = planner;
    }

    /// Adopt `peer_total` when `plan.total_layers == 0`; return `Err` if a positive
    /// `plan.total_layers` is already locked and conflicts with `peer_total`.
    pub fn adopt_or_verify_total_layers(&self, peer_total: u16) -> Result<u16, String> {
        if peer_total == 0 {
            return Err("total_layers must be positive when advertised".into());
        }
        let mut plan = self.plan.write().unwrap_or_else(PoisonError::into_inner);
        if plan.total_layers == 0 {
            plan.total_layers = peer_total;
            return Ok(peer_total);
        }
        if plan.total_layers != peer_total {
            return Err(format!(
                "peer advertises total_layers {}, expected {}",
                peer_total, plan.total_layers
            ));
        }
        Ok(plan.total_layers)
    }

    /// Compute contiguous uncovered layer spans across `0..total_layers` from confirmed + provisional tensor-slice peers.
    pub fn uncovered_layer_ranges(&self, total_layers: u16) -> Vec<LayerRange> {
        let peers = lock(&self.peers);
        Self::uncovered_layer_ranges_from(total_layers, peers.values())
    }

    fn uncovered_layer_ranges_from<'a>(
        total_layers: u16,
        entries: impl Iterator<Item = &'a Entry>,
    ) -> Vec<LayerRange> {
        if total_layers == 0 {
            return Vec::new();
        }
        let mut covered = vec![false; total_layers as usize];
        for entry in entries {
            if entry.capability.execution_mode != ExecutionMode::TensorSlice {
                continue;
            }
            let range = entry.capability.layer_range;
            if !range.is_valid() || range.start >= total_layers {
                continue;
            }
            let end = range.end.min(total_layers) as usize;
            for slot in covered.iter_mut().take(end).skip(range.start as usize) {
                *slot = true;
            }
        }
        let mut uncovered = Vec::new();
        let mut idx = 0usize;
        while idx < covered.len() {
            if covered[idx] {
                idx += 1;
                continue;
            }
            let start = idx;
            while idx < covered.len() && !covered[idx] {
                idx += 1;
            }
            if let Ok(r) = LayerRange::new(start as u16, idx as u16) {
                uncovered.push(r);
            }
        }
        uncovered
    }

    /// Recommend a contiguous tensor slice for a new contributor.
    ///
    /// The selected range is the longest run (capped by budget and
    /// `max_slice_layers`) whose layers have the lowest replication count.
    /// Uncovered gaps (`replication == 0`) are always preferred over covered
    /// layers.
    pub fn recommend_layer_slice(
        &self,
        total_layers: u16,
        layer_mb: u32,
        available_budget_mb: u32,
    ) -> Option<LayerRange> {
        let plan = self.plan();
        let peers = lock(&self.peers);
        recommend_from_capabilities(
            total_layers,
            layer_mb,
            plan.max_slice_layers,
            available_budget_mb,
            peers.values().map(|e| &e.capability),
        )
    }

    /// Reserve the highest-priority uncovered slice for `peer_id`.
    /// Repeating the call returns the existing reservation.
    ///
    /// `WholeModelToken` claimants are served the full model range and consume
    /// no tensor-slice reservation: they can never be part of a tensor chain.
    pub fn claim_layers(
        &self,
        peer_id: &str,
        pledged_mb: u32,
        mode: ExecutionMode,
    ) -> ClaimLayersResponse {
        self.claim_layers_with_rebalance(peer_id, pledged_mb, mode, false)
    }

    /// Reserve the highest-priority uncovered slice for `peer_id`, optionally splitting
    /// an overloaded donor worker when `0..total_layers` is already 100% covered.
    pub fn claim_layers_with_rebalance(
        &self,
        peer_id: &str,
        pledged_mb: u32,
        mode: ExecutionMode,
        allow_rebalance_split: bool,
    ) -> ClaimLayersResponse {
        self.claim_layers_with_hardware_policy(
            peer_id,
            pledged_mb,
            0,
            mode,
            allow_rebalance_split,
            None,
        )
    }

    /// Reserve the highest-priority contiguous slice for `peer_id` using separate
    /// RAM/VRAM budgets, host-IP affinity, and [`SpilloverPolicy`] tiering.
    pub fn claim_layers_with_hardware_policy(
        &self,
        peer_id: &str,
        pledged_ram_mb: u32,
        pledged_vram_mb: u32,
        mode: ExecutionMode,
        allow_rebalance_split: bool,
        claimant_host_ip: Option<IpAddr>,
    ) -> ClaimLayersResponse {
        let plan = self.plan();
        if !self.is_allowed_peer(peer_id) {
            return ClaimLayersResponse {
                range: None,
                total_layers: plan.total_layers,
                reason: "peer is not in the allowlist".into(),
                remaining_uncovered: Vec::new(),
                layer_mem_mb: plan.layer_mem_mb,
                split_donor_peer: None,
                split_donor_retained: None,
            };
        }
        if self.is_quarantined(peer_id) {
            return ClaimLayersResponse {
                range: None,
                total_layers: plan.total_layers,
                reason: "peer is quarantined after a failed audit".into(),
                remaining_uncovered: Vec::new(),
                layer_mem_mb: plan.layer_mem_mb,
                split_donor_peer: None,
                split_donor_retained: None,
            };
        }

        let mut peers = lock(&self.peers);
        let mut total_layers = plan.total_layers;
        if total_layers == 0 {
            for entry in peers.values() {
                if let Some(total) = entry.capability.total_layers.filter(|v| *v > 0) {
                    total_layers = total;
                    break;
                }
            }
        }
        if mode == ExecutionMode::WholeModelToken {
            let remaining_uncovered =
                Self::uncovered_layer_ranges_from(total_layers, peers.values());
            return if total_layers > 0 {
                ClaimLayersResponse {
                    range: LayerRange::new(0, total_layers).ok(),
                    total_layers,
                    reason: "whole-model token worker; no tensor slice reserved".into(),
                    remaining_uncovered,
                    layer_mem_mb: plan.layer_mem_mb,
                    split_donor_peer: None,
                    split_donor_retained: None,
                }
            } else {
                ClaimLayersResponse {
                    range: None,
                    total_layers: 0,
                    reason: "model total_layers is not known yet".into(),
                    remaining_uncovered: Vec::new(),
                    layer_mem_mb: plan.layer_mem_mb,
                    split_donor_peer: None,
                    split_donor_retained: None,
                }
            };
        }
        if let Some(existing) = peers.get(peer_id) {
            if existing.capability.layer_range.is_valid()
                && existing.capability.execution_mode == ExecutionMode::TensorSlice
            {
                let remaining_uncovered =
                    Self::uncovered_layer_ranges_from(total_layers, peers.values());
                return ClaimLayersResponse {
                    range: Some(existing.capability.layer_range),
                    total_layers,
                    reason: "existing reservation".into(),
                    remaining_uncovered,
                    layer_mem_mb: plan.layer_mem_mb,
                    split_donor_peer: None,
                    split_donor_retained: None,
                };
            }
        }

        let insert_provisional = |peers: &mut HashMap<PeerId, Entry>, range: LayerRange| {
            let listen_addr = claimant_host_ip
                .map(|ip| format!("{ip}:0"))
                .unwrap_or_default();
            peers.insert(
                peer_id.to_string(),
                Entry {
                    capability: PeerCapability {
                        peer_id: peer_id.to_string(),
                        available_ram_mb: pledged_ram_mb,
                        available_vram_mb: pledged_vram_mb,
                        compute_score: 0.0,
                        rtt_bucket_ms: 0,
                        layer_range: range,
                        quantization_capable: true,
                        uptime_pct: 100.0,
                        execution_mode: ExecutionMode::TensorSlice,
                        listen_addr,
                        vocab_fingerprint: plan.vocab_fingerprint,
                        answers_subqueries: false,
                        token_input: false,
                        total_layers: (total_layers > 0).then_some(total_layers),
                        advertised_models: Vec::new(),
                        specialization: protocol::ComputeSpecialization::default(),
                        advertised_adapters: Vec::new(),
                        activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
                        build_sha: None,
                        compiled_backends: Vec::new(),
                    },
                    role: NodeRole::ComputeWorker,
                    load: LoadMetrics::default(),
                    rtt_ms: None,
                    knowledge: None,
                    last_seen: Instant::now(),
                    provisional: true,
                    unhealthy_until: None,
                    verified_tokens: 0,
                    gateway_forward_steps: 0,
                    kv_prefix_bloom: Vec::new(),
                    kv_block_tokens: 0,
                },
            );
        };

        let hw_policy = self.hardware_policy();
        let uncovered_now = Self::uncovered_layer_ranges_from(total_layers, peers.values());
        if allow_rebalance_split && total_layers > 0 && uncovered_now.is_empty() {
            let inflight = lock(&self.gateway_inflight);
            let healthy_infos: Vec<PeerInfo> = peers
                .values()
                .filter(|e| !e.provisional && e.is_healthy())
                .map(|e| {
                    let mut load = e.load.clone();
                    let gw = inflight.get(&e.capability.peer_id).copied().unwrap_or(0);
                    load.queue_depth = load.queue_depth.max(gw);
                    PeerInfo {
                        capability: e.capability.clone(),
                        role: e.role,
                        load,
                        rtt_ms: e.rtt_ms,
                        knowledge: e.knowledge.clone(),
                        provisional: e.provisional,
                        kv_prefix_bloom: e.kv_prefix_bloom.clone(),
                        kv_block_tokens: e.kv_block_tokens,
                    }
                })
                .collect();
            drop(inflight);
            if let Some(split) = plan_overload_slice_split_with_policy(
                total_layers,
                plan.layer_mem_mb,
                pledged_ram_mb,
                pledged_vram_mb,
                hw_policy.spillover_policy,
                &healthy_infos,
            ) {
                insert_provisional(&mut peers, split.delegated_range);
                return ClaimLayersResponse {
                    range: Some(split.delegated_range),
                    total_layers,
                    reason: format!("live slice split from {}", split.donor_peer_id),
                    remaining_uncovered: Vec::new(),
                    layer_mem_mb: plan.layer_mem_mb,
                    split_donor_peer: Some(split.donor_peer_id),
                    split_donor_retained: Some(split.retained_range),
                };
            }
        }

        let existing_peers: Vec<PeerCapability> =
            peers.values().map(|e| e.capability.clone()).collect();
        let planner = self
            .placement_planner
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let decision = planner.plan_slice(&PlacementRequest {
            total_layers,
            layer_mem_mb: plan.layer_mem_mb,
            max_slice_layers: plan.max_slice_layers,
            max_slice_explicit: hw_policy.max_slice_explicit,
            pledged_ram_mb,
            pledged_vram_mb,
            kv_headroom_mb: 0,
            claimant_host_ip,
            spillover_policy: hw_policy.spillover_policy,
            force_stages: hw_policy.force_stages,
            existing_peers: &existing_peers,
        });

        match decision.range {
            Some(range) => {
                insert_provisional(&mut peers, range);
                let remaining_uncovered =
                    Self::uncovered_layer_ranges_from(total_layers, peers.values());
                ClaimLayersResponse {
                    range: Some(range),
                    total_layers,
                    reason: decision.reason,
                    remaining_uncovered,
                    layer_mem_mb: plan.layer_mem_mb,
                    split_donor_peer: None,
                    split_donor_retained: None,
                }
            }
            None => {
                let remaining_uncovered =
                    Self::uncovered_layer_ranges_from(total_layers, peers.values());
                ClaimLayersResponse {
                    range: None,
                    total_layers,
                    reason: decision.reason,
                    remaining_uncovered,
                    layer_mem_mb: plan.layer_mem_mb,
                    split_donor_peer: None,
                    split_donor_retained: None,
                }
            }
        }
    }

    /// Confirm a registration. `peer_id` is the authenticated transport
    /// identity; a record claiming a different identity is refused.
    pub fn register(&self, peer_id: &str, reg: PeerRegister) -> Result<(), String> {
        if !self.is_allowed_peer(peer_id) {
            return Err("peer is not in the allowlist".into());
        }
        if self.is_quarantined(peer_id) {
            return Err("peer is quarantined after a failed audit".into());
        }
        if reg.capability.peer_id != peer_id {
            return Err(format!(
                "capability peer_id {} does not match authenticated peer {}",
                reg.capability.peer_id, peer_id
            ));
        }
        let range = reg.capability.layer_range;
        if range.start > range.end {
            return Err(format!(
                "invalid layer range {}..{}",
                range.start, range.end
            ));
        }
        let plan = self.plan();
        if plan.total_layers != 0 && range.end > plan.total_layers {
            return Err(format!(
                "layer range {}..{} exceeds model size {}",
                range.start, range.end, plan.total_layers
            ));
        }
        if reg.capability.execution_mode == ExecutionMode::WholeModelToken {
            if range.start != 0 {
                return Err(format!(
                    "whole-model token workers must start at layer 0, got {}..{}",
                    range.start, range.end
                ));
            }
            if plan.total_layers != 0 && range.end != plan.total_layers {
                return Err(format!(
                    "whole-model token workers must serve 0..{}, got {}..{}",
                    plan.total_layers, range.start, range.end
                ));
            }
            if plan.total_layers == 0
                && reg
                    .capability
                    .total_layers
                    .is_some_and(|total| total != range.end)
            {
                return Err(format!(
                    "whole-model token worker advertises total_layers {:?} but serves 0..{}",
                    reg.capability.total_layers, range.end
                ));
            }
            if range.end == 0 {
                return Err("whole-model token workers must advertise a non-empty range".into());
            }
        }

        let text_only = range.start == range.end && reg.capability.vocab_fingerprint == 0;
        if !text_only && range.start < range.end {
            let Some(peer_total) = reg.capability.total_layers else {
                return Err("layer-hosting peers must advertise total_layers".into());
            };
            if peer_total == 0 {
                return Err("total_layers must be positive when advertised".into());
            }
            if range.end > peer_total {
                return Err(format!(
                    "layer range {}..{} exceeds peer-advertised total_layers {}",
                    range.start, range.end, peer_total
                ));
            }
            self.adopt_or_verify_total_layers(peer_total)?;
        }

        // Token ids are only meaningful under one vocabulary, so a layer host
        // with a different tokenizer would silently corrupt every generation.
        // Nodes hosting no layers and reporting no fingerprint (text-only
        // runtimes such as Ollama) never touch token ids and are exempt.
        if !text_only && reg.capability.vocab_fingerprint != plan.vocab_fingerprint {
            return Err(format!(
                "tokenizer vocabulary mismatch: peer {:#018x}, swarm {:#018x}",
                reg.capability.vocab_fingerprint, plan.vocab_fingerprint
            ));
        }

        let (allow_layer_overlap, coord_assignments) = {
            let coord = lock(&self.coordinator);
            let allow = coord.options.allow_layer_overlap;
            let assignments = if !allow
                && reg.capability.execution_mode == ExecutionMode::TensorSlice
                && range.start < range.end
            {
                coord.latest_assignments().map(|a| a.to_vec())
            } else {
                None
            };
            (allow, assignments)
        };
        if !allow_layer_overlap
            && reg.capability.execution_mode == ExecutionMode::TensorSlice
            && range.start < range.end
        {
            let mut peers = lock(&self.peers);
            let mut stale_updates: Vec<(String, LayerRange)> = Vec::new();
            for (existing_id, entry) in peers.iter() {
                if existing_id == peer_id
                    || entry.provisional
                    || !entry.is_healthy()
                    || entry.capability.execution_mode != ExecutionMode::TensorSlice
                {
                    continue;
                }
                let er = entry.capability.layer_range;
                if er.start < er.end && er.start < range.end && range.start < er.end {
                    let planned = coord_assignments
                        .as_deref()
                        .and_then(|list| list.iter().find(|a| &a.peer_id == existing_id));
                    match planned {
                        Some(assign) if assign.mode == protocol::AssignmentMode::Standby => {
                            stale_updates
                                .push((existing_id.clone(), LayerRange { start: 0, end: 0 }));
                            continue;
                        }
                        Some(assign) if assign.mode == protocol::AssignmentMode::Auto => {
                            if let Some(new_er) = assign.range {
                                if !(new_er.start < range.end && range.start < new_er.end) {
                                    stale_updates.push((existing_id.clone(), new_er));
                                    continue;
                                }
                            } else {
                                stale_updates
                                    .push((existing_id.clone(), LayerRange { start: 0, end: 0 }));
                                continue;
                            }
                        }
                        _ => {}
                    }
                    return Err(format!(
                        "layer range [{}..{}) overlaps active peer {} [{}..{}) while allow_layer_overlap=false",
                        range.start, range.end, existing_id, er.start, er.end
                    ));
                }
            }
            for (stale_id, new_er) in stale_updates {
                if let Some(entry) = peers.get_mut(&stale_id) {
                    entry.capability.layer_range = new_er;
                    if new_er.start == new_er.end {
                        entry.capability.token_input = false;
                        entry.capability.total_layers = None;
                    } else if new_er.start > 0 {
                        entry.capability.token_input = false;
                    }
                }
            }
        }

        let host_ip = host_ip_from_listen_addr(&reg.capability.listen_addr);
        let reg_allocation_request = reg.allocation_request;
        let reg_hardware = reg.hardware.clone();
        let reg_link_rtt_ms = reg.link_rtt_ms;

        let (verified_tokens, gateway_forward_steps) = lock(&self.peers)
            .get(peer_id)
            .map(|entry| (entry.verified_tokens, entry.gateway_forward_steps))
            .unwrap_or((0, 0));
        let (kv_prefix_bloom, kv_block_tokens) =
            sanitize_kv_bloom(reg.kv_prefix_bloom, reg.kv_block_tokens);
        lock(&self.peers).insert(
            peer_id.to_string(),
            Entry {
                capability: reg.capability,
                role: reg.role,
                load: reg.load,
                rtt_ms: None,
                knowledge: reg.knowledge,
                last_seen: Instant::now(),
                provisional: false,
                unhealthy_until: None,
                verified_tokens,
                gateway_forward_steps,
                kv_prefix_bloom,
                kv_block_tokens,
            },
        );
        lock(&self.coordinator).upsert_peer_telemetry(
            peer_id,
            host_ip,
            reg_allocation_request,
            reg_hardware,
            reg_link_rtt_ms,
        );
        Ok(())
    }

    /// Keep `peer_id` out of routing for [`UNHEALTHY_COOLDOWN`]. Used when an
    /// RPC to it failed; a fresh registration or heartbeat clears the mark.
    pub fn mark_unhealthy(&self, peer_id: &str) {
        if let Some(entry) = lock(&self.peers).get_mut(peer_id) {
            entry.unhealthy_until = Some(Instant::now() + UNHEALTHY_COOLDOWN);
        }
    }

    /// Permanently ban `peer_id` (it returned results that failed an audit)
    /// and drop it from the registry.
    pub fn quarantine(&self, peer_id: &str) {
        lock(&self.quarantined).insert(peer_id.to_string());
        lock(&self.peers).remove(peer_id);
        lock(&self.reputations)
            .entry(peer_id.to_string())
            .or_default()
            .faulted = true;
    }

    pub fn is_quarantined(&self, peer_id: &str) -> bool {
        lock(&self.quarantined).contains(peer_id)
    }

    /// Return the current reputation ledger snapshot for `peer_id`.
    pub fn reputation_of(&self, peer_id: &str) -> PeerReputation {
        let mut rep = lock(&self.reputations)
            .get(peer_id)
            .copied()
            .unwrap_or_default();
        if self.is_quarantined(peer_id) {
            rep.faulted = true;
        }
        rep
    }

    /// Update `peer_id`'s local registry entry to Standby (`[0, 0)`) so
    /// incoming gossip slices never collide with a stale pre-demotion self-slice.
    pub fn set_local_standby(&self, peer_id: &str) {
        let mut peers = lock(&self.peers);
        if let Some(entry) = peers.get_mut(peer_id) {
            entry.capability.layer_range = LayerRange { start: 0, end: 0 };
            entry.capability.token_input = false;
            entry.capability.total_layers = None;
        }
    }

    /// Record a clean shadow audit pass for `peer_id`.
    pub fn record_clean_audit(&self, peer_id: &str) {
        let mut reps = lock(&self.reputations);
        let rep = reps.entry(peer_id.to_string()).or_default();
        rep.clean_audits = rep.clean_audits.saturating_add(1);
    }

    /// Record an audit fault for `peer_id`, immediately reverting audit rate to `1.0`
    /// and quarantining the peer from future routing.
    pub fn record_audit_fault(&self, peer_id: &str) {
        self.quarantine(peer_id);
    }

    /// Credit forwarded activation tokens for `peer_id`.
    pub fn credit_forwarded_tokens(&self, peer_id: &str, tokens: u32) {
        if tokens == 0 {
            return;
        }
        let mut reps = lock(&self.reputations);
        let rep = reps.entry(peer_id.to_string()).or_default();
        rep.forwarded_tokens = rep.forwarded_tokens.saturating_add(u64::from(tokens));
    }

    /// Credit federated RAG chunks served by `peer_id`.
    pub fn credit_rag_chunks_served(&self, peer_id: &str, chunks: u32) {
        if chunks == 0 {
            return;
        }
        let mut reps = lock(&self.reputations);
        let rep = reps.entry(peer_id.to_string()).or_default();
        rep.rag_chunks_served = rep.rag_chunks_served.saturating_add(u64::from(chunks));
    }

    /// Return `true` when `peer_id` is an authenticated, non-quarantined contributor
    /// hosting model layers, knowledge chunks, sub-query compute, or verified tokens.
    pub fn is_verified_contributor(&self, peer_id: &str) -> bool {
        if self.is_quarantined(peer_id) || !self.is_allowed_peer(peer_id) {
            return false;
        }
        let hosts_layers_or_knowledge = lock(&self.peers)
            .get(peer_id)
            .filter(|entry| !entry.provisional)
            .is_some_and(|entry| {
                entry.capability.layer_range.start < entry.capability.layer_range.end
                    || entry.knowledge.as_ref().is_some_and(|k| k.num_chunks > 0)
                    || entry.capability.answers_subqueries
            });
        if !self.contains(peer_id) {
            return false;
        }
        self.reputation_of(peer_id)
            .is_contributor(hosts_layers_or_knowledge)
    }

    /// Refresh liveness and load. Fails for unknown peers so they re-register.
    /// Address, execution mode and RTT are kept from the registered record.
    pub fn heartbeat(&self, peer_id: &str, hb: PeerHeartbeat) -> Result<(), String> {
        if !self.is_allowed_peer(peer_id) {
            return Err("peer is not in the allowlist".into());
        }
        let mut peers = lock(&self.peers);
        match peers.get_mut(peer_id) {
            Some(entry) if !entry.provisional => {
                let keep = (
                    entry.capability.rtt_bucket_ms,
                    entry.capability.listen_addr.clone(),
                    entry.capability.execution_mode,
                    entry.capability.layer_range,
                    entry.rtt_ms,
                );
                entry.capability = hb.capability;
                entry.capability.peer_id = peer_id.to_string();
                // RTT is measured locally; never trust the peer's own figure.
                // Address, mode and range only change through registration.
                (
                    entry.capability.rtt_bucket_ms,
                    entry.capability.listen_addr,
                    entry.capability.execution_mode,
                    entry.capability.layer_range,
                    entry.rtt_ms,
                ) = keep;
                entry.load = hb.load;
                let (bloom, block_tokens) =
                    sanitize_kv_bloom(hb.kv_prefix_bloom, hb.kv_block_tokens);
                entry.kv_prefix_bloom = bloom;
                entry.kv_block_tokens = block_tokens;
                entry.last_seen = Instant::now();
                entry.unhealthy_until = None;
                Ok(())
            }
            _ => Err("unknown peer, register first".into()),
        }
    }

    /// Mark a registered peer as seen just now (e.g. after a successful ping).
    pub fn touch(&self, peer_id: &str) {
        if let Some(entry) = lock(&self.peers).get_mut(peer_id) {
            entry.last_seen = Instant::now();
        }
    }

    /// Record a peer's knowledge advertisement. Only registered peers may publish.
    pub fn set_knowledge(&self, peer_id: &str, ad: PublishCentroids) -> Result<(), String> {
        if !self.is_allowed_peer(peer_id) {
            return Err("peer is not in the allowlist".into());
        }
        let mut peers = lock(&self.peers);
        match peers.get_mut(peer_id) {
            Some(entry) if !entry.provisional => {
                entry.knowledge = Some(ad);
                entry.last_seen = Instant::now();
                Ok(())
            }
            _ => Err("unknown peer, register first".into()),
        }
    }

    /// Record a locally measured RTT as a bucketed millisecond value (min 1).
    pub fn update_rtt(&self, peer_id: &str, rtt: Duration) {
        self.update_rtt_with_jitter(peer_id, rtt, rtt);
    }

    /// Record EWMA RTT for telemetry alongside jitter-penalized effective RTT for routing.
    pub fn update_rtt_with_jitter(
        &self,
        peer_id: &str,
        ewma_rtt: Duration,
        effective_rtt: Duration,
    ) {
        if let Some(entry) = lock(&self.peers).get_mut(peer_id) {
            let ms = ewma_rtt.as_secs_f64() * 1000.0;
            let eff_ms = effective_rtt.as_secs_f64() * 1000.0;
            entry.rtt_ms = Some(ms);
            entry.capability.rtt_bucket_ms =
                (eff_ms.ceil() as u64).clamp(1, u16::MAX as u64) as u16;
        }
    }

    /// Locally measured RTT EWMA in milliseconds, if available.
    pub fn rtt_ms(&self, peer_id: &str) -> Option<f64> {
        lock(&self.peers).get(peer_id).and_then(|e| e.rtt_ms)
    }

    /// The confirmed capability record for `peer_id`, healthy or not.
    pub fn capability_of(&self, peer_id: &str) -> Option<PeerCapability> {
        lock(&self.peers)
            .get(peer_id)
            .filter(|e| !e.provisional)
            .map(|e| e.capability.clone())
    }

    pub fn contains(&self, peer_id: &str) -> bool {
        lock(&self.peers)
            .get(peer_id)
            .is_some_and(|e| !e.provisional)
    }

    pub fn remove(&self, peer_id: &str) -> bool {
        lock(&self.peers).remove(peer_id).is_some()
    }

    /// Add signed verified-token credits for a registered peer.
    pub fn credit_verified_tokens(
        &self,
        peer_id: &str,
        verified_tokens: u32,
    ) -> Result<(), String> {
        let mut peers = lock(&self.peers);
        match peers.get_mut(peer_id) {
            Some(entry) if !entry.provisional => {
                entry.verified_tokens = entry
                    .verified_tokens
                    .saturating_add(u64::from(verified_tokens));
                drop(peers);
                let mut reps = lock(&self.reputations);
                let rep = reps.entry(peer_id.to_string()).or_default();
                rep.verified_tokens = rep
                    .verified_tokens
                    .saturating_add(u64::from(verified_tokens));
                Ok(())
            }
            _ => Err("unknown peer, register first".into()),
        }
    }

    /// Credits recorded for this peer.
    pub fn verified_tokens(&self, peer_id: &str) -> Option<u64> {
        lock(&self.peers)
            .get(peer_id)
            .filter(|entry| !entry.provisional)
            .map(|entry| entry.verified_tokens)
    }

    /// Drop peers (provisional or not) not heard from within `max_age`.
    pub fn evict_stale(&self, max_age: Duration) -> Vec<PeerId> {
        let mut peers = lock(&self.peers);
        let stale: Vec<PeerId> = peers
            .iter()
            .filter(|(_, e)| e.last_seen.elapsed() > max_age)
            .map(|(id, _)| id.clone())
            .collect();
        for id in &stale {
            peers.remove(id);
        }
        drop(peers);
        if !stale.is_empty() {
            let mut coord = lock(&self.coordinator);
            for id in &stale {
                coord.on_peer_removed(id);
            }
        }
        stale
    }

    /// Confirmed peers only; reservations are excluded.
    pub fn registered(&self) -> Vec<PeerCapability> {
        let mut out: Vec<(PeerCapability, u32)> = lock(&self.peers)
            .values()
            .filter(|e| !e.provisional && e.is_healthy())
            .map(|e| (e.capability.clone(), e.load.active_sessions))
            .collect();
        out.sort_by(|a, b| {
            (
                a.0.layer_range.start,
                a.0.layer_range.end,
                a.0.rtt_bucket_ms,
                a.1,
                &a.0.peer_id,
            )
                .cmp(&(
                    b.0.layer_range.start,
                    b.0.layer_range.end,
                    b.0.rtt_bucket_ms,
                    b.1,
                    &b.0.peer_id,
                ))
        });
        out.into_iter().map(|(c, _)| c).collect()
    }

    /// Confirmed peers as gossip records.
    pub fn records(&self) -> Vec<PeerRecord> {
        let mut out: Vec<PeerRecord> = lock(&self.peers)
            .values()
            .filter(|e| !e.provisional && e.is_healthy())
            .map(|e| PeerRecord {
                capability: e.capability.clone(),
                role: e.role,
                knowledge: e.knowledge.clone(),
            })
            .collect();
        out.sort_by(|a, b| a.capability.peer_id.cmp(&b.capability.peer_id));
        out
    }

    pub fn infos(&self) -> Vec<PeerInfo> {
        lock(&self.peers)
            .values()
            .map(|e| PeerInfo {
                capability: e.capability.clone(),
                role: e.role,
                load: e.load.clone(),
                rtt_ms: e.rtt_ms,
                knowledge: e.knowledge.clone(),
                provisional: e.provisional,
                kv_prefix_bloom: e.kv_prefix_bloom.clone(),
                kv_block_tokens: e.kv_block_tokens,
            })
            .collect()
    }

    /// Snapshot of all confirmed, healthy peers including RTT and `KVCompass` Bloom filters.
    pub fn healthy_infos(&self) -> Vec<PeerInfo> {
        lock(&self.peers)
            .values()
            .filter(|e| !e.provisional && e.is_healthy())
            .map(|e| PeerInfo {
                capability: e.capability.clone(),
                role: e.role,
                load: e.load.clone(),
                rtt_ms: e.rtt_ms,
                knowledge: e.knowledge.clone(),
                provisional: e.provisional,
                kv_prefix_bloom: e.kv_prefix_bloom.clone(),
                kv_block_tokens: e.kv_block_tokens,
            })
            .collect()
    }

    /// RTT-aware route over healthy registered peers.
    pub fn resolve_pipeline_route(&self, total_layers: u16) -> Result<Vec<PeerCapability>, String> {
        self.router()
            .select_pipeline(total_layers)
            .map_err(|e| e.to_string())
    }

    /// Confirmed peers whose range overlaps `[start, end)`.
    pub fn find_by_layer(&self, start: u16, end: u16) -> Vec<PeerCapability> {
        self.registered()
            .into_iter()
            .filter(|c| {
                let r: LayerRange = c.layer_range;
                r.is_valid() && r.start < end && start < r.end
            })
            .collect()
    }

    /// Peers advertising knowledge for `embedder_id`, with their ads.
    pub fn knowledge_peers(&self, embedder_id: &str) -> Vec<(PeerId, PublishCentroids)> {
        let mut out: Vec<(PeerId, PublishCentroids)> = lock(&self.peers)
            .iter()
            .filter(|(_, e)| !e.provisional && e.is_healthy())
            .filter_map(|(id, e)| {
                e.knowledge
                    .clone()
                    .filter(|k| k.embedder_id == embedder_id && k.num_chunks > 0)
                    .map(|k| (id.clone(), k))
            })
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    /// Healthy peers that advertise sub-query answering, least loaded first
    /// (then lowest RTT, then peer id).
    pub fn subquery_peers(&self) -> Vec<PeerCapability> {
        let mut out: Vec<(u32, PeerCapability)> = lock(&self.peers)
            .values()
            .filter(|e| !e.provisional && e.is_healthy() && e.capability.answers_subqueries)
            .map(|e| (e.load.active_sessions, e.capability.clone()))
            .collect();
        out.sort_by(|a, b| {
            (a.0, a.1.rtt_bucket_ms, &a.1.peer_id).cmp(&(b.0, b.1.rtt_bucket_ms, &b.1.peer_id))
        });
        out.into_iter().map(|(_, c)| c).collect()
    }

    /// Router over confirmed peers.
    pub fn router(&self) -> PipelineRouter {
        PipelineRouter::new(self.registered())
    }

    /// Number of complete healthy pipeline replicas currently available (`0` if uncovered).
    pub fn healthy_pipeline_replicas(&self, total_layers: u16) -> usize {
        let peers: Vec<PeerCapability> = lock(&self.peers)
            .values()
            .filter(|e| !e.provisional && e.is_healthy())
            .map(|e| e.capability.clone())
            .collect();
        if peers.is_empty() {
            return 0;
        }
        if total_layers == 0 {
            return usize::from(peers.iter().any(|p| p.layer_range.is_valid()));
        }
        let whole_count = peers
            .iter()
            .filter(|p| {
                p.execution_mode == ExecutionMode::WholeModelToken
                    && p.layer_range.start == 0
                    && p.layer_range.end >= total_layers
            })
            .count();
        let mut layer_replicas = vec![0usize; total_layers as usize];
        for p in &peers {
            if p.execution_mode != ExecutionMode::TensorSlice || !p.layer_range.is_valid() {
                continue;
            }
            let start = p.layer_range.start.min(total_layers) as usize;
            let end = p.layer_range.end.min(total_layers) as usize;
            for slot in layer_replicas.iter_mut().take(end).skip(start) {
                *slot += 1;
            }
        }
        let slice_replicas = layer_replicas.into_iter().min().unwrap_or(0);
        whole_count + slice_replicas
    }

    /// Load-balanced whole-model verifier: fewest active sessions, then
    /// lowest RTT, then peer id. `None` if no whole-model peer is registered.
    pub fn select_whole_model_peer(&self) -> Option<PeerCapability> {
        let total = self.plan().total_layers;
        lock(&self.peers)
            .values()
            .filter(|e| !e.provisional && e.is_healthy())
            .filter(|e| {
                if e.capability.execution_mode != ExecutionMode::WholeModelToken
                    || e.capability.layer_range.start != 0
                {
                    return false;
                }
                if total == 0 {
                    let advertised = e
                        .capability
                        .total_layers
                        .unwrap_or(e.capability.layer_range.end);
                    advertised > 0 && e.capability.layer_range.end == advertised
                } else {
                    e.capability.layer_range.end == total
                }
            })
            .min_by(|a, b| {
                (
                    a.load.active_sessions,
                    a.capability.rtt_bucket_ms,
                    &a.capability.peer_id,
                )
                    .cmp(&(
                        b.load.active_sessions,
                        b.capability.rtt_bucket_ms,
                        &b.capability.peer_id,
                    ))
            })
            .map(|e| e.capability.clone())
    }
}
