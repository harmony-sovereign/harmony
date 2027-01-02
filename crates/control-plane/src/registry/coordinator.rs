//! Coordinator state machine for join debouncing, `gateway_boot_id` /
//! `plan_epoch` fencing, rebalance guarding, and worker-loss recovery.

use super::allocation::AllocationObjective;
use super::cluster_planner::{
    compute_cluster_plan, ClusterPlan, ClusterPlanOptions, PlannerPeerInput,
};
use protocol::{
    AllocationRequest, AssignmentMode, ClusterAssignmentResponse, ClusterModelSpec,
    GetClusterAssignmentRequest, LayerRange, PeerId, PeerLayerAssignment, PlannerState,
    SpilloverPolicy,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::{Duration, Instant};

/// Default join debounce window (5 seconds).
pub const DEFAULT_PLAN_DEBOUNCE_MS: u64 = 5000;

/// True when the cluster's published model identity and a joining peer's identity
/// describe the same model.
///
/// `--p2p-weights` workers fill their model directory from mesh peers, so they cannot
/// hash a complete shard inventory up front. They anchor on the model's architecture
/// plus shard-index digest (`local:p2p:<digest>`); a peer holding the complete local
/// weights publishes the same digest as the second segment of
/// `local:<name>:<digest>:<inventory>`. Every other shape still requires an exact
/// string match so a mismatched local model fails closed.
fn model_identity_matches(cluster: &str, peer: &str) -> bool {
    if cluster == peer {
        return true;
    }
    fn segments(identity: &str) -> Vec<&str> {
        identity.split(':').collect()
    }
    fn p2p_anchor<'a>(segs: &[&'a str]) -> Option<&'a str> {
        match segs {
            ["local", "p2p", anchor] => Some(*anchor),
            _ => None,
        }
    }
    fn local_anchor<'a>(segs: &[&'a str]) -> Option<&'a str> {
        match segs {
            ["local", _name, anchor, _inventory] => Some(*anchor),
            _ => None,
        }
    }
    let cluster_segs = segments(cluster);
    let peer_segs = segments(peer);
    match (p2p_anchor(&cluster_segs), p2p_anchor(&peer_segs)) {
        (Some(cluster_anchor), _) => local_anchor(&peer_segs) == Some(cluster_anchor),
        (_, Some(peer_anchor)) => local_anchor(&cluster_segs) == Some(peer_anchor),
        (None, None) => false,
    }
}

fn generate_boot_id() -> String {
    let mut bytes = [0u8; 16];
    let _ = getrandom::getrandom(&mut bytes);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(32);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Snapshot of coordinator planner state for `/v1/swarm/status` and `/readyz`.
#[derive(Debug, Clone, PartialEq)]
pub struct CoordinatorStatusSnapshot {
    pub gateway_boot_id: String,
    pub plan_epoch: u64,
    pub planner_state: PlannerState,
    pub objective: AllocationObjective,
    pub layer_overlaps: Vec<protocol::LayerOverlap>,
    pub overlapping_layer_count: u16,
    pub layer_gaps: Vec<LayerRange>,
    pub assignments: BTreeMap<PeerId, PeerLayerAssignment>,
    pub hardware: BTreeMap<PeerId, protocol::WorkerHardwareTelemetry>,
    pub rtt_ms: BTreeMap<PeerId, f32>,
}

/// Coordinator-side state machine managing cluster-wide layer assignments.
pub struct ClusterPlanCoordinator {
    pub gateway_boot_id: String,
    pub model_spec: ClusterModelSpec,
    pub options: ClusterPlanOptions,
    pub expected_peers: Option<usize>,
    pub plan_debounce_ms: u64,
    pub rebalance_on_join: bool,
    pub plan_epoch: u64,
    pub planner_state: PlannerState,
    /// Cluster wire quantization policy advertised in `ClusterAssignmentResponse`.
    /// Defaults to `None` until configured via `set_wire_quant` (node-daemon sets
    /// `Some(DEFAULT_WIRE_QUANT)` = `Fp16` by default for single-node/coordinator setups).
    pub wire_quant: Option<protocol::WireQuantMode>,
    peers: BTreeMap<PeerId, PlannerPeerInput>,
    last_plan: Option<ClusterPlan>,
    debounce_started_at: Option<Instant>,
    debounce_deadline: Option<Instant>,
    debounce_cap_deadline: Option<Instant>,
}

impl Default for ClusterPlanCoordinator {
    fn default() -> Self {
        Self::new(
            ClusterModelSpec::default(),
            ClusterPlanOptions::default(),
            None,
            DEFAULT_PLAN_DEBOUNCE_MS,
            false,
        )
    }
}

impl ClusterPlanCoordinator {
    pub fn new(
        model_spec: ClusterModelSpec,
        options: ClusterPlanOptions,
        expected_peers: Option<usize>,
        plan_debounce_ms: u64,
        rebalance_on_join: bool,
    ) -> Self {
        Self {
            gateway_boot_id: generate_boot_id(),
            model_spec,
            options,
            expected_peers,
            plan_debounce_ms,
            rebalance_on_join,
            plan_epoch: 0,
            planner_state: PlannerState::Debouncing,
            wire_quant: None,
            peers: BTreeMap::new(),
            last_plan: None,
            debounce_started_at: None,
            debounce_deadline: None,
            debounce_cap_deadline: None,
        }
    }

    pub fn set_model_spec(&mut self, spec: ClusterModelSpec) {
        self.model_spec = spec;
    }

    pub fn set_objective(&mut self, objective: AllocationObjective) {
        self.options.objective = objective;
    }

    pub fn set_wire_quant(&mut self, wire_quant: Option<protocol::WireQuantMode>) {
        self.wire_quant = wire_quant;
    }

    /// Cap how many layers a single stage may hold (`0` = uncapped).
    pub fn set_max_slice_layers(&mut self, max_slice_layers: u16) {
        self.options.max_slice_layers = max_slice_layers;
    }

    /// Publish the expected per-shard BLAKE3 roots every `ClusterAssignmentResponse`
    /// carries to joining peers (empty = unpinned P2P weight transfers).
    pub fn set_shard_pins(&mut self, pins: Vec<protocol::ShardRootPin>) {
        self.model_spec.expected_shard_roots = pins;
    }

    pub fn configure(
        &mut self,
        expected_peers: Option<usize>,
        plan_debounce_ms: u64,
        rebalance_on_join: bool,
        allow_layer_overlap: bool,
    ) {
        self.expected_peers = expected_peers;
        self.plan_debounce_ms = plan_debounce_ms;
        self.rebalance_on_join = rebalance_on_join;
        self.options.allow_layer_overlap = allow_layer_overlap;
    }

    /// Return the coordinator's latest planned assignments, if a plan has been finalized.
    pub fn latest_assignments(&self) -> Option<&[PeerLayerAssignment]> {
        self.last_plan.as_ref().map(|p| p.assignments.as_slice())
    }

    pub fn snapshot(&self) -> CoordinatorStatusSnapshot {
        let mut assignments = BTreeMap::new();
        if let Some(plan) = &self.last_plan {
            for a in &plan.assignments {
                assignments.insert(a.peer_id.clone(), a.clone());
            }
        }
        let hardware = self
            .peers
            .iter()
            .map(|(k, v)| (k.clone(), v.hardware.clone()))
            .collect();
        let rtt_ms = self
            .peers
            .iter()
            .map(|(k, v)| (k.clone(), v.link_rtt_ms))
            .collect();
        CoordinatorStatusSnapshot {
            gateway_boot_id: self.gateway_boot_id.clone(),
            plan_epoch: self.plan_epoch,
            planner_state: self.planner_state,
            objective: self
                .last_plan
                .as_ref()
                .map(|p| p.objective)
                .unwrap_or(self.options.objective),
            layer_overlaps: self
                .last_plan
                .as_ref()
                .map(|p| p.layer_overlaps.clone())
                .unwrap_or_default(),
            overlapping_layer_count: self
                .last_plan
                .as_ref()
                .map(|p| p.overlapping_layer_count)
                .unwrap_or(0),
            layer_gaps: self
                .last_plan
                .as_ref()
                .map(|p| p.layer_gaps.clone())
                .unwrap_or_default(),
            assignments,
            hardware,
            rtt_ms,
        }
    }

    /// Record/refresh hardware and RTT telemetry from `PeerRegister` or `PeerHeartbeat`.
    pub fn upsert_peer_telemetry(
        &mut self,
        peer_id: &str,
        host_ip: String,
        allocation_request: AllocationRequest,
        hardware: Option<protocol::WorkerHardwareTelemetry>,
        link_rtt_ms: Option<f32>,
    ) {
        if let Some(existing) = self.peers.get_mut(peer_id) {
            if !host_ip.is_empty() {
                existing.host_ip = host_ip;
            }
            if let Some(hw) = hardware {
                existing.hardware = hw;
            }
            if let Some(rtt) = link_rtt_ms {
                existing.link_rtt_ms = rtt;
            }
        } else if let Some(hw) = hardware {
            self.peers.insert(
                peer_id.to_string(),
                PlannerPeerInput {
                    peer_id: peer_id.to_string(),
                    host_ip,
                    allocation_request,
                    hardware: hw,
                    link_rtt_ms: link_rtt_ms.unwrap_or(1.0),
                },
            );
        }
    }

    /// Handle peer eviction/disconnect: mark degraded and recompute so standby workers can recover.
    pub fn on_peer_removed(&mut self, peer_id: &str) {
        let removed = self.peers.remove(peer_id);
        if removed.is_none() {
            return;
        }
        let had_active_layers = self.last_plan.as_ref().is_some_and(|plan| {
            plan.assignments
                .iter()
                .any(|a| a.peer_id == peer_id && a.range.is_some())
        });
        if had_active_layers {
            self.finalize_plan_now();
            if self.planner_state == PlannerState::Converged && !self.peers.is_empty() {
                // Re-converged onto standby peers.
            } else {
                self.planner_state = PlannerState::Degraded;
            }
        }
    }

    fn finalize_plan_now(&mut self) -> ClusterPlan {
        // A worker that already holds a slice from the previous plan cannot move it
        // mid-flight, so pin those spans as manual reservations unless live
        // rebalancing is enabled. Without this, a newly joined peer would reshuffle
        // every existing peer's range instead of filling the remaining gap.
        let manual_claims: Vec<(String, LayerRange)> = self
            .peers
            .iter()
            .filter_map(|(id, p)| match p.allocation_request {
                AllocationRequest::Manual { start, end } => {
                    Some((id.clone(), LayerRange { start, end }))
                }
                AllocationRequest::Auto => None,
            })
            .collect();
        let pinned: HashMap<String, LayerRange> = if self.rebalance_on_join {
            HashMap::new()
        } else {
            self.last_plan
                .as_ref()
                .map(|plan| {
                    plan.assignments
                        .iter()
                        .filter(|a| a.mode != AssignmentMode::Standby)
                        .filter_map(|a| {
                            let range = a.range?;
                            // An explicit `--layers` claim always wins over a pinned
                            // slice; only non-conflicting slices stay put.
                            let superseded = manual_claims.iter().any(|(id, m)| {
                                id != &a.peer_id && m.start < range.end && range.start < m.end
                            });
                            (self.peers.contains_key(&a.peer_id) && !superseded)
                                .then(|| (a.peer_id.clone(), range))
                        })
                        .collect()
                })
                .unwrap_or_default()
        };
        // A pinned span is fed to the planner as a `Manual` reservation (the planner
        // has no "keep my current slice" input), but it keeps its `Auto` provenance in
        // the emitted plan. Collapsing it into a user `Manual` claim would make
        // `registry::register` reject the very peer that is preempting it under
        // `allow_layer_overlap = false`: only `Auto`/`Standby` plan entries are
        // relieved, everything else hits the hard overlap guard.
        let mut pinned_auto: HashSet<String> = HashSet::new();
        let inputs: Vec<PlannerPeerInput> = self
            .peers
            .values()
            .cloned()
            .map(|mut peer| {
                if let Some(range) = pinned.get(&peer.peer_id) {
                    if peer.allocation_request == AllocationRequest::Auto {
                        pinned_auto.insert(peer.peer_id.clone());
                    }
                    peer.allocation_request = AllocationRequest::Manual {
                        start: range.start,
                        end: range.end,
                    };
                }
                peer
            })
            .collect();
        let mut plan = compute_cluster_plan(&self.model_spec, &inputs, &self.options);
        for assignment in plan.assignments.iter_mut() {
            if assignment.mode == AssignmentMode::Manual
                && pinned_auto.contains(&assignment.peer_id)
            {
                assignment.mode = AssignmentMode::Auto;
            }
        }
        self.plan_epoch = self.plan_epoch.saturating_add(1);
        self.planner_state = plan.planner_state;
        self.debounce_started_at = None;
        self.debounce_deadline = None;
        self.debounce_cap_deadline = None;
        log_cluster_plan_table(
            &self.gateway_boot_id,
            self.plan_epoch,
            &self.model_spec,
            &inputs,
            &plan,
        );
        self.last_plan = Some(plan.clone());
        plan
    }

    /// Process a worker's `GetClusterAssignmentRequest` with debounce, rebalance guard,
    /// and manual-first conflict checks.
    pub fn handle_assignment_request(
        &mut self,
        req: GetClusterAssignmentRequest,
        host_ip: String,
        now: Instant,
    ) -> ClusterAssignmentResponse {
        if self.model_spec.total_layers == 0 {
            if let Some(hint) = req.model_spec_hint.clone().filter(|s| s.total_layers > 0) {
                self.model_spec = hint;
            } else if let Some(total) = req.total_layers_hint.filter(|&n| n > 0) {
                self.model_spec = ClusterModelSpec {
                    total_layers: total,
                    tie_word_embeddings: false,
                    embed_bytes: 0,
                    head_bytes: 0,
                    per_layer_pinned_bytes: vec![256 * 1024 * 1024; usize::from(total)],
                    per_layer_expert_bytes: vec![0; usize::from(total)],
                    kv_bytes_per_token_per_layer_fp16: 0,
                    model_hash: req.model_hash.clone().unwrap_or_default(),
                    expected_shard_roots: Vec::new(),
                };
            }
        }
        let proto_objective = match self.options.objective {
            AllocationObjective::Latency => protocol::AllocationObjective::Latency,
            AllocationObjective::Throughput => protocol::AllocationObjective::Throughput,
            AllocationObjective::Capacity => protocol::AllocationObjective::Capacity,
        };
        if self.model_spec.total_layers == 0 {
            return ClusterAssignmentResponse {
                gateway_boot_id: self.gateway_boot_id.clone(),
                plan_epoch: self.plan_epoch,
                planner_state: self.planner_state,
                total_layers: 0,
                model_hash: self.model_spec.model_hash.clone(),
                assignment: None,
                reason: "coordinator model total_layers not yet known".into(),
                retry_after_ms: 500,
                layer_overlaps: Vec::new(),
                overlapping_layer_count: 0,
                objective: proto_objective,
                wire_quant: self.wire_quant,
                expected_shard_roots: self.model_spec.expected_shard_roots.clone(),
            };
        }

        if !self.model_spec.model_hash.is_empty() {
            if let Some(ref req_hash) = req.model_hash {
                if !req_hash.is_empty()
                    && !model_identity_matches(&self.model_spec.model_hash, req_hash)
                {
                    return ClusterAssignmentResponse {
                        gateway_boot_id: self.gateway_boot_id.clone(),
                        plan_epoch: self.plan_epoch,
                        planner_state: self.planner_state,
                        total_layers: self.model_spec.total_layers,
                        model_hash: self.model_spec.model_hash.clone(),
                        assignment: None,
                        reason: format!(
                            "model_hash mismatch: cluster serves '{}', but joining peer has '{}'. Ensure --hf-model / --hf-revision (or local weights) match the coordinator.",
                            self.model_spec.model_hash, req_hash
                        ),
                        retry_after_ms: 0,
                        layer_overlaps: Vec::new(),
                        overlapping_layer_count: 0,
                        objective: proto_objective,
                        wire_quant: self.wire_quant,
                        expected_shard_roots: self.model_spec.expected_shard_roots.clone(),
                    };
                }
            }
        }

        if let AllocationRequest::Manual { start, end } = req.allocation_request {
            if start >= end || end > self.model_spec.total_layers {
                return ClusterAssignmentResponse {
                    gateway_boot_id: self.gateway_boot_id.clone(),
                    plan_epoch: self.plan_epoch,
                    planner_state: self.planner_state,
                    total_layers: self.model_spec.total_layers,
                    model_hash: self.model_spec.model_hash.clone(),
                    assignment: None,
                    reason: format!(
                        "manual layer range [{start}, {end}) out of bounds for {}-layer model",
                        self.model_spec.total_layers
                    ),
                    retry_after_ms: 0,
                    layer_overlaps: Vec::new(),
                    overlapping_layer_count: 0,
                    objective: proto_objective,
                    wire_quant: self.wire_quant,
                    expected_shard_roots: self.model_spec.expected_shard_roots.clone(),
                };
            }
        }

        let is_new_peer = !self.peers.contains_key(&req.peer_id);
        let peer_id = req.peer_id.clone();

        if is_new_peer
            && self.planner_state == PlannerState::Converged
            && !self.rebalance_on_join
            && req.allocation_request == AllocationRequest::Auto
        {
            self.peers.insert(
                peer_id.clone(),
                PlannerPeerInput {
                    peer_id: peer_id.clone(),
                    host_ip,
                    allocation_request: req.allocation_request,
                    hardware: req.hardware,
                    link_rtt_ms: req.link_rtt_ms.unwrap_or(1.0),
                },
            );
            return ClusterAssignmentResponse {
                gateway_boot_id: self.gateway_boot_id.clone(),
                plan_epoch: self.plan_epoch,
                planner_state: self.planner_state,
                total_layers: self.model_spec.total_layers,
                model_hash: self.model_spec.model_hash.clone(),
                assignment: Some(PeerLayerAssignment {
                    peer_id,
                    mode: AssignmentMode::Standby,
                    range: None,
                    recommended_spillover: SpilloverPolicy::GpuPreferred,
                    recommended_ram_offload_mb: 0,
                    standby_reason: Some(
                        "cluster already converged (rebalance-on-join=false)".into(),
                    ),
                    standby_reason_code: Some(protocol::StandbyReason::ConvergedNoRebalance),
                }),
                reason: "converged (standby)".into(),
                retry_after_ms: 0,
                layer_overlaps: Vec::new(),
                overlapping_layer_count: 0,
                objective: proto_objective,
                wire_quant: self.wire_quant,
                expected_shard_roots: self.model_spec.expected_shard_roots.clone(),
            };
        }

        self.peers.insert(
            peer_id.clone(),
            PlannerPeerInput {
                peer_id: peer_id.clone(),
                host_ip,
                allocation_request: req.allocation_request,
                hardware: req.hardware,
                link_rtt_ms: req.link_rtt_ms.unwrap_or(1.0),
            },
        );
        let is_manual = matches!(req.allocation_request, AllocationRequest::Manual { .. });
        if !is_manual && !is_new_peer && self.planner_state == PlannerState::Converged {
            if let Some(plan) = self.last_plan.clone() {
                if plan.assignments.iter().any(|a| a.peer_id == peer_id)
                    || plan.rejected_peers.iter().any(|(id, _)| id == &peer_id)
                {
                    let assignment = plan
                        .assignments
                        .iter()
                        .find(|a| a.peer_id == peer_id)
                        .cloned();
                    let reason = plan
                        .rejected_peers
                        .iter()
                        .find(|(id, _)| id == &peer_id)
                        .map(|(_, r)| r.clone())
                        .unwrap_or_else(|| self.planner_state.as_str().to_string());
                    return ClusterAssignmentResponse {
                        gateway_boot_id: self.gateway_boot_id.clone(),
                        plan_epoch: self.plan_epoch,
                        planner_state: plan.planner_state,
                        total_layers: self.model_spec.total_layers,
                        model_hash: self.model_spec.model_hash.clone(),
                        assignment,
                        reason,
                        retry_after_ms: 0,
                        layer_overlaps: plan.layer_overlaps,
                        overlapping_layer_count: plan.overlapping_layer_count,
                        objective: proto_objective,
                        wire_quant: self.wire_quant,
                        expected_shard_roots: self.model_spec.expected_shard_roots.clone(),
                    };
                }
            }
        }

        let debounce = Duration::from_millis(self.plan_debounce_ms);
        if !is_manual && (is_new_peer || self.debounce_cap_deadline.is_none()) {
            let started = *self.debounce_started_at.get_or_insert(now);
            let cap = started + debounce.saturating_mul(3);
            self.debounce_cap_deadline = Some(cap);
            self.debounce_deadline = Some((now + debounce).min(cap));
        }

        let debounce_expired =
            self.expected_peers.is_none() && self.debounce_deadline.is_some_and(|d| now >= d);
        let should_finalize = is_manual
            || self.expected_peers.is_some_and(|n| self.peers.len() >= n)
            || self.plan_debounce_ms == 0
            || debounce_expired
            || self.debounce_cap_deadline.is_some_and(|c| now >= c);

        if !should_finalize {
            self.planner_state = PlannerState::Debouncing;
            let target_deadline = if self.expected_peers.is_some() {
                self.debounce_cap_deadline
            } else {
                self.debounce_deadline
            };
            let retry_ms = target_deadline
                .map(|d| d.saturating_duration_since(now).as_millis() as u64)
                .unwrap_or(250)
                .clamp(50, 500);
            let reason = match self.expected_peers {
                Some(n) => format!(
                    "debouncing peer joins ({}/{n} peer(s) registered)",
                    self.peers.len()
                ),
                None => format!(
                    "debouncing peer joins ({} peer(s) registered)",
                    self.peers.len()
                ),
            };
            return ClusterAssignmentResponse {
                gateway_boot_id: self.gateway_boot_id.clone(),
                plan_epoch: self.plan_epoch,
                planner_state: PlannerState::Debouncing,
                total_layers: self.model_spec.total_layers,
                model_hash: self.model_spec.model_hash.clone(),
                assignment: None,
                reason,
                retry_after_ms: retry_ms,
                layer_overlaps: Vec::new(),
                overlapping_layer_count: 0,
                objective: proto_objective,
                wire_quant: self.wire_quant,
                expected_shard_roots: self.model_spec.expected_shard_roots.clone(),
            };
        }

        let plan = if self.last_plan.is_some()
            && self.planner_state == PlannerState::Converged
            && !is_new_peer
            && !self.rebalance_on_join
            && !is_manual
        {
            self.last_plan
                .clone()
                .unwrap_or_else(|| self.finalize_plan_now())
        } else {
            self.finalize_plan_now()
        };

        let assignment = plan
            .assignments
            .iter()
            .find(|a| a.peer_id == peer_id)
            .cloned();
        let reason = plan
            .rejected_peers
            .iter()
            .find(|(id, _)| id == &peer_id)
            .map(|(_, r)| r.clone())
            .unwrap_or_else(|| self.planner_state.as_str().to_string());

        ClusterAssignmentResponse {
            gateway_boot_id: self.gateway_boot_id.clone(),
            plan_epoch: self.plan_epoch,
            planner_state: plan.planner_state,
            total_layers: self.model_spec.total_layers,
            model_hash: self.model_spec.model_hash.clone(),
            assignment,
            reason,
            retry_after_ms: 0,
            layer_overlaps: plan.layer_overlaps,
            overlapping_layer_count: plan.overlapping_layer_count,
            objective: proto_objective,
            wire_quant: self.wire_quant,
            expected_shard_roots: self.model_spec.expected_shard_roots.clone(),
        }
    }
}

fn log_cluster_plan_table(
    boot_id: &str,
    epoch: u64,
    model: &ClusterModelSpec,
    inputs: &[PlannerPeerInput],
    plan: &ClusterPlan,
) {
    let mut rows = Vec::new();
    for a in &plan.assignments {
        let input = inputs.iter().find(|i| i.peer_id == a.peer_id);
        let short_id = &a.peer_id[..a.peer_id.len().min(8)];
        let ip = input.map(|i| i.host_ip.as_str()).unwrap_or("unknown");
        let backend = input.map(|i| i.hardware.backend.as_str()).unwrap_or("?");
        let vram = input.map(|i| i.hardware.vram_usable_mb).unwrap_or(0);
        let ram = input.map(|i| i.hardware.ram_usable_mb).unwrap_or(0);
        let span = match a.range {
            Some(r) => format!("[{},{}) ({}..={})", r.start, r.end, r.start, r.end - 1),
            None => "-".to_string(),
        };
        let reason = a.standby_reason.as_deref().unwrap_or("-");
        rows.push(format!(
            "  {short_id:<8} | {ip:<15} | {backend:<4} | vram={vram:>5}MB ram={ram:>5}MB | {:<7} | {span:<18} | {} (offload={}MB) | {reason}",
            a.mode.as_str(),
            a.recommended_spillover.as_str(),
            a.recommended_ram_offload_mb,
        ));
    }
    tracing::info!(
        boot_id = %&boot_id[..boot_id.len().min(8)],
        plan_epoch = epoch,
        objective = %plan.objective.as_str(),
        planner_state = %plan.planner_state.as_str(),
        total_layers = model.total_layers,
        overlaps = plan.layer_overlaps.len(),
        overlapping_layers = plan.overlapping_layer_count,
        gaps = plan.layer_gaps.len(),
        "Cluster Plan Table:\n{}",
        rows.join("\n")
    );
}

#[cfg(test)]
#[path = "coordinator_tests.rs"]
mod tests;
