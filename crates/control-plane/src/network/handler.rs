//! Control-plane RPC dispatcher handling registration, heartbeats, pings,
//! layer claims, and knowledge adverts while delegating compute/RAG RPCs.

use super::rejection_log::{RejectionReason, RejectionStage};
use super::{normalize_listen_addr, ControlPlaneNetwork, MAX_BUCKET_KEYS, MAX_RECORDS_PER_REPLY};
use crate::registry::PeerRegistry;
use crate::transport::RequestHandler;
use async_trait::async_trait;
use protocol::{
    ClaimLayersRequest, Message, PeerDirectorySync, PeerId, PeerRecord, Ping, Pong, RegisterAck,
    RpcErrorCode,
};
use std::sync::{Arc, OnceLock, Weak};
use std::time::Duration;

/// Handles control messages, delegating the rest to the data-plane handler.
pub(super) struct ControlHandler {
    pub(super) registry: Arc<PeerRegistry>,
    pub(super) data: Arc<dyn RequestHandler>,
    /// Whether cluster admission control is required for this network instance.
    pub(super) admission_required: bool,
    /// Set once the network exists; gives access to the transport and local record.
    pub(super) net: OnceLock<Weak<ControlPlaneNetwork>>,
}

impl ControlHandler {
    fn network(&self) -> Option<Arc<ControlPlaneNetwork>> {
        self.net.get().and_then(Weak::upgrade)
    }

    fn directory_for(&self, peer: &str) -> Vec<PeerRecord> {
        let mut records = self.registry.records();
        records.retain(|r| r.capability.peer_id != peer);
        records.truncate(MAX_RECORDS_PER_REPLY);
        records
    }

    fn disconnect_soon(net: &Arc<ControlPlaneNetwork>, from: &str) {
        let net = net.clone();
        let peer = from.to_string();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(25)).await;
            net.transport.disconnect(&peer);
        });
    }

    pub(super) fn reject_if_unadmitted(&self, from: &str) -> Option<Message> {
        let Some(net) = self.network() else {
            if self.admission_required {
                tracing::warn!(
                    target: "harmony::security_audit",
                    event = "peer_admission_denied",
                    peer_or_ip = %super::short(from),
                    reason = "admission_state_unavailable",
                    "rejected peer RPC — cluster admission state unavailable during startup or shutdown"
                );
                return Some(Message::error(
                    RpcErrorCode::Rejected,
                    "Join rejected: cluster admission state unavailable during startup or shutdown.",
                ));
            }
            return None;
        };
        if (self.admission_required || net.has_admission_control()) && !net.is_peer_admitted(from) {
            net.rejection_limiter.emit_rejection_warn(
                Some(from),
                net.transport.remote_addr(from),
                RejectionStage::RpcAdmission,
                RejectionReason::AdmissionProofInvalid,
            );
            Self::disconnect_soon(&net, from);
            return Some(Message::error(
                RpcErrorCode::Rejected,
                "Join rejected: cluster key mismatch or missing admission handshake. Copy the Join URI or HARMONY_CLUSTER_SECRET from your seed node.",
            ));
        }
        None
    }
}

#[async_trait]
impl RequestHandler for ControlHandler {
    async fn handle(&self, from: &PeerId, request: Message) -> Message {
        match request {
            Message::Ping(Ping { nonce }) => {
                self.registry.touch(from);
                Message::Pong(Pong { nonce })
            }
            Message::ClaimLayersRequest(ClaimLayersRequest {
                pledged_ram_mb,
                pledged_vram_mb,
                execution_mode,
                allow_rebalance_split,
            }) => {
                if let Some(net) = self.network() {
                    if !net.registry.is_allowed_peer(from) {
                        let reason = if net.is_peer_revoked(from) {
                            RejectionReason::PeerRevoked
                        } else {
                            RejectionReason::PeerNotInAllowlist
                        };
                        net.revoke_peer_admission(from);
                        Self::disconnect_soon(&net, from);
                        net.rejection_limiter.emit_rejection_warn(
                            Some(from),
                            net.transport.remote_addr(from),
                            RejectionStage::RpcAllowlist,
                            reason,
                        );
                        return Message::error(
                            RpcErrorCode::Rejected,
                            "peer is not in the allowlist",
                        );
                    }
                }
                if let Some(err) = self.reject_if_unadmitted(from) {
                    return err;
                }
                let observed_ip = self
                    .network()
                    .and_then(|n| n.transport.remote_addr(from))
                    .map(|addr| addr.ip());
                Message::ClaimLayersResponse(self.registry.claim_layers_with_hardware_policy(
                    from,
                    pledged_ram_mb,
                    pledged_vram_mb,
                    execution_mode,
                    allow_rebalance_split,
                    observed_ip,
                ))
            }
            Message::GetClusterAssignmentRequest(mut req) => {
                if let Some(net) = self.network() {
                    if !net.registry.is_allowed_peer(from) {
                        let reason = if net.is_peer_revoked(from) {
                            RejectionReason::PeerRevoked
                        } else {
                            RejectionReason::PeerNotInAllowlist
                        };
                        net.revoke_peer_admission(from);
                        Self::disconnect_soon(&net, from);
                        net.rejection_limiter.emit_rejection_warn(
                            Some(from),
                            net.transport.remote_addr(from),
                            RejectionStage::RpcAllowlist,
                            reason,
                        );
                        return Message::error(
                            RpcErrorCode::Rejected,
                            "peer is not in the allowlist",
                        );
                    }
                }
                if let Some(err) = self.reject_if_unadmitted(from) {
                    return err;
                }
                req.peer_id = from.clone();
                let host_ip = self
                    .network()
                    .and_then(|n| n.transport.remote_addr(from))
                    .map(|addr| addr.ip().to_string())
                    .unwrap_or_else(|| "unknown".to_string());
                Message::ClusterAssignmentResponse(
                    self.registry.handle_cluster_assignment(req, host_ip),
                )
            }
            Message::PeerRegister(mut reg) => {
                if reg.kv_prefix_bloom.len() > 64 {
                    return Message::error(
                        RpcErrorCode::BadRequest,
                        "kv_prefix_bloom exceeds 64 u64 words",
                    );
                }
                let net = self.network();
                let request_nonce = reg.admission.as_ref().map_or(0, |a| a.nonce);
                let mut invite_exp_sec = None;
                if let Some(net) = net.as_ref() {
                    if !net.registry.is_allowed_peer(from) {
                        let reason = if net.is_peer_revoked(from) {
                            RejectionReason::PeerRevoked
                        } else {
                            RejectionReason::PeerNotInAllowlist
                        };
                        net.revoke_peer_admission(from);
                        Self::disconnect_soon(net, from);
                        net.rejection_limiter.emit_rejection_warn(
                            Some(from),
                            net.transport.remote_addr(from),
                            RejectionStage::RpcAllowlist,
                            reason,
                        );
                        return Message::error(
                            RpcErrorCode::Rejected,
                            "peer is not in the allowlist",
                        );
                    }
                    match net.verify_registration_admission(from, &reg) {
                        Ok(exp) => invite_exp_sec = exp,
                        Err(reason) => {
                            net.revoke_peer_admission(from);
                            Self::disconnect_soon(net, from);
                            net.rejection_limiter.emit_rejection_warn(
                                Some(from),
                                net.transport.remote_addr(from),
                                RejectionStage::RpcAdmission,
                                RejectionReason::AdmissionProofInvalid,
                            );
                            return Message::error(RpcErrorCode::Rejected, reason);
                        }
                    }
                } else if self.admission_required {
                    tracing::warn!(
                        target: "harmony::security_audit",
                        event = "peer_admission_denied",
                        peer_or_ip = %super::short(from),
                        reason = "admission_state_unavailable",
                        "rejected peer registration — cluster admission state unavailable during startup or shutdown"
                    );
                    return Message::error(
                        RpcErrorCode::Rejected,
                        "Join rejected: cluster admission state unavailable during startup or shutdown.",
                    );
                }
                let observed = net.as_ref().and_then(|n| n.transport.remote_addr(from));
                // The wire-quant policy binds activation transfer between
                // *layer-hosting* stages. A gateway/client advertises an empty layer
                // range and negotiates its hop dtype per request (with automatic
                // fp16 fallback), so enforcing the cluster policy on it would reject
                // valid front-ends that deliberately differ from the stage hops.
                let joiner_hosts_layers = reg.capability.execution_mode
                    == protocol::ExecutionMode::WholeModelToken
                    || reg.capability.layer_range.start < reg.capability.layer_range.end;
                let cluster_wire_quant = net.as_ref().and_then(|n| n.cfg.wire_quant);
                if joiner_hosts_layers {
                    if let (Some(expected), Some(actual)) = (cluster_wire_quant, reg.wire_quant) {
                        if expected != actual {
                            return Message::error(
                                RpcErrorCode::Rejected,
                                format!(
                                    "wire_quant policy mismatch: cluster uses '{}', but joining peer requested '{}'. Restart with `--wire-quant {}`.",
                                    expected.canonical_wire_label(),
                                    actual.canonical_wire_label(),
                                    expected.canonical_wire_label(),
                                ),
                            );
                        }
                    }
                }
                reg.capability.listen_addr =
                    normalize_listen_addr(&reg.capability.listen_addr, observed);
                match self.registry.register(from, reg) {
                    Ok(()) => {
                        if let Some(addr) = observed {
                            self.registry
                                .sync_coordinator_host_ip(from, addr.ip().to_string());
                        }
                        let ack_reason = if let Some(net) = &net {
                            net.mark_peer_admitted(from);
                            let reason = net.admission_ack_reason(
                                net.local_peer_id(),
                                from,
                                request_nonce,
                                invite_exp_sec,
                            );
                            // Measure RTT right away so routing never sees a stale 0 ms.
                            let (net, peer) = (net.clone(), from.clone());
                            tokio::spawn(async move {
                                let _ = net.ping_peer(&peer).await;
                            });
                            reason
                        } else {
                            String::new()
                        };
                        Message::RegisterAck(RegisterAck {
                            accepted: true,
                            reason: ack_reason,
                            self_record: net.as_ref().and_then(|n| n.local_record()),
                            peers: self.directory_for(from),
                            wire_quant: cluster_wire_quant,
                        })
                    }
                    Err(reason) => Message::error(RpcErrorCode::Rejected, reason),
                }
            }
            Message::PeerHeartbeat(hb) => {
                if let Some(err) = self.reject_if_unadmitted(from) {
                    return err;
                }
                if hb.kv_prefix_bloom.len() > 64 {
                    return Message::error(
                        RpcErrorCode::BadRequest,
                        "kv_prefix_bloom exceeds 64 u64 words",
                    );
                }
                match self.registry.heartbeat(from, hb) {
                    Ok(()) => Message::PeerDirectorySync(PeerDirectorySync {
                        peers: self.directory_for(from),
                    }),
                    Err(reason) => Message::error(RpcErrorCode::Rejected, reason),
                }
            }
            Message::PeerDirectorySync(sync) => {
                if let Some(err) = self.reject_if_unadmitted(from) {
                    return err;
                }
                self.registry.touch(from);
                if let Some(net) = self.network() {
                    net.discover(sync.peers);
                }
                Message::PeerDirectorySync(PeerDirectorySync {
                    peers: self.directory_for(from),
                })
            }
            Message::PublishCentroids(ad) => {
                if let Some(err) = self.reject_if_unadmitted(from) {
                    return err;
                }
                if ad.bucket_keys.len() > MAX_BUCKET_KEYS
                    || ad.centroid_sketches.len() > MAX_BUCKET_KEYS
                {
                    return Message::error(RpcErrorCode::BadRequest, "too many bucket keys");
                }
                if ad.token_bloom_filter.len() > 64 {
                    return Message::error(
                        RpcErrorCode::BadRequest,
                        "token bloom filter exceeds 64 u64 words",
                    );
                }
                match self.registry.set_knowledge(from, ad) {
                    Ok(()) => Message::Ack(protocol::Ack),
                    Err(reason) => Message::error(RpcErrorCode::Rejected, reason),
                }
            }
            Message::ShardManifestRequest(req) => {
                if let Some(err) = self.reject_if_unadmitted(from) {
                    return err;
                }
                if let Some(net) = self.network() {
                    if net
                        .shard_catalog()
                        .has_shard(&req.model_id, &req.shard_name)
                    {
                        let catalog = net.shard_catalog().clone();
                        return tokio::task::spawn_blocking(move || {
                            Message::ShardManifestResponse(catalog.handle_manifest_request(&req))
                        })
                        .await
                        .unwrap_or_else(|e| Message::error(RpcErrorCode::Internal, e.to_string()));
                    }
                }
                let fallback = Message::ShardManifestResponse(protocol::ShardManifestResponse {
                    available: false,
                    total_bytes: 0,
                    chunk_size: super::P2P_SHARD_CHUNK_BYTES,
                    root_blake3: [0u8; 32],
                    chunk_blake3_hashes: Vec::new(),
                });
                match self
                    .data
                    .handle(from, Message::ShardManifestRequest(req))
                    .await
                {
                    Message::Error(e) if e.code == RpcErrorCode::Unsupported => fallback,
                    other => other,
                }
            }
            Message::ShardChunkRequest(req) => {
                if let Some(err) = self.reject_if_unadmitted(from) {
                    return err;
                }
                if let Some(net) = self.network() {
                    if net
                        .shard_catalog()
                        .has_shard(&req.model_id, &req.shard_name)
                    {
                        let catalog = net.shard_catalog().clone();
                        return tokio::task::spawn_blocking(move || {
                            match catalog.handle_chunk_request(&req) {
                                Ok(resp) => Message::ShardChunkResponse(resp),
                                Err(msg) => Message::error(RpcErrorCode::BadRequest, msg),
                            }
                        })
                        .await
                        .unwrap_or_else(|e| Message::error(RpcErrorCode::Internal, e.to_string()));
                    }
                }
                self.data
                    .handle(from, Message::ShardChunkRequest(req))
                    .await
            }
            Message::ForwardRequest(_)
            | Message::VerifyBatchRequest(_)
            | Message::EvictCacheRequest(_)
            | Message::DiscoDraftRequest(_)
            | Message::DiscoCommitRequest(_)
            | Message::RagQueryRequest(_)
            | Message::SubQueryRequest(_)
            | Message::CancelSessionRequest(_)
            | Message::ExportKvSnapshotRequest(_)
            | Message::ImportKvSnapshotRequest(_)
            | Message::AdapterManifestRequest(_)
            | Message::AdapterChunkRequest(_)
            | Message::RagIngestRequest(_)
            | Message::RagDocListRequest(_)
            | Message::RagDocDeleteRequest(_)
            | Message::SplitSliceRequest(_) => {
                if let Some(err) = self.reject_if_unadmitted(from) {
                    return err;
                }
                self.data.handle(from, request).await
            }
            other => Message::error(
                RpcErrorCode::BadRequest,
                format!("{:?} is not a request", other.message_type()),
            ),
        }
    }
}
