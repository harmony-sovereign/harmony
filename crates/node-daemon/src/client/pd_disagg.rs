//! Asymmetric Prefill / Decode (P/D) disaggregation execution and
//! `TurboQuant` [`KvSessionSnapshot`] handoff from `PrefillHeavy` stages to
//! `DecodeHeavy` stages.

use super::{call_stage, short, SwarmClient};
use anyhow::{bail, Context, Result};
use latency_engine::{plan_pd_disaggregation, PdCandidatePeer};
use protocol::{
    EvictCacheRequest, ExecutionMode, ExportKvSnapshotRequest, ImportKvSnapshotRequest,
    KvSessionSnapshot, Message, PeerCapability, SessionId,
};
use std::collections::{HashMap, HashSet};
use tracing::{debug, warn};

/// Resolved peer routes for disaggregated or unified execution.
pub(super) struct ResolvedPdPlan {
    pub(super) prefill_route: Vec<PeerCapability>,
    pub(super) decode_route: Vec<PeerCapability>,
    pub(super) disaggregated: bool,
}

impl SwarmClient {
    /// Resolve asymmetric Prefill / Decode routes when the swarm contains healthy
    /// specialized stages and `prompt_tokens >= prefill_disagg_threshold`.
    pub(super) fn plan_disagg_for_swarm(
        &self,
        total_layers: u16,
        prompt_tokens: usize,
    ) -> Option<ResolvedPdPlan> {
        let candidates: Vec<PdCandidatePeer> = self
            .net
            .registry()
            .healthy_infos()
            .into_iter()
            .filter(|info| info.capability.execution_mode == ExecutionMode::TensorSlice)
            .map(|info| {
                let rtt = info
                    .rtt_ms
                    .unwrap_or_else(|| f64::from(info.capability.rtt_bucket_ms.max(1)));
                PdCandidatePeer {
                    peer_id: info.capability.peer_id,
                    layer_range: info.capability.layer_range,
                    specialization: info.capability.specialization,
                    compute_score: info.capability.compute_score,
                    ewma_rtt_ms: rtt,
                    active_sessions: info.load.active_sessions,
                }
            })
            .collect();

        let plan = plan_pd_disaggregation(
            &candidates,
            total_layers,
            prompt_tokens,
            self.cfg.prefill_disagg_threshold,
        )?;

        let prefill_route: Vec<PeerCapability> = plan
            .prefill_peer_ids
            .iter()
            .filter_map(|id| self.net.registry().capability_of(id))
            .collect();
        let decode_route: Vec<PeerCapability> = plan
            .decode_peer_ids
            .iter()
            .filter_map(|id| self.net.registry().capability_of(id))
            .collect();

        if prefill_route.len() != plan.prefill_peer_ids.len()
            || decode_route.len() != plan.decode_peer_ids.len()
        {
            return None;
        }
        Some(ResolvedPdPlan {
            prefill_route,
            decode_route,
            disaggregated: plan.disaggregated,
        })
    }

    /// Migrate a prefilled session's KV state from `prefill_route` onto
    /// `decode_route` using `TurboQuant` [`KvSessionSnapshot`] transfers, then
    /// evict the session from prefill-only peers.
    pub(super) async fn migrate_pd_kv_state(
        &self,
        prefill_route: &[PeerCapability],
        decode_route: &[PeerCapability],
        session: SessionId,
    ) -> Result<bool> {
        let same_boundaries = prefill_route.len() == decode_route.len()
            && prefill_route
                .iter()
                .zip(decode_route.iter())
                .all(|(p, d)| p.layer_range == d.layer_range);

        let decode_peers: HashSet<&str> = decode_route.iter().map(|p| p.peer_id.as_str()).collect();

        if same_boundaries {
            for (src, dst) in prefill_route.iter().zip(decode_route.iter()) {
                if src.peer_id == dst.peer_id {
                    continue;
                }
                let ok = self
                    .migrate_kv_session(&src.peer_id, &dst.peer_id, session)
                    .await?;
                if !ok {
                    return Ok(false);
                }
            }
        } else {
            let mut layer_kv = HashMap::new();
            let mut meta: Option<(u32, u16, u16)> = None;
            for src in prefill_route {
                let export_msg = Message::ExportKvSnapshotRequest(ExportKvSnapshotRequest {
                    session_id: session,
                });
                let reply = call_stage(&self.net, self.local.as_ref(), &src.peer_id, export_msg)
                    .await
                    .with_context(|| {
                        format!("export P/D KV snapshot from {}", short(&src.peer_id))
                    })?;
                let Message::ExportKvSnapshotResponse(resp) = reply else {
                    bail!(
                        "peer {} answered ExportKvSnapshotRequest with {:?}",
                        short(&src.peer_id),
                        reply.message_type()
                    );
                };
                let Some(snap) = resp.snapshot else {
                    return Ok(false);
                };
                meta.get_or_insert((snap.seq_len, snap.n_kv_heads, snap.head_dim));
                for (offset, kv) in snap.layers.into_iter().enumerate() {
                    layer_kv.insert(snap.layer_range.start + offset as u16, kv);
                }
            }
            let Some((seq_len, n_kv_heads, head_dim)) = meta else {
                return Ok(false);
            };
            for dst in decode_route {
                if prefill_route
                    .iter()
                    .any(|p| p.peer_id == dst.peer_id && p.layer_range == dst.layer_range)
                {
                    continue;
                }
                let mut layers = Vec::with_capacity(dst.layer_range.layer_count() as usize);
                for layer_idx in dst.layer_range.start..dst.layer_range.end {
                    let Some(kv) = layer_kv.get(&layer_idx) else {
                        warn!(
                            layer_idx,
                            "missing layer in exported P/D KV snapshot; falling back"
                        );
                        return Ok(false);
                    };
                    layers.push(kv.clone());
                }
                let import_msg = Message::ImportKvSnapshotRequest(ImportKvSnapshotRequest {
                    session_id: session,
                    snapshot: KvSessionSnapshot {
                        layer_range: dst.layer_range,
                        seq_len,
                        n_kv_heads,
                        head_dim,
                        layers,
                    },
                });
                let ack = call_stage(&self.net, self.local.as_ref(), &dst.peer_id, import_msg)
                    .await
                    .with_context(|| {
                        format!("import P/D KV snapshot onto {}", short(&dst.peer_id))
                    })?;
                if !matches!(ack, Message::Ack(_)) {
                    bail!(
                        "peer {} answered ImportKvSnapshotRequest with {:?}",
                        short(&dst.peer_id),
                        ack.message_type()
                    );
                }
            }
        }

        // Reclaim KV cache memory on PrefillHeavy peers not participating in decode.
        for src in prefill_route {
            if !decode_peers.contains(src.peer_id.as_str()) {
                let evict = Message::EvictCacheRequest(EvictCacheRequest {
                    session_id: session,
                    before_offset: 0,
                });
                let _ = call_stage(&self.net, self.local.as_ref(), &src.peer_id, evict).await;
                debug!(
                    peer = %short(&src.peer_id),
                    ?session,
                    "evicted prefill KV session after P/D handoff"
                );
            }
        }
        Ok(true)
    }
}
