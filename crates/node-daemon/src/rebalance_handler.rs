//! Live slice splitting: P2P `.safetensors` shard staging on joining workers
//! and atomic `TurboQuant` KV snapshot migration + slice narrowing on donor workers.

use crate::handler::NodeHandler;
use crate::hf_fetch::needed_shards_for_range;
use anyhow::{anyhow, bail, Context, Result};
use control_plane::{dialable_addr, ControlPlaneNetwork};
use protocol::{
    ImportKvSnapshotRequest, LayerRange, Message, PeerId, SplitSliceRequest, SplitSliceResponse,
};
use std::collections::HashSet;
use std::path::Path;
use std::sync::PoisonError;
use std::time::{Duration, Instant};
use tracing::{info, warn};

/// How long a donor keeps a live-split reservation open before it re-widens.
///
/// The joining peer narrows the donor by sending `SplitSliceRequest` *before* it
/// publishes its own registration, so the delegated span is briefly advertised by
/// nobody. Without a bound, a joiner that dies in that window leaves `[mid..end)`
/// unowned forever.
pub(crate) const SPLIT_HANDOFF_TTL: Duration = Duration::from_secs(30);

fn short(peer: &str) -> &str {
    &peer[..peer.len().min(8)]
}

/// Donor-side reservation recorded when a [`SplitSliceRequest`] narrows this node's
/// slice to `retained_range` and delegates the rest to `new_peer_id`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PendingSplitHandoff {
    pub new_peer_id: PeerId,
    pub delegated_range: LayerRange,
    pub retained_range: LayerRange,
    pub deadline: Instant,
}

impl PendingSplitHandoff {
    /// The donor's range *before* the split: what a rollback has to restore.
    pub(crate) fn full_range(&self) -> LayerRange {
        LayerRange {
            start: self.retained_range.start,
            end: self.delegated_range.end,
        }
    }
}

/// Resolution of a pending live-split handoff.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SplitHandoffOutcome {
    /// No handoff recorded, still inside the TTL, or already resolved.
    Idle,
    /// The joining peer published its registration: the split is committed.
    Confirmed(PendingSplitHandoff),
    /// The joining peer never registered before the deadline: re-widen the donor.
    Rollback(PendingSplitHandoff),
}

/// At most one in-flight live-split handoff per donor.
#[derive(Debug, Default)]
pub(crate) struct SplitHandoffBook {
    pending: Option<PendingSplitHandoff>,
}

impl SplitHandoffBook {
    /// Record a handoff reservation, replacing any stale one.
    pub(crate) fn record(&mut self, pending: PendingSplitHandoff) {
        self.pending = Some(pending);
    }

    /// The reservation currently awaiting resolution, if any.
    pub(crate) fn pending(&self) -> Option<&PendingSplitHandoff> {
        self.pending.as_ref()
    }

    /// Resolve the reservation at `now`: `Confirmed` once the joining peer is
    /// registered, `Rollback` when the deadline passes without it.
    pub(crate) fn sweep(
        &mut self,
        now: Instant,
        joiner_registered: impl Fn(&str) -> bool,
    ) -> SplitHandoffOutcome {
        let Some(pending) = self.pending.as_ref() else {
            return SplitHandoffOutcome::Idle;
        };
        if joiner_registered(&pending.new_peer_id) {
            return self
                .pending
                .take()
                .map_or(SplitHandoffOutcome::Idle, SplitHandoffOutcome::Confirmed);
        }
        if now >= pending.deadline {
            return self
                .pending
                .take()
                .map_or(SplitHandoffOutcome::Idle, SplitHandoffOutcome::Rollback);
        }
        SplitHandoffOutcome::Idle
    }
}

fn split_err(reason: impl Into<String>, retained_range: LayerRange) -> Message {
    Message::SplitSliceResponse(SplitSliceResponse {
        accepted: false,
        reason: reason.into(),
        migrated_sessions: 0,
        retained_range,
    })
}

/// Ensure all `.safetensors` shards required by `range` inside `model_dir` exist locally,
/// fetching any missing shard from connected mesh/donor peers via BLAKE3-verified P2P swarming.
///
/// `expected_roots` is the coordinator-published pin set
/// (`ClusterModelSpec::expected_shard_roots`). When it is non-empty a required shard that
/// is absent from the set aborts the join instead of being fetched unpinned.
pub(crate) async fn ensure_candle_shards_p2p(
    net: &ControlPlaneNetwork,
    model_dir: &Path,
    range: LayerRange,
    total_layers: u16,
    early_exit_enabled: bool,
    donor_peer: Option<&str>,
    expected_roots: &[protocol::ShardRootPin],
) -> Result<()> {
    if !model_dir.is_dir() {
        return Ok(());
    }
    let index_path = model_dir.join("model.safetensors.index.json");
    let shards = if tokio::fs::symlink_metadata(&index_path).await.is_ok() {
        let dir = model_dir.to_path_buf();
        let verified_index = tokio::task::spawn_blocking(move || {
            compute_plane::validate_contained_regular_file(&dir, "model.safetensors.index.json")
        })
        .await
        .context("index containment check panicked")?
        .map_err(|e| anyhow!(e.to_string()))?;
        let index_text = tokio::fs::read_to_string(&verified_index)
            .await
            .with_context(|| format!("reading {}", verified_index.display()))?;
        needed_shards_for_range(&index_text, range, total_layers, early_exit_enabled)?
    } else {
        vec!["model.safetensors".to_string()]
    };

    let mut model_ids: Vec<String> = Vec::new();
    let mut seen = HashSet::new();
    let mut push_id = |id: &str| {
        if !id.trim().is_empty() && seen.insert(id.to_string()) {
            model_ids.push(id.to_string());
        }
    };
    if let Some(local_name) = model_dir.file_name().and_then(|n| n.to_str()) {
        push_id(local_name);
    }
    if let Some(donor) = donor_peer {
        if let Some(cap) = net.registry().capability_of(donor) {
            for m in cap.advertised_models {
                push_id(&m);
            }
        }
    }
    for cap in net.registry().registered() {
        for m in cap.advertised_models {
            push_id(&m);
        }
    }
    push_id("swarm-auto");

    for shard in shards {
        if !control_plane::is_valid_shard_name(&shard)
            || !compute_plane::is_valid_safetensors_filename(&shard)
        {
            bail!("invalid shard filename '{shard}'");
        }
        let target = model_dir.join(&shard);
        if tokio::fs::symlink_metadata(&target).await.is_ok() {
            let dir = model_dir.to_path_buf();
            let name = shard.clone();
            tokio::task::spawn_blocking(move || {
                compute_plane::validate_contained_regular_file(&dir, &name)
            })
            .await
            .context("shard containment check panicked")?
            .map_err(|e| anyhow!(e.to_string()))?;
            continue;
        }
        // Fail closed: with a non-empty coordinator pin set, a shard that is not pinned
        // must never be fetched unpinned.
        if !expected_roots.is_empty() && !expected_roots.iter().any(|p| p.shard_name == shard) {
            bail!(
                "shard {shard} is required for layers {}..{} but is absent from the coordinator's {} pinned shard roots",
                range.start,
                range.end,
                expected_roots.len()
            );
        }
        let mut fetched = false;
        for model_id in &model_ids {
            match net
                .fetch_shard_p2p(model_id, &shard, &target, expected_roots)
                .await
            {
                Ok(true) => {
                    fetched = true;
                    info!(
                        shard = %shard,
                        model_id = %model_id,
                        "fetched shard via BLAKE3-verified P2P swarming"
                    );
                    break;
                }
                Ok(false) => {}
                Err(err) => {
                    warn!(shard = %shard, model_id = %model_id, error = %err, "P2P shard fetch failed");
                }
            }
        }
        if !fetched {
            bail!(
                "could not fetch required shard {shard} for layers {}..{} via P2P swarming",
                range.start,
                range.end
            );
        }
    }

    Ok(())
}

/// Complete a live slice split from the joining worker side after its delegated layers are
/// loaded and registered: ensure connectivity with `donor_peer`, send `SplitSliceRequest`,
/// and refresh `donor_peer`'s updated registration.
pub(crate) async fn complete_live_split_join(
    net: &std::sync::Arc<ControlPlaneNetwork>,
    donor_peer: &PeerId,
    retained_range: LayerRange,
    delegated_range: LayerRange,
) -> Result<SplitSliceResponse> {
    if !net.transport().is_connected(donor_peer) {
        let cap = net
            .registry()
            .capability_of(donor_peer)
            .ok_or_else(|| anyhow!("split donor {} is not in registry", short(donor_peer)))?;
        let addr = dialable_addr(&cap.listen_addr).ok_or_else(|| {
            anyhow!(
                "split donor {} has no dialable address '{}'",
                short(donor_peer),
                cap.listen_addr
            )
        })?;
        net.transport()
            .connect(addr, Some(donor_peer))
            .await
            .with_context(|| format!("connecting to split donor {}", short(donor_peer)))?;
    }

    // Hand the delegated span over *before* publishing this node's own registration:
    // `SplitSliceRequest` narrows the donor's advertised range to `retained_range`, so
    // the delegated range no longer collides with the donor under the coordinator's
    // overlap guard. Registering first would be rejected as an overlap.
    let new_peer_addr = net.local_addr()?.to_string();
    let req = Message::SplitSliceRequest(SplitSliceRequest {
        new_peer_id: net.local_peer_id().clone(),
        new_peer_addr,
        retained_range,
        delegated_range,
    });
    let reply = net
        .transport()
        .request(donor_peer, &req)
        .await
        .with_context(|| format!("sending SplitSliceRequest to {}", short(donor_peer)))?;
    let Message::SplitSliceResponse(resp) = reply else {
        bail!(
            "split donor {} answered SplitSliceRequest with {:?}",
            short(donor_peer),
            reply.message_type()
        );
    };
    if !resp.accepted {
        bail!(
            "split donor {} rejected live slice split: {}",
            short(donor_peer),
            resp.reason
        );
    }
    net.register_with(donor_peer).await.with_context(|| {
        format!(
            "registering delegated slice with donor {}",
            short(donor_peer)
        )
    })?;
    info!(
        donor = %short(donor_peer),
        retained = ?resp.retained_range,
        delegated = ?delegated_range,
        migrated_sessions = resp.migrated_sessions,
        "completed live slice split handoff"
    );
    Ok(resp)
}

/// Handle an incoming [`SplitSliceRequest`] on the donor worker: lock engine state cleanly
/// between forward steps, migrate active `TurboQuant` KV snapshots for `delegated_range`,
/// narrow the donor engine in-place to `retained_range`, and broadcast the new capability.
pub(crate) async fn handle_split_slice_request(
    handler: &NodeHandler,
    req: SplitSliceRequest,
) -> Message {
    if !req.retained_range.is_valid()
        || !req.delegated_range.is_valid()
        || req.retained_range.end != req.delegated_range.start
    {
        return split_err(
            "invalid retained/delegated split ranges",
            req.retained_range,
        );
    }
    let Some(current_range) = handler.assigned_range() else {
        return split_err("donor has no assigned layer range", req.retained_range);
    };
    if req.retained_range.start != current_range.start
        || req.delegated_range.end != current_range.end
    {
        return split_err(
            format!(
                "split ranges {:?} + {:?} do not match donor range {:?}",
                req.retained_range, req.delegated_range, current_range
            ),
            current_range,
        );
    }
    let Some(net) = handler.network_arc() else {
        return split_err("donor control-plane network unavailable", current_range);
    };

    if !net.transport().is_connected(&req.new_peer_id) {
        if let Some(addr) = dialable_addr(&req.new_peer_addr) {
            if let Err(err) = net.transport().connect(addr, Some(&req.new_peer_id)).await {
                return split_err(
                    format!(
                        "could not connect to joining peer {}: {err}",
                        short(&req.new_peer_id)
                    ),
                    current_range,
                );
            }
        }
    }

    let state = handler.state().lock().await;
    let active_sessions = state.kv.active_session_ids();
    let mut migrated_sessions = 0u32;

    for session_id in active_sessions {
        let exported = {
            let engine = state.engine.lock().await;
            engine.export_kv_snapshot(session_id).await
        };
        let full_snapshot = match exported {
            Ok(Some(snap)) => snap,
            Ok(None) => continue,
            Err(err) => {
                return split_err(
                    format!("exporting KV snapshot for {session_id:?}: {err}"),
                    current_range,
                );
            }
        };
        let Some(sub_snapshot) =
            full_snapshot.slice_layers(req.delegated_range.start, req.delegated_range.end)
        else {
            return split_err(
                format!(
                    "could not slice KV snapshot {:?} to {:?}",
                    full_snapshot.layer_range, req.delegated_range
                ),
                current_range,
            );
        };
        let import_msg = Message::ImportKvSnapshotRequest(ImportKvSnapshotRequest {
            session_id,
            snapshot: sub_snapshot,
        });
        match net.transport().request(&req.new_peer_id, &import_msg).await {
            Ok(Message::Ack(_)) => {
                migrated_sessions = migrated_sessions.saturating_add(1);
            }
            Ok(other) => {
                return split_err(
                    format!(
                        "joining peer {} answered ImportKvSnapshotRequest with {:?}",
                        short(&req.new_peer_id),
                        other.message_type()
                    ),
                    current_range,
                );
            }
            Err(err) => {
                return split_err(
                    format!(
                        "migrating KV snapshot to {}: {err}",
                        short(&req.new_peer_id)
                    ),
                    current_range,
                );
            }
        }
    }

    let narrow_res = {
        let mut engine = state.engine.lock().await;
        engine
            .narrow_layer_slice(req.retained_range.start, req.retained_range.end)
            .await
    };
    if let Err(err) = narrow_res {
        return split_err(
            format!("narrowing donor slice failed: {err}"),
            current_range,
        );
    }
    if let Ok(mut slot) = handler.range_slot().write() {
        *slot = Some(req.retained_range);
    }
    drop(state);

    if let Some(mut record) = net.local_record() {
        record.capability.layer_range = req.retained_range;
        if req.retained_range.start > 0 {
            record.capability.token_input = false;
        }
        net.set_local_capability(record.capability);
        let _ = net.enable_local_hosting();
        let _ = net.broadcast_updated_registration().await;
    }

    // The delegated span is now advertised by nobody until the joining peer
    // registers. Reserve it here so a joiner that dies before registering cannot
    // leave `[mid..end)` permanently unowned (`sweep_pending_split_handoff` re-widens).
    if let Ok(mut book) = handler.split_handoff().lock() {
        book.record(PendingSplitHandoff {
            new_peer_id: req.new_peer_id.clone(),
            delegated_range: req.delegated_range,
            retained_range: req.retained_range,
            deadline: Instant::now() + SPLIT_HANDOFF_TTL,
        });
    }

    Message::SplitSliceResponse(SplitSliceResponse {
        accepted: true,
        reason: String::new(),
        migrated_sessions,
        retained_range: req.retained_range,
    })
}

/// Sweep this donor's pending live-split handoff at `now`.
///
/// `Confirmed` once the joining peer is registered with the delegated span,
/// `Rollback` when [`SPLIT_HANDOFF_TTL`] elapses first (the donor then re-widens so
/// the orphaned span is owned again), `Idle` otherwise.
pub(crate) async fn sweep_pending_split_handoff(
    net: &std::sync::Arc<ControlPlaneNetwork>,
    handler: &NodeHandler,
    now: Instant,
) {
    let outcome = {
        let mut book = handler
            .split_handoff()
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let expected = book.pending().map(|p| p.delegated_range);
        book.sweep(now, |peer_id| {
            expected.is_some_and(|range| {
                net.registry()
                    .capability_of(peer_id)
                    .is_some_and(|cap| cap.layer_range == range)
            })
        })
    };
    match outcome {
        SplitHandoffOutcome::Idle => {}
        SplitHandoffOutcome::Confirmed(pending) => info!(
            donor = %short(net.local_peer_id()),
            joiner = %short(&pending.new_peer_id),
            delegated = ?pending.delegated_range,
            "live slice split handoff confirmed by joiner registration"
        ),
        SplitHandoffOutcome::Rollback(pending) => {
            warn!(
                donor = %short(net.local_peer_id()),
                joiner = %short(&pending.new_peer_id),
                delegated = ?pending.delegated_range,
                "joining peer never registered after live split handoff; re-widening donor slice"
            );
            restore_donor_slice(net, handler, &pending).await;
        }
    }
}

/// Re-widen a donor whose delegated span was never picked up: reload the full slice
/// on the engine, restore the assigned range slot, and re-publish the capability so
/// the coordinator sees `[start..end)` owned again.
async fn restore_donor_slice(
    net: &std::sync::Arc<ControlPlaneNetwork>,
    handler: &NodeHandler,
    pending: &PendingSplitHandoff,
) {
    let full = pending.full_range();
    if let Err(err) = apply_donor_restore(handler, full).await {
        warn!(
            donor = %short(net.local_peer_id()),
            range = ?full,
            error = %err,
            "could not reload the full donor slice during live split rollback"
        );
        return;
    }
    if let Some(mut record) = net.local_record() {
        record.capability.layer_range = full;
        record.capability.token_input = full.start == 0;
        net.set_local_capability(record.capability);
        let _ = net.enable_local_hosting();
        let _ = net.broadcast_updated_registration().await;
    }
    info!(
        donor = %short(net.local_peer_id()),
        range = ?full,
        "restored donor slice after aborted live split handoff"
    );
}

/// Reload the donor's pre-split slice on the engine (`narrow_layer_slice` falls back
/// to a full `load_layer_slice` when widening) and restore its assigned range slot.
async fn apply_donor_restore(handler: &NodeHandler, full: LayerRange) -> protocol::Result<()> {
    {
        let state = handler.state().lock().await;
        state
            .engine
            .lock()
            .await
            .load_layer_slice(full.start, full.end)
            .await?;
    }
    if let Ok(mut slot) = handler.range_slot().write() {
        *slot = Some(full);
    }
    Ok(())
}

#[cfg(test)]
#[path = "rebalance_handler_tests.rs"]
mod tests;
