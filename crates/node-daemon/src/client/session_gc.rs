//! Prefill chunk VRAM guard and failover KV-session lease garbage collection.

use crate::handler::NodeHandler;
use control_plane::ControlPlaneNetwork;
use protocol::{EvictCacheRequest, LogitsMode, Message, PeerCapability, PeerId, SessionId};
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::sync::Arc;
use tokio::task::JoinSet;
use tracing::warn;

/// Minimum prefill chunk size when clamping for tight VRAM or OOM retries.
pub const MIN_PREFILL_CHUNK_TOKENS: usize = 8;

/// Tracks active `(SessionId, PeerId)` KV-cache leases for a pipeline generation
/// so failover rotation, cancellation, or fatal errors can deterministically evict
/// stale sessions from worker VRAM.
#[derive(Debug, Default)]
pub struct SessionLeaseTracker {
    leases: BTreeMap<u64, BTreeSet<PeerId>>,
}

impl SessionLeaseTracker {
    /// Create an empty lease tracker.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record that `peer_id` holds KV state for `session_id`.
    pub fn register(&mut self, session_id: SessionId, peer_id: PeerId) {
        self.leases.entry(session_id.0).or_default().insert(peer_id);
    }

    /// Record all peers in `route` as holding KV state for `session_id`.
    pub fn register_route(&mut self, session_id: SessionId, route: &[PeerCapability]) {
        let entry = self.leases.entry(session_id.0).or_default();
        for stage in route {
            entry.insert(stage.peer_id.clone());
        }
    }

    /// Rotate from `old_session` to `new_session` on failover, returning all
    /// `(old_session, peer_id)` pairs that must be evicted.
    pub fn mark_failed_over(
        &mut self,
        old_session: SessionId,
        new_session: SessionId,
        new_peers: impl IntoIterator<Item = PeerId>,
    ) -> Vec<(SessionId, PeerId)> {
        let evicted = self
            .leases
            .remove(&old_session.0)
            .map(|peers| {
                peers
                    .into_iter()
                    .map(|peer_id| (old_session, peer_id))
                    .collect()
            })
            .unwrap_or_default();
        let entry = self.leases.entry(new_session.0).or_default();
        for peer_id in new_peers {
            entry.insert(peer_id);
        }
        evicted
    }

    /// Remove a single `(session_id, peer_id)` lease; returns `true` if it was present.
    pub fn evict_peer(&mut self, session_id: SessionId, peer_id: &PeerId) -> bool {
        let Some(peers) = self.leases.get_mut(&session_id.0) else {
            return false;
        };
        let removed = peers.remove(peer_id);
        if peers.is_empty() {
            self.leases.remove(&session_id.0);
        }
        removed
    }

    /// Drain all tracked `(SessionId, PeerId)` leases for cleanup on cancel or fatal error.
    pub fn drain_stale(&mut self) -> Vec<(SessionId, PeerId)> {
        let drained = std::mem::take(&mut self.leases);
        let mut out = Vec::new();
        for (sid, peers) in drained {
            let session_id = SessionId(sid);
            for peer_id in peers {
                out.push((session_id, peer_id));
            }
        }
        out
    }

    /// Total number of tracked `(SessionId, PeerId)` leases.
    pub fn active_lease_count(&self) -> usize {
        self.leases.values().map(BTreeSet::len).sum()
    }

    /// Number of distinct sessions currently tracked.
    pub fn active_session_count(&self) -> usize {
        self.leases.len()
    }
}

/// Clamp prefill chunk size based on terminal stage VRAM headroom and OOM retry count.
pub fn clamp_prefill_chunk_for_vram(
    base_chunk: usize,
    route: &[PeerCapability],
    oom_retries: u32,
) -> usize {
    let base = base_chunk.max(1);
    let terminal_vram_mb = route.last().map_or(0, |stage| stage.available_vram_mb);
    let vram_cap = match terminal_vram_mb {
        0 => base,
        1..=511 => 8,
        512..=1023 => 16,
        1024..=2047 => 32,
        2048..=6143 => 64,
        _ => base,
    };
    let mut clamped = base.min(vram_cap);
    if oom_retries > 0 {
        let floor = if clamped >= MIN_PREFILL_CHUNK_TOKENS {
            MIN_PREFILL_CHUNK_TOKENS
        } else {
            1
        };
        let shifted = clamped >> oom_retries.min(10);
        clamped = shifted.max(floor).max(1);
    }
    clamped
}

/// Determine the `LogitsMode` for a `NodeHandler::forward` invocation.
pub fn resolve_handler_logits_mode(
    terminal: bool,
    discard_output: bool,
    verify_draft_tokens: Option<&[u32]>,
    seq_len: u32,
) -> LogitsMode {
    if !terminal {
        return LogitsMode::FullChunkCapped;
    }
    if discard_output && verify_draft_tokens.is_none() {
        return LogitsMode::SkipPrefill;
    }
    if let Some(tokens) = verify_draft_tokens {
        let k = u16::try_from(tokens.len().saturating_add(1)).unwrap_or(u16::MAX);
        return LogitsMode::TailPositions(k);
    }
    if seq_len == 1 {
        return LogitsMode::LastTokenOnly;
    }
    LogitsMode::FullChunkCapped
}

/// Dispatch bounded concurrent evictions for a list of `(SessionId, PeerId)` leases,
/// deduplicating pairs and returning the count of successful evictions.
pub async fn dispatch_lease_evictions<F, Fut>(
    leases: Vec<(SessionId, PeerId)>,
    evict_fn: F,
) -> usize
where
    F: Fn(SessionId, PeerId) -> Fut + Send + Sync,
    Fut: Future<Output = bool> + Send + 'static,
{
    let mut unique: BTreeSet<(u64, PeerId)> = BTreeSet::new();
    for (session_id, peer_id) in leases {
        unique.insert((session_id.0, peer_id));
    }
    let mut tasks = JoinSet::new();
    for (session_raw, peer_id) in unique {
        tasks.spawn(evict_fn(SessionId(session_raw), peer_id));
    }
    let mut ok_count = 0usize;
    while let Some(res) = tasks.join_next().await {
        if matches!(res, Ok(true)) {
            ok_count += 1;
        }
    }
    ok_count
}

/// Evict all `leases` across the swarm via `EvictCacheRequest { before_offset: 0 }`.
pub async fn evict_leases_on_network(
    net: &Arc<ControlPlaneNetwork>,
    local: Option<&Arc<NodeHandler>>,
    leases: Vec<(SessionId, PeerId)>,
) -> usize {
    let mut unique: BTreeSet<(u64, PeerId)> = BTreeSet::new();
    for (session_id, peer_id) in leases {
        unique.insert((session_id.0, peer_id));
    }
    let mut tasks = JoinSet::new();
    for (session_raw, peer_id) in unique {
        let session_id = SessionId(session_raw);
        let net = net.clone();
        let local = local.cloned();
        tasks.spawn(async move {
            let msg = Message::EvictCacheRequest(EvictCacheRequest {
                session_id,
                before_offset: 0,
            });
            match super::call_kv_control_stage(&net, local.as_ref(), &peer_id, msg).await {
                Ok(_) => true,
                Err(err) => {
                    warn!(
                        session = session_id.0,
                        peer = %super::short(&peer_id),
                        error = %err,
                        "failed to evict stale KV session lease"
                    );
                    false
                }
            }
        });
    }
    let mut ok_count = 0usize;
    while let Some(res) = tasks.join_next().await {
        if matches!(res, Ok(true)) {
            ok_count += 1;
        }
    }
    ok_count
}

#[cfg(test)]
#[path = "session_gc_tests.rs"]
mod tests;
