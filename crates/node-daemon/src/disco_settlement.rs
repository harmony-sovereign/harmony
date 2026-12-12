//! Idempotent DISCO speculative settlement and per-session `(DraftId, Message)` reply deduplication.

use crate::handler::{protocol_error, NodeHandler, MAX_VERIFY_TOKENS};
use protocol::{
    DiscoCommitRequest, DiscoDraftRequest, DiscoVerifyResponse, DraftId, Message, ProtocolError,
    RpcErrorCode, SessionId, TensorPayload,
};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::Ordering;
use tracing::debug;

/// Bounded per-session `(DraftId, sequence_offset, Message)` reply cache for idempotent WAN retries.
#[derive(Debug)]
pub struct DraftReplyDeduplicator {
    max_sessions: usize,
    max_entries_per_session: usize,
    session_order: VecDeque<SessionId>,
    entries: HashMap<SessionId, VecDeque<(DraftId, u32, Message)>>,
}

impl Default for DraftReplyDeduplicator {
    fn default() -> Self {
        Self::new(128, 64)
    }
}

impl DraftReplyDeduplicator {
    /// Create a bounded reply deduplicator retaining at most `max_sessions`
    /// sessions and `max_entries_per_session` cached replies per session.
    pub fn new(max_sessions: usize, max_entries_per_session: usize) -> Self {
        Self {
            max_sessions: max_sessions.max(1),
            max_entries_per_session: max_entries_per_session.max(1),
            session_order: VecDeque::new(),
            entries: HashMap::new(),
        }
    }

    /// Look up a cached reply for `(session_id, draft_id, sequence_offset)`.
    pub fn get(
        &self,
        session_id: SessionId,
        draft_id: DraftId,
        sequence_offset: u32,
    ) -> Option<Message> {
        self.entries.get(&session_id).and_then(|ring| {
            ring.iter().rev().find_map(|(id, off, msg)| {
                (*id == draft_id && *off == sequence_offset).then(|| msg.clone())
            })
        })
    }

    /// Cache `reply` for `(session_id, draft_id, sequence_offset)`, evicting older entries if bounded capacity is reached.
    pub fn insert(
        &mut self,
        session_id: SessionId,
        draft_id: DraftId,
        sequence_offset: u32,
        reply: Message,
    ) {
        if !self.entries.contains_key(&session_id) {
            while self.session_order.len() >= self.max_sessions {
                if let Some(oldest) = self.session_order.pop_front() {
                    self.entries.remove(&oldest);
                }
            }
            self.session_order.push_back(session_id);
        }
        let ring = self.entries.entry(session_id).or_default();
        if let Some(pos) = ring
            .iter()
            .position(|(id, off, _)| *id == draft_id && *off == sequence_offset)
        {
            ring.remove(pos);
        }
        while ring.len() >= self.max_entries_per_session {
            ring.pop_front();
        }
        ring.push_back((draft_id, sequence_offset, reply));
    }

    /// Forget cached replies for `session_id`.
    pub fn clear_session(&mut self, session_id: SessionId) {
        self.entries.remove(&session_id);
        if let Some(pos) = self.session_order.iter().position(|&id| id == session_id) {
            self.session_order.remove(pos);
        }
    }
}

/// Execute a compact `DiscoDraftRequest` on a terminal token-input stage with reply deduplication.
pub(crate) async fn handle_disco_draft(handler: &NodeHandler, req: DiscoDraftRequest) -> Message {
    let inflight_stats = handler.stats();
    let _inflight = crate::handler::InFlightGuard::new(&inflight_stats.in_flight_forwards);
    if let Some(cached) =
        handler
            .dedup()
            .lock()
            .await
            .get(req.session_id, req.draft_id, req.sequence_offset.0)
    {
        return cached;
    }
    if req.candidate_tokens.is_empty() || req.candidate_tokens.len() > MAX_VERIFY_TOKENS {
        return Message::error(
            RpcErrorCode::BadRequest,
            format!(
                "DISCO verification needs 1..={MAX_VERIFY_TOKENS} candidate tokens, got {}",
                req.candidate_tokens.len()
            ),
        );
    }
    if !req.draft_probs.is_empty() && req.draft_probs.len() != req.candidate_tokens.len() {
        return Message::error(
            RpcErrorCode::BadRequest,
            "DISCO draft_probs length must match candidate_tokens length",
        );
    }
    let Some(range) = handler.assigned_range() else {
        return Message::error(
            RpcErrorCode::LayerMismatch,
            "this node has no assigned layers",
        );
    };
    if handler.total_layers() != Some(range.end) {
        return Message::error(
            RpcErrorCode::BadRequest,
            "DISCO draft verification requires the terminal stage",
        );
    }

    let mut batch_tokens = Vec::with_capacity(1 + req.candidate_tokens.len());
    batch_tokens.push(req.anchor_token);
    batch_tokens.extend_from_slice(&req.candidate_tokens);
    let seq_len = batch_tokens.len() as u32;
    let max_ctx = handler.max_context_len();
    if req
        .sequence_offset
        .0
        .checked_add(seq_len)
        .is_none_or(|end| end > max_ctx)
    {
        return protocol_error(ProtocolError::InvalidActivation(format!(
            "DISCO request sequence_offset {} + seq_len {seq_len} exceeds max_context_len {max_ctx}",
            req.sequence_offset.0
        )));
    }
    let input =
        TensorPayload::from_token_ids(&batch_tokens).with_sequence_offset(req.sequence_offset.0);

    let mut state = handler.state().lock().await;
    let evicted = match state
        .kv
        .get_or_create_with_evictions(req.session_id, max_ctx)
    {
        Ok((_, evicted)) => evicted,
        Err(e) => return Message::error(RpcErrorCode::Internal, e.to_string()),
    };
    if !evicted.is_empty() {
        let mut engine = state.engine.lock().await;
        for victim in evicted {
            let _ = engine.evict_kv_cache(victim, 0).await;
        }
    }
    let cached = state.kv.current_offset(req.session_id).unwrap_or(0);
    if cached != req.sequence_offset.0 {
        return Message::error(
            RpcErrorCode::OffsetMismatch,
            format!(
                "session {:?} cache holds {cached} tokens, DISCO request starts at {}",
                req.session_id, req.sequence_offset.0
            ),
        );
    }
    let _ = state.kv.touch(req.session_id);

    let output = {
        let mut engine = state.engine.lock().await;
        engine.forward_activations(input, req.session_id).await
    };
    let output = match output {
        Ok(o) => o,
        Err(e) => return protocol_error(e),
    };
    if let Err(e) = state.kv.append(req.session_id, seq_len) {
        return Message::error(RpcErrorCode::Internal, e.to_string());
    }

    let verdict = {
        let engine = state.engine.lock().await;
        engine
            .verify_speculative_batch_with_penalty(
                req.candidate_tokens.clone(),
                output,
                req.repetition_penalty,
                req.penalty_tokens.clone(),
            )
            .await
    };
    let verdict = match verdict {
        Ok(v) => v,
        Err(e) => return protocol_error(e),
    };

    let settled_kv_len = req
        .sequence_offset
        .0
        .saturating_add(1)
        .saturating_add(verdict.accepted_count);
    let end_kv_len = req.sequence_offset.0.saturating_add(seq_len);
    if settled_kv_len < end_kv_len {
        let evict_res = {
            let mut engine = state.engine.lock().await;
            engine.evict_kv_cache(req.session_id, settled_kv_len).await
        };
        if let Err(e) = evict_res {
            return protocol_error(e);
        }
        let _ = state.kv.evict_before(req.session_id, settled_kv_len);
    }
    drop(state);

    let stats = handler.stats();
    stats.forwards.fetch_add(1, Ordering::Relaxed);
    stats.verifies.fetch_add(1, Ordering::Relaxed);
    stats
        .tokens_processed
        .fetch_add(u64::from(seq_len), Ordering::Relaxed);

    let reply = Message::DiscoVerifyResponse(DiscoVerifyResponse {
        session_id: req.session_id,
        draft_id: req.draft_id,
        accepted_count: verdict.accepted_count,
        correction_token: verdict.correction_token.unwrap_or(0),
        target_prob: 1.0,
        settled_kv_len,
    });
    handler.dedup().lock().await.insert(
        req.session_id,
        req.draft_id,
        req.sequence_offset.0,
        reply.clone(),
    );
    reply
}

/// Idempotently settle `(session_id, draft_id)` KV length on a stage.
pub(crate) async fn handle_disco_commit(handler: &NodeHandler, req: DiscoCommitRequest) -> Message {
    let mut state = handler.state().lock().await;
    match state
        .kv
        .settle_draft_idempotent(req.session_id, req.draft_id, req.committed_kv_len)
    {
        Ok(true) => {
            debug!(
                session = ?req.session_id,
                draft_id = req.draft_id.0,
                offset = req.committed_kv_len,
                "duplicate DiscoCommitRequest ignored idempotently"
            );
            Message::Ack(protocol::Ack)
        }
        Ok(false) => {
            let evict_res = {
                let mut engine = state.engine.lock().await;
                engine
                    .evict_kv_cache(req.session_id, req.committed_kv_len)
                    .await
            };
            if let Err(e) = evict_res {
                return protocol_error(e);
            }
            handler.stats().evicts.fetch_add(1, Ordering::Relaxed);
            debug!(
                session = ?req.session_id,
                draft_id = req.draft_id.0,
                offset = req.committed_kv_len,
                "settled DISCO KV cache length"
            );
            Message::Ack(protocol::Ack)
        }
        Err(e) => Message::error(RpcErrorCode::BadRequest, e.to_string()),
    }
}

#[cfg(test)]
#[path = "disco_settlement_tests.rs"]
mod tests;
