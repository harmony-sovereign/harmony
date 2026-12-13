//! Stage-boundary confidence-gated early-exit evaluation, draft-tail KV
//! eviction, and tensor row slicing helpers for [`crate::handler::NodeHandler`].

use crate::handler::{protocol_error, NodeHandler};
use protocol::{
    DataType, ForwardResponse, LayerRange, Message, PipelineHop, RpcErrorCode, SequenceOffset,
    SessionId, TensorPayload,
};
use std::sync::atomic::Ordering;

/// Parameters extracted from a `ForwardRequest` for early-exit evaluation.
pub(crate) struct EarlyExitParams<'a> {
    pub session_id: SessionId,
    pub sequence_offset: SequenceOffset,
    pub layer_range: LayerRange,
    pub from: &'a str,
    pub remaining_hops: &'a [PipelineHop],
    pub verify_draft_tokens: Option<&'a [u32]>,
    pub discard_output: bool,
    pub tracks_kv: bool,
    pub seq_len: u32,
    pub compute_micros: u64,
    pub early_exit_threshold: f32,
    pub draft_id: Option<protocol::DraftId>,
}

/// Evaluate early exit on a non-terminal stage. Returns `Some(Message)` when
/// early exit triggers (having already evicted any speculative draft tail).
pub(crate) async fn maybe_handle_early_exit(
    handler: &NodeHandler,
    params: EarlyExitParams<'_>,
    output: &TensorPayload,
) -> Option<Message> {
    if params.discard_output
        || !params.early_exit_threshold.is_finite()
        || !(0.0..1.0).contains(&params.early_exit_threshold)
        || output.shape.len() != 3
    {
        return None;
    }
    let owned_fp32;
    let output_fp32 = if output.dtype == DataType::Fp32 {
        output
    } else {
        owned_fp32 = match latency_engine::ActivationQuantizer::dequantize_payload(output) {
            Ok(p) => p,
            Err(_) => return None,
        };
        &owned_fp32
    };

    let can_eval = params.verify_draft_tokens.is_some()
        || params.seq_len == 1
        || params.layer_range.start == 0;
    let draft_tail = match params.verify_draft_tokens {
        Some(tokens) => tokens.len() as u32,
        None if params.seq_len > 1 && params.layer_range.start == 0 => params.seq_len - 1,
        None => 0,
    };
    let keep_len = params.seq_len.saturating_sub(draft_tail);
    if !can_eval || keep_len == 0 {
        return None;
    }
    let total_layers = handler.total_layers()?;
    let anchor_idx = (keep_len - 1) as usize;
    let anchor_offset = params.sequence_offset.0.saturating_add(keep_len - 1);
    let anchor_hidden = match slice_tensor_rows(output_fp32, anchor_idx, 1, anchor_offset) {
        Ok(t) => t,
        Err(e) => return Some(*e),
    };

    let mut state = handler.state().lock().await;
    let decision = {
        let engine = state.engine.lock().await;
        engine
            .evaluate_early_exit(
                &anchor_hidden,
                params.layer_range.end,
                total_layers,
                params.early_exit_threshold,
            )
            .await
    };
    let decision = match decision {
        Ok(Some(d)) => d,
        Ok(None) => return None,
        Err(e) => return Some(protocol_error(e)),
    };

    let keep_end_offset = params.sequence_offset.0.saturating_add(keep_len);
    if params.tracks_kv && keep_end_offset < params.sequence_offset.0.saturating_add(params.seq_len)
    {
        let evict_res = {
            let mut engine = state.engine.lock().await;
            engine
                .evict_kv_cache(params.session_id, keep_end_offset)
                .await
        };
        if let Err(e) = evict_res {
            return Some(protocol_error(e));
        }
        let _ = state.kv.evict_before(params.session_id, keep_end_offset);
    }
    drop(state);

    handler.stats().forwards.fetch_add(1, Ordering::Relaxed);
    handler
        .stats()
        .tokens_processed
        .fetch_add(u64::from(params.seq_len), Ordering::Relaxed);

    let target_peer = params
        .remaining_hops
        .first()
        .map_or(params.from, |hop| hop.peer_id.as_str());
    let next_hop_rtt_ms = handler
        .network_arc()
        .map_or(5.0, |n| n.effective_wan_rtt_ms(target_peer));
    let unforwarded =
        match slice_tensor_rows(output_fp32, 0, keep_len as usize, params.sequence_offset.0) {
            Ok(t) => t,
            Err(e) => return Some(*e),
        };
    let unforwarded_wire = match handler.to_wire(unforwarded, false, next_hop_rtt_ms).await {
        Ok(a) => a,
        Err(e) => return Some(*e),
    };
    let mut resp = ForwardResponse::early_exit(
        params.session_id,
        params.sequence_offset,
        params.layer_range,
        params.compute_micros,
        decision,
    );
    resp.activations = unforwarded_wire;
    let reply = Message::ForwardResponse(resp);
    if let Some(id) = params.draft_id {
        handler.dedup().lock().await.insert(
            params.session_id,
            id,
            params.sequence_offset.0,
            reply.clone(),
        );
    }
    Some(reply)
}

/// Slice `[1, row_count, width]` rows starting at `start_row` from an `Fp32` 3D payload.
#[allow(clippy::result_large_err)]
pub(crate) fn slice_tensor_rows(
    payload: &TensorPayload,
    start_row: usize,
    row_count: usize,
    sequence_offset: u32,
) -> Result<TensorPayload, Box<Message>> {
    if payload.dtype != DataType::Fp32 || payload.shape.len() != 3 || row_count == 0 {
        return Err(Box::new(Message::error(
            RpcErrorCode::Internal,
            format!(
                "cannot slice rows from tensor {:?} {:?}",
                payload.dtype, payload.shape
            ),
        )));
    }
    let total_rows = payload.shape[1] as usize;
    let width = payload.shape[2] as usize;
    if start_row.saturating_add(row_count) > total_rows {
        return Err(Box::new(Message::error(
            RpcErrorCode::Internal,
            format!(
                "row slice {start_row}..{} exceeds tensor rows {total_rows}",
                start_row + row_count
            ),
        )));
    }
    let row_bytes = width * 4;
    let byte_start = start_row * row_bytes;
    let byte_end = (start_row + row_count) * row_bytes;
    if byte_end > payload.data.len() {
        return Err(Box::new(Message::error(
            RpcErrorCode::Internal,
            "tensor payload data shorter than shape",
        )));
    }
    Ok(TensorPayload::new(
        vec![1, row_count as u32, payload.shape[2]],
        DataType::Fp32,
        payload.data[byte_start..byte_end].to_vec(),
    )
    .with_sequence_offset(sequence_offset))
}

/// Slice the last `draft_tokens_len + 1` rows when a catch-up forward produced
/// extra leading rows before the current speculative draft window.
#[allow(clippy::result_large_err)]
pub(crate) fn tail_verify_input(
    payload: &TensorPayload,
    draft_tokens_len: usize,
) -> Result<TensorPayload, Box<Message>> {
    let verify_rows = draft_tokens_len + 1;
    if payload.dtype == DataType::Fp32
        && payload.shape.len() == 3
        && (payload.shape[1] as usize) > verify_rows
    {
        let rows = payload.shape[1] as usize;
        let start = rows - verify_rows;
        let new_off = payload.sequence_offset.saturating_add(start as u32);
        slice_tensor_rows(payload, start, verify_rows, new_off)
    } else {
        Ok(payload.clone())
    }
}
