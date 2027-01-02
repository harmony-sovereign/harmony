//! Direct `N`-stage activation forwarding (`StageChainTransport`).
//!
//! Forwards activations directly from Stage `i` to Stage `i+1` over
//! authenticated, admitted peer QUIC streams (`ControlPlaneNetwork::ensure_authenticated_peer`),
//! with bounded transient retries and strict isolation of `CodecMismatch` vs
//! `TransientTransport` vs unreachable-route errors.

use control_plane::{
    jittered_retry_delay, ControlPlaneNetwork, TransportError, TransportFaultClass,
    TRANSIENT_RETRY_BACKOFFS_MS,
};
use protocol::{
    DraftId, ForwardRequest, GrammarConstraint, LayerRange, Message, PipelineHop, RpcErrorCode,
    SequenceOffset, SessionId, TensorPayload, TerminalSampleParams, WireDType,
};
use std::sync::Arc;
use tracing::{debug, warn};

/// Parameters for forwarding an activation tensor from Stage `i` to Stage `i+1`.
pub(crate) struct StageForwardParams {
    pub session_id: SessionId,
    pub sequence_offset: SequenceOffset,
    pub mine: LayerRange,
    pub activations: TensorPayload,
    pub hops: Vec<PipelineHop>,
    pub verify_draft_tokens: Option<Vec<u32>>,
    pub discard_output: bool,
    pub repetition_penalty: f32,
    pub penalty_tokens: Vec<u32>,
    pub draft_id: Option<DraftId>,
    pub draft_probs: Vec<f32>,
    pub adapter_id: Option<String>,
    pub early_exit_threshold: f32,
    pub grammar: Option<GrammarConstraint>,
    pub prompt_token_len: u32,
    pub wire_dtype: Option<WireDType>,
    pub terminal_sample: Option<TerminalSampleParams>,
}

/// Direct Stage `i -> i+1` transport helper used by [`crate::handler::NodeHandler`].
pub(crate) struct StageChainTransport;

impl StageChainTransport {
    /// Forward `params` directly to the next stage in `params.hops` over an
    /// authenticated, admitted QUIC stream.
    pub(crate) async fn forward_next_hop(
        net: Option<&Arc<ControlPlaneNetwork>>,
        params: StageForwardParams,
    ) -> Message {
        let Some(net) = net else {
            return Message::sanitized_error(
                RpcErrorCode::RouteFailed,
                "direct chaining is unavailable on this node",
            );
        };
        let Some((next, rest)) = params.hops.split_first() else {
            return Message::sanitized_error(RpcErrorCode::BadRequest, "empty hop list");
        };
        if !next.layer_range.is_valid() || next.layer_range.start != params.mine.end {
            return Message::sanitized_error(
                RpcErrorCode::BadRequest,
                format!(
                    "next hop {:?} does not continue after layers {:?}",
                    next.layer_range, params.mine
                ),
            );
        }
        if &next.peer_id == net.local_peer_id() {
            return Message::sanitized_error(
                RpcErrorCode::BadRequest,
                "chain loops back to this node",
            );
        }

        if let Err(err) = net
            .ensure_authenticated_peer(&next.peer_id, &next.listen_addr)
            .await
        {
            warn!(
                peer = %short(&next.peer_id),
                error = %err,
                "direct stage hop peer unreachable"
            );
            return Message::sanitized_error(
                RpcErrorCode::RouteFailed,
                format!("hop {} unreachable: {err}", short(&next.peer_id)),
            );
        }

        let request = Message::ForwardRequest(ForwardRequest {
            session_id: params.session_id,
            sequence_offset: params.sequence_offset,
            layer_range: next.layer_range,
            activations: params.activations,
            remaining_hops: rest.to_vec(),
            verify_draft_tokens: params.verify_draft_tokens,
            discard_output: params.discard_output,
            repetition_penalty: params.repetition_penalty,
            penalty_tokens: params.penalty_tokens,
            draft_id: params.draft_id,
            draft_probs: params.draft_probs,
            adapter_id: params.adapter_id,
            early_exit_threshold: params.early_exit_threshold,
            grammar: params.grammar,
            prompt_token_len: params.prompt_token_len,
            wire_dtype: params.wire_dtype,
            terminal_sample: params.terminal_sample,
        });

        let timeout = net.transport().request_timeout() * (rest.len() as u32 + 1);
        let mut attempt = 0usize;
        loop {
            match net
                .transport()
                .request_with_timeout(&next.peer_id, &request, timeout)
                .await
            {
                Ok(reply @ Message::ForwardResponse(_)) => return reply,
                Ok(other) => {
                    return Message::sanitized_error(
                        RpcErrorCode::RouteFailed,
                        format!(
                            "hop {} answered a forward with {:?}",
                            short(&next.peer_id),
                            other.message_type()
                        ),
                    );
                }
                Err(TransportError::Remote { code, message }) => {
                    return Message::sanitized_error(
                        code,
                        format!("via {}: {message}", short(&next.peer_id)),
                    );
                }
                Err(e) => match e.fault_class() {
                    TransportFaultClass::CodecMismatch => {
                        net.transport().record_aswt_fp16_fallback();
                        warn!(
                            peer = %short(&next.peer_id),
                            error = %e,
                            "wire codec mismatch on direct stage hop; surfacing typed error without route failover"
                        );
                        return Message::sanitized_error(
                            RpcErrorCode::BadRequest,
                            format!("wire codec mismatch on hop {}: {e}", short(&next.peer_id)),
                        );
                    }
                    TransportFaultClass::TransientTransport
                        if attempt < TRANSIENT_RETRY_BACKOFFS_MS.len() =>
                    {
                        let delay = jittered_retry_delay(attempt, params.session_id.0);
                        attempt += 1;
                        debug!(
                            peer = %short(&next.peer_id),
                            attempt,
                            delay_ms = delay.as_millis() as u64,
                            error = %e,
                            "transient transport fault on direct stage hop; retrying same hop"
                        );
                        tokio::time::sleep(delay).await;
                    }
                    _ => {
                        warn!(
                            peer = %short(&next.peer_id),
                            error = %e,
                            "direct stage hop failed"
                        );
                        return Message::sanitized_error(
                            RpcErrorCode::RouteFailed,
                            format!("hop {} failed: {e}", short(&next.peer_id)),
                        );
                    }
                },
            }
        }
    }
}

fn short(peer: &str) -> &str {
    &peer[..peer.len().min(8)]
}

#[cfg(test)]
#[path = "stage_chain_tests.rs"]
mod tests;
