//! Opt-in `InferenceReceipt` (`H-03`) construction and canonical output hashing for HTTP endpoints.

use super::cache::CachedCompletion;
use super::tools_json::OpenAiToolCall;
use super::HttpApiState;
use axum::http::HeaderMap;
use protocol::signing::jcs::canonicalize_jcs;
use protocol::signing::receipt::{
    compute_output_sha256_hex, sign_inference_receipt, EuAiActProvenance, InferenceReceipt,
    SignedInferenceReceipt, INFERENCE_RECEIPT_SCHEMA_V1,
};
use protocol::signing::SigningError;
use protocol::LayerRange;
use serde_json::{json, Value};
use std::time::{SystemTime, UNIX_EPOCH};
use tracing::warn;

/// Per-request receipt opt-in and provenance propagation extracted from HTTP headers.
#[derive(Debug, Clone, Default)]
pub(super) struct ReceiptRequestContext {
    pub(super) include_receipt: bool,
    pub(super) caller_tenant: Option<String>,
    pub(super) parent_task_id: Option<String>,
}

fn header_trimmed(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn header_flag_is_true(headers: &HeaderMap, name: &str) -> bool {
    header_trimmed(headers, name).is_some_and(|v| {
        v == "1"
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("yes")
            || v.eq_ignore_ascii_case("on")
    })
}

/// Extract receipt opt-in and tenant/parent-task headers from an incoming HTTP request.
pub(super) fn extract_receipt_context(
    state: &HttpApiState,
    headers: &HeaderMap,
) -> ReceiptRequestContext {
    ReceiptRequestContext {
        include_receipt: state.inference_receipts
            || header_flag_is_true(headers, "x-harmony-include-receipt"),
        caller_tenant: header_trimmed(headers, "x-harmony-tenant"),
        parent_task_id: header_trimmed(headers, "x-harmony-parent-task-id"),
    }
}

/// Compute canonical `output_bytes` for `/v1/chat/completions` responses:
/// - `content` UTF-8 (no trailing newline added) when no `tool_calls` exist
/// - `JCS(tool_calls)` when `content` is empty/null
/// - `JCS({"content": ..., "tool_calls": ...})` when both exist
pub(super) fn canonical_chat_output_bytes(
    content: Option<&str>,
    tool_calls: Option<&[OpenAiToolCall]>,
) -> Vec<u8> {
    let clean_content = content.filter(|s| !s.is_empty());
    let calls = tool_calls.filter(|c| !c.is_empty());
    match (clean_content, calls) {
        (None, Some(tc)) => serde_json::to_value(tc)
            .ok()
            .and_then(|v| canonicalize_jcs(&v).ok())
            .unwrap_or_default(),
        (Some(text), Some(tc)) => canonicalize_jcs(&json!({
            "content": text,
            "tool_calls": tc,
        }))
        .unwrap_or_default(),
        (Some(text), None) => text.as_bytes().to_vec(),
        (None, None) => Vec::new(),
    }
}

/// Compute canonical `output_bytes` for `/v1/rag/query` and `/v1/research/deep` answers.
pub(super) fn canonical_answer_output_bytes(answer: Option<&str>) -> Vec<u8> {
    answer.unwrap_or("").as_bytes().to_vec()
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn parse_layer_range(raw: &str) -> Option<LayerRange> {
    let trimmed = raw
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(')')
        .trim_end_matches(']');
    let (a, b) = trimmed
        .split_once("..")
        .or_else(|| trimmed.split_once('-'))?;
    let start = a.trim().parse::<u16>().ok()?;
    let end = b.trim().parse::<u16>().ok()?;
    Some(LayerRange { start, end })
}

fn resolve_model_ref(state: &HttpApiState, model: &str) -> String {
    match state
        .hf_revision
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(rev) if !model.contains('@') => format!("{model}@{rev}"),
        _ => model.to_string(),
    }
}

fn resolve_weight_manifest_hash(state: &HttpApiState, model_ref: &str) -> String {
    if let Some(h) = state
        .weight_manifest_hash
        .as_deref()
        .map(str::trim)
        .filter(|s| s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
    {
        return h.to_string();
    }
    compute_output_sha256_hex(model_ref.as_bytes())
}

fn sign_receipt(
    state: &HttpApiState,
    receipt: InferenceReceipt,
) -> Result<SignedInferenceReceipt, SigningError> {
    let signer = state.net.jws_signer();
    sign_inference_receipt(&signer, &receipt)
}

/// Build and sign a [`SignedInferenceReceipt`] for a `/v1/chat/completions` response.
pub(super) fn build_completion_receipt(
    state: &HttpApiState,
    ctx: &ReceiptRequestContext,
    model: &str,
    task_id: &str,
    completion: &CachedCompletion,
) -> Option<SignedInferenceReceipt> {
    if !ctx.include_receipt {
        return None;
    }
    let model_ref = resolve_model_ref(state, model);
    let weight_manifest_hash = resolve_weight_manifest_hash(state, &model_ref);
    let mut peer_ids = Vec::with_capacity(completion.stages.len().max(1));
    let mut layer_ranges = Vec::with_capacity(completion.stages.len().max(1));
    for stage in &completion.stages {
        peer_ids.push(stage.peer_id.clone());
        if let Some(range) = parse_layer_range(&stage.layer_range) {
            layer_ranges.push(range);
        }
    }
    if peer_ids.is_empty() {
        peer_ids.push(state.local_peer_id.clone());
    }
    if layer_ranges.is_empty() {
        if let Some(total) = state.total_layers_hint {
            layer_ranges.push(LayerRange {
                start: 0,
                end: total,
            });
        }
    }
    let output_bytes =
        canonical_chat_output_bytes(Some(&completion.text), completion.tool_calls.as_deref());
    let receipt = InferenceReceipt {
        schema_version: INFERENCE_RECEIPT_SCHEMA_V1.to_string(),
        model_ref,
        weight_manifest_hash,
        peer_ids,
        layer_ranges,
        quant_mode: format!(
            "wire:{},kv:{}",
            completion.wire_quant, completion.kv_quant_mode
        ),
        speculative: completion.proposed_draft_tokens > 0
            || completion.accepted_draft_tokens > 0
            || completion.draft_steps > 0,
        rag_chunk_blake3: Vec::new(),
        caller_tenant: ctx.caller_tenant.clone(),
        task_id: task_id.to_string(),
        parent_task_id: ctx.parent_task_id.clone(),
        timestamp: unix_now_ms(),
        output_sha256: compute_output_sha256_hex(&output_bytes),
        eu_ai_act_art50: state
            .eu_ai_act_provenance
            .then(EuAiActProvenance::harmony_default),
    };
    match sign_receipt(state, receipt) {
        Ok(signed) => Some(signed),
        Err(e) => {
            warn!("failed to sign completion inference receipt: {e}");
            None
        }
    }
}

/// Build and sign a [`SignedInferenceReceipt`] for `/v1/rag/query` from pre-hashed chunk digests.
pub(super) fn build_rag_receipt(
    state: &HttpApiState,
    ctx: &ReceiptRequestContext,
    model: &str,
    task_id: &str,
    answer: Option<&str>,
    rag_chunk_blake3: Vec<String>,
    completion: Option<&CachedCompletion>,
) -> Option<SignedInferenceReceipt> {
    if !ctx.include_receipt {
        return None;
    }
    let model_ref = resolve_model_ref(state, model);
    let weight_manifest_hash = resolve_weight_manifest_hash(state, &model_ref);
    let (peer_ids, layer_ranges, quant_mode, speculative) = if let Some(c) = completion {
        let mut peers = Vec::with_capacity(c.stages.len().max(1));
        let mut ranges = Vec::with_capacity(c.stages.len().max(1));
        for s in &c.stages {
            peers.push(s.peer_id.clone());
            if let Some(r) = parse_layer_range(&s.layer_range) {
                ranges.push(r);
            }
        }
        if peers.is_empty() {
            peers.push(state.local_peer_id.clone());
        }
        (
            peers,
            ranges,
            format!("wire:{},kv:{}", c.wire_quant, c.kv_quant_mode),
            c.proposed_draft_tokens > 0 || c.accepted_draft_tokens > 0 || c.draft_steps > 0,
        )
    } else {
        (
            vec![state.local_peer_id.clone()],
            Vec::new(),
            format!(
                "wire:{},kv:{}",
                state.client_cfg.wire_quant_mode.canonical_wire_label(),
                state.client_cfg.kv_quant.as_str()
            ),
            false,
        )
    };
    let output_bytes = canonical_answer_output_bytes(answer);
    let receipt = InferenceReceipt {
        schema_version: INFERENCE_RECEIPT_SCHEMA_V1.to_string(),
        model_ref,
        weight_manifest_hash,
        peer_ids,
        layer_ranges,
        quant_mode,
        speculative,
        rag_chunk_blake3,
        caller_tenant: ctx.caller_tenant.clone(),
        task_id: task_id.to_string(),
        parent_task_id: ctx.parent_task_id.clone(),
        timestamp: unix_now_ms(),
        output_sha256: compute_output_sha256_hex(&output_bytes),
        eu_ai_act_art50: state
            .eu_ai_act_provenance
            .then(EuAiActProvenance::harmony_default),
    };
    match sign_receipt(state, receipt) {
        Ok(signed) => Some(signed),
        Err(e) => {
            warn!("failed to sign RAG inference receipt: {e}");
            None
        }
    }
}

/// Build and sign a [`SignedInferenceReceipt`] for `/v1/research/deep` from pre-hashed chunk digests.
pub(super) fn build_research_receipt(
    state: &HttpApiState,
    ctx: &ReceiptRequestContext,
    model: &str,
    task_id: &str,
    answer: &str,
    rag_chunk_blake3: Vec<String>,
    peers_used: &[String],
) -> Option<SignedInferenceReceipt> {
    if !ctx.include_receipt {
        return None;
    }
    let model_ref = resolve_model_ref(state, model);
    let weight_manifest_hash = resolve_weight_manifest_hash(state, &model_ref);
    let peer_ids = if peers_used.is_empty() {
        vec![state.local_peer_id.clone()]
    } else {
        peers_used.to_vec()
    };
    let output_bytes = canonical_answer_output_bytes(Some(answer));
    let receipt = InferenceReceipt {
        schema_version: INFERENCE_RECEIPT_SCHEMA_V1.to_string(),
        model_ref,
        weight_manifest_hash,
        peer_ids,
        layer_ranges: Vec::new(),
        quant_mode: format!(
            "wire:{},kv:{}",
            state.client_cfg.wire_quant_mode.canonical_wire_label(),
            state.client_cfg.kv_quant.as_str()
        ),
        speculative: false,
        rag_chunk_blake3,
        caller_tenant: ctx.caller_tenant.clone(),
        task_id: task_id.to_string(),
        parent_task_id: ctx.parent_task_id.clone(),
        timestamp: unix_now_ms(),
        output_sha256: compute_output_sha256_hex(&output_bytes),
        eu_ai_act_art50: state
            .eu_ai_act_provenance
            .then(EuAiActProvenance::harmony_default),
    };
    match sign_receipt(state, receipt) {
        Ok(signed) => Some(signed),
        Err(e) => {
            warn!("failed to sign deep research inference receipt: {e}");
            None
        }
    }
}

/// Insert `"inference_receipt"` into a JSON object when `receipt` is `Some`.
pub(super) fn attach_receipt_field(payload: &mut Value, receipt: Option<SignedInferenceReceipt>) {
    if let (Some(r), Some(obj)) = (receipt, payload.as_object_mut()) {
        if let Ok(val) = serde_json::to_value(r) {
            obj.insert("inference_receipt".to_string(), val);
        }
    }
}

#[cfg(test)]
#[path = "receipts_tests.rs"]
mod tests;
