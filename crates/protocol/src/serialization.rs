//! Deterministic binary wire framing for inter-node RPC.
//!
//! ```text
//! +----------------+-----------+-----------+------------------------+
//! | len: u32 (BE)  | version u8| type u8   | payload (bincode, LE)  |
//! +----------------+-----------+-----------+------------------------+
//!   len = 2 + payload.len()  (everything after the length prefix)
//! ```
//!
//! The payload uses `bincode` with fixed-width little-endian integers, so the
//! same message always encodes to the same bytes. No JSON is involved.
//! Frames larger than [`MAX_FRAME_LEN`] are rejected *before* any allocation
//! so a hostile length prefix cannot exhaust memory.

use crate::activation::{ActivationHeader, ACTIVATION_HEADER_BYTES};
use crate::messages::*;
use crate::{
    DraftId, EarlyExitDecision, GrammarConstraint, LayerRange, ProtocolError, Result,
    SequenceOffset, SessionId, SpeculativeBatch, TensorPayload, VerificationResult, WireDType,
};
use bincode::Options;
use bytes::{BufMut, Bytes, BytesMut};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

/// Current wire protocol version. Bump on any incompatible layout change.
pub const WIRE_VERSION: u8 = 5;
/// Size of the big-endian length prefix.
pub const LEN_PREFIX_BYTES: usize = 4;
/// Size of the version + message-type header that follows the prefix.
pub const HEADER_BYTES: usize = 2;
/// Maximum accepted frame body (header + payload) for admitted peers.
pub const MAX_FRAME_LEN: usize = 64 * 1024 * 1024;
/// Maximum accepted frame body (header + payload) before cluster admission (`32 KiB`).
pub const MAX_UNADMITTED_FRAME_LEN: usize = 32 * 1024;
/// Hard cap on draft tokens in a single `VerifyBatchRequestBin` frame.
pub const MAX_VERIFY_BATCH_TOKENS: usize = 64;

fn codec_with_limit(max_len: usize) -> impl Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_little_endian()
        .reject_trailing_bytes()
        .with_limit(max_len as u64)
}

fn codec() -> impl Options {
    codec_with_limit(MAX_FRAME_LEN)
}

fn de_with_limit<T: DeserializeOwned>(payload: &[u8], max_len: usize) -> Result<T> {
    codec_with_limit(max_len)
        .deserialize(payload)
        .map_err(|e| ProtocolError::Serialization(e.to_string()))
}

fn de_bin_ctrl_with_limit<T: DeserializeOwned>(
    tag: MessageType,
    payload: &[u8],
    max_len: usize,
) -> Result<T> {
    codec_with_limit(max_len).deserialize(payload).map_err(|e| {
        let msg = e.to_string();
        if msg.contains("Slice had bytes remaining after deserialization") {
            ProtocolError::Serialization(format!(
                "{msg} (message tag {tag:?}, wire_version={WIRE_VERSION}; peer binary may be running an older/newer build — rebuild both gateway and workers)"
            ))
        } else {
            ProtocolError::Serialization(msg)
        }
    })
}

fn ser_into<T: Serialize>(buf: &mut BytesMut, value: &T) -> Result<()> {
    let size = codec()
        .serialized_size(value)
        .map_err(|e| ProtocolError::Serialization(e.to_string()))? as usize;
    let body_len = HEADER_BYTES + size;
    if body_len > MAX_FRAME_LEN {
        return Err(ProtocolError::Frame(format!(
            "frame body {body_len} exceeds maximum {MAX_FRAME_LEN}"
        )));
    }
    buf.reserve(LEN_PREFIX_BYTES + body_len);
    buf.put_u32(body_len as u32);
    Ok(())
}

#[derive(Deserialize)]
struct LoadMetricsLegacyOwned {
    cpu_load_pct: f32,
    ram_used_mb: u32,
    active_sessions: u32,
    tokens_per_sec: f32,
    queue_depth: u32,
    rolling_tok_per_sec: f32,
    kv_compressed_bytes: u64,
    kv_fp16_equiv_bytes: u64,
    forward_steps_total: u64,
    tokens_processed_total: u64,
    kv_quant_mode: crate::KvQuantMode,
    kv_compression_ratio: f32,
    kv_saved_bytes: u64,
}

impl From<LoadMetricsLegacyOwned> for LoadMetrics {
    fn from(v: LoadMetricsLegacyOwned) -> Self {
        Self {
            cpu_load_pct: v.cpu_load_pct,
            ram_used_mb: v.ram_used_mb,
            active_sessions: v.active_sessions,
            tokens_per_sec: v.tokens_per_sec,
            queue_depth: v.queue_depth,
            rolling_tok_per_sec: v.rolling_tok_per_sec,
            kv_compressed_bytes: v.kv_compressed_bytes,
            kv_fp16_equiv_bytes: v.kv_fp16_equiv_bytes,
            forward_steps_total: v.forward_steps_total,
            tokens_processed_total: v.tokens_processed_total,
            kv_quant_mode: v.kv_quant_mode,
            kv_compression_ratio: v.kv_compression_ratio,
            kv_saved_bytes: v.kv_saved_bytes,
            process_rss_mb: 0,
            process_commit_mb: 0,
            host_ram_used_mb: 0,
        }
    }
}

#[derive(Deserialize)]
struct PeerRegisterLegacyOwned {
    capability: crate::PeerCapability,
    role: crate::NodeRole,
    load: LoadMetricsLegacyOwned,
    knowledge: Option<PublishCentroids>,
    admission: Option<AdmissionProof>,
    kv_prefix_bloom: Vec<u64>,
    kv_block_tokens: u16,
}

#[derive(Deserialize)]
struct PeerRegisterLegacyV2Owned {
    capability: crate::PeerCapability,
    role: crate::NodeRole,
    load: LoadMetricsLegacyOwned,
    knowledge: Option<PublishCentroids>,
    admission: Option<AdmissionProof>,
    kv_prefix_bloom: Vec<u64>,
    kv_block_tokens: u16,
    allocation_request: crate::AllocationRequest,
    hardware: Option<crate::WorkerHardwareTelemetry>,
    link_rtt_ms: Option<f32>,
}

#[derive(Deserialize)]
struct PeerRegisterLegacyV3Owned {
    capability: crate::PeerCapability,
    role: crate::NodeRole,
    load: LoadMetrics,
    knowledge: Option<PublishCentroids>,
    admission: Option<AdmissionProof>,
    kv_prefix_bloom: Vec<u64>,
    kv_block_tokens: u16,
    allocation_request: crate::AllocationRequest,
    hardware: Option<crate::WorkerHardwareTelemetry>,
    link_rtt_ms: Option<f32>,
}

#[derive(Deserialize)]
struct RegisterAckLegacyOwned {
    accepted: bool,
    reason: String,
    self_record: Option<crate::PeerRecord>,
    peers: Vec<crate::PeerRecord>,
}

#[derive(Deserialize)]
struct PeerHeartbeatLegacyOwned {
    capability: crate::PeerCapability,
    load: LoadMetricsLegacyOwned,
    kv_prefix_bloom: Vec<u64>,
    kv_block_tokens: u16,
}

#[derive(Deserialize)]
struct PeerHeartbeatLegacyV2Owned {
    capability: crate::PeerCapability,
    load: LoadMetricsLegacyOwned,
    kv_prefix_bloom: Vec<u64>,
    kv_block_tokens: u16,
    hardware: Option<crate::WorkerHardwareTelemetry>,
    link_rtt_ms: Option<f32>,
}

#[derive(Deserialize)]
struct GetClusterAssignmentRequestLegacyOwned {
    peer_id: crate::PeerId,
    allocation_request: crate::AllocationRequest,
    hardware: crate::WorkerHardwareTelemetry,
    link_rtt_ms: Option<f32>,
    total_layers_hint: Option<u16>,
    model_hash: Option<String>,
    currently_loaded_range: Option<LayerRange>,
}

#[derive(Deserialize)]
struct PeerLayerAssignmentLegacyOwned {
    peer_id: crate::PeerId,
    mode: crate::AssignmentMode,
    range: Option<LayerRange>,
    recommended_spillover: crate::SpilloverPolicy,
    recommended_ram_offload_mb: u64,
    standby_reason: Option<String>,
}

impl From<PeerLayerAssignmentLegacyOwned> for crate::PeerLayerAssignment {
    fn from(v: PeerLayerAssignmentLegacyOwned) -> Self {
        Self {
            peer_id: v.peer_id,
            mode: v.mode,
            range: v.range,
            recommended_spillover: v.recommended_spillover,
            recommended_ram_offload_mb: v.recommended_ram_offload_mb,
            standby_reason: v.standby_reason,
            standby_reason_code: None,
        }
    }
}

#[derive(Deserialize)]
struct ClusterAssignmentResponseLegacyOwned {
    gateway_boot_id: String,
    plan_epoch: u64,
    planner_state: crate::PlannerState,
    total_layers: u16,
    model_hash: String,
    assignment: Option<PeerLayerAssignmentLegacyOwned>,
    reason: String,
    retry_after_ms: u64,
    layer_overlaps: Vec<crate::LayerOverlap>,
}

#[derive(Deserialize)]
struct ClusterAssignmentResponseLegacyV2Owned {
    gateway_boot_id: String,
    plan_epoch: u64,
    planner_state: crate::PlannerState,
    total_layers: u16,
    model_hash: String,
    assignment: Option<crate::PeerLayerAssignment>,
    reason: String,
    retry_after_ms: u64,
    layer_overlaps: Vec<crate::LayerOverlap>,
    overlapping_layer_count: u16,
    objective: crate::AllocationObjective,
}

#[derive(Serialize)]
struct ForwardRequestControl<'a> {
    session_id: SessionId,
    sequence_offset: SequenceOffset,
    layer_range: LayerRange,
    remaining_hops: &'a [PipelineHop],
    verify_draft_tokens: &'a Option<Vec<u32>>,
    discard_output: bool,
    repetition_penalty: f32,
    penalty_tokens: &'a [u32],
    draft_id: Option<DraftId>,
    draft_probs: &'a [f32],
    adapter_id: &'a Option<String>,
    early_exit_threshold: f32,
    grammar: &'a Option<GrammarConstraint>,
    prompt_token_len: u32,
    wire_dtype: Option<WireDType>,
    scale_factors: &'a Option<Vec<f32>>,
    block_size: Option<u16>,
}

#[derive(Deserialize)]
struct ForwardRequestControlOwned {
    session_id: SessionId,
    sequence_offset: SequenceOffset,
    layer_range: LayerRange,
    remaining_hops: Vec<PipelineHop>,
    verify_draft_tokens: Option<Vec<u32>>,
    discard_output: bool,
    repetition_penalty: f32,
    penalty_tokens: Vec<u32>,
    draft_id: Option<DraftId>,
    draft_probs: Vec<f32>,
    adapter_id: Option<String>,
    early_exit_threshold: f32,
    grammar: Option<GrammarConstraint>,
    prompt_token_len: u32,
    wire_dtype: Option<WireDType>,
    scale_factors: Option<Vec<f32>>,
    block_size: Option<u16>,
}

#[derive(Serialize)]
struct ForwardRequestControlV5Ext<'a> {
    session_id: SessionId,
    sequence_offset: SequenceOffset,
    layer_range: LayerRange,
    remaining_hops: &'a [PipelineHop],
    verify_draft_tokens: &'a Option<Vec<u32>>,
    discard_output: bool,
    repetition_penalty: f32,
    penalty_tokens: &'a [u32],
    draft_id: Option<DraftId>,
    draft_probs: &'a [f32],
    adapter_id: &'a Option<String>,
    early_exit_threshold: f32,
    grammar: &'a Option<GrammarConstraint>,
    prompt_token_len: u32,
    wire_dtype: Option<WireDType>,
    scale_factors: &'a Option<Vec<f32>>,
    block_size: Option<u16>,
    terminal_sample: &'a Option<crate::TerminalSampleParams>,
}

#[derive(Deserialize)]
struct ForwardRequestControlV5ExtOwned {
    session_id: SessionId,
    sequence_offset: SequenceOffset,
    layer_range: LayerRange,
    remaining_hops: Vec<PipelineHop>,
    verify_draft_tokens: Option<Vec<u32>>,
    discard_output: bool,
    repetition_penalty: f32,
    penalty_tokens: Vec<u32>,
    draft_id: Option<DraftId>,
    draft_probs: Vec<f32>,
    adapter_id: Option<String>,
    early_exit_threshold: f32,
    grammar: Option<GrammarConstraint>,
    prompt_token_len: u32,
    wire_dtype: Option<WireDType>,
    scale_factors: Option<Vec<f32>>,
    block_size: Option<u16>,
    terminal_sample: Option<crate::TerminalSampleParams>,
}

#[derive(Serialize)]
struct ForwardResponseControl<'a> {
    session_id: SessionId,
    sequence_offset: SequenceOffset,
    layer_range: LayerRange,
    compute_micros: u64,
    verification: &'a Option<VerificationResult>,
    early_exit: Option<EarlyExitDecision>,
    stage_kv_stored_bytes: u64,
    stage_kv_fp16_bytes: u64,
    scale_factors: &'a Option<Vec<f32>>,
    block_size: Option<u16>,
}

#[derive(Deserialize)]
struct ForwardResponseControlOwned {
    session_id: SessionId,
    sequence_offset: SequenceOffset,
    layer_range: LayerRange,
    compute_micros: u64,
    verification: Option<VerificationResult>,
    early_exit: Option<EarlyExitDecision>,
    stage_kv_stored_bytes: u64,
    stage_kv_fp16_bytes: u64,
    scale_factors: Option<Vec<f32>>,
    block_size: Option<u16>,
}

#[derive(Serialize)]
struct StageHopTelemetryV5<'a> {
    peer_id: &'a crate::PeerId,
    layer_range: LayerRange,
    compute_micros: u64,
    downstream_network_micros: u64,
    outbound_wire_dtype: Option<WireDType>,
    outbound_wire_bytes: u64,
}

#[derive(Deserialize)]
struct StageHopTelemetryV5Owned {
    peer_id: crate::PeerId,
    layer_range: LayerRange,
    compute_micros: u64,
    downstream_network_micros: u64,
    outbound_wire_dtype: Option<WireDType>,
    outbound_wire_bytes: u64,
}

impl From<StageHopTelemetryV5Owned> for StageHopTelemetry {
    fn from(v: StageHopTelemetryV5Owned) -> Self {
        Self {
            peer_id: v.peer_id,
            layer_range: v.layer_range,
            compute_micros: v.compute_micros,
            downstream_network_micros: v.downstream_network_micros,
            outbound_wire_dtype: v.outbound_wire_dtype,
            outbound_wire_bytes: v.outbound_wire_bytes,
            retransmits: 0,
            loss_rate: 0.0,
            effective_mtu: 0,
            offload_h2d_ms: 0.0,
            ram_offloaded_layers: 0,
        }
    }
}

#[derive(Serialize)]
struct ForwardResponseControlV5Ext<'a> {
    session_id: SessionId,
    sequence_offset: SequenceOffset,
    layer_range: LayerRange,
    compute_micros: u64,
    verification: &'a Option<VerificationResult>,
    early_exit: Option<EarlyExitDecision>,
    stage_kv_stored_bytes: u64,
    stage_kv_fp16_bytes: u64,
    scale_factors: &'a Option<Vec<f32>>,
    block_size: Option<u16>,
    stage_telemetry: Vec<StageHopTelemetryV5<'a>>,
}

#[derive(Serialize)]
struct ForwardResponseControlV5Ext2<'a> {
    session_id: SessionId,
    sequence_offset: SequenceOffset,
    layer_range: LayerRange,
    compute_micros: u64,
    verification: &'a Option<VerificationResult>,
    early_exit: Option<EarlyExitDecision>,
    stage_kv_stored_bytes: u64,
    stage_kv_fp16_bytes: u64,
    scale_factors: &'a Option<Vec<f32>>,
    block_size: Option<u16>,
    stage_telemetry: &'a [StageHopTelemetry],
}

#[derive(Serialize)]
struct ForwardResponseControlV5Ext3<'a> {
    session_id: SessionId,
    sequence_offset: SequenceOffset,
    layer_range: LayerRange,
    compute_micros: u64,
    verification: &'a Option<VerificationResult>,
    early_exit: Option<EarlyExitDecision>,
    stage_kv_stored_bytes: u64,
    stage_kv_fp16_bytes: u64,
    scale_factors: &'a Option<Vec<f32>>,
    block_size: Option<u16>,
    stage_telemetry: &'a [StageHopTelemetry],
    moe_telemetry: Option<crate::moe::MoeTelemetrySnapshot>,
}

#[derive(Serialize)]
struct ForwardResponseControlV5Ext4<'a> {
    session_id: SessionId,
    sequence_offset: SequenceOffset,
    layer_range: LayerRange,
    compute_micros: u64,
    verification: &'a Option<VerificationResult>,
    early_exit: Option<EarlyExitDecision>,
    stage_kv_stored_bytes: u64,
    stage_kv_fp16_bytes: u64,
    scale_factors: &'a Option<Vec<f32>>,
    block_size: Option<u16>,
    stage_telemetry: &'a [StageHopTelemetry],
    moe_telemetry: Option<crate::moe::MoeTelemetrySnapshot>,
    terminal_logprobs: &'a [crate::TokenLogprob],
}

#[derive(Deserialize)]
struct ForwardResponseLegacyOwned {
    session_id: SessionId,
    sequence_offset: SequenceOffset,
    layer_range: LayerRange,
    activations: TensorPayload,
    compute_micros: u64,
    verification: Option<VerificationResult>,
    early_exit: Option<EarlyExitDecision>,
    stage_kv_stored_bytes: u64,
    stage_kv_fp16_bytes: u64,
}

#[derive(Deserialize)]
struct ForwardResponseControlV5ExtOwned {
    session_id: SessionId,
    sequence_offset: SequenceOffset,
    layer_range: LayerRange,
    compute_micros: u64,
    verification: Option<VerificationResult>,
    early_exit: Option<EarlyExitDecision>,
    stage_kv_stored_bytes: u64,
    stage_kv_fp16_bytes: u64,
    scale_factors: Option<Vec<f32>>,
    block_size: Option<u16>,
    stage_telemetry: Vec<StageHopTelemetryV5Owned>,
}

#[derive(Deserialize)]
struct ForwardResponseControlV5Ext2Owned {
    session_id: SessionId,
    sequence_offset: SequenceOffset,
    layer_range: LayerRange,
    compute_micros: u64,
    verification: Option<VerificationResult>,
    early_exit: Option<EarlyExitDecision>,
    stage_kv_stored_bytes: u64,
    stage_kv_fp16_bytes: u64,
    scale_factors: Option<Vec<f32>>,
    block_size: Option<u16>,
    stage_telemetry: Vec<StageHopTelemetry>,
}

#[derive(Deserialize)]
struct ForwardResponseControlV5Ext3Owned {
    session_id: SessionId,
    sequence_offset: SequenceOffset,
    layer_range: LayerRange,
    compute_micros: u64,
    verification: Option<VerificationResult>,
    early_exit: Option<EarlyExitDecision>,
    stage_kv_stored_bytes: u64,
    stage_kv_fp16_bytes: u64,
    scale_factors: Option<Vec<f32>>,
    block_size: Option<u16>,
    stage_telemetry: Vec<StageHopTelemetry>,
    moe_telemetry: Option<crate::moe::MoeTelemetrySnapshot>,
}

#[derive(Deserialize)]
struct ForwardResponseControlV5Ext4Owned {
    session_id: SessionId,
    sequence_offset: SequenceOffset,
    layer_range: LayerRange,
    compute_micros: u64,
    verification: Option<VerificationResult>,
    early_exit: Option<EarlyExitDecision>,
    stage_kv_stored_bytes: u64,
    stage_kv_fp16_bytes: u64,
    scale_factors: Option<Vec<f32>>,
    block_size: Option<u16>,
    stage_telemetry: Vec<StageHopTelemetry>,
    moe_telemetry: Option<crate::moe::MoeTelemetrySnapshot>,
    terminal_logprobs: Vec<crate::TokenLogprob>,
}

#[derive(Serialize)]
struct VerifyBatchRequestControl<'a> {
    batch: &'a SpeculativeBatch,
    repetition_penalty: f32,
    penalty_tokens: &'a [u32],
    adapter_id: &'a Option<String>,
    grammar: &'a Option<GrammarConstraint>,
    prompt_token_len: u32,
    scale_factors: &'a Option<Vec<f32>>,
    block_size: Option<u16>,
}

#[derive(Deserialize)]
struct VerifyBatchRequestControlOwned {
    batch: SpeculativeBatch,
    repetition_penalty: f32,
    penalty_tokens: Vec<u32>,
    adapter_id: Option<String>,
    grammar: Option<GrammarConstraint>,
    prompt_token_len: u32,
    scale_factors: Option<Vec<f32>>,
    block_size: Option<u16>,
}

fn encode_binary_activation_chunks<C: Serialize>(
    tag: MessageType,
    ctrl: &C,
    session_id: SessionId,
    activations: &TensorPayload,
) -> Result<Option<Vec<Bytes>>> {
    let Ok(hdr) = ActivationHeader::from_payload(session_id, activations) else {
        return Ok(None);
    };
    let ctrl_len = codec()
        .serialized_size(ctrl)
        .map_err(|e| ProtocolError::Serialization(e.to_string()))? as usize;
    let payload_len = activations.data.len();
    let body_len = HEADER_BYTES
        .checked_add(4)
        .and_then(|n| n.checked_add(ctrl_len))
        .and_then(|n| n.checked_add(ACTIVATION_HEADER_BYTES))
        .and_then(|n| n.checked_add(payload_len))
        .ok_or_else(|| ProtocolError::Frame("binary activation frame size overflow".into()))?;
    if body_len > MAX_FRAME_LEN {
        return Err(ProtocolError::Frame(format!(
            "frame body {body_len} exceeds maximum {MAX_FRAME_LEN}"
        )));
    }
    let head_cap = LEN_PREFIX_BYTES + HEADER_BYTES + 4 + ctrl_len + ACTIVATION_HEADER_BYTES;
    let mut head = BytesMut::with_capacity(head_cap);
    head.put_u32(body_len as u32);
    head.put_u8(WIRE_VERSION);
    head.put_u8(tag as u8);
    head.put_u32_le(ctrl_len as u32);
    codec()
        .serialize_into((&mut head).writer(), ctrl)
        .map_err(|e| ProtocolError::Serialization(e.to_string()))?;
    hdr.encode_into(&mut head);

    if payload_len == 0 {
        Ok(Some(vec![head.freeze()]))
    } else {
        Ok(Some(vec![head.freeze(), activations.data.clone()]))
    }
}

/// Encode `msg` into scatter/gather [`Bytes`] chunks ready for `quinn::SendStream::write_all_chunks`.
///
/// Hot-path activation messages (`ForwardRequest`, `ForwardResponse`, `VerifyBatchRequest`)
/// emit `[control_and_40B_header, raw_tensor_bytes]` without copying `TensorPayload.data`.
pub fn encode_frame_chunks(msg: &Message) -> Result<Vec<Bytes>> {
    match msg {
        Message::ForwardRequest(req) => {
            let (_, block_size) =
                crate::activation::WireTensorDType::from_data_type(&req.activations.dtype);
            let chunks = if req.terminal_sample.is_some() {
                let ctrl = ForwardRequestControlV5Ext {
                    session_id: req.session_id,
                    sequence_offset: req.sequence_offset,
                    layer_range: req.layer_range,
                    remaining_hops: &req.remaining_hops,
                    verify_draft_tokens: &req.verify_draft_tokens,
                    discard_output: req.discard_output,
                    repetition_penalty: req.repetition_penalty,
                    penalty_tokens: &req.penalty_tokens,
                    draft_id: req.draft_id,
                    draft_probs: &req.draft_probs,
                    adapter_id: &req.adapter_id,
                    early_exit_threshold: req.early_exit_threshold,
                    grammar: &req.grammar,
                    prompt_token_len: req.prompt_token_len,
                    wire_dtype: req.wire_dtype,
                    scale_factors: &req.activations.scale_factors,
                    block_size,
                    terminal_sample: &req.terminal_sample,
                };
                encode_binary_activation_chunks(
                    MessageType::ForwardRequestBin,
                    &ctrl,
                    req.session_id,
                    &req.activations,
                )?
            } else {
                let ctrl = ForwardRequestControl {
                    session_id: req.session_id,
                    sequence_offset: req.sequence_offset,
                    layer_range: req.layer_range,
                    remaining_hops: &req.remaining_hops,
                    verify_draft_tokens: &req.verify_draft_tokens,
                    discard_output: req.discard_output,
                    repetition_penalty: req.repetition_penalty,
                    penalty_tokens: &req.penalty_tokens,
                    draft_id: req.draft_id,
                    draft_probs: &req.draft_probs,
                    adapter_id: &req.adapter_id,
                    early_exit_threshold: req.early_exit_threshold,
                    grammar: &req.grammar,
                    prompt_token_len: req.prompt_token_len,
                    wire_dtype: req.wire_dtype,
                    scale_factors: &req.activations.scale_factors,
                    block_size,
                };
                encode_binary_activation_chunks(
                    MessageType::ForwardRequestBin,
                    &ctrl,
                    req.session_id,
                    &req.activations,
                )?
            };
            if let Some(chunks) = chunks {
                return Ok(chunks);
            }
        }
        Message::ForwardResponse(resp) => {
            let (_, block_size) =
                crate::activation::WireTensorDType::from_data_type(&resp.activations.dtype);
            let chunks = if !resp.terminal_logprobs.is_empty() {
                let ctrl = ForwardResponseControlV5Ext4 {
                    session_id: resp.session_id,
                    sequence_offset: resp.sequence_offset,
                    layer_range: resp.layer_range,
                    compute_micros: resp.compute_micros,
                    verification: &resp.verification,
                    early_exit: resp.early_exit,
                    stage_kv_stored_bytes: resp.stage_kv_stored_bytes,
                    stage_kv_fp16_bytes: resp.stage_kv_fp16_bytes,
                    scale_factors: &resp.activations.scale_factors,
                    block_size,
                    stage_telemetry: &resp.stage_telemetry,
                    moe_telemetry: resp.moe_telemetry,
                    terminal_logprobs: &resp.terminal_logprobs,
                };
                encode_binary_activation_chunks(
                    MessageType::ForwardResponseBin,
                    &ctrl,
                    resp.session_id,
                    &resp.activations,
                )?
            } else if resp.stage_telemetry.is_empty() {
                let ctrl = ForwardResponseControl {
                    session_id: resp.session_id,
                    sequence_offset: resp.sequence_offset,
                    layer_range: resp.layer_range,
                    compute_micros: resp.compute_micros,
                    verification: &resp.verification,
                    early_exit: resp.early_exit,
                    stage_kv_stored_bytes: resp.stage_kv_stored_bytes,
                    stage_kv_fp16_bytes: resp.stage_kv_fp16_bytes,
                    scale_factors: &resp.activations.scale_factors,
                    block_size,
                };
                encode_binary_activation_chunks(
                    MessageType::ForwardResponseBin,
                    &ctrl,
                    resp.session_id,
                    &resp.activations,
                )?
            } else if resp.moe_telemetry.is_some() {
                let ctrl = ForwardResponseControlV5Ext3 {
                    session_id: resp.session_id,
                    sequence_offset: resp.sequence_offset,
                    layer_range: resp.layer_range,
                    compute_micros: resp.compute_micros,
                    verification: &resp.verification,
                    early_exit: resp.early_exit,
                    stage_kv_stored_bytes: resp.stage_kv_stored_bytes,
                    stage_kv_fp16_bytes: resp.stage_kv_fp16_bytes,
                    scale_factors: &resp.activations.scale_factors,
                    block_size,
                    stage_telemetry: &resp.stage_telemetry,
                    moe_telemetry: resp.moe_telemetry,
                };
                encode_binary_activation_chunks(
                    MessageType::ForwardResponseBin,
                    &ctrl,
                    resp.session_id,
                    &resp.activations,
                )?
            } else if resp.stage_telemetry.iter().any(|s| {
                s.retransmits != 0
                    || s.loss_rate != 0.0
                    || s.effective_mtu != 0
                    || s.offload_h2d_ms != 0.0
                    || s.ram_offloaded_layers != 0
            }) {
                let ctrl = ForwardResponseControlV5Ext2 {
                    session_id: resp.session_id,
                    sequence_offset: resp.sequence_offset,
                    layer_range: resp.layer_range,
                    compute_micros: resp.compute_micros,
                    verification: &resp.verification,
                    early_exit: resp.early_exit,
                    stage_kv_stored_bytes: resp.stage_kv_stored_bytes,
                    stage_kv_fp16_bytes: resp.stage_kv_fp16_bytes,
                    scale_factors: &resp.activations.scale_factors,
                    block_size,
                    stage_telemetry: &resp.stage_telemetry,
                };
                encode_binary_activation_chunks(
                    MessageType::ForwardResponseBin,
                    &ctrl,
                    resp.session_id,
                    &resp.activations,
                )?
            } else {
                let v5_hops: Vec<StageHopTelemetryV5<'_>> = resp
                    .stage_telemetry
                    .iter()
                    .map(|s| StageHopTelemetryV5 {
                        peer_id: &s.peer_id,
                        layer_range: s.layer_range,
                        compute_micros: s.compute_micros,
                        downstream_network_micros: s.downstream_network_micros,
                        outbound_wire_dtype: s.outbound_wire_dtype,
                        outbound_wire_bytes: s.outbound_wire_bytes,
                    })
                    .collect();
                let ctrl = ForwardResponseControlV5Ext {
                    session_id: resp.session_id,
                    sequence_offset: resp.sequence_offset,
                    layer_range: resp.layer_range,
                    compute_micros: resp.compute_micros,
                    verification: &resp.verification,
                    early_exit: resp.early_exit,
                    stage_kv_stored_bytes: resp.stage_kv_stored_bytes,
                    stage_kv_fp16_bytes: resp.stage_kv_fp16_bytes,
                    scale_factors: &resp.activations.scale_factors,
                    block_size,
                    stage_telemetry: v5_hops,
                };
                encode_binary_activation_chunks(
                    MessageType::ForwardResponseBin,
                    &ctrl,
                    resp.session_id,
                    &resp.activations,
                )?
            };
            if let Some(chunks) = chunks {
                return Ok(chunks);
            }
        }
        Message::VerifyBatchRequest(req) => {
            let (_, block_size) =
                crate::activation::WireTensorDType::from_data_type(&req.activations.dtype);
            let ctrl = VerifyBatchRequestControl {
                batch: &req.batch,
                repetition_penalty: req.repetition_penalty,
                penalty_tokens: &req.penalty_tokens,
                adapter_id: &req.adapter_id,
                grammar: &req.grammar,
                prompt_token_len: req.prompt_token_len,
                scale_factors: &req.activations.scale_factors,
                block_size,
            };
            if let Some(chunks) = encode_binary_activation_chunks(
                MessageType::VerifyBatchRequestBin,
                &ctrl,
                req.batch.session_id,
                &req.activations,
            )? {
                return Ok(chunks);
            }
        }
        _ => {}
    }

    Ok(vec![encode_bincode_frame_bytes(msg)?])
}

/// Encode `msg` directly into a single pre-sized [`Bytes`] buffer (zero intermediate `Vec<u8>` copy).
pub fn encode_frame_bytes(msg: &Message) -> Result<Bytes> {
    let chunks = encode_frame_chunks(msg)?;
    if chunks.len() == 1 {
        return Ok(chunks.into_iter().next().unwrap_or_default());
    }
    let total_len: usize = chunks.iter().map(Bytes::len).sum();
    let mut out = BytesMut::with_capacity(total_len);
    for chunk in chunks {
        out.extend_from_slice(&chunk);
    }
    Ok(out.freeze())
}

fn encode_bincode_frame_bytes(msg: &Message) -> Result<Bytes> {
    let mut buf = BytesMut::new();

    macro_rules! encode_into {
        ($m:expr) => {{
            ser_into(&mut buf, $m)?;
            buf.put_u8(WIRE_VERSION);
            buf.put_u8(msg.message_type() as u8);
            codec()
                .serialize_into((&mut buf).writer(), $m)
                .map_err(|e| ProtocolError::Serialization(e.to_string()))?;
        }};
    }

    match msg {
        Message::PeerRegister(m) => encode_into!(m),
        Message::RegisterAck(m) => encode_into!(m),
        Message::PeerHeartbeat(m) => encode_into!(m),
        Message::Ping(m) => encode_into!(m),
        Message::Pong(m) => encode_into!(m),
        Message::ClaimLayersRequest(m) => encode_into!(m),
        Message::ClaimLayersResponse(m) => encode_into!(m),
        Message::PeerDirectorySync(m) => encode_into!(m),
        Message::PublishCentroids(m) => encode_into!(m),
        Message::ForwardRequest(m) => encode_into!(m),
        Message::ForwardResponse(m) => encode_into!(m),
        Message::VerifyBatchRequest(m) => encode_into!(m),
        Message::VerifyBatchResponse(m) => encode_into!(m),
        Message::EvictCacheRequest(m) => encode_into!(m),
        Message::Ack(m) => encode_into!(m),
        Message::RagQueryRequest(m) => encode_into!(m),
        Message::RagQueryResponse(m) => encode_into!(m),
        Message::SubQueryRequest(m) => encode_into!(m),
        Message::SubQueryResponse(m) => encode_into!(m),
        Message::CancelSessionRequest(m) => encode_into!(m),
        Message::ExportKvSnapshotRequest(m) => encode_into!(m),
        Message::ExportKvSnapshotResponse(m) => encode_into!(m),
        Message::ImportKvSnapshotRequest(m) => encode_into!(m),
        Message::DiscoDraftRequest(m) => encode_into!(m),
        Message::DiscoVerifyResponse(m) => encode_into!(m),
        Message::DiscoCommitRequest(m) => encode_into!(m),
        Message::AdapterManifestRequest(m) => encode_into!(m),
        Message::AdapterManifestResponse(m) => encode_into!(m),
        Message::AdapterChunkRequest(m) => encode_into!(m),
        Message::AdapterChunkResponse(m) => encode_into!(m),
        Message::ShardManifestRequest(m) => encode_into!(m),
        Message::ShardManifestResponse(m) => encode_into!(m),
        Message::ShardChunkRequest(m) => encode_into!(m),
        Message::ShardChunkResponse(m) => encode_into!(m),
        Message::RagIngestRequest(m) => encode_into!(m),
        Message::RagIngestResponse(m) => encode_into!(m),
        Message::RagDocListRequest(m) => encode_into!(m),
        Message::RagDocListResponse(m) => encode_into!(m),
        Message::RagDocDeleteRequest(m) => encode_into!(m),
        Message::RagDocDeleteResponse(m) => encode_into!(m),
        Message::SplitSliceRequest(m) => encode_into!(m),
        Message::SplitSliceResponse(m) => encode_into!(m),
        Message::GetClusterAssignmentRequest(m) => encode_into!(m),
        Message::ClusterAssignmentResponse(m) => encode_into!(m),
        Message::Error(m) => encode_into!(m),
    }

    Ok(buf.freeze())
}

/// Encode `msg` into a complete frame (length prefix included).
pub fn encode_frame(msg: &Message) -> Result<Vec<u8>> {
    Ok(encode_frame_bytes(msg)?.into())
}

/// Validate a length prefix against an explicit body cap and return the body length to read next.
pub fn parse_frame_len_with_limit(prefix: [u8; LEN_PREFIX_BYTES], max_len: usize) -> Result<usize> {
    let effective_max = max_len.min(MAX_FRAME_LEN);
    let len = u32::from_be_bytes(prefix) as usize;
    if len < HEADER_BYTES {
        return Err(ProtocolError::Frame(format!(
            "frame body {len} shorter than {HEADER_BYTES}-byte header"
        )));
    }
    if len > effective_max {
        return Err(ProtocolError::Frame(format!(
            "frame body {len} exceeds maximum {effective_max}"
        )));
    }
    Ok(len)
}

/// Validate a length prefix and return the body length to read next.
pub fn parse_frame_len(prefix: [u8; LEN_PREFIX_BYTES]) -> Result<usize> {
    parse_frame_len_with_limit(prefix, MAX_FRAME_LEN)
}

fn decode_binary_activation_parts(body: &Bytes) -> Result<(usize, ActivationHeader, Bytes)> {
    if body.len() < HEADER_BYTES + 4 + ACTIVATION_HEADER_BYTES {
        return Err(ProtocolError::Frame(
            "truncated binary activation frame header".into(),
        ));
    }
    let ctrl_len = u32::from_le_bytes([body[2], body[3], body[4], body[5]]) as usize;
    let hdr_start = HEADER_BYTES
        .checked_add(4)
        .and_then(|n| n.checked_add(ctrl_len))
        .ok_or_else(|| ProtocolError::Frame("binary activation control length overflow".into()))?;
    let payload_start = hdr_start
        .checked_add(ACTIVATION_HEADER_BYTES)
        .ok_or_else(|| ProtocolError::Frame("binary activation header length overflow".into()))?;
    if payload_start > body.len() {
        return Err(ProtocolError::Frame(
            "truncated binary activation control or 40B header".into(),
        ));
    }
    let hdr = ActivationHeader::decode(&body[hdr_start..payload_start])?;
    let expected_end = payload_start
        .checked_add(hdr.payload_len as usize)
        .ok_or_else(|| ProtocolError::Frame("binary activation frame length overflow".into()))?;
    if expected_end != body.len() {
        return Err(ProtocolError::Frame(format!(
            "binary activation frame length {} does not match expected {expected_end}",
            body.len()
        )));
    }
    // O(1) zero-copy view into the received Bytes frame.
    let raw_data = body.slice(payload_start..expected_end);
    let data = if hdr.dtype == crate::activation::WireTensorDType::Int8PerToken
        && (hdr.flags & crate::activation::FLAG_QUANT_INT8) == 0
    {
        let shape = hdr.shape_vec();
        let total = crate::activation::checked_tensor_elements(&shape)?;
        let hidden_dim = shape.last().copied().unwrap_or(0) as usize;
        let rows = if shape.len() >= 2 && hidden_dim > 0 {
            total / hidden_dim
        } else if hidden_dim > 0 {
            1
        } else {
            0
        };
        crate::activation::reinterleave_legacy_planar_int8(&raw_data, rows, hidden_dim)?
    } else {
        raw_data
    };
    Ok((HEADER_BYTES + 4 + ctrl_len, hdr, data))
}

/// Decode a frame body from an owned [`Bytes`] buffer (zero-copy slice for tags `51..=53`),
/// enforcing `max_len` on both frame size and `bincode` pre-allocation limits.
pub fn decode_frame_body_bytes_with_limit(body: Bytes, max_len: usize) -> Result<Message> {
    let effective_max = max_len.min(MAX_FRAME_LEN);
    if body.len() > effective_max {
        return Err(ProtocolError::Frame(format!(
            "frame body {} exceeds maximum {effective_max}",
            body.len()
        )));
    }
    if body.len() < HEADER_BYTES {
        return Err(ProtocolError::Frame("truncated frame header".into()));
    }
    let (version, tag) = (body[0], body[1]);
    if version != WIRE_VERSION {
        return Err(ProtocolError::Frame(format!(
            "unsupported wire version {version} (expected {WIRE_VERSION})"
        )));
    }
    let kind = MessageType::from_u8(tag)
        .ok_or_else(|| ProtocolError::Frame(format!("unknown message type tag {tag}")))?;

    match kind {
        MessageType::ForwardRequestBin => {
            let (ctrl_end, hdr, data) = decode_binary_activation_parts(&body)?;
            let ctrl_slice = &body[HEADER_BYTES + 4..ctrl_end];
            let ctrl = if let Ok(ext) =
                de_with_limit::<ForwardRequestControlV5ExtOwned>(ctrl_slice, effective_max)
            {
                ext
            } else {
                let legacy: ForwardRequestControlOwned = de_bin_ctrl_with_limit(
                    MessageType::ForwardRequestBin,
                    ctrl_slice,
                    effective_max,
                )?;
                ForwardRequestControlV5ExtOwned {
                    session_id: legacy.session_id,
                    sequence_offset: legacy.sequence_offset,
                    layer_range: legacy.layer_range,
                    remaining_hops: legacy.remaining_hops,
                    verify_draft_tokens: legacy.verify_draft_tokens,
                    discard_output: legacy.discard_output,
                    repetition_penalty: legacy.repetition_penalty,
                    penalty_tokens: legacy.penalty_tokens,
                    draft_id: legacy.draft_id,
                    draft_probs: legacy.draft_probs,
                    adapter_id: legacy.adapter_id,
                    early_exit_threshold: legacy.early_exit_threshold,
                    grammar: legacy.grammar,
                    prompt_token_len: legacy.prompt_token_len,
                    wire_dtype: legacy.wire_dtype,
                    scale_factors: legacy.scale_factors,
                    block_size: legacy.block_size,
                    terminal_sample: None,
                }
            };
            let dtype = hdr.dtype.to_data_type(ctrl.block_size)?;
            let activations = TensorPayload {
                shape: hdr.shape_vec(),
                dtype,
                data,
                scale_factors: ctrl.scale_factors,
                sequence_offset: hdr.seq_pos,
            };
            Ok(Message::ForwardRequest(ForwardRequest {
                session_id: ctrl.session_id,
                sequence_offset: ctrl.sequence_offset,
                layer_range: ctrl.layer_range,
                activations,
                remaining_hops: ctrl.remaining_hops,
                verify_draft_tokens: ctrl.verify_draft_tokens,
                discard_output: ctrl.discard_output,
                repetition_penalty: ctrl.repetition_penalty,
                penalty_tokens: ctrl.penalty_tokens,
                draft_id: ctrl.draft_id,
                draft_probs: ctrl.draft_probs,
                adapter_id: ctrl.adapter_id,
                early_exit_threshold: ctrl.early_exit_threshold,
                grammar: ctrl.grammar,
                prompt_token_len: ctrl.prompt_token_len,
                wire_dtype: ctrl.wire_dtype,
                terminal_sample: ctrl.terminal_sample,
            }))
        }
        MessageType::ForwardResponseBin => {
            let (ctrl_end, hdr, data) = decode_binary_activation_parts(&body)?;
            let ctrl_slice = &body[HEADER_BYTES + 4..ctrl_end];
            let (
                session_id,
                sequence_offset,
                layer_range,
                compute_micros,
                verification,
                early_exit,
                stage_kv_stored_bytes,
                stage_kv_fp16_bytes,
                scale_factors,
                block_size,
                stage_telemetry,
                moe_telemetry,
                terminal_logprobs,
            ) = if let Ok(ext4) =
                de_with_limit::<ForwardResponseControlV5Ext4Owned>(ctrl_slice, effective_max)
            {
                (
                    ext4.session_id,
                    ext4.sequence_offset,
                    ext4.layer_range,
                    ext4.compute_micros,
                    ext4.verification,
                    ext4.early_exit,
                    ext4.stage_kv_stored_bytes,
                    ext4.stage_kv_fp16_bytes,
                    ext4.scale_factors,
                    ext4.block_size,
                    ext4.stage_telemetry,
                    ext4.moe_telemetry,
                    ext4.terminal_logprobs,
                )
            } else if let Ok(ext3) =
                de_with_limit::<ForwardResponseControlV5Ext3Owned>(ctrl_slice, effective_max)
            {
                (
                    ext3.session_id,
                    ext3.sequence_offset,
                    ext3.layer_range,
                    ext3.compute_micros,
                    ext3.verification,
                    ext3.early_exit,
                    ext3.stage_kv_stored_bytes,
                    ext3.stage_kv_fp16_bytes,
                    ext3.scale_factors,
                    ext3.block_size,
                    ext3.stage_telemetry,
                    ext3.moe_telemetry,
                    Vec::new(),
                )
            } else if let Ok(ext2) =
                de_with_limit::<ForwardResponseControlV5Ext2Owned>(ctrl_slice, effective_max)
            {
                (
                    ext2.session_id,
                    ext2.sequence_offset,
                    ext2.layer_range,
                    ext2.compute_micros,
                    ext2.verification,
                    ext2.early_exit,
                    ext2.stage_kv_stored_bytes,
                    ext2.stage_kv_fp16_bytes,
                    ext2.scale_factors,
                    ext2.block_size,
                    ext2.stage_telemetry,
                    None,
                    Vec::new(),
                )
            } else if let Ok(ext) =
                de_with_limit::<ForwardResponseControlV5ExtOwned>(ctrl_slice, effective_max)
            {
                (
                    ext.session_id,
                    ext.sequence_offset,
                    ext.layer_range,
                    ext.compute_micros,
                    ext.verification,
                    ext.early_exit,
                    ext.stage_kv_stored_bytes,
                    ext.stage_kv_fp16_bytes,
                    ext.scale_factors,
                    ext.block_size,
                    ext.stage_telemetry.into_iter().map(Into::into).collect(),
                    None,
                    Vec::new(),
                )
            } else {
                let legacy: ForwardResponseControlOwned = de_bin_ctrl_with_limit(
                    MessageType::ForwardResponseBin,
                    ctrl_slice,
                    effective_max,
                )?;
                (
                    legacy.session_id,
                    legacy.sequence_offset,
                    legacy.layer_range,
                    legacy.compute_micros,
                    legacy.verification,
                    legacy.early_exit,
                    legacy.stage_kv_stored_bytes,
                    legacy.stage_kv_fp16_bytes,
                    legacy.scale_factors,
                    legacy.block_size,
                    Vec::new(),
                    None,
                    Vec::new(),
                )
            };
            let dtype = hdr.dtype.to_data_type(block_size)?;
            let activations = TensorPayload {
                shape: hdr.shape_vec(),
                dtype,
                data,
                scale_factors,
                sequence_offset: hdr.seq_pos,
            };
            Ok(Message::ForwardResponse(ForwardResponse {
                session_id,
                sequence_offset,
                layer_range,
                activations,
                compute_micros,
                verification,
                early_exit,
                stage_kv_stored_bytes,
                stage_kv_fp16_bytes,
                stage_telemetry,
                moe_telemetry,
                terminal_logprobs,
            }))
        }
        MessageType::VerifyBatchRequestBin => {
            let (ctrl_end, hdr, data) = decode_binary_activation_parts(&body)?;
            let ctrl: VerifyBatchRequestControlOwned = de_bin_ctrl_with_limit(
                MessageType::VerifyBatchRequestBin,
                &body[HEADER_BYTES + 4..ctrl_end],
                effective_max,
            )?;
            if ctrl.batch.tokens.is_empty() || ctrl.batch.tokens.len() > MAX_VERIFY_BATCH_TOKENS {
                return Err(ProtocolError::Frame(format!(
                    "VerifyBatchRequestBin batch length {} outside 1..={MAX_VERIFY_BATCH_TOKENS}",
                    ctrl.batch.tokens.len()
                )));
            }
            let shape = hdr.shape_vec();
            let _ = crate::activation::checked_tensor_elements(&shape)?;
            let seq_len = shape.get(1).copied().unwrap_or(0);
            if ctrl.batch.sequence_offset.checked_add(seq_len).is_none() {
                return Err(ProtocolError::Frame(
                    "VerifyBatchRequestBin sequence_offset + seq_len overflows u32".into(),
                ));
            }
            let dtype = hdr.dtype.to_data_type(ctrl.block_size)?;
            let activations = TensorPayload {
                shape,
                dtype,
                data,
                scale_factors: ctrl.scale_factors,
                sequence_offset: hdr.seq_pos,
            };
            Ok(Message::VerifyBatchRequest(VerifyBatchRequest {
                batch: ctrl.batch,
                activations,
                repetition_penalty: ctrl.repetition_penalty,
                penalty_tokens: ctrl.penalty_tokens,
                adapter_id: ctrl.adapter_id,
                grammar: ctrl.grammar,
                prompt_token_len: ctrl.prompt_token_len,
            }))
        }
        _ => decode_frame_body_with_limit(&body, effective_max),
    }
}

/// Decode a frame body from an owned [`Bytes`] buffer (zero-copy slice for tags `51..=53`).
pub fn decode_frame_body_bytes(body: Bytes) -> Result<Message> {
    decode_frame_body_bytes_with_limit(body, MAX_FRAME_LEN)
}

/// Decode a frame body (the bytes after the length prefix), enforcing `max_len`
/// on both frame size and `bincode` pre-allocation limits.
pub fn decode_frame_body_with_limit(body: &[u8], max_len: usize) -> Result<Message> {
    let effective_max = max_len.min(MAX_FRAME_LEN);
    if body.len() > effective_max {
        return Err(ProtocolError::Frame(format!(
            "frame body {} exceeds maximum {effective_max}",
            body.len()
        )));
    }
    if body.len() < HEADER_BYTES {
        return Err(ProtocolError::Frame("truncated frame header".into()));
    }
    let (version, tag, payload) = (body[0], body[1], &body[HEADER_BYTES..]);
    if version != WIRE_VERSION {
        return Err(ProtocolError::Frame(format!(
            "unsupported wire version {version} (expected {WIRE_VERSION})"
        )));
    }
    let kind = MessageType::from_u8(tag)
        .ok_or_else(|| ProtocolError::Frame(format!("unknown message type tag {tag}")))?;

    macro_rules! de {
        ($bytes:expr) => {
            de_with_limit($bytes, effective_max)
        };
    }

    Ok(match kind {
        MessageType::PeerRegister => {
            if let Ok(reg) = de_with_limit::<PeerRegister>(payload, effective_max) {
                Message::PeerRegister(reg)
            } else if let Ok(v3) =
                de_with_limit::<PeerRegisterLegacyV3Owned>(payload, effective_max)
            {
                Message::PeerRegister(PeerRegister {
                    capability: v3.capability,
                    role: v3.role,
                    load: v3.load,
                    knowledge: v3.knowledge,
                    admission: v3.admission,
                    kv_prefix_bloom: v3.kv_prefix_bloom,
                    kv_block_tokens: v3.kv_block_tokens,
                    allocation_request: v3.allocation_request,
                    hardware: v3.hardware,
                    link_rtt_ms: v3.link_rtt_ms,
                    wire_quant: None,
                })
            } else if let Ok(v2) =
                de_with_limit::<PeerRegisterLegacyV2Owned>(payload, effective_max)
            {
                Message::PeerRegister(PeerRegister {
                    capability: v2.capability,
                    role: v2.role,
                    load: v2.load.into(),
                    knowledge: v2.knowledge,
                    admission: v2.admission,
                    kv_prefix_bloom: v2.kv_prefix_bloom,
                    kv_block_tokens: v2.kv_block_tokens,
                    allocation_request: v2.allocation_request,
                    hardware: v2.hardware,
                    link_rtt_ms: v2.link_rtt_ms,
                    wire_quant: None,
                })
            } else {
                let legacy: PeerRegisterLegacyOwned =
                    de_bin_ctrl_with_limit(MessageType::PeerRegister, payload, effective_max)?;
                Message::PeerRegister(PeerRegister {
                    capability: legacy.capability,
                    role: legacy.role,
                    load: legacy.load.into(),
                    knowledge: legacy.knowledge,
                    admission: legacy.admission,
                    kv_prefix_bloom: legacy.kv_prefix_bloom,
                    kv_block_tokens: legacy.kv_block_tokens,
                    allocation_request: crate::AllocationRequest::Auto,
                    hardware: None,
                    link_rtt_ms: None,
                    wire_quant: None,
                })
            }
        }
        MessageType::RegisterAck => {
            if let Ok(ack) = de_with_limit::<RegisterAck>(payload, effective_max) {
                Message::RegisterAck(ack)
            } else {
                let legacy: RegisterAckLegacyOwned =
                    de_bin_ctrl_with_limit(MessageType::RegisterAck, payload, effective_max)?;
                Message::RegisterAck(RegisterAck {
                    accepted: legacy.accepted,
                    reason: legacy.reason,
                    self_record: legacy.self_record,
                    peers: legacy.peers,
                    wire_quant: None,
                })
            }
        }
        MessageType::PeerHeartbeat => {
            if let Ok(hb) = de_with_limit::<PeerHeartbeat>(payload, effective_max) {
                Message::PeerHeartbeat(hb)
            } else if let Ok(v2) =
                de_with_limit::<PeerHeartbeatLegacyV2Owned>(payload, effective_max)
            {
                Message::PeerHeartbeat(PeerHeartbeat {
                    capability: v2.capability,
                    load: v2.load.into(),
                    kv_prefix_bloom: v2.kv_prefix_bloom,
                    kv_block_tokens: v2.kv_block_tokens,
                    hardware: v2.hardware,
                    link_rtt_ms: v2.link_rtt_ms,
                })
            } else {
                let legacy: PeerHeartbeatLegacyOwned =
                    de_bin_ctrl_with_limit(MessageType::PeerHeartbeat, payload, effective_max)?;
                Message::PeerHeartbeat(PeerHeartbeat {
                    capability: legacy.capability,
                    load: legacy.load.into(),
                    kv_prefix_bloom: legacy.kv_prefix_bloom,
                    kv_block_tokens: legacy.kv_block_tokens,
                    hardware: None,
                    link_rtt_ms: None,
                })
            }
        }
        MessageType::Ping => Message::Ping(de!(payload)?),
        MessageType::Pong => Message::Pong(de!(payload)?),
        MessageType::ClaimLayersRequest => Message::ClaimLayersRequest(de!(payload)?),
        MessageType::ClaimLayersResponse => Message::ClaimLayersResponse(de!(payload)?),
        MessageType::PeerDirectorySync => Message::PeerDirectorySync(de!(payload)?),
        MessageType::PublishCentroids => Message::PublishCentroids(de!(payload)?),
        MessageType::ForwardRequest => Message::ForwardRequest(de!(payload)?),
        MessageType::ForwardResponse => {
            if let Ok(resp) = de_with_limit::<ForwardResponse>(payload, effective_max) {
                Message::ForwardResponse(resp)
            } else {
                let legacy: ForwardResponseLegacyOwned =
                    de_bin_ctrl_with_limit(MessageType::ForwardResponse, payload, effective_max)?;
                Message::ForwardResponse(ForwardResponse {
                    session_id: legacy.session_id,
                    sequence_offset: legacy.sequence_offset,
                    layer_range: legacy.layer_range,
                    activations: legacy.activations,
                    compute_micros: legacy.compute_micros,
                    verification: legacy.verification,
                    early_exit: legacy.early_exit,
                    stage_kv_stored_bytes: legacy.stage_kv_stored_bytes,
                    stage_kv_fp16_bytes: legacy.stage_kv_fp16_bytes,
                    stage_telemetry: Vec::new(),
                    moe_telemetry: None,
                    terminal_logprobs: Vec::new(),
                })
            }
        }
        MessageType::VerifyBatchRequest => Message::VerifyBatchRequest(de!(payload)?),
        MessageType::VerifyBatchResponse => Message::VerifyBatchResponse(de!(payload)?),
        MessageType::EvictCacheRequest => Message::EvictCacheRequest(de!(payload)?),
        MessageType::Ack => Message::Ack(de!(payload)?),
        MessageType::RagQueryRequest => Message::RagQueryRequest(de!(payload)?),
        MessageType::RagQueryResponse => Message::RagQueryResponse(de!(payload)?),
        MessageType::SubQueryRequest => Message::SubQueryRequest(de!(payload)?),
        MessageType::SubQueryResponse => Message::SubQueryResponse(de!(payload)?),
        MessageType::CancelSessionRequest => Message::CancelSessionRequest(de!(payload)?),
        MessageType::ExportKvSnapshotRequest => Message::ExportKvSnapshotRequest(de!(payload)?),
        MessageType::ExportKvSnapshotResponse => Message::ExportKvSnapshotResponse(de!(payload)?),
        MessageType::ImportKvSnapshotRequest => Message::ImportKvSnapshotRequest(de!(payload)?),
        MessageType::DiscoDraftRequest => Message::DiscoDraftRequest(de!(payload)?),
        MessageType::DiscoVerifyResponse => Message::DiscoVerifyResponse(de!(payload)?),
        MessageType::DiscoCommitRequest => Message::DiscoCommitRequest(de!(payload)?),
        MessageType::AdapterManifestRequest => Message::AdapterManifestRequest(de!(payload)?),
        MessageType::AdapterManifestResponse => Message::AdapterManifestResponse(de!(payload)?),
        MessageType::AdapterChunkRequest => Message::AdapterChunkRequest(de!(payload)?),
        MessageType::AdapterChunkResponse => Message::AdapterChunkResponse(de!(payload)?),
        MessageType::ShardManifestRequest => Message::ShardManifestRequest(de!(payload)?),
        MessageType::ShardManifestResponse => Message::ShardManifestResponse(de!(payload)?),
        MessageType::ShardChunkRequest => Message::ShardChunkRequest(de!(payload)?),
        MessageType::ShardChunkResponse => Message::ShardChunkResponse(de!(payload)?),
        MessageType::RagIngestRequest => Message::RagIngestRequest(de!(payload)?),
        MessageType::RagIngestResponse => Message::RagIngestResponse(de!(payload)?),
        MessageType::RagDocListRequest => Message::RagDocListRequest(de!(payload)?),
        MessageType::RagDocListResponse => Message::RagDocListResponse(de!(payload)?),
        MessageType::RagDocDeleteRequest => Message::RagDocDeleteRequest(de!(payload)?),
        MessageType::RagDocDeleteResponse => Message::RagDocDeleteResponse(de!(payload)?),
        MessageType::SplitSliceRequest => Message::SplitSliceRequest(de!(payload)?),
        MessageType::SplitSliceResponse => Message::SplitSliceResponse(de!(payload)?),
        MessageType::GetClusterAssignmentRequest => {
            if let Ok(req) = de_with_limit::<GetClusterAssignmentRequest>(payload, effective_max) {
                Message::GetClusterAssignmentRequest(req)
            } else {
                let legacy: GetClusterAssignmentRequestLegacyOwned = de_bin_ctrl_with_limit(
                    MessageType::GetClusterAssignmentRequest,
                    payload,
                    effective_max,
                )?;
                Message::GetClusterAssignmentRequest(GetClusterAssignmentRequest {
                    peer_id: legacy.peer_id,
                    allocation_request: legacy.allocation_request,
                    hardware: legacy.hardware,
                    link_rtt_ms: legacy.link_rtt_ms,
                    total_layers_hint: legacy.total_layers_hint,
                    model_hash: legacy.model_hash,
                    currently_loaded_range: legacy.currently_loaded_range,
                    model_spec_hint: None,
                })
            }
        }
        MessageType::ClusterAssignmentResponse => {
            if let Ok(resp) = de_with_limit::<ClusterAssignmentResponse>(payload, effective_max) {
                Message::ClusterAssignmentResponse(resp)
            } else if let Ok(v2) =
                de_with_limit::<ClusterAssignmentResponseLegacyV2Owned>(payload, effective_max)
            {
                Message::ClusterAssignmentResponse(ClusterAssignmentResponse {
                    gateway_boot_id: v2.gateway_boot_id,
                    plan_epoch: v2.plan_epoch,
                    planner_state: v2.planner_state,
                    total_layers: v2.total_layers,
                    model_hash: v2.model_hash,
                    assignment: v2.assignment,
                    reason: v2.reason,
                    retry_after_ms: v2.retry_after_ms,
                    layer_overlaps: v2.layer_overlaps,
                    overlapping_layer_count: v2.overlapping_layer_count,
                    objective: v2.objective,
                    wire_quant: None,
                })
            } else {
                let legacy: ClusterAssignmentResponseLegacyOwned = de_bin_ctrl_with_limit(
                    MessageType::ClusterAssignmentResponse,
                    payload,
                    effective_max,
                )?;
                Message::ClusterAssignmentResponse(ClusterAssignmentResponse {
                    gateway_boot_id: legacy.gateway_boot_id,
                    plan_epoch: legacy.plan_epoch,
                    planner_state: legacy.planner_state,
                    total_layers: legacy.total_layers,
                    model_hash: legacy.model_hash,
                    assignment: legacy.assignment.map(Into::into),
                    reason: legacy.reason,
                    retry_after_ms: legacy.retry_after_ms,
                    layer_overlaps: legacy.layer_overlaps,
                    overlapping_layer_count: 0,
                    objective: crate::AllocationObjective::default(),
                    wire_quant: None,
                })
            }
        }
        MessageType::ForwardRequestBin
        | MessageType::ForwardResponseBin
        | MessageType::VerifyBatchRequestBin => {
            return decode_frame_body_bytes_with_limit(Bytes::copy_from_slice(body), effective_max);
        }
        MessageType::Error => Message::Error(de!(payload)?),
    })
}

/// Decode a frame body (the bytes after the length prefix).
pub fn decode_frame_body(body: &[u8]) -> Result<Message> {
    decode_frame_body_with_limit(body, MAX_FRAME_LEN)
}

/// Decode a complete frame (length prefix included); the prefix must match
/// the buffer exactly.
pub fn decode_frame(frame: &[u8]) -> Result<Message> {
    if frame.len() < LEN_PREFIX_BYTES {
        return Err(ProtocolError::Frame("truncated length prefix".into()));
    }
    let mut prefix = [0u8; LEN_PREFIX_BYTES];
    prefix.copy_from_slice(&frame[..LEN_PREFIX_BYTES]);
    let body_len = parse_frame_len(prefix)?;
    let body = &frame[LEN_PREFIX_BYTES..];
    if body.len() != body_len {
        return Err(ProtocolError::Frame(format!(
            "length prefix says {body_len} bytes but {} follow",
            body.len()
        )));
    }
    decode_frame_body(body)
}

/// Length-prefixed wire codec for QUIC streams.
pub trait WireCodec {
    /// Serialize with 4-byte big-endian length prefix.
    fn encode(&self) -> Result<Vec<u8>>;

    /// Deserialize from a complete length-prefixed frame.
    fn decode(data: &[u8]) -> Result<Self>
    where
        Self: Sized;
}

impl WireCodec for Message {
    fn encode(&self) -> Result<Vec<u8>> {
        encode_frame(self)
    }

    fn decode(data: &[u8]) -> Result<Self> {
        decode_frame(data)
    }
}

#[cfg(test)]
#[path = "serialization_tests.rs"]
mod tests;
