//! Inter-node RPC messages.
//!
//! Every request/response pair travels over one QUIC bidirectional stream.
//! The frame header (see [`crate::serialization`]) carries the message type
//! tag, so the payload structs below are encoded on their own.

use crate::{
    AdapterDescriptor, AllocationObjective, AllocationRequest, ClusterModelSpec, DataType, DraftId,
    EarlyExitDecision, ExecutionMode, GrammarConstraint, KvSessionSnapshot, LayerOverlap,
    LayerRange, NodeRole, PeerCapability, PeerId, PeerLayerAssignment, PlannerState,
    SequenceOffset, SessionId, SpeculativeBatch, TensorPayload, TerminalSampleParams, TokenLogprob,
    TurboQuantVector, VerificationResult, WireDType, WorkerHardwareTelemetry,
};
use serde::{Deserialize, Serialize};

/// Live load metrics reported with every registration and heartbeat.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LoadMetrics {
    pub cpu_load_pct: f32,
    pub ram_used_mb: u32,
    pub active_sessions: u32,
    pub tokens_per_sec: f32,
    /// Live in-flight + queued forward/verify RPCs on this worker.
    #[serde(default)]
    pub queue_depth: u32,
    /// EWMA-smoothed decode/forward throughput (`tok/s`) reported by this worker.
    #[serde(default)]
    pub rolling_tok_per_sec: f32,
    /// Resident compressed KV cache bytes on this worker (aggregated in Phase 7).
    #[serde(default)]
    pub kv_compressed_bytes: u64,
    /// Uncompressed FP16-equivalent KV cache bytes on this worker (aggregated in Phase 7).
    #[serde(default)]
    pub kv_fp16_equiv_bytes: u64,
    /// Cumulative stage forward passes executed by this worker (tracked in Phase 7).
    #[serde(default)]
    pub forward_steps_total: u64,
    /// Cumulative tokens processed across stage forward passes on this worker (Phase 7).
    #[serde(default)]
    pub tokens_processed_total: u64,
    /// Active KV-cache quantization mode on this worker.
    #[serde(default)]
    pub kv_quant_mode: crate::KvQuantMode,
    /// Latest reported KV-cache compression ratio relative to FP16.
    #[serde(default)]
    pub kv_compression_ratio: f32,
    /// Latest reported KV-cache RAM bytes saved relative to FP16.
    #[serde(default)]
    pub kv_saved_bytes: u64,
    /// Resident set size (RSS) of this worker process in MiB.
    #[serde(default)]
    pub process_rss_mb: u64,
    /// Private commit / virtual working-set bytes of this worker process in MiB.
    #[serde(default)]
    pub process_commit_mb: u64,
    /// Host-wide used RAM in MiB (reported separately from per-process RSS).
    #[serde(default)]
    pub host_ram_used_mb: u64,
}

/// A peer's self-description: what gossip and registration carry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeerRecord {
    pub capability: PeerCapability,
    pub role: NodeRole,
    /// Federated-RAG advertisement, if the peer contributes knowledge.
    pub knowledge: Option<PublishCentroids>,
}

/// Announce a peer and its capability. An empty `layer_range` (`start == end`)
/// means the peer hosts no layers (pure client or knowledge contributor).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeerRegister {
    pub capability: PeerCapability,
    pub role: NodeRole,
    pub load: LoadMetrics,
    pub knowledge: Option<PublishCentroids>,
    /// Optional proof of cluster membership. Required by peers that configured
    /// admission control (`--cluster-secret`).
    pub admission: Option<AdmissionProof>,
    /// Rolling-hash 1024-bit (16 x u64) Bloom filter of cached Stage-0 PrefixKV blocks (`KVCompass`).
    #[serde(default)]
    pub kv_prefix_bloom: Vec<u64>,
    /// Tokens per PrefixKV block on this worker (e.g., `16`; `0` = no prefix cache advertised).
    #[serde(default)]
    pub kv_block_tokens: u16,
    /// Layer allocation mode requested by this worker (`Auto` vs `Manual`).
    #[serde(default)]
    pub allocation_request: AllocationRequest,
    /// Optional hardware & override telemetry advertised on join.
    #[serde(default)]
    pub hardware: Option<WorkerHardwareTelemetry>,
    /// Measured QUIC RTT to the gateway in ms.
    #[serde(default)]
    pub link_rtt_ms: Option<f32>,
    /// Cluster wire quantization policy advertised by this peer (`None` for legacy peers).
    #[serde(default)]
    pub wire_quant: Option<crate::WireQuantMode>,
}

/// Keyed admission tag proving the sender knows the shared cluster secret.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdmissionProof {
    /// Milliseconds since Unix epoch at proof creation.
    pub timestamp_ms: u64,
    /// Sender-local monotonic nonce.
    pub nonce: u64,
    /// Keyed BLAKE3 tag over peer identity + protocol compatibility fields.
    pub tag: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegisterAck {
    pub accepted: bool,
    pub reason: String,
    /// The responder's own authoritative record.
    pub self_record: Option<PeerRecord>,
    /// Peers currently known to the responder (gossip; dial hints only).
    pub peers: Vec<PeerRecord>,
    /// Cluster wire quantization policy enforced by the responder (`None` for legacy peers).
    #[serde(default)]
    pub wire_quant: Option<crate::WireQuantMode>,
}

/// Directory gossip: the reply to a heartbeat.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeerDirectorySync {
    pub peers: Vec<PeerRecord>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeerHeartbeat {
    pub capability: PeerCapability,
    pub load: LoadMetrics,
    /// Rolling-hash 1024-bit (16 x u64) Bloom filter of cached Stage-0 PrefixKV blocks (`KVCompass`).
    #[serde(default)]
    pub kv_prefix_bloom: Vec<u64>,
    /// Tokens per PrefixKV block on this worker (e.g., `16`; `0` = no prefix cache advertised).
    #[serde(default)]
    pub kv_block_tokens: u16,
    /// Optional hardware & override telemetry updated on heartbeat.
    #[serde(default)]
    pub hardware: Option<WorkerHardwareTelemetry>,
    /// Measured QUIC RTT to the gateway in ms.
    #[serde(default)]
    pub link_rtt_ms: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ping {
    pub nonce: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pong {
    pub nonce: u64,
}

/// Ask the responder's `PipelineRouter` for the highest-priority uncovered
/// layer range that fits the pledged memory budget.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClaimLayersRequest {
    pub pledged_ram_mb: u32,
    pub pledged_vram_mb: u32,
    /// `WholeModelToken` claimants get the full range without consuming a
    /// tensor-slice reservation.
    pub execution_mode: ExecutionMode,
    /// Allow splitting the most-loaded worker's slice when `0..total_layers` is already 100% covered.
    #[serde(default)]
    pub allow_rebalance_split: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClaimLayersResponse {
    pub range: Option<LayerRange>,
    pub total_layers: u16,
    pub reason: String,
    /// Contiguous layer ranges across `0..total_layers` still uncovered after this claim.
    #[serde(default)]
    pub remaining_uncovered: Vec<LayerRange>,
    /// Authoritative per-layer memory estimate (MB) used by the responder's planner.
    #[serde(default)]
    pub layer_mem_mb: u32,
    /// Set when `range` was carved from an overloaded donor worker via live slice splitting.
    #[serde(default)]
    pub split_donor_peer: Option<PeerId>,
    /// The narrowed layer range `[start..mid)` that `split_donor_peer` will retain after handoff.
    #[serde(default)]
    pub split_donor_retained: Option<LayerRange>,
}

/// Coordinate atomic KV snapshot migration and donor slice narrowing (`MessageType = 49`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitSliceRequest {
    pub new_peer_id: PeerId,
    pub new_peer_addr: String,
    pub retained_range: LayerRange,
    pub delegated_range: LayerRange,
}

/// Donor confirmation after migrating active TurboQuant KV snapshots (`MessageType = 50`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitSliceResponse {
    pub accepted: bool,
    pub reason: String,
    pub migrated_sessions: u32,
    pub retained_range: LayerRange,
}

fn default_disabled_exit_threshold() -> f32 {
    1.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForwardRequest {
    pub session_id: SessionId,
    /// Position of the first token in `activations`; must equal the target's
    /// current KV cache length.
    pub sequence_offset: SequenceOffset,
    pub layer_range: LayerRange,
    pub activations: TensorPayload,
    /// Stages after this one. When non-empty the receiving stage forwards its
    /// output directly to the first hop (stage chaining) and returns the
    /// terminal stage's response; empty means "answer me" (hub relay).
    pub remaining_hops: Vec<PipelineHop>,
    /// Fused speculative verification: draft tokens the *terminal* stage
    /// (the one whose range ends at the model's last layer) greedily verifies
    /// against its own logits, answering in `ForwardResponse::verification`.
    /// It rides along the chain unchanged; earlier stages ignore it. This
    /// replaces the separate `VerifyBatchRequest` hop.
    pub verify_draft_tokens: Option<Vec<u32>>,
    /// The terminal stage runs the forward pass (its KV state must advance)
    /// but answers with an empty payload: prefill output is never used, and
    /// sending it back would only burn bandwidth. Ignored by other stages and
    /// when `verify_draft_tokens` is set.
    pub discard_output: bool,
    /// Optional repetition penalty (`1.0` = disabled) applied by the terminal
    /// stage during fused greedy verification.
    pub repetition_penalty: f32,
    /// Recent committed + batch token ids to penalize when `repetition_penalty != 1.0`.
    pub penalty_tokens: Vec<u32>,
    /// Optional monotonic per-session draft identifier for idempotent WAN deduplication.
    #[serde(default)]
    pub draft_id: Option<DraftId>,
    /// Optional scalar draft probabilities paired with `verify_draft_tokens` for DISCO verification.
    #[serde(default)]
    pub draft_probs: Vec<f32>,
    /// Optional hot-swappable LoRA / DoRA adapter identifier to apply during this forward pass.
    #[serde(default)]
    pub adapter_id: Option<String>,
    /// Stage-boundary early-exit confidence threshold (`1.0` = disabled).
    #[serde(default = "default_disabled_exit_threshold")]
    pub early_exit_threshold: f32,
    /// Optional structured output / tool-call grammar constraint enforced at terminal verification.
    #[serde(default)]
    pub grammar: Option<GrammarConstraint>,
    /// Number of prompt tokens preceding generated output (for incremental grammar state).
    #[serde(default)]
    pub prompt_token_len: u32,
    /// Preferred wire activation dtype for non-terminal hops along this forward pipeline.
    #[serde(default)]
    pub wire_dtype: Option<WireDType>,
    /// Optional terminal-stage sampling parameters; when set (and `verify_draft_tokens` is `None`),
    /// the terminal stage samples locally and returns the token in `ForwardResponse::verification`
    /// with an empty `0`-byte `activations` tensor instead of full-vocab `Fp32` logits.
    #[serde(default)]
    pub terminal_sample: Option<TerminalSampleParams>,
}

/// One downstream stage of a chained forward. `listen_addr` is only a dial
/// hint: the receiver pins `peer_id` during the TLS handshake.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipelineHop {
    pub peer_id: PeerId,
    pub listen_addr: String,
    pub layer_range: LayerRange,
}

/// Per-stage compute, network transit, and wire quantization telemetry carried on [`ForwardResponse`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageHopTelemetry {
    pub peer_id: PeerId,
    pub layer_range: LayerRange,
    pub compute_micros: u64,
    /// Downstream RPC wall time minus downstream stages' reported total time (0 on terminal stage).
    pub downstream_network_micros: u64,
    /// Outbound wire dtype sent from this stage (`None` on terminal verification reply).
    pub outbound_wire_dtype: Option<WireDType>,
    /// Outbound activation payload wire bytes sent from this stage.
    pub outbound_wire_bytes: u64,
    /// Cumulative QUIC lost/retransmitted packets observed on this hop's link.
    #[serde(default)]
    pub retransmits: u64,
    /// Live QUIC packet-loss rate (`0.0..=1.0`) observed on this hop's link.
    #[serde(default)]
    pub loss_rate: f32,
    /// Effective QUIC path MTU (`0` if unknown).
    #[serde(default)]
    pub effective_mtu: u16,
    /// Last-step host-to-device DMA transfer time (ms) for RAM-offloaded layers.
    #[serde(default)]
    pub offload_h2d_ms: f32,
    /// Number of layers staged in host system RAM on this stage.
    #[serde(default)]
    pub ram_offloaded_layers: u16,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForwardResponse {
    pub session_id: SessionId,
    pub sequence_offset: SequenceOffset,
    pub layer_range: LayerRange,
    /// Empty when `verification` is set (the logits never leave the terminal stage).
    pub activations: TensorPayload,
    pub compute_micros: u64,
    /// Present exactly when the request carried `verify_draft_tokens`.
    pub verification: Option<VerificationResult>,
    /// Present when a non-terminal stage exited early with a high-confidence token decision.
    #[serde(default)]
    pub early_exit: Option<EarlyExitDecision>,
    /// Resident compressed KV cache bytes across traversed stages in this forward response.
    #[serde(default)]
    pub stage_kv_stored_bytes: u64,
    /// Uncompressed FP16-equivalent KV cache bytes across traversed stages in this forward response.
    #[serde(default)]
    pub stage_kv_fp16_bytes: u64,
    /// Per-stage compute, network transit, and wire quantization attribution along this forward.
    #[serde(default)]
    pub stage_telemetry: Vec<StageHopTelemetry>,
    /// Aggregated Hybrid MoE runtime telemetry across traversed stages (if MoE is active).
    #[serde(default)]
    pub moe_telemetry: Option<crate::moe::MoeTelemetrySnapshot>,
    /// Optional top-k logprobs returned when `ForwardRequest::terminal_sample.top_logprobs` was set.
    #[serde(default)]
    pub terminal_logprobs: Vec<TokenLogprob>,
}

impl ForwardResponse {
    /// Construct a `ForwardResponse` representing a stage-boundary early exit.
    pub fn early_exit(
        session_id: SessionId,
        sequence_offset: SequenceOffset,
        layer_range: LayerRange,
        compute_micros: u64,
        decision: EarlyExitDecision,
    ) -> Self {
        Self {
            session_id,
            sequence_offset,
            layer_range,
            activations: TensorPayload::new(vec![1, 0, 0], DataType::Fp32, Vec::new()),
            compute_micros,
            verification: None,
            early_exit: Some(decision),
            stage_kv_stored_bytes: 0,
            stage_kv_fp16_bytes: 0,
            stage_telemetry: Vec::new(),
            moe_telemetry: None,
            terminal_logprobs: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifyBatchRequest {
    pub batch: SpeculativeBatch,
    pub activations: TensorPayload,
    pub repetition_penalty: f32,
    pub penalty_tokens: Vec<u32>,
    /// Optional hot-swappable LoRA / DoRA adapter identifier associated with this batch.
    #[serde(default)]
    pub adapter_id: Option<String>,
    /// Optional structured output / tool-call grammar constraint enforced during verification.
    #[serde(default)]
    pub grammar: Option<GrammarConstraint>,
    /// Number of prompt tokens preceding generated output (for incremental grammar state).
    #[serde(default)]
    pub prompt_token_len: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifyBatchResponse {
    pub session_id: SessionId,
    pub result: VerificationResult,
}

/// Roll back the KV cache of `session_id` to `before_offset` entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvictCacheRequest {
    pub session_id: SessionId,
    pub before_offset: u32,
}

/// A peer's federated-RAG advertisement: coarse LSH centroids of its local
/// chunks. Lossy by design; it says *where to look*, not what is stored.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PublishCentroids {
    /// Identifies the embedding model; embeddings only compare within one.
    pub embedder_id: String,
    /// 64-bit LSH signatures, one per cluster of similar chunks.
    pub bucket_keys: Vec<u64>,
    pub num_chunks: u32,
    pub embedding_dim: u16,
    /// Optional TurboQuant ~3.5-bit dense sketches corresponding to `bucket_keys`
    /// for unbiased QJL inner-product shard reranking without exposing document text.
    #[serde(default)]
    pub centroid_sketches: Vec<TurboQuantVector>,
    /// 2048-bit (32 x u64) 3-hash FNV-1a lexical token Bloom filter for RAGRoute silo pruning.
    #[serde(default)]
    pub token_bloom_filter: Vec<u64>,
    /// Total deduplicated documents hosted on this silo.
    #[serde(default)]
    pub num_documents: u32,
    /// Monotonic corpus mutation epoch for RAGRoute / HRW cache invalidation.
    #[serde(default)]
    pub corpus_epoch: u64,
}

/// Immediately cancel in-flight execution for `session_id` and reclaim its KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CancelSessionRequest {
    pub session_id: SessionId,
}

/// Export a TurboQuant-compressed KV cache snapshot for WAN migration or shadow priming.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportKvSnapshotRequest {
    pub session_id: SessionId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportKvSnapshotResponse {
    pub session_id: SessionId,
    pub snapshot: Option<KvSessionSnapshot>,
}

/// Import a TurboQuant-compressed KV cache snapshot onto a standby or shadow stage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportKvSnapshotRequest {
    pub session_id: SessionId,
    pub snapshot: KvSessionSnapshot,
}

/// Compact DISCO speculative verification request (< 256 B on wire; carries only u32 IDs & scalar f32 probs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscoDraftRequest {
    pub session_id: SessionId,
    pub draft_id: DraftId,
    pub sequence_offset: SequenceOffset,
    pub anchor_token: u32,
    pub candidate_tokens: Vec<u32>,
    pub draft_probs: Vec<f32>,
    pub repetition_penalty: f32,
    pub penalty_tokens: Vec<u32>,
}

/// Compact DISCO verification response (< 64 B on wire).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscoVerifyResponse {
    pub session_id: SessionId,
    pub draft_id: DraftId,
    pub accepted_count: u32,
    pub correction_token: u32,
    pub target_prob: f32,
    pub settled_kv_len: u32,
}

/// Idempotent DISCO commit/rollback frame keyed by `(session_id, draft_id)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoCommitRequest {
    pub session_id: SessionId,
    pub draft_id: DraftId,
    pub committed_kv_len: u32,
}

/// Request metadata and chunk sizing for a hot-swappable LoRA / DoRA adapter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterManifestRequest {
    pub adapter_id: String,
}

/// Response to [`AdapterManifestRequest`], carrying adapter metadata and BLAKE3 digest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdapterManifestResponse {
    pub descriptor: Option<AdapterDescriptor>,
    pub chunk_size: u32,
}

/// Request a contiguous byte range from a hosted LoRA / DoRA Safetensors payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterChunkRequest {
    pub adapter_id: String,
    pub offset: u64,
    pub max_bytes: u32,
}

/// Chunk response for [`AdapterChunkRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterChunkResponse {
    pub adapter_id: String,
    pub offset: u64,
    pub data: bytes::Bytes,
    pub eof: bool,
}

/// Request a BLAKE3 manifest for a `.safetensors` model weight shard from a mesh peer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardManifestRequest {
    pub model_id: String,
    pub shard_name: String,
}

/// Response to [`ShardManifestRequest`] carrying chunk hashes and root BLAKE3 digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardManifestResponse {
    pub available: bool,
    pub total_bytes: u64,
    pub chunk_size: u32,
    pub root_blake3: [u8; 32],
    pub chunk_blake3_hashes: Vec<[u8; 32]>,
}

/// Request a single BLAKE3-indexed chunk of a `.safetensors` model weight shard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardChunkRequest {
    pub model_id: String,
    pub shard_name: String,
    pub chunk_index: u32,
}

/// Response to [`ShardChunkRequest`] carrying the chunk payload and its BLAKE3 digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardChunkResponse {
    pub model_id: String,
    pub shard_name: String,
    pub chunk_index: u32,
    pub data: bytes::Bytes,
    pub chunk_blake3: [u8; 32],
}

/// Ask a peer for its best chunks. The embedding is sent to the peer, so only
/// query peers you are willing to show the query to.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RagQueryRequest {
    pub session_id: SessionId,
    pub embedder_id: String,
    pub query_embedding: Vec<f32>,
    pub lsh_keys: Vec<u64>,
    pub top_k: u32,
    /// Optional query text enabling hybrid Tantivy BM25 + TurboQuant RRF search on remote silos.
    #[serde(default)]
    pub query_text: Option<String>,
    /// Optional document IDs / BLAKE3 prefixes restricting retrieval to specific attached documents.
    #[serde(default)]
    pub document_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoredChunk {
    /// Stable id of the chunk on the owning peer (e.g. `notes.md#3`).
    pub source_id: String,
    pub text: String,
    /// Cosine similarity in `[-1, 1]`.
    pub score: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RagQueryResponse {
    pub session_id: SessionId,
    pub chunks: Vec<ScoredChunk>,
}

/// RLM sub-query: a self-contained question over one slice of a corpus.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubQueryRequest {
    pub request_id: u64,
    pub sub_prompt: String,
    pub context_slice: String,
    pub max_tokens: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubQueryResponse {
    pub request_id: u64,
    pub answer: String,
    pub tokens_used: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ack;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u16)]
pub enum RpcErrorCode {
    BadRequest = 1,
    Unsupported = 2,
    OffsetMismatch = 3,
    LayerMismatch = 4,
    Internal = 5,
    Rejected = 6,
    /// A chained stage could not reach the next hop; the client should roll
    /// back and fall back to hub-relayed forwarding.
    RouteFailed = 7,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RpcError {
    pub code: RpcErrorCode,
    pub message: String,
}

/// Wire message type tags (second header byte). Values are part of the wire
/// format and must never be reused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MessageType {
    PeerRegister = 1,
    RegisterAck = 2,
    PeerHeartbeat = 3,
    Ping = 4,
    Pong = 5,
    ClaimLayersRequest = 6,
    ClaimLayersResponse = 7,
    PeerDirectorySync = 8,
    PublishCentroids = 9,
    ForwardRequest = 16,
    ForwardResponse = 17,
    VerifyBatchRequest = 18,
    VerifyBatchResponse = 19,
    EvictCacheRequest = 20,
    Ack = 21,
    RagQueryRequest = 24,
    RagQueryResponse = 25,
    SubQueryRequest = 26,
    SubQueryResponse = 27,
    CancelSessionRequest = 28,
    ExportKvSnapshotRequest = 29,
    ExportKvSnapshotResponse = 30,
    ImportKvSnapshotRequest = 31,
    DiscoDraftRequest = 32,
    DiscoVerifyResponse = 33,
    DiscoCommitRequest = 34,
    AdapterManifestRequest = 35,
    AdapterManifestResponse = 36,
    AdapterChunkRequest = 37,
    AdapterChunkResponse = 38,
    ShardManifestRequest = 39,
    ShardManifestResponse = 40,
    ShardChunkRequest = 41,
    ShardChunkResponse = 42,
    RagIngestRequest = 43,
    RagIngestResponse = 44,
    RagDocListRequest = 45,
    RagDocListResponse = 46,
    RagDocDeleteRequest = 47,
    RagDocDeleteResponse = 48,
    SplitSliceRequest = 49,
    SplitSliceResponse = 50,
    ForwardRequestBin = 51,
    ForwardResponseBin = 52,
    VerifyBatchRequestBin = 53,
    GetClusterAssignmentRequest = 54,
    ClusterAssignmentResponse = 55,
    Error = 255,
}

impl MessageType {
    pub fn from_u8(tag: u8) -> Option<Self> {
        Some(match tag {
            1 => Self::PeerRegister,
            2 => Self::RegisterAck,
            3 => Self::PeerHeartbeat,
            4 => Self::Ping,
            5 => Self::Pong,
            6 => Self::ClaimLayersRequest,
            7 => Self::ClaimLayersResponse,
            8 => Self::PeerDirectorySync,
            9 => Self::PublishCentroids,
            16 => Self::ForwardRequest,
            17 => Self::ForwardResponse,
            18 => Self::VerifyBatchRequest,
            19 => Self::VerifyBatchResponse,
            20 => Self::EvictCacheRequest,
            21 => Self::Ack,
            24 => Self::RagQueryRequest,
            25 => Self::RagQueryResponse,
            26 => Self::SubQueryRequest,
            27 => Self::SubQueryResponse,
            28 => Self::CancelSessionRequest,
            29 => Self::ExportKvSnapshotRequest,
            30 => Self::ExportKvSnapshotResponse,
            31 => Self::ImportKvSnapshotRequest,
            32 => Self::DiscoDraftRequest,
            33 => Self::DiscoVerifyResponse,
            34 => Self::DiscoCommitRequest,
            35 => Self::AdapterManifestRequest,
            36 => Self::AdapterManifestResponse,
            37 => Self::AdapterChunkRequest,
            38 => Self::AdapterChunkResponse,
            39 => Self::ShardManifestRequest,
            40 => Self::ShardManifestResponse,
            41 => Self::ShardChunkRequest,
            42 => Self::ShardChunkResponse,
            43 => Self::RagIngestRequest,
            44 => Self::RagIngestResponse,
            45 => Self::RagDocListRequest,
            46 => Self::RagDocListResponse,
            47 => Self::RagDocDeleteRequest,
            48 => Self::RagDocDeleteResponse,
            49 => Self::SplitSliceRequest,
            50 => Self::SplitSliceResponse,
            51 => Self::ForwardRequestBin,
            52 => Self::ForwardResponseBin,
            53 => Self::VerifyBatchRequestBin,
            54 => Self::GetClusterAssignmentRequest,
            55 => Self::ClusterAssignmentResponse,
            255 => Self::Error,
            _ => return None,
        })
    }
}

/// Summary metadata for a single deduplicated corpus document hosted on a peer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RagDocumentMetadata {
    pub document_id: String,
    pub blake3_hex: String,
    pub filename: String,
    pub chunks: u32,
    pub compressed_bytes: u64,
    pub source_peer: PeerId,
    pub timestamp_ms: u64,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub vectors_ready: bool,
}

/// Forward or replicate an ingested document to its HRW shard owner (`MessageType = 43`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RagIngestRequest {
    pub filename: String,
    /// Zstd-compressed normalized UTF-8 text (or raw extracted payload).
    pub compressed_body: bytes::Bytes,
    pub uncompressed_len: u32,
    pub tags: Vec<String>,
    pub timestamp_ms: u64,
}

/// Response from HRW shard owner after Stage-1 synchronous BM25 commit (`MessageType = 44`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RagIngestResponse {
    pub document_id: String,
    pub blake3_hex: String,
    pub deduplicated: bool,
    pub filename: String,
    pub chunks_indexed: u32,
    pub total_documents: u32,
    pub owner_peer: PeerId,
}

/// Request hosted document inventory from a knowledge peer (`MessageType = 45`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RagDocListRequest {
    pub tag_filter: Option<String>,
}

/// Document inventory reply (`MessageType = 46`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RagDocListResponse {
    pub documents: Vec<RagDocumentMetadata>,
}

/// Delete a document (or detach a tenant/session tag) by `document_id` or `blake3_hex` (`MessageType = 47`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RagDocDeleteRequest {
    pub document_id: String,
    pub tag: Option<String>,
}

/// Deletion outcome from a knowledge peer (`MessageType = 48`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RagDocDeleteResponse {
    pub deleted: bool,
    pub tag_detached_only: bool,
    pub chunks_removed: u32,
    pub total_documents: u32,
}

/// Worker request to join/poll the coordinator's global cluster plan (`MessageType = 54`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GetClusterAssignmentRequest {
    pub peer_id: PeerId,
    pub allocation_request: AllocationRequest,
    pub hardware: WorkerHardwareTelemetry,
    pub link_rtt_ms: Option<f32>,
    pub total_layers_hint: Option<u16>,
    pub model_hash: Option<String>,
    pub currently_loaded_range: Option<LayerRange>,
    #[serde(default)]
    pub model_spec_hint: Option<ClusterModelSpec>,
}

/// Coordinator reply carrying the global assignment for this peer (`MessageType = 55`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterAssignmentResponse {
    pub gateway_boot_id: String,
    pub plan_epoch: u64,
    pub planner_state: PlannerState,
    pub total_layers: u16,
    pub model_hash: String,
    pub assignment: Option<PeerLayerAssignment>,
    pub reason: String,
    pub retry_after_ms: u64,
    #[serde(default)]
    pub layer_overlaps: Vec<LayerOverlap>,
    #[serde(default)]
    pub overlapping_layer_count: u16,
    #[serde(default)]
    pub objective: AllocationObjective,
    /// Cluster wire quantization policy enforced by the coordinator (`None` for legacy peers).
    #[serde(default)]
    pub wire_quant: Option<crate::WireQuantMode>,
    /// Coordinator-published BLAKE3 root pins for every weight shard a joiner may
    /// fetch over P2P. Empty = unpinned (local/dev swarms); non-empty = fail-closed
    /// allowlist. Mirrors `ClusterModelSpec::expected_shard_roots`.
    #[serde(default)]
    pub expected_shard_roots: Vec<crate::ShardRootPin>,
}

/// Every message that can appear on the wire.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Message {
    PeerRegister(PeerRegister),
    RegisterAck(RegisterAck),
    PeerHeartbeat(PeerHeartbeat),
    Ping(Ping),
    Pong(Pong),
    ClaimLayersRequest(ClaimLayersRequest),
    ClaimLayersResponse(ClaimLayersResponse),
    PeerDirectorySync(PeerDirectorySync),
    PublishCentroids(PublishCentroids),
    ForwardRequest(ForwardRequest),
    ForwardResponse(ForwardResponse),
    VerifyBatchRequest(VerifyBatchRequest),
    VerifyBatchResponse(VerifyBatchResponse),
    EvictCacheRequest(EvictCacheRequest),
    Ack(Ack),
    RagQueryRequest(RagQueryRequest),
    RagQueryResponse(RagQueryResponse),
    SubQueryRequest(SubQueryRequest),
    SubQueryResponse(SubQueryResponse),
    CancelSessionRequest(CancelSessionRequest),
    ExportKvSnapshotRequest(ExportKvSnapshotRequest),
    ExportKvSnapshotResponse(ExportKvSnapshotResponse),
    ImportKvSnapshotRequest(ImportKvSnapshotRequest),
    DiscoDraftRequest(DiscoDraftRequest),
    DiscoVerifyResponse(DiscoVerifyResponse),
    DiscoCommitRequest(DiscoCommitRequest),
    AdapterManifestRequest(AdapterManifestRequest),
    AdapterManifestResponse(AdapterManifestResponse),
    AdapterChunkRequest(AdapterChunkRequest),
    AdapterChunkResponse(AdapterChunkResponse),
    ShardManifestRequest(ShardManifestRequest),
    ShardManifestResponse(ShardManifestResponse),
    ShardChunkRequest(ShardChunkRequest),
    ShardChunkResponse(ShardChunkResponse),
    RagIngestRequest(RagIngestRequest),
    RagIngestResponse(RagIngestResponse),
    RagDocListRequest(RagDocListRequest),
    RagDocListResponse(RagDocListResponse),
    RagDocDeleteRequest(RagDocDeleteRequest),
    RagDocDeleteResponse(RagDocDeleteResponse),
    SplitSliceRequest(SplitSliceRequest),
    SplitSliceResponse(SplitSliceResponse),
    GetClusterAssignmentRequest(GetClusterAssignmentRequest),
    ClusterAssignmentResponse(ClusterAssignmentResponse),
    Error(RpcError),
}

impl Message {
    pub fn message_type(&self) -> MessageType {
        match self {
            Message::PeerRegister(_) => MessageType::PeerRegister,
            Message::RegisterAck(_) => MessageType::RegisterAck,
            Message::PeerHeartbeat(_) => MessageType::PeerHeartbeat,
            Message::Ping(_) => MessageType::Ping,
            Message::Pong(_) => MessageType::Pong,
            Message::ClaimLayersRequest(_) => MessageType::ClaimLayersRequest,
            Message::ClaimLayersResponse(_) => MessageType::ClaimLayersResponse,
            Message::PeerDirectorySync(_) => MessageType::PeerDirectorySync,
            Message::PublishCentroids(_) => MessageType::PublishCentroids,
            Message::ForwardRequest(_) => MessageType::ForwardRequest,
            Message::ForwardResponse(_) => MessageType::ForwardResponse,
            Message::VerifyBatchRequest(_) => MessageType::VerifyBatchRequest,
            Message::VerifyBatchResponse(_) => MessageType::VerifyBatchResponse,
            Message::EvictCacheRequest(_) => MessageType::EvictCacheRequest,
            Message::Ack(_) => MessageType::Ack,
            Message::RagQueryRequest(_) => MessageType::RagQueryRequest,
            Message::RagQueryResponse(_) => MessageType::RagQueryResponse,
            Message::SubQueryRequest(_) => MessageType::SubQueryRequest,
            Message::SubQueryResponse(_) => MessageType::SubQueryResponse,
            Message::CancelSessionRequest(_) => MessageType::CancelSessionRequest,
            Message::ExportKvSnapshotRequest(_) => MessageType::ExportKvSnapshotRequest,
            Message::ExportKvSnapshotResponse(_) => MessageType::ExportKvSnapshotResponse,
            Message::ImportKvSnapshotRequest(_) => MessageType::ImportKvSnapshotRequest,
            Message::DiscoDraftRequest(_) => MessageType::DiscoDraftRequest,
            Message::DiscoVerifyResponse(_) => MessageType::DiscoVerifyResponse,
            Message::DiscoCommitRequest(_) => MessageType::DiscoCommitRequest,
            Message::AdapterManifestRequest(_) => MessageType::AdapterManifestRequest,
            Message::AdapterManifestResponse(_) => MessageType::AdapterManifestResponse,
            Message::AdapterChunkRequest(_) => MessageType::AdapterChunkRequest,
            Message::AdapterChunkResponse(_) => MessageType::AdapterChunkResponse,
            Message::ShardManifestRequest(_) => MessageType::ShardManifestRequest,
            Message::ShardManifestResponse(_) => MessageType::ShardManifestResponse,
            Message::ShardChunkRequest(_) => MessageType::ShardChunkRequest,
            Message::ShardChunkResponse(_) => MessageType::ShardChunkResponse,
            Message::RagIngestRequest(_) => MessageType::RagIngestRequest,
            Message::RagIngestResponse(_) => MessageType::RagIngestResponse,
            Message::RagDocListRequest(_) => MessageType::RagDocListRequest,
            Message::RagDocListResponse(_) => MessageType::RagDocListResponse,
            Message::RagDocDeleteRequest(_) => MessageType::RagDocDeleteRequest,
            Message::RagDocDeleteResponse(_) => MessageType::RagDocDeleteResponse,
            Message::SplitSliceRequest(_) => MessageType::SplitSliceRequest,
            Message::SplitSliceResponse(_) => MessageType::SplitSliceResponse,
            Message::GetClusterAssignmentRequest(_) => MessageType::GetClusterAssignmentRequest,
            Message::ClusterAssignmentResponse(_) => MessageType::ClusterAssignmentResponse,
            Message::Error(_) => MessageType::Error,
        }
    }

    pub fn error(code: RpcErrorCode, message: impl Into<String>) -> Self {
        Message::Error(RpcError {
            code,
            message: message.into(),
        })
    }

    /// Construct a `Message::Error` whose payload has been passed through
    /// [`crate::error::sanitize_peer_error`] to strip host paths, secrets, and backtraces.
    pub fn sanitized_error(code: RpcErrorCode, raw: impl AsRef<str>) -> Self {
        let label = format!("{code:?}");
        Message::Error(RpcError {
            code,
            message: crate::error::sanitize_peer_error(&label, raw.as_ref()),
        })
    }
}
