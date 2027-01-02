//! Speculative-decoding driver ("client edge") for the swarm.
//!
//! Two execution paths, chosen by the peers' [`protocol::ExecutionMode`]:
//!
//! * **Tensor pipeline**: hidden states travel stage by stage through
//!   `TensorSlice` peers; the last stage verifies. Stages can forward to each
//!   other directly (`direct_chaining`) instead of bouncing every hop through
//!   the client.
//! * **Whole-model token**: one `WholeModelToken` peer (an HTTP runtime or
//!   stock llama.cpp) verifies drafts against full token context.
//!
//! Position protocol (shared with `NodeHandler` and the mock target):
//! * `p` is the position of the last committed token; its KV is *not* cached.
//! * A round forwards `[last_committed, draft_1..draft_K]` (K+1 tokens) at
//!   offset `p` through every stage, so each stage's cache grows `p -> p+K+1`.
//! * The verifier returns `a` accepted drafts plus its own token `c` at
//!   position `p+1+a` (a correction, or a bonus when `a == K`).
//! * Committed tokens are `draft[..a] ++ [c]`; the new `p` is `p+1+a`, and
//!   every stage is rolled back to exactly that length when `a < K`.
//!
//! So a stage's cache length always equals the next request's offset, and the
//! whole state of a generation is recoverable from `(context, p)`.
//!
//! **Churn failover.** When any step of a pipeline round fails the client
//! probes the stages, marks the dead ones unhealthy, recomputes the route (a
//! warm standby serving the identical layer range is promoted), resets every
//! stage's KV cache and replays the committed context through the new route as
//! chunked prefill. Whole-model generation is stateless on the peer, so it just
//! switches peer and resends.
//!
//! **Audits.** On a sampled fraction of rounds the stages are driven through
//! the client (so it sees each stage's input and output) and re-checked on
//! shadow peers; see [`crate::audit`].
//!
//! Drafts come from a local [`DraftGenerator`] (a small local model, or the
//! deterministic `MockBackend`). [`SpeculativeCoordinator`] tracks what was
//! proposed, accepted and rejected; [`latency_engine::AsyncPrefillScheduler`] splits long
//! prompts (e.g. RAG context) into prefill chunks.

pub mod early_exit_sync;
mod pd_disagg;
mod pipeline;
pub mod route_pin;
pub mod session_gc;
mod whole_model;

#[cfg(test)]
mod route_pin_tests;
#[cfg(test)]
mod tests;

use crate::audit::AuditFault;
use crate::handler::NodeHandler;
use anyhow::{anyhow, bail, Context, Result};
use control_plane::{ControlPlaneNetwork, RequestHandler};
use latency_engine::{ActivationQuantizer, SpeculativeCoordinator};
use protocol::{
    CancelSessionRequest, DraftCandidateBatch, DraftGenerator, DraftId, ExportKvSnapshotRequest,
    GrammarConstraint, ImportKvSnapshotRequest, KvQuantMode, LayerRange, Message, PeerCapability,
    PeerId, SessionId, TensorPayload, WireDType,
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::task::JoinSet;

#[derive(Debug, Clone)]
pub struct ClientConfig {
    /// Total layers in the target model. `0` means "infer from peers".
    pub total_layers: u16,
    pub hidden_dim: u32,
    pub draft_k: u32,
    pub quantize: bool,
    /// Wire activation dtype (`--wire-dtype <f16|bf16|int8|f32>`, default `F16`).
    pub wire_dtype: WireDType,
    /// True when `--wire-dtype` or `HARMONY_WIRE_DTYPE` was explicitly specified.
    pub wire_dtype_explicit: bool,
    /// Wire activation quantization policy (`--wire-quant <fp16|int8|auto>`).
    pub wire_quant_mode: protocol::WireQuantMode,
    /// True when `--wire-quant` or `HARMONY_WIRE_QUANT` was explicitly specified.
    pub wire_quant_explicit: bool,
    /// Tokens per prefill chunk.
    pub prefill_chunk: usize,
    /// Let stages forward activations straight to the next stage.
    pub direct_chaining: bool,
    /// Fraction of rounds re-verified on shadow peers (0 disables).
    pub audit_rate: f64,
    /// Minimum decayed audit sampling probability for high-reputation peers.
    pub audit_min_sample_rate: f64,
    /// Ask the terminal stage to verify drafts inside the forward call
    /// instead of making a separate `VerifyBatchRequest` hop.
    pub fused_verify: bool,
    /// Dynamically scale speculative draft lookahead depth based on live RTT & acceptance rate.
    pub adaptive_draft: bool,
    /// Enable progressive RTT- and confidence-adaptive lookahead starting at gamma = 2.
    pub specu_progressive: bool,
    /// Maximum speculative lookahead depth gamma when progressive speculation scales up.
    pub specu_max_lookahead: u32,
    /// Minimum per-token draft probability before halting speculative drafting early.
    pub specu_min_draft_prob: f32,
    /// KV-cache compression mode advertised for telemetry.
    pub kv_quant: KvQuantMode,
    /// Repetition penalty (`1.0` = disabled) applied during verification.
    pub repetition_penalty: f32,
    /// Hard stop token IDs that terminate generation immediately upon commit.
    pub stop_tokens: Vec<u32>,
    /// Optional hot-swappable LoRA / DoRA adapter id applied during generation.
    pub adapter_id: Option<String>,
    /// Prompt token threshold for disaggregated Prefill / Decode routing (`0` disables).
    pub prefill_disagg_threshold: usize,
    /// Confidence threshold in `[0.0..=1.0]` for stage-boundary early exit (`1.0` = disabled).
    pub early_exit_threshold: f32,
    /// Optional structured JSON / tool-call grammar constraint enforced during verification.
    pub grammar: Option<GrammarConstraint>,
    /// Prompt token count preceding generated tokens (used for incremental grammar state).
    pub prompt_token_len: u32,
    /// Recoveries tolerated per generation before giving up.
    pub max_failovers: u32,
    /// Liveness probe bound used to find which stage died.
    pub probe_timeout: Duration,
    /// How long to wait for a replacement route to appear.
    pub recovery_wait: Duration,
    /// Optional explicit override for stage forward/prefill timeout (`--stage-timeout-secs`).
    pub stage_timeout: Option<Duration>,
    /// Policy governing whether CPU-only workers may participate in the active hot path.
    pub spillover_policy: protocol::SpilloverPolicy,
    /// Network MTU profile (`lan`, `wifi`, or `vpn-overlay`).
    pub mtu_profile: control_plane::MtuProfile,
    /// Zero-VRAM Prompt Lookup Decoding configuration (default OFF).
    pub prompt_lookup: compute_plane::PromptLookupConfig,
    /// Sampling temperature (`0.0` = greedy, `> 0.0` = stochastic residual rejection sampling).
    pub temperature: f32,
    /// Nucleus sampling `top_p` in `(0.0, 1.0]` (`1.0` = disabled).
    pub top_p: f32,
    /// Top-k cutoff (`0` = disabled).
    pub top_k: usize,
    /// Optional number of top-k logprobs to request from terminal sampling.
    pub top_logprobs: Option<u8>,
}

impl Default for ClientConfig {
    fn default() -> Self {
        Self {
            total_layers: 32,
            hidden_dim: 1024,
            draft_k: 5,
            quantize: true,
            wire_dtype: protocol::DEFAULT_WIRE_QUANT
                .resolve(None, true)
                .to_wire_dtype(),
            wire_dtype_explicit: false,
            wire_quant_mode: protocol::DEFAULT_WIRE_QUANT,
            wire_quant_explicit: false,
            prefill_chunk: 256,
            direct_chaining: true,
            audit_rate: 0.0,
            audit_min_sample_rate: 0.05,
            fused_verify: true,
            adaptive_draft: true,
            specu_progressive: true,
            specu_max_lookahead: 8,
            specu_min_draft_prob: 0.25,
            kv_quant: KvQuantMode::Auto,
            repetition_penalty: 1.0,
            stop_tokens: Vec::new(),
            adapter_id: None,
            prefill_disagg_threshold: 256,
            early_exit_threshold: 1.0,
            grammar: None,
            prompt_token_len: 0,
            max_failovers: 3,
            probe_timeout: Duration::from_millis(300),
            recovery_wait: Duration::from_secs(3),
            stage_timeout: None,
            spillover_policy: protocol::SpilloverPolicy::GpuPreferred,
            mtu_profile: control_plane::MtuProfile::Lan,
            prompt_lookup: compute_plane::PromptLookupConfig::default(),
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            top_logprobs: None,
        }
    }
}
/// Shared handle between HTTP request handlers (`chat.rs`) and `PipelineRun`
/// so failover session rotations (`recover()`) are always cancelled when the
/// client disconnects.
#[derive(Debug)]
pub struct ActiveSessionHandle {
    target: std::sync::Mutex<Option<GenerationTarget>>,
    sessions: std::sync::Mutex<Vec<SessionId>>,
    cancelled: std::sync::atomic::AtomicBool,
}

impl ActiveSessionHandle {
    pub fn new(target: GenerationTarget, initial_session: SessionId) -> Self {
        Self {
            target: std::sync::Mutex::new(Some(target)),
            sessions: std::sync::Mutex::new(vec![initial_session]),
            cancelled: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub fn rotate_session(&self, new_session: SessionId) {
        let mut sessions = self
            .sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !sessions.contains(&new_session) {
            sessions.push(new_session);
        }
    }

    pub fn mark_cancelled(&self) {
        self.cancelled
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(std::sync::atomic::Ordering::SeqCst)
    }

    pub fn take_for_cancel(&self) -> Option<(GenerationTarget, Vec<SessionId>)> {
        self.mark_cancelled();
        let target = self
            .target
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()?;
        let sessions = {
            let mut guard = self
                .sessions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::take(&mut *guard)
        };
        Some((target, sessions))
    }
}

/// Where a generation runs.
#[derive(Debug, Clone)]
pub enum GenerationTarget {
    /// Ordered `TensorSlice` stages covering every layer.
    Pipeline(Vec<PeerCapability>),
    /// One `WholeModelToken` peer serving the entire model.
    WholeModel(PeerCapability),
}

/// Deterministic stand-in prompt of `n` tokens (at least 1).
pub fn synthetic_prompt(n: usize) -> Vec<u32> {
    (0..n.max(1))
        .map(|i| (i as u32).wrapping_mul(7) + 1)
        .collect()
}

/// One recovery from a failed peer.
#[derive(Debug, Clone)]
pub struct FailoverEvent {
    /// Peers found unreachable.
    pub failed: Vec<PeerId>,
    /// Peers that joined the route in their place.
    pub replacements: Vec<PeerId>,
    pub cause: String,
    /// From detecting the failure until the pipeline was rebuilt and its KV
    /// state reconstructed (whole-model: until the retried request succeeded).
    pub recovered_in: Duration,
    /// Committed tokens replayed through the new route.
    pub replayed_tokens: u32,
}

#[derive(Debug, Clone, Default)]
pub struct GenerationReport {
    /// Committed tokens after the prompt, truncated to the requested count.
    pub tokens: Vec<u32>,
    pub rounds: u32,
    pub drafted: u32,
    pub accepted: u32,
    /// Time to the first committed token (prefill + first verify round).
    pub ttft: Duration,
    pub elapsed: Duration,
    pub round_latencies: Vec<Duration>,
    /// Activation tensor bytes the client sent/received (data + scale factors).
    pub activation_bytes_wire: u64,
    /// What the same tensors would cost as FP32.
    pub activation_bytes_fp32: u64,
    /// All QUIC stream bytes this node sent and received during the run.
    pub transport_bytes: u64,
    pub stages: usize,
    pub kv_rollbacks: u32,
    pub prefill_chunks: u32,
    /// Rounds (and prefill chunks) whose stages forwarded to each other.
    pub chained_rounds: u32,
    /// Rounds verified by the terminal stage in the forward call (no extra hop).
    pub fused_rounds: u32,
    /// Pipeline stages that had at least one warm standby when the run began.
    pub standby_stages: usize,
    pub failovers: Vec<FailoverEvent>,
    /// Rounds that were re-verified on shadow peers.
    pub audits: u32,
    pub audit_faults: Vec<AuditFault>,
    /// Rounds committed via stage-boundary confidence-gated early exit.
    pub early_exits: u32,
    /// Layer boundary of the most recent early-exit decision, if any.
    pub last_early_exit_layer: Option<u16>,
    /// Per-stage compute, network transit RTT, and wire quantization telemetry.
    pub stage_metrics: Vec<AggregatedStageTelemetry>,
    /// Sum of per-stage compute latency across all stages (ms).
    pub total_compute_ms: f64,
    /// Sum of inter-stage and client-to-stage network transit RTT (ms).
    pub total_network_ms: f64,
    /// Number of adjacent stage transitions crossing distinct host IPs.
    pub cross_host_hops: usize,
    /// Total stage-to-stage hops executed directly (`Stage i -> Stage i+1`) without gateway relay.
    pub direct_hops: usize,
    /// Total stage-to-stage hops relayed through the client/gateway.
    pub relayed_hops: usize,
    /// Total QUIC packet retransmissions observed across pipeline hops.
    pub retransmits: u64,
    /// Dominant activation wire quantization format used (`"aswt-int8"`, `"fp16"`, or `"fp32"`).
    pub wire_quant_used: &'static str,
    /// Total draft tokens proposed by Prompt Lookup Decoding.
    pub proposed_draft_tokens: u64,
    /// Total draft tokens accepted by Prompt Lookup Decoding.
    pub accepted_draft_tokens: u64,
    /// Pipeline verification rounds where PLD proposed >= 1 draft token.
    pub draft_steps: u64,
    /// Steps where PLD drafting was bypassed (auto-throttled or no n-gram match).
    pub draft_bypassed_steps: u64,
    /// Aggregated Hybrid MoE runtime telemetry across traversed stages.
    pub moe_telemetry: protocol::moe::MoeTelemetrySnapshot,
    /// Time spent waiting in the gateway admission queue (ms).
    pub queue_wait_ms: f64,
    /// Time spent in failover / offset-mismatch / overload recovery (ms).
    pub recovery_ms: f64,
    /// Reason for recovery if any occurred.
    pub recovery_reason: Option<String>,
    /// Tokens replayed during prefill recovery or offset-mismatch rewind.
    pub replayed_tokens: u32,
    /// Whether direct stage chaining downgraded to client relay fallback.
    pub relay_fallback_used: bool,
    /// Time spent in prefill (ms).
    pub prefill_latency_ms: f64,
    /// Time spent in decode rounds after prefill (ms).
    pub decode_latency_ms: f64,
    /// Post-prefill decode throughput (`tokens / decode_latency_s`).
    pub decode_tokens_per_second: f64,
}

/// Aggregated per-stage compute, network RTT, and wire quantization metrics for a [`GenerationReport`].
#[derive(Debug, Clone, PartialEq)]
pub struct AggregatedStageTelemetry {
    pub peer_id: PeerId,
    pub layer_range: LayerRange,
    pub compute_ms: f64,
    pub network_rtt_ms: f64,
    pub forwards: u64,
    pub wire_dtype: Option<WireDType>,
    pub wire_bytes: u64,
    pub compute_class: protocol::ComputeClass,
    pub host_ip: Option<String>,
    pub retransmits: u64,
    pub loss_rate: f32,
    pub effective_mtu: u16,
    pub offload_h2d_ms: f32,
    pub ram_offloaded_layers: u16,
}

impl GenerationReport {
    pub fn tokens_per_sec(&self) -> f64 {
        self.tokens.len() as f64 / self.elapsed.as_secs_f64().max(f64::EPSILON)
    }

    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted == 0 {
            return 0.0;
        }
        f64::from(self.accepted) / f64::from(self.drafted)
    }

    /// Average emitted tokens per pipeline verification forward pass (`1.0` when PLD is off or 0 accepted).
    pub fn hop_amortization_ratio(&self) -> f64 {
        if self.rounds == 0 || self.accepted_draft_tokens == 0 {
            return 1.0;
        }
        (self.tokens.len() as f64 / f64::from(self.rounds)).max(1.0)
    }

    /// Fraction of FP32 activation bytes saved on the wire (0..1).
    pub fn activation_reduction(&self) -> f64 {
        if self.activation_bytes_fp32 == 0 {
            return 0.0;
        }
        1.0 - self.activation_bytes_wire as f64 / self.activation_bytes_fp32 as f64
    }

    pub fn mean_round_latency(&self) -> Duration {
        if self.round_latencies.is_empty() {
            return Duration::ZERO;
        }
        self.round_latencies.iter().sum::<Duration>() / self.round_latencies.len() as u32
    }

    pub fn summary(&self) -> String {
        let mut out = format!(
            "{} tokens in {:.1?} ({:.1} tok/s), TTFT {:.1?}, {} rounds, acceptance {:.0}%, \
             {} KV rollbacks, {} prefill chunks, activations {} B on wire vs {} B as FP32 \
             ({:.1}% saved), {} stages",
            self.tokens.len(),
            self.elapsed,
            self.tokens_per_sec(),
            self.ttft,
            self.rounds,
            self.acceptance_rate() * 100.0,
            self.kv_rollbacks,
            self.prefill_chunks,
            self.activation_bytes_wire,
            self.activation_bytes_fp32,
            self.activation_reduction() * 100.0,
            self.stages
        );
        if self.chained_rounds > 0 {
            out.push_str(&format!(", {} direct-chained steps", self.chained_rounds));
        }
        if self.fused_rounds > 0 {
            out.push_str(&format!(", {} fused verifications", self.fused_rounds));
        }
        if !self.failovers.is_empty() {
            let worst = self
                .failovers
                .iter()
                .map(|f| f.recovered_in)
                .max()
                .unwrap_or_default();
            out.push_str(&format!(
                ", {} failover(s) (slowest recovery {:.0?})",
                self.failovers.len(),
                worst
            ));
        }
        if self.audits > 0 || !self.audit_faults.is_empty() {
            out.push_str(&format!(
                ", {} audited round(s), {} fault(s)",
                self.audits,
                self.audit_faults.len()
            ));
        }
        if self.early_exits > 0 {
            out.push_str(&format!(", {} early exit(s)", self.early_exits));
            if let Some(layer) = self.last_early_exit_layer {
                out.push_str(&format!(" (last at layer {layer})"));
            }
        }
        out
    }
}

/// Builds the input of a pipeline's first stage from committed tokens: token
/// ids for a real model that embeds them itself, otherwise synthetic hidden
/// states (optionally INT8-quantized).
#[derive(Clone)]
pub struct InputSpec {
    pub quantizer: Arc<ActivationQuantizer>,
    pub quantize: bool,
    pub wire_dtype: WireDType,
    pub wire_dtype_explicit: bool,
    pub hidden: u32,
}

impl InputSpec {
    pub(crate) async fn build(
        &self,
        token_input: bool,
        tokens: &[u32],
        offset: u32,
    ) -> Result<TensorPayload> {
        self.build_for_rtt(token_input, tokens, offset, 5.0).await
    }

    pub(crate) async fn build_for_rtt(
        &self,
        token_input: bool,
        tokens: &[u32],
        offset: u32,
        next_hop_rtt_ms: f64,
    ) -> Result<TensorPayload> {
        if token_input {
            return Ok(TensorPayload::from_token_ids(tokens).with_sequence_offset(offset));
        }
        let width = u32::try_from(tokens.len()).context("batch too large")?;
        let values = synth_activations(tokens, self.hidden);
        let (quantize, quantizer, hidden, wire_dtype, wire_dtype_explicit) = (
            self.quantize,
            self.quantizer.clone(),
            self.hidden,
            self.wire_dtype,
            self.wire_dtype_explicit,
        );
        // Quantization is CPU work: keep it off the async runtime.
        tokio::task::spawn_blocking(move || {
            let fp32 = TensorPayload::from_f32(vec![1, width, hidden], &values)
                .with_sequence_offset(offset);
            if !quantize {
                return Ok(fp32);
            }
            if wire_dtype_explicit {
                let encoded = match wire_dtype {
                    WireDType::F32 => return Ok(fp32),
                    WireDType::F16 => TensorPayload::from_f16(vec![1, width, hidden], &values),
                    WireDType::Bf16 => TensorPayload::from_bf16(vec![1, width, hidden], &values)?,
                    WireDType::Int8PerToken => {
                        TensorPayload::from_int8_per_token(vec![1, width, hidden], &values)?
                    }
                };
                return Ok(encoded.with_sequence_offset(offset));
            }
            quantizer
                .quantize_adaptive(&fp32, next_hop_rtt_ms)
                .map_err(anyhow::Error::from)
        })
        .await
        .context("quantize task panicked")?
    }
}

pub(crate) struct InflightRouteGuard {
    net: Arc<ControlPlaneNetwork>,
    peer_ids: Vec<PeerId>,
}

impl InflightRouteGuard {
    pub(crate) fn new(net: Arc<ControlPlaneNetwork>, peer_ids: Vec<PeerId>) -> Self {
        net.registry().acquire_inflight(&peer_ids);
        Self { net, peer_ids }
    }
}

impl Drop for InflightRouteGuard {
    fn drop(&mut self) {
        self.net.registry().release_inflight(&self.peer_ids);
    }
}

#[derive(Clone)]
pub struct SwarmClient {
    net: Arc<ControlPlaneNetwork>,
    input: InputSpec,
    cfg: ClientConfig,
    /// Handler for layers this node hosts itself; those stages run
    /// in-process instead of over QUIC (a node cannot dial itself).
    local: Option<Arc<NodeHandler>>,
    /// Monotonic draft identifier counter shared across multi-turn requests on this client.
    next_draft_id: Arc<AtomicU64>,
    /// Hysteresis-guarded pinned route cache shared across requests on this client.
    pinned_route: Arc<std::sync::Mutex<route_pin::PinnedRouteCache>>,
    /// Optional sidecar attribution store for enriching `--audit-log-path` JSONL receipts.
    audit_attribution: Option<crate::audit_log::AuditAttributionStore>,
}

pub(super) type CommitHook<'a> = Option<&'a mut (dyn FnMut(&[u32]) + Send)>;

/// Extended timeout for KV cache control RPCs (`EvictCacheRequest`, `ExportKvSnapshotRequest`,
/// `ImportKvSnapshotRequest`) so workers busy executing CPU forward passes do not falsely trip
/// the 5s hop timeout and trigger failover loops.
pub(crate) const CONTROL_KV_RPC_TIMEOUT: Duration = Duration::from_secs(30);

/// Send `msg` to `peer` with the default per-hop timeout: in-process if it is
/// this node, otherwise over QUIC.
pub(crate) async fn call_stage(
    net: &ControlPlaneNetwork,
    local: Option<&Arc<NodeHandler>>,
    peer: &PeerId,
    msg: Message,
) -> Result<Message> {
    call_stage_within(net, local, peer, msg, net.transport().request_timeout()).await
}

/// Send a KV cache control RPC (`EvictCacheRequest`, `ExportKvSnapshotRequest`,
/// `ImportKvSnapshotRequest`) with a `30s` timeout and one fast retry if the first
/// exchange times out or hits a transient transport glitch.
pub(crate) async fn call_kv_control_stage(
    net: &ControlPlaneNetwork,
    local: Option<&Arc<NodeHandler>>,
    peer: &PeerId,
    msg: Message,
) -> Result<Message> {
    match call_stage_within(net, local, peer, msg.clone(), CONTROL_KV_RPC_TIMEOUT).await {
        Ok(reply) => Ok(reply),
        Err(first_err) => {
            if net.transport().has_departed(peer) {
                return Err(first_err);
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
            call_stage_within(net, local, peer, msg, CONTROL_KV_RPC_TIMEOUT).await
        }
    }
}

pub(super) async fn call_stage_within(
    net: &ControlPlaneNetwork,
    local: Option<&Arc<NodeHandler>>,
    peer: &PeerId,
    msg: Message,
    timeout: Duration,
) -> Result<Message> {
    if let Some(handler) = local {
        if peer == net.local_peer_id() {
            return match handler.handle(peer, msg).await {
                Message::Error(e) => {
                    Err(anyhow!("local stage failed ({:?}): {}", e.code, e.message))
                }
                reply => Ok(reply),
            };
        }
    }
    Ok(net
        .transport()
        .request_with_timeout(peer, &msg, timeout)
        .await?)
}

/// Deterministic pseudo-activations for a token: values in [-1, 1].
fn synth_activations(tokens: &[u32], hidden: u32) -> Vec<f32> {
    let mut out = Vec::with_capacity(tokens.len() * hidden as usize);
    for &t in tokens {
        for h in 0..hidden {
            let x = (u64::from(t) * 31 + u64::from(h) * 17) % 2001;
            out.push(x as f32 / 1000.0 - 1.0);
        }
    }
    out
}

pub(super) struct Tally {
    pub(super) wire: u64,
    pub(super) fp32: u64,
}

impl Tally {
    pub(super) fn add(&mut self, payload: &TensorPayload) {
        self.wire += payload.wire_bytes() as u64;
        self.fp32 += payload.total_elements() as u64 * 4;
    }

    pub(super) fn add_wire_hop(&mut self, dtype: Option<WireDType>, wire_bytes: u64) {
        if wire_bytes == 0 {
            return;
        }
        self.wire = self.wire.saturating_add(wire_bytes);
        let fp32_equiv = match dtype {
            Some(WireDType::Int8PerToken) => wire_bytes.saturating_mul(4),
            Some(WireDType::F16 | WireDType::Bf16) => wire_bytes.saturating_mul(2),
            Some(WireDType::F32) | None => wire_bytes,
        };
        self.fp32 = self.fp32.saturating_add(fp32_equiv);
    }
}

pub(super) fn extract_host_ip(listen_addr: &str) -> Option<String> {
    let trimmed = listen_addr.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(sock) = trimmed.parse::<std::net::SocketAddr>() {
        return Some(sock.ip().to_string());
    }
    if let Ok(ip) = trimmed.parse::<std::net::IpAddr>() {
        return Some(ip.to_string());
    }
    trimmed
        .rsplit_once(':')
        .map(|(host, _)| host.trim_matches(|c| c == '[' || c == ']').to_string())
        .or_else(|| Some(trimmed.to_string()))
}

#[derive(Debug, Default)]
pub(super) struct StageTelemetryAccumulator {
    stages: Vec<AggregatedStageTelemetry>,
    cross_host_hops: usize,
    saw_int8: bool,
    saw_fp16_or_bf16: bool,
    saw_fp32: bool,
}

impl StageTelemetryAccumulator {
    pub(super) fn record(
        &mut self,
        route: &[PeerCapability],
        hops: &[protocol::StageHopTelemetry],
        client_net_micros: u64,
    ) {
        self.cross_host_hops = route
            .windows(2)
            .filter(|pair| {
                let a = extract_host_ip(&pair[0].listen_addr);
                let b = extract_host_ip(&pair[1].listen_addr);
                match (a, b) {
                    (Some(ha), Some(hb)) => ha != hb,
                    _ => pair[0].peer_id != pair[1].peer_id,
                }
            })
            .count();

        for (idx, hop) in hops.iter().enumerate() {
            let cap = route
                .iter()
                .find(|s| s.peer_id == hop.peer_id && s.layer_range == hop.layer_range)
                .or_else(|| route.iter().find(|s| s.peer_id == hop.peer_id));
            let compute_class = cap
                .map(PeerCapability::compute_class)
                .unwrap_or(protocol::ComputeClass::Cpu);
            let host_ip = cap.and_then(|c| extract_host_ip(&c.listen_addr));

            let net_micros = if idx == 0 {
                client_net_micros.saturating_add(hop.downstream_network_micros)
            } else {
                hop.downstream_network_micros
            };
            match hop.outbound_wire_dtype {
                Some(WireDType::Int8PerToken) => self.saw_int8 = true,
                Some(WireDType::F16 | WireDType::Bf16) => self.saw_fp16_or_bf16 = true,
                Some(WireDType::F32) => self.saw_fp32 = true,
                None => {}
            }

            if let Some(existing) = self
                .stages
                .iter_mut()
                .find(|s| s.peer_id == hop.peer_id && s.layer_range == hop.layer_range)
            {
                existing.compute_ms += hop.compute_micros as f64 / 1000.0;
                existing.network_rtt_ms += net_micros as f64 / 1000.0;
                existing.forwards += 1;
                if hop.outbound_wire_dtype.is_some() {
                    existing.wire_dtype = hop.outbound_wire_dtype;
                }
                existing.wire_bytes = existing.wire_bytes.saturating_add(hop.outbound_wire_bytes);
                existing.retransmits = existing.retransmits.max(hop.retransmits);
                existing.loss_rate = hop.loss_rate;
                if hop.effective_mtu > 0 {
                    existing.effective_mtu = hop.effective_mtu;
                }
                existing.offload_h2d_ms = hop.offload_h2d_ms;
                existing.ram_offloaded_layers = hop.ram_offloaded_layers;
            } else {
                self.stages.push(AggregatedStageTelemetry {
                    peer_id: hop.peer_id.clone(),
                    layer_range: hop.layer_range,
                    compute_ms: hop.compute_micros as f64 / 1000.0,
                    network_rtt_ms: net_micros as f64 / 1000.0,
                    forwards: 1,
                    wire_dtype: hop.outbound_wire_dtype,
                    wire_bytes: hop.outbound_wire_bytes,
                    compute_class,
                    host_ip,
                    retransmits: hop.retransmits,
                    loss_rate: hop.loss_rate,
                    effective_mtu: hop.effective_mtu,
                    offload_h2d_ms: hop.offload_h2d_ms,
                    ram_offloaded_layers: hop.ram_offloaded_layers,
                });
            }
        }
    }

    pub(super) fn wire_quant_used(&self) -> &'static str {
        if self.saw_int8 {
            "aswt-int8"
        } else if self.saw_fp16_or_bf16 {
            "fp16"
        } else if self.saw_fp32 {
            "fp32"
        } else {
            "fp16"
        }
    }

    pub(super) fn total_compute_ms(&self) -> f64 {
        self.stages.iter().map(|s| s.compute_ms).sum()
    }

    pub(super) fn total_network_ms(&self) -> f64 {
        self.stages.iter().map(|s| s.network_rtt_ms).sum()
    }
}

/// Counters accumulated during one generation.
pub(super) struct RunState {
    pub(super) started: Instant,
    pub(super) bytes_before: u64,
    pub(super) report: GenerationReport,
    pub(super) stage_telemetry: StageTelemetryAccumulator,
}

pub(super) fn short(peer: &str) -> &str {
    &peer[..peer.len().min(8)]
}

impl SwarmClient {
    pub fn new(
        net: Arc<ControlPlaneNetwork>,
        cfg: ClientConfig,
        local: Option<Arc<NodeHandler>>,
    ) -> Self {
        let input = InputSpec {
            quantizer: Arc::new(ActivationQuantizer::new(128)),
            quantize: cfg.quantize,
            wire_dtype: cfg.wire_dtype,
            wire_dtype_explicit: cfg.wire_dtype_explicit,
            hidden: cfg.hidden_dim,
        };
        let route_policy = route_pin::RoutePinPolicy {
            spillover: cfg.spillover_policy,
            ..route_pin::RoutePinPolicy::default()
        };
        Self {
            net,
            input,
            cfg,
            local,
            next_draft_id: Arc::new(AtomicU64::new(1)),
            pinned_route: Arc::new(std::sync::Mutex::new(route_pin::PinnedRouteCache::new(
                route_policy,
            ))),
            audit_attribution: None,
        }
    }

    /// Attach an [`AuditAttributionStore`] so [`SwarmClient`] enriches `--audit-log-path`
    /// JSONL receipts with per-round wire quantization, compute, and network telemetry.
    pub fn with_audit_attribution_store(
        mut self,
        store: crate::audit_log::AuditAttributionStore,
    ) -> Self {
        self.audit_attribution = Some(store);
        self
    }

    /// Share an external monotonic `DraftId` counter across multiple `SwarmClient` instances
    /// (e.g. multi-turn HTTP gateway requests reusing cached KV sessions).
    pub(crate) fn with_shared_draft_counter(mut self, counter: Arc<AtomicU64>) -> Self {
        self.next_draft_id = counter;
        self
    }

    /// Share an external [`route_pin::PinnedRouteCache`] across multiple `SwarmClient`
    /// instances so gossip-churn hysteresis persists across gateway requests.
    pub(crate) fn with_shared_pinned_route(
        mut self,
        pinned_route: Arc<std::sync::Mutex<route_pin::PinnedRouteCache>>,
    ) -> Self {
        self.pinned_route = pinned_route;
        self
    }

    pub(super) fn next_draft_id(&self) -> DraftId {
        DraftId(self.next_draft_id.fetch_add(1, Ordering::Relaxed))
    }

    pub(super) fn effective_request_wire_dtype(
        &self,
        route: &[PeerCapability],
    ) -> Option<WireDType> {
        if !self.cfg.quantize && !self.cfg.wire_dtype_explicit && !self.cfg.wire_quant_explicit {
            Some(WireDType::F32)
        } else if self.cfg.wire_dtype_explicit {
            Some(self.cfg.wire_dtype)
        } else if self.cfg.wire_quant_explicit {
            match self.cfg.wire_quant_mode {
                // Gateway advisory `PreferMode(Fp16)` must not force `F16` onto downstream
                // worker-to-worker hops; only `--wire-dtype` (`wire_dtype_explicit`) forces.
                protocol::WireQuantMode::Fp16 | protocol::WireQuantMode::Auto => None,
                protocol::WireQuantMode::Int8 => {
                    let fell_back = route.iter().any(|peer| {
                        protocol::negotiate_hop_wire_dtype(
                            self.cfg.wire_quant_mode,
                            None,
                            Some(peer),
                            None,
                            false,
                        )
                        .fell_back_to_fp16
                    });
                    if fell_back {
                        self.net.transport().record_aswt_fp16_fallback();
                        Some(WireDType::F16)
                    } else {
                        Some(WireDType::Int8PerToken)
                    }
                }
            }
        } else {
            // Do not force `F16` onto downstream worker-to-worker hops when neither
            // `--wire-dtype` nor `--wire-quant` was explicitly requested; let each
            // stage negotiate per-hop via `WireCodecNegotiator`.
            None
        }
    }

    pub(super) fn total_layers(&self) -> Result<u16> {
        if self.cfg.total_layers > 0 {
            return Ok(self.cfg.total_layers);
        }
        let mut inferred: Option<u16> = None;
        for peer in self.net.registry().registered() {
            let Some(total) = peer.total_layers else {
                continue;
            };
            if total == 0 {
                continue;
            }
            if let Some(existing) = inferred {
                if existing != total {
                    bail!("conflicting total_layers advertised by peers: {existing} and {total}");
                }
            } else {
                inferred = Some(total);
            }
        }
        inferred.ok_or_else(|| anyhow!("no registered peer advertises total_layers yet"))
    }

    /// Whether a hop to `peer` crosses the network (and so counts as wire bytes).
    pub(super) fn is_remote(&self, peer: &PeerId) -> bool {
        !(self.local.is_some() && peer == self.net.local_peer_id())
    }

    /// Return uncovered layer spans (`start..end`) when the swarm cannot yet form a full pipeline.
    pub fn missing_layer_ranges(&self) -> Result<Vec<LayerRange>> {
        let total = self.total_layers()?;
        let mut covered = vec![false; total as usize];
        for peer in self.net.registry().registered() {
            if peer.execution_mode != protocol::ExecutionMode::TensorSlice {
                continue;
            }
            let start = peer.layer_range.start.min(total) as usize;
            let end = peer.layer_range.end.min(total) as usize;
            for slot in covered.iter_mut().take(end).skip(start) {
                *slot = true;
            }
        }
        let mut missing = Vec::new();
        let mut i = 0usize;
        while i < covered.len() {
            if covered[i] {
                i += 1;
                continue;
            }
            let start = i;
            while i < covered.len() && !covered[i] {
                i += 1;
            }
            if let Ok(r) = LayerRange::new(start as u16, i as u16) {
                missing.push(r);
            }
        }
        Ok(missing)
    }

    /// Broadcast `CancelSessionRequest` to every stage/target peer so remote workers
    /// immediately abort in-flight layer work and reclaim KV cache memory.
    pub async fn broadcast_cancel(&self, target: &GenerationTarget, session: SessionId) {
        let peers: Vec<PeerId> = match target {
            GenerationTarget::Pipeline(route) => route.iter().map(|p| p.peer_id.clone()).collect(),
            GenerationTarget::WholeModel(peer) => vec![peer.peer_id.clone()],
        };
        let mut cancels = JoinSet::new();
        for peer in peers {
            let (net, local) = (self.net.clone(), self.local.clone());
            cancels.spawn(async move {
                let msg = Message::CancelSessionRequest(CancelSessionRequest {
                    session_id: session,
                });
                let _ =
                    call_stage_within(&net, local.as_ref(), &peer, msg, Duration::from_millis(500))
                        .await;
            });
        }
        while cancels.join_next().await.is_some() {}
    }

    /// Migrate a live session's KV cache from `from_peer` to `to_peer` using
    /// TurboQuant 3.5-bit compressed [`protocol::KvSessionSnapshot`] transfer (~5x smaller).
    /// Returns `Ok(true)` if a snapshot existed and was imported, or `Ok(false)` if
    /// the source stage had no snapshot to export.
    pub async fn migrate_kv_session(
        &self,
        from_peer: &PeerId,
        to_peer: &PeerId,
        session: SessionId,
    ) -> Result<bool> {
        let export_msg = Message::ExportKvSnapshotRequest(ExportKvSnapshotRequest {
            session_id: session,
        });
        let reply = call_kv_control_stage(&self.net, self.local.as_ref(), from_peer, export_msg)
            .await
            .with_context(|| format!("export KV snapshot from {}", short(from_peer)))?;
        let Message::ExportKvSnapshotResponse(resp) = reply else {
            bail!(
                "peer {} answered ExportKvSnapshotRequest with {:?}",
                short(from_peer),
                reply.message_type()
            );
        };
        let Some(snapshot) = resp.snapshot else {
            return Ok(false);
        };
        let import_msg = Message::ImportKvSnapshotRequest(ImportKvSnapshotRequest {
            session_id: session,
            snapshot,
        });
        let ack = call_kv_control_stage(&self.net, self.local.as_ref(), to_peer, import_msg)
            .await
            .with_context(|| format!("import KV snapshot onto {}", short(to_peer)))?;
        match ack {
            Message::Ack(_) => Ok(true),
            other => bail!(
                "peer {} answered ImportKvSnapshotRequest with {:?}",
                short(to_peer),
                other.message_type()
            ),
        }
    }
    pub(super) fn first_hop_rtt_ms(&self, route: &[PeerCapability]) -> f64 {
        route.first().map_or_else(
            || self.net.transport().simulated_rtt_ms() as f64,
            |p| self.net.effective_wan_rtt_ms(&p.peer_id),
        )
    }

    pub(super) fn path_rtt_ms(&self, route: &[PeerCapability]) -> f64 {
        let sim = self.net.transport().simulated_rtt_ms() as f64;
        let measured_max = route
            .iter()
            .filter_map(|p| self.net.peer_rtt(&p.peer_id))
            .map(|(_, ewma)| ewma.as_secs_f64() * 1000.0)
            .fold(0.0f64, f64::max);
        sim.max(measured_max)
    }

    /// Wait until registered tensor-slice peers cover every layer; returns the ordered route.
    pub async fn wait_for_coverage(&self, max_wait: Duration) -> Result<Vec<PeerCapability>> {
        let deadline = Instant::now() + max_wait;
        loop {
            let total_layers = match self.total_layers() {
                Ok(total) => total,
                Err(_) if Instant::now() < deadline => {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    continue;
                }
                Err(e) => return Err(e),
            };
            match self.net.route(total_layers) {
                Ok(route) => return Ok(route),
                Err(e) if Instant::now() >= deadline => {
                    bail!(
                        "swarm does not cover all {} layers after {max_wait:?}: {e}",
                        total_layers
                    )
                }
                Err(_) => tokio::time::sleep(Duration::from_millis(100)).await,
            }
        }
    }

    /// Wait for something to generate on: a full tensor pipeline, or else a
    /// whole-model token peer. Tensor and token peers are never mixed.
    pub async fn wait_for_target(&self, max_wait: Duration) -> Result<GenerationTarget> {
        let deadline = Instant::now() + max_wait;
        loop {
            let total_layers = match self.total_layers() {
                Ok(total) => total,
                Err(_) if Instant::now() < deadline => {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    continue;
                }
                Err(e) => return Err(e),
            };
            if let Ok(route) = self.solve_queue_aware_route(total_layers) {
                return Ok(GenerationTarget::Pipeline(route));
            }
            if let Ok(peer) = self.net.select_whole_model_peer_for(total_layers) {
                return Ok(GenerationTarget::WholeModel(peer));
            }
            if Instant::now() >= deadline {
                bail!(
                    "no tensor pipeline covering {} layers and no whole-model peer after {max_wait:?}",
                    total_layers
                );
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// Solve a queue-aware minimum-latency contiguous tensor pipeline using
    /// [`latency_engine::solve_min_latency_pipeline`], falling back to the
    /// control-plane overlap router when slices are non-aligned.
    pub(crate) fn solve_queue_aware_route(&self, total_layers: u16) -> Result<Vec<PeerCapability>> {
        let infos = self.net.registry().healthy_infos();
        let candidates: Vec<latency_engine::CandidateStageNode> = infos
            .iter()
            .filter(|info| {
                info.capability.execution_mode == protocol::ExecutionMode::TensorSlice
                    && info.capability.layer_range.is_valid()
                    && info.capability.layer_range.start < total_layers
            })
            .map(|info| {
                let path_snap = self.net.peer_path_snapshot(&info.capability.peer_id);
                let ewma_rtt_ms = path_snap
                    .map(|s| s.rtt_ms)
                    .filter(|v| *v > 0.0 && v.is_finite())
                    .or(info.rtt_ms)
                    .unwrap_or_else(|| f64::from(info.capability.rtt_bucket_ms.max(1)));
                let jitter_ms = path_snap
                    .map(|s| s.jitter_ms)
                    .filter(|v| v.is_finite())
                    .unwrap_or_else(|| {
                        self.net
                            .peer_rtt(&info.capability.peer_id)
                            .map_or(0.0, |(latest, ewma)| {
                                (latest.as_secs_f64() - ewma.as_secs_f64()).abs() * 1000.0
                            })
                    });
                let bandwidth_mbps = path_snap
                    .map(|s| s.estimated_bw_mbps)
                    .filter(|v| *v > 0.0 && v.is_finite())
                    .unwrap_or(100.0);
                let (loss_rate, retransmit_rate, effective_mtu) = path_snap
                    .map(|s| (s.loss_rate, s.retransmit_rate, s.current_mtu))
                    .unwrap_or((0.0, 0.0, 0));
                latency_engine::CandidateStageNode {
                    peer_id: info.capability.peer_id.clone(),
                    layer_range: info.capability.layer_range,
                    ewma_rtt_ms,
                    jitter_ms,
                    bandwidth_mbps,
                    active_sessions: info.load.active_sessions,
                    listen_addr: info.capability.listen_addr.clone(),
                    queue_depth: self
                        .net
                        .registry()
                        .effective_queue_depth(&info.capability.peer_id),
                    rolling_tok_per_sec: info.load.rolling_tok_per_sec,
                    available_vram_mb: info.capability.available_vram_mb,
                    available_ram_mb: info.capability.available_ram_mb,
                    compute_score: info.capability.compute_score,
                    loss_rate,
                    retransmit_rate,
                    effective_mtu,
                    ram_offloaded_layers: 0,
                    predicted_h2d_ms_per_step: 0.0,
                }
            })
            .collect();

        let solver_policy = latency_engine::PathSolverPolicy {
            spillover: self.cfg.spillover_policy,
            ..latency_engine::PathSolverPolicy::default()
        };
        if let Ok(solved) = latency_engine::solve_min_latency_pipeline_with_policy(
            &candidates,
            total_layers,
            solver_policy,
        ) {
            if let Ok(mut pin_cache) = self.pinned_route.lock() {
                let pinned_or_solved =
                    pin_cache.select_or_keep(&solved, &infos, &candidates, total_layers);
                if !pinned_or_solved.is_empty() {
                    return Ok(pinned_or_solved);
                }
            }
            let route: Vec<PeerCapability> = solved
                .peer_ids
                .iter()
                .filter_map(|id| {
                    infos
                        .iter()
                        .find(|info| &info.capability.peer_id == id)
                        .map(|info| info.capability.clone())
                })
                .collect();
            if route.len() == solved.peer_ids.len() {
                return Ok(route);
            }
        }
        Ok(self.net.route(total_layers)?)
    }

    /// Refine a `GenerationTarget::Pipeline` Stage-0 peer using `KVCompass` prefix affinity.
    pub fn optimize_target_for_prompt(
        &self,
        target: GenerationTarget,
        vocab_fingerprint: u64,
        prompt_tokens: &[u32],
    ) -> GenerationTarget {
        let GenerationTarget::Pipeline(mut route) = target else {
            return target;
        };
        let Some(stage0) = route.first() else {
            return GenerationTarget::Pipeline(route);
        };
        let stage0_range = stage0.layer_range;
        let replicas: Vec<latency_engine::StageZeroReplica> = self
            .net
            .registry()
            .healthy_infos()
            .into_iter()
            .filter(|info| {
                info.capability.execution_mode == protocol::ExecutionMode::TensorSlice
                    && info.capability.layer_range == stage0_range
                    && info.capability.vocab_fingerprint == vocab_fingerprint
            })
            .map(|info| {
                let rtt = info
                    .rtt_ms
                    .unwrap_or_else(|| f64::from(info.capability.rtt_bucket_ms.max(1)));
                latency_engine::StageZeroReplica {
                    peer_id: info.capability.peer_id,
                    ewma_rtt_ms: rtt,
                    compute_score: info.capability.compute_score,
                    active_sessions: info.load.active_sessions,
                    kv_prefix_bloom: info.kv_prefix_bloom,
                    kv_block_tokens: info.kv_block_tokens,
                }
            })
            .collect();
        if let Some(sel) = latency_engine::select_stage_zero_replica(
            &replicas,
            vocab_fingerprint,
            prompt_tokens,
            0.25,
        ) {
            if sel.cache_affinity_used {
                if let Some(cap) = self.net.registry().capability_of(&sel.peer_id) {
                    route[0] = cap;
                }
            }
        }
        GenerationTarget::Pipeline(route)
    }

    /// Wait for a routable target and apply `KVCompass` Stage-0 prefix cache affinity.
    pub async fn wait_for_target_for_prompt(
        &self,
        max_wait: Duration,
        vocab_fingerprint: u64,
        prompt_tokens: &[u32],
    ) -> Result<GenerationTarget> {
        let target = self.wait_for_target(max_wait).await?;
        Ok(self.optimize_target_for_prompt(target, vocab_fingerprint, prompt_tokens))
    }

    /// Acquire a queue-aware target with `KVCompass` Stage-0 affinity and an RAII
    /// [`InflightRouteGuard`] serialized atomically against concurrent callers.
    pub(crate) async fn wait_for_target_for_prompt_guarded(
        &self,
        max_wait: Duration,
        vocab_fingerprint: u64,
        prompt_tokens: &[u32],
    ) -> Result<(GenerationTarget, InflightRouteGuard)> {
        let deadline = Instant::now() + max_wait;
        loop {
            let total_layers = match self.total_layers() {
                Ok(total) => total,
                Err(_) if Instant::now() < deadline => {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    continue;
                }
                Err(e) => return Err(e),
            };
            {
                let _sel_lock = self.net.registry().route_selection_guard();
                if let Ok(route) = self.solve_queue_aware_route(total_layers) {
                    let target = self.optimize_target_for_prompt(
                        GenerationTarget::Pipeline(route),
                        vocab_fingerprint,
                        prompt_tokens,
                    );
                    let guard = self.acquire_inflight_guard(&target);
                    return Ok((target, guard));
                }
                if let Ok(peer) = self.net.select_whole_model_peer_for(total_layers) {
                    let target = GenerationTarget::WholeModel(peer);
                    let guard = self.acquire_inflight_guard(&target);
                    return Ok((target, guard));
                }
            }
            if Instant::now() >= deadline {
                bail!(
                    "no tensor pipeline covering {} layers and no whole-model peer after {max_wait:?}",
                    total_layers
                );
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    pub(crate) fn acquire_inflight_guard(&self, target: &GenerationTarget) -> InflightRouteGuard {
        let peer_ids = match target {
            GenerationTarget::Pipeline(route) => route.iter().map(|p| p.peer_id.clone()).collect(),
            GenerationTarget::WholeModel(peer) => vec![peer.peer_id.clone()],
        };
        InflightRouteGuard::new(self.net.clone(), peer_ids)
    }

    pub(super) fn begin(&self, stages: usize) -> RunState {
        RunState {
            started: Instant::now(),
            bytes_before: self.net.transport().bytes_sent() + self.net.transport().bytes_received(),
            report: GenerationReport {
                stages,
                wire_quant_used: "fp16",
                ..GenerationReport::default()
            },
            stage_telemetry: StageTelemetryAccumulator::default(),
        }
    }

    pub(super) fn finish(
        &self,
        mut run: RunState,
        coordinator: &SpeculativeCoordinator,
        target_tokens: u32,
        tally: Tally,
    ) -> GenerationReport {
        let mut tokens = coordinator.verified_tokens().to_vec();
        tokens.truncate(target_tokens as usize);
        if !self.cfg.stop_tokens.is_empty() {
            if let Some(idx) = tokens.iter().position(|t| self.cfg.stop_tokens.contains(t)) {
                tokens.truncate(idx + 1);
            }
        }
        run.report.tokens = tokens;
        run.report.elapsed = run.started.elapsed();
        run.report.activation_bytes_wire = tally.wire;
        run.report.activation_bytes_fp32 = tally.fp32;
        let now = self.net.transport().bytes_sent() + self.net.transport().bytes_received();
        run.report.transport_bytes = now.saturating_sub(run.bytes_before);
        run.report.total_compute_ms = run.stage_telemetry.total_compute_ms();
        run.report.total_network_ms = run.stage_telemetry.total_network_ms();
        run.report.cross_host_hops = run.stage_telemetry.cross_host_hops;
        run.report.retransmits = run
            .stage_telemetry
            .stages
            .iter()
            .map(|s| s.retransmits)
            .sum();
        run.report.wire_quant_used = run.stage_telemetry.wire_quant_used();
        run.report.stage_metrics = run.stage_telemetry.stages;
        let total_ms = run.report.elapsed.as_secs_f64() * 1000.0;
        let accounted_non_decode_ms = run.report.prefill_latency_ms + run.report.recovery_ms;
        if run.report.decode_latency_ms <= 0.0 && total_ms > accounted_non_decode_ms {
            run.report.decode_latency_ms = (total_ms - accounted_non_decode_ms).max(0.0);
        }
        run.report.decode_tokens_per_second = if run.report.decode_latency_ms > 0.0 {
            run.report.tokens.len() as f64 / (run.report.decode_latency_ms / 1000.0)
        } else {
            0.0
        };
        run.report
    }

    /// Ask the local draft model for the next batch (with scalar probabilities) and register it.
    pub(super) async fn next_draft_batch(
        &self,
        drafter: &dyn DraftGenerator,
        coordinator: &mut SpeculativeCoordinator,
        context: &[u32],
        gamma_override: Option<u32>,
    ) -> Result<DraftCandidateBatch> {
        let k = gamma_override.unwrap_or(self.cfg.draft_k).max(1);
        let batch = drafter
            .draft_with_probs(context, k)
            .await
            .context("local draft model failed")?;
        if batch.tokens.is_empty() || batch.tokens.len() > k as usize {
            bail!(
                "draft model returned {} tokens, expected 1..={k}",
                batch.tokens.len()
            );
        }
        coordinator.submit_draft(batch.tokens.clone())?;
        Ok(batch)
    }

    /// Generate at least `target_tokens` tokens on `target`.
    pub async fn generate(
        &self,
        target: &GenerationTarget,
        session: SessionId,
        prompt: &[u32],
        target_tokens: u32,
        drafter: &dyn DraftGenerator,
    ) -> Result<GenerationReport> {
        self.generate_with_commit_hook_and_cached_prefix(
            target,
            session,
            prompt,
            0,
            target_tokens,
            drafter,
            None,
        )
        .await
    }

    /// Like [`generate`](Self::generate), but assumes `cached_prefix_tokens`
    /// prompt tokens are already in KV cache for this `session`.
    pub async fn generate_with_cached_prefix(
        &self,
        target: &GenerationTarget,
        session: SessionId,
        prompt: &[u32],
        cached_prefix_tokens: usize,
        target_tokens: u32,
        drafter: &dyn DraftGenerator,
    ) -> Result<GenerationReport> {
        self.generate_with_commit_hook_and_cached_prefix(
            target,
            session,
            prompt,
            cached_prefix_tokens,
            target_tokens,
            drafter,
            None,
        )
        .await
    }

    /// Like [`generate`](Self::generate), but calls `on_commit` every time a
    /// speculative round commits one or more new tokens.
    pub async fn generate_with_commit_hook(
        &self,
        target: &GenerationTarget,
        session: SessionId,
        prompt: &[u32],
        target_tokens: u32,
        drafter: &dyn DraftGenerator,
        mut on_commit: CommitHook<'_>,
    ) -> Result<GenerationReport> {
        self.generate_with_commit_hook_and_cached_prefix(
            target,
            session,
            prompt,
            0,
            target_tokens,
            drafter,
            on_commit.take(),
        )
        .await
    }

    /// Like [`generate_with_commit_hook`](Self::generate_with_commit_hook),
    /// but skips prefill for an existing cached prompt prefix.
    #[allow(clippy::too_many_arguments)]
    pub async fn generate_with_commit_hook_and_cached_prefix(
        &self,
        target: &GenerationTarget,
        session: SessionId,
        prompt: &[u32],
        cached_prefix_tokens: usize,
        target_tokens: u32,
        drafter: &dyn DraftGenerator,
        on_commit: CommitHook<'_>,
    ) -> Result<GenerationReport> {
        self.generate_with_commit_hook_and_cached_prefix_tracked(
            target,
            session,
            prompt,
            cached_prefix_tokens,
            target_tokens,
            drafter,
            on_commit,
            None,
        )
        .await
    }

    /// Like [`generate_with_commit_hook_and_cached_prefix`](Self::generate_with_commit_hook_and_cached_prefix),
    /// but keeps an [`ActiveSessionHandle`] synchronized across failover session rotations.
    #[allow(clippy::too_many_arguments)]
    pub async fn generate_with_commit_hook_and_cached_prefix_tracked(
        &self,
        target: &GenerationTarget,
        session: SessionId,
        prompt: &[u32],
        cached_prefix_tokens: usize,
        target_tokens: u32,
        drafter: &dyn DraftGenerator,
        mut on_commit: CommitHook<'_>,
        active_session: Option<Arc<ActiveSessionHandle>>,
    ) -> Result<GenerationReport> {
        match target {
            GenerationTarget::Pipeline(route) => {
                self.generate_pipeline_with_commit_hook(
                    route,
                    session,
                    prompt,
                    cached_prefix_tokens,
                    target_tokens,
                    drafter,
                    &mut on_commit,
                    active_session,
                )
                .await
            }
            GenerationTarget::WholeModel(peer) => {
                self.generate_whole_model_with_commit_hook(
                    peer,
                    session,
                    prompt,
                    target_tokens,
                    drafter,
                    &mut on_commit,
                )
                .await
            }
        }
    }
}
