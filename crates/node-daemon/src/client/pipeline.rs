//! Tensor-slice pipeline speculative-decoding driver: direct stage chaining,
//! wavefront prefill, fused or decoupled verification, shadow audits, and
//! sub-1.5s churn failover with KV replay.

use super::early_exit_sync::SkippedLayerKvBuffer;
use super::{
    call_kv_control_stage, call_stage, call_stage_within, short, ClientConfig, CommitHook,
    FailoverEvent, GenerationReport, SwarmClient, Tally,
};
use crate::audit::{self, AuditEnv, AuditFault, AuditLane, AuditSampler, StageTrace};
use anyhow::{anyhow, bail, Context, Result};
use compute_plane::{ProgressiveSpeculationPolicy, SpeculationContext, SpeculationPolicy};
use latency_engine::{AdaptiveDraftController, AsyncPrefillScheduler, SpeculativeCoordinator};
use protocol::{
    DataType, DiscoCommitRequest, DraftGenerator, DraftId, EarlyExitDecision, EvictCacheRequest,
    ForwardRequest, LayerRange, Message, PeerCapability, PeerId, PipelineHop, SequenceOffset,
    SessionId, SpeculativeBatch, TensorPayload, VerificationResult, VerifyBatchRequest,
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::task::JoinSet;
use tracing::{debug, warn};

const DEFAULT_CHAINED_STAGE_TIMEOUT: Duration = Duration::from_secs(60);
const DEFAULT_SINGLE_STAGE_TIMEOUT: Duration = Duration::from_secs(45);
const CPU_PREFILL_CHUNK_TOKENS: usize = 64;

static RECOVERY_SESSION_SEQ: AtomicU64 = AtomicU64::new(1);

/// Resolve the chained forward timeout (CPU-safe 60s default, configurable via `--stage-timeout-secs`).
pub(super) fn resolve_chained_forward_timeout(
    cfg: &ClientConfig,
    transport_timeout: Duration,
    route_len: usize,
) -> Duration {
    match cfg.stage_timeout {
        Some(explicit) => explicit,
        None => DEFAULT_CHAINED_STAGE_TIMEOUT
            .max(transport_timeout.saturating_mul(u32::try_from(route_len.max(1)).unwrap_or(1))),
    }
}

/// Resolve the non-chained single-stage forward / wavefront prefill timeout (45s default, configurable via `--stage-timeout-secs`).
pub(super) fn resolve_single_stage_timeout(
    cfg: &ClientConfig,
    transport_timeout: Duration,
) -> Duration {
    match cfg.stage_timeout {
        Some(explicit) => explicit,
        None => DEFAULT_SINGLE_STAGE_TIMEOUT.max(transport_timeout),
    }
}

/// Choose prefill chunk size dynamically: `64` tokens for `>= 256`-token prompts when any real stage
/// runs on CPU (so large RAG contexts never stall a single hop), `64` tokens on Wi-Fi/VPN overlays
/// or `aswt-int8` bursts (`>= 128`-token prompts) for MTU-friendly framing, and `128..=256` otherwise.
#[cfg(test)]
pub(super) fn effective_prefill_chunk(
    cfg: &ClientConfig,
    route: &[PeerCapability],
    prompt_len: usize,
) -> usize {
    effective_prefill_chunk_with_retries(cfg, route, prompt_len, 0)
}

pub(super) fn effective_prefill_chunk_with_retries(
    cfg: &ClientConfig,
    route: &[PeerCapability],
    prompt_len: usize,
    oom_retries: u32,
) -> usize {
    let base = if cfg.prefill_chunk != 256 {
        cfg.prefill_chunk.max(1)
    } else {
        let has_cpu_candle_stage = route.first().is_some_and(|s| s.token_input)
            && route.iter().any(|s| s.available_vram_mb == 0);
        if has_cpu_candle_stage && prompt_len >= 256 {
            CPU_PREFILL_CHUNK_TOKENS
        } else {
            let wifi_or_int8 = cfg.mtu_profile != control_plane::MtuProfile::Lan
                || cfg.wire_quant_mode == protocol::WireQuantMode::Int8;
            if wifi_or_int8 && prompt_len >= 128 {
                CPU_PREFILL_CHUNK_TOKENS
            } else {
                cfg.prefill_chunk.clamp(128, 256)
            }
        }
    };
    super::session_gc::clamp_prefill_chunk_for_vram(base, route, oom_retries)
}

fn classify_anyhow_fault(err: &anyhow::Error) -> control_plane::TransportFaultClass {
    for cause in err.chain() {
        if let Some(te) = cause.downcast_ref::<control_plane::TransportError>() {
            return te.fault_class();
        }
    }
    let msg_raw = format!("{err:#}");
    if control_plane::is_offset_mismatch_message(&msg_raw) {
        return control_plane::TransportFaultClass::OffsetMismatch {
            cache_holds: control_plane::parse_offset_mismatch_cache_holds(&msg_raw),
        };
    }
    if control_plane::is_worker_overload_timeout_message(&msg_raw) {
        return control_plane::TransportFaultClass::WorkerOverloadTimeout;
    }
    let msg = msg_raw.to_ascii_lowercase();
    if msg.contains("layer_mismatch") || msg.contains("layermismatch") {
        return control_plane::TransportFaultClass::HardStageFailure;
    }
    if msg.contains("unsupported wire")
        || msg.contains("codec")
        || msg.contains("slice had bytes remaining")
    {
        return control_plane::TransportFaultClass::CodecMismatch;
    }
    if msg.contains("timed out") || msg.contains("stream i/o") || msg.contains("reset") {
        return control_plane::TransportFaultClass::TransientTransport;
    }
    control_plane::TransportFaultClass::HardStageFailure
}

fn next_recovery_session_id(previous: SessionId) -> SessionId {
    let seq = RECOVERY_SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
    let candidate = previous.0 ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x517C_C1B7_2722_0A95;
    if candidate == previous.0 {
        SessionId(previous.0.wrapping_add(1))
    } else {
        SessionId(candidate)
    }
}

/// Result of running activations through every stage.
pub(super) struct PipelineOut {
    pub(super) activations: TensorPayload,
    /// Set when the terminal stage verified drafts in the same call.
    pub(super) verification: Option<VerificationResult>,
    /// Set when a non-terminal stage exited early with a high-confidence token decision.
    pub(super) early_exit: Option<EarlyExitDecision>,
    /// Index of the stage in `route` that exited early.
    pub(super) exited_stage: Option<usize>,
    /// Per-stage compute, network transit, and wire quantization telemetry for this call.
    pub(super) stage_telemetry: Vec<protocol::StageHopTelemetry>,
    /// Client-to-stage-0 (or sum of client-to-stage) network transit microseconds.
    pub(super) client_net_micros: u64,
    /// Stage-to-stage hops executed directly (`Stage i -> Stage i+1`).
    pub(super) direct_hops: usize,
    /// Stage-to-stage hops relayed through the client/gateway.
    pub(super) relayed_hops: usize,
    /// Aggregated Hybrid MoE runtime telemetry across traversed stages (if MoE is active).
    pub(super) moe_telemetry: Option<protocol::moe::MoeTelemetrySnapshot>,
}

/// A failure being recovered from; completed once the new route is primed.
pub(super) struct PendingFailover {
    started: Instant,
    failed: Vec<PeerId>,
    replacements: Vec<PeerId>,
    cause: String,
}

/// Why a pipeline step failed.
pub(super) enum StepError {
    /// A stage, link or verifier misbehaved: recover and carry on.
    Stage(anyhow::Error),
    /// The local draft model failed; no peer can fix that.
    Fatal(anyhow::Error),
}

/// Everything a pipeline generation mutates, so one step can be retried.
pub(super) struct PipelineRun {
    session: SessionId,
    route: Vec<PeerCapability>,
    chain: bool,
    /// Prompt plus committed tokens; the last one is the uncached `p`-th.
    context: Vec<u32>,
    /// Prefix tokens already present in the stage KV cache for this session.
    cached_prefix_tokens: usize,
    /// Stage caches hold exactly `context.len() - 1` tokens.
    synced: bool,
    /// Stage caches may hold stale state and must be emptied before replay.
    needs_reset: bool,
    recoveries: u32,
    oom_retries: u32,
    lease_tracker: super::session_gc::SessionLeaseTracker,
    pending: Option<PendingFailover>,
    coordinator: SpeculativeCoordinator,
    draft_ctrl: AdaptiveDraftController,
    speculation_policy: ProgressiveSpeculationPolicy,
    round_index: u32,
    sampler: AuditSampler,
    lane: AuditLane,
    early_exit_sync: SkippedLayerKvBuffer,
    tally: Tally,
    hit_stop: bool,
    run: super::RunState,
    active_session: Option<std::sync::Arc<super::ActiveSessionHandle>>,
    pld_proposer: Option<compute_plane::NgramDraftProposer>,
    pld_throttle: Option<compute_plane::AutoThrottleController>,
    pld_verifier: Option<compute_plane::SpeculativeVerifier>,
}

pub(super) fn penalty_tail(context: &[u32], penalty: f32) -> Vec<u32> {
    if !penalty.is_finite() || penalty <= 0.0 || (penalty - 1.0).abs() <= 1e-6 {
        return Vec::new();
    }
    const MAX_PENALTY_WINDOW: usize = 256;
    let start = context.len().saturating_sub(MAX_PENALTY_WINDOW);
    context[start..].to_vec()
}

fn verification_context_tail(
    context: &[u32],
    penalty: f32,
    has_grammar: bool,
    prompt_token_len: u32,
) -> Vec<u32> {
    if !has_grammar {
        return penalty_tail(context, penalty);
    }
    let gen_len = context.len().saturating_sub(prompt_token_len as usize);
    let use_penalty = penalty.is_finite() && penalty > 0.0 && (penalty - 1.0).abs() > 1e-6;
    let win = if use_penalty {
        256.max(gen_len)
    } else {
        gen_len
    };
    context[context.len().saturating_sub(win)..].to_vec()
}

/// A route must be contiguous, start at 0 and end at `total_layers`.
pub(super) fn verify_route(route: &[PeerCapability], total_layers: u16) -> Result<()> {
    let mut next = 0u16;
    for stage in route {
        let LayerRange { start, end } = stage.layer_range;
        if start != next {
            bail!("route is not contiguous: expected a stage starting at layer {next}, got {start}..{end}");
        }
        next = end;
    }
    if next != total_layers {
        bail!("route ends at layer {next}, model has {total_layers}");
    }
    Ok(())
}

impl SwarmClient {
    /// Send activations through every stage: one hop at a time via this node
    /// (`chained == false`, also what audits need), or in a single call that
    /// the stages relay to each other. With `verify`, the terminal stage also
    /// checks those draft tokens and answers with a [`VerificationResult`].
    #[allow(clippy::too_many_arguments)]
    async fn run_pipeline(
        &self,
        route: &[PeerCapability],
        session: SessionId,
        offset: u32,
        activations: TensorPayload,
        tally: &mut Tally,
        chained: bool,
        mut trace: Option<&mut Vec<StageTrace>>,
        verify: Option<&[u32]>,
        discard: bool,
        repetition_penalty: f32,
        penalty_tokens: &[u32],
        draft_id: Option<DraftId>,
        draft_probs: &[f32],
        early_exit_sync: Option<&SkippedLayerKvBuffer>,
        early_exit_threshold: f32,
        terminal_sample: Option<protocol::TerminalSampleParams>,
    ) -> Result<PipelineOut> {
        let can_chain = chained
            && route.len() > 1
            && !early_exit_sync.is_some_and(SkippedLayerKvBuffer::has_pending_catchup);
        if can_chain {
            return self
                .run_chained(
                    route,
                    session,
                    offset,
                    activations,
                    tally,
                    verify,
                    discard,
                    repetition_penalty,
                    penalty_tokens,
                    draft_id,
                    draft_probs,
                    early_exit_threshold,
                    terminal_sample,
                )
                .await;
        }
        let mut activations = activations;
        let mut verification = None;
        let mut collected_telemetry = Vec::with_capacity(route.len());
        let mut total_client_net_micros = 0u64;
        let mut merged_moe: Option<protocol::moe::MoeTelemetrySnapshot> = None;
        for (i, stage) in route.iter().enumerate() {
            let (stage_offset, stage_input) = if let Some(sync) = early_exit_sync {
                let (off, prepared) = sync.prepare_stage_input(i, activations)?;
                let prepared =
                    if off < offset && self.cfg.quantize && prepared.dtype == DataType::Fp32 {
                        let quantizer = self.input.quantizer.clone();
                        let rtt_ms = self.net.effective_wan_rtt_ms(&stage.peer_id);
                        tokio::task::spawn_blocking(move || {
                            quantizer.quantize_adaptive(&prepared, rtt_ms)
                        })
                        .await
                        .context("quantize catch-up task panicked")??
                    } else {
                        prepared
                    };
                (off, prepared)
            } else {
                (offset, activations)
            };
            let remote = self.is_remote(&stage.peer_id);
            if remote {
                tally.add(&stage_input);
            }
            let input = trace.is_some().then(|| stage_input.clone());
            let is_last = i + 1 == route.len();
            let verify_here = is_last.then(|| verify.map(<[u32]>::to_vec)).flatten();
            let terminal_sample_here = is_last.then(|| terminal_sample.clone()).flatten();
            let needs_terminal_eval = verify_here.is_some() || terminal_sample_here.is_some();
            let rep_pen = if needs_terminal_eval {
                repetition_penalty
            } else {
                1.0
            };
            let pen_toks = if needs_terminal_eval
                && ((rep_pen - 1.0).abs() > 1e-6 || self.cfg.grammar.is_some())
            {
                penalty_tokens.to_vec()
            } else {
                Vec::new()
            };
            let req_wire_dtype = self.effective_request_wire_dtype(route);
            let request = Message::ForwardRequest(ForwardRequest {
                session_id: session,
                sequence_offset: SequenceOffset(stage_offset),
                layer_range: stage.layer_range,
                activations: stage_input,
                remaining_hops: Vec::new(),
                verify_draft_tokens: verify_here.clone(),
                discard_output: discard && is_last,
                repetition_penalty: rep_pen,
                penalty_tokens: pen_toks.clone(),
                draft_id,
                draft_probs: if is_last && verify_here.is_some() {
                    draft_probs.to_vec()
                } else {
                    Vec::new()
                },
                adapter_id: self.cfg.adapter_id.clone(),
                early_exit_threshold,
                grammar: if is_last && needs_terminal_eval {
                    self.cfg.grammar.clone()
                } else {
                    None
                },
                prompt_token_len: self.cfg.prompt_token_len,
                wire_dtype: req_wire_dtype,
                terminal_sample: terminal_sample_here,
            });
            let stage_timeout =
                resolve_single_stage_timeout(&self.cfg, self.net.transport().request_timeout());
            let call_started = Instant::now();
            let reply = call_stage_within(
                &self.net,
                self.local.as_ref(),
                &stage.peer_id,
                request,
                stage_timeout,
            )
            .await
            .with_context(|| {
                format!(
                    "forward through layers {:?} on {}",
                    stage.layer_range,
                    short(&stage.peer_id)
                )
            })?;
            let call_elapsed_micros = call_started.elapsed().as_micros() as u64;
            let Message::ForwardResponse(resp) = reply else {
                bail!(
                    "stage {} answered a forward with {:?}",
                    short(&stage.peer_id),
                    reply.message_type()
                );
            };
            self.net.registry().record_stage_forward(&stage.peer_id, 1);
            if resp.stage_kv_fp16_bytes > 0 || resp.stage_kv_stored_bytes > 0 {
                self.net.registry().record_gateway_kv_snapshot(
                    resp.stage_kv_stored_bytes,
                    resp.stage_kv_fp16_bytes,
                );
            }
            if remote {
                tally.add(&resp.activations);
            }
            let stage_compute_micros = resp
                .stage_telemetry
                .first()
                .map_or(resp.compute_micros, |s| s.compute_micros);
            let hop_net_micros = call_elapsed_micros.saturating_sub(stage_compute_micros);
            if i == 0 {
                total_client_net_micros = hop_net_micros;
            }
            if let Some(mut hop) = resp.stage_telemetry.into_iter().next() {
                if i > 0 {
                    hop.downstream_network_micros =
                        hop.downstream_network_micros.saturating_add(hop_net_micros);
                }
                collected_telemetry.push(hop);
            } else {
                collected_telemetry.push(protocol::StageHopTelemetry {
                    peer_id: stage.peer_id.clone(),
                    layer_range: stage.layer_range,
                    compute_micros: resp.compute_micros,
                    downstream_network_micros: if i > 0 { hop_net_micros } else { 0 },
                    outbound_wire_dtype: None,
                    outbound_wire_bytes: if is_last {
                        0
                    } else {
                        resp.activations.wire_bytes() as u64
                    },
                    retransmits: 0,
                    loss_rate: 0.0,
                    effective_mtu: 0,
                    offload_h2d_ms: 0.0,
                    ram_offloaded_layers: 0,
                });
            }
            if let Some(decision) = resp.early_exit {
                return Ok(PipelineOut {
                    activations: resp.activations,
                    verification: None,
                    early_exit: Some(decision),
                    exited_stage: Some(i),
                    stage_telemetry: collected_telemetry,
                    client_net_micros: total_client_net_micros,
                    direct_hops: 0,
                    relayed_hops: i,
                    moe_telemetry: resp.moe_telemetry,
                });
            }
            if verify_here.is_some() && resp.verification.is_none() {
                bail!(
                    "stage {} did not verify the drafts it was sent",
                    short(&stage.peer_id)
                );
            }
            if let (Some(trace), Some(input)) = (trace.as_deref_mut(), input) {
                trace.push(StageTrace {
                    peer: stage.peer_id.clone(),
                    range: stage.layer_range,
                    input,
                    output: resp.activations.clone(),
                    verify_tokens: verify_here,
                    verification: resp.verification.clone(),
                    repetition_penalty: rep_pen,
                    penalty_tokens: pen_toks,
                });
            }
            verification = resp.verification;
            activations = resp.activations;
            if let Some(stage_moe) = resp.moe_telemetry {
                match merged_moe {
                    Some(ref mut acc) => acc.merge_stage(&stage_moe),
                    None => merged_moe = Some(stage_moe),
                }
            }
        }
        Ok(PipelineOut {
            activations,
            verification,
            early_exit: None,
            exited_stage: None,
            stage_telemetry: collected_telemetry,
            client_net_micros: total_client_net_micros,
            direct_hops: 0,
            relayed_hops: route.len().saturating_sub(1),
            moe_telemetry: merged_moe,
        })
    }

    /// One call to the first stage; every stage forwards to the next and the
    /// last one's response comes back along the same path.
    #[allow(clippy::too_many_arguments)]
    async fn run_chained(
        &self,
        route: &[PeerCapability],
        session: SessionId,
        offset: u32,
        activations: TensorPayload,
        tally: &mut Tally,
        verify: Option<&[u32]>,
        discard: bool,
        repetition_penalty: f32,
        penalty_tokens: &[u32],
        draft_id: Option<DraftId>,
        draft_probs: &[f32],
        early_exit_threshold: f32,
        terminal_sample: Option<protocol::TerminalSampleParams>,
    ) -> Result<PipelineOut> {
        let first = &route[0];
        let hops: Vec<PipelineHop> = route[1..]
            .iter()
            .map(|s| PipelineHop {
                peer_id: s.peer_id.clone(),
                listen_addr: s.listen_addr.clone(),
                layer_range: s.layer_range,
            })
            .collect();
        let remote = self.is_remote(&first.peer_id);
        if remote {
            tally.add(&activations);
        }
        let needs_terminal_eval = verify.is_some() || terminal_sample.is_some();
        let rep_pen = if needs_terminal_eval {
            repetition_penalty
        } else {
            1.0
        };
        let pen_toks = if needs_terminal_eval
            && ((rep_pen - 1.0).abs() > 1e-6 || self.cfg.grammar.is_some())
        {
            penalty_tokens.to_vec()
        } else {
            Vec::new()
        };
        let req_wire_dtype = self.effective_request_wire_dtype(route);
        let request = Message::ForwardRequest(ForwardRequest {
            session_id: session,
            sequence_offset: SequenceOffset(offset),
            layer_range: first.layer_range,
            activations,
            remaining_hops: hops,
            verify_draft_tokens: verify.map(<[u32]>::to_vec),
            discard_output: discard,
            repetition_penalty: rep_pen,
            penalty_tokens: pen_toks,
            draft_id,
            draft_probs: if verify.is_some() {
                draft_probs.to_vec()
            } else {
                Vec::new()
            },
            adapter_id: self.cfg.adapter_id.clone(),
            early_exit_threshold,
            grammar: if needs_terminal_eval {
                self.cfg.grammar.clone()
            } else {
                None
            },
            prompt_token_len: self.cfg.prompt_token_len,
            wire_dtype: req_wire_dtype,
            terminal_sample,
        });
        // The nested exchange crosses every stage, so it gets a hop budget each.
        let timeout = resolve_chained_forward_timeout(
            &self.cfg,
            self.net.transport().request_timeout(),
            route.len(),
        );
        let call_started = Instant::now();
        let reply = call_stage_within(
            &self.net,
            self.local.as_ref(),
            &first.peer_id,
            request,
            timeout,
        )
        .await
        .with_context(|| format!("chained forward starting at {}", short(&first.peer_id)))?;
        let call_elapsed_micros = call_started.elapsed().as_micros() as u64;
        let Message::ForwardResponse(resp) = reply else {
            bail!("chained forward answered with {:?}", reply.message_type());
        };
        for stage in route {
            self.net.registry().record_stage_forward(&stage.peer_id, 1);
        }
        if resp.stage_kv_fp16_bytes > 0 || resp.stage_kv_stored_bytes > 0 {
            self.net
                .registry()
                .record_gateway_kv_snapshot(resp.stage_kv_stored_bytes, resp.stage_kv_fp16_bytes);
        }
        if remote {
            tally.add(&resp.activations);
        }
        for hop in resp
            .stage_telemetry
            .iter()
            .take(resp.stage_telemetry.len().saturating_sub(1))
        {
            tally.add_wire_hop(hop.outbound_wire_dtype, hop.outbound_wire_bytes);
        }
        let reported_total_micros: u64 = resp
            .stage_telemetry
            .iter()
            .map(|s| s.compute_micros.saturating_add(s.downstream_network_micros))
            .sum();
        let client_net_micros = call_elapsed_micros.saturating_sub(reported_total_micros);
        if let Some(decision) = resp.early_exit {
            let exited_stage = route.iter().position(|s| s.layer_range == resp.layer_range);
            return Ok(PipelineOut {
                activations: resp.activations,
                verification: None,
                early_exit: Some(decision),
                exited_stage,
                stage_telemetry: resp.stage_telemetry,
                client_net_micros,
                direct_hops: exited_stage.unwrap_or_else(|| route.len().saturating_sub(1)),
                relayed_hops: 0,
                moe_telemetry: resp.moe_telemetry,
            });
        }
        if verify.is_some() && resp.verification.is_none() {
            bail!("the terminal stage did not verify the drafts it was sent");
        }
        Ok(PipelineOut {
            activations: resp.activations,
            verification: resp.verification,
            early_exit: None,
            exited_stage: None,
            stage_telemetry: resp.stage_telemetry,
            client_net_micros,
            direct_hops: route.len().saturating_sub(1),
            relayed_hops: 0,
            moe_telemetry: resp.moe_telemetry,
        })
    }

    /// Roll every stage's KV cache back to `to_len` tokens (0 forgets the session).
    async fn rollback(
        &self,
        route: &[PeerCapability],
        session: SessionId,
        to_len: u32,
    ) -> Result<()> {
        let mut evictions = JoinSet::new();
        for stage in route {
            let (net, local, peer) = (self.net.clone(), self.local.clone(), stage.peer_id.clone());
            evictions.spawn(async move {
                let evict = Message::EvictCacheRequest(EvictCacheRequest {
                    session_id: session,
                    before_offset: to_len,
                });
                call_kv_control_stage(&net, local.as_ref(), &peer, evict)
                    .await
                    .map(|_| ())
                    .map_err(|e| anyhow!("evict on {}: {e}", short(&peer)))
            });
        }
        while let Some(done) = evictions.join_next().await {
            done.context("evict task panicked")??;
        }
        Ok(())
    }

    /// Idempotently settle every stage's KV cache length for `(session, draft_id)`.
    async fn commit_disco_kv(
        &self,
        route: &[PeerCapability],
        session: SessionId,
        draft_id: DraftId,
        committed_kv_len: u32,
    ) -> Result<()> {
        let mut commits = JoinSet::new();
        for stage in route {
            let (net, local, peer) = (self.net.clone(), self.local.clone(), stage.peer_id.clone());
            commits.spawn(async move {
                let commit = Message::DiscoCommitRequest(DiscoCommitRequest {
                    session_id: session,
                    draft_id,
                    committed_kv_len,
                });
                call_stage(&net, local.as_ref(), &peer, commit)
                    .await
                    .map(|_| ())
                    .map_err(|e| anyhow!("disco commit on {}: {e}", short(&peer)))
            });
        }
        while let Some(done) = commits.join_next().await {
            done.context("disco commit task panicked")??;
        }
        Ok(())
    }
    /// Feed `tokens` through the route as chunked prefill starting at offset 0.
    /// When relaying unchained across multiple stages with multiple chunks, overlaps
    /// micro-batches in wavefront order (`Stage s` handles `B+1` while `Stage s+1`
    /// handles `B`).
    #[allow(clippy::too_many_arguments)]
    async fn prefill(
        &self,
        route: &[PeerCapability],
        session: SessionId,
        tokens: &[u32],
        prefix_offset: u32,
        chained: bool,
        oom_retries: u32,
        tally: &mut Tally,
        stage_telemetry: &mut super::StageTelemetryAccumulator,
    ) -> Result<(u32, u32)> {
        let chunk_size =
            effective_prefill_chunk_with_retries(&self.cfg, route, tokens.len(), oom_retries);
        let stage_timeout =
            resolve_single_stage_timeout(&self.cfg, self.net.transport().request_timeout());
        let scheduler = AsyncPrefillScheduler::new(chunk_size);
        let chunk_ranges = scheduler.plan_prefill_chunks(tokens.len());
        let token_input = route.first().is_some_and(|s| s.token_input);
        let rtt_ms = self.first_hop_rtt_ms(route);

        if !chained && route.len() > 1 && chunk_ranges.len() > 1 {
            let num_chunks = chunk_ranges.len();
            let mut stage_inputs: Vec<Option<TensorPayload>> = vec![None; num_chunks];
            for (c_idx, &(start, end)) in chunk_ranges.iter().enumerate() {
                let offset = prefix_offset
                    .checked_add(u32::try_from(start).context("prompt too long")?)
                    .ok_or_else(|| anyhow!("prompt too long"))?;
                stage_inputs[c_idx] = Some(
                    self.input
                        .build_for_rtt(token_input, &tokens[start..end], offset, rtt_ms)
                        .await?,
                );
            }

            let wavefront = scheduler.plan_wavefront_steps(tokens.len(), route.len());
            for step_ops in wavefront {
                let mut tasks: JoinSet<Result<(usize, usize, Option<TensorPayload>)>> =
                    JoinSet::new();
                for op in step_ops {
                    let stage = &route[op.stage_idx];
                    let acts = stage_inputs[op.chunk_idx]
                        .take()
                        .ok_or_else(|| anyhow!("missing activation for chunk {}", op.chunk_idx))?;
                    if self.is_remote(&stage.peer_id) {
                        tally.add(&acts);
                    }
                    let offset = prefix_offset
                        .checked_add(u32::try_from(op.start).context("prompt too long")?)
                        .ok_or_else(|| anyhow!("prompt too long"))?;
                    let is_terminal = op.stage_idx + 1 == route.len();
                    let req_wire_dtype = self.effective_request_wire_dtype(route);
                    let req = Message::ForwardRequest(ForwardRequest {
                        session_id: session,
                        sequence_offset: SequenceOffset(offset),
                        layer_range: stage.layer_range,
                        activations: acts,
                        remaining_hops: Vec::new(),
                        verify_draft_tokens: None,
                        discard_output: is_terminal,
                        repetition_penalty: 1.0,
                        penalty_tokens: Vec::new(),
                        draft_id: None,
                        draft_probs: Vec::new(),
                        adapter_id: self.cfg.adapter_id.clone(),
                        early_exit_threshold: 1.0,
                        grammar: None,
                        prompt_token_len: 0,
                        wire_dtype: req_wire_dtype,
                        terminal_sample: None,
                    });
                    let (net, local, peer, range) = (
                        self.net.clone(),
                        self.local.clone(),
                        stage.peer_id.clone(),
                        stage.layer_range,
                    );
                    let remote = self.is_remote(&peer);
                    tasks.spawn(async move {
                        let reply =
                            call_stage_within(&net, local.as_ref(), &peer, req, stage_timeout)
                                .await
                                .with_context(|| {
                                    format!(
                                        "wavefront prefill chunk {}..{} through layers {:?} on {}",
                                        op.start,
                                        op.end,
                                        range,
                                        short(&peer)
                                    )
                                })?;
                        let Message::ForwardResponse(resp) = reply else {
                            bail!(
                                "stage {} answered prefill with {:?}",
                                short(&peer),
                                reply.message_type()
                            );
                        };
                        net.registry().record_stage_forward(&peer, 1);
                        Ok((
                            op.chunk_idx,
                            usize::from(remote),
                            (!is_terminal).then_some(resp.activations),
                        ))
                    });
                }

                while let Some(done) = tasks.join_next().await {
                    let (chunk_idx, was_remote, next_acts) =
                        done.context("prefill task panicked")??;
                    if let Some(acts) = next_acts {
                        if was_remote != 0 {
                            tally.add(&acts);
                        }
                        stage_inputs[chunk_idx] = Some(acts);
                    }
                }
            }
            return Ok((num_chunks as u32, 0));
        }
        if chained
            && route.len() > 1
            && chunk_ranges.len() > 1
            && self.local.is_some()
            && route[0].peer_id == *self.net.local_peer_id()
        {
            let chained_timeout = resolve_chained_forward_timeout(
                &self.cfg,
                self.net.transport().request_timeout(),
                route.len() - 1,
            );
            let downstream_hops: Vec<PipelineHop> = route[2..]
                .iter()
                .map(|s| PipelineHop {
                    peer_id: s.peer_id.clone(),
                    layer_range: s.layer_range,
                    listen_addr: s.listen_addr.clone(),
                })
                .collect();
            let req_wire_dtype = self.effective_request_wire_dtype(route);
            let mut pending_quic: Option<tokio::task::JoinHandle<Result<()>>> = None;
            let mut chunks = 0u32;
            let mut chained_chunks = 0u32;

            for (start, end) in chunk_ranges {
                let offset = prefix_offset
                    .checked_add(u32::try_from(start).context("prompt too long")?)
                    .ok_or_else(|| anyhow!("prompt too long"))?;
                let acts = self
                    .input
                    .build_for_rtt(token_input, &tokens[start..end], offset, rtt_ms)
                    .await?;
                let stage0_req = Message::ForwardRequest(ForwardRequest {
                    session_id: session,
                    sequence_offset: SequenceOffset(offset),
                    layer_range: route[0].layer_range,
                    activations: acts,
                    remaining_hops: Vec::new(),
                    verify_draft_tokens: None,
                    discard_output: false,
                    repetition_penalty: 1.0,
                    penalty_tokens: Vec::new(),
                    draft_id: None,
                    draft_probs: Vec::new(),
                    adapter_id: self.cfg.adapter_id.clone(),
                    early_exit_threshold: 1.0,
                    grammar: None,
                    prompt_token_len: 0,
                    wire_dtype: req_wire_dtype,
                    terminal_sample: None,
                });
                let stage0_reply = call_stage_within(
                    &self.net,
                    self.local.as_ref(),
                    &route[0].peer_id,
                    stage0_req,
                    stage_timeout,
                )
                .await
                .with_context(|| format!("prefill chunk {start}..{end} stage 0"))?;
                let Message::ForwardResponse(stage0_resp) = stage0_reply else {
                    bail!(
                        "stage {} answered prefill with {:?}",
                        short(&route[0].peer_id),
                        stage0_reply.message_type()
                    );
                };
                self.net
                    .registry()
                    .record_stage_forward(&route[0].peer_id, 1);
                if !stage0_resp.stage_telemetry.is_empty() {
                    stage_telemetry.record(route, &stage0_resp.stage_telemetry, 0);
                }

                let next_stage = &route[1];
                if self.is_remote(&next_stage.peer_id) {
                    tally.add(&stage0_resp.activations);
                }
                let downstream_req = Message::ForwardRequest(ForwardRequest {
                    session_id: session,
                    sequence_offset: SequenceOffset(offset),
                    layer_range: next_stage.layer_range,
                    activations: stage0_resp.activations,
                    remaining_hops: downstream_hops.clone(),
                    verify_draft_tokens: None,
                    discard_output: true,
                    repetition_penalty: 1.0,
                    penalty_tokens: Vec::new(),
                    draft_id: None,
                    draft_probs: Vec::new(),
                    adapter_id: self.cfg.adapter_id.clone(),
                    early_exit_threshold: 1.0,
                    grammar: None,
                    prompt_token_len: 0,
                    wire_dtype: req_wire_dtype,
                    terminal_sample: None,
                });
                let net = self.net.clone();
                let local = self.local.clone();
                let next_peer = next_stage.peer_id.clone();
                let prev_task = pending_quic.take();
                pending_quic = Some(tokio::spawn(async move {
                    if let Some(prev) = prev_task {
                        prev.await.context("previous chunk QUIC task panicked")??;
                    }
                    let reply = call_stage_within(
                        &net,
                        local.as_ref(),
                        &next_peer,
                        downstream_req,
                        chained_timeout,
                    )
                    .await
                    .with_context(|| {
                        format!(
                            "prefill chunk {start}..{end} downstream QUIC flush to {}",
                            short(&next_peer)
                        )
                    })?;
                    let Message::ForwardResponse(resp) = reply else {
                        bail!(
                            "stage {} answered prefill with {:?}",
                            short(&next_peer),
                            reply.message_type()
                        );
                    };
                    net.registry().record_stage_forward(&next_peer, 1);
                    let _ = resp;
                    Ok(())
                }));
                chunks += 1;
                chained_chunks += 1;
            }
            if let Some(last) = pending_quic {
                last.await.context("final chunk QUIC task panicked")??;
            }
            return Ok((chunks, chained_chunks));
        }

        let (mut chunks, mut chained_chunks) = (0, 0);
        // Stages need their cache offset to match, so chunks run in order.
        for (start, end) in chunk_ranges {
            let offset = prefix_offset
                .checked_add(u32::try_from(start).context("prompt too long")?)
                .ok_or_else(|| anyhow!("prompt too long"))?;
            let acts = self
                .input
                .build_for_rtt(token_input, &tokens[start..end], offset, rtt_ms)
                .await?;
            // Prefill output is never used, so the terminal stage need not send it.
            let out = self
                .run_pipeline(
                    route,
                    session,
                    offset,
                    acts,
                    tally,
                    chained,
                    None,
                    None,
                    true,
                    1.0,
                    &[],
                    None,
                    &[],
                    None,
                    1.0,
                    None,
                )
                .await
                .with_context(|| format!("prefill chunk {start}..{end}"))?;
            stage_telemetry.record(route, &out.stage_telemetry, out.client_net_micros);
            chunks += 1;
            if chained && route.len() > 1 {
                chained_chunks += 1;
            }
        }
        Ok((chunks, chained_chunks))
    }

    fn audit_env<'a>(&'a self, route: &[PeerCapability]) -> AuditEnv<'a> {
        AuditEnv {
            net: &self.net,
            local: self.local.as_ref(),
            input: &self.input,
            token_input: route.first().is_some_and(|s| s.token_input),
            prefill_chunk: self.cfg.prefill_chunk,
        }
    }

    /// Stages of the current route that have a warm standby.
    fn standby_stages(&self) -> usize {
        let Ok(total_layers) = self.total_layers() else {
            return 0;
        };
        self.net
            .route_with_backups(total_layers)
            .map(|stages| stages.iter().filter(|s| !s.backups.is_empty()).count())
            .unwrap_or(0)
    }

    /// Speculative decoding through a tensor-slice pipeline, surviving the
    /// loss of stage peers (see the module docs).
    pub async fn generate_pipeline(
        &self,
        route: &[PeerCapability],
        session: SessionId,
        prompt: &[u32],
        target_tokens: u32,
        drafter: &dyn DraftGenerator,
    ) -> Result<GenerationReport> {
        self.generate_pipeline_with_commit_hook(
            route,
            session,
            prompt,
            0,
            target_tokens,
            drafter,
            &mut None,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn generate_pipeline_with_commit_hook(
        &self,
        route: &[PeerCapability],
        session: SessionId,
        prompt: &[u32],
        cached_prefix_tokens: usize,
        target_tokens: u32,
        drafter: &dyn DraftGenerator,
        on_commit: &mut CommitHook<'_>,
        active_session: Option<std::sync::Arc<super::ActiveSessionHandle>>,
    ) -> Result<GenerationReport> {
        if prompt.is_empty() {
            bail!("prompt must contain at least one token");
        }
        let total_layers = self.total_layers()?;
        verify_route(route, total_layers)?;

        let mut active_route = route.to_vec();
        let mut pre_synced = false;
        let mut pre_cached_prefix = cached_prefix_tokens;
        let mut pre_prefill_chunks = 0u32;
        let mut pre_chained_rounds = 0u32;
        let mut pre_tally = Tally { wire: 0, fp32: 0 };

        let mut pre_stage_telemetry = super::StageTelemetryAccumulator::default();

        if cached_prefix_tokens == 0
            && self.cfg.prefill_disagg_threshold > 0
            && prompt.len() >= self.cfg.prefill_disagg_threshold
        {
            if let Some(pd_plan) = self.plan_disagg_for_swarm(total_layers, prompt.len()) {
                if pd_plan.disaggregated
                    && verify_route(&pd_plan.prefill_route, total_layers).is_ok()
                    && verify_route(&pd_plan.decode_route, total_layers).is_ok()
                {
                    let replay = prompt.len() - 1;
                    let prefill_chain = self.cfg.direct_chaining && pd_plan.prefill_route.len() > 1;
                    if replay > 0 {
                        if let Ok((chunks, chained_chunks)) = self
                            .prefill(
                                &pd_plan.prefill_route,
                                session,
                                &prompt[..replay],
                                0,
                                prefill_chain,
                                0,
                                &mut pre_tally,
                                &mut pre_stage_telemetry,
                            )
                            .await
                        {
                            match self
                                .migrate_pd_kv_state(
                                    &pd_plan.prefill_route,
                                    &pd_plan.decode_route,
                                    session,
                                )
                                .await
                            {
                                Ok(true) => {
                                    active_route = pd_plan.decode_route;
                                    pre_synced = true;
                                    pre_cached_prefix = replay;
                                    pre_prefill_chunks = chunks;
                                    pre_chained_rounds = chained_chunks;
                                }
                                Ok(false) => {
                                    let _ = self.rollback(&pd_plan.prefill_route, session, 0).await;
                                    active_route = pd_plan.decode_route;
                                }
                                Err(e) => {
                                    warn!(error = %format!("{e:#}"), "P/D KV snapshot handoff failed; falling back to decode route prefill");
                                    let _ = self.rollback(&pd_plan.prefill_route, session, 0).await;
                                    active_route = pd_plan.decode_route;
                                }
                            }
                        }
                    } else {
                        active_route = pd_plan.decode_route;
                    }
                }
            }
        }

        let mut run = self.begin(active_route.len());
        run.stage_telemetry = pre_stage_telemetry;
        let _inflight_route = super::InflightRouteGuard::new(
            self.net.clone(),
            active_route.iter().map(|p| p.peer_id.clone()).collect(),
        );
        run.report.standby_stages = self.standby_stages();
        run.report.prefill_chunks += pre_prefill_chunks;
        run.report.chained_rounds += pre_chained_rounds;
        let pld_proposer = if self.cfg.prompt_lookup.enabled {
            Some(
                compute_plane::NgramDraftProposer::try_new(self.cfg.prompt_lookup)
                    .map_err(|e| anyhow!("invalid PLD config: {e}"))?,
            )
        } else {
            None
        };
        let pld_throttle = self.cfg.prompt_lookup.enabled.then(|| {
            compute_plane::AutoThrottleController::for_pld(self.cfg.prompt_lookup.min_accept_rate)
        });
        let pld_verifier = if self.cfg.prompt_lookup.enabled || drafter.is_synthetic_mock() {
            Some(
                compute_plane::SpeculativeVerifier::new(
                    compute_plane::SamplingParams {
                        temperature: self.cfg.temperature,
                        top_p: self.cfg.top_p,
                        top_k: self.cfg.top_k,
                        repetition_penalty: self.cfg.repetition_penalty,
                        stop_tokens: self.cfg.stop_tokens.clone(),
                    },
                    session.0,
                )
                .map_err(|e| anyhow!("invalid PLD sampling params: {e}"))?,
            )
        } else {
            None
        };
        let mut lease_tracker = super::session_gc::SessionLeaseTracker::new();
        lease_tracker.register_route(session, &active_route);
        let mut st = PipelineRun {
            session,
            route: active_route.clone(),
            chain: self.cfg.direct_chaining && active_route.len() > 1,
            context: prompt.to_vec(),
            cached_prefix_tokens: pre_cached_prefix,
            synced: pre_synced,
            needs_reset: false,
            recoveries: 0,
            oom_retries: 0,
            lease_tracker,
            pending: None,
            coordinator: SpeculativeCoordinator::new(session),
            draft_ctrl: AdaptiveDraftController::new(self.cfg.draft_k.max(1)),
            speculation_policy: ProgressiveSpeculationPolicy::new(
                self.cfg.specu_max_lookahead,
                self.cfg.specu_min_draft_prob,
                0.10,
            ),
            round_index: 0,
            sampler: AuditSampler::new(session, self.cfg.audit_rate),
            lane: AuditLane::new(session),
            early_exit_sync: SkippedLayerKvBuffer::new(
                active_route.len(),
                pre_cached_prefix as u32,
            ),
            tally: pre_tally,
            hit_stop: false,
            run,
            active_session,
            pld_proposer,
            pld_throttle,
            pld_verifier,
        };

        let mut transient_retries = 0usize;
        let mut codec_downgraded = false;
        let mut offset_resets = 0usize;
        let mut overload_retries = 0usize;
        loop {
            if st.active_session.as_ref().is_some_and(|h| h.is_cancelled()) {
                let stale = st.lease_tracker.drain_stale();
                if !stale.is_empty() {
                    let _ = super::session_gc::evict_leases_on_network(
                        &self.net,
                        self.local.as_ref(),
                        stale,
                    )
                    .await;
                }
                return Err(anyhow!("generation cancelled"));
            }
            match self.step(&mut st, target_tokens, drafter, on_commit).await {
                Ok(true) => break,
                Ok(false) => {
                    transient_retries = 0;
                    overload_retries = 0;
                }
                Err(StepError::Fatal(e)) => {
                    let stale = st.lease_tracker.drain_stale();
                    if !stale.is_empty() {
                        let _ = super::session_gc::evict_leases_on_network(
                            &self.net,
                            self.local.as_ref(),
                            stale,
                        )
                        .await;
                    }
                    return Err(e);
                }
                Err(StepError::Stage(e)) => match classify_anyhow_fault(&e) {
                    control_plane::TransportFaultClass::OffsetMismatch { cache_holds }
                        if offset_resets < 1 =>
                    {
                        offset_resets += 1;
                        let old_cached = st.cached_prefix_tokens;
                        let rewind_to =
                            (cache_holds as usize).min(st.context.len().saturating_sub(1));
                        warn!(
                            session = st.session.0,
                            old_cached_prefix_tokens = old_cached,
                            cache_holds = rewind_to,
                            "worker KV cache offset mismatch; rewinding prefill offset directly over direct chaining"
                        );
                        st.cached_prefix_tokens = rewind_to;
                        st.synced = false;
                        st.needs_reset = false;
                        st.chain = self.cfg.direct_chaining && st.route.len() > 1;
                        st.early_exit_sync =
                            SkippedLayerKvBuffer::new(st.route.len(), rewind_to as u32);
                        st.run.report.recovery_reason = Some("offset_mismatch_rewind".to_string());
                        st.run.report.replayed_tokens = st
                            .run
                            .report
                            .replayed_tokens
                            .saturating_add(old_cached.saturating_sub(rewind_to) as u32);
                    }
                    control_plane::TransportFaultClass::WorkerOverloadTimeout
                        if overload_retries < 2 =>
                    {
                        let dead = self.probe_stages(&st.route).await;
                        if dead.is_empty() {
                            let delay =
                                control_plane::jittered_retry_delay(overload_retries, st.session.0);
                            overload_retries += 1;
                            warn!(
                                attempt = overload_retries,
                                delay_ms = delay.as_millis() as u64,
                                session = st.session.0,
                                cause = %format!("{e:#}"),
                                "worker handler timed out with all stages alive; retrying with backoff without rebuilding pipeline"
                            );
                            st.run.report.recovery_ms += delay.as_secs_f64() * 1000.0;
                            st.run
                                .report
                                .recovery_reason
                                .get_or_insert_with(|| "worker_overload_timeout".to_string());
                            tokio::time::sleep(delay).await;
                        } else {
                            transient_retries = 0;
                            overload_retries = 0;
                            if let Err(err) = self.recover(&mut st, e).await {
                                let stale = st.lease_tracker.drain_stale();
                                if !stale.is_empty() {
                                    let _ = super::session_gc::evict_leases_on_network(
                                        &self.net,
                                        self.local.as_ref(),
                                        stale,
                                    )
                                    .await;
                                }
                                return Err(err);
                            }
                        }
                    }
                    control_plane::TransportFaultClass::TransientTransport
                        if transient_retries < control_plane::TRANSIENT_RETRY_BACKOFFS_MS.len() =>
                    {
                        let delay =
                            control_plane::jittered_retry_delay(transient_retries, st.session.0);
                        transient_retries += 1;
                        warn!(
                            attempt = transient_retries,
                            delay_ms = delay.as_millis() as u64,
                            session = st.session.0,
                            cause = %format!("{e:#}"),
                            "transient transport fault; retrying same hop while preserving session and KV cache"
                        );
                        tokio::time::sleep(delay).await;
                    }
                    control_plane::TransportFaultClass::CodecMismatch if !codec_downgraded => {
                        codec_downgraded = true;
                        self.net.transport().record_aswt_fp16_fallback();
                        warn!(
                            session = st.session.0,
                            cause = %format!("{e:#}"),
                            "wire codec mismatch detected; downgrading peer hop to fp16 without KV eviction"
                        );
                    }
                    _ => {
                        transient_retries = 0;
                        if let Err(err) = self.recover(&mut st, e).await {
                            let stale = st.lease_tracker.drain_stale();
                            if !stale.is_empty() {
                                let _ = super::session_gc::evict_leases_on_network(
                                    &self.net,
                                    self.local.as_ref(),
                                    stale,
                                )
                                .await;
                            }
                            return Err(err);
                        }
                    }
                },
            }
        }
        if st.run.report.audits > 0 {
            st.lane.release(&self.audit_env(&st.route)).await;
        }
        Ok(self.finish(st.run, &st.coordinator, target_tokens, st.tally))
    }
    /// One unit of progress: re-establish stage state if needed, then run one
    /// decode round. `Ok(true)` once enough tokens are committed.
    async fn step(
        &self,
        st: &mut PipelineRun,
        target_tokens: u32,
        drafter: &dyn DraftGenerator,
        on_commit: &mut CommitHook<'_>,
    ) -> Result<bool, StepError> {
        if !st.synced {
            let replay = st.context.len() - 1;
            let mut cached_prefix = st.cached_prefix_tokens.min(replay);
            if st.needs_reset {
                self.rollback(&st.route, st.session, 0)
                    .await
                    .context("resetting stage caches")
                    .map_err(StepError::Stage)?;
                st.needs_reset = false;
                cached_prefix = 0;
                st.cached_prefix_tokens = 0;
                st.early_exit_sync.reset(0);
            }
            let prefill_started = Instant::now();
            let prefix_offset = u32::try_from(cached_prefix)
                .context("prompt too long")
                .map_err(StepError::Fatal)?;
            let (chunks, chained_chunks) = self
                .prefill(
                    &st.route,
                    st.session,
                    &st.context[cached_prefix..replay],
                    prefix_offset,
                    st.chain,
                    st.oom_retries,
                    &mut st.tally,
                    &mut st.run.stage_telemetry,
                )
                .await
                .map_err(StepError::Stage)?;
            st.run.report.prefill_latency_ms += prefill_started.elapsed().as_secs_f64() * 1000.0;
            st.run.report.prefill_chunks += chunks;
            st.run.report.chained_rounds += chained_chunks;
            st.synced = true;
            st.cached_prefix_tokens = replay;
            st.early_exit_sync.set_all_offsets(replay as u32);
            if let Some(pending) = st.pending.take() {
                let recovered_in = pending.started.elapsed();
                st.run.report.recovery_ms += recovered_in.as_secs_f64() * 1000.0;
                st.run.report.replayed_tokens =
                    st.run.report.replayed_tokens.saturating_add(replay as u32);
                st.run
                    .report
                    .recovery_reason
                    .get_or_insert_with(|| "stage_failover".to_string());
                let event = FailoverEvent {
                    failed: pending.failed,
                    replacements: pending.replacements,
                    cause: pending.cause,
                    recovered_in,
                    replayed_tokens: replay as u32,
                };
                warn!(
                    failed = ?event.failed.iter().map(|p| short(p)).collect::<Vec<_>>(),
                    replacements = ?event.replacements.iter().map(|p| short(p)).collect::<Vec<_>>(),
                    recovered_ms = event.recovered_in.as_millis() as u64,
                    replayed = event.replayed_tokens,
                    "pipeline recovered"
                );
                st.run.report.failovers.push(event);
            }
        }
        if st.hit_stop || st.coordinator.total_verified() >= target_tokens {
            return Ok(true);
        }
        self.round(st, target_tokens, drafter, on_commit).await?;
        Ok(st.hit_stop)
    }

    /// One speculative round: draft, forward through the stages, verify,
    /// commit, and roll rejected positions out of every cache.
    async fn round(
        &self,
        st: &mut PipelineRun,
        target_tokens: u32,
        drafter: &dyn DraftGenerator,
        on_commit: &mut CommitHook<'_>,
    ) -> Result<(), StepError> {
        let round_started = Instant::now();
        let p = u32::try_from(st.context.len() - 1)
            .context("context too long")
            .map_err(StepError::Fatal)?;
        let last_committed = st.context[st.context.len() - 1];
        let token_input = st.route.first().is_some_and(|s| s.token_input);
        let (draft, draft_probs, pld_used_draft) = if let Some(proposer) = st.pld_proposer.as_ref()
        {
            let remaining =
                (target_tokens as usize).saturating_sub(st.coordinator.total_verified() as usize);
            let max_ctx = usize::try_from(protocol::MAX_WIRE_SEQ_LEN).unwrap_or(32_768);
            let allow_draft = st.pld_throttle.as_mut().is_none_or(|t| t.should_draft());
            let pld_draft = if allow_draft {
                proposer.propose_with_context_limit(
                    &st.context,
                    remaining,
                    crate::handler::MAX_VERIFY_TOKENS,
                    max_ctx,
                )
            } else {
                Vec::new()
            };
            if pld_draft.is_empty() {
                st.run.report.draft_bypassed_steps += 1;
                if token_input {
                    (Vec::new(), Vec::new(), false)
                } else {
                    let fallback = self
                        .next_draft_batch(drafter, &mut st.coordinator, &st.context, Some(1))
                        .await
                        .map_err(StepError::Fatal)?;
                    (fallback.tokens, fallback.probs, false)
                }
            } else {
                st.run.report.draft_steps += 1;
                st.run.report.proposed_draft_tokens += pld_draft.len() as u64;
                st.coordinator
                    .submit_draft(pld_draft.clone())
                    .map_err(|e| StepError::Fatal(e.into()))?;
                let probs = vec![1.0_f32; pld_draft.len()];
                (pld_draft, probs, true)
            }
        } else if drafter.is_synthetic_mock() && token_input {
            // Synthetic mock drafters cannot predict real-model tokens; skip drafting
            // and sample 1 token directly from terminal logits (avoids 2-token decode steps).
            (Vec::new(), Vec::new(), false)
        } else {
            let gamma_override = (self.cfg.adaptive_draft && self.cfg.draft_k > 1).then(|| {
                let rtt = self.path_rtt_ms(&st.route);
                if self.cfg.specu_progressive {
                    st.speculation_policy
                        .recommend_lookahead(SpeculationContext {
                            round_index: st.round_index,
                            ewma_rtt_ms: rtt,
                            rolling_acceptance: st.speculation_policy.rolling_acceptance(),
                            max_gamma: self.cfg.specu_max_lookahead,
                        })
                } else {
                    st.draft_ctrl.recommend_gamma(rtt)
                }
            });
            let draft_batch = self
                .next_draft_batch(drafter, &mut st.coordinator, &st.context, gamma_override)
                .await
                .map_err(StepError::Fatal)?;
            (draft_batch.tokens, draft_batch.probs, false)
        };
        let draft_id = self.next_draft_id();

        let mut batch_tokens = Vec::with_capacity(draft.len() + 1);
        batch_tokens.push(last_committed);
        batch_tokens.extend_from_slice(&draft);
        let acts = self
            .input
            .build_for_rtt(
                token_input,
                &batch_tokens,
                p,
                self.first_hop_rtt_ms(&st.route),
            )
            .await
            .map_err(StepError::Fatal)?;

        // Audited rounds go hop by hop so this node sees every stage's I/O.
        let has_shadow = st.route.iter().any(|stage| {
            self.net
                .replacement_for(stage.layer_range, &[stage.peer_id.as_str()])
                .is_some()
        });
        let audited = if has_shadow {
            let min_rate = self.cfg.audit_min_sample_rate;
            let dynamic_rate = st
                .route
                .iter()
                .map(|stage| {
                    self.net
                        .registry()
                        .reputation_of(&stage.peer_id)
                        .recommended_audit_rate(min_rate, 1000)
                })
                .fold(min_rate, f64::max);
            st.sampler.sample_with_rate(dynamic_rate)
        } else {
            st.sampler.sample()
        };
        let chained = st.chain && !audited && !st.early_exit_sync.has_pending_catchup();
        let fused = self.cfg.fused_verify && !draft.is_empty();
        let terminal_sample = draft.is_empty().then(|| protocol::TerminalSampleParams {
            temperature: self.cfg.temperature,
            top_p: self.cfg.top_p,
            top_k: u32::try_from(self.cfg.top_k).unwrap_or(u32::MAX),
            seed: st.session.0 ^ (st.round_index as u64),
            top_logprobs: self.cfg.top_logprobs,
        });
        let pen_tokens = verification_context_tail(
            &st.context,
            self.cfg.repetition_penalty,
            self.cfg.grammar.is_some(),
            self.cfg.prompt_token_len,
        );
        let early_exit_threshold = if self.cfg.grammar.is_some() {
            1.0
        } else {
            self.cfg.early_exit_threshold
        };
        let mut trace = Vec::new();
        let out = self
            .run_pipeline(
                &st.route,
                st.session,
                p,
                acts,
                &mut st.tally,
                chained,
                audited.then_some(&mut trace),
                fused.then_some(draft.as_slice()),
                false,
                self.cfg.repetition_penalty,
                &pen_tokens,
                Some(draft_id),
                &draft_probs,
                Some(&st.early_exit_sync),
                early_exit_threshold,
                terminal_sample,
            )
            .await
            .with_context(|| format!("round {}", st.run.report.rounds))
            .map_err(StepError::Stage)?;
        st.run
            .stage_telemetry
            .record(&st.route, &out.stage_telemetry, out.client_net_micros);
        st.run.report.direct_hops += out.direct_hops;
        st.run.report.relayed_hops += out.relayed_hops;
        if let Some(moe) = out.moe_telemetry {
            st.run.report.moe_telemetry = moe;
        }
        if let Some(decision) = out.early_exit {
            let exited_stage = out.exited_stage.unwrap_or(0);
            let new_stage_offset = p.saturating_add(1);
            if exited_stage > 0 {
                self.rollback(&st.route[..exited_stage], st.session, new_stage_offset)
                    .await
                    .context("early-exit upstream rollback")
                    .map_err(StepError::Stage)?;
            }
            st.early_exit_sync
                .record_early_exit(exited_stage, new_stage_offset, out.activations)
                .map_err(StepError::Stage)?;
            let outcome = st
                .coordinator
                .complete_round(0, decision.token_id)
                .map_err(|e| StepError::Stage(e.into()))?;
            st.round_index += 1;

            let stop_pos = (!self.cfg.stop_tokens.is_empty())
                .then(|| {
                    outcome
                        .committed
                        .iter()
                        .position(|t| self.cfg.stop_tokens.contains(t))
                })
                .flatten();
            let committed_slice = match stop_pos {
                Some(pos) => {
                    st.hit_stop = true;
                    &outcome.committed[..=pos]
                }
                None => outcome.committed.as_slice(),
            };
            if let Some(stage_peer) = st.route.get(exited_stage) {
                let _ = self.net.record_work_receipt(
                    &stage_peer.peer_id,
                    st.session,
                    stage_peer.layer_range,
                    committed_slice.len() as u32,
                );
            }
            if let Some(hook) = on_commit.as_deref_mut() {
                if !committed_slice.is_empty() {
                    hook(committed_slice);
                }
            }
            st.context.extend_from_slice(committed_slice);
            let report = &mut st.run.report;
            if report.rounds == 0 {
                report.ttft = st.run.started.elapsed();
            }
            report.rounds += 1;
            report.early_exits += 1;
            report.last_early_exit_layer = Some(decision.exited_at_layer);
            report.round_latencies.push(round_started.elapsed());
            debug!(
                round = report.rounds,
                exited_at_layer = decision.exited_at_layer,
                confidence = decision.confidence,
                "early-exit round complete"
            );
            return Ok(());
        }
        if chained {
            st.run.report.chained_rounds += 1;
        }
        let result =
            if draft.is_empty() {
                if let Some(ver) = out.verification {
                    // Terminal stage sampled locally and returned compact VerificationResult.
                    ver
                } else {
                    // Rolling-upgrade fallback: legacy worker returned raw Fp32 logits.
                    let logits_payload = out.activations;
                    let vocab_size = logits_payload.shape.get(2).copied().ok_or_else(|| {
                        StepError::Stage(anyhow!("missing vocab dimension in logits"))
                    })? as usize;
                    let logits = logits_payload
                        .to_f32()
                        .map_err(|e| StepError::Stage(e.into()))?;
                    let verifier = st
                        .pld_verifier
                        .as_mut()
                        .ok_or_else(|| StepError::Fatal(anyhow!("missing PLD verifier")))?;
                    let outcome = verifier
                        .verify(&[], &logits, vocab_size, &pen_tokens)
                        .map_err(|e| StepError::Stage(e.into()))?;
                    let tok = outcome.emitted_tokens.first().copied().ok_or_else(|| {
                        StepError::Stage(anyhow!("PLD verifier emitted 0 tokens"))
                    })?;
                    VerificationResult {
                        accepted_count: 0,
                        batch_size: 0,
                        correction_token: Some(tok),
                        output_activations: None,
                    }
                }
            } else if fused {
                // The terminal stage already verified: no extra hop.
                st.run.report.fused_rounds += 1;
                let result = out.verification.ok_or_else(|| {
                    StepError::Stage(anyhow!("the terminal stage returned no verification"))
                })?;
                if audited {
                    let audits = {
                        let env = self.audit_env(&st.route);
                        st.lane.audit_round(&env, p, &st.context, trace).await
                    };
                    st.run.report.audits += 1;
                    let faults = audit::faults_from(&audits, None);
                    for audit in &audits {
                        if !faults.iter().any(|f| f.peer == audit.primary)
                            && audit.verdicts.iter().any(|(_, v)| *v == Some(true))
                        {
                            self.net.registry().record_clean_audit(&audit.primary);
                        }
                    }
                    self.handle_faults(st, faults)?;
                }
                result
            } else {
                let hidden_out = out.activations;
                let last_stage = st
                    .route
                    .last()
                    .map(|s| s.peer_id.clone())
                    .ok_or_else(|| StepError::Fatal(anyhow!("empty route")))?;
                if self.is_remote(&last_stage) {
                    st.tally.add(&hidden_out);
                }
                let verify_req = VerifyBatchRequest {
                    batch: SpeculativeBatch {
                        tokens: draft.clone(),
                        session_id: st.session,
                        sequence_offset: p,
                    },
                    activations: hidden_out,
                    repetition_penalty: self.cfg.repetition_penalty,
                    penalty_tokens: pen_tokens,
                    adapter_id: self.cfg.adapter_id.clone(),
                    grammar: self.cfg.grammar.clone(),
                    prompt_token_len: self.cfg.prompt_token_len,
                };
                let verify_timeout =
                    resolve_single_stage_timeout(&self.cfg, self.net.transport().request_timeout());
                let verify = call_stage_within(
                    &self.net,
                    self.local.as_ref(),
                    &last_stage,
                    Message::VerifyBatchRequest(verify_req.clone()),
                    verify_timeout,
                );
                let (reply, audits) = if audited {
                    let env = self.audit_env(&st.route);
                    let audits = st.lane.audit_round(&env, p, &st.context, trace);
                    let (reply, audits) = tokio::join!(verify, audits);
                    (reply, Some(audits))
                } else {
                    (verify.await, None)
                };
                let Message::VerifyBatchResponse(resp) =
                    reply.context("verify").map_err(StepError::Stage)?
                else {
                    return Err(StepError::Stage(anyhow!(
                        "verifier answered with an unexpected message"
                    )));
                };

                if let Some(audits) = audits {
                    st.run.report.audits += 1;
                    let shadows: Vec<PeerId> = audits
                        .last()
                        .map(|a| a.verdicts.iter().map(|(p, _)| p.clone()).collect())
                        .unwrap_or_default();
                    let verify_verdicts = if shadows.is_empty() {
                        None
                    } else {
                        Some(
                            audit::audit_verify(
                                &self.net,
                                self.local.as_ref(),
                                &shadows,
                                &verify_req,
                                &resp.result,
                            )
                            .await,
                        )
                    };
                    let faults = audit::faults_from(&audits, verify_verdicts.as_deref());
                    for audit in &audits {
                        if !faults.iter().any(|f| f.peer == audit.primary)
                            && audit.verdicts.iter().any(|(_, v)| *v == Some(true))
                        {
                            self.net.registry().record_clean_audit(&audit.primary);
                        }
                    }
                    self.handle_faults(st, faults)?;
                }
                resp.result
            };

        let (accepted, correction) = (result.accepted_count, result.correction_token);
        let correction = correction
            .ok_or_else(|| StepError::Stage(anyhow!("verifier returned no correction token")))?;
        let prev_verified = st.coordinator.total_verified();
        let outcome = st
            .coordinator
            .complete_round(accepted, correction)
            .map_err(|e| StepError::Stage(e.into()))?;
        if pld_used_draft {
            if let Some(throttle) = st.pld_throttle.as_mut() {
                throttle.observe(draft.len(), accepted as usize);
            }
            st.run.report.accepted_draft_tokens += u64::from(accepted);
        }
        st.speculation_policy
            .observe_round(draft.len() as u32, accepted, &draft_probs);
        st.draft_ctrl.observe_round(draft.len() as u32, accepted);
        st.round_index += 1;

        let stop_pos = (!self.cfg.stop_tokens.is_empty())
            .then(|| {
                outcome
                    .committed
                    .iter()
                    .position(|t| self.cfg.stop_tokens.contains(t))
            })
            .flatten();
        let remaining_target = (target_tokens as usize).saturating_sub(prev_verified as usize);
        let committed_slice = match stop_pos {
            Some(pos) => {
                st.hit_stop = true;
                let end = (pos + 1).min(remaining_target.max(1));
                &outcome.committed[..end]
            }
            None if outcome.committed.len() > remaining_target => {
                &outcome.committed[..remaining_target]
            }
            None => outcome.committed.as_slice(),
        };

        if let Some(verifier) = st.route.last() {
            let committed_len = committed_slice.len() as u32;
            for stage in st.route.iter().take(st.route.len().saturating_sub(1)) {
                self.net
                    .registry()
                    .credit_forwarded_tokens(&stage.peer_id, committed_len);
            }
            if let Some(store) = &self.audit_attribution {
                let wire_bytes: u64 = out
                    .stage_telemetry
                    .iter()
                    .map(|h| h.outbound_wire_bytes)
                    .sum();
                let round_compute_ms: f64 = out
                    .stage_telemetry
                    .iter()
                    .map(|h| h.compute_micros as f64 / 1000.0)
                    .sum();
                let round_network_ms: f64 = (out.client_net_micros
                    + out
                        .stage_telemetry
                        .iter()
                        .map(|h| h.downstream_network_micros)
                        .sum::<u64>()) as f64
                    / 1000.0;
                store.record(
                    &verifier.peer_id,
                    st.session.0,
                    crate::audit_log::AuditAttribution {
                        wire_quant: Some(st.run.stage_telemetry.wire_quant_used().to_string()),
                        wire_bytes: Some(wire_bytes),
                        compute_ms: Some(round_compute_ms),
                        network_ms: Some(round_network_ms),
                        stage_hops: Some(st.route.len()),
                        cross_host_hops: Some(
                            st.route
                                .windows(2)
                                .filter(|pair| {
                                    let a = super::extract_host_ip(&pair[0].listen_addr);
                                    let b = super::extract_host_ip(&pair[1].listen_addr);
                                    match (a, b) {
                                        (Some(ha), Some(hb)) => ha != hb,
                                        _ => pair[0].peer_id != pair[1].peer_id,
                                    }
                                })
                                .count(),
                        ),
                    },
                );
            }
            let _ = self.net.record_work_receipt(
                &verifier.peer_id,
                st.session,
                verifier.layer_range,
                committed_len,
            );
        }

        if let Some(hook) = on_commit.as_deref_mut() {
            if !committed_slice.is_empty() {
                hook(committed_slice);
            }
        }

        // From here the round is committed: `(context, p)` is the source of
        // truth, so a failed rollback is recovered by replaying it.
        st.context.extend_from_slice(committed_slice);
        let report = &mut st.run.report;
        if report.rounds == 0 {
            report.ttft = st.run.started.elapsed();
        }
        report.rounds += 1;
        report.drafted += draft.len() as u32;
        report.accepted += accepted;
        report.round_latencies.push(round_started.elapsed());
        debug!(round = report.rounds, accepted, "round complete");

        // Caches hold `old p + K + 1` tokens, which is the new `p` only when
        // every draft was accepted and no stop token truncated the committed tail.
        let truncated_by_stop = committed_slice.len() < outcome.committed.len();
        let new_len = u32::try_from(st.context.len() - 1)
            .context("context too long")
            .map_err(StepError::Fatal)?;
        if outcome.rejected > 0 || truncated_by_stop {
            st.synced = false;
            self.commit_disco_kv(&st.route, st.session, draft_id, new_len)
                .await
                .context("disco kv settlement")
                .map_err(StepError::Stage)?;
            st.synced = true;
            st.run.report.kv_rollbacks += 1;
        }
        st.early_exit_sync.set_all_offsets(new_len);
        Ok(())
    }

    /// Quarantine peers caught by an audit. If one of them is on the current
    /// route the round is discarded so recovery can reroute and replay.
    fn handle_faults(
        &self,
        st: &mut PipelineRun,
        faults: Vec<AuditFault>,
    ) -> Result<(), StepError> {
        let mut route_hit = None;
        for fault in faults {
            warn!(
                target: "harmony::security_audit",
                event = "audit_fault_quarantine",
                peer_or_ip = %short(&fault.peer),
                layers = ?fault.layers,
                reason = %fault.reason,
                "audit failed: quarantining peer"
            );
            if &fault.peer != self.net.local_peer_id() {
                self.net.quarantine_peer(&fault.peer);
            }
            if st.route.iter().any(|s| s.peer_id == fault.peer) {
                route_hit = Some(fault.clone());
            }
            st.run.report.audit_faults.push(fault);
        }
        match route_hit {
            Some(f) => Err(StepError::Stage(anyhow!(
                "audit failed for {} serving layers {:?}: {}",
                short(&f.peer),
                f.layers,
                f.reason
            ))),
            None => Ok(()),
        }
    }

    /// Find which stages are gone, drop them from routing, and pick a new
    /// route. The next step resets the stage caches and replays the context
    /// (or resumes seamlessly at `sequence_offset` on a live slice split).
    async fn recover(&self, st: &mut PipelineRun, cause: anyhow::Error) -> Result<()> {
        st.recoveries += 1;
        if st.recoveries > self.cfg.max_failovers {
            return Err(cause.context(format!(
                "giving up after {} failovers",
                self.cfg.max_failovers
            )));
        }
        let detected = st.pending.as_ref().map_or_else(Instant::now, |p| p.started);
        let cause_msg = format!("{cause:#}");
        let cause_lower = cause_msg.to_ascii_lowercase();
        if cause_lower.contains("out of memory") || cause_lower.contains("cuda_error_out_of_memory")
        {
            st.oom_retries = st.oom_retries.saturating_add(1);
        }
        let is_layer_mismatch = cause_msg.contains("LayerMismatch");
        let is_overload_timeout = control_plane::is_worker_overload_timeout_message(&cause_msg);

        let dead = self.probe_stages(&st.route).await;
        for peer in &dead {
            self.net.mark_peer_unhealthy(peer);
            self.net.transport().disconnect(peer);
        }
        // Everyone answered: the fault is in a stage-to-stage link, so relay
        // through this node without discarding healthy stage KV caches.
        let audit_removed = st
            .route
            .iter()
            .any(|s| self.net.registry().is_quarantined(&s.peer_id));
        let route_relay_only = !is_layer_mismatch
            && !is_overload_timeout
            && st.chain
            && dead.is_empty()
            && !audit_removed;
        if route_relay_only {
            warn!("direct stage chaining failed with all stages alive; relaying via the client");
            st.chain = false;
            st.run.report.relay_fallback_used = true;
            st.run
                .report
                .recovery_reason
                .get_or_insert_with(|| "relay_fallback".to_string());
            if st.synced {
                st.needs_reset = false;
                st.pending = None;
                return Ok(());
            }
        }

        let new_route = if is_layer_mismatch {
            self.wait_for_updated_route(&st.route).await
        } else {
            self.wait_for_route().await
        }
        .map_err(|e| anyhow!("failover impossible: {e} (after: {cause:#})"))?;

        if is_layer_mismatch && dead.is_empty() && st.synced {
            let committed_len =
                u32::try_from(st.context.len().saturating_sub(1)).unwrap_or(u32::MAX);
            st.route = new_route;
            st.chain = self.cfg.direct_chaining && st.route.len() > 1;
            st.needs_reset = false;
            st.synced = true;
            st.cached_prefix_tokens = st.context.len().saturating_sub(1);
            st.early_exit_sync = SkippedLayerKvBuffer::new(st.route.len(), committed_len);
            st.pending = None;
            return Ok(());
        }

        let replacements: Vec<PeerId> = new_route
            .iter()
            .filter(|s| !st.route.iter().any(|old| old.peer_id == s.peer_id))
            .map(|s| s.peer_id.clone())
            .collect();
        warn!(
            cause = %format!("{cause:#}"),
            dead = ?dead.iter().map(|p| short(p)).collect::<Vec<_>>(),
            "stage failure detected; rebuilding the pipeline"
        );

        let mut pending = st.pending.take().unwrap_or(PendingFailover {
            started: detected,
            failed: Vec::new(),
            replacements: Vec::new(),
            cause: format!("{cause:#}"),
        });
        pending.failed.extend(dead);
        pending.replacements.extend(replacements);
        st.pending = Some(pending);
        st.route = new_route;
        st.synced = false;
        if st.coordinator.total_verified() == 0 {
            let old_session = st.session;
            st.session = next_recovery_session_id(old_session);
            if let Some(ref handle) = st.active_session {
                handle.rotate_session(st.session);
            }
            let stale = st.lease_tracker.mark_failed_over(
                old_session,
                st.session,
                st.route.iter().map(|s| s.peer_id.clone()),
            );
            if !stale.is_empty() {
                let evicted = super::session_gc::evict_leases_on_network(
                    &self.net,
                    self.local.as_ref(),
                    stale,
                )
                .await;
                debug!(
                    old_session = old_session.0,
                    new_session = st.session.0,
                    evicted,
                    "evicted stale prefill session leases before failover retry"
                );
            }
            st.coordinator = SpeculativeCoordinator::new(st.session);
            st.cached_prefix_tokens = 0;
            st.early_exit_sync = SkippedLayerKvBuffer::new(st.route.len(), 0);
            st.needs_reset = false;
        } else {
            st.lease_tracker.register_route(st.session, &st.route);
            st.needs_reset = true;
        }
        Ok(())
    }

    /// Ping every remote stage in parallel; returns the ones that did not answer.
    async fn probe_stages(&self, route: &[PeerCapability]) -> Vec<PeerId> {
        let mut probes = JoinSet::new();
        for stage in route.iter().filter(|s| self.is_remote(&s.peer_id)) {
            let (net, peer) = (self.net.clone(), stage.peer_id.clone());
            let timeout = self.cfg.probe_timeout;
            probes.spawn(async move {
                let ping = Message::Ping(protocol::Ping { nonce: 0 });
                let alive = matches!(
                    net.transport()
                        .request_with_timeout(&peer, &ping, timeout)
                        .await,
                    Ok(Message::Pong(_))
                );
                (peer, alive)
            });
        }
        let mut dead = Vec::new();
        while let Some(done) = probes.join_next().await {
            if let Ok((peer, false)) = done {
                dead.push(peer);
            }
        }
        dead.sort();
        dead
    }

    async fn wait_for_route(&self) -> Result<Vec<PeerCapability>> {
        let deadline = Instant::now() + self.cfg.recovery_wait;
        loop {
            let total_layers = match self.total_layers() {
                Ok(total) => total,
                Err(_) if Instant::now() < deadline => {
                    tokio::time::sleep(Duration::from_millis(25)).await;
                    continue;
                }
                Err(e) => return Err(e),
            };
            match self.solve_queue_aware_route(total_layers) {
                Ok(route) => return Ok(route),
                Err(e) if Instant::now() >= deadline => {
                    bail!("no route covers all layers any more: {e}")
                }
                Err(_) => tokio::time::sleep(Duration::from_millis(25)).await,
            }
        }
    }

    async fn wait_for_updated_route(
        &self,
        previous: &[PeerCapability],
    ) -> Result<Vec<PeerCapability>> {
        let deadline = Instant::now() + self.cfg.recovery_wait;
        let same_topology = |route: &[PeerCapability]| {
            route.len() == previous.len()
                && route
                    .iter()
                    .zip(previous.iter())
                    .all(|(a, b)| a.peer_id == b.peer_id && a.layer_range == b.layer_range)
        };
        loop {
            if let Ok(total_layers) = self.total_layers() {
                if let Ok(route) = self.solve_queue_aware_route(total_layers) {
                    if !same_topology(&route) {
                        return Ok(route);
                    }
                }
            }
            if Instant::now() >= deadline {
                return self.wait_for_route().await;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }
}
