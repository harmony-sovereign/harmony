//! Optimistic execution audits with history-primed shadows.
//!
//! The client trusts stage outputs optimistically, and on a sampled fraction
//! of decode rounds re-checks them: the stage's exact input is replayed on up
//! to two *shadow* peers hosting the same layer range and the outputs are
//! compared. A peer that disagrees with every shadow is quarantined; if the
//! shadows split, the dissenters are.
//!
//! A causal-attention layer's output depends on every earlier token through
//! its KV cache, so a shadow that starts empty would disagree with an honest
//! primary at any `sequence_offset > 0`. Shadows are therefore **primed**: the
//! committed prefix `context[..p]` is replayed through an *audit lane* (the
//! primary stages in front of the audited one, in a scratch session) and the
//! resulting hidden states are fed to the shadows, so each shadow's KV cache
//! matches the primary's real history position for position. That works even
//! when the live pipeline is chained and the client never saw the
//! intermediate hidden states.
//!
//! Priming is incremental: the client tracks the scratch offset each lane peer
//! has reached (`primed_offset`) and only replays the missing tail. A shadow
//! that is new, or behind, rolls the whole lane back to the lowest offset
//! first so every peer sees the identical stream.
//!
//! Limits worth knowing:
//! * With a single shadow a disagreement is ambiguous; the primary is blamed.
//! * Comparison is by cosine similarity with a tolerance, so tiny float
//!   differences across hardware pass and a subtle (< 1%) corruption can too.
//! * The terminal stage of a fused-verify round is compared by its
//!   verification outcome (accepted count and correction token), because its
//!   logits never leave it.
//! * Priming costs one extra pass of every audited-lane stage over the
//!   committed prefix (once, then incrementally).

use crate::client::{call_stage, InputSpec};
use crate::handler::NodeHandler;
use control_plane::ControlPlaneNetwork;
use latency_engine::{compare_activations, DEFAULT_COSINE_TOLERANCE};
use protocol::{
    EvictCacheRequest, ExportKvSnapshotRequest, ForwardRequest, ImportKvSnapshotRequest,
    LayerRange, Message, PeerId, SequenceOffset, SessionId, TensorPayload, VerificationResult,
    VerifyBatchRequest,
};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::task::JoinSet;
use tracing::{debug, warn};

/// Upper bound on one whole audit; an unresponsive shadow must not stall decoding.
pub const AUDIT_TIMEOUT: Duration = Duration::from_secs(3);
const MAX_SHADOWS: usize = 2;
const SCRATCH_SALT: u64 = 0xA0D1_7000_5C2A_7C11;

/// Deterministic sampler deciding which rounds are audited (xorshift64*).
pub struct AuditSampler {
    state: u64,
    rate: f64,
}

impl AuditSampler {
    pub fn new(session: SessionId, rate: f64) -> Self {
        Self {
            state: (session.0 ^ SCRATCH_SALT) | 1,
            rate: if rate.is_nan() { 0.0 } else { rate },
        }
    }

    /// Whether the next round should be audited using the configured baseline rate.
    pub fn sample(&mut self) -> bool {
        self.sample_with_rate(self.rate)
    }

    /// Whether the next round should be audited under a risk-adaptive `dynamic_rate`.
    /// Preserves `0.0` when `--audit-rate 0` and `1.0` when `--audit-rate 1.0`.
    pub fn sample_with_rate(&mut self, dynamic_rate: f64) -> bool {
        if self.rate <= 0.0 {
            return false;
        }
        if self.rate >= 1.0 {
            return true;
        }
        let effective = if dynamic_rate.is_nan() {
            0.0
        } else {
            dynamic_rate.clamp(0.0, 1.0)
        };
        if effective <= 0.0 {
            return false;
        }
        if effective >= 1.0 {
            return true;
        }
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        let draw = self.state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (draw >> 11) as f64 / (1u64 << 53) as f64 <= effective
    }
}

/// What the client saw one stage receive and return.
#[derive(Debug, Clone)]
pub struct StageTrace {
    pub peer: PeerId,
    pub range: LayerRange,
    pub input: TensorPayload,
    pub output: TensorPayload,
    /// Draft tokens this stage verified in-line (fused verification).
    pub verify_tokens: Option<Vec<u32>>,
    /// What it answered; compared in place of `output` when present.
    pub verification: Option<VerificationResult>,
    pub repetition_penalty: f32,
    pub penalty_tokens: Vec<u32>,
}

/// A peer caught returning results its shadows could not reproduce.
#[derive(Debug, Clone)]
pub struct AuditFault {
    pub peer: PeerId,
    pub layers: LayerRange,
    pub reason: String,
}

/// One shadow's verdict: `Some(true)` agrees with the primary, `Some(false)`
/// dissents, `None` could not be checked (unreachable, error).
pub type Verdict = (PeerId, Option<bool>);

/// Verdicts gathered for one stage.
#[derive(Debug, Clone)]
pub struct StageAudit {
    pub primary: PeerId,
    pub range: LayerRange,
    pub verdicts: Vec<Verdict>,
}

/// Who is at fault given every shadow's verdict on `primary`.
///
/// The primary is blamed when it stands alone against every shadow that
/// answered; otherwise the dissenting shadows are. No answer, no verdict.
pub fn judge(primary: &PeerId, verdicts: &[Verdict]) -> Vec<PeerId> {
    let answered: Vec<&Verdict> = verdicts.iter().filter(|(_, v)| v.is_some()).collect();
    let dissent: Vec<&&Verdict> = answered.iter().filter(|(_, v)| *v == Some(false)).collect();
    if dissent.is_empty() {
        return Vec::new();
    }
    if dissent.len() == answered.len() {
        return vec![primary.clone()];
    }
    dissent.into_iter().map(|(p, _)| p.clone()).collect()
}

/// Merge the verify-stage verdicts into the last stage's forward verdicts: a
/// shadow agrees only if it agrees on both.
fn combine(forward: &[Verdict], verify: &[Verdict]) -> Vec<Verdict> {
    forward
        .iter()
        .map(|(peer, f)| {
            let v = verify.iter().find(|(p, _)| p == peer).and_then(|(_, v)| *v);
            let merged = match (f, v) {
                (Some(a), Some(b)) => Some(*a && b),
                (Some(a), None) => Some(*a),
                (None, v) => v,
            };
            (peer.clone(), merged)
        })
        .collect()
}

/// Turn per-stage verdicts into faults. `last_verify` holds the verdicts of
/// the last stage's shadows on the verify step, if it was audited.
pub fn faults_from(audits: &[StageAudit], last_verify: Option<&[Verdict]>) -> Vec<AuditFault> {
    let mut faults: Vec<AuditFault> = Vec::new();
    for (i, audit) in audits.iter().enumerate() {
        let verdicts = match (i + 1 == audits.len(), last_verify) {
            (true, Some(verify)) => combine(&audit.verdicts, verify),
            _ => audit.verdicts.clone(),
        };
        for peer in judge(&audit.primary, &verdicts) {
            if faults.iter().any(|f| f.peer == peer) {
                continue;
            }
            let reason = if peer == audit.primary {
                format!(
                    "output of layers {}..{} disagreed with {} shadow peer(s)",
                    audit.range.start,
                    audit.range.end,
                    verdicts.iter().filter(|(_, v)| v.is_some()).count()
                )
            } else {
                format!(
                    "shadow for layers {}..{} dissented from a majority-agreed output",
                    audit.range.start, audit.range.end
                )
            };
            faults.push(AuditFault {
                peer,
                layers: audit.range,
                reason,
            });
        }
    }
    faults
}

/// Everything an audit needs from the client.
pub struct AuditEnv<'a> {
    pub net: &'a Arc<ControlPlaneNetwork>,
    pub local: Option<&'a Arc<NodeHandler>>,
    pub input: &'a InputSpec,
    /// Whether the first stage embeds token ids itself.
    pub token_input: bool,
    pub prefill_chunk: usize,
}

/// Per-generation audit state: the scratch session and how far each lane peer
/// has been primed in it.
pub struct AuditLane {
    live_session: SessionId,
    scratch: SessionId,
    primed: HashMap<PeerId, u32>,
}

#[allow(clippy::too_many_arguments)]
fn forward_msg(
    session: SessionId,
    offset: u32,
    range: LayerRange,
    activations: TensorPayload,
    verify: Option<Vec<u32>>,
    discard: bool,
    repetition_penalty: f32,
    penalty_tokens: Vec<u32>,
) -> Message {
    Message::ForwardRequest(ForwardRequest {
        session_id: session,
        sequence_offset: SequenceOffset(offset),
        layer_range: range,
        activations,
        remaining_hops: Vec::new(),
        verify_draft_tokens: verify,
        discard_output: discard,
        repetition_penalty,
        penalty_tokens,
        draft_id: None,
        draft_probs: Vec::new(),
        adapter_id: None,
        early_exit_threshold: 1.0,
        grammar: None,
        prompt_token_len: 0,
        wire_dtype: None,
        terminal_sample: None,
    })
}

/// One forward on one peer, from an owned task.
async fn forward_owned(
    net: Arc<ControlPlaneNetwork>,
    local: Option<Arc<NodeHandler>>,
    peer: PeerId,
    msg: Message,
) -> anyhow::Result<protocol::ForwardResponse> {
    match call_stage(&net, local.as_ref(), &peer, msg).await? {
        Message::ForwardResponse(resp) => Ok(resp),
        other => anyhow::bail!("unexpected {:?} answering a forward", other.message_type()),
    }
}

async fn evict_scratch(env: &AuditEnv<'_>, peer: &PeerId, session: SessionId, to: u32) -> bool {
    let msg = Message::EvictCacheRequest(EvictCacheRequest {
        session_id: session,
        before_offset: to,
    });
    call_stage(env.net, env.local, peer, msg).await.is_ok()
}

impl AuditLane {
    pub fn new(session: SessionId) -> Self {
        Self {
            live_session: session,
            scratch: SessionId(session.0 ^ SCRATCH_SALT),
            primed: HashMap::new(),
        }
    }

    /// How far `peer`'s scratch cache has been primed, if tracked.
    pub fn primed_offset(&self, peer: &str) -> Option<u32> {
        self.primed.get(peer).copied()
    }

    /// Forget every scratch cache this lane created (best effort).
    pub async fn release(&mut self, env: &AuditEnv<'_>) {
        let peers: Vec<PeerId> = self.primed.keys().cloned().collect();
        self.primed.clear();
        for peer in peers {
            evict_scratch(env, &peer, self.scratch, 0).await;
        }
    }

    /// Audit one sampled round. `p` is the committed prefix length (the
    /// sampled batch starts at position `p`), `context[..p]` the prefix. Never
    /// fails: whatever goes wrong yields `None` verdicts, not accusations.
    pub async fn audit_round(
        &mut self,
        env: &AuditEnv<'_>,
        p: u32,
        context: &[u32],
        trace: Vec<StageTrace>,
    ) -> Vec<StageAudit> {
        let shadows = pick_shadows(env.net, &trace);
        if shadows.iter().all(Vec::is_empty) {
            return Vec::new();
        }
        let outcome = tokio::time::timeout(
            AUDIT_TIMEOUT,
            self.audit_with(env, p, context, &trace, &shadows),
        )
        .await;
        match outcome {
            Ok(Ok(audits)) => audits,
            Ok(Err(e)) => {
                debug!(error = %format!("{e:#}"), "audit inconclusive");
                self.primed.clear();
                inconclusive(&trace, &shadows)
            }
            Err(_) => {
                warn!("audit timed out; no verdict for this round");
                self.primed.clear();
                inconclusive(&trace, &shadows)
            }
        }
    }

    async fn audit_with(
        &mut self,
        env: &AuditEnv<'_>,
        p: u32,
        context: &[u32],
        trace: &[StageTrace],
        shadows: &[Vec<PeerId>],
    ) -> anyhow::Result<Vec<StageAudit>> {
        // Try TurboQuant KV snapshot priming from each primary stage onto behind shadows
        // before falling back to token-by-token lane replay.
        if p > 0 {
            for (i, stage_shadows) in shadows.iter().enumerate() {
                let behind: Vec<&PeerId> = stage_shadows
                    .iter()
                    .filter(|s| self.primed.get(*s).copied() != Some(p))
                    .collect();
                if behind.is_empty() {
                    continue;
                }
                let export = Message::ExportKvSnapshotRequest(ExportKvSnapshotRequest {
                    session_id: self.live_session,
                });
                if let Ok(Message::ExportKvSnapshotResponse(resp)) =
                    call_stage(env.net, env.local, &trace[i].peer, export).await
                {
                    if let Some(snapshot) =
                        resp.snapshot.and_then(|s| trim_snapshot_to_prefix(s, p))
                    {
                        for shadow in behind {
                            let import =
                                Message::ImportKvSnapshotRequest(ImportKvSnapshotRequest {
                                    session_id: self.scratch,
                                    snapshot: snapshot.clone(),
                                });
                            if matches!(
                                call_stage(env.net, env.local, shadow, import).await,
                                Ok(Message::Ack(_))
                            ) {
                                self.primed.insert(shadow.clone(), p);
                            }
                        }
                    }
                }
            }
        }

        let all_shadows_primed = shadows
            .iter()
            .flatten()
            .all(|s| self.primed.get(s).copied() == Some(p));
        if all_shadows_primed {
            return self.replay_sampled_step(env, p, trace, shadows).await;
        }

        let max_stage = shadows
            .iter()
            .rposition(|s| !s.is_empty())
            .ok_or_else(|| anyhow::anyhow!("no stage has a shadow"))?;
        // Stages 0..max_stage carry the prefix forward; the shadows consume it.
        let carriers: Vec<&PeerId> = trace[..max_stage].iter().map(|t| &t.peer).collect();
        let mut group: Vec<PeerId> = carriers.iter().map(|p| (*p).clone()).collect();
        group.extend(shadows.iter().flatten().cloned());
        group.sort();
        group.dedup();

        // Peers we hold no record of may carry stale scratch state: start clean.
        for peer in &group {
            if !self.primed.contains_key(peer) {
                if !evict_scratch(env, peer, self.scratch, 0).await {
                    anyhow::bail!("could not reset the scratch session on {peer}");
                }
                self.primed.insert(peer.clone(), 0);
            }
        }
        // Bring everyone to the lowest primed offset, then replay forward together.
        let start = group
            .iter()
            .filter_map(|peer| self.primed.get(peer))
            .copied()
            .min()
            .unwrap_or(0)
            .min(p);
        for peer in &group {
            if self.primed.get(peer).is_some_and(|&at| at > start) {
                if !evict_scratch(env, peer, self.scratch, start).await {
                    anyhow::bail!("could not roll the scratch session back on {peer}");
                }
                self.primed.insert(peer.clone(), start);
            }
        }

        self.advance_lane(env, start, p, context, trace, shadows, max_stage, &group)
            .await?;
        self.replay_sampled_step(env, p, trace, shadows).await
    }

    /// Replay `context[start..p]` through the lane, feeding every shadow the
    /// hidden states of the stage in front of it.
    #[allow(clippy::too_many_arguments)]
    async fn advance_lane(
        &mut self,
        env: &AuditEnv<'_>,
        start: u32,
        p: u32,
        context: &[u32],
        trace: &[StageTrace],
        shadows: &[Vec<PeerId>],
        max_stage: usize,
        group: &[PeerId],
    ) -> anyhow::Result<()> {
        let chunk = env.prefill_chunk.max(1) as u32;
        let mut at = start;
        while at < p {
            let end = (at + chunk).min(p);
            let mut current = env
                .input
                .build(env.token_input, &context[at as usize..end as usize], at)
                .await?;
            for (i, stage) in trace.iter().enumerate().take(max_stage + 1) {
                let mut tasks: JoinSet<anyhow::Result<(bool, TensorPayload)>> = JoinSet::new();
                let mut spawn = |peer: &PeerId, carrier: bool| {
                    let msg = forward_msg(
                        self.scratch,
                        at,
                        stage.range,
                        current.clone(),
                        None,
                        true,
                        1.0,
                        Vec::new(),
                    );
                    let (net, local, peer) = (env.net.clone(), env.local.cloned(), peer.clone());
                    tasks.spawn(async move {
                        let resp = forward_owned(net, local, peer, msg).await?;
                        Ok((carrier, resp.activations))
                    });
                };
                if i < max_stage {
                    spawn(&stage.peer, true);
                }
                for shadow in &shadows[i] {
                    spawn(shadow, false);
                }
                let mut next = None;
                while let Some(done) = tasks.join_next().await {
                    let (carrier, output) = done??;
                    if carrier {
                        next = Some(output);
                    }
                }
                if i < max_stage {
                    current =
                        next.ok_or_else(|| anyhow::anyhow!("lane stage {i} gave no output"))?;
                }
            }
            for peer in group {
                self.primed.insert(peer.clone(), end);
            }
            at = end;
        }
        Ok(())
    }

    /// Run the sampled batch on every shadow (primed to `p`), compare with the
    /// primary's answer, then roll the shadows back to `p`.
    async fn replay_sampled_step(
        &mut self,
        env: &AuditEnv<'_>,
        p: u32,
        trace: &[StageTrace],
        shadows: &[Vec<PeerId>],
    ) -> anyhow::Result<Vec<StageAudit>> {
        let mut replays: JoinSet<(usize, PeerId, Option<bool>)> = JoinSet::new();
        for (i, stage) in trace.iter().enumerate() {
            for shadow in &shadows[i] {
                let msg = forward_msg(
                    self.scratch,
                    p,
                    stage.range,
                    stage.input.clone(),
                    stage.verify_tokens.clone(),
                    false,
                    stage.repetition_penalty,
                    stage.penalty_tokens.clone(),
                );
                let (net, local, shadow) = (env.net.clone(), env.local.cloned(), shadow.clone());
                let (expected_verdict, primary_out) =
                    (stage.verification.clone(), stage.output.clone());
                replays.spawn(async move {
                    let verdict = match forward_owned(net, local, shadow.clone(), msg).await {
                        Ok(resp) => match (expected_verdict, resp.verification) {
                            (Some(a), Some(b)) => Some(
                                a.accepted_count == b.accepted_count
                                    && a.correction_token == b.correction_token,
                            ),
                            (Some(_), None) => None,
                            (None, _) => {
                                let candidate = resp.activations;
                                // Dequantize + dot products are CPU work.
                                tokio::task::spawn_blocking(move || {
                                    compare_activations(&primary_out, &candidate)
                                        .ok()
                                        .map(|c| c.agrees(DEFAULT_COSINE_TOLERANCE))
                                })
                                .await
                                .ok()
                                .flatten()
                            }
                        },
                        Err(_) => None,
                    };
                    (i, shadow, verdict)
                });
            }
        }
        let mut verdicts: Vec<Vec<Verdict>> = vec![Vec::new(); trace.len()];
        while let Some(done) = replays.join_next().await {
            let (i, shadow, verdict) = done?;
            verdicts[i].push((shadow, verdict));
        }
        let mut audits = Vec::new();
        for (i, stage) in trace.iter().enumerate() {
            if shadows[i].is_empty() {
                continue;
            }
            verdicts[i].sort_by(|a, b| a.0.cmp(&b.0));
            for shadow in &shadows[i] {
                // The batch only mattered for this audit: back to the prefix.
                if !evict_scratch(env, shadow, self.scratch, p).await {
                    self.primed.remove(shadow);
                }
            }
            audits.push(StageAudit {
                primary: stage.peer.clone(),
                range: stage.range,
                verdicts: std::mem::take(&mut verdicts[i]),
            });
        }
        Ok(audits)
    }
}

/// Up to [`MAX_SHADOWS`] peers per stage serving the identical range.
fn pick_shadows(net: &ControlPlaneNetwork, trace: &[StageTrace]) -> Vec<Vec<PeerId>> {
    trace
        .iter()
        .map(|stage| {
            let mut taken = vec![stage.peer.clone()];
            while taken.len() <= MAX_SHADOWS {
                let exclude: Vec<&str> = taken.iter().map(String::as_str).collect();
                match net.replacement_for(stage.range, &exclude) {
                    Some(shadow) => taken.push(shadow.peer_id),
                    None => break,
                }
            }
            taken.split_off(1)
        })
        .collect()
}

fn trim_snapshot_to_prefix(
    mut snapshot: protocol::KvSessionSnapshot,
    p: u32,
) -> Option<protocol::KvSessionSnapshot> {
    if snapshot.seq_len < p {
        return None;
    }
    if snapshot.seq_len > p {
        let keep_rows = (p as usize) * (snapshot.n_kv_heads as usize);
        for (k_tq, v_tq) in &mut snapshot.layers {
            compute_plane::turboquant::truncate_batch(k_tq, keep_rows);
            compute_plane::turboquant::truncate_batch(v_tq, keep_rows);
        }
        snapshot.seq_len = p;
    }
    Some(snapshot)
}

fn inconclusive(trace: &[StageTrace], shadows: &[Vec<PeerId>]) -> Vec<StageAudit> {
    trace
        .iter()
        .zip(shadows)
        .filter(|(_, s)| !s.is_empty())
        .map(|(stage, s)| StageAudit {
            primary: stage.peer.clone(),
            range: stage.range,
            verdicts: s.iter().map(|peer| (peer.clone(), None)).collect(),
        })
        .collect()
}

/// Ask the last stage's shadows to verify the same draft and compare their
/// answers with the primary's.
pub async fn audit_verify(
    net: &Arc<ControlPlaneNetwork>,
    local: Option<&Arc<NodeHandler>>,
    shadows: &[PeerId],
    request: &VerifyBatchRequest,
    primary: &VerificationResult,
) -> Vec<Verdict> {
    let work = async {
        let mut replays = JoinSet::new();
        for shadow in shadows {
            let (net, local, shadow) = (net.clone(), local.cloned(), shadow.clone());
            let msg = Message::VerifyBatchRequest(request.clone());
            let (accepted, correction) = (primary.accepted_count, primary.correction_token);
            replays.spawn(async move {
                let verdict = match call_stage(&net, local.as_ref(), &shadow, msg).await {
                    Ok(Message::VerifyBatchResponse(resp)) => Some(
                        resp.result.accepted_count == accepted
                            && resp.result.correction_token == correction,
                    ),
                    _ => None,
                };
                (shadow, verdict)
            });
        }
        let mut out = Vec::new();
        while let Some(done) = replays.join_next().await {
            if let Ok(v) = done {
                out.push(v);
            }
        }
        out
    };
    tokio::time::timeout(AUDIT_TIMEOUT, work)
        .await
        .unwrap_or_default()
}

#[cfg(test)]
#[path = "audit_tests.rs"]
mod tests;
