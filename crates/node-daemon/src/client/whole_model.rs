//! Whole-model token speculative-decoding driver (`WholeModelToken` peers).
//!
//! Full context travels with every verification request so a peer crash only
//! requires switching to another whole-model peer and resending the round.

use super::pipeline::penalty_tail;
use super::{call_stage, short, CommitHook, FailoverEvent, GenerationReport, SwarmClient, Tally};
use anyhow::{anyhow, bail, Context, Result};
use compute_plane::{ProgressiveSpeculationPolicy, SpeculationContext, SpeculationPolicy};
use latency_engine::SpeculativeCoordinator;
use protocol::{
    DraftGenerator, Message, PeerCapability, PeerId, SessionId, SpeculativeBatch, TensorPayload,
    VerifyBatchRequest,
};
use std::time::{Duration, Instant};
use tracing::warn;

impl SwarmClient {
    async fn wait_for_whole_model_peer(&self) -> Result<PeerCapability> {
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
            match self.net.select_whole_model_peer_for(total_layers) {
                Ok(peer) => return Ok(peer),
                Err(e) if Instant::now() >= deadline => {
                    bail!("no replacement whole-model peer: {e}")
                }
                Err(_) => tokio::time::sleep(Duration::from_millis(25)).await,
            }
        }
    }

    /// Speculative decoding against one whole-model token peer. The full
    /// context goes with every request (the runtime reuses its own prefix
    /// cache), so there are no stages to prefill or roll back, and losing the
    /// peer only means resending the round to another one.
    pub async fn generate_whole_model(
        &self,
        peer: &PeerCapability,
        session: SessionId,
        prompt: &[u32],
        target_tokens: u32,
        drafter: &dyn DraftGenerator,
    ) -> Result<GenerationReport> {
        self.generate_whole_model_with_commit_hook(
            peer,
            session,
            prompt,
            target_tokens,
            drafter,
            &mut None,
        )
        .await
    }
    pub(super) async fn generate_whole_model_with_commit_hook(
        &self,
        peer: &PeerCapability,
        session: SessionId,
        prompt: &[u32],
        target_tokens: u32,
        drafter: &dyn DraftGenerator,
        on_commit: &mut CommitHook<'_>,
    ) -> Result<GenerationReport> {
        if prompt.is_empty() {
            bail!("prompt must contain at least one token");
        }
        let mut run = self.begin(1);
        let tally = Tally { wire: 0, fp32: 0 };
        let mut coordinator = SpeculativeCoordinator::new(session);
        let mut context = prompt.to_vec();
        let mut p = u32::try_from(prompt.len() - 1).context("prompt too long")?;
        let mut peer = peer.clone();
        let mut recoveries = 0u32;
        let mut policy = ProgressiveSpeculationPolicy::new(
            self.cfg.specu_max_lookahead,
            self.cfg.specu_min_draft_prob,
            0.10,
        );
        let mut round_index = 0u32;

        while coordinator.total_verified() < target_tokens {
            let round_started = Instant::now();
            let _draft_id = self.next_draft_id();
            let gamma_override = if drafter.is_synthetic_mock() && peer.token_input {
                Some(1)
            } else {
                (self.cfg.adaptive_draft && self.cfg.specu_progressive && self.cfg.draft_k > 1)
                    .then(|| {
                        policy.recommend_lookahead(SpeculationContext {
                            round_index,
                            ewma_rtt_ms: self.net.effective_wan_rtt_ms(&peer.peer_id),
                            rolling_acceptance: policy.rolling_acceptance(),
                            max_gamma: self.cfg.specu_max_lookahead,
                        })
                    })
            };
            let batch = self
                .next_draft_batch(drafter, &mut coordinator, &context, gamma_override)
                .await?;
            let draft = batch.tokens;
            let draft_probs = batch.probs;
            let pen_tokens = penalty_tail(&context, self.cfg.repetition_penalty);
            let verify = Message::VerifyBatchRequest(VerifyBatchRequest {
                batch: SpeculativeBatch {
                    tokens: draft.clone(),
                    session_id: session,
                    sequence_offset: p,
                },
                activations: TensorPayload::from_token_ids(&context).with_sequence_offset(p),
                repetition_penalty: self.cfg.repetition_penalty,
                penalty_tokens: pen_tokens,
                adapter_id: self.cfg.adapter_id.clone(),
                grammar: self.cfg.grammar.clone(),
                prompt_token_len: self.cfg.prompt_token_len,
            });

            let mut outage: Option<(Instant, PeerId, String)> = None;
            let resp = loop {
                let failure = match call_stage(
                    &self.net,
                    self.local.as_ref(),
                    &peer.peer_id,
                    verify.clone(),
                )
                .await
                {
                    Ok(Message::VerifyBatchResponse(r)) => {
                        self.net.registry().record_stage_forward(&peer.peer_id, 1);
                        break r;
                    }
                    Ok(_) => anyhow!("verifier answered with an unexpected message"),
                    Err(e) => e,
                };
                recoveries += 1;
                if recoveries > self.cfg.max_failovers {
                    return Err(failure.context(format!(
                        "giving up after {} failovers",
                        self.cfg.max_failovers
                    )));
                }
                warn!(peer = %short(&peer.peer_id), error = %format!("{failure:#}"), "whole-model peer failed; switching");
                self.net.mark_peer_unhealthy(&peer.peer_id);
                self.net.transport().disconnect(&peer.peer_id);
                let started = outage.as_ref().map_or_else(Instant::now, |o| o.0);
                outage = Some((started, peer.peer_id.clone(), format!("{failure:#}")));
                peer = self
                    .wait_for_whole_model_peer()
                    .await
                    .map_err(|e| anyhow!("failover impossible: {e} (after: {failure:#})"))?;
            };
            if let Some((started, failed, cause)) = outage {
                run.report.failovers.push(FailoverEvent {
                    failed: vec![failed],
                    replacements: vec![peer.peer_id.clone()],
                    cause,
                    recovered_in: started.elapsed(),
                    replayed_tokens: 0,
                });
            }

            let (accepted, correction) = (resp.result.accepted_count, resp.result.correction_token);
            let correction =
                correction.ok_or_else(|| anyhow!("verifier returned no correction token"))?;

            let outcome = coordinator.complete_round(accepted, correction)?;
            policy.observe_round(draft.len() as u32, accepted, &draft_probs);
            round_index += 1;
            let stop_pos = (!self.cfg.stop_tokens.is_empty())
                .then(|| {
                    outcome
                        .committed
                        .iter()
                        .position(|t| self.cfg.stop_tokens.contains(t))
                })
                .flatten();
            let committed_slice = match stop_pos {
                Some(pos) => &outcome.committed[..=pos],
                None => outcome.committed.as_slice(),
            };
            let _ = self.net.record_work_receipt(
                &peer.peer_id,
                session,
                peer.layer_range,
                committed_slice.len() as u32,
            );
            if let Some(hook) = on_commit.as_deref_mut() {
                if !committed_slice.is_empty() {
                    hook(committed_slice);
                }
            }
            context.extend_from_slice(committed_slice);
            p += committed_slice.len() as u32;

            if run.report.rounds == 0 {
                run.report.ttft = run.started.elapsed();
            }
            run.report.rounds += 1;
            run.report.drafted += draft.len() as u32;
            run.report.accepted += accepted;
            run.report.round_latencies.push(round_started.elapsed());
            if stop_pos.is_some() {
                break;
            }
        }

        Ok(self.finish(run, &coordinator, target_tokens, tally))
    }
}
