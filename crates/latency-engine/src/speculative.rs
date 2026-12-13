//! Speculative decoding state machine and RTT/acceptance-adaptive draft depth
//! controller ($\gamma$ lookahead tuning).

use crate::Result;
use protocol::SessionId;

/// Result of [`SpeculativeCoordinator::complete_round`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoundOutcome {
    /// Accepted drafts followed by the target's correction (or bonus) token.
    pub committed: Vec<u32>,
    /// Drafted tokens the target rejected; their KV entries must be rolled back.
    pub rejected: u32,
}

/// State machine for speculative decoding: draft generation, verification, rollback.
pub struct SpeculativeCoordinator {
    session_id: SessionId,
    draft_tokens: Vec<u32>,
    verified_tokens: Vec<u32>,
}

impl SpeculativeCoordinator {
    pub fn new(session_id: SessionId) -> Self {
        Self {
            session_id,
            draft_tokens: vec![],
            verified_tokens: vec![],
        }
    }

    pub fn session_id(&self) -> SessionId {
        self.session_id
    }

    /// Register the draft batch proposed by a local draft model. The draft
    /// source (a small local SLM) lives outside this crate; the coordinator
    /// tracks what was proposed, accepted and rolled back.
    pub fn submit_draft(&mut self, tokens: Vec<u32>) -> Result<()> {
        if tokens.is_empty() {
            return Err(crate::LatencyError::SpeculativeError(
                "draft batch is empty".to_string(),
            ));
        }
        self.draft_tokens = tokens;
        Ok(())
    }

    /// Finish a verify round: commit the `accepted_count` leading drafts plus
    /// the target's own `correction` token, and clear the draft.
    /// `rejected` tells the caller how many drafted positions must be rolled
    /// out of every KV cache.
    pub fn complete_round(&mut self, accepted_count: u32, correction: u32) -> Result<RoundOutcome> {
        let drafted = self.draft_tokens.len() as u32;
        let mut committed = self.commit_verified_tokens(accepted_count)?;
        committed.push(correction);
        self.verified_tokens.push(correction);
        self.draft_tokens.clear();
        Ok(RoundOutcome {
            committed,
            rejected: drafted - accepted_count,
        })
    }

    /// All tokens committed so far, in order.
    pub fn verified_tokens(&self) -> &[u32] {
        &self.verified_tokens
    }

    /// Mark tokens as verified after remote validation.
    pub fn commit_verified_tokens(&mut self, accepted_count: u32) -> Result<Vec<u32>> {
        if accepted_count > self.draft_tokens.len() as u32 {
            return Err(crate::LatencyError::SpeculativeError(
                "accepted_count exceeds draft batch size".to_string(),
            ));
        }

        let verified = self.draft_tokens[..accepted_count as usize].to_vec();
        self.verified_tokens.extend(&verified);

        Ok(verified)
    }

    /// Rollback on rejection: truncate draft cache to last accepted token.
    pub fn rollback_to_token(&mut self, last_accepted_idx: u32) -> Result<u32> {
        if last_accepted_idx as usize > self.draft_tokens.len() {
            return Err(crate::LatencyError::SpeculativeError(
                "rollback index out of bounds".to_string(),
            ));
        }

        self.draft_tokens.truncate(last_accepted_idx as usize);
        Ok(last_accepted_idx)
    }

    /// Get total verified tokens so far.
    pub fn total_verified(&self) -> u32 {
        self.verified_tokens.len() as u32
    }
}

/// RTT- and acceptance-rate-adaptive speculative draft depth ($\gamma$) controller.
#[derive(Debug, Clone)]
pub struct AdaptiveDraftController {
    max_gamma: u32,
    rolling_acceptance: f64,
    rounds_observed: u64,
}

impl AdaptiveDraftController {
    pub fn new(max_gamma: u32) -> Self {
        Self {
            max_gamma: max_gamma.clamp(1, 16),
            rolling_acceptance: 0.75,
            rounds_observed: 0,
        }
    }

    pub fn observe_round(&mut self, drafted: u32, accepted: u32) {
        if drafted == 0 {
            return;
        }
        let rate = (f64::from(accepted) / f64::from(drafted)).clamp(0.0, 1.0);
        // Blend 30% of the most recent round's acceptance rate into the EWMA so
        // sudden topic/entropy shifts adapt within a few rounds without oscillating.
        if self.rounds_observed == 0 {
            self.rolling_acceptance = rate;
        } else {
            self.rolling_acceptance = 0.70 * self.rolling_acceptance + 0.30 * rate;
        }
        self.rounds_observed += 1;
    }

    pub fn rolling_acceptance_rate(&self) -> f64 {
        self.rolling_acceptance
    }

    /// Recommend speculative draft lookahead $\gamma$ from live path RTT (ms)
    /// and rolling token acceptance rate.
    pub fn recommend_gamma(&self, path_rtt_ms: f64) -> u32 {
        let acc = self.rolling_acceptance;
        let raw = if acc < 0.30 {
            2
        } else if path_rtt_ms < 5.0 {
            if acc > 0.80 {
                3
            } else {
                2
            }
        } else if path_rtt_ms <= 25.0 {
            if acc > 0.75 {
                5
            } else {
                4
            }
        } else if acc > 0.80 && path_rtt_ms >= 50.0 {
            8
        } else if acc > 0.65 {
            7
        } else {
            4
        };
        raw.clamp(1, self.max_gamma)
    }
}

#[cfg(test)]
#[path = "speculative_tests.rs"]
mod tests;
