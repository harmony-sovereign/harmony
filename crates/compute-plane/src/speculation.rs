//! Communication-efficient DISCO verification math and progressive/RTT-adaptive `SpeculationPolicy`.

use protocol::{DraftCandidateBatch, VerificationResult};

/// Live context passed to [`SpeculationPolicy::recommend_lookahead`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeculationContext {
    pub round_index: u32,
    pub ewma_rtt_ms: f64,
    pub rolling_acceptance: f64,
    pub max_gamma: u32,
}

/// Policy controlling progressive speculative draft lookahead ($\gamma$) and
/// confidence-gated early stopping during drafting.
pub trait SpeculationPolicy: Send + Sync {
    /// Start at $\gamma = 2$ on `round_index == 0` for minimal TTFT, scaling up to `max_gamma` (`8`) with RTT & acceptance.
    fn recommend_lookahead(&self, ctx: SpeculationContext) -> u32;
    /// Return `false` to halt drafting early when token or cumulative confidence drops below threshold.
    fn should_continue_drafting(
        &self,
        drafted_so_far: u32,
        token_prob: f32,
        cumulative_prob: f32,
    ) -> bool;
    /// Update rolling acceptance telemetry after a round settles.
    fn observe_round(&mut self, drafted: u32, accepted: u32, draft_probs: &[f32]);
    /// Current EWMA token acceptance rate in `[0.0, 1.0]`.
    fn rolling_acceptance(&self) -> f64;
}

/// Progressive, RTT- and confidence-adaptive lookahead policy.
#[derive(Debug, Clone)]
pub struct ProgressiveSpeculationPolicy {
    max_gamma: u32,
    min_token_prob: f32,
    min_cumulative_prob: f32,
    current_gamma: u32,
    rolling_acceptance: f64,
    rounds_observed: u64,
}

impl ProgressiveSpeculationPolicy {
    /// Construct a new [`ProgressiveSpeculationPolicy`] starting at $\gamma = 2$
    /// for minimal TTFT and scaling up to `max_gamma` (`1..=16`).
    pub fn new(max_gamma: u32, min_token_prob: f32, min_cumulative_prob: f32) -> Self {
        let max_gamma = max_gamma.clamp(1, 16);
        Self {
            max_gamma,
            min_token_prob: if min_token_prob.is_finite() {
                min_token_prob.clamp(0.0, 1.0)
            } else {
                0.25
            },
            min_cumulative_prob: if min_cumulative_prob.is_finite() {
                min_cumulative_prob.clamp(0.0, 1.0)
            } else {
                0.10
            },
            current_gamma: 2.min(max_gamma),
            rolling_acceptance: 0.75,
            rounds_observed: 0,
        }
    }
}

impl SpeculationPolicy for ProgressiveSpeculationPolicy {
    fn recommend_lookahead(&self, ctx: SpeculationContext) -> u32 {
        let cap = self.max_gamma.min(ctx.max_gamma.max(1)).clamp(1, 16);
        if ctx.round_index == 0 {
            return 2.min(cap);
        }
        let acceptance = if self.rounds_observed > 0 {
            self.rolling_acceptance.min(ctx.rolling_acceptance)
        } else {
            ctx.rolling_acceptance
        };
        if acceptance < 0.30 {
            return 2.min(cap);
        }
        let rtt_cap = if ctx.ewma_rtt_ms <= 15.0 {
            4.min(cap)
        } else if ctx.ewma_rtt_ms <= 35.0 {
            6.min(cap)
        } else {
            cap
        };
        self.current_gamma.clamp(1, rtt_cap)
    }

    fn should_continue_drafting(
        &self,
        drafted_so_far: u32,
        token_prob: f32,
        cumulative_prob: f32,
    ) -> bool {
        if drafted_so_far == 0 {
            return true;
        }
        if !token_prob.is_finite() || !cumulative_prob.is_finite() {
            return false;
        }
        token_prob >= self.min_token_prob && cumulative_prob >= self.min_cumulative_prob
    }

    fn observe_round(&mut self, drafted: u32, accepted: u32, _draft_probs: &[f32]) {
        if drafted == 0 {
            return;
        }
        let rate = (f64::from(accepted) / f64::from(drafted)).clamp(0.0, 1.0);
        if self.rounds_observed == 0 {
            self.rolling_acceptance = rate;
        } else {
            self.rolling_acceptance = 0.70 * self.rolling_acceptance + 0.30 * rate;
        }
        self.rounds_observed += 1;

        if rate < 0.30 || self.rolling_acceptance < 0.35 {
            self.current_gamma = 2.min(self.max_gamma);
        } else if rate >= 0.75 && self.rolling_acceptance >= 0.70 {
            self.current_gamma = (self.current_gamma + 2).min(self.max_gamma);
        } else if self.rolling_acceptance < 0.55 {
            self.current_gamma = self
                .current_gamma
                .saturating_sub(2)
                .max(2)
                .min(self.max_gamma);
        }
    }

    fn rolling_acceptance(&self) -> f64 {
        self.rolling_acceptance
    }
}

/// Verify candidate tokens using scalar draft probabilities (greedy/DISCO residual check without transmitting vocab logits).
pub fn verify_disco_candidates(
    draft: &DraftCandidateBatch,
    target_top_tokens: &[u32],
    target_top_probs: &[f32],
) -> VerificationResult {
    let batch_size = draft.tokens.len() as u32;
    if target_top_tokens.is_empty() {
        return VerificationResult {
            accepted_count: 0,
            batch_size,
            correction_token: None,
            output_activations: None,
        };
    }
    let check_len = draft.tokens.len().min(target_top_tokens.len());
    let mut accepted = 0usize;
    while accepted < check_len {
        let prob_ok = target_top_probs
            .get(accepted)
            .is_none_or(|p| p.is_finite() && *p >= 0.0);
        if !prob_ok || draft.tokens[accepted] != target_top_tokens[accepted] {
            break;
        }
        accepted += 1;
    }
    let correction_token = target_top_tokens.get(accepted).copied();
    VerificationResult {
        accepted_count: accepted as u32,
        batch_size,
        correction_token,
        output_activations: None,
    }
}

#[cfg(test)]
#[path = "speculation_tests.rs"]
mod tests;
