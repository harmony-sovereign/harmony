//! Speculative verification for Prompt Lookup Decoding (`M5`):
//! - Bit-exact greedy verification (`temperature == 0.0`).
//! - Exact residual rejection sampling (`temperature > 0.0`) for deterministic
//!   n-gram drafts (`q(x) = 1` on `draft_i`, `0` elsewhere).
//! - Stop-token truncation so trailing KV entries beyond a stop token are rolled back.
//! - [`AutoThrottleController`] with warmup, hysteresis, and periodic probe cooldown.

use crate::candle_backend::apply_repetition_penalty;
use crate::{ComputeError, Result};
use std::collections::VecDeque;

/// Sampling parameters shared between standard decoding and [`SpeculativeVerifier`].
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    /// Sampling temperature (`0.0` = greedy argmax; `> 0.0` = stochastic).
    pub temperature: f32,
    /// Nucleus sampling threshold in `(0.0, 1.0]` (`1.0` = disabled).
    pub top_p: f32,
    /// Top-k cutoff (`0` = disabled).
    pub top_k: usize,
    /// Repetition penalty (`1.0` = disabled).
    pub repetition_penalty: f32,
    /// Stop token IDs that immediately terminate generation.
    pub stop_tokens: Vec<u32>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            stop_tokens: Vec::new(),
        }
    }
}

impl SamplingParams {
    /// Validate sampling parameters.
    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(ComputeError::InferenceError(format!(
                "invalid temperature {}: must be finite and >= 0.0",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(ComputeError::InferenceError(format!(
                "invalid top_p {}: must be finite in (0.0, 1.0]",
                self.top_p
            )));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(ComputeError::InferenceError(format!(
                "invalid repetition_penalty {}: must be finite and > 0.0",
                self.repetition_penalty
            )));
        }
        Ok(())
    }
}

/// Deterministic `SplitMix64` PRNG for reproducible stochastic verification without extra deps.
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    /// Create a new seeded PRNG.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    /// Generate the next `u64` value.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Sample a uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Outcome of verifying a speculative draft batch (or 1-token fallback).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculativeVerifyOutcome {
    /// Number of draft tokens accepted (`0..=draft.len()`).
    pub accepted_count: usize,
    /// Emitted tokens (`draft[..accepted_count] ++ [bonus_or_correction]`), truncated at any stop token.
    pub emitted_tokens: Vec<u32>,
    /// True if generation hit a configured stop token.
    pub hit_stop: bool,
}

/// Verifier supporting greedy (`temperature == 0.0`) and exact residual rejection
/// sampling (`temperature > 0.0`) over `(K + 1) x vocab_size` logits.
#[derive(Debug, Clone)]
pub struct SpeculativeVerifier {
    params: SamplingParams,
    rng: DeterministicRng,
}

impl SpeculativeVerifier {
    /// Construct a new [`SpeculativeVerifier`], validating [`SamplingParams`].
    pub fn new(params: SamplingParams, seed: u64) -> Result<Self> {
        params.validate()?;
        Ok(Self {
            params,
            rng: DeterministicRng::new(seed),
        })
    }

    /// Active sampling parameters.
    #[must_use]
    pub fn params(&self) -> &SamplingParams {
        &self.params
    }

    /// Verify `draft_tokens` (`K` tokens) against `logits` (`(K + 1) * vocab_size` floats).
    ///
    /// When `draft_tokens` is empty, samples 1 token from `logits[0..vocab_size]`.
    pub fn verify(
        &mut self,
        draft_tokens: &[u32],
        logits: &[f32],
        vocab_size: usize,
        penalty_tokens: &[u32],
    ) -> Result<SpeculativeVerifyOutcome> {
        if vocab_size == 0 {
            return Err(ComputeError::InferenceError(
                "vocab_size must be > 0".to_string(),
            ));
        }
        let expected_rows = draft_tokens
            .len()
            .checked_add(1)
            .ok_or_else(|| ComputeError::InferenceError("draft_tokens length overflow".into()))?;
        let expected_elems = expected_rows
            .checked_mul(vocab_size)
            .ok_or_else(|| ComputeError::InferenceError("logits buffer size overflow".into()))?;
        if logits.len() != expected_elems {
            return Err(ComputeError::InferenceError(format!(
                "expected {expected_elems} logits ({expected_rows} x {vocab_size}), got {}",
                logits.len()
            )));
        }
        for (idx, &tok) in draft_tokens.iter().enumerate() {
            if (tok as usize) >= vocab_size {
                return Err(ComputeError::InferenceError(format!(
                    "draft token [{idx}]={tok} out of range for vocab_size {vocab_size}"
                )));
            }
        }

        let mut emitted = Vec::with_capacity(expected_rows);
        let mut accepted = 0usize;

        for (step, &draft_tok) in draft_tokens.iter().enumerate() {
            let row = &logits[step * vocab_size..(step + 1) * vocab_size];
            let probs = self.target_distribution(row, penalty_tokens, &draft_tokens[..step])?;

            if self.params.temperature == 0.0 {
                let target_tok = argmax_probs(&probs)?;
                if target_tok == draft_tok {
                    accepted += 1;
                    emitted.push(draft_tok);
                    if self.params.stop_tokens.contains(&draft_tok) {
                        return Ok(SpeculativeVerifyOutcome {
                            accepted_count: accepted,
                            emitted_tokens: emitted,
                            hit_stop: true,
                        });
                    }
                } else {
                    emitted.push(target_tok);
                    let hit_stop = self.params.stop_tokens.contains(&target_tok);
                    return Ok(SpeculativeVerifyOutcome {
                        accepted_count: accepted,
                        emitted_tokens: emitted,
                        hit_stop,
                    });
                }
            } else {
                let p_draft = probs[draft_tok as usize];
                let u = self.rng.next_f64();
                let residual_mass = 1.0_f64 - p_draft;
                if u < p_draft || residual_mass <= 1e-7 {
                    accepted += 1;
                    emitted.push(draft_tok);
                    if self.params.stop_tokens.contains(&draft_tok) {
                        return Ok(SpeculativeVerifyOutcome {
                            accepted_count: accepted,
                            emitted_tokens: emitted,
                            hit_stop: true,
                        });
                    }
                } else {
                    let replacement = sample_residual(&probs, draft_tok as usize, &mut self.rng)?;
                    emitted.push(replacement);
                    let hit_stop = self.params.stop_tokens.contains(&replacement);
                    return Ok(SpeculativeVerifyOutcome {
                        accepted_count: accepted,
                        emitted_tokens: emitted,
                        hit_stop,
                    });
                }
            }
        }

        // All K drafts accepted (or K == 0): sample/argmax bonus token from row K.
        let bonus_row =
            &logits[draft_tokens.len() * vocab_size..(draft_tokens.len() + 1) * vocab_size];
        let bonus_probs = self.target_distribution(bonus_row, penalty_tokens, draft_tokens)?;
        let bonus_tok = if self.params.temperature == 0.0 {
            argmax_probs(&bonus_probs)?
        } else {
            sample_from_probs(&bonus_probs, &mut self.rng)?
        };
        emitted.push(bonus_tok);
        let hit_stop = self.params.stop_tokens.contains(&bonus_tok);
        Ok(SpeculativeVerifyOutcome {
            accepted_count: accepted,
            emitted_tokens: emitted,
            hit_stop,
        })
    }

    fn target_distribution(
        &self,
        row: &[f32],
        penalty_tokens: &[u32],
        accepted_prefix: &[u32],
    ) -> Result<Vec<f64>> {
        let mut has_finite = false;
        for &v in row {
            if v.is_nan() || v == f32::INFINITY {
                return Err(ComputeError::InferenceError(
                    "logits contain NaN or Inf".to_string(),
                ));
            }
            if v.is_finite() {
                has_finite = true;
            }
        }
        if !has_finite {
            return Err(ComputeError::InferenceError(
                "logits contain no finite entries".to_string(),
            ));
        }

        let mut adjusted = row.to_vec();
        if (self.params.repetition_penalty - 1.0).abs() > 1e-6
            && (!penalty_tokens.is_empty() || !accepted_prefix.is_empty())
        {
            let mut seen = Vec::with_capacity(penalty_tokens.len() + accepted_prefix.len());
            seen.extend_from_slice(penalty_tokens);
            seen.extend_from_slice(accepted_prefix);
            apply_repetition_penalty(&mut adjusted, &seen, self.params.repetition_penalty);
        }

        if self.params.temperature == 0.0 {
            return Ok(adjusted.into_iter().map(f64::from).collect());
        }

        let inv_temp = 1.0_f64 / f64::from(self.params.temperature);
        let mut scaled: Vec<(usize, f64)> = adjusted
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, f64::from(v) * inv_temp))
            .collect();

        if self.params.top_k > 0 && self.params.top_k < scaled.len() {
            scaled.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            scaled.truncate(self.params.top_k);
        }

        let max_logit = scaled
            .iter()
            .map(|&(_, v)| v)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0_f64;
        for (_, v) in &mut scaled {
            *v = (*v - max_logit).exp();
            sum += *v;
        }
        for (_, v) in &mut scaled {
            *v /= sum;
        }

        if self.params.top_p < 1.0 {
            scaled.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut cum = 0.0_f64;
            let mut keep = 0usize;
            for &(_, p) in &scaled {
                cum += p;
                keep += 1;
                if cum >= f64::from(self.params.top_p) {
                    break;
                }
            }
            scaled.truncate(keep.max(1));
            let renorm: f64 = scaled.iter().map(|&(_, p)| p).sum();
            for (_, p) in &mut scaled {
                *p /= renorm;
            }
        }

        let mut probs = vec![0.0_f64; row.len()];
        for (idx, p) in scaled {
            probs[idx] = p;
        }
        Ok(probs)
    }
}

/// Sample a single token (and optional top-k logprobs) from a 1D vocabulary logits `row`
/// using [`SamplingParams`], deterministic `seed`, and `penalty_tokens`.
pub fn sample_terminal_row(
    row: &[f32],
    params: &SamplingParams,
    seed: u64,
    penalty_tokens: &[u32],
    top_logprobs: Option<u8>,
) -> Result<(u32, Vec<protocol::TokenLogprob>)> {
    if row.is_empty() {
        return Err(ComputeError::InferenceError("empty logits row".to_string()));
    }
    let mut verifier = SpeculativeVerifier::new(params.clone(), seed)?;
    let scores = verifier.target_distribution(row, penalty_tokens, &[])?;
    let token = if params.temperature == 0.0 {
        argmax_probs(&scores)?
    } else {
        sample_from_probs(&scores, &mut verifier.rng)?
    };
    let logprobs = match top_logprobs {
        Some(k) if k > 0 => {
            let k = k as usize;
            let mut items: Vec<(u32, f32)> = if params.temperature == 0.0 {
                let max_logit = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum_exp: f64 = scores.iter().map(|&v| (v - max_logit).exp()).sum();
                let lse = max_logit + sum_exp.ln();
                scores
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (i as u32, (v - lse) as f32))
                    .collect()
            } else {
                scores
                    .iter()
                    .enumerate()
                    .filter(|(_, &p)| p > 0.0)
                    .map(|(i, &p)| (i as u32, p.ln() as f32))
                    .collect()
            };
            items.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            items.truncate(k);
            items
                .into_iter()
                .map(|(token_id, logprob)| protocol::TokenLogprob { token_id, logprob })
                .collect()
        }
        _ => Vec::new(),
    };
    Ok((token, logprobs))
}

fn argmax_probs(scores: &[f64]) -> Result<u32> {
    let mut best: Option<(usize, f64)> = None;
    for (i, &v) in scores.iter().enumerate() {
        if best.is_none_or(|(_, b)| v > b) {
            best = Some((i, v));
        }
    }
    best.map(|(i, _)| i as u32)
        .ok_or_else(|| ComputeError::InferenceError("empty score row".to_string()))
}

fn sample_from_probs(probs: &[f64], rng: &mut DeterministicRng) -> Result<u32> {
    let u = rng.next_f64();
    let mut cum = 0.0_f64;
    let mut last_nonzero = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = i;
            cum += p;
            if u < cum {
                return Ok(i as u32);
            }
        }
    }
    Ok(last_nonzero as u32)
}

fn sample_residual(probs: &[f64], rejected_idx: usize, rng: &mut DeterministicRng) -> Result<u32> {
    let mut residual_sum = 0.0_f64;
    for (i, &p) in probs.iter().enumerate() {
        if i != rejected_idx && p > 0.0 {
            residual_sum += p;
        }
    }
    if residual_sum <= 1e-12 {
        return Ok(rejected_idx as u32);
    }
    let target = rng.next_f64() * residual_sum;
    let mut cum = 0.0_f64;
    let mut fallback = None;
    for (i, &p) in probs.iter().enumerate() {
        if i == rejected_idx || p <= 0.0 {
            continue;
        }
        fallback = Some(i);
        cum += p;
        if target < cum {
            return Ok(i as u32);
        }
    }
    Ok(fallback.unwrap_or(rejected_idx) as u32)
}

/// Adaptive auto-throttling controller with warmup, rolling acceptance hysteresis,
/// and periodic probe cooldown so open-ended prose bypasses drafting without
/// permanently disabling PLD for code blocks later in the same session.
#[derive(Debug, Clone)]
pub struct AutoThrottleController {
    min_accept_rate: f64,
    window_size: usize,
    warmup_steps: usize,
    cooldown_steps: usize,
    history: VecDeque<(usize, usize)>,
    total_steps: usize,
    throttled: bool,
    probe_countdown: usize,
}

impl AutoThrottleController {
    /// Create a new [`AutoThrottleController`].
    #[must_use]
    pub fn new(
        min_accept_rate: f64,
        window_size: usize,
        warmup_steps: usize,
        cooldown_steps: usize,
    ) -> Self {
        Self {
            min_accept_rate: if min_accept_rate.is_finite() {
                min_accept_rate.clamp(0.0, 1.0)
            } else {
                0.25
            },
            window_size: window_size.max(1),
            warmup_steps,
            cooldown_steps: cooldown_steps.max(1),
            history: VecDeque::with_capacity(window_size.max(1)),
            total_steps: 0,
            throttled: false,
            probe_countdown: 0,
        }
    }

    /// Default controller tuned for Prompt Lookup Decoding.
    #[must_use]
    pub fn for_pld(min_accept_rate: f64) -> Self {
        Self::new(min_accept_rate, 16, 4, 16)
    }

    /// Returns `true` if drafting should be attempted on this step.
    pub fn should_draft(&mut self) -> bool {
        if !self.throttled {
            return true;
        }
        if self.probe_countdown == 0 {
            return true;
        }
        self.probe_countdown -= 1;
        false
    }

    /// Record the outcome of a drafted step `(proposed, accepted)`.
    pub fn observe(&mut self, proposed: usize, accepted: usize) {
        if proposed == 0 {
            return;
        }
        let clamped_accepted = accepted.min(proposed);
        self.total_steps += 1;
        if self.history.len() == self.window_size {
            self.history.pop_front();
        }
        self.history.push_back((proposed, clamped_accepted));

        if self.throttled {
            let step_rate = clamped_accepted as f64 / proposed as f64;
            if step_rate >= self.min_accept_rate {
                self.throttled = false;
                self.probe_countdown = 0;
            } else {
                self.probe_countdown = self.cooldown_steps;
            }
            return;
        }

        if self.total_steps >= self.warmup_steps && self.rolling_acceptance() < self.min_accept_rate
        {
            self.throttled = true;
            self.probe_countdown = self.cooldown_steps;
        }
    }

    /// Current rolling acceptance rate across the bounded window (`1.0` if no samples).
    #[must_use]
    pub fn rolling_acceptance(&self) -> f64 {
        let mut total_prop = 0usize;
        let mut total_acc = 0usize;
        for &(p, a) in &self.history {
            total_prop += p;
            total_acc += a;
        }
        if total_prop == 0 {
            1.0
        } else {
            total_acc as f64 / total_prop as f64
        }
    }

    /// Whether the controller is currently in the throttled state.
    #[must_use]
    pub fn is_throttled(&self) -> bool {
        self.throttled
    }
}

#[cfg(test)]
#[path = "speculative_verifier_tests.rs"]
mod tests;
