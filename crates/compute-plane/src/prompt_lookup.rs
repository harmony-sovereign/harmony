//! Prompt Lookup Decoding (PLD): zero-VRAM n-gram draft proposer.
//!
//! [`NgramDraftProposer`] inspects a read-only slice of the combined token
//! history (`prompt_tokens ++ generated_tokens`) within a bounded lookup window
//! (`max_lookup_window`) and searches backward for the longest matching suffix
//! n-gram in `[min_ngram..=max_ngram]`. When a match is found prior to the
//! current suffix, it proposes up to `max_draft_tokens` subsequent tokens
//! without any extra model weights or KV cache overhead.

use crate::{ComputeError, Result};

/// Hard upper bound on n-gram length to prevent pathological scan patterns.
pub const MAX_PLD_NGRAM: usize = 16;
/// Hard upper bound on proposed draft tokens per step.
pub const MAX_PLD_DRAFT_TOKENS: usize = 64;
/// Default bounded backward search window (tokens) to guarantee `O(max_ngram * W)` CPU time.
pub const DEFAULT_MAX_LOOKUP_WINDOW: usize = 4096;

/// Configuration for Prompt Lookup Decoding ([`NgramDraftProposer`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PromptLookupConfig {
    /// Whether Prompt Lookup Decoding is enabled (default: `false`, opt-in).
    pub enabled: bool,
    /// Minimum n-gram suffix length to match (default: `1`, `1 <= min_ngram <= max_ngram`).
    pub min_ngram: usize,
    /// Maximum n-gram suffix length to match (default: `3`, `<= MAX_PLD_NGRAM`).
    pub max_ngram: usize,
    /// Maximum number of draft tokens to propose per step (default: `6`, `<= MAX_PLD_DRAFT_TOKENS`).
    pub max_draft_tokens: usize,
    /// Bounded backward search window in tokens (default: `4096`, `>= 1`).
    pub max_lookup_window: usize,
    /// Minimum rolling acceptance rate before auto-throttling bypasses drafting (default: `0.25`).
    pub min_accept_rate: f64,
}

impl Default for PromptLookupConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            min_ngram: 1,
            max_ngram: 3,
            max_draft_tokens: 6,
            max_lookup_window: DEFAULT_MAX_LOOKUP_WINDOW,
            min_accept_rate: 0.25,
        }
    }
}

impl PromptLookupConfig {
    /// Validate all configuration invariants, returning a typed error on invalid bounds.
    pub fn validate(&self) -> Result<()> {
        if self.min_ngram == 0 || self.max_ngram == 0 {
            return Err(ComputeError::InferenceError(
                "PLD min_ngram and max_ngram must be >= 1".to_string(),
            ));
        }
        if self.min_ngram > self.max_ngram {
            return Err(ComputeError::InferenceError(format!(
                "PLD min_ngram ({}) must be <= max_ngram ({})",
                self.min_ngram, self.max_ngram
            )));
        }
        if self.max_ngram > MAX_PLD_NGRAM {
            return Err(ComputeError::InferenceError(format!(
                "PLD max_ngram ({}) exceeds hard cap {MAX_PLD_NGRAM}",
                self.max_ngram
            )));
        }
        if self.max_draft_tokens == 0 || self.max_draft_tokens > MAX_PLD_DRAFT_TOKENS {
            return Err(ComputeError::InferenceError(format!(
                "PLD max_draft_tokens ({}) must be in 1..={MAX_PLD_DRAFT_TOKENS}",
                self.max_draft_tokens
            )));
        }
        if self.max_lookup_window == 0 {
            return Err(ComputeError::InferenceError(
                "PLD max_lookup_window must be >= 1".to_string(),
            ));
        }
        if !self.min_accept_rate.is_finite() || !(0.0..=1.0).contains(&self.min_accept_rate) {
            return Err(ComputeError::InferenceError(format!(
                "PLD min_accept_rate ({}) must be finite in [0.0, 1.0]",
                self.min_accept_rate
            )));
        }
        Ok(())
    }

    /// Return a sanitized copy with all bounds clamped safely.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let max_ngram = self.max_ngram.clamp(1, MAX_PLD_NGRAM);
        let min_ngram = self.min_ngram.clamp(1, max_ngram);
        let max_draft_tokens = self.max_draft_tokens.clamp(1, MAX_PLD_DRAFT_TOKENS);
        let max_lookup_window = self.max_lookup_window.max(1);
        let min_accept_rate = if self.min_accept_rate.is_finite() {
            self.min_accept_rate.clamp(0.0, 1.0)
        } else {
            0.25
        };
        Self {
            enabled: self.enabled,
            min_ngram,
            max_ngram,
            max_draft_tokens,
            max_lookup_window,
            min_accept_rate,
        }
    }
}

/// Zero-VRAM, zero-KV-overhead n-gram draft proposer for Prompt Lookup Decoding.
#[derive(Debug, Clone)]
pub struct NgramDraftProposer {
    config: PromptLookupConfig,
}

impl NgramDraftProposer {
    /// Construct a new [`NgramDraftProposer`], validating config invariants strictly.
    pub fn try_new(config: PromptLookupConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Construct a new [`NgramDraftProposer`] with sanitized configuration bounds.
    #[must_use]
    pub fn new(config: PromptLookupConfig) -> Self {
        Self {
            config: config.sanitized(),
        }
    }

    /// Active configuration.
    #[must_use]
    pub fn config(&self) -> PromptLookupConfig {
        self.config
    }

    /// Propose up to `max_draft_tokens` candidate tokens by matching the longest
    /// suffix n-gram in `history` (`prompt_tokens + generated_tokens`), bounded by
    /// `max_lookup_window`, `remaining_tokens`, and `verify_batch_limit`.
    ///
    /// Returns an empty `Vec` when disabled, when `history` is too short, when
    /// `remaining_tokens == 0` or `verify_batch_limit == 0`, or when no n-gram
    /// match exists (signaling fallback to standard 1-token autoregressive decode).
    #[must_use]
    pub fn propose(
        &self,
        history: &[u32],
        remaining_tokens: usize,
        verify_batch_limit: usize,
    ) -> Vec<u32> {
        if !self.config.enabled || remaining_tokens == 0 || verify_batch_limit == 0 {
            return Vec::new();
        }
        let budget = self
            .config
            .max_draft_tokens
            .min(remaining_tokens)
            .min(verify_batch_limit);
        if history.len() < 2 {
            return Vec::new();
        }

        // A match at `idx` needs `idx + ngram_len < history.len()`, which requires
        // `history.len() >= ngram_len + 1`.
        let max_possible_ngram = history.len() - 1;
        if max_possible_ngram < self.config.min_ngram {
            return Vec::new();
        }
        let max_n = self.config.max_ngram.min(max_possible_ngram);
        let min_n = self.config.min_ngram.min(max_n);
        let window_start = history.len().saturating_sub(self.config.max_lookup_window);

        for ngram_len in (min_n..=max_n).rev() {
            let suffix_start = history.len() - ngram_len;
            let suffix = &history[suffix_start..];
            let last_candidate_idx = history.len() - (ngram_len + 1);
            if last_candidate_idx < window_start {
                continue;
            }

            for idx in (window_start..=last_candidate_idx).rev() {
                let match_end = idx + ngram_len;
                if &history[idx..match_end] == suffix {
                    let avail = history.len() - match_end;
                    let take = avail.min(budget);
                    return history[match_end..match_end + take].to_vec();
                }
            }
        }

        Vec::new()
    }

    /// Propose draft tokens while also capping against `max_context_len - history.len()`
    /// so speculative batches never overflow the model's context window.
    #[must_use]
    pub fn propose_with_context_limit(
        &self,
        history: &[u32],
        remaining_tokens: usize,
        verify_batch_limit: usize,
        max_context_len: usize,
    ) -> Vec<u32> {
        let ctx_headroom = max_context_len.saturating_sub(history.len());
        self.propose(
            history,
            remaining_tokens.min(ctx_headroom),
            verify_batch_limit,
        )
    }
}

#[cfg(test)]
#[path = "prompt_lookup_tests.rs"]
mod tests;
