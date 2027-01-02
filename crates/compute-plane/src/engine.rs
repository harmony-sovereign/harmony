//! Deterministic offline [`MockBackend`] implementing [`InferenceEngine`],
//! [`DraftGenerator`], and [`QueryAnswerer`] with a closed-form affine layer
//! transform (`y = 0.9 * x + 0.01`) and [`reference_token`] oracle.

use crate::grammar::JsonGrammarMasker;
use crate::{ByteFallbackTokenizer, SwarmTokenizer};
use async_trait::async_trait;
use protocol::{
    DataType, DraftGenerator, EarlyExitDecision, GrammarConstraint, InferenceEngine, ProtocolError,
    QueryAnswerer, SessionId, TensorPayload, VerificationResult,
};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Deterministic stand-in for the real target model: the token the "model"
/// would emit at absolute position `position`. Ids land on printable ASCII
/// bytes of the byte-fallback vocabulary (`4 + 32 ..= 4 + 126`), so decoded
/// mock output is valid text. Used by [`MockBackend`] when a reference target
/// is configured, and by drafters in tests/demos.
pub fn reference_token(position: u32) -> u32 {
    const PRINTABLE_BYTES: u32 = 95; // 0x20 ..= 0x7E
    let hash = position.wrapping_mul(2_654_435_761) >> 8;
    crate::tokenizer::BYTE_TOKEN_BASE + 0x20 + hash % PRINTABLE_BYTES
}

/// Per-layer decay of the mock transform: `y = LAYER_GAIN * x + LAYER_BIAS`.
const LAYER_GAIN: f32 = 0.9;
const LAYER_BIAS: f32 = 0.01;

/// Mock backend for deterministic testing without real inference.
///
/// * `forward_activations` on an `Fp32` payload applies
///   `y = 0.9 * x + 0.01` once per loaded layer, so multi-hop pipelines have a
///   closed-form expected result. Other dtypes return zeros of the same size.
/// * `verify_speculative_batch` accepts every token by default. With
///   [`MockBackend::with_reference_target`] it behaves like a real target
///   model: draft token `i` is accepted while it equals
///   [`reference_token`] of its absolute position, and the first mismatch
///   yields the correction token. `activations.sequence_offset` is the
///   position of the last committed token preceding the draft.
///
/// It is also a deterministic [`DraftGenerator`]: it proposes the reference
/// target's tokens, and with [`MockBackend::with_draft_miss_every`] corrupts
/// one token in every n-th batch so rejection and KV rollback get exercised.
pub struct MockBackend {
    layers_loaded: Vec<(u16, u16)>,
    total_layers_hint: Option<u16>,
    reference_target: bool,
    draft_miss_every: u32,
    draft_rounds: AtomicU32,
    answer_delay: Duration,
    answers_served: AtomicU32,
    mock_early_exit_confidence: Option<(f32, f32)>,
    tokenizer: Arc<dyn SwarmTokenizer>,
}

impl MockBackend {
    pub fn new() -> Self {
        Self {
            layers_loaded: vec![],
            total_layers_hint: None,
            reference_target: false,
            draft_miss_every: 0,
            draft_rounds: AtomicU32::new(0),
            answer_delay: Duration::ZERO,
            answers_served: AtomicU32::new(0),
            mock_early_exit_confidence: None,
            tokenizer: Arc::new(ByteFallbackTokenizer::new()),
        }
    }

    /// Attach a [`SwarmTokenizer`] for grammar-constrained deterministic verification in offline tests.
    pub fn with_tokenizer(mut self, tokenizer: Arc<dyn SwarmTokenizer>) -> Self {
        self.tokenizer = tokenizer;
        self
    }

    /// Reconfigure loaded mock topology to `[0, total_layers)` if hosting a default slice, and record `total_layers`.
    pub fn reconfigure_total_layers(&mut self, total_layers: u16) {
        if total_layers == 0 {
            return;
        }
        self.total_layers_hint = Some(total_layers);
        if self.layers_loaded.len() == 1 && self.layers_loaded[0].0 == 0 {
            self.layers_loaded[0] = (0, total_layers);
        }
    }

    /// Return the dynamically adopted total layer count hint, if set.
    pub fn total_layers_hint(&self) -> Option<u16> {
        self.total_layers_hint
    }

    /// Simulate model latency for [`QueryAnswerer::answer`] (tests of
    /// parallel fan-out).
    pub fn with_answer_delay(mut self, delay: Duration) -> Self {
        self.answer_delay = delay;
        self
    }

    /// Sub-queries answered so far.
    pub fn answers_served(&self) -> u32 {
        self.answers_served.load(Ordering::Relaxed)
    }

    /// Make every `n`-th drafted batch contain one wrong token (0 = never).
    pub fn with_draft_miss_every(mut self, n: u32) -> Self {
        self.draft_miss_every = n;
        self
    }

    /// Verify drafts against [`reference_token`] instead of accepting all.
    pub fn with_reference_target(mut self) -> Self {
        self.reference_target = true;
        self
    }

    /// Emit a deterministic confidence value for [`InferenceEngine::evaluate_early_exit`].
    pub fn with_mock_early_exit_confidence(mut self, confidence: f32) -> Self {
        self.mock_early_exit_confidence = Some((confidence, confidence));
        self
    }

    /// Emit alternating confidence values (`odd_confidence` for odd `sequence_offset`,
    /// `even_confidence` for even `sequence_offset`) in [`InferenceEngine::evaluate_early_exit`].
    pub fn with_mock_early_exit_alternating(
        mut self,
        odd_confidence: f32,
        even_confidence: f32,
    ) -> Self {
        self.mock_early_exit_confidence = Some((odd_confidence, even_confidence));
        self
    }

    pub fn loaded_layer_count(&self) -> u32 {
        self.layers_loaded
            .iter()
            .map(|(s, e)| u32::from(e.saturating_sub(*s)))
            .sum()
    }

    /// Closed-form result of running `layers` mock layers over `x`.
    pub fn expected_after_layers(x: f32, layers: u32) -> f32 {
        (0..layers).fold(x, |v, _| LAYER_GAIN * v + LAYER_BIAS)
    }
}

impl Default for MockBackend {
    fn default() -> Self {
        Self::new()
    }
}

/// First non-empty non-provenance line of `text` without markdown `#` markers, cut to `max_chars`.
fn first_line(text: &str, max_chars: usize) -> String {
    text.lines()
        .map(|l| l.trim().trim_start_matches('#').trim())
        .find(|l| !l.is_empty() && !l.starts_with("[doc:") && !l.starts_with("[Doc "))
        .unwrap_or("")
        .chars()
        .take(max_chars)
        .collect()
}

#[async_trait]
impl QueryAnswerer for MockBackend {
    /// Deterministic: echoes the slice's first line and the question, cut to
    /// `max_tokens` whitespace-separated words, so tests can check exactly
    /// which slice produced which answer.
    async fn answer(
        &self,
        sub_prompt: &str,
        context_slice: &str,
        max_tokens: u32,
    ) -> protocol::Result<(String, u32)> {
        if !self.answer_delay.is_zero() {
            tokio::time::sleep(self.answer_delay).await;
        }
        self.answers_served.fetch_add(1, Ordering::Relaxed);
        let full = format!("[{}] {}", first_line(context_slice, 60), sub_prompt.trim());
        let words: Vec<&str> = full
            .split_whitespace()
            .take(max_tokens.max(1) as usize)
            .collect();
        let used = words.len() as u32;
        Ok((words.join(" "), used))
    }
}

#[async_trait]
impl DraftGenerator for MockBackend {
    /// Position convention: the last context token sits at `context.len() - 1`.
    async fn draft(&self, context: &[u32], k: u32) -> protocol::Result<Vec<u32>> {
        let last = u32::try_from(context.len().saturating_sub(1))
            .map_err(|_| ProtocolError::Backend("context too long".into()))?;
        if context.is_empty() || k == 0 {
            return Err(ProtocolError::Backend("empty context or k == 0".into()));
        }
        let round = self.draft_rounds.fetch_add(1, Ordering::Relaxed) + 1;
        let mut tokens: Vec<u32> = (1..=k).map(|i| reference_token(last + i)).collect();
        if self.draft_miss_every > 0 && round.is_multiple_of(self.draft_miss_every) && k > 1 {
            // Corrupt a token in the middle so a prefix is still accepted.
            tokens[(k / 2) as usize] ^= 1;
        }
        Ok(tokens)
    }

    fn is_synthetic_mock(&self) -> bool {
        true
    }
}

#[async_trait]
impl InferenceEngine for MockBackend {
    async fn load_layer_slice(&mut self, start: u16, end: u16) -> protocol::Result<()> {
        self.layers_loaded.push((start, end));
        Ok(())
    }

    async fn narrow_layer_slice(&mut self, start: u16, end: u16) -> protocol::Result<()> {
        self.layers_loaded = vec![(start, end)];
        Ok(())
    }

    async fn forward_activations(
        &mut self,
        activations: TensorPayload,
        _session_id: SessionId,
    ) -> protocol::Result<TensorPayload> {
        if activations.dtype != DataType::Fp32 {
            return Ok(TensorPayload::new(
                activations.shape.clone(),
                activations.dtype.clone(),
                vec![0u8; activations.data.len()],
            )
            .with_sequence_offset(activations.sequence_offset));
        }

        let layers = self.loaded_layer_count();
        let values: Vec<f32> = activations
            .to_f32()?
            .into_iter()
            .map(|x| Self::expected_after_layers(x, layers))
            .collect();
        Ok(TensorPayload::from_f32(activations.shape.clone(), &values)
            .with_sequence_offset(activations.sequence_offset))
    }

    async fn verify_speculative_batch(
        &self,
        draft_tokens: Vec<u32>,
        activations: TensorPayload,
    ) -> protocol::Result<VerificationResult> {
        let batch_size = draft_tokens.len() as u32;
        if !self.reference_target {
            return Ok(VerificationResult {
                accepted_count: batch_size,
                batch_size,
                correction_token: None,
                output_activations: None,
            });
        }

        let last_committed = activations.sequence_offset;
        let accepted = draft_tokens
            .iter()
            .enumerate()
            .take_while(|(i, token)| {
                **token == reference_token(last_committed.wrapping_add(1 + *i as u32))
            })
            .count() as u32;

        if accepted > batch_size {
            return Err(ProtocolError::Backend("accepted more than drafted".into()));
        }
        Ok(VerificationResult {
            accepted_count: accepted,
            batch_size,
            correction_token: Some(reference_token(last_committed.wrapping_add(1 + accepted))),
            output_activations: None,
        })
    }

    async fn sample_terminal_logits(
        &self,
        activations: TensorPayload,
        params: &protocol::TerminalSampleParams,
        repetition_penalty: f32,
        penalty_tokens: Vec<u32>,
        _grammar: Option<&GrammarConstraint>,
        _prompt_token_len: u32,
    ) -> protocol::Result<(u32, Vec<protocol::TokenLogprob>)> {
        if self.reference_target {
            return Ok((
                reference_token(activations.sequence_offset.wrapping_add(1)),
                Vec::new(),
            ));
        }
        if activations.dtype != DataType::Fp32 || activations.shape.len() != 3 {
            return Err(ProtocolError::Backend(
                "terminal sampling needs Fp32 logits [1, rows, vocab]".into(),
            ));
        }
        let rows = activations.shape[1] as usize;
        let vocab = activations.shape[2] as usize;
        if rows == 0 || vocab == 0 {
            return Err(ProtocolError::Backend("empty logits shape".into()));
        }
        let logits = activations.to_f32()?;
        let last_row = &logits[(rows - 1) * vocab..rows * vocab];
        let sampling = crate::SamplingParams {
            temperature: params.temperature,
            top_p: params.top_p,
            top_k: params.top_k as usize,
            repetition_penalty,
            stop_tokens: Vec::new(),
        };
        crate::sample_terminal_row(
            last_row,
            &sampling,
            params.seed,
            &penalty_tokens,
            params.top_logprobs,
        )
        .map_err(|e| ProtocolError::Backend(e.to_string()))
    }

    async fn verify_speculative_batch_constrained(
        &self,
        draft_tokens: Vec<u32>,
        activations: TensorPayload,
        repetition_penalty: f32,
        penalty_tokens: Vec<u32>,
        grammar: Option<&GrammarConstraint>,
        prompt_token_len: u32,
    ) -> protocol::Result<VerificationResult> {
        let Some(constraint) = grammar else {
            return self
                .verify_speculative_batch_with_penalty(
                    draft_tokens,
                    activations,
                    repetition_penalty,
                    penalty_tokens,
                )
                .await;
        };
        let masker = JsonGrammarMasker::from_constraint(constraint.clone())
            .map_err(ProtocolError::Backend)?;
        let json = masker.synthesize_deterministic_json();
        let mut target_tokens = self
            .tokenizer
            .encode(&json)
            .map_err(|e| ProtocolError::Backend(e.to_string()))?;
        let eos = self
            .tokenizer
            .stop_token_ids()
            .first()
            .copied()
            .unwrap_or(2);
        target_tokens.push(eos);

        let generated_count = if activations.dtype == DataType::TokenIds {
            activations
                .to_token_ids()?
                .len()
                .saturating_sub(prompt_token_len as usize)
        } else {
            (activations.sequence_offset as usize)
                .saturating_add(1)
                .saturating_sub(prompt_token_len as usize)
        };
        let batch_size = draft_tokens.len() as u32;
        let accepted = draft_tokens
            .iter()
            .enumerate()
            .take_while(|(i, tok)| {
                let expected = target_tokens
                    .get(generated_count + *i)
                    .copied()
                    .unwrap_or(eos);
                **tok == expected
            })
            .count() as u32;
        let correction = target_tokens
            .get(generated_count + accepted as usize)
            .copied()
            .unwrap_or(eos);
        Ok(VerificationResult {
            accepted_count: accepted,
            batch_size,
            correction_token: Some(correction),
            output_activations: None,
        })
    }

    async fn evict_kv_cache(
        &mut self,
        _session_id: SessionId,
        _before_offset: u32,
    ) -> protocol::Result<()> {
        Ok(())
    }

    fn set_total_layers_hint(&mut self, total_layers: u16) {
        self.reconfigure_total_layers(total_layers);
    }

    async fn evaluate_early_exit(
        &self,
        hidden_activations: &TensorPayload,
        exited_at_layer: u16,
        total_layers: u16,
        threshold: f32,
    ) -> protocol::Result<Option<EarlyExitDecision>> {
        let Some((odd_conf, even_conf)) = self.mock_early_exit_confidence else {
            return Ok(None);
        };
        if !threshold.is_finite() || !(0.0..1.0).contains(&threshold) {
            return Ok(None);
        }
        if total_layers == 0
            || exited_at_layer == 0
            || exited_at_layer >= total_layers
            || (f32::from(exited_at_layer) / f32::from(total_layers)) < 0.5
        {
            return Ok(None);
        }
        let confidence = if hidden_activations.sequence_offset % 2 == 1 {
            odd_conf
        } else {
            even_conf
        };
        if confidence >= threshold {
            Ok(Some(EarlyExitDecision {
                token_id: reference_token(hidden_activations.sequence_offset.wrapping_add(1)),
                confidence,
                exited_at_layer,
            }))
        } else {
            Ok(None)
        }
    }
}

#[cfg(test)]
#[path = "engine_tests.rs"]
mod tests;
