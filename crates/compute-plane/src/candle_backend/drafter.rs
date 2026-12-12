//! Greedy local draft generator (`CandleDrafter`) over a full-model
//! [`Inner`](super::kv_state::Inner) engine.
//!
//! Keeps one scratch `DRAFT_SESSION` KV cache and only feeds the unseen prefix
//! of `context`, enforces hard stop tokens (EOS / `<|im_end|>`) immediately, and
//! applies repetition penalty aligned over trailing context + drafted tokens.

use super::config::CandleConfig;
use super::kv_state::{Inner, DRAFT_SESSION};
use super::verify::{apply_repetition_penalty, argmax};
use super::weights::{TinyWeights, WeightSource};
use super::{blocking, engine_err, lock, CResult, CandleDevicePreference, CandleSliceBackend};
use crate::grammar::{JsonGrammarMasker, VocabMaskTable};
use crate::SwarmTokenizer;
use async_trait::async_trait;
use protocol::{DraftCandidateBatch, DraftGenerator, GrammarConstraint, TensorPayload};
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

/// Greedy local draft model over a full [`CandleSliceBackend`]-style model.
/// Keeps one scratch KV cache and only feeds the part of the context it has
/// not seen, so per-round cost is the new tokens plus `k` decode steps.
pub struct CandleDrafter {
    inner: Arc<Mutex<DrafterState>>,
    miss_every: u32,
    rounds: AtomicU32,
}

struct DrafterState {
    engine: Inner,
    /// Tokens whose K/V are in the scratch session, in order.
    cached: Vec<u32>,
    /// Hard stop token IDs that terminate drafting immediately when emitted.
    stop_tokens: Vec<u32>,
    /// Repetition penalty (`1.0` = disabled) applied over trailing context + drafted tokens.
    repetition_penalty: f32,
    /// Minimum per-token probability before halting further speculative drafting (`0.0` = disabled).
    min_draft_prob: f32,
    /// Optional pre-decoded vocabulary piece table for grammar logit masking.
    vocab_table: Option<Arc<VocabMaskTable>>,
}

impl CandleDrafter {
    pub(super) fn new(cfg: CandleConfig, source: Arc<dyn WeightSource>) -> CResult<Self> {
        cfg.validate()?;
        let n_layers = cfg.n_layers;
        let mut engine = Inner::new(cfg, source, CandleDevicePreference::Cpu);
        engine.load_slice(0, n_layers)?;
        Ok(Self {
            inner: Arc::new(Mutex::new(DrafterState {
                engine,
                cached: Vec::new(),
                stop_tokens: Vec::new(),
                repetition_penalty: 1.0,
                min_draft_prob: 0.0,
                vocab_table: None,
            })),
            miss_every: 0,
            rounds: AtomicU32::new(0),
        })
    }

    /// A drafter with the tiny model's weights (same `(cfg, seed)` as the target).
    pub fn from_tiny_config(cfg: CandleConfig, seed: u64) -> CResult<Self> {
        Self::new(cfg.clone(), Arc::new(TinyWeights { cfg, seed }))
    }

    /// Load a (small) model file as the draft model. Blocking.
    pub fn from_file(path: &Path) -> CResult<Self> {
        Self::from_file_with_security(path, &crate::path_safety::ModelLoadSecurity::default())
    }

    /// Load a (small) model file as the draft model while enforcing [`ModelLoadSecurity`].
    pub fn from_file_with_security(
        path: &Path,
        security: &crate::path_safety::ModelLoadSecurity,
    ) -> CResult<Self> {
        CandleSliceBackend::from_file_with_security(path, CandleDevicePreference::Cpu, security)?
            .full_model_drafter()
    }

    /// Corrupt one token in every `n`-th batch so rejection and rollback get
    /// exercised (0 = never).
    pub fn with_miss_every(mut self, n: u32) -> Self {
        self.miss_every = n;
        self
    }

    /// Configure hard stop token IDs that terminate drafting immediately when emitted.
    pub fn with_stop_tokens(self, stop_tokens: Vec<u32>) -> Self {
        lock(&self.inner).stop_tokens = stop_tokens;
        self
    }

    /// Configure repetition penalty (`1.0` = disabled) applied during greedy drafting.
    pub fn with_repetition_penalty(self, repetition_penalty: f32) -> Self {
        lock(&self.inner).repetition_penalty = repetition_penalty;
        self
    }

    /// Halt speculative drafting early after at least 1 token whenever per-token
    /// probability drops below `min_prob` or cumulative probability drops below `0.10`.
    pub fn with_min_draft_prob(self, min_prob: f32) -> Self {
        let clamped = if min_prob.is_finite() {
            min_prob.clamp(0.0, 1.0)
        } else {
            0.0
        };
        lock(&self.inner).min_draft_prob = clamped;
        self
    }

    /// Attach a [`SwarmTokenizer`] so constrained drafting can apply [`JsonGrammarMasker`] logit masks.
    pub fn with_tokenizer(self, tokenizer: &dyn SwarmTokenizer) -> Self {
        lock(&self.inner).vocab_table = Some(Arc::new(VocabMaskTable::from_tokenizer(tokenizer)));
        self
    }

    /// Attach a pre-built [`VocabMaskTable`] for grammar-constrained drafting.
    pub fn with_vocab_mask_table(self, table: Arc<VocabMaskTable>) -> Self {
        lock(&self.inner).vocab_table = Some(table);
        self
    }

    pub fn vocab_size(&self) -> usize {
        lock(&self.inner).engine.cfg.vocab_size
    }
}
impl DrafterState {
    fn draft_with_probs(
        &mut self,
        context: &[u32],
        k: usize,
        grammar: Option<(&JsonGrammarMasker, usize)>,
    ) -> CResult<DraftCandidateBatch> {
        if context.is_empty() || k == 0 {
            return Err(engine_err("empty context or k == 0"));
        }
        let common = self
            .cached
            .iter()
            .zip(context)
            .take_while(|(a, b)| a == b)
            .count();
        // The last context token must be fed to obtain its logits.
        let keep = common.min(context.len() - 1);
        self.engine.evict(DRAFT_SESSION, keep)?;
        self.cached.truncate(keep);

        let use_penalty = self.repetition_penalty.is_finite()
            && self.repetition_penalty > 0.0
            && (self.repetition_penalty - 1.0).abs() > 1e-6;
        let ctx_tail_start = context.len().saturating_sub(256);

        let mut tokens = Vec::with_capacity(k);
        let mut probs = Vec::with_capacity(k);
        let mut cumulative_prob = 1.0f32;
        let mut feed: Vec<u32> = context[keep..].to_vec();
        for _ in 0..k {
            let offset = self.cached.len();
            let payload = TensorPayload::from_token_ids(&feed).with_sequence_offset(offset as u32);
            let logits = self.engine.forward(DRAFT_SESSION, &payload)?;
            self.cached.extend_from_slice(&feed);
            let vocab = self.engine.cfg.vocab_size;
            let values = logits.to_f32().map_err(|e| engine_err(e.to_string()))?;
            let raw_row = &values[values.len().saturating_sub(vocab)..];
            let penalized_row;
            let unmasked_row: &[f32] = if use_penalty {
                let mut adjusted = raw_row.to_vec();
                let mut seen = Vec::with_capacity((context.len() - ctx_tail_start) + tokens.len());
                seen.extend_from_slice(&context[ctx_tail_start..]);
                seen.extend_from_slice(&tokens);
                apply_repetition_penalty(&mut adjusted, &seen, self.repetition_penalty);
                penalized_row = adjusted;
                &penalized_row
            } else {
                raw_row
            };
            let masked_row;
            let last_row: &[f32] = if let (Some((masker, prompt_len)), Some(table)) =
                (grammar, self.vocab_table.as_ref())
            {
                let mut buf = unmasked_row.to_vec();
                let gen_prefix = context.get(prompt_len..).unwrap_or(&[]);
                let mut tok_seq = Vec::with_capacity(gen_prefix.len() + tokens.len());
                tok_seq.extend_from_slice(gen_prefix);
                tok_seq.extend_from_slice(&tokens);
                let gen_str = table.decode_tokens(&tok_seq);
                masker.mask_logits(table, &gen_str, &mut buf);
                masked_row = buf;
                &masked_row
            } else {
                unmasked_row
            };
            let next = argmax(last_row)?;
            let max_v = last_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f32 = last_row.iter().map(|&v| (v - max_v).exp()).sum();
            let prob = if sum_exp > 0.0 {
                ((last_row[next as usize] - max_v).exp() / sum_exp).clamp(0.0, 1.0)
            } else {
                0.0
            };
            tokens.push(next);
            probs.push(prob);
            cumulative_prob *= prob;
            if self.stop_tokens.contains(&next) {
                break;
            }
            if self.min_draft_prob > 0.0
                && !tokens.is_empty()
                && (prob < self.min_draft_prob || cumulative_prob < 0.10)
            {
                break;
            }
            feed = vec![next];
        }
        Ok(DraftCandidateBatch { tokens, probs })
    }
}

#[async_trait]
impl DraftGenerator for CandleDrafter {
    async fn draft(&self, context: &[u32], k: u32) -> protocol::Result<Vec<u32>> {
        Ok(self.draft_with_probs(context, k).await?.tokens)
    }

    async fn draft_with_probs(
        &self,
        context: &[u32],
        k: u32,
    ) -> protocol::Result<DraftCandidateBatch> {
        self.draft_with_probs_constrained(context, k, None, 0).await
    }

    async fn draft_with_probs_constrained(
        &self,
        context: &[u32],
        k: u32,
        grammar: Option<&GrammarConstraint>,
        prompt_token_len: usize,
    ) -> protocol::Result<DraftCandidateBatch> {
        let inner = self.inner.clone();
        let context = context.to_vec();
        let grammar_owned = grammar.cloned();
        let round = self.rounds.fetch_add(1, Ordering::Relaxed) + 1;
        let miss = self.miss_every > 0 && round.is_multiple_of(self.miss_every) && k > 1;
        let mut batch = blocking(move || {
            let masker = match grammar_owned {
                Some(ref g) => {
                    Some(JsonGrammarMasker::from_constraint(g.clone()).map_err(engine_err)?)
                }
                None => None,
            };
            let grammar_arg = masker.as_ref().map(|m| (m, prompt_token_len));
            lock(&inner).draft_with_probs(&context, k as usize, grammar_arg)
        })
        .await?;
        if miss {
            let middle = batch.tokens.len() / 2;
            batch.tokens[middle] ^= 1;
            batch.probs[middle] = 0.01;
        }
        Ok(batch)
    }
}
