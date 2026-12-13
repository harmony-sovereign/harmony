//! Lightweight incremental pushdown automaton (PDA) and JSON Schema logit
//! grammar masker guaranteeing first-pass valid JSON and OpenAI tool calls
//! on small models (e.g. Qwen2.5-1.5B) with zero retry loops.

use crate::grammar_pda::{
    parse_schema_node, parse_tools_spec, synthesize_root, ParserState, RootSpec, SchemaNode,
};
use crate::SwarmTokenizer;
use async_trait::async_trait;
use protocol::{DraftCandidateBatch, DraftGenerator, GrammarConstraint, ProtocolError};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Pre-decoded vocabulary byte pieces keyed by token ID for O(V) single-pass logit masking.
#[derive(Debug, Clone)]
pub struct VocabMaskTable {
    vocab_fingerprint: u64,
    pieces: Vec<Vec<u8>>,
    eos_tokens: Vec<u32>,
}

impl VocabMaskTable {
    /// Pre-decode every token id in `tokenizer` into its UTF-8 byte piece.
    pub fn from_tokenizer(tokenizer: &dyn SwarmTokenizer) -> Self {
        let vocab_size = tokenizer.vocab_size();
        let eos_tokens = tokenizer.stop_token_ids();
        let mut pieces = Vec::with_capacity(vocab_size);
        for id in 0..vocab_size {
            let decoded = tokenizer.decode(&[id as u32]).unwrap_or_default();
            pieces.push(decoded.into_bytes());
        }
        Self {
            vocab_fingerprint: tokenizer.vocab_fingerprint(),
            pieces,
            eos_tokens,
        }
    }

    /// Return the vocabulary fingerprint associated with this table.
    pub fn vocab_fingerprint(&self) -> u64 {
        self.vocab_fingerprint
    }

    /// Return the number of token entries in this table.
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    /// Return configured stop/EOS token IDs.
    pub fn eos_tokens(&self) -> &[u32] {
        &self.eos_tokens
    }

    /// Decode a slice of token IDs into a UTF-8 string using pre-decoded pieces.
    pub fn decode_tokens(&self, tokens: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(tokens.len() * 4);
        for &tok in tokens {
            if self.eos_tokens.contains(&tok) {
                continue;
            }
            if let Some(piece) = self.pieces.get(tok as usize) {
                bytes.extend_from_slice(piece);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Incremental prefix validity classification for [`JsonGrammarMasker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixValidity {
    /// Valid prefix of at least one complete satisfying JSON document, not yet closed.
    Incomplete,
    /// Complete satisfying JSON document; only EOS (or trailing whitespace) may follow.
    Complete,
    /// Violates RFC 8259 JSON syntax or the active schema / tool-call constraint.
    Invalid,
}

/// Incremental JSON / JSON-Schema / Tool-Call pushdown state machine.
#[derive(Debug, Clone)]
pub struct JsonGrammarMasker {
    constraint: GrammarConstraint,
    root_spec: RootSpec,
}

impl JsonGrammarMasker {
    /// Compile a [`GrammarConstraint`] into a deterministic PDA masker.
    pub fn from_constraint(constraint: GrammarConstraint) -> Result<Self, String> {
        let root_spec = match &constraint {
            GrammarConstraint::JsonObject => RootSpec::Schema(Arc::new(SchemaNode::Object {
                properties: BTreeMap::new(),
                required: BTreeSet::new(),
                allow_additional: true,
            })),
            GrammarConstraint::JsonSchema { schema_json, .. } => {
                let parsed: Value = serde_json::from_str(schema_json)
                    .map_err(|e| format!("invalid json_schema: {e}"))?;
                RootSpec::Schema(parse_schema_node(&parsed)?)
            }
            GrammarConstraint::ToolCall {
                tools_json,
                forced_tool_name,
            } => {
                let (tools, allowed_names) =
                    parse_tools_spec(tools_json, forced_tool_name.as_deref())?;
                RootSpec::ToolCall {
                    tools,
                    allowed_names,
                }
            }
        };
        Ok(Self {
            constraint,
            root_spec,
        })
    }

    /// Return the underlying [`GrammarConstraint`].
    pub fn constraint(&self) -> &GrammarConstraint {
        &self.constraint
    }

    /// Check whether `candidate_prefix` is a valid UTF-8 prefix of at least one complete
    /// JSON document satisfying the active `GrammarConstraint`, and whether it is already complete.
    pub fn check_prefix(&self, candidate_prefix: &str) -> PrefixValidity {
        let mut state = ParserState::new(&self.root_spec);
        state.feed_str(candidate_prefix);
        if state.invalid {
            PrefixValidity::Invalid
        } else if state.root_done {
            PrefixValidity::Complete
        } else {
            PrefixValidity::Incomplete
        }
    }

    /// Set `logits[tok] = f32::NEG_INFINITY` for every token whose continuation violates the
    /// active JSON / `json_schema` / `tool_choice` grammar from `generated_so_far`.
    /// Once a complete root JSON object is closed, permits only EOS stop tokens (or trailing whitespace).
    pub fn mask_logits(&self, table: &VocabMaskTable, generated_so_far: &str, logits: &mut [f32]) {
        let mut base = ParserState::new(&self.root_spec);
        base.feed_str(generated_so_far);
        if base.invalid {
            return;
        }
        let max_tok = logits.len().min(table.pieces.len());
        if base.root_done && !table.eos_tokens.is_empty() {
            for (id, slot) in logits.iter_mut().enumerate().take(max_tok) {
                if !table.eos_tokens.contains(&(id as u32)) {
                    *slot = f32::NEG_INFINITY;
                }
            }
            return;
        }

        let mut any_valid = false;
        for (id, slot) in logits.iter_mut().enumerate().take(max_tok) {
            if !slot.is_finite() {
                continue;
            }
            let tok_id = id as u32;
            if table.eos_tokens.contains(&tok_id) {
                if !base.root_done {
                    *slot = f32::NEG_INFINITY;
                } else {
                    any_valid = true;
                }
                continue;
            }
            let piece = &table.pieces[id];
            if piece.is_empty() {
                *slot = f32::NEG_INFINITY;
                continue;
            }
            let Ok(piece_str) = std::str::from_utf8(piece) else {
                *slot = f32::NEG_INFINITY;
                continue;
            };
            let mut next = base.clone();
            next.feed_str(piece_str);
            if next.invalid {
                *slot = f32::NEG_INFINITY;
            } else {
                any_valid = true;
            }
        }

        if !any_valid {
            for &eos in &table.eos_tokens {
                if let Some(slot) = logits.get_mut(eos as usize) {
                    *slot = 0.0;
                }
            }
        }
    }

    /// Synthesize a minimal deterministic schema-valid JSON string (used by `MockBackend` in offline tests).
    pub fn synthesize_deterministic_json(&self) -> String {
        synthesize_root(&self.root_spec)
    }
}

/// [`DraftGenerator`] wrapper enforcing a [`JsonGrammarMasker`] over drafted token prefixes
/// at the gateway and delegating logit masking to compatible inner drafters.
pub struct GrammarConstrainedDrafter<D: DraftGenerator + ?Sized> {
    inner: Arc<D>,
    masker: Arc<JsonGrammarMasker>,
    tokenizer: Arc<dyn SwarmTokenizer>,
    prompt_token_len: usize,
    synth_tokens: Vec<u32>,
}

impl<D: DraftGenerator + ?Sized> GrammarConstrainedDrafter<D> {
    /// Wrap `inner` with grammar enforcement starting after `prompt_token_len` prompt tokens.
    pub fn new(
        inner: Arc<D>,
        constraint: GrammarConstraint,
        tokenizer: Arc<dyn SwarmTokenizer>,
        prompt_token_len: usize,
    ) -> Result<Self, String> {
        let masker = Arc::new(JsonGrammarMasker::from_constraint(constraint)?);
        let json = masker.synthesize_deterministic_json();
        let mut synth_tokens = tokenizer
            .encode(&json)
            .map_err(|e| format!("failed to encode deterministic grammar JSON: {e}"))?;
        if let Some(&eos) = tokenizer.stop_token_ids().first() {
            synth_tokens.push(eos);
        }
        Ok(Self {
            inner,
            masker,
            tokenizer,
            prompt_token_len,
            synth_tokens,
        })
    }
}

#[async_trait]
impl<D: DraftGenerator + ?Sized> DraftGenerator for GrammarConstrainedDrafter<D> {
    async fn draft(&self, context: &[u32], k: u32) -> protocol::Result<Vec<u32>> {
        Ok(self.draft_with_probs(context, k).await?.tokens)
    }

    async fn draft_with_probs(
        &self,
        context: &[u32],
        k: u32,
    ) -> protocol::Result<DraftCandidateBatch> {
        let count = k.max(1) as usize;
        if self.inner.is_synthetic_mock() {
            let gen_len = context.len().saturating_sub(self.prompt_token_len);
            let mut tokens = Vec::with_capacity(count);
            let eos = self
                .tokenizer
                .stop_token_ids()
                .first()
                .copied()
                .unwrap_or(2);
            for i in 0..count {
                let idx = gen_len + i;
                tokens.push(self.synth_tokens.get(idx).copied().unwrap_or(eos));
            }
            let probs = vec![1.0f32; tokens.len()];
            return Ok(DraftCandidateBatch { tokens, probs });
        }

        let batch = self
            .inner
            .draft_with_probs_constrained(
                context,
                k,
                Some(self.masker.constraint()),
                self.prompt_token_len,
            )
            .await?;
        let gen_slice = context.get(self.prompt_token_len..).unwrap_or(&[]);
        let mut decoded_gen = self
            .tokenizer
            .decode(gen_slice)
            .map_err(|e| ProtocolError::Backend(e.to_string()))?;
        let eos_ids = self.tokenizer.stop_token_ids();
        let mut valid_tokens = Vec::with_capacity(batch.tokens.len());
        let mut valid_probs = Vec::with_capacity(batch.tokens.len());
        for (idx, &tok) in batch.tokens.iter().enumerate() {
            let prob = batch.probs.get(idx).copied().unwrap_or(1.0);
            if eos_ids.contains(&tok) {
                if self.masker.check_prefix(&decoded_gen) == PrefixValidity::Complete {
                    valid_tokens.push(tok);
                    valid_probs.push(prob);
                }
                break;
            }
            let piece = self
                .tokenizer
                .decode(&[tok])
                .map_err(|e| ProtocolError::Backend(e.to_string()))?;
            let candidate = format!("{decoded_gen}{piece}");
            match self.masker.check_prefix(&candidate) {
                PrefixValidity::Invalid => break,
                PrefixValidity::Incomplete | PrefixValidity::Complete => {
                    decoded_gen = candidate;
                    valid_tokens.push(tok);
                    valid_probs.push(prob);
                }
            }
        }
        if valid_tokens.is_empty() {
            let gen_len = context.len().saturating_sub(self.prompt_token_len);
            let eos = eos_ids.first().copied().unwrap_or(2);
            valid_tokens.push(self.synth_tokens.get(gen_len).copied().unwrap_or(eos));
            valid_probs.push(1.0);
        }
        Ok(DraftCandidateBatch {
            tokens: valid_tokens,
            probs: valid_probs,
        })
    }

    fn is_synthetic_mock(&self) -> bool {
        self.inner.is_synthetic_mock()
    }
}

#[cfg(test)]
#[path = "grammar_tests.rs"]
mod tests;
