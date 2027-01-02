//! Cross-plane trait contracts separating compute execution, speculative
//! drafting, RLM sub-query answering, and federated knowledge retrieval.

use crate::{
    AdapterDescriptor, EarlyExitDecision, GrammarConstraint, KvMemoryStats, KvSessionSnapshot,
    Result, SessionId, TensorPayload, TerminalSampleParams, TokenLogprob, VerificationResult,
};
use async_trait::async_trait;

/// Compact draft token IDs paired with scalar draft probabilities (never full vocab logits).
#[derive(Debug, Clone, PartialEq)]
pub struct DraftCandidateBatch {
    pub tokens: Vec<u32>,
    pub probs: Vec<f32>,
}

/// Controls which sequence positions a terminal stage projects through `final_norm` + `lm_head`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum LogitsMode {
    /// Legacy `MAX_LOGIT_ROWS` (`65`) tail-capped projection over the full chunk.
    #[default]
    FullChunkCapped,
    /// Project only the final token `[1, 1, hidden]` prior to `final_norm` and `lm_head`.
    LastTokenOnly,
    /// Project the last `k` positions (`1..=65`) for speculative draft verification.
    TailPositions(u16),
    /// Skip `final_norm` + `lm_head` entirely (used on `discard_output` prefill chunks)
    /// and return a zero-byte `[1, 0, 0]` `Fp32` sentinel payload.
    SkipPrefill,
}

/// Execution options passed to [`InferenceEngine::forward_activations_with_options`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ForwardExecOptions {
    /// Optional hot-swappable LoRA/DoRA adapter identifier.
    pub adapter_id: Option<String>,
    /// Target inter-stage wire dtype (`None` uses the engine's configured default).
    pub wire_dtype: Option<crate::WireDType>,
    /// Controls which sequence positions a terminal stage projects through `lm_head`.
    pub logits_mode: LogitsMode,
}

/// Core trait for inference execution (implemented by different backends).
#[async_trait]
pub trait InferenceEngine: Send + Sync {
    /// Load a slice of model layers (e.g., layers 0–8 for Llama).
    async fn load_layer_slice(&mut self, start: u16, end: u16) -> Result<()>;

    /// Narrow an already-loaded contiguous slice `[old_start..old_end)` in-place to `[start..end)`
    /// without disk reload or dropping active session KV caches for retained layers.
    async fn narrow_layer_slice(&mut self, start: u16, end: u16) -> Result<()> {
        self.load_layer_slice(start, end).await
    }

    /// Forward activations through assigned layers.
    async fn forward_activations(
        &mut self,
        activations: TensorPayload,
        sequence_id: SessionId,
    ) -> Result<TensorPayload>;

    /// Forward activations through assigned layers with an optional hot-swappable LoRA/DoRA adapter.
    async fn forward_activations_with_adapter(
        &mut self,
        activations: TensorPayload,
        sequence_id: SessionId,
        _adapter_id: Option<&str>,
    ) -> Result<TensorPayload> {
        self.forward_activations(activations, sequence_id).await
    }

    /// Forward activations through assigned layers with an optional adapter and explicit wire dtype.
    async fn forward_activations_wire(
        &mut self,
        activations: TensorPayload,
        sequence_id: SessionId,
        adapter_id: Option<&str>,
        _wire_dtype: crate::WireDType,
    ) -> Result<TensorPayload> {
        self.forward_activations_with_adapter(activations, sequence_id, adapter_id)
            .await
    }

    /// Forward activations through assigned layers with explicit execution options.
    async fn forward_activations_with_options(
        &mut self,
        activations: TensorPayload,
        sequence_id: SessionId,
        options: ForwardExecOptions,
    ) -> Result<TensorPayload> {
        match options.wire_dtype {
            Some(wire_dtype) => {
                self.forward_activations_wire(
                    activations,
                    sequence_id,
                    options.adapter_id.as_deref(),
                    wire_dtype,
                )
                .await
            }
            None => {
                self.forward_activations_with_adapter(
                    activations,
                    sequence_id,
                    options.adapter_id.as_deref(),
                )
                .await
            }
        }
    }

    /// True when the engine natively decodes `Fp32`, `Fp16`, `Bf16`, and `Int8PerToken` inputs
    /// without gateway/worker `Fp32` expansion.
    fn supports_native_wire_dtypes(&self) -> bool {
        false
    }

    /// Whether `adapter_id` is currently loaded in this engine's local adapter registry.
    fn has_lora_adapter(&self, _adapter_id: &str) -> bool {
        false
    }

    /// Register a verified Safetensors LoRA/DoRA adapter slice into this engine.
    fn register_lora_adapter_bytes(
        &mut self,
        _descriptor: AdapterDescriptor,
        _bytes: &[u8],
    ) -> Result<()> {
        Err(crate::ProtocolError::Unsupported(
            "hot-swappable LoRA adapters are unsupported by this engine".into(),
        ))
    }

    /// Verify speculative tokens: check which candidates would be accepted.
    async fn verify_speculative_batch(
        &self,
        draft_tokens: Vec<u32>,
        activations: TensorPayload,
    ) -> Result<VerificationResult>;

    /// Verify speculative tokens while applying an optional repetition penalty (`1.0` = disabled)
    /// over `penalty_tokens` (prior context tokens; draft prefixes are added per row).
    async fn verify_speculative_batch_with_penalty(
        &self,
        draft_tokens: Vec<u32>,
        activations: TensorPayload,
        _repetition_penalty: f32,
        _penalty_tokens: Vec<u32>,
    ) -> Result<VerificationResult> {
        self.verify_speculative_batch(draft_tokens, activations)
            .await
    }

    /// Verify speculative tokens while applying both repetition penalty and an optional
    /// deterministic [`GrammarConstraint`] over logit rows.
    async fn verify_speculative_batch_constrained(
        &self,
        draft_tokens: Vec<u32>,
        activations: TensorPayload,
        repetition_penalty: f32,
        penalty_tokens: Vec<u32>,
        _grammar: Option<&GrammarConstraint>,
        _prompt_token_len: u32,
    ) -> Result<VerificationResult> {
        self.verify_speculative_batch_with_penalty(
            draft_tokens,
            activations,
            repetition_penalty,
            penalty_tokens,
        )
        .await
    }

    /// Sample a single token (and optional top-k logprobs) from terminal logits `[1, 1, vocab]`
    /// using `params`, applying `repetition_penalty` and optional [`GrammarConstraint`].
    async fn sample_terminal_logits(
        &self,
        _activations: TensorPayload,
        _params: &TerminalSampleParams,
        _repetition_penalty: f32,
        _penalty_tokens: Vec<u32>,
        _grammar: Option<&GrammarConstraint>,
        _prompt_token_len: u32,
    ) -> Result<(u32, Vec<TokenLogprob>)> {
        Err(crate::ProtocolError::Unsupported(
            "terminal logits sampling is unsupported by this engine".into(),
        ))
    }

    /// Roll `session_id`'s KV cache back: discard entries at positions
    /// `>= before_offset` (drops rejected speculative tokens). `0` forgets the
    /// session entirely. Unknown sessions are not an error.
    async fn evict_kv_cache(&mut self, session_id: SessionId, before_offset: u32) -> Result<()>;

    /// Report live KV cache memory usage vs `FP16` uncompressed equivalent.
    fn kv_memory_stats(&self) -> KvMemoryStats {
        KvMemoryStats::default()
    }

    /// Report live RAM-offload telemetry `(ram_offloaded_layers, last_step_h2d_ms)`.
    fn offload_telemetry_snapshot(&self) -> (u16, f32) {
        (0, 0.0)
    }

    /// Report live Hybrid MoE telemetry (`None` when the backend has no active MoE layers).
    fn moe_telemetry_snapshot(&self) -> Option<crate::moe::MoeTelemetrySnapshot> {
        None
    }

    /// Whether this engine prefers `Fp16` over `Int8` on `<= 15 ms` LAN hops
    /// (true for full-scale models whose `hidden_size > 256`).
    fn prefers_lan_fp16(&self) -> bool {
        false
    }

    /// Export a TurboQuant-compressed KV cache snapshot for WAN migration / shadow priming.
    async fn export_kv_snapshot(
        &self,
        _session_id: SessionId,
    ) -> Result<Option<KvSessionSnapshot>> {
        Ok(None)
    }

    /// Import a TurboQuant-compressed KV cache snapshot into `session_id`.
    async fn import_kv_snapshot(
        &mut self,
        _session_id: SessionId,
        _snapshot: KvSessionSnapshot,
    ) -> Result<()> {
        Err(crate::ProtocolError::Unsupported(
            "KV snapshot import unsupported by this engine".into(),
        ))
    }

    /// Dynamically update model topology total layer count on model-less mock/gateway engines.
    fn set_total_layers_hint(&mut self, _total_layers: u16) {}

    /// Dynamically update the tokenizer vocabulary fingerprint used for PrefixKV block hashing.
    fn set_vocab_fingerprint_hint(&mut self, _vocab_fingerprint: u64) {}

    /// Advertise cached Stage-0 PrefixKV block Bloom filter and block size (`0` = none).
    fn prefix_kv_bloom(&self) -> (Vec<u64>, u16) {
        (Vec::new(), 0)
    }

    /// Evaluate whether a non-terminal stage can exit early from its hidden activations.
    async fn evaluate_early_exit(
        &self,
        _hidden_activations: &TensorPayload,
        _exited_at_layer: u16,
        _total_layers: u16,
        _threshold: f32,
    ) -> Result<Option<EarlyExitDecision>> {
        Ok(None)
    }
}

/// Local draft model for speculative decoding: proposes the tokens the
/// (much larger) target model is expected to produce next.
#[async_trait]
pub trait DraftGenerator: Send + Sync {
    /// Greedily continue `context` (token ids, ending at the last committed
    /// token) by up to `k` tokens. May return fewer than `k` (e.g. on EOS);
    /// returning none is an error.
    async fn draft(&self, context: &[u32], k: u32) -> Result<Vec<u32>>;

    /// Draft up to `k` candidate tokens along with their scalar greedy probabilities (`f32`).
    async fn draft_with_probs(&self, context: &[u32], k: u32) -> Result<DraftCandidateBatch> {
        let tokens = self.draft(context, k).await?;
        let probs = vec![1.0f32; tokens.len()];
        Ok(DraftCandidateBatch { tokens, probs })
    }

    /// Draft up to `k` candidate tokens constrained by an optional [`GrammarConstraint`].
    async fn draft_with_probs_constrained(
        &self,
        context: &[u32],
        k: u32,
        _grammar: Option<&GrammarConstraint>,
        _prompt_token_len: usize,
    ) -> Result<DraftCandidateBatch> {
        self.draft_with_probs(context, k).await
    }

    /// True when this drafter emits synthetic deterministic test tokens rather than vocabulary-aligned model predictions.
    fn is_synthetic_mock(&self) -> bool {
        false
    }
}

/// Split prefill/decode timing telemetry returned by [`QueryAnswerer::answer_with_timing`].
#[derive(Debug, Clone, PartialEq)]
pub struct QueryAnswerTiming {
    pub answer: String,
    pub tokens_used: u32,
    pub prefill_ms: Option<f64>,
    pub decode_ms: Option<f64>,
}

/// Answers a self-contained question over a slice of text (RLM sub-query).
/// Implemented by whole-model token workers and text-only local runtimes.
#[async_trait]
pub trait QueryAnswerer: Send + Sync {
    /// Answer `sub_prompt` using only `context_slice`; returns the answer and
    /// the tokens spent producing it. `max_tokens` bounds the answer length.
    async fn answer(
        &self,
        sub_prompt: &str,
        context_slice: &str,
        max_tokens: u32,
    ) -> Result<(String, u32)>;

    /// Answer `sub_prompt` while optionally reporting split prefill and decode durations (ms).
    async fn answer_with_timing(
        &self,
        sub_prompt: &str,
        context_slice: &str,
        max_tokens: u32,
    ) -> Result<QueryAnswerTiming> {
        let started = std::time::Instant::now();
        let (answer, tokens_used) = self.answer(sub_prompt, context_slice, max_tokens).await?;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(QueryAnswerTiming {
            answer,
            tokens_used,
            prefill_ms: None,
            decode_ms: Some(elapsed_ms),
        })
    }
}

/// Trait for federated vector storage and retrieval.
#[async_trait]
pub trait VectorStore: Send + Sync {
    /// Store a chunk with its embedding.
    async fn store_chunk(&mut self, cid: String, embedding: Vec<f32>) -> Result<()>;

    /// Retrieve top-k chunks by similarity to query embedding.
    async fn top_k(&self, query_embedding: Vec<f32>, k: u32) -> Result<Vec<String>>;
}

/// Trait for federated peer-to-peer retrieval.
#[async_trait]
pub trait FederatedRetriever: Send + Sync {
    /// Query multiple peers for top-k results with given LSH hash.
    async fn query_top_k_peers(&self, lsh_hash: u64, top_k: u32) -> Result<Vec<String>>;
}

#[cfg(test)]
#[path = "traits_tests.rs"]
mod tests;
