//! Compute plane for distributed transformer inference with KV cache management.
//!
//! Responsibilities:
//! - Layer-wise forward pass execution
//! - Speculative token verification
//! - Distributed KV cache state machine
//! - Hardware-agnostic inference engine trait with pluggable backends:
//!   - `MockBackend`: deterministic, instant; the default for CI and offline use
//!   - `LocalAiBridgeBackend`: an already-running Ollama / llama-server / LM Studio
//!   - `CandleSliceBackend`: pure-Rust layer-sliced Llama/Qwen2 (safetensors / GGUF)
//!   - `LlamaCppBackend` (feature `llama-cpp`, optional, needs a C++ toolchain): whole-model GGUF
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod bridge_backend;
pub mod cache;
pub mod candle_backend;
pub mod candle_bridge;
pub mod cuda_arch;
pub mod early_exit;
pub mod engine;
pub mod grammar;
mod grammar_pda;
pub mod kv_pool;
pub mod kv_quant;
#[cfg(feature = "llama-cpp")]
pub mod llama_backend;
pub mod loader;
pub mod lora;
pub mod moe;
pub mod offload;
pub mod path_safety;
pub mod prompt_lookup;
pub mod sizing;
pub mod speculation;
pub mod speculative_verifier;
pub mod telemetry;
pub mod tokenizer;
pub mod tokenizer_gguf;
pub mod turboquant;
pub mod wire_codec;

pub use bridge_backend::{
    probe_runtime, BridgeConfig, BridgeError, DraftOutput, LocalAiBridgeBackend, RuntimeInfo,
    RuntimeKind, WELL_KNOWN_RUNTIME_URLS,
};
pub use cache::{KvCacheManager, PrefixCacheMatch, PrefixKvCache};
pub use candle_backend::{
    apply_repetition_penalty, CandleConfig, CandleDevicePreference, CandleDrafter, CandleError,
    CandleSliceBackend, GgufWeights, Layout, MoeCandleExtension, MoeStepTelemetry,
    SafetensorsWeights, WeightSource, MAX_LOGIT_ROWS,
};
pub use cuda_arch::{
    gencode_args_for_archs, is_gpu_cc_supported, parse_cuda_arch_list, DEFAULT_CUDA_ARCHS,
    HARMONY_CUDA_MIN_CC, MIN_SUPPORTED_CUDA_CC,
};
pub use early_exit::{EarlyExitGate, SoftmaxMarginEarlyExitGate};
pub use engine::{reference_token, MockBackend};
pub use grammar::{GrammarConstrainedDrafter, JsonGrammarMasker, PrefixValidity, VocabMaskTable};
#[cfg(feature = "llama-cpp")]
pub use llama_backend::LlamaCppBackend;
pub use loader::{
    GgufModelLoader, GgufShardedWeights, ModelArtifactFormat, ModelFormatLoader,
    ModelMemoryProfile, QuantizedWeightBackend, SafeGgufHeaderParser, SafetensorsModelLoader,
};
pub use lora::{LoraAdapterRegistry, LoraLinearDelta, LoraTarget};
pub use moe::{
    classify_tensor_role, compute_role_aware_moe_plan, extract_gguf_moe_geometries,
    extract_hf_moe_geometries, merge_expert_outputs, CanonicalExpertTensor, CpuRepackDecision,
    CpuSimdCapability, DualLayoutPolicy, DualMicroBatchCoordinator, ExpertActivationMap,
    ExpertBranchSplitter, ExpertContribution, ExpertExecBranch, ExpertOutputAccumulator,
    ExpertSplitDecision, LayerExpertSplit, MicroBatchRange, MoeDynamicPlacementPolicy, MoeError,
    QuantWeightDType, QuantizedMoeCpuKernel, RepackedExpertWeight, RoleAwareMoePlan,
    RooflineExpertSplitter, TensorLayout, DEFAULT_ACTIVATION_DECAY,
    DEFAULT_MAX_MERGE_SCRATCH_BYTES, MAX_ACTIVATION_MAP_CELLS,
};
pub use path_safety::{
    is_sha256_hex, is_valid_gguf_filename, is_valid_safetensors_filename, load_sha256sums_from_dir,
    parse_sha256sums_manifest, sha256_bytes_hex, sha256_file_hex,
    validate_contained_file_with_security, validate_contained_regular_file,
    validate_relative_filename, validate_single_model_file, verify_file_checksum_against_manifest,
    GgufStorageMode, ManifestSignatureVerifier, ModelLoadSecurity, SHA256SUMS_FILENAMES,
};
pub use prompt_lookup::{
    NgramDraftProposer, PromptLookupConfig, DEFAULT_MAX_LOOKUP_WINDOW, MAX_PLD_DRAFT_TOKENS,
    MAX_PLD_NGRAM,
};
pub use protocol::{DraftGenerator, InferenceEngine, QueryAnswerer};
pub use speculation::{
    verify_disco_candidates, ProgressiveSpeculationPolicy, SpeculationContext, SpeculationPolicy,
};
pub use speculative_verifier::{
    sample_terminal_row, AutoThrottleController, DeterministicRng, SamplingParams,
    SpeculativeVerifier, SpeculativeVerifyOutcome,
};
pub use tokenizer::{
    load_tokenizer, load_tokenizer_with_security, sanitize_chat_control_tokens,
    ByteFallbackTokenizer, ChatPromptFormat, HfJsonTokenizer, SwarmTokenizer,
};
pub use tokenizer_gguf::{GgufEmbeddedTokenizer, SafeGgufVocabularyValidator};

use thiserror::Error;

#[derive(Error, Debug)]
pub enum ComputeError {
    #[error("Inference error: {0}")]
    InferenceError(String),
    #[error("KV cache error: {0}")]
    KvCacheError(String),
    #[error("Layer range error: {0}")]
    LayerRangeError(String),
    #[error("Tokenizer error: {0}")]
    Tokenizer(String),
}

pub type Result<T> = std::result::Result<T, ComputeError>;
