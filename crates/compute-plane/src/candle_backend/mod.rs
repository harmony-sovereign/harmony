//! Pure-Rust, layer-sliced transformer engine built on `candle`.
//!
//! [`CandleSliceBackend`] runs a Llama- or Qwen2-style decoder (RMSNorm, RoPE,
//! causal grouped-query attention with a KV cache, SwiGLU MLP) and only ever
//! instantiates the weights of the layer range it is assigned:
//!
//! * first stage (`start == 0`): `embed_tokens` + `layers[0..end]`, consumes a
//!   `TokenIds` payload and emits hidden states;
//! * middle stages: `layers[start..end]`, hidden states in and out;
//! * terminal stage (`end == n_layers`): `layers[start..end]` + final RMSNorm +
//!   `lm_head`, consumes hidden states and emits logits for the last
//!   [`MAX_LOGIT_ROWS`] positions (enough for any speculative batch).
//!
//! A node holding every layer is simply all three at once.
//!
//! Weights come from a [`WeightSource`]: a `.safetensors` file (or a directory
//! of shards), a `.gguf` file, or a seeded in-memory generator for tests
//! ([`CandleSliceBackend::from_tiny_config`]). Sources read single tensors on
//! demand, so a stage that hosts 8 of 32 layers reads about a quarter of the
//! file. GGUF projection weights stay quantized and run through
//! `candle_core::quantized::QMatMul`.
//!
//! KV state lives here, per `SessionId`. It is committed only after a whole
//! forward pass succeeds, can be truncated to any earlier offset (speculative
//! rejection) and is dropped by `evict_kv_cache(session, 0)`.
//!
//! All tensor math runs inside `tokio::task::spawn_blocking`.
//!
//! Limits: `f32` only, one sequence per call (`batch == 1`), no
//! sliding-window attention. The `metal` / `cuda` features pick a GPU device
//! when one is available; they are opt-in and not exercised by CI.

mod config;
mod drafter;
mod kv_state;
mod model;
pub mod moe_ext;
mod verify;
pub(crate) mod weights;

#[cfg(test)]
mod lm_head_gate_tests;
#[cfg(test)]
mod moe_ext_tests;
#[cfg(test)]
mod phase_accounting_tests;
#[cfg(test)]
mod qwen3_moe_tests;
#[cfg(test)]
mod tests;

pub use config::CandleConfig;
pub use drafter::CandleDrafter;
pub use moe_ext::{MoeCandleExtension, MoeStepTelemetry};
pub use verify::apply_repetition_penalty;
pub use weights::{GgufWeights, Layout, RawQuantizedExpert, SafetensorsWeights, WeightSource};

use crate::grammar::{JsonGrammarMasker, VocabMaskTable};
use crate::SwarmTokenizer;
use async_trait::async_trait;
use candle_core::Device;
use kv_state::Inner;
use protocol::{
    AdapterDescriptor, DataType, EarlyExitDecision, ForwardExecOptions, GrammarConstraint,
    InferenceEngine, KvMemoryStats, KvQuantMode, KvSessionSnapshot, ProtocolError, SessionId,
    TensorPayload, VerificationResult, WireDType,
};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use thiserror::Error;
#[cfg(any(feature = "cuda", feature = "metal"))]
use tracing::info;
use tracing::warn;
use verify::verify_greedy_constrained;
pub(crate) use weights::TinyWeights;

/// Logit rows a terminal stage returns: the last positions of the batch. A
/// speculative batch of `K` drafts needs `K + 1` rows; anything longer (a
/// prefill chunk) only needs the tail.
pub const MAX_LOGIT_ROWS: usize = 65;
/// Sessions with live KV state one engine will hold.
pub const MAX_SESSIONS: usize = 256;

#[derive(Error, Debug)]
pub enum CandleError {
    #[error("candle model config: {0}")]
    Config(String),
    #[error("candle weights: {0}")]
    Weights(String),
    #[error("candle engine: {0}")]
    Engine(String),
    #[error("invalid activation: {0}")]
    InvalidActivation(String),
    #[error("tensor math: {0}")]
    Tensor(#[from] candle_core::Error),
    #[error("i/o: {0}")]
    Io(#[from] std::io::Error),
}

impl From<CandleError> for ProtocolError {
    fn from(e: CandleError) -> Self {
        match e {
            CandleError::Engine(m) if m.starts_with("unsupported") => ProtocolError::Unsupported(m),
            CandleError::InvalidActivation(m) => ProtocolError::InvalidActivation(m),
            other => ProtocolError::Backend(other.to_string()),
        }
    }
}

/// Result alias returned by Candle model and LoRA adapter helpers.
pub type CandleErrorResult<T> = std::result::Result<T, CandleError>;
pub(super) type CResult<T> = CandleErrorResult<T>;

pub(super) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(super) fn engine_err(msg: impl Into<String>) -> CandleError {
    CandleError::Engine(msg.into())
}

pub(super) fn invalid_activation(msg: impl Into<String>) -> CandleError {
    CandleError::InvalidActivation(msg.into())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandleDevicePreference {
    Cpu,
    Auto { max_vram_mb: u32 },
    CudaOrdinal { ordinal: usize, max_vram_mb: u32 },
}

impl Default for CandleDevicePreference {
    fn default() -> Self {
        Self::Auto {
            max_vram_mb: u32::MAX,
        }
    }
}

pub(super) fn select_device(preference: CandleDevicePreference, estimated_slice_mb: u32) -> Device {
    match preference {
        CandleDevicePreference::Cpu => Device::Cpu,
        CandleDevicePreference::Auto { max_vram_mb } => {
            select_cuda_or_metal(0, max_vram_mb, estimated_slice_mb, true)
        }
        CandleDevicePreference::CudaOrdinal {
            ordinal,
            max_vram_mb,
        } => select_cuda_or_metal(ordinal, max_vram_mb, estimated_slice_mb, false),
    }
}

fn select_cuda_or_metal(
    #[allow(unused_variables)] cuda_ordinal: usize,
    max_vram_mb: u32,
    estimated_slice_mb: u32,
    #[allow(unused_variables)] allow_metal: bool,
) -> Device {
    if max_vram_mb < estimated_slice_mb {
        warn!(
            max_vram_mb,
            estimated_slice_mb, "slice exceeds pledged VRAM; falling back to CPU"
        );
        return Device::Cpu;
    }

    #[cfg(feature = "cuda")]
    match Device::new_cuda(cuda_ordinal) {
        Ok(device) => {
            info!(
                cuda_ordinal,
                estimated_slice_mb, "using CUDA device for candle slice"
            );
            return device;
        }
        Err(err) => {
            warn!(
                cuda_ordinal,
                estimated_slice_mb,
                error = %err,
                "Device::new_cuda failed; falling back"
            );
        }
    }

    #[cfg(feature = "metal")]
    if allow_metal {
        match Device::new_metal(0) {
            Ok(device) => {
                info!(estimated_slice_mb, "using Metal device for candle slice");
                return device;
            }
            Err(err) => {
                warn!(
                    estimated_slice_mb,
                    error = %err,
                    "Device::new_metal failed; falling back"
                );
            }
        }
    }

    warn!(
        estimated_slice_mb,
        "GPU backend unavailable at runtime; falling back to CPU"
    );
    Device::Cpu
}
/// A layer-sliced transformer. See the module docs.
pub struct CandleSliceBackend {
    inner: Arc<Mutex<Inner>>,
    cfg: CandleConfig,
    source: Arc<dyn WeightSource>,
    vocab_table: Option<Arc<VocabMaskTable>>,
}

impl CandleSliceBackend {
    pub fn new(cfg: CandleConfig, source: Arc<dyn WeightSource>) -> CResult<Self> {
        Self::with_device_preference(cfg, source, CandleDevicePreference::default())
    }

    pub fn with_device_preference(
        cfg: CandleConfig,
        source: Arc<dyn WeightSource>,
        device_preference: CandleDevicePreference,
    ) -> CResult<Self> {
        cfg.validate()?;
        Ok(Self {
            inner: Arc::new(Mutex::new(Inner::new(
                cfg.clone(),
                source.clone(),
                device_preference,
            ))),
            cfg,
            source,
            vocab_table: None,
        })
    }

    /// Attach a [`SwarmTokenizer`] so terminal verification can enforce [`GrammarConstraint`] logit masks.
    pub fn with_tokenizer(mut self, tokenizer: &dyn SwarmTokenizer) -> Self {
        self.vocab_table = Some(Arc::new(VocabMaskTable::from_tokenizer(tokenizer)));
        self
    }

    /// Attach a pre-built [`VocabMaskTable`] for grammar-constrained verification.
    pub fn with_vocab_mask_table(mut self, table: Arc<VocabMaskTable>) -> Self {
        self.vocab_table = Some(table);
        self
    }

    /// A deterministic model with seeded random weights, for tests and demos.
    /// Two backends built from the same `(cfg, seed)` are the same model.
    pub fn from_tiny_config(cfg: CandleConfig, seed: u64) -> CResult<Self> {
        let source = Arc::new(TinyWeights {
            cfg: cfg.clone(),
            seed,
        });
        Self::new(cfg, source)
    }

    /// Open a `.gguf`, a `.safetensors` file (with `config.json` beside it) or
    /// a directory of safetensors shards plus `config.json`. Reads headers
    /// only; weights load in [`InferenceEngine::load_layer_slice`]. Blocking:
    /// call from `spawn_blocking`.
    pub fn from_file(path: &Path) -> CResult<Self> {
        Self::from_file_with_security(
            path,
            CandleDevicePreference::default(),
            &crate::path_safety::ModelLoadSecurity::default(),
        )
    }

    pub fn from_file_with_device_preference(
        path: &Path,
        device_preference: CandleDevicePreference,
    ) -> CResult<Self> {
        Self::from_file_with_security(
            path,
            device_preference,
            &crate::path_safety::ModelLoadSecurity::default(),
        )
    }

    /// Open a `.gguf`, `.safetensors` file, or sharded directory while enforcing [`ModelLoadSecurity`].
    pub fn from_file_with_security(
        path: &Path,
        device_preference: CandleDevicePreference,
        security: &crate::path_safety::ModelLoadSecurity,
    ) -> CResult<Self> {
        let is_gguf_dir = path.is_dir()
            && !path.join("config.json").exists()
            && std::fs::read_dir(path).ok().is_some_and(|mut entries| {
                entries.any(|e| {
                    e.ok()
                        .and_then(|ent| ent.file_name().to_str().map(|s| s.ends_with(".gguf")))
                        .unwrap_or(false)
                })
            });
        if path.extension().is_some_and(|x| x == "gguf") || is_gguf_dir {
            let (source, cfg) =
                crate::loader::GgufShardedWeights::open_with_security(path, security)?;
            return Ok(
                Self::with_device_preference(cfg, Arc::new(source), device_preference)?
                    .with_ram_constrained_auto(true),
            );
        }
        let config_dir = if path.is_dir() {
            path.to_path_buf()
        } else {
            path.parent()
                .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
        };
        let config_path = crate::path_safety::validate_contained_file_with_security(
            &config_dir,
            "config.json",
            security,
        )
        .map_err(|e| {
            CandleError::Config(format!(
                "validating {} (needed next to safetensors weights): {e}",
                config_dir.join("config.json").display()
            ))
        })?;
        let manifest = crate::path_safety::load_sha256sums_from_dir(&config_dir, security)?;
        crate::path_safety::verify_file_checksum_against_manifest(
            "config.json",
            &config_path,
            manifest.as_ref(),
            security.require_checksums,
            false,
        )?;
        let text = std::fs::read_to_string(&config_path).map_err(|e| {
            CandleError::Config(format!(
                "reading {} (needed next to safetensors weights): {e}",
                config_path.display()
            ))
        })?;
        let cfg = CandleConfig::from_hf_json(&text)?;
        let source = SafetensorsWeights::open_with_security(path, security)?;
        Ok(
            Self::with_device_preference(cfg, Arc::new(source), device_preference)?
                .with_ram_constrained_auto(true),
        )
    }

    pub fn config(&self) -> &CandleConfig {
        &self.cfg
    }

    pub fn n_layers(&self) -> u16 {
        self.cfg.n_layers
    }

    pub fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }

    /// Return the format-accurate [`ModelMemoryProfile`](crate::loader::ModelMemoryProfile)
    /// for this backend's underlying weight source.
    pub fn memory_profile(&self) -> crate::loader::ModelMemoryProfile {
        self.source.memory_profile(&self.cfg)
    }

    /// Names of the tensors the current slice read from its source (sorted).
    pub fn loaded_tensors(&self) -> Vec<String> {
        let mut names = lock(&self.inner).loaded.clone();
        names.sort();
        names
    }

    /// Configure the KV-cache compression mode (`auto`, `turboquant`, or `fp16`).
    pub fn with_kv_quant_mode(self, mode: KvQuantMode) -> Self {
        lock(&self.inner).kv_quant_mode = mode;
        self
    }

    /// Hint whether this node is RAM-constrained so `KvQuantMode::Auto` activates TurboQuant on CPU.
    pub fn with_ram_constrained_auto(self, constrained: bool) -> Self {
        lock(&self.inner).ram_constrained_auto = constrained;
        self
    }

    pub fn kv_quant_mode(&self) -> KvQuantMode {
        lock(&self.inner).kv_quant_mode
    }

    /// Configure independent Key/Value runtime KV cache formats (`f16`, `q8_0`, `q4_0`).
    pub fn with_kv_cache_dtypes(
        self,
        cache_type_k: protocol::KvCacheDType,
        cache_type_v: protocol::KvCacheDType,
    ) -> Self {
        {
            let mut inner = lock(&self.inner);
            inner.kv_cache_config.cache_type_k = cache_type_k;
            inner.kv_cache_config.cache_type_v = cache_type_v;
        }
        self
    }

    /// Configure the full [`protocol::KvCacheConfig`] for this backend's per-device pool.
    pub fn with_kv_cache_config(self, config: protocol::KvCacheConfig) -> Self {
        lock(&self.inner).kv_cache_config = config;
        self
    }

    /// Return the active [`protocol::KvCacheConfig`] for this backend.
    pub fn kv_cache_config(&self) -> protocol::KvCacheConfig {
        lock(&self.inner).kv_cache_config
    }

    /// Return live [`crate::kv_pool::KvPoolStats`] when the block-aligned `KvCachePool` is active.
    pub fn kv_pool_stats(&self) -> Option<crate::kv_pool::KvPoolStats> {
        lock(&self.inner).kv_pool.as_ref().map(|p| p.stats())
    }

    pub fn kv_memory_stats(&self) -> KvMemoryStats {
        lock(&self.inner).kv_memory_stats()
    }

    /// Configure the resident KV cache byte budget across all active sessions.
    pub fn with_max_kv_cache_bytes(self, max_bytes: u64) -> Self {
        lock(&self.inner).max_kv_cache_bytes = max_bytes.max(1);
        self
    }

    /// Configure the host-RAM offload ceiling in bytes (`0` = strict VRAM-only).
    pub fn with_ram_offload_bytes(self, max_bytes: u64) -> Self {
        lock(&self.inner).max_ram_offload_bytes = max_bytes;
        self
    }

    /// Override the usable GPU VRAM budget in bytes for layer offload planning.
    pub fn with_usable_vram_bytes(self, usable_bytes: u64) -> Self {
        lock(&self.inner).usable_vram_bytes = Some(usable_bytes);
        self
    }

    /// Configure the GPU workspace safety margin in bytes subtracted before layer placement.
    pub fn with_safety_margin_bytes(self, margin_bytes: u64) -> Self {
        lock(&self.inner).safety_margin_bytes = margin_bytes;
        self
    }

    /// Return the computed [`LayerOffloadPlan`](crate::offload::LayerOffloadPlan), if any.
    pub fn offload_plan(&self) -> Option<crate::offload::LayerOffloadPlan> {
        lock(&self.inner).offload_plan.clone()
    }

    /// Return live double-buffered H2D offload telemetry.
    pub fn offload_telemetry(&self) -> crate::offload::OffloadTelemetry {
        lock(&self.inner).offload_telemetry
    }

    /// Return live Hybrid MoE telemetry (`moe_is_active == false` for dense models).
    pub fn moe_telemetry(&self) -> MoeStepTelemetry {
        lock(&self.inner)
            .moe_ext
            .as_ref()
            .map_or_else(MoeStepTelemetry::default, MoeCandleExtension::telemetry)
    }

    /// Return the most recent step's exclusive [`crate::telemetry::DecodePhaseMetrics`].
    /// Return `(repack_active_count, repack_skipped_unsupported_dtype)` diagnostics if MoE is active.
    pub fn repack_diagnostics(&self) -> (u64, u64) {
        lock(&self.inner).moe_ext.as_ref().map_or(
            (0, 0),
            super::candle_backend::moe_ext::MoeCandleExtension::repack_diagnostics,
        )
    }

    pub fn last_phase_metrics(&self) -> Option<crate::telemetry::DecodePhaseMetrics> {
        lock(&self.inner).last_phase_metrics
    }

    /// Return aggregated `(hits, misses, evictions)` across all `MoeLayer::expert_cache` instances.
    #[cfg(test)]
    pub(super) fn expert_cache_stats(&self) -> (u64, u64, u64) {
        lock(&self.inner).expert_cache_stats()
    }

    /// Configure the MoE tensor partitioning mode (`auto`, `layer`, `role-aware`).
    pub fn with_moe_split_mode(self, mode: protocol::moe::MoeSplitMode) -> Self {
        lock(&self.inner).moe_split_mode = mode;
        self
    }

    /// Configure the MoE CPU cache-line repacking policy (`auto`, `off`, `force`).
    pub fn with_moe_cpu_repack(self, mode: protocol::moe::CpuRepackMode) -> Self {
        lock(&self.inner).moe_cpu_repack = mode;
        self
    }

    /// Configure the per-layer hot-expert replica slot cap (`1..=16`).
    pub fn with_moe_expert_replicas(self, replicas: u16) -> Self {
        lock(&self.inner).moe_expert_replicas =
            replicas.clamp(1, crate::moe::plan::MAX_EXPERT_REPLICA_SLOTS);
        self
    }

    /// Configure the host-RAM budget in bytes for the CPU MoE expert LRU cache across owned layers.
    pub fn with_moe_cpu_cache_bytes(self, max_bytes: u64) -> Self {
        lock(&self.inner).moe_cpu_cache_bytes = Some(max_bytes);
        self
    }

    /// Configure the MoE activation map EWMA decay factor (`(0.0, 1.0]`).
    pub fn with_moe_activation_decay(self, decay: f64) -> Self {
        if decay.is_finite() && decay > 0.0 && decay <= 1.0 {
            lock(&self.inner).moe_activation_decay = decay;
        }
        self
    }

    /// Configure the maximum MoE expert migration byte budget per step.
    pub fn with_moe_max_migration_bytes(self, max_bytes: u64) -> Self {
        lock(&self.inner).moe_max_migration_bytes = max_bytes;
        self
    }

    /// Configure the MoE VRAM placement policy (`adaptive` or `legacy`).
    pub fn with_moe_vram_policy(
        self,
        policy: crate::moe::placement_policy::MoeVramPolicyKind,
    ) -> Self {
        lock(&self.inner).moe_vram_policy_kind = policy;
        self
    }

    /// Configure an additional VRAM reserve in bytes subtracted from the GPU expert pool budget.
    pub fn with_moe_vram_reserve_bytes(self, reserve_bytes: u64) -> Self {
        lock(&self.inner).moe_vram_reserve_bytes = reserve_bytes;
        self
    }

    /// Configure the opt-in GPU expert prewarm budget in bytes (`0` = disabled).
    pub fn with_moe_prewarm_bytes(self, prewarm_bytes: u64) -> Self {
        lock(&self.inner).moe_prewarm_bytes = prewarm_bytes;
        self
    }

    /// Return a snapshot of the slice-shared [`BoundedGpuExpertPool`] counters, if initialized.
    pub fn gpu_expert_pool_stats(&self) -> Option<crate::moe::vram_cache::GpuExpertCacheStats> {
        lock(&self.inner).gpu_expert_pool_stats()
    }

    /// Configure the phase-aware offload scheduling mode (`auto`, `always-cpu-ram`, `always-gpu-prefetch`).
    pub fn with_offload_mode(self, mode: crate::offload::OffloadMode) -> Self {
        lock(&self.inner).offload_mode = mode;
        self
    }

    /// Configure the per-device DMA staging ring slot count (`2..=MAX_STAGING_RING_SLOTS`).
    pub fn with_offload_ring_slots(self, ring_slots: usize) -> Self {
        lock(&self.inner).offload_ring_slots =
            ring_slots.clamp(2, crate::offload::MAX_STAGING_RING_SLOTS);
        self
    }

    /// Configure the maximum staging pool cap in MiB for RAM-offloaded layers.
    pub fn with_offload_max_staging_mb(self, max_staging_mb: u32) -> Self {
        let bytes = usize::try_from(max_staging_mb)
            .unwrap_or(usize::MAX)
            .saturating_mul(1024 * 1024);
        lock(&self.inner).offload_max_staging_bytes = Some(bytes);
        self
    }

    /// Override the effective PCIe H2D bandwidth (GB/s) used by the offload-cliff cost model.
    pub fn with_pcie_h2d_gbps(self, gbps: f64) -> Self {
        let mut inner = lock(&self.inner);
        inner.offload_cost_profile.pcie_h2d_gbps = gbps;
        inner.offload_cost_profile = inner.offload_cost_profile.sanitize();
        drop(inner);
        self
    }

    /// Configure the full [`OffloadCostProfile`](crate::offload::OffloadCostProfile).
    pub fn with_offload_cost_profile(self, profile: crate::offload::OffloadCostProfile) -> Self {
        lock(&self.inner).offload_cost_profile = profile.sanitize();
        self
    }

    /// Return current host-RAM spilled KV cache bytes.
    pub fn spilled_kv_bytes(&self) -> u64 {
        lock(&self.inner).spilled_kv_bytes()
    }

    /// Configure the maximum context length enforced for `sequence_offset + seq_len`.
    pub fn with_max_context_len(self, max_context_len: usize) -> Self {
        let mut inner = lock(&self.inner);
        inner.max_context_len = max_context_len.min(inner.cfg.max_positions).max(1);
        drop(inner);
        self
    }

    pub fn max_kv_cache_bytes(&self) -> u64 {
        lock(&self.inner).max_kv_cache_bytes
    }

    pub fn resident_kv_bytes(&self) -> u64 {
        lock(&self.inner).resident_kv_bytes()
    }

    pub fn max_context_len(&self) -> usize {
        lock(&self.inner).max_context_len
    }

    pub fn prefix_cache_hits(&self) -> u64 {
        lock(&self.inner).prefix_hits
    }

    /// Configure the tokenizer vocabulary fingerprint used for PrefixKV block hashing.
    pub fn with_vocab_fingerprint(self, vocab_fingerprint: u64) -> Self {
        lock(&self.inner).vocab_fingerprint = vocab_fingerprint;
        self
    }

    /// Return the 1024-bit `KVCompass` Bloom filter of active PrefixKV blocks and block size.
    pub fn prefix_kv_bloom(&self) -> (Vec<u64>, u16) {
        lock(&self.inner).prefix_kv_bloom()
    }

    /// Configure the maximum LoRA/DoRA adapter cache size in megabytes.
    pub fn with_lora_cache_mb(self, mb: u32) -> Self {
        let bytes = usize::try_from(mb)
            .unwrap_or(usize::MAX)
            .saturating_mul(1024 * 1024);
        lock(&self.inner).lora_registry.set_max_bytes(bytes);
        self
    }

    /// Return whether `adapter_id` is currently loaded in the slice's LoRA registry.
    pub fn has_lora_adapter(&self, adapter_id: &str) -> bool {
        lock(&self.inner).lora_registry.has_adapter(adapter_id)
    }

    /// Pre-load a non-terminal early-exit projection head when `load_layer_slice` runs.
    pub fn with_early_exit_enabled(self, enabled: bool) -> Self {
        lock(&self.inner).early_exit_enabled = enabled;
        self
    }

    /// Configure the default wire activation dtype emitted by non-terminal stages.
    pub fn with_wire_dtype(self, wire_dtype: WireDType) -> Self {
        lock(&self.inner).wire_dtype = wire_dtype;
        self
    }

    /// Tokens cached for `session` (0 if none).
    pub fn cached_tokens(&self, session: SessionId) -> usize {
        lock(&self.inner)
            .sessions
            .get(&session.0)
            .map_or(0, |c| c.len)
    }

    /// A full-model greedy drafter over the same weights. Real deployments
    /// point a *smaller* model at this; the same weights give a perfect drafter.
    pub fn full_model_drafter(&self) -> CResult<CandleDrafter> {
        CandleDrafter::new(self.cfg.clone(), self.source.clone())
    }
}
pub(super) async fn blocking<T, F>(f: F) -> protocol::Result<T>
where
    T: Send + 'static,
    F: FnOnce() -> CResult<T> + Send + 'static,
{
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| ProtocolError::Backend(format!("candle task failed: {e}")))?
        .map_err(ProtocolError::from)
}

#[async_trait]
impl InferenceEngine for CandleSliceBackend {
    async fn load_layer_slice(&mut self, start: u16, end: u16) -> protocol::Result<()> {
        let inner = self.inner.clone();
        blocking(move || lock(&inner).load_slice(start, end)).await
    }

    async fn narrow_layer_slice(&mut self, start: u16, end: u16) -> protocol::Result<()> {
        let inner = self.inner.clone();
        blocking(move || lock(&inner).narrow_slice(start, end)).await
    }

    async fn forward_activations(
        &mut self,
        activations: TensorPayload,
        session_id: SessionId,
    ) -> protocol::Result<TensorPayload> {
        let inner = self.inner.clone();
        blocking(move || lock(&inner).forward(session_id.0, &activations)).await
    }

    async fn forward_activations_with_adapter(
        &mut self,
        activations: TensorPayload,
        session_id: SessionId,
        adapter_id: Option<&str>,
    ) -> protocol::Result<TensorPayload> {
        let inner = self.inner.clone();
        let adapter_id = adapter_id.map(str::to_string);
        blocking(move || {
            lock(&inner).forward_with_adapter(session_id.0, &activations, adapter_id.as_deref())
        })
        .await
    }

    async fn forward_activations_wire(
        &mut self,
        activations: TensorPayload,
        session_id: SessionId,
        adapter_id: Option<&str>,
        wire_dtype: WireDType,
    ) -> protocol::Result<TensorPayload> {
        let inner = self.inner.clone();
        let adapter_id = adapter_id.map(str::to_string);
        blocking(move || {
            lock(&inner).forward_with_wire(
                session_id.0,
                &activations,
                adapter_id.as_deref(),
                wire_dtype,
            )
        })
        .await
    }

    async fn forward_activations_with_options(
        &mut self,
        activations: TensorPayload,
        session_id: SessionId,
        options: ForwardExecOptions,
    ) -> protocol::Result<TensorPayload> {
        let inner = self.inner.clone();
        blocking(move || {
            let mut guard = lock(&inner);
            let wire_dtype = options.wire_dtype.unwrap_or(guard.wire_dtype);
            guard.forward_with_options(
                session_id.0,
                &activations,
                options.adapter_id.as_deref(),
                wire_dtype,
                options.logits_mode,
            )
        })
        .await
    }

    fn supports_native_wire_dtypes(&self) -> bool {
        true
    }

    fn has_lora_adapter(&self, adapter_id: &str) -> bool {
        lock(&self.inner).lora_registry.has_adapter(adapter_id)
    }

    fn register_lora_adapter_bytes(
        &mut self,
        descriptor: AdapterDescriptor,
        bytes: &[u8],
    ) -> protocol::Result<()> {
        lock(&self.inner)
            .register_lora_adapter(descriptor, bytes)
            .map_err(ProtocolError::from)
    }

    async fn verify_speculative_batch(
        &self,
        draft_tokens: Vec<u32>,
        activations: TensorPayload,
    ) -> protocol::Result<VerificationResult> {
        self.verify_speculative_batch_with_penalty(draft_tokens, activations, 1.0, Vec::new())
            .await
    }

    async fn verify_speculative_batch_with_penalty(
        &self,
        draft_tokens: Vec<u32>,
        activations: TensorPayload,
        repetition_penalty: f32,
        penalty_tokens: Vec<u32>,
    ) -> protocol::Result<VerificationResult> {
        self.verify_speculative_batch_constrained(
            draft_tokens,
            activations,
            repetition_penalty,
            penalty_tokens,
            None,
            0,
        )
        .await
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
        let inner = self.inner.clone();
        let grammar_owned = grammar.cloned();
        let vocab_table = self.vocab_table.clone();
        blocking(move || {
            let guard = lock(&inner);
            if !guard.is_terminal() {
                return Err(engine_err(
                    "unsupported: only the terminal stage can verify drafts",
                ));
            }
            let vocab = guard.cfg.vocab_size;
            drop(guard);
            if activations.dtype != DataType::Fp32 || activations.shape.len() != 3 {
                return Err(engine_err(
                    "verification needs Fp32 logits [1, rows, vocab]",
                ));
            }
            if activations.shape[2] as usize != vocab {
                return Err(engine_err(
                    "logit width disagrees with the model vocabulary",
                ));
            }
            let rows = activations.shape[1] as usize;
            let logits = activations
                .to_f32()
                .map_err(|e| engine_err(e.to_string()))?;
            let masker = match grammar_owned {
                Some(ref g) => {
                    Some(JsonGrammarMasker::from_constraint(g.clone()).map_err(engine_err)?)
                }
                None => None,
            };
            let gen_count = (activations.sequence_offset as usize)
                .saturating_add(1)
                .saturating_sub(prompt_token_len as usize);
            let gen_prefix = &penalty_tokens[penalty_tokens.len().saturating_sub(gen_count)..];
            let grammar_ctx = match (masker.as_ref(), vocab_table.as_deref()) {
                (Some(m), Some(t)) => Some((m, t, gen_prefix)),
                _ => None,
            };
            verify_greedy_constrained(
                &draft_tokens,
                &logits,
                rows,
                vocab,
                repetition_penalty,
                &penalty_tokens,
                grammar_ctx,
            )
        })
        .await
    }

    async fn sample_terminal_logits(
        &self,
        activations: TensorPayload,
        params: &protocol::TerminalSampleParams,
        repetition_penalty: f32,
        penalty_tokens: Vec<u32>,
        grammar: Option<&GrammarConstraint>,
        prompt_token_len: u32,
    ) -> protocol::Result<(u32, Vec<protocol::TokenLogprob>)> {
        let inner = self.inner.clone();
        let params = params.clone();
        let grammar_owned = grammar.cloned();
        let vocab_table = self.vocab_table.clone();
        blocking(move || {
            let guard = lock(&inner);
            if !guard.is_terminal() {
                return Err(engine_err(
                    "unsupported: only the terminal stage can sample terminal logits",
                ));
            }
            let vocab = guard.cfg.vocab_size;
            drop(guard);
            if activations.dtype != DataType::Fp32 || activations.shape.len() != 3 {
                return Err(engine_err(
                    "terminal sampling needs Fp32 logits [1, rows, vocab]",
                ));
            }
            if activations.shape[2] as usize != vocab {
                return Err(engine_err(
                    "logit width disagrees with the model vocabulary",
                ));
            }
            let rows = activations.shape[1] as usize;
            if rows == 0 {
                return Err(engine_err("terminal sampling needs at least 1 logit row"));
            }
            let logits = activations
                .to_f32()
                .map_err(|e| engine_err(e.to_string()))?;
            let last_row = &logits[(rows - 1) * vocab..rows * vocab];
            let sampling = crate::SamplingParams {
                temperature: params.temperature,
                top_p: params.top_p,
                top_k: params.top_k as usize,
                repetition_penalty,
                stop_tokens: Vec::new(),
            };
            if let (Some(g), Some(table)) = (grammar_owned, vocab_table.as_deref()) {
                let masker = JsonGrammarMasker::from_constraint(g).map_err(engine_err)?;
                let gen_count = (activations.sequence_offset as usize)
                    .saturating_add(1)
                    .saturating_sub(prompt_token_len as usize);
                let gen_prefix = &penalty_tokens[penalty_tokens.len().saturating_sub(gen_count)..];
                let gen_str = table.decode_tokens(gen_prefix);
                let mut masked = last_row.to_vec();
                masker.mask_logits(table, &gen_str, &mut masked);
                crate::sample_terminal_row(
                    &masked,
                    &sampling,
                    params.seed,
                    &penalty_tokens,
                    params.top_logprobs,
                )
                .map_err(|e| engine_err(e.to_string()))
            } else {
                crate::sample_terminal_row(
                    last_row,
                    &sampling,
                    params.seed,
                    &penalty_tokens,
                    params.top_logprobs,
                )
                .map_err(|e| engine_err(e.to_string()))
            }
        })
        .await
    }

    async fn evict_kv_cache(
        &mut self,
        session_id: SessionId,
        before_offset: u32,
    ) -> protocol::Result<()> {
        let inner = self.inner.clone();
        blocking(move || lock(&inner).evict(session_id.0, before_offset as usize)).await
    }

    fn kv_memory_stats(&self) -> KvMemoryStats {
        lock(&self.inner).kv_memory_stats()
    }

    fn offload_telemetry_snapshot(&self) -> (u16, f32) {
        let t = lock(&self.inner).offload_telemetry;
        (t.ram_offloaded_layers, t.last_step_h2d_ms)
    }

    fn moe_telemetry_snapshot(&self) -> Option<protocol::moe::MoeTelemetrySnapshot> {
        let t = self.moe_telemetry();
        t.moe_is_active.then_some(t)
    }

    fn prefers_lan_fp16(&self) -> bool {
        self.cfg.hidden_size > 256
    }

    async fn export_kv_snapshot(
        &self,
        session_id: SessionId,
    ) -> protocol::Result<Option<KvSessionSnapshot>> {
        let inner = self.inner.clone();
        blocking(move || lock(&inner).export_snapshot(session_id.0)).await
    }

    async fn import_kv_snapshot(
        &mut self,
        session_id: SessionId,
        snapshot: KvSessionSnapshot,
    ) -> protocol::Result<()> {
        let inner = self.inner.clone();
        blocking(move || lock(&inner).import_snapshot(session_id.0, snapshot)).await
    }

    fn set_vocab_fingerprint_hint(&mut self, vocab_fingerprint: u64) {
        lock(&self.inner).vocab_fingerprint = vocab_fingerprint;
    }

    fn prefix_kv_bloom(&self) -> (Vec<u64>, u16) {
        lock(&self.inner).prefix_kv_bloom()
    }

    async fn evaluate_early_exit(
        &self,
        hidden_activations: &TensorPayload,
        exited_at_layer: u16,
        total_layers: u16,
        threshold: f32,
    ) -> protocol::Result<Option<EarlyExitDecision>> {
        if !threshold.is_finite()
            || !(0.0..1.0).contains(&threshold)
            || total_layers == 0
            || exited_at_layer == 0
            || exited_at_layer >= total_layers
        {
            return Ok(None);
        }
        let inner = self.inner.clone();
        let hidden = hidden_activations.clone();
        blocking(move || {
            lock(&inner).evaluate_early_exit(&hidden, exited_at_layer, total_layers, threshold)
        })
        .await
    }
}
