//! Pure, deterministic model memory sizing estimator (dense + MoE) from
//! `CandleConfig` or exact GGUF/Safetensors [`ModelMemoryProfile`] metadata.

use crate::candle_backend::CandleConfig;
use crate::loader::ModelMemoryProfile;
use protocol::{ClusterModelSpec, KvQuantMode, SpilloverPolicy};

/// Default KV-cache context window used when planning slice memory footprints.
pub const DEFAULT_PLANNER_KV_CTX: usize = 2048;

/// Default CUDA activation workspace headroom reserved per GPU stage (MiB).
pub const DEFAULT_GPU_WORKSPACE_HEADROOM_MB: u64 = 256;

/// Pure, deterministic memory specification for a transformer model.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelMemorySpec {
    pub total_layers: u16,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub tie_word_embeddings: bool,
    pub num_attention_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub dtype_bytes: f32,
    /// Embedding table bytes charged strictly to the node hosting layer `0`.
    pub embed_bytes: u64,
    /// `output_norm + lm_head` bytes charged strictly to the node hosting `total_layers - 1`.
    pub head_bytes: u64,
    /// Always-resident dense/hot-trunk weight bytes per decoder layer.
    pub per_layer_pinned_bytes: Vec<u64>,
    /// Routed MoE expert bank bytes per decoder layer (`0` for dense layers).
    pub per_layer_expert_bytes: Vec<u64>,
    /// Uncompressed FP16 KV-cache bytes per token per layer (`2 * n_kv_heads * head_dim * 2`).
    pub kv_bytes_per_token_per_layer_fp16: u64,
}

/// Breakdown of estimated memory for a contiguous layer slice `[start, end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SliceMemoryEstimate {
    pub pinned_bytes: u64,
    pub expert_bytes: u64,
    pub stage0_embed_bytes: u64,
    pub tail_head_bytes: u64,
    pub kv_bytes: u64,
    pub total_bytes: u64,
}

/// Spillover recommendation for a node hosting a slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpilloverRecommendation {
    pub policy: SpilloverPolicy,
    pub recommended_ram_offload_mb: u64,
    pub fits_strictly_in_vram: bool,
}

impl ModelMemorySpec {
    /// Build a sizing spec from HuggingFace `config.json` (`CandleConfig`) and nominal bytes/weight.
    pub fn from_candle_config(
        cfg: &CandleConfig,
        dtype_bytes: f32,
        tie_word_embeddings: bool,
    ) -> Self {
        let bytes_per_elem = f64::from(dtype_bytes.max(0.25));
        let scale_elems = |elems: usize| -> u64 { ((elems as f64) * bytes_per_elem).ceil() as u64 };

        let embed_bytes = scale_elems(cfg.vocab_size.saturating_mul(cfg.hidden_size));
        let norm_bytes = scale_elems(cfg.hidden_size);
        let head_bytes = norm_bytes.saturating_add(embed_bytes);

        let mut per_layer_pinned_bytes = Vec::with_capacity(usize::from(cfg.n_layers));
        let mut per_layer_expert_bytes = Vec::with_capacity(usize::from(cfg.n_layers));

        let q_dim = cfg.n_heads.saturating_mul(cfg.head_dim);
        let kv_dim = cfg.n_kv_heads.saturating_mul(cfg.head_dim);
        let attn_elems = 2usize
            .saturating_mul(cfg.hidden_size)
            .saturating_mul(q_dim)
            .saturating_add(
                2usize
                    .saturating_mul(cfg.hidden_size)
                    .saturating_mul(kv_dim),
            )
            .saturating_add(2usize.saturating_mul(cfg.hidden_size));

        for layer_idx in 0..usize::from(cfg.n_layers) {
            if cfg.is_moe_layer(layer_idx) {
                let moe_inter = cfg.moe_intermediate_size.unwrap_or(cfg.intermediate_size);
                let router_elems = cfg.hidden_size.saturating_mul(usize::from(cfg.num_experts));
                let shared_elems = usize::from(cfg.num_shared_experts)
                    .saturating_mul(3)
                    .saturating_mul(cfg.hidden_size)
                    .saturating_mul(moe_inter);
                let pinned = scale_elems(
                    attn_elems
                        .saturating_add(router_elems)
                        .saturating_add(shared_elems),
                );
                let expert = scale_elems(
                    usize::from(cfg.num_experts)
                        .saturating_mul(3)
                        .saturating_mul(cfg.hidden_size)
                        .saturating_mul(moe_inter),
                );
                per_layer_pinned_bytes.push(pinned);
                per_layer_expert_bytes.push(expert);
            } else {
                let mlp_elems = 3usize
                    .saturating_mul(cfg.hidden_size)
                    .saturating_mul(cfg.intermediate_size);
                per_layer_pinned_bytes.push(scale_elems(attn_elems.saturating_add(mlp_elems)));
                per_layer_expert_bytes.push(0);
            }
        }

        let kv_bytes_per_token_per_layer_fp16 = (cfg.n_kv_heads as u64)
            .saturating_mul(cfg.head_dim as u64)
            .saturating_mul(4);

        Self {
            total_layers: cfg.n_layers,
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            vocab_size: cfg.vocab_size,
            tie_word_embeddings,
            num_attention_heads: cfg.n_heads,
            num_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            dtype_bytes,
            embed_bytes,
            head_bytes,
            per_layer_pinned_bytes,
            per_layer_expert_bytes,
            kv_bytes_per_token_per_layer_fp16,
        }
    }

    /// Build a sizing spec preferring exact tensor byte counts from [`ModelMemoryProfile`].
    pub fn from_memory_profile(
        cfg: &CandleConfig,
        profile: &ModelMemoryProfile,
        tie_word_embeddings: bool,
    ) -> Self {
        let mut spec = Self::from_candle_config(cfg, 2.0, tie_word_embeddings);
        if profile.stage0_embedding_bytes > 0 {
            spec.embed_bytes = profile.stage0_embedding_bytes;
        }
        if profile.tail_head_bytes > 0 {
            spec.head_bytes = profile.tail_head_bytes;
        }
        if profile.kv_bytes_per_token_per_layer > 0 {
            spec.kv_bytes_per_token_per_layer_fp16 = profile.kv_bytes_per_token_per_layer;
        }
        for idx in 0..usize::from(cfg.n_layers) {
            if let Some(moe) = profile.moe_layers.get(idx).filter(|g| g.is_moe_layer()) {
                spec.per_layer_pinned_bytes[idx] = moe.hot_trunk_bytes;
                spec.per_layer_expert_bytes[idx] = moe.routed_experts_total_bytes;
            } else if let Some(&exact) = profile.per_layer_weight_bytes_exact.get(idx) {
                spec.per_layer_pinned_bytes[idx] = exact;
                spec.per_layer_expert_bytes[idx] = 0;
            } else if profile.per_layer_weight_bytes > 0 {
                spec.per_layer_pinned_bytes[idx] = profile.per_layer_weight_bytes;
                spec.per_layer_expert_bytes[idx] = 0;
            }
        }
        spec
    }

    /// Construct a uniform per-layer fallback spec (used when only `--total-layers` and `--layer-mem-mb` are known).
    pub fn uniform_fallback(total_layers: u16, per_layer_mb: u32) -> Self {
        let layer_bytes = u64::from(per_layer_mb.max(1)).saturating_mul(1024 * 1024);
        Self {
            total_layers,
            hidden_size: 0,
            intermediate_size: 0,
            vocab_size: 0,
            tie_word_embeddings: false,
            num_attention_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
            dtype_bytes: 2.0,
            embed_bytes: 0,
            head_bytes: 0,
            per_layer_pinned_bytes: vec![layer_bytes; usize::from(total_layers)],
            per_layer_expert_bytes: vec![0; usize::from(total_layers)],
            kv_bytes_per_token_per_layer_fp16: 0,
        }
    }

    /// True if layer `layer_idx` has routed MoE experts.
    pub fn is_moe_layer(&self, layer_idx: u16) -> bool {
        self.per_layer_expert_bytes
            .get(usize::from(layer_idx))
            .copied()
            .unwrap_or(0)
            > 0
    }

    /// Total weight bytes (pinned + routed experts) for a single decoder layer.
    pub fn per_layer_bytes(&self, layer_idx: u16) -> u64 {
        let idx = usize::from(layer_idx);
        let pinned = self.per_layer_pinned_bytes.get(idx).copied().unwrap_or(0);
        let expert = self.per_layer_expert_bytes.get(idx).copied().unwrap_or(0);
        pinned.saturating_add(expert)
    }

    /// Total weight bytes across all layers plus stage0/tail overheads (excluding tie double-count).
    pub fn total_model_bytes(&self) -> u64 {
        let layers_sum: u64 = (0..self.total_layers)
            .map(|i| self.per_layer_bytes(i))
            .sum();
        let head = if self.tie_word_embeddings {
            self.head_bytes.saturating_sub(self.embed_bytes)
        } else {
            self.head_bytes
        };
        layers_sum
            .saturating_add(self.embed_bytes)
            .saturating_add(head)
    }

    /// KV-cache reserve bytes for `num_layers` at `target_ctx` tokens.
    pub fn kv_reserve_bytes(
        &self,
        num_layers: u16,
        target_ctx: usize,
        kv_quant: KvQuantMode,
        is_cpu: bool,
    ) -> u64 {
        let fp16_bytes = u64::from(num_layers)
            .saturating_mul(u64::try_from(target_ctx).unwrap_or(u64::MAX))
            .saturating_mul(self.kv_bytes_per_token_per_layer_fp16);
        let use_turboquant = match kv_quant {
            KvQuantMode::TurboQuant => true,
            KvQuantMode::Auto => is_cpu,
            KvQuantMode::Fp16 => false,
        };
        if use_turboquant {
            fp16_bytes.div_ceil(5)
        } else {
            fp16_bytes
        }
    }

    /// Estimate full memory breakdown for a contiguous half-open slice `[start, end)`.
    pub fn slice_bytes(
        &self,
        start: u16,
        end: u16,
        target_ctx: usize,
        kv_quant: KvQuantMode,
        is_cpu: bool,
    ) -> SliceMemoryEstimate {
        let mut pinned_bytes = 0u64;
        let mut expert_bytes = 0u64;
        for idx in start..end {
            let i = usize::from(idx);
            pinned_bytes = pinned_bytes
                .saturating_add(self.per_layer_pinned_bytes.get(i).copied().unwrap_or(0));
            expert_bytes = expert_bytes
                .saturating_add(self.per_layer_expert_bytes.get(i).copied().unwrap_or(0));
        }
        let stage0_embed_bytes = if start == 0 { self.embed_bytes } else { 0 };
        let tail_head_bytes = if end >= self.total_layers && self.total_layers > 0 {
            if start == 0 && self.tie_word_embeddings {
                self.head_bytes.saturating_sub(self.embed_bytes)
            } else {
                self.head_bytes
            }
        } else {
            0
        };
        let kv_bytes =
            self.kv_reserve_bytes(end.saturating_sub(start), target_ctx, kv_quant, is_cpu);
        let total_bytes = pinned_bytes
            .saturating_add(expert_bytes)
            .saturating_add(stage0_embed_bytes)
            .saturating_add(tail_head_bytes)
            .saturating_add(kv_bytes);
        SliceMemoryEstimate {
            pinned_bytes,
            expert_bytes,
            stage0_embed_bytes,
            tail_head_bytes,
            kv_bytes,
            total_bytes,
        }
    }

    /// Recommend a spillover policy and RAM offload cap for a node hosting `slice`.
    pub fn recommend_spillover(
        slice: &SliceMemoryEstimate,
        vram_usable_mb: u64,
        ram_usable_mb: u64,
        is_cuda: bool,
        headroom_mb: u64,
        spillover_override: Option<SpilloverPolicy>,
    ) -> Result<SpilloverRecommendation, String> {
        if !is_cuda {
            if spillover_override == Some(SpilloverPolicy::GpuOnly) {
                return Err(
                    "CPU-only worker cannot satisfy forced --spillover-policy gpu-only".into(),
                );
            }
            let slice_mb = slice.total_bytes.div_ceil(1024 * 1024);
            if ram_usable_mb > 0 && slice_mb > ram_usable_mb {
                return Err(format!(
                    "CPU slice requires {slice_mb} MB, exceeding usable RAM {ram_usable_mb} MB"
                ));
            }
            return Ok(SpilloverRecommendation {
                policy: spillover_override.unwrap_or(SpilloverPolicy::AllowCpuHotPath),
                recommended_ram_offload_mb: 0,
                fits_strictly_in_vram: false,
            });
        }

        let slice_mb = slice.total_bytes.div_ceil(1024 * 1024);
        let needed_vram_mb = slice_mb.saturating_add(headroom_mb);
        if needed_vram_mb <= vram_usable_mb {
            return Ok(SpilloverRecommendation {
                policy: spillover_override.unwrap_or(SpilloverPolicy::GpuOnly),
                recommended_ram_offload_mb: 0,
                fits_strictly_in_vram: true,
            });
        }

        if spillover_override == Some(SpilloverPolicy::GpuOnly) {
            return Err(format!(
                "slice requires {needed_vram_mb} MB VRAM (incl. {headroom_mb} MB headroom), exceeding usable VRAM {vram_usable_mb} MB under forced gpu-only policy"
            ));
        }

        let excess_mb = needed_vram_mb.saturating_sub(vram_usable_mb);
        if excess_mb > ram_usable_mb {
            return Err(format!(
                "slice requires {excess_mb} MB host RAM offload, exceeding usable RAM {ram_usable_mb} MB"
            ));
        }
        Ok(SpilloverRecommendation {
            policy: spillover_override.unwrap_or(SpilloverPolicy::GpuPreferred),
            recommended_ram_offload_mb: excess_mb,
            fits_strictly_in_vram: false,
        })
    }

    /// Convert to a `protocol::ClusterModelSpec` for the control-plane coordinator planner.
    pub fn to_cluster_spec(&self, model_hash: impl Into<String>) -> ClusterModelSpec {
        ClusterModelSpec {
            total_layers: self.total_layers,
            tie_word_embeddings: self.tie_word_embeddings,
            embed_bytes: self.embed_bytes,
            head_bytes: self.head_bytes,
            per_layer_pinned_bytes: self.per_layer_pinned_bytes.clone(),
            per_layer_expert_bytes: self.per_layer_expert_bytes.clone(),
            kv_bytes_per_token_per_layer_fp16: self.kv_bytes_per_token_per_layer_fp16,
            model_hash: model_hash.into(),
            expected_shard_roots: Vec::new(),
        }
    }
}

#[cfg(test)]
#[path = "sizing_tests.rs"]
mod tests;
