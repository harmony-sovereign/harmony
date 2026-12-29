//! Transformer decoder configuration (`CandleConfig`) parsed from HuggingFace
//! `config.json` or GGUF metadata, plus RoPE frequency scaling (`linear`,
//! `llama3`, `yarn`).

use super::{CResult, CandleError};
use candle_core::quantized::gguf_file;

#[derive(Debug, Clone, PartialEq)]
enum RopeScaling {
    Linear {
        factor: f32,
    },
    Llama3 {
        factor: f32,
        low_freq_factor: f32,
        high_freq_factor: f32,
        original_max_position_embeddings: usize,
    },
    Yarn {
        factor: f32,
        original_max_position_embeddings: usize,
        beta_fast: f32,
        beta_slow: f32,
        attention_factor: f32,
    },
}

/// Architecture hyper-parameters of a Llama / Qwen2 style decoder.
#[derive(Debug, Clone, PartialEq)]
pub struct CandleConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub n_layers: u16,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rms_eps: f64,
    pub rope_theta: f64,
    pub max_positions: usize,
    /// Q/K/V projections carry a bias (Qwen2).
    pub attn_bias: bool,
    /// Rotate adjacent pairs (llama.cpp's permuted Llama GGUF) instead of
    /// the two halves (HuggingFace layout).
    pub rope_interleaved: bool,
    /// Total routed experts per MoE layer (`0` for dense models).
    pub num_experts: u16,
    /// Active routed experts selected per token (`0` for dense models).
    pub num_experts_per_tok: u16,
    /// Optional per-expert intermediate FFN size (`None` when dense or equal to `intermediate_size`).
    pub moe_intermediate_size: Option<usize>,
    /// Number of always-active shared experts per MoE layer (`0` when absent).
    pub num_shared_experts: u16,
    /// Normalize top-k router probabilities so they sum to 1.0 (`true` by default for `qwen3_moe`).
    pub norm_topk_prob: bool,
    /// Layer indices that use dense MLP instead of MoE.
    pub mlp_only_layers: Vec<u16>,
    /// Optional sparse MoE step (e.g. `1` = every layer, `2` = every 2nd layer).
    pub decoder_sparse_step: Option<u16>,
    /// Optional RoPE scaling policy (`linear`, `llama3`, `yarn`).
    rope_scaling: Option<RopeScaling>,
}

impl CandleConfig {
    /// Returns `true` iff this model configuration declares MoE routed experts.
    pub fn is_moe(&self) -> bool {
        self.num_experts > 0
    }

    /// Returns `true` iff decoder layer `layer_idx` uses routed MoE experts.
    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        if !self.is_moe() {
            return false;
        }
        if u16::try_from(layer_idx).is_ok_and(|idx| self.mlp_only_layers.contains(&idx)) {
            return false;
        }
        match self.decoder_sparse_step {
            Some(0) => false,
            Some(step) => (layer_idx + 1).is_multiple_of(step as usize),
            None => true,
        }
    }

    /// A deterministic miniature model: real dimensions, tiny sizes. The
    /// vocabulary matches the byte-level tokenizer (260 ids).
    pub fn tiny() -> Self {
        Self {
            vocab_size: 260,
            hidden_size: 128,
            intermediate_size: 256,
            n_layers: 32,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 32,
            rms_eps: 1e-5,
            rope_theta: 10_000.0,
            max_positions: 2048,
            attn_bias: false,
            rope_interleaved: false,
            num_experts: 0,
            num_experts_per_tok: 0,
            moe_intermediate_size: None,
            num_shared_experts: 0,
            norm_topk_prob: false,
            mlp_only_layers: Vec::new(),
            decoder_sparse_step: None,
            rope_scaling: None,
        }
    }

    pub fn validate(&self) -> CResult<()> {
        let bad = |what: &str| Err(CandleError::Config(what.to_string()));
        if self.vocab_size == 0 || self.hidden_size == 0 || self.intermediate_size == 0 {
            return bad("vocab, hidden and intermediate sizes must be non-zero");
        }
        if self.n_layers == 0 || self.n_heads == 0 || self.n_kv_heads == 0 || self.head_dim == 0 {
            return bad("layer, head and head-dim counts must be non-zero");
        }
        if !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return bad("n_heads must be a multiple of n_kv_heads");
        }
        if !self.head_dim.is_multiple_of(2) {
            return bad("head_dim must be even for RoPE");
        }
        if self.max_positions == 0 || !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return bad("max_positions and rms_eps must be positive");
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return bad("rope_theta must be positive");
        }
        if self.is_moe() {
            if self.num_experts_per_tok == 0 || self.num_experts_per_tok > self.num_experts {
                return bad("num_experts_per_tok must be in 1..=num_experts for MoE models");
            }
            if self.moe_intermediate_size == Some(0) {
                return bad("moe_intermediate_size must be positive for MoE models");
            }
        }
        let _ = self.checked_layer_params()?;
        if let Some(scaling) = &self.rope_scaling {
            let valid = |x: f32| x.is_finite() && x > 0.0;
            match scaling {
                RopeScaling::Linear { factor } => {
                    if !valid(*factor) {
                        return bad("linear rope_scaling.factor must be positive");
                    }
                }
                RopeScaling::Llama3 {
                    factor,
                    low_freq_factor,
                    high_freq_factor,
                    original_max_position_embeddings,
                } => {
                    if !valid(*factor) || !valid(*low_freq_factor) || !valid(*high_freq_factor) {
                        return bad("llama3 rope_scaling factors must be positive");
                    }
                    if high_freq_factor <= low_freq_factor {
                        return bad(
                            "llama3 rope_scaling.high_freq_factor must exceed low_freq_factor",
                        );
                    }
                    if *original_max_position_embeddings == 0 {
                        return bad(
                            "llama3 rope_scaling.original_max_position_embeddings must be positive",
                        );
                    }
                }
                RopeScaling::Yarn {
                    factor,
                    original_max_position_embeddings,
                    beta_fast,
                    beta_slow,
                    attention_factor,
                } => {
                    if !valid(*factor)
                        || !valid(*beta_fast)
                        || !valid(*beta_slow)
                        || !valid(*attention_factor)
                    {
                        return bad("yarn rope_scaling factors must be positive");
                    }
                    if beta_fast < beta_slow {
                        return bad("yarn rope_scaling.beta_fast must be >= beta_slow");
                    }
                    if *original_max_position_embeddings == 0 {
                        return bad(
                            "yarn rope_scaling.original_max_position_embeddings must be positive",
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Checked parameter count of one decoder layer, returning an error on `usize` overflow.
    pub fn checked_layer_params(&self) -> CResult<usize> {
        let h = self.hidden_size;
        let q = self
            .n_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| CandleError::Config("n_heads * head_dim overflows usize".into()))?;
        let kv = self
            .n_kv_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| CandleError::Config("n_kv_heads * head_dim overflows usize".into()))?;
        let q_proj = 2usize
            .checked_mul(h)
            .and_then(|v| v.checked_mul(q))
            .ok_or_else(|| CandleError::Config("attention Q/O params overflow usize".into()))?;
        let kv_proj = 2usize
            .checked_mul(h)
            .and_then(|v| v.checked_mul(kv))
            .ok_or_else(|| CandleError::Config("attention K/V params overflow usize".into()))?;
        let mlp_proj = 3usize
            .checked_mul(h)
            .and_then(|v| v.checked_mul(self.intermediate_size))
            .ok_or_else(|| CandleError::Config("MLP params overflow usize".into()))?;
        let norms = 2usize
            .checked_mul(h)
            .ok_or_else(|| CandleError::Config("norm params overflow usize".into()))?;
        q_proj
            .checked_add(kv_proj)
            .and_then(|v| v.checked_add(mlp_proj))
            .and_then(|v| v.checked_add(norms))
            .ok_or_else(|| CandleError::Config("total layer_params overflows usize".into()))
    }

    /// Parameters of one decoder layer.
    pub fn layer_params(&self) -> usize {
        self.checked_layer_params().unwrap_or(usize::MAX)
    }

    /// Memory one layer needs as `f32`, in MB (rounded up): feeds the layer
    /// planner's `--layer-mem-mb`.
    pub fn estimated_layer_mb(&self) -> u32 {
        let bytes = self.layer_params().saturating_mul(4);
        u32::try_from(bytes.div_ceil(1024 * 1024)).unwrap_or(u32::MAX)
    }

    /// Memory one layer needs in FP16 plus default KV-cache headroom (2048 tokens),
    /// in MB (rounded up), for multi-GPU VRAM-weighted layer partitioning.
    pub fn estimated_fp16_layer_mb(&self) -> u32 {
        let weight_bytes = self.layer_params().saturating_mul(2);
        let kv_tokens = self
            .max_positions
            .min(protocol::MAX_WIRE_SEQ_LEN as usize)
            .min(2048);
        let kv_bytes = kv_tokens
            .saturating_mul(2)
            .saturating_mul(self.n_kv_heads)
            .saturating_mul(self.head_dim)
            .saturating_mul(2);
        u32::try_from(weight_bytes.saturating_add(kv_bytes).div_ceil(1024 * 1024))
            .unwrap_or(u32::MAX)
    }

    /// Extra FP16 memory reserved on Stage 0 for `embed_tokens` / `lm_head`, in MB.
    pub fn estimated_stage0_extra_fp16_mb(&self) -> u32 {
        self.vocab_size
            .saturating_mul(self.hidden_size)
            .saturating_mul(2)
            .div_ceil(1024 * 1024) as u32
    }
    /// Parse a HuggingFace `config.json` (`llama`, `mistral` or `qwen2`).
    pub fn from_hf_json(text: &str) -> CResult<Self> {
        let v: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| CandleError::Config(format!("config.json is not valid JSON: {e}")))?;
        let model_type = v["model_type"].as_str().unwrap_or("llama");
        if !matches!(
            model_type,
            "llama"
                | "mistral"
                | "qwen2"
                | "qwen2_moe"
                | "qwen3_moe"
                | "mixtral"
                | "deepseek_v2"
                | "deepseek_v3"
        ) {
            return Err(CandleError::Config(format!(
                "unsupported non-decoder architecture/model_type '{model_type}' (llama, mistral, qwen2 and MoE variants are supported)"
            )));
        }
        let uint = |key: &str| -> CResult<usize> {
            v[key]
                .as_u64()
                .map(|n| n as usize)
                .ok_or_else(|| CandleError::Config(format!("config.json lacks integer '{key}'")))
        };
        let hidden_size = uint("hidden_size")?;
        let n_heads = uint("num_attention_heads")?;
        let n_layers = u16::try_from(uint("num_hidden_layers")?)
            .map_err(|_| CandleError::Config("num_hidden_layers does not fit in u16".into()))?;
        let rope_scaling = Self::parse_hf_rope_scaling(&v)?;
        let moe_intermediate_size = v["moe_intermediate_size"]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok());
        let intermediate_size = match v["intermediate_size"].as_u64() {
            Some(n) => n as usize,
            None if model_type == "qwen3_moe" => moe_intermediate_size.ok_or_else(|| {
                CandleError::Config(
                    "config.json lacks integer 'intermediate_size' or 'moe_intermediate_size'"
                        .into(),
                )
            })?,
            None => {
                return Err(CandleError::Config(
                    "config.json lacks integer 'intermediate_size'".into(),
                ))
            }
        };
        let mlp_only_layers = v["mlp_only_layers"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().and_then(|n| u16::try_from(n).ok()))
                    .collect()
            })
            .unwrap_or_default();
        let decoder_sparse_step = v["decoder_sparse_step"]
            .as_u64()
            .and_then(|n| u16::try_from(n).ok());
        let cfg = Self {
            vocab_size: uint("vocab_size")?,
            hidden_size,
            intermediate_size,
            n_layers,
            n_heads,
            n_kv_heads: v["num_key_value_heads"]
                .as_u64()
                .map_or(n_heads, |n| n as usize),
            head_dim: v["head_dim"]
                .as_u64()
                .map_or(hidden_size / n_heads.max(1), |n| n as usize),
            rms_eps: v["rms_norm_eps"].as_f64().unwrap_or(1e-5),
            rope_theta: v["rope_theta"].as_f64().unwrap_or(10_000.0),
            max_positions: v["max_position_embeddings"].as_u64().unwrap_or(4096) as usize,
            attn_bias: v["attention_bias"]
                .as_bool()
                .unwrap_or(matches!(model_type, "qwen2" | "qwen2_moe")),
            rope_interleaved: false,
            num_experts: v["num_local_experts"]
                .as_u64()
                .or_else(|| v["num_experts"].as_u64())
                .or_else(|| v["n_routed_experts"].as_u64())
                .and_then(|n| u16::try_from(n).ok())
                .unwrap_or(0),
            num_experts_per_tok: v["num_experts_per_tok"]
                .as_u64()
                .and_then(|n| u16::try_from(n).ok())
                .unwrap_or(0),
            moe_intermediate_size,
            num_shared_experts: v["n_shared_experts"]
                .as_u64()
                .and_then(|n| u16::try_from(n).ok())
                .unwrap_or(0),
            norm_topk_prob: v["norm_topk_prob"]
                .as_bool()
                .unwrap_or(model_type == "qwen3_moe"),
            mlp_only_layers,
            decoder_sparse_step,
            rope_scaling,
        };
        if model_type == "qwen3_moe"
            && (!cfg.is_moe() || cfg.moe_intermediate_size.is_none_or(|s| s == 0))
        {
            return Err(CandleError::Config(
                "qwen3_moe config.json requires positive num_experts, num_experts_per_tok, and moe_intermediate_size"
                    .into(),
            ));
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// Read the hyper-parameters from GGUF metadata (`llama` or `qwen2`).
    pub(crate) fn from_gguf(content: &gguf_file::Content) -> CResult<Self> {
        let md = &content.metadata;
        let arch = md
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .ok_or_else(|| CandleError::Config("GGUF has no general.architecture".into()))?
            .clone();
        if !matches!(
            arch.as_str(),
            "llama" | "qwen2" | "qwen2moe" | "qwen3moe" | "deepseek2"
        ) {
            return Err(CandleError::Config(format!(
                "unsupported GGUF architecture '{arch}' (llama, qwen2 and MoE variants are supported)"
            )));
        }
        let get = |key: &str| md.get(&format!("{arch}.{key}"));
        let uint = |key: &str| -> CResult<usize> {
            get(key)
                .and_then(|v| v.to_u32().ok())
                .map(|n| n as usize)
                .ok_or_else(|| CandleError::Config(format!("GGUF lacks {arch}.{key}")))
        };
        let n_heads = uint("attention.head_count")?;
        let hidden_size = uint("embedding_length")?;
        let embed = content
            .tensor_infos
            .get("token_embd.weight")
            .ok_or_else(|| CandleError::Config("GGUF has no token_embd.weight".into()))?;
        let moe_intermediate_size = get("expert_feed_forward_length")
            .and_then(|v| v.to_u32().ok())
            .map(|n| n as usize);
        let intermediate_size = match uint("feed_forward_length") {
            Ok(n) => n,
            Err(_) if arch == "qwen3moe" => moe_intermediate_size.ok_or_else(|| {
                CandleError::Config(format!(
                    "GGUF lacks {arch}.feed_forward_length or {arch}.expert_feed_forward_length"
                ))
            })?,
            Err(e) => return Err(e),
        };
        let norm_topk_prob = match get("expert_weights_norm") {
            Some(gguf_file::Value::Bool(b)) => *b,
            _ => arch == "qwen3moe",
        };
        let cfg = Self {
            vocab_size: embed.shape.dims().first().copied().unwrap_or(0),
            hidden_size,
            intermediate_size,
            n_layers: u16::try_from(uint("block_count")?)
                .map_err(|_| CandleError::Config("block_count does not fit in u16".into()))?,
            n_heads,
            n_kv_heads: uint("attention.head_count_kv").unwrap_or(n_heads),
            head_dim: uint("attention.key_length").unwrap_or(hidden_size / n_heads.max(1)),
            rms_eps: get("attention.layer_norm_rms_epsilon")
                .and_then(|v| v.to_f32().ok())
                .map_or(1e-5, f64::from),
            rope_theta: get("rope.freq_base")
                .and_then(|v| v.to_f32().ok())
                .map_or(10_000.0, f64::from),
            max_positions: uint("context_length").unwrap_or(4096),
            attn_bias: content.tensor_infos.contains_key("blk.0.attn_q.bias"),
            // llama.cpp permutes Llama q/k weights for interleaved RoPE; Qwen2 is not permuted.
            rope_interleaved: arch == "llama",
            num_experts: get("expert_count")
                .and_then(|v| v.to_u32().ok())
                .and_then(|n| u16::try_from(n).ok())
                .unwrap_or(0),
            num_experts_per_tok: get("expert_used_count")
                .and_then(|v| v.to_u32().ok())
                .and_then(|n| u16::try_from(n).ok())
                .unwrap_or(0),
            moe_intermediate_size,
            num_shared_experts: get("expert_shared_count")
                .and_then(|v| v.to_u32().ok())
                .and_then(|n| u16::try_from(n).ok())
                .unwrap_or(0),
            norm_topk_prob,
            mlp_only_layers: Vec::new(),
            decoder_sparse_step: None,
            rope_scaling: Self::parse_gguf_rope_scaling(content, &arch)?,
        };
        if arch == "qwen3moe"
            && (!cfg.is_moe() || cfg.moe_intermediate_size.is_none_or(|s| s == 0))
        {
            return Err(CandleError::Config(
                "qwen3moe GGUF requires positive expert_count, expert_used_count, and expert_feed_forward_length"
                    .into(),
            ));
        }
        cfg.validate()?;
        Ok(cfg)
    }
    fn parse_hf_rope_scaling(v: &serde_json::Value) -> CResult<Option<RopeScaling>> {
        let Some(rope) = v.get("rope_scaling") else {
            return Ok(None);
        };
        if rope.is_null() {
            return Ok(None);
        }
        let obj = rope.as_object().ok_or_else(|| {
            CandleError::Config("rope_scaling must be an object when provided".into())
        })?;
        let rope_type = obj
            .get("rope_type")
            .or_else(|| obj.get("type"))
            .and_then(|v| v.as_str())
            .unwrap_or("default");
        let get_f32 = |key: &str| -> CResult<f32> {
            obj.get(key)
                .and_then(|v| v.as_f64())
                .map(|x| x as f32)
                .ok_or_else(|| CandleError::Config(format!("rope_scaling lacks float '{key}'")))
        };
        let get_u64 = |key: &str| -> CResult<u64> {
            obj.get(key)
                .and_then(|v| v.as_u64())
                .ok_or_else(|| CandleError::Config(format!("rope_scaling lacks integer '{key}'")))
        };

        let scaling = match rope_type {
            "default" => None,
            "linear" => Some(RopeScaling::Linear {
                factor: get_f32("factor")?,
            }),
            "llama3" => Some(RopeScaling::Llama3 {
                factor: get_f32("factor")?,
                low_freq_factor: get_f32("low_freq_factor")?,
                high_freq_factor: get_f32("high_freq_factor")?,
                original_max_position_embeddings: usize::try_from(get_u64(
                    "original_max_position_embeddings",
                )?)
                .map_err(|_| {
                    CandleError::Config(
                        "rope_scaling.original_max_position_embeddings does not fit in usize"
                            .into(),
                    )
                })?,
            }),
            "yarn" => {
                let factor = get_f32("factor")?;
                let attention_factor = obj
                    .get("attention_factor")
                    .and_then(|v| v.as_f64())
                    .map(|x| x as f32)
                    .unwrap_or_else(|| {
                        if factor <= 1.0 {
                            1.0
                        } else {
                            0.1 * factor.ln() + 1.0
                        }
                    });
                Some(RopeScaling::Yarn {
                    factor,
                    original_max_position_embeddings: usize::try_from(get_u64(
                        "original_max_position_embeddings",
                    )?)
                    .map_err(|_| {
                        CandleError::Config(
                            "rope_scaling.original_max_position_embeddings does not fit in usize"
                                .into(),
                        )
                    })?,
                    beta_fast: obj
                        .get("beta_fast")
                        .and_then(|v| v.as_f64())
                        .map(|x| x as f32)
                        .unwrap_or(32.0),
                    beta_slow: obj
                        .get("beta_slow")
                        .and_then(|v| v.as_f64())
                        .map(|x| x as f32)
                        .unwrap_or(1.0),
                    attention_factor,
                })
            }
            other => {
                return Err(CandleError::Config(format!(
                    "unsupported rope_type '{other}' (supported: default, linear, llama3, yarn)"
                )))
            }
        };
        Ok(scaling)
    }

    fn parse_gguf_rope_scaling(
        content: &gguf_file::Content,
        arch: &str,
    ) -> CResult<Option<RopeScaling>> {
        let md = &content.metadata;
        let key = |suffix: &str| format!("{arch}.rope.scaling.{suffix}");
        let rope_type = md
            .get(&key("rope_type"))
            .or_else(|| md.get(&key("type")))
            .and_then(|v| v.to_string().ok())
            .map(|s| s.to_string());
        let Some(rope_type) = rope_type else {
            return Ok(None);
        };
        let get_f32 =
            |suffix: &str| -> Option<f32> { md.get(&key(suffix)).and_then(|v| v.to_f32().ok()) };
        let get_u32 =
            |suffix: &str| -> Option<u32> { md.get(&key(suffix)).and_then(|v| v.to_u32().ok()) };

        let scaling = match rope_type.as_str() {
            "default" => None,
            "linear" => Some(RopeScaling::Linear {
                factor: get_f32("factor").ok_or_else(|| {
                    CandleError::Config(format!("GGUF lacks {}", key("factor")))
                })?,
            }),
            "llama3" => Some(RopeScaling::Llama3 {
                factor: get_f32("factor").ok_or_else(|| {
                    CandleError::Config(format!("GGUF lacks {}", key("factor")))
                })?,
                low_freq_factor: get_f32("low_freq_factor").ok_or_else(|| {
                    CandleError::Config(format!("GGUF lacks {}", key("low_freq_factor")))
                })?,
                high_freq_factor: get_f32("high_freq_factor").ok_or_else(|| {
                    CandleError::Config(format!("GGUF lacks {}", key("high_freq_factor")))
                })?,
                original_max_position_embeddings: usize::try_from(
                    get_u32("original_max_position_embeddings")
                        .or_else(|| get_u32("original_context_length"))
                        .ok_or_else(|| {
                            CandleError::Config(format!(
                                "GGUF lacks {}",
                                key("original_max_position_embeddings")
                            ))
                        })?,
                )
                .map_err(|_| {
                    CandleError::Config(
                        "GGUF rope scaling context length does not fit in usize".into(),
                    )
                })?,
            }),
            "yarn" => {
                let factor = get_f32("factor").ok_or_else(|| {
                    CandleError::Config(format!("GGUF lacks {}", key("factor")))
                })?;
                let attention_factor = get_f32("attention_factor").unwrap_or_else(|| {
                    if factor <= 1.0 {
                        1.0
                    } else {
                        0.1 * factor.ln() + 1.0
                    }
                });
                Some(RopeScaling::Yarn {
                    factor,
                    original_max_position_embeddings: usize::try_from(
                        get_u32("original_max_position_embeddings")
                            .or_else(|| get_u32("original_context_length"))
                            .ok_or_else(|| {
                                CandleError::Config(format!(
                                    "GGUF lacks {}",
                                    key("original_max_position_embeddings")
                                ))
                            })?,
                    )
                    .map_err(|_| {
                        CandleError::Config(
                            "GGUF rope scaling context length does not fit in usize".into(),
                        )
                    })?,
                    beta_fast: get_f32("beta_fast").unwrap_or(32.0),
                    beta_slow: get_f32("beta_slow").unwrap_or(1.0),
                    attention_factor,
                })
            }
            other => {
                return Err(CandleError::Config(format!(
                    "unsupported rope_type '{other}' in GGUF metadata (supported: default, linear, llama3, yarn)"
                )))
            }
        };
        Ok(scaling)
    }

    fn base_inv_freq(&self) -> Vec<f32> {
        let half = self.head_dim / 2;
        (0..half)
            .map(|i| (self.rope_theta.powf(-2.0 * i as f64 / self.head_dim as f64)) as f32)
            .collect()
    }

    pub(super) fn scaled_inv_freq(&self) -> CResult<(Vec<f32>, f32)> {
        let inv = self.base_inv_freq();
        let Some(scaling) = &self.rope_scaling else {
            return Ok((inv, 1.0));
        };

        match scaling {
            RopeScaling::Linear { factor } => {
                let scaled = inv.into_iter().map(|x| x / *factor).collect();
                Ok((scaled, 1.0))
            }
            RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            } => {
                let old_ctx = *original_max_position_embeddings as f32;
                let low_wavelen = old_ctx / *low_freq_factor;
                let high_wavelen = old_ctx / *high_freq_factor;
                let scaled = inv
                    .into_iter()
                    .map(|base_inv| {
                        let wavelen = 2.0 * std::f32::consts::PI / base_inv;
                        let mut inv_llama = if wavelen > low_wavelen {
                            base_inv / *factor
                        } else {
                            base_inv
                        };
                        let is_medium = wavelen >= high_wavelen && wavelen <= low_wavelen;
                        if is_medium {
                            let smooth = (old_ctx / wavelen - *low_freq_factor)
                                / (*high_freq_factor - *low_freq_factor);
                            let smoothed =
                                (1.0 - smooth) * inv_llama / *factor + smooth * inv_llama;
                            inv_llama = smoothed;
                        }
                        inv_llama
                    })
                    .collect();
                Ok((scaled, 1.0))
            }
            RopeScaling::Yarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                attention_factor,
            } => {
                let dim = self.head_dim as f32;
                let base = self.rope_theta as f32;
                let old_ctx = *original_max_position_embeddings as f32;

                let find_correction_dim = |rotations: f32| -> f32 {
                    (dim * (old_ctx / (rotations * 2.0 * std::f32::consts::PI)).ln())
                        / (2.0 * base.ln())
                };
                let low = find_correction_dim(*beta_fast)
                    .floor()
                    .max(0.0)
                    .min(dim - 1.0) as usize;
                let high = find_correction_dim(*beta_slow)
                    .ceil()
                    .max(0.0)
                    .min(dim - 1.0) as usize;
                let denom = ((high as isize - low as isize).max(1)) as f32;

                let half = self.head_dim / 2;
                let scaled: Vec<f32> = inv
                    .into_iter()
                    .enumerate()
                    .map(|(idx, inv_extrapolation)| {
                        let inv_interpolation = inv_extrapolation / *factor;
                        let mut ramp = ((idx as f32 - low as f32) / denom).clamp(0.0, 1.0);
                        if low == high {
                            ramp = if idx < low { 0.0 } else { 1.0 };
                        }
                        let extrapolation_factor = 1.0 - ramp;
                        inv_interpolation * (1.0 - extrapolation_factor)
                            + inv_extrapolation * extrapolation_factor
                    })
                    .take(half)
                    .collect();
                Ok((scaled, *attention_factor))
            }
        }
    }
}
