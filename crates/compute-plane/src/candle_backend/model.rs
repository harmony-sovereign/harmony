//! Sliced Llama / Qwen2 transformer decoder graph: linear weights (`Dense` or
//! quantized `QMatMul`), RoPE table generation, GQA attention, and SwiGLU MLP.

use super::config::CandleConfig;
use super::moe_ext::MoeCandleExtension;
use super::weights::{ExpertProj, Part, RawQuantizedExpert, WeightSource};
use super::{engine_err, lock, CResult};
use crate::lora::{LoraAdapterRegistry, LoraLinearDelta, LoraTarget};
use crate::moe::oom_recovery::{execute_with_oom_recovery, recompute_evict_target};
use crate::moe::placement_policy::{ExpertPlacementPolicy, ExpertStepContext, StepExpertBranch};
use crate::moe::q4k_repack::RepackedWeightMatrix;
use crate::moe::vram_cache::{BoundedGpuExpertPool, CacheInsertOutcome, ExpertCacheStore};
use crate::moe::{
    CanonicalExpertTensor, ExpertBranchSplitter, ExpertContribution, ExpertExecBranch,
    ExpertOutputAccumulator, LayerExpertSplit, QuantWeightDType, RepackedExpertWeight,
    RooflineExpertSplitter, TensorLayout, DEFAULT_MAX_MERGE_SCRATCH_BYTES,
};
use crate::offload::{InferencePhase, OffloadTelemetry};
use candle_core::quantized::{GgmlDType, QMatMul};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::ops::{rms_norm, silu, softmax_last_dim};
use candle_nn::rotary_emb::{rope, rope_i};
use protocol::moe::MoeLayerGeometry;
use protocol::LayerRange;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

pub(super) const DEFAULT_EXPERT_CACHE_CAP: usize = 16;
static GPU_POOL_OVERSIZED_LOGGED_LAYERS: OnceLock<Mutex<HashSet<u16>>> = OnceLock::new();

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct RequestPhaseProfile {
    pub(super) attn_norm_ms: f64,
    pub(super) kv_attn_ms: f64,
    pub(super) moe_router_ms: f64,
    pub(super) moe_gpu_expert_ms: f64,
    pub(super) moe_cpu_expert_ms: f64,
    pub(super) moe_gpu_compute_exclusive_ms: f64,
    pub(super) moe_cpu_compute_exclusive_ms: f64,
    pub(super) gguf_load_ms: f64,
    pub(super) h2d_ms: f64,
    pub(super) d2h_ms: f64,
    pub(super) embed_head_ms: f64,
    pub(super) expert_cache_hits: u64,
    pub(super) expert_cache_misses: u64,
    pub(super) expert_cache_evictions: u64,
    pub(super) oom_recoveries: u64,
}

#[derive(Clone)]
pub(super) struct CachedExpertWeights {
    pub(super) linear_device: Option<Device>,
    pub(super) gate_linear: Option<LinearWeight>,
    pub(super) up_linear: Option<LinearWeight>,
    pub(super) down_linear: Option<LinearWeight>,
    pub(super) gate_raw: Option<Arc<RawQuantizedExpert>>,
    pub(super) up_raw: Option<Arc<RawQuantizedExpert>>,
    pub(super) down_raw: Option<Arc<RawQuantizedExpert>>,
    pub(super) gate_repacked: Option<Arc<RepackedExpertWeight>>,
    pub(super) up_repacked: Option<Arc<RepackedExpertWeight>>,
    pub(super) down_repacked: Option<Arc<RepackedExpertWeight>>,
    pub(super) gate_repacked_matrix: Option<Arc<RepackedWeightMatrix>>,
    pub(super) up_repacked_matrix: Option<Arc<RepackedWeightMatrix>>,
    pub(super) down_repacked_matrix: Option<Arc<RepackedWeightMatrix>>,
}

#[derive(Default)]
pub(super) struct ExpertLruCache {
    pub(super) entries: HashMap<u16, (u64, CachedExpertWeights)>,
    pub(super) clock: u64,
    pub(super) max_entries: usize,
    pub(super) hits: u64,
    pub(super) misses: u64,
    pub(super) evictions: u64,
}

/// Per-expert load request: GPU-pool residency budget and whether the raw quantized
/// projections must be materialized (CPU quantized-kernel path).
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ExpertLoadOptions {
    /// Bytes the expert occupies; `0` disables GPU-pool persistence.
    pub(super) expert_bytes: u64,
    /// Materialize raw quantized projections instead of prepared linear weights.
    pub(super) need_raw: bool,
}

impl ExpertLruCache {
    pub(super) fn with_capacity(max_entries: usize) -> Self {
        Self {
            entries: HashMap::new(),
            clock: 0,
            max_entries: max_entries.max(1),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    pub(super) fn touch_get(&mut self, expert_id: u16) -> Option<&CachedExpertWeights> {
        self.clock = self.clock.saturating_add(1);
        let tick = self.clock;
        if let Some((last_used, entry)) = self.entries.get_mut(&expert_id) {
            *last_used = tick;
            Some(entry)
        } else {
            None
        }
    }

    pub(super) fn upsert(&mut self, expert_id: u16, entry: CachedExpertWeights) {
        self.clock = self.clock.saturating_add(1);
        let tick = self.clock;
        if !self.entries.contains_key(&expert_id) && self.entries.len() >= self.max_entries {
            if let Some(&lru_key) = self
                .entries
                .iter()
                .min_by_key(|(_, (used, _))| *used)
                .map(|(k, _)| k)
            {
                self.entries.remove(&lru_key);
                self.evictions = self.evictions.saturating_add(1);
            }
        }
        self.entries.insert(expert_id, (tick, entry));
    }

    pub(super) fn get_mut(&mut self, expert_id: u16) -> Option<&mut CachedExpertWeights> {
        self.entries.get_mut(&expert_id).map(|(_, e)| e)
    }
}

#[derive(Clone)]
pub(super) struct MoeLayer {
    pub(super) layer_idx: u16,
    pub(super) router_t: Tensor,
    pub(super) router_bias: Option<Tensor>,
    /// Slice-shared, byte-bounded LRU cache for GPU-resident experts.
    pub(super) gpu_expert_pool: Arc<Mutex<BoundedGpuExpertPool<Arc<CachedExpertWeights>>>>,
    /// Host-RAM-budgeted LRU cache strictly for CPU-branch experts.
    pub(super) expert_cache: Arc<Mutex<ExpertLruCache>>,
}

#[derive(Clone)]
pub(super) enum Ffn {
    Dense {
        gate: LinearWeight,
        up: LinearWeight,
        down: LinearWeight,
    },
    Moe(MoeLayer),
}

pub(super) struct MoeForwardCtx<'a> {
    pub(super) source: &'a dyn WeightSource,
    pub(super) ext: &'a mut MoeCandleExtension,
    pub(super) splitter: &'a mut RooflineExpertSplitter,
    pub(super) placement_policy: Option<&'a mut Box<dyn ExpertPlacementPolicy>>,
    pub(super) geometry: MoeLayerGeometry,
    pub(super) layer_split: LayerExpertSplit,
    pub(super) offload_tel: &'a OffloadTelemetry,
    pub(super) phase: InferencePhase,
    pub(super) profile: &'a mut RequestPhaseProfile,
}

#[derive(Clone)]
pub(super) struct Layer {
    attn_norm: Tensor,
    wq: LinearWeight,
    wk: LinearWeight,
    wv: LinearWeight,
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    bq: Option<Tensor>,
    bk: Option<Tensor>,
    bv: Option<Tensor>,
    wo: LinearWeight,
    mlp_norm: Tensor,
    ffn: Ffn,
}

pub(super) struct Head {
    pub(super) norm: Tensor,
    /// `[hidden, vocab]`
    pub(super) lm_head: LinearWeight,
}

impl Head {
    /// Project terminal hidden states `[1, seq_len, hidden]` according to `mode`,
    /// narrowing prior to `rms_norm` and `lm_head` or skipping completely on `SkipPrefill`.
    pub(super) fn forward_with_mode(
        &self,
        x: &Tensor,
        rms_eps: f32,
        mode: protocol::LogitsMode,
        max_logit_rows: usize,
    ) -> CResult<Option<(Tensor, usize)>> {
        let t = x.dim(1)?;
        let rows = match mode {
            protocol::LogitsMode::SkipPrefill => return Ok(None),
            protocol::LogitsMode::LastTokenOnly => 1usize.min(t),
            protocol::LogitsMode::TailPositions(k) => {
                (k as usize).clamp(1, max_logit_rows.max(1)).min(t)
            }
            protocol::LogitsMode::FullChunkCapped => t.min(max_logit_rows.max(1)),
        };
        if rows == 0 {
            return Ok(None);
        }
        let tail = x.narrow(1, t - rows, rows)?.contiguous()?;
        let normed = rms_norm(&tail, &self.norm, rms_eps)?;
        let logits = self.lm_head.forward_with_context(&normed, "op=lm_head")?;
        Ok(Some((logits, rows)))
    }
}

pub(super) struct RopeTables {
    cos: Tensor,
    sin: Tensor,
}

pub(super) struct Slice {
    pub(super) embed: Option<Tensor>,
    pub(super) on_demand_embed: bool,
    pub(super) layers: Vec<Layer>,
    pub(super) head: Option<Head>,
    pub(super) exit_head: Option<Head>,
    pub(super) rope: RopeTables,
}

/// `[out, in]` weight to a contiguous `[in, out]` matrix, so a forward pass is
/// a plain `x @ w`.
fn prepare_weight(w: Tensor) -> CResult<LinearWeight> {
    Ok(LinearWeight::Dense(w.t()?.contiguous()?))
}

#[derive(Clone)]
pub(super) enum LinearWeight {
    Dense(Tensor),
    Quantized(QMatMul),
}

impl LinearWeight {
    pub(super) fn device(&self) -> Device {
        match self {
            Self::Dense(w) => w.device().clone(),
            Self::Quantized(QMatMul::QTensor(qt)) => qt.device(),
            Self::Quantized(QMatMul::Tensor(t) | QMatMul::TensorF16(t)) => t.device().clone(),
        }
    }

    pub(super) fn kind_label(&self) -> &'static str {
        match self {
            Self::Dense(_) => "dense",
            Self::Quantized(QMatMul::QTensor(_)) => "qtensor",
            Self::Quantized(QMatMul::Tensor(_)) => "qmatmul_tensor",
            Self::Quantized(QMatMul::TensorF16(_)) => "qmatmul_tensor_f16",
        }
    }

    pub(super) fn forward(&self, x: &Tensor) -> CResult<Tensor> {
        self.forward_with_context(x, "linear")
    }

    pub(super) fn forward_with_context(&self, x: &Tensor, context: &str) -> CResult<Tensor> {
        let w_dev = self.device();
        if !x.device().same_device(&w_dev) {
            return Err(engine_err(format!(
                "{context}: device mismatch between input ({:?}) and {} weight ({:?})",
                x.device(),
                self.kind_label(),
                w_dev
            )));
        }
        let res = match self {
            Self::Dense(w) => {
                if w.dtype() == x.dtype() {
                    x.broadcast_matmul(w)
                } else {
                    let x_cast = x.to_dtype(w.dtype())?;
                    x_cast.broadcast_matmul(w)?.to_dtype(x.dtype())
                }
            }
            Self::Quantized(w) => w.forward(x),
        };
        res.map_err(|err| {
            engine_err(format!(
                "{context} ({} input={:?}, weight={:?}): {err}",
                self.kind_label(),
                x.device(),
                w_dev
            ))
        })
    }
}

fn linear(x: &Tensor, w: &LinearWeight, bias: Option<&Tensor>) -> CResult<Tensor> {
    let y = w.forward(x)?;
    Ok(match bias {
        Some(b) => y.broadcast_add(b)?,
        None => y,
    })
}

fn linear_with_lora(
    x: &Tensor,
    w: &LinearWeight,
    bias: Option<&Tensor>,
    delta: Option<&LoraLinearDelta>,
) -> CResult<Tensor> {
    let base_out = linear(x, w, bias)?;
    match delta {
        Some(d) => {
            let base_norm = if d.dora_magnitude.is_some() {
                match w {
                    LinearWeight::Dense(wt) => {
                        let out_dim = wt.dim(1)?;
                        Some(wt.sqr()?.sum(0)?.sqrt()?.reshape((1, 1, out_dim))?)
                    }
                    LinearWeight::Quantized(_) => None,
                }
            } else {
                None
            };
            Ok(d.apply(x, base_norm.as_ref(), base_out)?)
        }
        None => Ok(base_out),
    }
}

fn repeat_kv(x: &Tensor, n_rep: usize) -> CResult<Tensor> {
    if n_rep == 1 {
        return Ok(x.clone());
    }
    let (b, h, t, d) = x.dims4()?;
    Ok(x.unsqueeze(2)?
        .expand((b, h, n_rep, t, d))?
        .reshape((b, h * n_rep, t, d))?)
}
pub(super) struct SliceLoadOptions {
    pub(super) range: LayerRange,
    pub(super) gpu_cutoff: u16,
    pub(super) load_exit_head: bool,
    pub(super) cpu_expert_cache_cap: usize,
    pub(super) gpu_expert_pool: Arc<Mutex<BoundedGpuExpertPool<Arc<CachedExpertWeights>>>>,
}

impl Slice {
    pub(super) fn has_embed(&self) -> bool {
        self.embed.is_some() || self.on_demand_embed
    }

    pub(super) fn embed_tokens(
        &self,
        ids: &[u32],
        source: &dyn WeightSource,
        device: &Device,
    ) -> CResult<Tensor> {
        if let Some(embed) = &self.embed {
            let ids_t = Tensor::from_vec(ids.to_vec(), ids.len(), device)?;
            return Ok(embed.index_select(&ids_t, 0)?.unsqueeze(0)?);
        }
        if self.on_demand_embed {
            let name = source.layout().embed();
            if let Some(rows) = source.load_embedding_rows(name, ids, device)? {
                return Ok(rows.unsqueeze(0)?);
            }
        }
        Err(super::engine_err("slice has no embedding weights"))
    }

    fn load_tensor(
        source: &dyn WeightSource,
        device: &Device,
        loaded: &mut Vec<String>,
        name: String,
    ) -> CResult<Tensor> {
        let t = source.load(&name, device)?;
        let t = if t.dtype() != candle_core::DType::F32 {
            t.to_dtype(candle_core::DType::F32)?
        } else {
            t
        };
        loaded.push(name);
        Ok(t)
    }

    fn load_linear_weight(
        source: &dyn WeightSource,
        device: &Device,
        loaded: &mut Vec<String>,
        name: String,
    ) -> CResult<LinearWeight> {
        if let Some(q) = source.load_qmatmul(&name, device)? {
            loaded.push(name);
            Ok(LinearWeight::Quantized(q))
        } else {
            let t = source.load(&name, device)?;
            loaded.push(name);
            prepare_weight(t)
        }
    }

    pub(super) fn try_load_exit_head(
        source: &dyn WeightSource,
        device: &Device,
        loaded: &mut Vec<String>,
        embed: Option<&Tensor>,
    ) -> CResult<Option<Head>> {
        let layout = source.layout();
        if !source.contains(layout.final_norm()) {
            return Ok(None);
        }
        let has_lm = source.contains(layout.lm_head());
        let has_tied = embed.is_some() || source.contains(layout.embed());
        if !has_lm && !has_tied {
            return Ok(None);
        }
        let norm = Self::load_tensor(source, device, loaded, layout.final_norm().to_string())?;
        let lm_head = if has_lm {
            Self::load_linear_weight(source, device, loaded, layout.lm_head().to_string())?
        } else {
            let tied = match embed {
                Some(e) => e.clone(),
                None => Self::load_tensor(source, device, loaded, layout.embed().to_string())?,
            };
            prepare_weight(tied)?
        };
        Ok(Some(Head { norm, lm_head }))
    }

    pub(super) fn load_single_layer(
        cfg: &CandleConfig,
        source: &dyn WeightSource,
        layer_idx: usize,
        device: &Device,
        loaded: &mut Vec<String>,
    ) -> CResult<Layer> {
        let fallback_pool = Arc::new(Mutex::new(BoundedGpuExpertPool::new(0)));
        Self::load_single_layer_with_cpu_cap(
            cfg,
            source,
            layer_idx,
            device,
            loaded,
            DEFAULT_EXPERT_CACHE_CAP,
            fallback_pool,
        )
    }

    pub(super) fn load_single_layer_with_cpu_cap(
        cfg: &CandleConfig,
        source: &dyn WeightSource,
        layer_idx: usize,
        device: &Device,
        loaded: &mut Vec<String>,
        cpu_expert_cache_cap: usize,
        gpu_expert_pool: Arc<Mutex<BoundedGpuExpertPool<Arc<CachedExpertWeights>>>>,
    ) -> CResult<Layer> {
        let layout = source.layout();
        let mut opt = |part: Part| -> CResult<Option<Tensor>> {
            let name = layout.layer(layer_idx, part);
            if cfg.attn_bias && source.contains(&name) {
                Ok(Some(Self::load_tensor(source, device, loaded, name)?))
            } else {
                Ok(None)
            }
        };
        let (bq, bk, bv) = (opt(Part::QBias)?, opt(Part::KBias)?, opt(Part::VBias)?);
        let q_norm_name = layout.layer(layer_idx, Part::QNorm);
        let q_norm = if source.contains(&q_norm_name) {
            Some(Self::load_tensor(source, device, loaded, q_norm_name)?)
        } else {
            None
        };
        let k_norm_name = layout.layer(layer_idx, Part::KNorm);
        let k_norm = if source.contains(&k_norm_name) {
            Some(Self::load_tensor(source, device, loaded, k_norm_name)?)
        } else {
            None
        };
        let ffn = if cfg.is_moe_layer(layer_idx) {
            let router = Self::load_tensor(
                source,
                device,
                loaded,
                layout.layer(layer_idx, Part::MoeGate),
            )?;
            let router_t = router.t()?.contiguous()?;
            let bias_name = layout.layer(layer_idx, Part::MoeGateBias);
            let router_bias = if source.contains(&bias_name) {
                Some(Self::load_tensor(source, device, loaded, bias_name)?)
            } else {
                None
            };
            let layer_idx_u16 = u16::try_from(layer_idx)
                .map_err(|_| engine_err("layer_idx overflows u16 in MoeLayer"))?;
            Ffn::Moe(MoeLayer {
                layer_idx: layer_idx_u16,
                router_t,
                router_bias,
                gpu_expert_pool,
                expert_cache: Arc::new(Mutex::new(ExpertLruCache::with_capacity(
                    cpu_expert_cache_cap.max(1),
                ))),
            })
        } else {
            Ffn::Dense {
                gate: Self::load_linear_weight(
                    source,
                    device,
                    loaded,
                    layout.layer(layer_idx, Part::Gate),
                )?,
                up: Self::load_linear_weight(
                    source,
                    device,
                    loaded,
                    layout.layer(layer_idx, Part::Up),
                )?,
                down: Self::load_linear_weight(
                    source,
                    device,
                    loaded,
                    layout.layer(layer_idx, Part::Down),
                )?,
            }
        };
        Ok(Layer {
            attn_norm: Self::load_tensor(
                source,
                device,
                loaded,
                layout.layer(layer_idx, Part::AttnNorm),
            )?,
            wq: Self::load_linear_weight(source, device, loaded, layout.layer(layer_idx, Part::Q))?,
            wk: Self::load_linear_weight(source, device, loaded, layout.layer(layer_idx, Part::K))?,
            wv: Self::load_linear_weight(source, device, loaded, layout.layer(layer_idx, Part::V))?,
            q_norm,
            k_norm,
            bq,
            bk,
            bv,
            wo: Self::load_linear_weight(source, device, loaded, layout.layer(layer_idx, Part::O))?,
            mlp_norm: Self::load_tensor(
                source,
                device,
                loaded,
                layout.layer(layer_idx, Part::MlpNorm),
            )?,
            ffn,
        })
    }

    pub(super) fn load_with_gpu_cutoff(
        cfg: &CandleConfig,
        source: &dyn WeightSource,
        device: &Device,
        loaded: &mut Vec<String>,
        opts: SliceLoadOptions,
    ) -> CResult<Self> {
        let SliceLoadOptions {
            range,
            gpu_cutoff,
            load_exit_head,
            cpu_expert_cache_cap,
            gpu_expert_pool,
        } = opts;
        let layout = source.layout();
        let is_first = range.start == 0;
        let is_last = range.end == cfg.n_layers;

        let (embed, on_demand_embed) = if is_first {
            let embed_name = layout.embed();
            if source
                .load_embedding_rows(embed_name, &[], device)?
                .is_some()
            {
                loaded.push(embed_name.to_string());
                (None, true)
            } else {
                (
                    Some(Self::load_tensor(
                        source,
                        device,
                        loaded,
                        embed_name.to_string(),
                    )?),
                    false,
                )
            }
        } else {
            (None, false)
        };
        let head = if is_last {
            let norm = Self::load_tensor(source, device, loaded, layout.final_norm().to_string())?;
            let lm_head = if source.contains(layout.lm_head()) {
                Self::load_linear_weight(source, device, loaded, layout.lm_head().to_string())?
            } else if let Some(q) = source.load_qmatmul(layout.embed(), device)? {
                loaded.push(layout.embed().to_string());
                LinearWeight::Quantized(q)
            } else {
                // Tied embeddings: the output projection is the embedding matrix.
                let tied = match &embed {
                    Some(e) => e.clone(),
                    None => Self::load_tensor(source, device, loaded, layout.embed().to_string())?,
                };
                prepare_weight(tied)?
            };
            Some(Head { norm, lm_head })
        } else {
            None
        };
        let exit_head = if !is_last && load_exit_head {
            Self::try_load_exit_head(source, device, loaded, embed.as_ref())?
        } else {
            None
        };

        let gpu_end = gpu_cutoff.clamp(range.start, range.end);
        let mut layers = Vec::with_capacity((gpu_end - range.start) as usize);
        for i in range.start as usize..gpu_end as usize {
            layers.push(Self::load_single_layer_with_cpu_cap(
                cfg,
                source,
                i,
                device,
                loaded,
                cpu_expert_cache_cap,
                Arc::clone(&gpu_expert_pool),
            )?);
        }
        Ok(Self {
            embed,
            on_demand_embed,
            layers,
            head,
            exit_head,
            rope: Self::rope_tables(cfg, device)?,
        })
    }

    pub(super) fn rope_tables(cfg: &CandleConfig, device: &Device) -> CResult<RopeTables> {
        let (inv_freq, attention_factor) = cfg.scaled_inv_freq()?;
        let half = inv_freq.len();
        let max_pos = cfg
            .max_positions
            .min(protocol::MAX_WIRE_SEQ_LEN as usize)
            .max(1);
        let cap = max_pos
            .checked_mul(half)
            .ok_or_else(|| super::engine_err("RoPE table size overflow"))?;
        let mut cos = Vec::with_capacity(cap);
        let mut sin = Vec::with_capacity(cap);
        for pos in 0..max_pos {
            for f in &inv_freq {
                let angle = pos as f32 * f;
                cos.push(angle.cos() * attention_factor);
                sin.push(angle.sin() * attention_factor);
            }
        }
        Ok(RopeTables {
            cos: Tensor::from_vec(cos, (max_pos, half), device)?,
            sin: Tensor::from_vec(sin, (max_pos, half), device)?,
        })
    }
}
fn apply_qk_norm(x: Tensor, norm_w: Option<&Tensor>, eps: f32) -> CResult<Tensor> {
    let Some(w) = norm_w else {
        return Ok(x);
    };
    let orig_dtype = x.dtype();
    let x_f32 = if orig_dtype != DType::F32 {
        x.to_dtype(DType::F32)?
    } else {
        x
    };
    let w_f32 = if w.dtype() != DType::F32 {
        w.to_dtype(DType::F32)?
    } else {
        w.clone()
    };
    let normed = rms_norm(&x_f32.contiguous()?, &w_f32, eps)?;
    if orig_dtype != DType::F32 {
        Ok(normed.to_dtype(orig_dtype)?)
    } else {
        Ok(normed)
    }
}

fn ggml_to_cpu_kernel_dtype(dt: GgmlDType) -> Option<QuantWeightDType> {
    match dt {
        GgmlDType::F32 => Some(QuantWeightDType::F32),
        GgmlDType::F16 => Some(QuantWeightDType::F16),
        GgmlDType::Q8_0 => Some(QuantWeightDType::Q8_0),
        GgmlDType::Q4_0 => Some(QuantWeightDType::Q4_0),
        _ => None,
    }
}

fn is_repackable_ggml_dtype(dt: GgmlDType) -> bool {
    matches!(dt, GgmlDType::Q4K | GgmlDType::Q8_0 | GgmlDType::Q4_0)
}

pub(super) fn try_repack_qtensor(
    raw: &RawQuantizedExpert,
    ext: &mut MoeCandleExtension,
) -> Option<Arc<RepackedWeightMatrix>> {
    if ext.dual_layout().mode == protocol::moe::CpuRepackMode::Off {
        return None;
    }
    match raw.ggml_dtype {
        GgmlDType::Q4K | GgmlDType::Q8_0 | GgmlDType::Q4_0 => {
            match RepackedWeightMatrix::from_raw_bytes(
                raw.ggml_dtype,
                &raw.bytes,
                raw.rows,
                raw.cols,
            ) {
                Ok(matrix) => {
                    ext.record_repack_active();
                    Some(Arc::new(matrix))
                }
                Err(err) => {
                    tracing::debug!(
                        dtype = ?raw.ggml_dtype,
                        rows = raw.rows,
                        cols = raw.cols,
                        error = %err,
                        "CPU expert repack skipped due to geometry/validation error"
                    );
                    None
                }
            }
        }
        GgmlDType::F32 | GgmlDType::F16 => None,
        other => {
            ext.record_repack_unsupported_dtype(other);
            None
        }
    }
}

/// Deterministic top-k selection with lowest-expert-index tie-breaking and optional renormalization.
pub(super) fn select_topk_routes(
    probs: &[f32],
    top_k: usize,
    norm_topk_prob: bool,
) -> Vec<(u16, f32)> {
    let mut indexed: Vec<(u16, f32)> = probs
        .iter()
        .enumerate()
        .map(|(idx, &p)| (idx as u16, if p.is_finite() && p >= 0.0 { p } else { 0.0 }))
        .collect();
    indexed.sort_by(|(a_id, a_w), (b_id, b_w)| b_w.total_cmp(a_w).then_with(|| a_id.cmp(b_id)));
    indexed.truncate(top_k);
    if norm_topk_prob && !indexed.is_empty() {
        let sum: f32 = indexed.iter().map(|&(_, w)| w).sum();
        if sum.is_finite() && sum > 0.0 {
            for (_, w) in &mut indexed {
                *w /= sum;
            }
        } else {
            let uniform = 1.0 / (indexed.len() as f32);
            for (_, w) in &mut indexed {
                *w = uniform;
            }
        }
    }
    indexed
}

impl MoeLayer {
    fn warn_gpu_pool_oversized_once(layer_idx: u16, expert_bytes: u64, capacity_bytes: u64) {
        let logged = GPU_POOL_OVERSIZED_LOGGED_LAYERS.get_or_init(|| Mutex::new(HashSet::new()));
        let mut guard = lock(logged);
        if guard.insert(layer_idx) {
            tracing::warn!(
                layer_idx,
                expert_bytes,
                capacity_bytes,
                "GPU expert pool skipped oversized expert insertion for this layer"
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn load_or_get_gpu_expert(
        &self,
        cfg: &CandleConfig,
        source: &dyn WeightSource,
        expert_id: u16,
        device: &Device,
        persist_in_pool: bool,
        expert_bytes: u64,
        profile: Option<&mut RequestPhaseProfile>,
    ) -> CResult<(Arc<CachedExpertWeights>, u64)> {
        {
            let mut gpu_pool = lock(&self.gpu_expert_pool);
            if let Some(entry) = gpu_pool.get_gpu(self.layer_idx, expert_id) {
                let device_matches = entry
                    .linear_device
                    .as_ref()
                    .is_some_and(|d| d.same_device(device));
                let has_linear = device_matches
                    && entry.gate_linear.is_some()
                    && entry.up_linear.is_some()
                    && entry.down_linear.is_some();
                if has_linear {
                    let cloned = Arc::clone(entry);
                    if let Some(p) = profile {
                        p.expert_cache_hits = p.expert_cache_hits.saturating_add(1);
                    }
                    return Ok((cloned, 0));
                }
            }
        }
        let load_t0 = std::time::Instant::now();
        let layer_idx = self.layer_idx as usize;
        let e = expert_id as usize;
        let num_experts = cfg.num_experts as usize;
        let layout = source.layout();
        let load_linear = |proj: ExpertProj, part: Part| -> CResult<LinearWeight> {
            let split_name = layout.layer(layer_idx, part);
            let stacked_name = layout
                .layer_stacked_expert(layer_idx, proj)
                .unwrap_or_default();
            if let Some(q) =
                source.load_expert_qmatmul(&stacked_name, &split_name, e, num_experts, device)?
            {
                return Ok(LinearWeight::Quantized(q));
            }
            let t = source.load(&split_name, device)?;
            prepare_weight(t)
        };
        let entry = Arc::new(CachedExpertWeights {
            linear_device: Some(device.clone()),
            gate_linear: Some(load_linear(ExpertProj::Gate, Part::ExpertGate(e))?),
            up_linear: Some(load_linear(ExpertProj::Up, Part::ExpertUp(e))?),
            down_linear: Some(load_linear(ExpertProj::Down, Part::ExpertDown(e))?),
            gate_raw: None,
            up_raw: None,
            down_raw: None,
            gate_repacked: None,
            up_repacked: None,
            down_repacked: None,
            gate_repacked_matrix: None,
            up_repacked_matrix: None,
            down_repacked_matrix: None,
        });
        let mut evicted_count = 0u64;
        let mut inserted_bytes = 0u64;
        if persist_in_pool {
            let mut gpu_pool = lock(&self.gpu_expert_pool);
            match gpu_pool.insert_gpu_within_budget(
                self.layer_idx,
                expert_id,
                Arc::clone(&entry),
                expert_bytes.max(1),
            ) {
                CacheInsertOutcome::Inserted {
                    evicted_count: ev, ..
                } => {
                    evicted_count = ev as u64;
                    inserted_bytes = expert_bytes.max(1);
                }
                CacheInsertOutcome::SkippedOversized {
                    expert_bytes,
                    capacity_bytes,
                } => {
                    Self::warn_gpu_pool_oversized_once(self.layer_idx, expert_bytes, capacity_bytes)
                }
                CacheInsertOutcome::UpdatedExisting | CacheInsertOutcome::SkippedOverflow => {}
            }
        }
        if let Some(p) = profile {
            p.expert_cache_misses = p.expert_cache_misses.saturating_add(1);
            p.expert_cache_evictions = p.expert_cache_evictions.saturating_add(evicted_count);
            p.gguf_load_ms += load_t0.elapsed().as_secs_f64() * 1000.0;
        }
        Ok((entry, inserted_bytes))
    }

    fn load_or_get_expert(
        &self,
        cfg: &CandleConfig,
        source: &dyn WeightSource,
        expert_id: u16,
        device: &Device,
        opts: ExpertLoadOptions,
        profile: Option<&mut RequestPhaseProfile>,
    ) -> CResult<CachedExpertWeights> {
        let ExpertLoadOptions {
            expert_bytes,
            need_raw,
        } = opts;
        if device.is_cuda() {
            let persist = expert_bytes > 0;
            let (arc_entry, _) = self.load_or_get_gpu_expert(
                cfg,
                source,
                expert_id,
                device,
                persist,
                expert_bytes,
                profile,
            )?;
            return Ok((*arc_entry).clone());
        }

        {
            let mut cache = lock(&self.expert_cache);
            if let Some(entry) = cache.touch_get(expert_id) {
                let device_matches = entry
                    .linear_device
                    .as_ref()
                    .is_some_and(|d| d.same_device(device));
                let has_linear = device_matches
                    && entry.gate_linear.is_some()
                    && entry.up_linear.is_some()
                    && entry.down_linear.is_some();
                let has_raw =
                    entry.gate_raw.is_some() && entry.up_raw.is_some() && entry.down_raw.is_some();
                if (!need_raw && has_linear) || (need_raw && (has_raw || has_linear)) {
                    let cloned = entry.clone();
                    cache.hits = cache.hits.saturating_add(1);
                    if let Some(p) = profile {
                        p.expert_cache_hits = p.expert_cache_hits.saturating_add(1);
                    }
                    return Ok(cloned);
                }
            }
            cache.misses = cache.misses.saturating_add(1);
        }

        let load_t0 = std::time::Instant::now();
        let layer_idx = self.layer_idx as usize;
        let e = expert_id as usize;
        let num_experts = cfg.num_experts as usize;
        let layout = source.layout();

        let load_linear = |proj: ExpertProj, part: Part| -> CResult<LinearWeight> {
            let split_name = layout.layer(layer_idx, part);
            let stacked_name = layout
                .layer_stacked_expert(layer_idx, proj)
                .unwrap_or_default();
            if let Some(q) =
                source.load_expert_qmatmul(&stacked_name, &split_name, e, num_experts, device)?
            {
                return Ok(LinearWeight::Quantized(q));
            }
            let t = source.load(&split_name, device)?;
            prepare_weight(t)
        };

        let load_raw = |proj: ExpertProj, part: Part| -> CResult<Option<Arc<RawQuantizedExpert>>> {
            let split_name = layout.layer(layer_idx, part);
            let stacked_name = layout
                .layer_stacked_expert(layer_idx, proj)
                .unwrap_or_default();
            Ok(source
                .load_expert_raw(&stacked_name, &split_name, e, num_experts)?
                .map(Arc::new))
        };

        let (mut gate_raw, mut up_raw, mut down_raw) = if need_raw {
            (
                load_raw(ExpertProj::Gate, Part::ExpertGate(e))?,
                load_raw(ExpertProj::Up, Part::ExpertUp(e))?,
                load_raw(ExpertProj::Down, Part::ExpertDown(e))?,
            )
        } else {
            (None, None, None)
        };

        let can_repack_raw = gate_raw
            .as_ref()
            .is_some_and(|r| is_repackable_ggml_dtype(r.ggml_dtype));
        let need_linear = !need_raw
            || gate_raw
                .as_ref()
                .and_then(|r| ggml_to_cpu_kernel_dtype(r.ggml_dtype))
                .is_none();

        if need_raw && need_linear && !can_repack_raw {
            // `Q5_K`/`Q6_K` experts fall back to `QMatMul`; drop raw byte copies
            // immediately instead of retaining duplicate buffers in private heap.
            gate_raw = None;
            up_raw = None;
            down_raw = None;
        }

        let (gate_linear, up_linear, down_linear) = if need_linear {
            (
                Some(load_linear(ExpertProj::Gate, Part::ExpertGate(e))?),
                Some(load_linear(ExpertProj::Up, Part::ExpertUp(e))?),
                Some(load_linear(ExpertProj::Down, Part::ExpertDown(e))?),
            )
        } else {
            (None, None, None)
        };

        let mut cache = lock(&self.expert_cache);
        let prev_evictions = cache.evictions;
        let mut entry = cache
            .touch_get(expert_id)
            .cloned()
            .unwrap_or(CachedExpertWeights {
                linear_device: None,
                gate_linear: None,
                up_linear: None,
                down_linear: None,
                gate_raw: None,
                up_raw: None,
                down_raw: None,
                gate_repacked: None,
                up_repacked: None,
                down_repacked: None,
                gate_repacked_matrix: None,
                up_repacked_matrix: None,
                down_repacked_matrix: None,
            });
        if gate_linear.is_some() {
            entry.linear_device = Some(device.clone());
            entry.gate_linear = gate_linear;
            entry.up_linear = up_linear;
            entry.down_linear = down_linear;
        }
        if gate_raw.is_some() {
            entry.gate_raw = gate_raw;
            entry.up_raw = up_raw;
            entry.down_raw = down_raw;
        }
        cache.upsert(expert_id, entry.clone());
        let delta_evictions = cache.evictions.saturating_sub(prev_evictions);
        if let Some(p) = profile {
            p.expert_cache_misses = p.expert_cache_misses.saturating_add(1);
            p.expert_cache_evictions = p.expert_cache_evictions.saturating_add(delta_evictions);
            p.gguf_load_ms += load_t0.elapsed().as_secs_f64() * 1000.0;
        }
        Ok(entry)
    }

    fn run_cpu_kernel_swiglu(
        &self,
        expert_id: u16,
        cached: &mut CachedExpertWeights,
        token_f32: &[f32],
        ext: &mut MoeCandleExtension,
        is_cuda_prefill_eligible: bool,
    ) -> CResult<Option<Vec<f32>>> {
        let (Some(g_raw), Some(u_raw), Some(d_raw)) =
            (&cached.gate_raw, &cached.up_raw, &cached.down_raw)
        else {
            return Ok(None);
        };

        if ext.dual_layout().mode != protocol::moe::CpuRepackMode::Off {
            if cached.gate_repacked_matrix.is_none() {
                cached.gate_repacked_matrix = try_repack_qtensor(g_raw, ext);
            }
            if cached.up_repacked_matrix.is_none() {
                cached.up_repacked_matrix = try_repack_qtensor(u_raw, ext);
            }
            if cached.down_repacked_matrix.is_none() {
                cached.down_repacked_matrix = try_repack_qtensor(d_raw, ext);
            }
            if let (Some(g_mat), Some(u_mat), Some(d_mat)) = (
                &cached.gate_repacked_matrix,
                &cached.up_repacked_matrix,
                &cached.down_repacked_matrix,
            ) {
                {
                    let mut cache = lock(&self.expert_cache);
                    if let Some(entry) = cache.get_mut(expert_id) {
                        entry.gate_repacked_matrix = Some(Arc::clone(g_mat));
                        entry.up_repacked_matrix = Some(Arc::clone(u_mat));
                        entry.down_repacked_matrix = Some(Arc::clone(d_mat));
                    }
                }
                let mut gate_out = vec![0.0f32; g_raw.rows];
                let mut up_out = vec![0.0f32; u_raw.rows];
                g_mat
                    .gemv_batch(token_f32, 1, &mut gate_out)
                    .map_err(|e| engine_err(e.to_string()))?;
                u_mat
                    .gemv_batch(token_f32, 1, &mut up_out)
                    .map_err(|e| engine_err(e.to_string()))?;
                for (g, &u) in gate_out.iter_mut().zip(up_out.iter()) {
                    let sig = 1.0f32 / (1.0f32 + (-*g).exp());
                    *g = (*g * sig) * u;
                }
                let mut down_out = vec![0.0f32; d_raw.rows];
                d_mat
                    .gemv_batch(&gate_out, 1, &mut down_out)
                    .map_err(|e| engine_err(e.to_string()))?;
                return Ok(Some(down_out));
            }
        }

        let (Some(g_dt), Some(u_dt), Some(d_dt)) = (
            ggml_to_cpu_kernel_dtype(g_raw.ggml_dtype),
            ggml_to_cpu_kernel_dtype(u_raw.ggml_dtype),
            ggml_to_cpu_kernel_dtype(d_raw.ggml_dtype),
        ) else {
            return Ok(None);
        };

        let simd = ext.cpu_kernel().simd_capability();
        let maybe_repack = |slot: &mut Option<Arc<RepackedExpertWeight>>,
                            raw: &RawQuantizedExpert,
                            dt: QuantWeightDType,
                            ext: &mut MoeCandleExtension|
         -> CResult<()> {
            if slot.is_none() {
                let canon = CanonicalExpertTensor {
                    bytes: &raw.bytes,
                    dtype: dt,
                    rows: raw.rows,
                    cols: raw.cols,
                    is_cuda_prefill_eligible,
                    is_moe: true,
                };
                if let Ok(Some(rep)) = ext
                    .dual_layout_mut()
                    .repack_into_separate_copy(&canon, simd)
                {
                    *slot = Some(Arc::new(rep));
                }
            }
            Ok(())
        };
        maybe_repack(&mut cached.gate_repacked, g_raw, g_dt, ext)?;
        maybe_repack(&mut cached.up_repacked, u_raw, u_dt, ext)?;
        maybe_repack(&mut cached.down_repacked, d_raw, d_dt, ext)?;
        {
            let mut cache = lock(&self.expert_cache);
            if let Some(entry) = cache.get_mut(expert_id) {
                entry.gate_repacked = cached.gate_repacked.clone();
                entry.up_repacked = cached.up_repacked.clone();
                entry.down_repacked = cached.down_repacked.clone();
            }
        }

        let mut gate_out = vec![0.0f32; g_raw.rows];
        let mut up_out = vec![0.0f32; u_raw.rows];
        let kernel = ext.cpu_kernel();
        if let Some(rep) = &cached.gate_repacked {
            kernel
                .gemv_repacked(rep, token_f32, &mut gate_out)
                .map_err(|e| engine_err(e.to_string()))?;
        } else {
            kernel
                .gemv_bytes(
                    &g_raw.bytes,
                    g_dt,
                    g_raw.rows,
                    g_raw.cols,
                    TensorLayout::CanonicalGguf,
                    token_f32,
                    &mut gate_out,
                )
                .map_err(|e| engine_err(e.to_string()))?;
        }
        if let Some(rep) = &cached.up_repacked {
            kernel
                .gemv_repacked(rep, token_f32, &mut up_out)
                .map_err(|e| engine_err(e.to_string()))?;
        } else {
            kernel
                .gemv_bytes(
                    &u_raw.bytes,
                    u_dt,
                    u_raw.rows,
                    u_raw.cols,
                    TensorLayout::CanonicalGguf,
                    token_f32,
                    &mut up_out,
                )
                .map_err(|e| engine_err(e.to_string()))?;
        }
        for (g, &u) in gate_out.iter_mut().zip(up_out.iter()) {
            let sig = 1.0f32 / (1.0f32 + (-*g).exp());
            *g = (*g * sig) * u;
        }
        let mut down_out = vec![0.0f32; d_raw.rows];
        if let Some(rep) = &cached.down_repacked {
            kernel
                .gemv_repacked(rep, &gate_out, &mut down_out)
                .map_err(|e| engine_err(e.to_string()))?;
        } else {
            kernel
                .gemv_bytes(
                    &d_raw.bytes,
                    d_dt,
                    d_raw.rows,
                    d_raw.cols,
                    TensorLayout::CanonicalGguf,
                    &gate_out,
                    &mut down_out,
                )
                .map_err(|e| engine_err(e.to_string()))?;
        }
        Ok(Some(down_out))
    }

    #[allow(dead_code)]
    pub(super) fn exec_expert_linear(
        &self,
        cfg: &CandleConfig,
        source: &dyn WeightSource,
        expert_id: u16,
        tok_tensor: &Tensor,
        device: &Device,
    ) -> CResult<Vec<f32>> {
        self.exec_expert_linear_profiled(cfg, source, expert_id, tok_tensor, device, None)
    }

    pub(super) fn exec_expert_linear_profiled(
        &self,
        cfg: &CandleConfig,
        source: &dyn WeightSource,
        expert_id: u16,
        tok_tensor: &Tensor,
        device: &Device,
        profile: Option<&mut RequestPhaseProfile>,
    ) -> CResult<Vec<f32>> {
        let cached = self.load_or_get_expert(
            cfg,
            source,
            expert_id,
            device,
            ExpertLoadOptions::default(),
            profile,
        )?;
        self.exec_expert_linear_with_cached(expert_id, &cached, tok_tensor, device)
    }

    pub(super) fn exec_expert_linear_with_cached(
        &self,
        expert_id: u16,
        cached: &CachedExpertWeights,
        tok_tensor: &Tensor,
        device: &Device,
    ) -> CResult<Vec<f32>> {
        let (g, u, d) =
            (
                cached.gate_linear.as_ref().ok_or_else(|| {
                    engine_err(format!("missing gate weight for expert {expert_id}"))
                })?,
                cached.up_linear.as_ref().ok_or_else(|| {
                    engine_err(format!("missing up weight for expert {expert_id}"))
                })?,
                cached.down_linear.as_ref().ok_or_else(|| {
                    engine_err(format!("missing down weight for expert {expert_id}"))
                })?,
            );
        let tok_aligned = if tok_tensor.device().same_device(device) {
            tok_tensor.clone()
        } else {
            tok_tensor.to_device(device)?
        };
        let gate_ctx = format!(
            "layer={} moe_expert={} op=gate_proj",
            self.layer_idx, expert_id
        );
        let up_ctx = format!(
            "layer={} moe_expert={} op=up_proj",
            self.layer_idx, expert_id
        );
        let down_ctx = format!(
            "layer={} moe_expert={} op=down_proj",
            self.layer_idx, expert_id
        );
        let gated = silu(&g.forward_with_context(&tok_aligned, &gate_ctx)?)?
            .mul(&u.forward_with_context(&tok_aligned, &up_ctx)?)?;
        Ok(d.forward_with_context(&gated, &down_ctx)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?)
    }

    fn forward(
        &self,
        cfg: &CandleConfig,
        h: &Tensor,
        ctx: &mut MoeForwardCtx<'_>,
    ) -> CResult<Tensor> {
        let router_t0 = std::time::Instant::now();
        let (b, t, hidden) = h.dims3()?;
        if b != 1 {
            return Err(engine_err("MoE forward currently requires batch == 1"));
        }
        let num_experts = cfg.num_experts as usize;
        let top_k = cfg.num_experts_per_tok as usize;

        let h_f32 = if h.dtype() != DType::F32 {
            h.to_dtype(DType::F32)?
        } else {
            h.clone()
        };
        let h_2d = h_f32.reshape((t, hidden))?;
        let mut logits = h_2d.matmul(&self.router_t)?;
        if let Some(bias) = &self.router_bias {
            let bias_f32 = if bias.dtype() != DType::F32 {
                bias.to_dtype(DType::F32)?
            } else {
                bias.clone()
            };
            logits = logits.broadcast_add(&bias_f32)?;
        }
        let mut probs_vec = logits.flatten_all()?.to_vec1::<f32>()?;
        for tok in 0..t {
            let row = &mut probs_vec[tok * num_experts..(tok + 1) * num_experts];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for v in row.iter_mut() {
                *v = (*v - max_v).exp();
                sum += *v;
            }
            if sum > 0.0 && sum.is_finite() {
                let inv = 1.0 / sum;
                for v in row.iter_mut() {
                    *v *= inv;
                }
            }
        }

        let mut token_routes: Vec<Vec<(u16, f32)>> = Vec::with_capacity(t);
        let mut raw_weight_sums: Vec<f32> = Vec::with_capacity(t);
        let mut active_expert_weights: HashMap<u16, f64> = HashMap::new();
        let mut active_experts_all: Vec<u16> = Vec::new();
        for tok in 0..t {
            let row = &probs_vec[tok * num_experts..(tok + 1) * num_experts];
            let selected = select_topk_routes(row, top_k, cfg.norm_topk_prob);
            let sum: f32 = selected.iter().map(|&(_, w)| w).sum();
            raw_weight_sums.push(sum);
            for &(eid, w) in &selected {
                *active_expert_weights.entry(eid).or_insert(0.0) += f64::from(w);
                active_experts_all.push(eid);
            }
            token_routes.push(selected);
        }

        let active_pairs: Vec<(u16, f64)> = active_expert_weights.into_iter().collect();
        ctx.ext
            .activation_map_mut()
            .record_step(self.layer_idx, &active_pairs)
            .map_err(|e| engine_err(e.to_string()))?;

        let decision = ctx
            .splitter
            .split_active_experts(
                &ctx.geometry,
                &ctx.layer_split,
                &active_experts_all,
                ctx.phase,
                None,
            )
            .map_err(|e| engine_err(e.to_string()))?;
        ctx.profile.moe_router_ms += router_t0.elapsed().as_secs_f64() * 1000.0;

        let placement_plan = if h.device().is_cuda() {
            ctx.placement_policy.as_mut().map(|policy| {
                let step_ctx = ExpertStepContext {
                    layer_idx: self.layer_idx,
                    num_experts: cfg.num_experts,
                    seq_len: t,
                    routed_experts: &active_experts_all,
                    single_expert_bytes: ctx.geometry.single_expert_bytes,
                    legacy_resident_cutoff: ctx.layer_split.gpu_resident_experts.end,
                };
                let pool = lock(&self.gpu_expert_pool);
                policy.decide_step(&step_ctx, &*pool)
            })
        } else {
            None
        };

        let mut acc =
            ExpertOutputAccumulator::new(&ctx.geometry, t, hidden, DEFAULT_MAX_MERGE_SCRATCH_BYTES)
                .map_err(|e| engine_err(e.to_string()))?;

        let any_cpu_branch = !h.device().is_cuda()
            || !decision.cpu_ram_experts.is_empty()
            || placement_plan
                .as_ref()
                .is_some_and(|p| !p.cpu_experts.is_empty());
        let (h_2d_cpu, h_flat_cpu) = if any_cpu_branch {
            let d2h_t0 = std::time::Instant::now();
            let cpu_t = h_2d.to_device(&Device::Cpu)?;
            let flat = cpu_t.flatten_all()?.to_vec1::<f32>()?;
            if h.device().is_cuda() {
                ctx.profile.d2h_ms += d2h_t0.elapsed().as_secs_f64() * 1000.0;
            }
            (Some(cpu_t), Some(flat))
        } else {
            (None, None)
        };
        let is_cuda_prefill_eligible = h.device().is_cuda() && t > 1;
        let single_expert_bytes = ctx.geometry.single_expert_bytes;
        let mut cpu_exec_count = 0usize;
        let mut cpu_exec_ms_sum = 0.0f64;
        let mut gpu_exec_count = 0usize;
        let mut gpu_exec_ms_sum = 0.0f64;
        let mut promoted_bytes = 0u64;
        let mut executed_cpu_experts = BTreeSet::new();
        let mut executed_gpu_experts = BTreeSet::new();

        for (tok, routes) in token_routes.iter().enumerate() {
            let tok_tensor_dev = h_2d.narrow(0, tok, 1)?;
            let tok_tensor_cpu = h_2d_cpu.as_ref().map(|c| c.narrow(0, tok, 1)).transpose()?;

            for (rank, &(expert_id, weight)) in routes.iter().enumerate() {
                let (branch, persist_in_gpu_pool) = if !h.device().is_cuda() {
                    (ExpertExecBranch::CpuRam, false)
                } else if let Some(ref plan) = placement_plan {
                    match plan.branch_of(expert_id) {
                        Some(StepExpertBranch::CpuRam) => (ExpertExecBranch::CpuRam, false),
                        Some(StepExpertBranch::GpuTransientScratch) => {
                            (ExpertExecBranch::GpuPciePrefetch, false)
                        }
                        Some(StepExpertBranch::GpuResident)
                        | Some(StepExpertBranch::GpuPromote) => {
                            (ExpertExecBranch::ResidentGpu, true)
                        }
                        None => (
                            decision
                                .branch_of(expert_id)
                                .unwrap_or(ExpertExecBranch::CpuRam),
                            t < 16,
                        ),
                    }
                } else {
                    let b = decision
                        .branch_of(expert_id)
                        .unwrap_or(ExpertExecBranch::CpuRam);
                    (b, b == ExpertExecBranch::ResidentGpu)
                };
                let exp_t0 = std::time::Instant::now();
                let gguf_before = ctx.profile.gguf_load_ms;
                let out_vec = if branch == ExpertExecBranch::CpuRam {
                    executed_cpu_experts.insert(expert_id);
                    let tok_slice = h_flat_cpu
                        .as_ref()
                        .map(|f| &f[tok * hidden..(tok + 1) * hidden])
                        .ok_or_else(|| engine_err("missing CPU hidden slice for CpuRam expert"))?;
                    let tok_cpu = tok_tensor_cpu
                        .as_ref()
                        .ok_or_else(|| engine_err("missing CPU tensor for CpuRam expert"))?;
                    let mut cached = self.load_or_get_expert(
                        cfg,
                        ctx.source,
                        expert_id,
                        &Device::Cpu,
                        ExpertLoadOptions {
                            expert_bytes: 0,
                            need_raw: true,
                        },
                        Some(ctx.profile),
                    )?;
                    let v = if let Some(v) = self.run_cpu_kernel_swiglu(
                        expert_id,
                        &mut cached,
                        tok_slice,
                        ctx.ext,
                        is_cuda_prefill_eligible,
                    )? {
                        v
                    } else {
                        self.exec_expert_linear_with_cached(
                            expert_id,
                            &cached,
                            tok_cpu,
                            &Device::Cpu,
                        )?
                    };
                    let exp_ms = exp_t0.elapsed().as_secs_f64() * 1000.0;
                    let nested_gguf_ms = (ctx.profile.gguf_load_ms - gguf_before).max(0.0);
                    ctx.profile.moe_cpu_expert_ms += exp_ms;
                    let excl_ms = (exp_ms - nested_gguf_ms).max(0.0);
                    ctx.profile.moe_cpu_compute_exclusive_ms += excl_ms;
                    cpu_exec_count += 1;
                    cpu_exec_ms_sum += excl_ms;
                    v
                } else {
                    executed_gpu_experts.insert(expert_id);
                    let evict_target = recompute_evict_target(single_expert_bytes);
                    let to_candle_err = |e: super::CandleError| match e {
                        super::CandleError::Tensor(te) => te,
                        other => candle_core::Error::Msg(other.to_string()),
                    };
                    let profile_cell = std::cell::Cell::new(*ctx.profile);
                    let (v, oom_report) = execute_with_oom_recovery(
                        &self.gpu_expert_pool,
                        evict_target,
                        self.layer_idx,
                        "moe_layer_forward",
                        || {
                            let mut p = profile_cell.get();
                            let cached_res = self
                                .load_or_get_gpu_expert(
                                    cfg,
                                    ctx.source,
                                    expert_id,
                                    h.device(),
                                    persist_in_gpu_pool,
                                    single_expert_bytes,
                                    Some(&mut p),
                                )
                                .map_err(to_candle_err);
                            profile_cell.set(p);
                            let (cached, inserted_bytes) = cached_res?;
                            promoted_bytes = promoted_bytes.saturating_add(inserted_bytes);
                            self.exec_expert_linear_with_cached(
                                expert_id,
                                &cached,
                                &tok_tensor_dev,
                                h.device(),
                            )
                            .map_err(to_candle_err)
                        },
                        || {
                            let tok_cpu = tok_tensor_dev.to_device(&Device::Cpu)?;
                            let mut p = profile_cell.get();
                            let cached_res = self
                                .load_or_get_expert(
                                    cfg,
                                    ctx.source,
                                    expert_id,
                                    &Device::Cpu,
                                    ExpertLoadOptions::default(),
                                    Some(&mut p),
                                )
                                .map_err(to_candle_err);
                            profile_cell.set(p);
                            let cached = cached_res?;
                            self.exec_expert_linear_with_cached(
                                expert_id,
                                &cached,
                                &tok_cpu,
                                &Device::Cpu,
                            )
                            .map_err(to_candle_err)
                        },
                    )?;
                    *ctx.profile = profile_cell.get();
                    ctx.profile.expert_cache_evictions = ctx
                        .profile
                        .expert_cache_evictions
                        .saturating_add(oom_report.evicted_experts as u64);
                    ctx.profile.oom_recoveries = ctx
                        .profile
                        .oom_recoveries
                        .saturating_add(oom_report.oom_recoveries);
                    let exp_ms = exp_t0.elapsed().as_secs_f64() * 1000.0;
                    let nested_gguf_ms = (ctx.profile.gguf_load_ms - gguf_before).max(0.0);
                    ctx.profile.moe_gpu_expert_ms += exp_ms;
                    let excl_ms = (exp_ms - nested_gguf_ms).max(0.0);
                    ctx.profile.moe_gpu_compute_exclusive_ms += excl_ms;
                    gpu_exec_count += 1;
                    gpu_exec_ms_sum += excl_ms;
                    v
                };

                acc.push(ExpertContribution {
                    token_idx: tok,
                    router_rank: rank as u16,
                    expert_id,
                    branch,
                    weight,
                    output: out_vec,
                })
                .map_err(|e| engine_err(e.to_string()))?;
            }
        }

        let mut merged = acc.finalize(t).map_err(|e| engine_err(e.to_string()))?;
        if !cfg.norm_topk_prob {
            for (tok, &raw_sum) in raw_weight_sums.iter().enumerate() {
                let start = tok * hidden;
                for v in &mut merged[start..start + hidden] {
                    *v *= raw_sum;
                }
            }
        }

        let mut telemetry_decision = decision.clone();
        telemetry_decision.cpu_ram_experts = executed_cpu_experts.into_iter().collect();
        telemetry_decision.resident_gpu_experts = executed_gpu_experts.into_iter().collect();
        telemetry_decision.gpu_pcie_prefetch_experts.clear();
        ctx.ext
            .record_split_step(&telemetry_decision, ctx.offload_tel, 0, promoted_bytes);
        if t == 1 {
            let cpu_obs = (cpu_exec_count > 0).then_some(cpu_exec_ms_sum / cpu_exec_count as f64);
            let gpu_obs = (gpu_exec_count > 0).then_some(gpu_exec_ms_sum / gpu_exec_count as f64);
            ctx.splitter.observe_step_latencies(cpu_obs, gpu_obs);
        }

        let h2d_t0 = std::time::Instant::now();
        let merged_t = Tensor::from_vec(merged, (1, t, hidden), h.device())?;
        if h.device().is_cuda() {
            ctx.profile.h2d_ms += h2d_t0.elapsed().as_secs_f64() * 1000.0;
        }
        if h.dtype() != DType::F32 {
            Ok(merged_t.to_dtype(h.dtype())?)
        } else {
            Ok(merged_t)
        }
    }
}

pub(super) struct ForwardStep<'a> {
    pub(super) cfg: &'a CandleConfig,
    pub(super) rope_t: &'a RopeTables,
    pub(super) x: &'a Tensor,
    pub(super) offset: usize,
    pub(super) prev: Option<&'a (Tensor, Tensor)>,
    pub(super) lora: Option<(&'a LoraAdapterRegistry, &'a str, u16)>,
}

impl Layer {
    /// Because RoPE is a linear orthogonal rotation per position (`R_m(a + b) = R_m(a) + R_m(b)`),
    /// we can rotate the Qwen2 key bias `b_k` separately and add it after `TurboQuant`
    /// decompression. Keeping the large attention-sink bias out of the quantized
    /// vector avoids squashing the smaller rotated projection signal.
    pub(super) fn rotated_k_bias(
        &self,
        cfg: &CandleConfig,
        rope_t: &RopeTables,
        start: usize,
        len: usize,
    ) -> CResult<Option<Tensor>> {
        let Some(bk) = &self.bk else {
            return Ok(None);
        };
        if len == 0 {
            return Ok(None);
        }
        let b_heads = bk
            .reshape((1, cfg.n_kv_heads, 1, cfg.head_dim))?
            .expand((1, cfg.n_kv_heads, len, cfg.head_dim))?
            .contiguous()?;
        let cos = rope_t.cos.narrow(0, start, len)?;
        let sin = rope_t.sin.narrow(0, start, len)?;
        Ok(Some(if cfg.rope_interleaved {
            rope_i(&b_heads, &cos, &sin)?
        } else {
            rope(&b_heads, &cos, &sin)?
        }))
    }

    /// Broadcast Qwen2's value bias `b_v` across `[1, n_kv_heads, len, head_dim]`,
    /// kept separate from `TurboQuant` compression for the same reason as `b_k`.
    pub(super) fn expanded_v_bias(
        &self,
        cfg: &CandleConfig,
        len: usize,
    ) -> CResult<Option<Tensor>> {
        let Some(bv) = &self.bv else {
            return Ok(None);
        };
        if len == 0 {
            return Ok(None);
        }
        Ok(Some(
            bv.reshape((1, cfg.n_kv_heads, 1, cfg.head_dim))?
                .expand((1, cfg.n_kv_heads, len, cfg.head_dim))?
                .contiguous()?,
        ))
    }

    /// Return aggregated `(hits, misses, evictions)` across `MoeLayer::expert_cache` (0 for dense).
    #[cfg(test)]
    pub(super) fn expert_cache_stats(&self) -> (u64, u64, u64) {
        if let Ffn::Moe(ref m) = self.ffn {
            let c = lock(&m.expert_cache);
            (c.hits, c.misses, c.evictions)
        } else {
            (0, 0, 0)
        }
    }

    /// One decoder layer. Returns `(x, k_all, v_all, k_nobias_new, v_nobias_new)`
    /// where RoPE is already applied to `q` and `k_nobias_new` before any KV quantization.
    pub(super) fn forward(
        &self,
        step: ForwardStep<'_>,
        moe_ctx: Option<&mut MoeForwardCtx<'_>>,
    ) -> CResult<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
        let ForwardStep {
            cfg,
            rope_t,
            x,
            offset,
            prev,
            lora,
        } = step;
        let (b, t, _) = x.dims3()?;
        let eps = cfg.rms_eps as f32;
        let attn_t0 = std::time::Instant::now();
        let h = rms_norm(&x.contiguous()?, &self.attn_norm, eps)?;
        let delta =
            |target| lora.and_then(|(reg, id, layer_idx)| reg.peek_delta(id, layer_idx, target));

        let heads = |y: Tensor, n: usize| -> CResult<Tensor> {
            Ok(y.reshape((b, t, n, cfg.head_dim))?.transpose(1, 2)?)
        };
        let q = apply_qk_norm(
            heads(
                linear_with_lora(&h, &self.wq, self.bq.as_ref(), delta(LoraTarget::Q))?,
                cfg.n_heads,
            )?,
            self.q_norm.as_ref(),
            eps,
        )?;
        let k_nobias = apply_qk_norm(
            heads(
                linear_with_lora(&h, &self.wk, None, delta(LoraTarget::K))?,
                cfg.n_kv_heads,
            )?,
            self.k_norm.as_ref(),
            eps,
        )?;
        let v_nobias = heads(
            linear_with_lora(&h, &self.wv, None, delta(LoraTarget::V))?,
            cfg.n_kv_heads,
        )?
        .contiguous()?;

        let cos = rope_t.cos.narrow(0, offset, t)?;
        let sin = rope_t.sin.narrow(0, offset, t)?;
        let rotate = |y: &Tensor| -> CResult<Tensor> {
            let y = y.contiguous()?;
            Ok(if cfg.rope_interleaved {
                rope_i(&y, &cos, &sin)?
            } else {
                rope(&y, &cos, &sin)?
            })
        };
        let q = rotate(&q)?;
        let k_nobias = rotate(&k_nobias)?;
        let k = match self.rotated_k_bias(cfg, rope_t, offset, t)? {
            Some(kb) => k_nobias.add(&kb)?,
            None => k_nobias.clone(),
        };
        let v = match self.expanded_v_bias(cfg, t)? {
            Some(vb) => v_nobias.add(&vb)?,
            None => v_nobias.clone(),
        };

        let (k_all, v_all) = match prev {
            Some((pk, pv)) => (Tensor::cat(&[pk, &k], 2)?, Tensor::cat(&[pv, &v], 2)?),
            None => (k, v),
        };
        let total = k_all.dim(2)?;
        let n_rep = cfg.n_heads / cfg.n_kv_heads;
        let kk = repeat_kv(&k_all, n_rep)?;
        let vv = repeat_kv(&v_all, n_rep)?;

        let scale = 1.0 / (cfg.head_dim as f64).sqrt();
        let mut scores = (q.contiguous()?.matmul(&kk.transpose(2, 3)?.contiguous()?)? * scale)?;
        if t > 1 {
            // Query i sits at absolute position offset + i and may see keys 0..=offset+i.
            let mut mask = vec![0f32; t * total];
            for i in 0..t {
                for j in offset + i + 1..total {
                    mask[i * total + j] = f32::NEG_INFINITY;
                }
            }
            let mask = Tensor::from_vec(mask, (t, total), x.device())?;
            scores = scores.broadcast_add(&mask)?;
        }
        let probs = softmax_last_dim(&scores)?;
        let ctx = probs.matmul(&vv.contiguous()?)?;
        let ctx = ctx
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t, cfg.n_heads * cfg.head_dim))?;
        let x = x.add(&linear_with_lora(
            &ctx,
            &self.wo,
            None,
            delta(LoraTarget::O),
        )?)?;
        let attn_ms = attn_t0.elapsed().as_secs_f64() * 1000.0;

        let mlp_norm_t0 = std::time::Instant::now();
        let h = rms_norm(&x.contiguous()?, &self.mlp_norm, eps)?;
        let mlp_norm_ms = mlp_norm_t0.elapsed().as_secs_f64() * 1000.0;
        let ffn_out = match &self.ffn {
            Ffn::Dense { gate, up, down } => {
                let gated = silu(&linear_with_lora(&h, gate, None, delta(LoraTarget::Gate))?)?
                    .mul(&linear_with_lora(&h, up, None, delta(LoraTarget::Up))?)?;
                linear_with_lora(&gated, down, None, delta(LoraTarget::Down))?
            }
            Ffn::Moe(moe) => {
                let ctx = moe_ctx.ok_or_else(|| {
                    engine_err(format!(
                        "MoE layer {} executed without MoeForwardCtx",
                        moe.layer_idx
                    ))
                })?;
                ctx.profile.kv_attn_ms += attn_ms;
                ctx.profile.attn_norm_ms += attn_ms;
                ctx.profile.moe_router_ms += mlp_norm_ms;
                moe.forward(cfg, &h, ctx)?
            }
        };
        let x = x.add(&ffn_out)?;
        Ok((x, k_all, v_all, k_nobias, v_nobias))
    }
}
