//! Sliced Llama / Qwen2 transformer decoder graph: linear weights (`Dense` or
//! quantized `QMatMul`), RoPE table generation, GQA attention, and SwiGLU MLP.

use super::config::CandleConfig;
use super::weights::{Part, WeightSource};
use super::CResult;
use crate::lora::{LoraAdapterRegistry, LoraLinearDelta, LoraTarget};
use candle_core::quantized::QMatMul;
use candle_core::{Device, Module, Tensor};
use candle_nn::ops::{rms_norm, silu, softmax_last_dim};
use candle_nn::rotary_emb::{rope, rope_i};
use protocol::LayerRange;

#[derive(Clone)]
pub(super) struct Layer {
    attn_norm: Tensor,
    wq: LinearWeight,
    wk: LinearWeight,
    wv: LinearWeight,
    bq: Option<Tensor>,
    bk: Option<Tensor>,
    bv: Option<Tensor>,
    wo: LinearWeight,
    mlp_norm: Tensor,
    gate: LinearWeight,
    up: LinearWeight,
    down: LinearWeight,
}

pub(super) struct Head {
    pub(super) norm: Tensor,
    /// `[hidden, vocab]`
    pub(super) lm_head: LinearWeight,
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
    pub(super) fn forward(&self, x: &Tensor) -> CResult<Tensor> {
        match self {
            Self::Dense(w) => {
                if w.dtype() == x.dtype() {
                    Ok(x.broadcast_matmul(w)?)
                } else {
                    let x_cast = x.to_dtype(w.dtype())?;
                    Ok(x_cast.broadcast_matmul(w)?.to_dtype(x.dtype())?)
                }
            }
            Self::Quantized(w) => Ok(w.forward(x)?),
        }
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
        })
    }

    pub(super) fn load_with_gpu_cutoff(
        cfg: &CandleConfig,
        source: &dyn WeightSource,
        range: LayerRange,
        gpu_cutoff: u16,
        device: &Device,
        loaded: &mut Vec<String>,
        load_exit_head: bool,
    ) -> CResult<Self> {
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
            layers.push(Self::load_single_layer(cfg, source, i, device, loaded)?);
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

    /// One decoder layer. Returns `(x, k_all, v_all, k_nobias_new, v_nobias_new)`
    /// where RoPE is already applied to `q` and `k_nobias_new` before any KV quantization.
    pub(super) fn forward(
        &self,
        cfg: &CandleConfig,
        rope_t: &RopeTables,
        x: &Tensor,
        offset: usize,
        prev: Option<&(Tensor, Tensor)>,
        lora: Option<(&LoraAdapterRegistry, &str, u16)>,
    ) -> CResult<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
        let (b, t, _) = x.dims3()?;
        let eps = cfg.rms_eps as f32;
        let h = rms_norm(&x.contiguous()?, &self.attn_norm, eps)?;
        let delta =
            |target| lora.and_then(|(reg, id, layer_idx)| reg.peek_delta(id, layer_idx, target));

        let heads = |y: Tensor, n: usize| -> CResult<Tensor> {
            Ok(y.reshape((b, t, n, cfg.head_dim))?.transpose(1, 2)?)
        };
        let q = heads(
            linear_with_lora(&h, &self.wq, self.bq.as_ref(), delta(LoraTarget::Q))?,
            cfg.n_heads,
        )?;
        let k_nobias = heads(
            linear_with_lora(&h, &self.wk, None, delta(LoraTarget::K))?,
            cfg.n_kv_heads,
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

        let h = rms_norm(&x.contiguous()?, &self.mlp_norm, eps)?;
        let gated = silu(&linear_with_lora(
            &h,
            &self.gate,
            None,
            delta(LoraTarget::Gate),
        )?)?
        .mul(&linear_with_lora(
            &h,
            &self.up,
            None,
            delta(LoraTarget::Up),
        )?)?;
        let x = x.add(&linear_with_lora(
            &gated,
            &self.down,
            None,
            delta(LoraTarget::Down),
        )?)?;
        Ok((x, k_all, v_all, k_nobias, v_nobias))
    }
}
