//! Per-session KV-cache state machine (`Inner`) supporting dense `f32` and
//! compressed [`TurboQuantBatch`] storage, rolling-hash [`PrefixKvCache`]
//! reuse, eviction/rollback, and snapshot migration.

use super::config::CandleConfig;
use super::model::Slice;
use super::weights::WeightSource;
use super::{
    engine_err, invalid_activation, select_device, CResult, CandleDevicePreference, MAX_LOGIT_ROWS,
    MAX_SESSIONS,
};
use crate::cache::PrefixKvCache;
use crate::early_exit::{EarlyExitGate, SoftmaxMarginEarlyExitGate};
use crate::lora::LoraAdapterRegistry;
use crate::turboquant::{
    append_batch, dequantize_contiguous, quantize_contiguous, truncate_batch, TurboQuantBatch,
    TurboQuantCodec,
};
use crate::wire_codec::{tensor_to_wire_payload, wire_payload_to_tensor};
use bytes::Bytes;
use candle_core::{Device, Tensor};
use candle_nn::ops::rms_norm;
use protocol::{
    AdapterDescriptor, DataType, EarlyExitDecision, KvMemoryStats, KvQuantMode, KvSessionSnapshot,
    LayerRange, TensorPayload, WireDType,
};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

/// Reserved session for the drafter's scratch cache.
pub(super) const DRAFT_SESSION: u64 = u64::MAX;

#[derive(Clone)]
enum SessionLayerKv {
    Dense(Tensor, Tensor),
    TurboQuant(Box<(TurboQuantBatch, TurboQuantBatch)>),
}

fn tensor_kv_to_tq(
    codec: &TurboQuantCodec,
    k: &Tensor,
    v: &Tensor,
    n_kv_heads: usize,
    head_dim: usize,
) -> CResult<(TurboQuantBatch, TurboQuantBatch)> {
    let (_, _, seq_len, _) = k.dims4()?;
    let rows = seq_len * n_kv_heads;
    let k_flat = k
        .transpose(1, 2)?
        .contiguous()?
        .reshape((rows, head_dim))?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let v_flat = v
        .transpose(1, 2)?
        .contiguous()?
        .reshape((rows, head_dim))?
        .flatten_all()?
        .to_vec1::<f32>()?;
    Ok((
        quantize_contiguous(codec, &k_flat, head_dim),
        quantize_contiguous(codec, &v_flat, head_dim),
    ))
}

fn tq_kv_to_tensors(
    codec: &TurboQuantCodec,
    k_tq: &TurboQuantBatch,
    v_tq: &TurboQuantBatch,
    n_kv_heads: usize,
    head_dim: usize,
    device: &Device,
) -> CResult<(Tensor, Tensor)> {
    let seq_len = k_tq.len() / n_kv_heads.max(1);
    let k_flat = dequantize_contiguous(codec, k_tq)?;
    let v_flat = dequantize_contiguous(codec, v_tq)?;
    let k_t = Tensor::from_vec(k_flat, (1, seq_len, n_kv_heads, head_dim), device)?
        .transpose(1, 2)?
        .contiguous()?;
    let v_t = Tensor::from_vec(v_flat, (1, seq_len, n_kv_heads, head_dim), device)?
        .transpose(1, 2)?
        .contiguous()?;
    Ok((k_t, v_t))
}

fn slice_tq_rows(batch: &TurboQuantBatch, start: usize, end: usize) -> TurboQuantBatch {
    let p_bytes = batch.polar_row_bytes as usize;
    let q_bytes = batch.qjl_row_bytes as usize;
    let count = end.saturating_sub(start);
    TurboQuantBatch {
        count: count as u32,
        orig_dim: batch.orig_dim,
        precision: batch.precision,
        norms_f16: batch.norms_f16[start..end].to_vec(),
        qjl_scales_u8: batch.qjl_scales_u8[start..end].to_vec(),
        polar_data: batch.polar_data.slice(start * p_bytes..end * p_bytes),
        qjl_data: batch.qjl_data.slice(start * q_bytes..end * q_bytes),
        polar_row_bytes: batch.polar_row_bytes,
        qjl_row_bytes: batch.qjl_row_bytes,
    }
}

pub(super) struct SessionCache {
    /// Tokens whose K/V are cached (identical for every layer).
    pub(super) len: usize,
    layers: Vec<Option<SessionLayerKv>>,
    last_touched: Instant,
}

pub(super) struct Inner {
    pub(super) cfg: CandleConfig,
    device: Device,
    device_preference: CandleDevicePreference,
    pub(super) kv_quant_mode: KvQuantMode,
    pub(super) ram_constrained_auto: bool,
    tq_codec: TurboQuantCodec,
    source: Arc<dyn WeightSource>,
    slice: Option<Slice>,
    range: Option<LayerRange>,
    pub(super) sessions: HashMap<u64, SessionCache>,
    prefix_cache: PrefixKvCache,
    pub(super) vocab_fingerprint: u64,
    pub(super) prefix_hits: u64,
    pub(super) loaded: Vec<String>,
    pub(super) lora_registry: LoraAdapterRegistry,
    pub(super) early_exit_enabled: bool,
    exit_head_probed: bool,
    pub(super) wire_dtype: WireDType,
    pub(super) max_context_len: usize,
    pub(super) max_kv_cache_bytes: u64,
}
impl Inner {
    pub(super) fn new(
        cfg: CandleConfig,
        source: Arc<dyn WeightSource>,
        device_preference: CandleDevicePreference,
    ) -> Self {
        let device = Device::Cpu;
        let max_context_len = cfg
            .max_positions
            .min(protocol::MAX_WIRE_SEQ_LEN as usize)
            .max(1);
        Self {
            cfg,
            device,
            device_preference,
            kv_quant_mode: KvQuantMode::Auto,
            ram_constrained_auto: false,
            tq_codec: TurboQuantCodec::default(),
            source,
            slice: None,
            range: None,
            sessions: HashMap::new(),
            prefix_cache: PrefixKvCache::new(16, 64 * 1024 * 1024),
            vocab_fingerprint: 0,
            prefix_hits: 0,
            loaded: Vec::new(),
            lora_registry: LoraAdapterRegistry::new(512 * 1024 * 1024),
            early_exit_enabled: false,
            exit_head_probed: false,
            wire_dtype: WireDType::F32,
            max_context_len,
            max_kv_cache_bytes: crate::cache::DEFAULT_MAX_KV_CACHE_BYTES,
        }
    }

    fn session_layers_bytes(
        layers: &[Option<SessionLayerKv>],
        seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> u64 {
        let dense_per_layer = (seq_len
            .saturating_mul(n_kv_heads)
            .saturating_mul(head_dim)
            .saturating_mul(2)
            .saturating_mul(4)) as u64;
        let mut total = 0u64;
        for layer in layers.iter().flatten() {
            match layer {
                SessionLayerKv::Dense(_, _) => {
                    total = total.saturating_add(dense_per_layer);
                }
                SessionLayerKv::TurboQuant(kv) => {
                    total = total.saturating_add((kv.0.wire_bytes() + kv.1.wire_bytes()) as u64);
                }
            }
        }
        total
    }

    pub(super) fn resident_kv_bytes(&self) -> u64 {
        self.sessions
            .values()
            .map(|c| {
                Self::session_layers_bytes(&c.layers, c.len, self.cfg.n_kv_heads, self.cfg.head_dim)
            })
            .fold(0u64, u64::saturating_add)
    }

    fn evict_lru_sessions_for_budget(
        &mut self,
        protected: u64,
        incoming_bytes: u64,
    ) -> CResult<()> {
        let n_kv_heads = self.cfg.n_kv_heads;
        let head_dim = self.cfg.head_dim;
        let mut other_bytes: u64 = self
            .sessions
            .iter()
            .filter(|(&id, _)| id != protected)
            .map(|(_, c)| Self::session_layers_bytes(&c.layers, c.len, n_kv_heads, head_dim))
            .fold(0u64, u64::saturating_add);

        while (!self.sessions.contains_key(&protected) && self.sessions.len() >= MAX_SESSIONS)
            || other_bytes.saturating_add(incoming_bytes) > self.max_kv_cache_bytes
        {
            let Some(victim) = self
                .sessions
                .iter()
                .filter(|(&id, _)| id != protected)
                .min_by_key(|(&id, c)| (c.last_touched, id))
                .map(|(&id, _)| id)
            else {
                break;
            };
            if let Some(removed) = self.sessions.remove(&victim) {
                let b =
                    Self::session_layers_bytes(&removed.layers, removed.len, n_kv_heads, head_dim);
                other_bytes = other_bytes.saturating_sub(b);
            }
        }

        if other_bytes.saturating_add(incoming_bytes) > self.max_kv_cache_bytes {
            return Err(invalid_activation(format!(
                "session KV cache ({incoming_bytes} bytes) exceeds max_kv_cache_bytes ({})",
                self.max_kv_cache_bytes
            )));
        }
        Ok(())
    }

    pub(super) fn register_lora_adapter(
        &mut self,
        descriptor: AdapterDescriptor,
        bytes: &[u8],
    ) -> CResult<()> {
        let range = self
            .range
            .ok_or_else(|| engine_err("no layer slice loaded before registering LoRA adapter"))?;
        self.lora_registry
            .register_safetensors_bytes(descriptor, bytes, range, &self.device)
    }

    pub(super) fn prefix_kv_bloom(&self) -> (Vec<u64>, u16) {
        self.prefix_cache.prefix_kv_bloom()
    }

    fn use_turboquant_kv(&self) -> bool {
        match self.kv_quant_mode {
            KvQuantMode::TurboQuant => true,
            KvQuantMode::Fp16 => false,
            KvQuantMode::Auto => matches!(self.device, Device::Cpu) && self.ram_constrained_auto,
        }
    }

    pub(super) fn load_slice(&mut self, start: u16, end: u16) -> CResult<()> {
        let range = LayerRange::new(start, end).map_err(|e| engine_err(e.to_string()))?;
        if end > self.cfg.n_layers {
            return Err(engine_err(format!(
                "layers {start}..{end} exceed the model's {} layers",
                self.cfg.n_layers
            )));
        }
        let mut loaded = Vec::new();
        let profile = self.source.memory_profile(&self.cfg);
        let estimated_slice_mb = profile.estimated_slice_mb(
            start,
            end,
            self.cfg.n_layers,
            self.max_context_len.min(2048),
        );
        self.device = select_device(self.device_preference, estimated_slice_mb);
        let slice = Slice::load(
            &self.cfg,
            self.source.as_ref(),
            range,
            &self.device,
            &mut loaded,
            self.early_exit_enabled,
        )?;
        self.exit_head_probed = slice.head.is_some() || self.early_exit_enabled;
        self.slice = Some(slice);
        self.range = Some(range);
        self.loaded = loaded;
        // The old slice's caches mean nothing for the new layers.
        self.sessions.clear();
        self.prefix_cache = PrefixKvCache::new(16, 64 * 1024 * 1024);
        Ok(())
    }

    /// Narrow an already-loaded contiguous slice in-place without reloading weights or
    /// discarding active session KV state for retained layers.
    pub(super) fn narrow_slice(&mut self, start: u16, end: u16) -> CResult<()> {
        let new_range = LayerRange::new(start, end).map_err(|e| engine_err(e.to_string()))?;
        if end > self.cfg.n_layers {
            return Err(engine_err(format!(
                "layers {start}..{end} exceed the model's {} layers",
                self.cfg.n_layers
            )));
        }
        let Some(old_range) = self.range else {
            return self.load_slice(start, end);
        };
        if new_range == old_range {
            return Ok(());
        }
        if new_range.start < old_range.start || new_range.end > old_range.end {
            return self.load_slice(start, end);
        }
        let Some(slice) = self.slice.as_mut() else {
            return self.load_slice(start, end);
        };

        let rel_start = (new_range.start - old_range.start) as usize;
        let rel_end = (new_range.end - old_range.start) as usize;
        slice.layers.drain(rel_end..);
        slice.layers.drain(..rel_start);

        if new_range.start > 0 {
            slice.embed = None;
            slice.on_demand_embed = false;
        }
        if new_range.end < self.cfg.n_layers {
            if let Some(old_head) = slice.head.take() {
                if self.early_exit_enabled && slice.exit_head.is_none() {
                    slice.exit_head = Some(old_head);
                }
            }
        }
        for cache in self.sessions.values_mut() {
            if cache.layers.len() >= rel_end {
                cache.layers.drain(rel_end..);
                cache.layers.drain(..rel_start);
            }
        }
        if new_range.start > 0 || new_range.end < self.cfg.n_layers {
            self.prefix_cache = PrefixKvCache::new(16, 64 * 1024 * 1024);
        }
        self.loaded.retain(|name| {
            if name == "model.embed_tokens.weight" || name == "token_embd.weight" {
                return new_range.start == 0;
            }
            if name == "model.norm.weight"
                || name == "output_norm.weight"
                || name == "lm_head.weight"
                || name == "output.weight"
            {
                return new_range.end == self.cfg.n_layers || slice.exit_head.is_some();
            }
            if let Some(layer_idx) = name
                .strip_prefix("model.layers.")
                .or_else(|| name.strip_prefix("blk."))
                .and_then(|rest| rest.split('.').next())
                .and_then(|s| s.parse::<u16>().ok())
            {
                return layer_idx >= new_range.start && layer_idx < new_range.end;
            }
            true
        });
        self.range = Some(new_range);
        Ok(())
    }

    /// Run the loaded slice over `payload` for `session`.
    pub(super) fn forward(
        &mut self,
        session: u64,
        payload: &TensorPayload,
    ) -> CResult<TensorPayload> {
        self.forward_with_adapter(session, payload, None)
    }

    /// Run the loaded slice over `payload` for `session` with an optional loaded LoRA/DoRA adapter.
    pub(super) fn forward_with_adapter(
        &mut self,
        session: u64,
        payload: &TensorPayload,
        adapter_id: Option<&str>,
    ) -> CResult<TensorPayload> {
        self.forward_with_wire(session, payload, adapter_id, self.wire_dtype)
    }

    /// Run the loaded slice over `payload` for `session` with an optional adapter and target wire dtype.
    pub(super) fn forward_with_wire(
        &mut self,
        session: u64,
        payload: &TensorPayload,
        adapter_id: Option<&str>,
        target_wire_dtype: WireDType,
    ) -> CResult<TensorPayload> {
        if let Some(aid) = adapter_id {
            if !self.lora_registry.has_adapter(aid) {
                return Err(engine_err(format!("LoRA adapter '{aid}' is not loaded")));
            }
            self.lora_registry.touch(aid);
        }
        let slice_start = self.range.map_or(0, |r| r.start);
        let use_tq = self.use_turboquant_kv();
        let tq_codec = self.tq_codec;
        let num_layers = self
            .slice
            .as_ref()
            .ok_or_else(|| engine_err("no layer slice loaded"))?
            .layers
            .len();
        let mut offset = payload.sequence_offset as usize;
        if payload.shape.first() != Some(&1) || payload.shape.len() < 2 {
            return Err(invalid_activation(format!(
                "unsupported payload shape {:?}: batch must be 1",
                payload.shape
            )));
        }
        let mut t = payload.shape[1] as usize;
        if t == 0 {
            return Err(engine_err("empty sequence"));
        }
        let max_ctx = self.cfg.max_positions.min(self.max_context_len);
        let end_pos = offset.checked_add(t).ok_or_else(|| {
            invalid_activation(format!("sequence_offset {offset} + seq_len {t} overflows"))
        })?;
        if end_pos > max_ctx {
            return Err(invalid_activation(format!(
                "positions {offset}..{end_pos} exceed the context window of {max_ctx}"
            )));
        }
        let cached = self.sessions.get(&session).map_or(0, |c| c.len);
        if let Some(existing) = self.sessions.get_mut(&session) {
            existing.last_touched = Instant::now();
        }
        if cached != offset {
            return Err(engine_err(format!(
                "session cache holds {cached} tokens but the request starts at {offset}"
            )));
        }
        let est_bytes_per_elem = if use_tq { 1usize } else { 4usize };
        let est_session_bytes = (end_pos
            .saturating_mul(self.cfg.n_kv_heads)
            .saturating_mul(self.cfg.head_dim)
            .saturating_mul(2)
            .saturating_mul(est_bytes_per_elem)
            .saturating_mul(num_layers)) as u64;
        self.evict_lru_sessions_for_budget(session, est_session_bytes)?;
        let cfg = &self.cfg;
        let slice = self
            .slice
            .as_ref()
            .ok_or_else(|| engine_err("no layer slice loaded"))?;

        let can_use_local_prefix_cache = offset == 0
            && slice.has_embed()
            && slice.head.is_some()
            && session != DRAFT_SESSION
            && adapter_id.is_none();
        let mut raw_token_ids: Option<Vec<u32>> = None;

        let mut x = match (slice.has_embed(), &payload.dtype) {
            (true, DataType::TokenIds) => {
                let mut ids = payload
                    .to_token_ids()
                    .map_err(|e| engine_err(e.to_string()))?;
                if ids.len() != t {
                    return Err(engine_err("token payload length disagrees with its shape"));
                }
                if ids.iter().any(|&id| id as usize >= cfg.vocab_size) {
                    return Err(engine_err(format!(
                        "token id outside the model vocabulary of {}",
                        cfg.vocab_size
                    )));
                }
                if can_use_local_prefix_cache {
                    let hit = self.prefix_cache.match_prefix(self.vocab_fingerprint, &ids);
                    if hit.matched_tokens > 0 {
                        let num_layers = slice.layers.len();
                        let empty_tq = || TurboQuantBatch {
                            count: 0,
                            orig_dim: cfg.head_dim as u16,
                            precision: tq_codec.precision,
                            norms_f16: Vec::new(),
                            qjl_scales_u8: Vec::new(),
                            polar_data: Bytes::new(),
                            qjl_data: Bytes::new(),
                            polar_row_bytes: tq_codec.row_byte_sizes(cfg.head_dim).0 as u16,
                            qjl_row_bytes: tq_codec.row_byte_sizes(cfg.head_dim).1 as u16,
                        };
                        let mut merged_tq: Vec<(TurboQuantBatch, TurboQuantBatch)> =
                            (0..num_layers).map(|_| (empty_tq(), empty_tq())).collect();
                        for block_layers in &hit.blocks {
                            for (l_idx, (bk, bv)) in block_layers.iter().enumerate() {
                                if let Some((mk, mv)) = merged_tq.get_mut(l_idx) {
                                    append_batch(mk, bk);
                                    append_batch(mv, bv);
                                }
                            }
                        }
                        let mut restored = Vec::with_capacity(num_layers);
                        for (l_idx, (mk, mv)) in merged_tq.into_iter().enumerate() {
                            if use_tq {
                                restored.push(Some(SessionLayerKv::TurboQuant(Box::new((mk, mv)))));
                            } else {
                                let (mut kt, mut vt) = tq_kv_to_tensors(
                                    &tq_codec,
                                    &mk,
                                    &mv,
                                    cfg.n_kv_heads,
                                    cfg.head_dim,
                                    &self.device,
                                )?;
                                if let Some(layer) = slice.layers.get(l_idx) {
                                    if let Some(kb) = layer.rotated_k_bias(
                                        cfg,
                                        &slice.rope,
                                        0,
                                        hit.matched_tokens,
                                    )? {
                                        kt = kt.add(&kb)?;
                                    }
                                    if let Some(vb) =
                                        layer.expanded_v_bias(cfg, hit.matched_tokens)?
                                    {
                                        vt = vt.add(&vb)?;
                                    }
                                }
                                restored.push(Some(SessionLayerKv::Dense(kt, vt)));
                            }
                        }
                        self.sessions.insert(
                            session,
                            SessionCache {
                                len: hit.matched_tokens,
                                layers: restored,
                                last_touched: Instant::now(),
                            },
                        );
                        self.prefix_hits += 1;
                        offset = hit.matched_tokens;
                        ids = ids[hit.matched_tokens..].to_vec();
                        t = ids.len();
                    } else {
                        raw_token_ids = Some(ids.clone());
                    }
                }
                slice.embed_tokens(&ids, self.source.as_ref(), &self.device)?
            }
            (false, DataType::Fp32 | DataType::Fp16 | DataType::Bf16 | DataType::Int8PerToken) => {
                wire_payload_to_tensor(payload, &self.device, cfg.hidden_size)?
            }
            (true, other) => {
                return Err(engine_err(format!(
                    "the first stage takes TokenIds, not {other:?}"
                )))
            }
            (false, other) => {
                return Err(engine_err(format!(
                    "this stage takes Fp32/Fp16/Bf16/Int8PerToken hidden states, not {other:?}"
                )))
            }
        };

        let previous = self.sessions.get(&session);
        let mut new_layers = Vec::with_capacity(slice.layers.len());
        let mut full_tq_for_prefix: Vec<(TurboQuantBatch, TurboQuantBatch)> = Vec::new();
        let store_prefix = raw_token_ids
            .as_ref()
            .is_some_and(|toks| toks.len() >= self.prefix_cache.block_tokens());

        for (i, layer) in slice.layers.iter().enumerate() {
            let existing = previous
                .and_then(|c| c.layers.get(i))
                .and_then(Option::as_ref);
            let prev_dense = match existing {
                Some(SessionLayerKv::Dense(pk, pv)) => Some((pk.clone(), pv.clone())),
                Some(SessionLayerKv::TurboQuant(kv)) => {
                    let (mut pk, mut pv) = tq_kv_to_tensors(
                        &tq_codec,
                        &kv.0,
                        &kv.1,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                        &self.device,
                    )?;
                    if let Some(kb) = layer.rotated_k_bias(cfg, &slice.rope, 0, offset)? {
                        pk = pk.add(&kb)?;
                    }
                    if let Some(vb) = layer.expanded_v_bias(cfg, offset)? {
                        pv = pv.add(&vb)?;
                    }
                    Some((pk, pv))
                }
                None => None,
            };
            let lora_ctx = adapter_id.map(|aid| (&self.lora_registry, aid, slice_start + i as u16));
            let (y, k_all, v_all, k_nobias_new, v_nobias_new) =
                layer.forward(cfg, &slice.rope, &x, offset, prev_dense.as_ref(), lora_ctx)?;
            x = y;

            if use_tq {
                let (k_delta_tq, v_delta_tq) = tensor_kv_to_tq(
                    &tq_codec,
                    &k_nobias_new,
                    &v_nobias_new,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                )?;
                let (mut k_merged, mut v_merged) = match existing {
                    Some(SessionLayerKv::TurboQuant(kv)) => kv.as_ref().clone(),
                    _ => (k_delta_tq.clone(), v_delta_tq.clone()),
                };
                if existing.is_some() {
                    append_batch(&mut k_merged, &k_delta_tq);
                    append_batch(&mut v_merged, &v_delta_tq);
                }
                if store_prefix {
                    full_tq_for_prefix.push((k_merged.clone(), v_merged.clone()));
                }
                new_layers.push(Some(SessionLayerKv::TurboQuant(Box::new((
                    k_merged, v_merged,
                )))));
            } else {
                if store_prefix {
                    let total_len = offset + t;
                    let k_nb_all = match layer.rotated_k_bias(cfg, &slice.rope, 0, total_len)? {
                        Some(kb) => k_all.sub(&kb)?,
                        None => k_all.clone(),
                    };
                    let v_nb_all = match layer.expanded_v_bias(cfg, total_len)? {
                        Some(vb) => v_all.sub(&vb)?,
                        None => v_all.clone(),
                    };
                    full_tq_for_prefix.push(tensor_kv_to_tq(
                        &tq_codec,
                        &k_nb_all,
                        &v_nb_all,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                    )?);
                }
                new_layers.push(Some(SessionLayerKv::Dense(k_all, v_all)));
            }
        }

        let output = match &slice.head {
            Some(head) => {
                let rows = t.min(MAX_LOGIT_ROWS);
                let tail = x.narrow(1, t - rows, rows)?.contiguous()?;
                let normed = rms_norm(&tail, &head.norm, cfg.rms_eps as f32)?;
                let logits = head.lm_head.forward(&normed)?;
                tensor_to_wire_payload(&logits, WireDType::F32, (offset + t - rows) as u32)?
            }
            None => tensor_to_wire_payload(&x, target_wire_dtype, offset as u32)?,
        };

        if let Some(toks) = raw_token_ids {
            let block_sz = self.prefix_cache.block_tokens();
            let full_blocks = toks.len() / block_sz;
            if full_blocks > 0 && full_tq_for_prefix.len() == new_layers.len() {
                let mut per_block = Vec::with_capacity(full_blocks);
                for b in 0..full_blocks {
                    let s = b * block_sz * cfg.n_kv_heads;
                    let e = (b + 1) * block_sz * cfg.n_kv_heads;
                    let block_layers: Vec<(TurboQuantBatch, TurboQuantBatch)> = full_tq_for_prefix
                        .iter()
                        .map(|(kt, vt)| (slice_tq_rows(kt, s, e), slice_tq_rows(vt, s, e)))
                        .collect();
                    per_block.push(block_layers);
                }
                self.prefix_cache.insert_prefix_blocks(
                    self.vocab_fingerprint,
                    &toks[..full_blocks * block_sz],
                    &per_block,
                );
            }
        }

        // Commit only now, so a failed pass leaves the cache untouched.
        let committed_len = offset + t;
        let exact_bytes = Self::session_layers_bytes(
            &new_layers,
            committed_len,
            self.cfg.n_kv_heads,
            self.cfg.head_dim,
        );
        self.evict_lru_sessions_for_budget(session, exact_bytes)?;
        self.sessions.insert(
            session,
            SessionCache {
                len: committed_len,
                layers: new_layers,
                last_touched: Instant::now(),
            },
        );
        Ok(output)
    }

    pub(super) fn evict(&mut self, session: u64, before: usize) -> CResult<()> {
        if before == 0 {
            self.sessions.remove(&session);
            return Ok(());
        }
        let Some(cache) = self.sessions.get_mut(&session) else {
            return Ok(());
        };
        if before >= cache.len {
            cache.last_touched = Instant::now();
            return Ok(());
        }
        let keep_rows = before * self.cfg.n_kv_heads;
        for layer in cache.layers.iter_mut().flatten() {
            match layer {
                SessionLayerKv::Dense(k, v) => {
                    *k = k.narrow(2, 0, before)?.contiguous()?;
                    *v = v.narrow(2, 0, before)?.contiguous()?;
                }
                SessionLayerKv::TurboQuant(kv) => {
                    truncate_batch(&mut kv.0, keep_rows);
                    truncate_batch(&mut kv.1, keep_rows);
                }
            }
        }
        cache.len = before;
        cache.last_touched = Instant::now();
        Ok(())
    }

    pub(super) fn kv_memory_stats(&self) -> KvMemoryStats {
        let kv_elems_per_tok = self.cfg.n_kv_heads * self.cfg.head_dim * 2;
        let mut stored_bytes = 0u64;
        let mut fp16_equivalent_bytes = 0u64;
        for cache in self.sessions.values() {
            let num_layers = cache.layers.iter().filter(|l| l.is_some()).count();
            fp16_equivalent_bytes += (cache.len * kv_elems_per_tok * 2 * num_layers) as u64;
            for layer in cache.layers.iter().flatten() {
                match layer {
                    SessionLayerKv::Dense(_, _) => {
                        stored_bytes += (cache.len * kv_elems_per_tok * 2) as u64;
                    }
                    SessionLayerKv::TurboQuant(kv) => {
                        stored_bytes += (kv.0.wire_bytes() + kv.1.wire_bytes()) as u64;
                    }
                }
            }
        }
        KvMemoryStats {
            stored_bytes,
            fp16_equivalent_bytes,
        }
    }

    pub(super) fn export_snapshot(&self, session: u64) -> CResult<Option<KvSessionSnapshot>> {
        let Some(range) = self.range else {
            return Ok(None);
        };
        let Some(slice) = self.slice.as_ref() else {
            return Ok(None);
        };
        let Some(cache) = self.sessions.get(&session) else {
            return Ok(None);
        };
        let mut layers = Vec::with_capacity(cache.layers.len());
        for (l_idx, slot) in cache.layers.iter().enumerate() {
            let Some(kv) = slot else {
                return Ok(None);
            };
            match kv {
                SessionLayerKv::TurboQuant(kv) => {
                    layers.push((kv.0.clone(), kv.1.clone()));
                }
                SessionLayerKv::Dense(k, v) => {
                    let (k_nb, v_nb) = if let Some(layer) = slice.layers.get(l_idx) {
                        let kn = match layer.rotated_k_bias(&self.cfg, &slice.rope, 0, cache.len)? {
                            Some(kb) => k.sub(&kb)?,
                            None => k.clone(),
                        };
                        let vn = match layer.expanded_v_bias(&self.cfg, cache.len)? {
                            Some(vb) => v.sub(&vb)?,
                            None => v.clone(),
                        };
                        (kn, vn)
                    } else {
                        (k.clone(), v.clone())
                    };
                    layers.push(tensor_kv_to_tq(
                        &self.tq_codec,
                        &k_nb,
                        &v_nb,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                    )?);
                }
            }
        }
        Ok(Some(KvSessionSnapshot {
            layer_range: range,
            seq_len: cache.len as u32,
            n_kv_heads: self.cfg.n_kv_heads as u16,
            head_dim: self.cfg.head_dim as u16,
            layers,
        }))
    }

    pub(super) fn import_snapshot(
        &mut self,
        session: u64,
        snapshot: KvSessionSnapshot,
    ) -> CResult<()> {
        let Some(range) = self.range else {
            return Err(engine_err("no layer slice loaded"));
        };
        let Some(slice) = self.slice.as_ref() else {
            return Err(engine_err("no layer slice loaded"));
        };
        if snapshot.layer_range != range {
            return Err(engine_err(format!(
                "snapshot layer range {:?} does not match loaded slice {:?}",
                snapshot.layer_range, range
            )));
        }
        if snapshot.layers.len() != range.layer_count() as usize {
            return Err(engine_err(format!(
                "snapshot layer count {} does not match loaded slice length {}",
                snapshot.layers.len(),
                range.layer_count()
            )));
        }
        if snapshot.n_kv_heads as usize != self.cfg.n_kv_heads {
            return Err(engine_err(format!(
                "snapshot n_kv_heads {} does not match model n_kv_heads {}",
                snapshot.n_kv_heads, self.cfg.n_kv_heads
            )));
        }
        if snapshot.head_dim as usize != self.cfg.head_dim {
            return Err(engine_err(format!(
                "snapshot head_dim {} does not match model head_dim {}",
                snapshot.head_dim, self.cfg.head_dim
            )));
        }
        let seq_len = snapshot.seq_len as usize;
        let max_ctx = self.cfg.max_positions.min(self.max_context_len);
        if seq_len > max_ctx {
            return Err(invalid_activation(format!(
                "snapshot seq_len {seq_len} exceeds context window {max_ctx}"
            )));
        }
        let expected_rows = seq_len
            .checked_mul(self.cfg.n_kv_heads)
            .ok_or_else(|| engine_err("snapshot row count overflow"))?;
        for (l_idx, (k_tq, v_tq)) in snapshot.layers.iter().enumerate() {
            k_tq.validate(expected_rows, Some(self.cfg.head_dim))
                .map_err(|e| {
                    engine_err(format!("invalid snapshot key batch at layer {l_idx}: {e}"))
                })?;
            v_tq.validate(expected_rows, Some(self.cfg.head_dim))
                .map_err(|e| {
                    engine_err(format!(
                        "invalid snapshot value batch at layer {l_idx}: {e}"
                    ))
                })?;
            if k_tq.len() != expected_rows || v_tq.len() != expected_rows {
                return Err(engine_err(format!(
                    "snapshot layer {l_idx} row counts ({}, {}) do not match expected {expected_rows}",
                    k_tq.len(),
                    v_tq.len()
                )));
            }
        }
        let use_tq = self.use_turboquant_kv();
        let mut layers = Vec::with_capacity(snapshot.layers.len());
        for (l_idx, (k_tq, v_tq)) in snapshot.layers.into_iter().enumerate() {
            if use_tq {
                layers.push(Some(SessionLayerKv::TurboQuant(Box::new((k_tq, v_tq)))));
            } else {
                let (mut kt, mut vt) = tq_kv_to_tensors(
                    &self.tq_codec,
                    &k_tq,
                    &v_tq,
                    self.cfg.n_kv_heads,
                    self.cfg.head_dim,
                    &self.device,
                )?;
                if let Some(layer) = slice.layers.get(l_idx) {
                    if let Some(kb) = layer.rotated_k_bias(&self.cfg, &slice.rope, 0, seq_len)? {
                        kt = kt.add(&kb)?;
                    }
                    if let Some(vb) = layer.expanded_v_bias(&self.cfg, seq_len)? {
                        vt = vt.add(&vb)?;
                    }
                }
                layers.push(Some(SessionLayerKv::Dense(kt, vt)));
            }
        }
        let exact_bytes =
            Self::session_layers_bytes(&layers, seq_len, self.cfg.n_kv_heads, self.cfg.head_dim);
        self.evict_lru_sessions_for_budget(session, exact_bytes)?;
        self.sessions.insert(
            session,
            SessionCache {
                len: snapshot.seq_len as usize,
                layers,
                last_touched: Instant::now(),
            },
        );
        Ok(())
    }

    pub(super) fn is_terminal(&self) -> bool {
        self.slice.as_ref().is_some_and(|s| s.head.is_some())
    }

    pub(super) fn evaluate_early_exit(
        &mut self,
        hidden: &TensorPayload,
        exited_at_layer: u16,
        total_layers: u16,
        threshold: f32,
    ) -> CResult<Option<EarlyExitDecision>> {
        let gate = SoftmaxMarginEarlyExitGate::default();
        if !threshold.is_finite()
            || !(0.0..1.0).contains(&threshold)
            || total_layers == 0
            || exited_at_layer == 0
            || exited_at_layer >= total_layers
            || (f32::from(exited_at_layer) / f32::from(total_layers)) < gate.min_depth_ratio
        {
            return Ok(None);
        }
        if self.is_terminal() {
            return Ok(None);
        }
        if !self.exit_head_probed {
            if let Some(slice) = self.slice.as_mut() {
                slice.exit_head = Slice::try_load_exit_head(
                    self.source.as_ref(),
                    &self.device,
                    &mut self.loaded,
                    slice.embed.as_ref(),
                )?;
            }
            self.exit_head_probed = true;
        }
        let Some(slice) = self.slice.as_ref() else {
            return Ok(None);
        };
        let Some(exit_head) = slice.exit_head.as_ref() else {
            return Ok(None);
        };
        let h = self.cfg.hidden_size;
        if hidden.shape.len() != 3
            || hidden.shape[0] != 1
            || hidden.shape[1] == 0
            || hidden.shape[2] as usize != h
        {
            return Err(engine_err(format!(
                "early exit expects hidden states [1, seq, {h}], got {:?}",
                hidden.shape
            )));
        }
        let full_t = wire_payload_to_tensor(hidden, &self.device, h)?;
        let seq = hidden.shape[1] as usize;
        let t = full_t.narrow(1, seq - 1, 1)?.contiguous()?;
        let normed = rms_norm(&t, &exit_head.norm, self.cfg.rms_eps as f32)?;
        let logits = exit_head.lm_head.forward(&normed)?;
        let logits_row = logits.flatten_all()?.to_vec1::<f32>()?;
        Ok(gate.evaluate(&logits_row, exited_at_layer, total_layers, threshold))
    }
}
