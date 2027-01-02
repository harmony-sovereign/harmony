//! Per-session KV-cache state machine (`Inner`) supporting dense `f32` and
//! compressed [`TurboQuantBatch`] storage, rolling-hash [`PrefixKvCache`]
//! reuse, eviction/rollback, and snapshot migration.

use super::config::CandleConfig;
use super::model::{Layer, Slice};
use super::weights::WeightSource;
use super::{
    engine_err, invalid_activation, lock, select_device, CResult, CandleDevicePreference,
    MAX_LOGIT_ROWS, MAX_SESSIONS,
};
use crate::cache::PrefixKvCache;
use crate::early_exit::{EarlyExitGate, SoftmaxMarginEarlyExitGate};
use crate::kv_pool::KvCachePool;
use crate::lora::LoraAdapterRegistry;
use crate::offload::{
    compute_layer_offload_plan_with_ring_slots, InferencePhase, LayerOffloadPlan,
    OffloadBufferPool, OffloadCostProfile, OffloadExecTarget, OffloadMode, OffloadTelemetry,
    PhaseAwareOffloadScheduler, DEFAULT_STAGING_RING_SLOTS, DEFAULT_WORKSPACE_RESERVE_BYTES,
};
use crate::turboquant::{
    append_batch, dequantize_contiguous, quantize_contiguous, truncate_batch, TurboQuantBatch,
    TurboQuantCodec,
};
use crate::wire_codec::{tensor_to_wire_payload, wire_payload_to_tensor};
use bytes::Bytes;
use candle_core::{Device, Tensor};
use candle_nn::ops::rms_norm;
use protocol::{
    AdapterDescriptor, DataType, EarlyExitDecision, KvCacheConfig, KvMemoryStats, KvQuantMode,
    KvSessionSnapshot, LayerRange, TensorPayload, WireDType,
};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Instant;

/// Reserved session for the drafter's scratch cache.
pub(super) const DRAFT_SESSION: u64 = u64::MAX;

#[derive(Clone)]
enum SessionLayerKv {
    Dense(Tensor, Tensor),
    TurboQuant(Box<(TurboQuantBatch, TurboQuantBatch)>),
    PoolBacked,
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
    pub(super) kv_cache_config: KvCacheConfig,
    pub(super) kv_pool: Option<KvCachePool>,
    scratch_k: Vec<f32>,
    scratch_v: Vec<f32>,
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
    pub(super) max_ram_offload_bytes: u64,
    pub(super) max_kv_ram_spill_bytes: u64,
    pub(super) usable_vram_bytes: Option<u64>,
    pub(super) safety_margin_bytes: u64,
    pub(super) spilled_sessions: HashMap<u64, SessionCache>,
    pub(super) offload_plan: Option<LayerOffloadPlan>,
    pub(super) offload_pool: Option<OffloadBufferPool<Layer>>,
    pub(super) ram_staged_indices: Vec<u16>,
    pub(super) cpu_ram_layers: HashMap<u16, Layer>,
    pub(super) cpu_rope: Option<super::model::RopeTables>,
    pub(super) offload_telemetry: OffloadTelemetry,
    pub(super) offload_mode: OffloadMode,
    pub(super) offload_ring_slots: usize,
    pub(super) offload_max_staging_bytes: Option<usize>,
    pub(super) offload_cost_profile: OffloadCostProfile,
    pub(super) offload_scheduler: PhaseAwareOffloadScheduler,
    pub(super) moe_split_mode: protocol::moe::MoeSplitMode,
    pub(super) moe_cpu_repack: protocol::moe::CpuRepackMode,
    pub(super) moe_expert_replicas: u16,
    pub(super) moe_activation_decay: f64,
    pub(super) moe_max_migration_bytes: u64,
    pub(super) moe_cpu_cache_bytes: Option<u64>,
    pub(super) moe_ext: Option<super::moe_ext::MoeCandleExtension>,
    pub(super) moe_plan: Option<crate::moe::RoleAwareMoePlan>,
    pub(super) moe_splitter: Option<crate::moe::RooflineExpertSplitter>,
    pub(super) moe_geometries: Vec<protocol::moe::MoeLayerGeometry>,
    pub(super) moe_vram_policy_kind: crate::moe::placement_policy::MoeVramPolicyKind,
    pub(super) moe_vram_reserve_bytes: u64,
    pub(super) moe_prewarm_bytes: u64,
    pub(super) gpu_expert_pool: Option<
        Arc<
            Mutex<
                crate::moe::vram_cache::BoundedGpuExpertPool<
                    Arc<super::model::CachedExpertWeights>,
                >,
            >,
        >,
    >,
    pub(super) moe_placement_policy:
        Option<Box<dyn crate::moe::placement_policy::ExpertPlacementPolicy>>,
    pub(super) last_phase_metrics: Option<crate::telemetry::DecodePhaseMetrics>,
}
impl Inner {
    pub(super) fn gpu_expert_pool_stats(
        &self,
    ) -> Option<crate::moe::vram_cache::GpuExpertCacheStats> {
        use crate::moe::vram_cache::ExpertCacheStore;
        self.gpu_expert_pool.as_ref().map(|p| lock(p).stats())
    }
    #[cfg(test)]
    pub(super) fn expert_cache_stats(&self) -> (u64, u64, u64) {
        self.slice.as_ref().map_or((0, 0, 0), |s| {
            s.layers.iter().fold((0u64, 0u64, 0u64), |acc, l| {
                let (h, m, e) = l.expert_cache_stats();
                (acc.0 + h, acc.1 + m, acc.2 + e)
            })
        })
    }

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
            kv_cache_config: KvCacheConfig::default(),
            kv_pool: None,
            scratch_k: Vec::new(),
            scratch_v: Vec::new(),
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
            max_ram_offload_bytes: 0,
            max_kv_ram_spill_bytes: 0,
            usable_vram_bytes: None,
            safety_margin_bytes: DEFAULT_WORKSPACE_RESERVE_BYTES,
            spilled_sessions: HashMap::new(),
            offload_plan: None,
            offload_pool: None,
            ram_staged_indices: Vec::new(),
            cpu_ram_layers: HashMap::new(),
            cpu_rope: None,
            offload_telemetry: OffloadTelemetry::default(),
            offload_mode: OffloadMode::Auto,
            offload_ring_slots: DEFAULT_STAGING_RING_SLOTS,
            offload_max_staging_bytes: None,
            offload_cost_profile: OffloadCostProfile::default(),
            offload_scheduler: PhaseAwareOffloadScheduler::new(
                OffloadCostProfile::default(),
                OffloadMode::Auto,
            ),
            moe_split_mode: protocol::moe::MoeSplitMode::Auto,
            moe_cpu_repack: protocol::moe::CpuRepackMode::Auto,
            moe_expert_replicas: 2,
            moe_activation_decay: crate::moe::DEFAULT_ACTIVATION_DECAY,
            moe_max_migration_bytes: 512 * 1024 * 1024,
            moe_cpu_cache_bytes: None,
            moe_ext: None,
            moe_plan: None,
            moe_splitter: None,
            moe_geometries: Vec::new(),
            moe_vram_policy_kind: crate::moe::placement_policy::MoeVramPolicyKind::Adaptive,
            moe_vram_reserve_bytes: 0,
            moe_prewarm_bytes: 0,
            gpu_expert_pool: None,
            moe_placement_policy: None,
            last_phase_metrics: None,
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
                SessionLayerKv::PoolBacked => {}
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

    pub(super) fn spilled_kv_bytes(&self) -> u64 {
        self.spilled_sessions
            .values()
            .map(|c| {
                Self::session_layers_bytes(&c.layers, c.len, self.cfg.n_kv_heads, self.cfg.head_dim)
            })
            .fold(0u64, u64::saturating_add)
    }

    fn promote_spilled_session(&mut self, session: u64) {
        if !self.sessions.contains_key(&session) {
            if let Some(mut spilled) = self.spilled_sessions.remove(&session) {
                spilled.last_touched = Instant::now();
                self.sessions.insert(session, spilled);
            }
        }
    }

    fn try_spill_session_to_ram(&mut self, victim_id: u64, removed: SessionCache) {
        if self.max_kv_ram_spill_bytes == 0 {
            return;
        }
        let n_kv_heads = self.cfg.n_kv_heads;
        let head_dim = self.cfg.head_dim;
        let mut tq_layers = Vec::with_capacity(removed.layers.len());
        for (l_idx, slot) in removed.layers.into_iter().enumerate() {
            match slot {
                None => tq_layers.push(None),
                Some(SessionLayerKv::TurboQuant(kv)) => {
                    tq_layers.push(Some(SessionLayerKv::TurboQuant(kv)));
                }
                Some(SessionLayerKv::PoolBacked) => {
                    return;
                }
                Some(SessionLayerKv::Dense(k, v)) => {
                    let (k_nb, v_nb) = if let Some(slice) = self.slice.as_ref() {
                        if let Some(layer) = slice.layers.get(l_idx) {
                            let kn = layer
                                .rotated_k_bias(&self.cfg, &slice.rope, 0, removed.len)
                                .ok()
                                .flatten()
                                .and_then(|kb| k.sub(&kb).ok())
                                .unwrap_or_else(|| k.clone());
                            let vn = layer
                                .expanded_v_bias(&self.cfg, removed.len)
                                .ok()
                                .flatten()
                                .and_then(|vb| v.sub(&vb).ok())
                                .unwrap_or_else(|| v.clone());
                            (kn, vn)
                        } else {
                            (k, v)
                        }
                    } else {
                        (k, v)
                    };
                    if let Ok((ktq, vtq)) =
                        tensor_kv_to_tq(&self.tq_codec, &k_nb, &v_nb, n_kv_heads, head_dim)
                    {
                        tq_layers.push(Some(SessionLayerKv::TurboQuant(Box::new((ktq, vtq)))));
                    } else {
                        return;
                    }
                }
            }
        }
        let spill_bytes = Self::session_layers_bytes(&tq_layers, removed.len, n_kv_heads, head_dim);
        if spill_bytes > self.max_kv_ram_spill_bytes {
            return;
        }
        let mut current_spilled = self.spilled_kv_bytes();
        while current_spilled.saturating_add(spill_bytes) > self.max_kv_ram_spill_bytes {
            let Some(oldest) = self
                .spilled_sessions
                .iter()
                .min_by_key(|(&id, c)| (c.last_touched, id))
                .map(|(&id, _)| id)
            else {
                break;
            };
            if let Some(dropped) = self.spilled_sessions.remove(&oldest) {
                let db =
                    Self::session_layers_bytes(&dropped.layers, dropped.len, n_kv_heads, head_dim);
                current_spilled = current_spilled.saturating_sub(db);
            }
        }
        if current_spilled.saturating_add(spill_bytes) <= self.max_kv_ram_spill_bytes {
            self.spilled_sessions.insert(
                victim_id,
                SessionCache {
                    len: removed.len,
                    layers: tq_layers,
                    last_touched: removed.last_touched,
                },
            );
        }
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
                self.try_spill_session_to_ram(victim, removed);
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
        let slice_layer_count = usize::from(end - start);
        self.kv_cache_config
            .validate_geometry(slice_layer_count, self.cfg.n_kv_heads, self.cfg.head_dim)
            .map_err(|e| engine_err(e.to_string()))?;
        let mut loaded = Vec::new();
        let profile = self.source.memory_profile(&self.cfg);
        let kv_window = self.max_context_len.min(2048);
        let estimated_slice_mb =
            profile.estimated_slice_mb(start, end, self.cfg.n_layers, kv_window);

        let derived_usable_vram = self
            .usable_vram_bytes
            .or_else(|| match self.device_preference {
                CandleDevicePreference::Cpu => Some(0),
                CandleDevicePreference::Auto { max_vram_mb }
                | CandleDevicePreference::CudaOrdinal { max_vram_mb, .. } => {
                    if max_vram_mb == u32::MAX {
                        None
                    } else {
                        Some(u64::from(max_vram_mb).saturating_mul(1024 * 1024))
                    }
                }
            });

        let has_moe_layer =
            self.cfg.is_moe() && (start..end).any(|idx| self.cfg.is_moe_layer(idx as usize));

        let precomputed_moe_plan = if has_moe_layer {
            derived_usable_vram.and_then(|usable_vram| {
                let effective_ram_cap = if self.max_ram_offload_bytes > 0 {
                    self.max_ram_offload_bytes
                } else {
                    profile
                        .cold_routed_experts_slice_bytes(start, end)
                        .saturating_add(u64::from(self.cfg.n_layers).saturating_mul(1024 * 1024))
                        .max(1)
                };
                crate::moe::compute_role_aware_moe_plan(
                    &profile,
                    range,
                    self.moe_split_mode,
                    usable_vram,
                    effective_ram_cap,
                    kv_window,
                    self.safety_margin_bytes,
                    self.offload_ring_slots,
                    self.moe_expert_replicas,
                )
                .ok()
            })
        } else {
            None
        };

        let (gpu_cutoff, offload_plan, offload_pool, ram_staged_indices, device_req_mb) =
            if let Some(ref moe_p) = precomputed_moe_plan {
                let gpu_req_bytes = moe_p
                    .pinned_hot_trunk_vram_bytes
                    .saturating_add(moe_p.resident_experts_vram_bytes);
                let req_mb = u32::try_from(gpu_req_bytes.div_ceil(1024 * 1024)).unwrap_or(u32::MAX);
                self.max_kv_ram_spill_bytes =
                    moe_p.kv_ram_spill_bytes.min(self.max_ram_offload_bytes);
                (end, None, None, Vec::new(), req_mb)
            } else if let Some(usable_vram) = derived_usable_vram
                .filter(|_| self.max_ram_offload_bytes > 0 || self.usable_vram_bytes.is_some())
            {
                let plan = compute_layer_offload_plan_with_ring_slots(
                    &profile,
                    range,
                    usable_vram,
                    self.max_ram_offload_bytes,
                    kv_window,
                    self.safety_margin_bytes,
                    self.offload_ring_slots,
                )?;
                let ram_indices: Vec<u16> =
                    (plan.ram_staged_layers.start..plan.ram_staged_layers.end).collect();
                let pool = if !ram_indices.is_empty() {
                    let slot_cap = usize::try_from(profile.per_layer_weight_bytes.max(1))
                        .map_err(|_| engine_err("per-layer weight bytes exceeds usize"))?;
                    let default_max_staging = slot_cap
                        .checked_mul(self.offload_ring_slots)
                        .ok_or_else(|| engine_err("staging pool size overflows usize"))?;
                    let max_staging = match self.offload_max_staging_bytes {
                        Some(cap) => cap,
                        None => default_max_staging,
                    };
                    Some(OffloadBufferPool::with_ring_slots(
                        self.offload_ring_slots,
                        slot_cap,
                        max_staging,
                    )?)
                } else {
                    None
                };
                let cutoff = plan.gpu_resident_layers.end;
                self.max_kv_ram_spill_bytes =
                    plan.kv_ram_spill_bytes.min(self.max_ram_offload_bytes);
                let req_mb = if usable_vram > 0 {
                    profile.estimated_slice_mb(start, cutoff, self.cfg.n_layers, 0)
                } else {
                    estimated_slice_mb
                };
                (cutoff, Some(plan), pool, ram_indices, req_mb)
            } else {
                (end, None, None, Vec::new(), estimated_slice_mb)
            };

        let cpu_expert_cache_cap = if has_moe_layer {
            let env_budget_bytes = std::env::var("HARMONY_MOE_CPU_CACHE_MB")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .filter(|&mb| mb > 0)
                .map(|mb| mb.saturating_mul(1024 * 1024));
            let total_budget_bytes = env_budget_bytes
                .or(self.moe_cpu_cache_bytes)
                .unwrap_or(self.max_ram_offload_bytes);
            if total_budget_bytes > 0 {
                let owned_moe_layers = (range.start..range.end)
                    .filter(|&l| self.cfg.is_moe_layer(l as usize))
                    .count()
                    .max(1) as u64;
                let per_layer_budget = total_budget_bytes / owned_moe_layers;
                let avg_single_expert_bytes = profile
                    .moe_layers
                    .iter()
                    .filter(|g| g.layer_idx >= range.start && g.layer_idx < range.end)
                    .map(|g| g.single_expert_bytes)
                    .filter(|&b| b > 0)
                    .max()
                    .unwrap_or(1);
                let max_experts =
                    usize::from(self.cfg.num_experts).max(super::model::DEFAULT_EXPERT_CACHE_CAP);
                usize::try_from(per_layer_budget / avg_single_expert_bytes)
                    .unwrap_or(max_experts)
                    .clamp(super::model::DEFAULT_EXPERT_CACHE_CAP, max_experts)
            } else {
                super::model::DEFAULT_EXPERT_CACHE_CAP
            }
        } else {
            super::model::DEFAULT_EXPERT_CACHE_CAP
        };

        self.device = select_device(self.device_preference, device_req_mb);
        let gpu_expert_pool_budget = if has_moe_layer {
            let usable = derived_usable_vram.unwrap_or(if self.device.is_cuda() {
                4 * 1024 * 1024 * 1024
            } else {
                0
            });
            let pinned_trunk_bytes = precomputed_moe_plan
                .as_ref()
                .map_or(0, |p| p.pinned_hot_trunk_vram_bytes);
            let plan_kv_budget = precomputed_moe_plan
                .as_ref()
                .map(|p| p.fallback_layer_plan.kv_vram_budget_bytes)
                .unwrap_or(0);
            let kv_reserve = precomputed_moe_plan
                .as_ref()
                .map(|p| p.fallback_layer_plan.kv_vram_budget_bytes)
                .filter(|&b| b > 0)
                .unwrap_or(self.max_kv_cache_bytes)
                .min(usable / 2);
            let workspace_reserve = self
                .safety_margin_bytes
                .saturating_add(self.moe_vram_reserve_bytes);
            let expert_pool_budget = crate::moe::vram_cache::compute_expert_pool_budget(
                usable,
                pinned_trunk_bytes,
                kv_reserve,
                workspace_reserve,
            );
            tracing::info!(
                target: "compute_plane::candle_backend::kv_state",
                start,
                end,
                usable_mb = usable / (1024 * 1024),
                pinned_trunk_mb = pinned_trunk_bytes / (1024 * 1024),
                max_kv_mb = self.max_kv_cache_bytes / (1024 * 1024),
                plan_kv_mb = plan_kv_budget / (1024 * 1024),
                kv_reserve_mb = kv_reserve / (1024 * 1024),
                safety_margin_mb = self.safety_margin_bytes / (1024 * 1024),
                moe_vram_reserve_mb = self.moe_vram_reserve_bytes / (1024 * 1024),
                gpu_expert_pool_mb = expert_pool_budget / (1024 * 1024),
                "MoE GPU expert pool budget breakdown"
            );
            expert_pool_budget
        } else {
            0
        };
        let gpu_expert_pool = Arc::new(Mutex::new(
            crate::moe::vram_cache::BoundedGpuExpertPool::new(gpu_expert_pool_budget),
        ));
        let slice = Slice::load_with_gpu_cutoff(
            &self.cfg,
            self.source.as_ref(),
            &self.device,
            &mut loaded,
            super::model::SliceLoadOptions {
                range,
                gpu_cutoff,
                load_exit_head: self.early_exit_enabled,
                cpu_expert_cache_cap,
                gpu_expert_pool: Arc::clone(&gpu_expert_pool),
            },
        )?;
        self.exit_head_probed = slice.head.is_some() || self.early_exit_enabled;
        self.slice = Some(slice);
        self.range = Some(range);
        self.loaded = loaded;
        self.offload_telemetry = OffloadTelemetry {
            ram_offloaded_layers: ram_staged_indices.len() as u16,
            last_step_h2d_ms: 0.0,
            total_h2d_transfers: 0,
            pool_allocations: offload_pool.as_ref().map_or(0, |p| p.allocations_count()),
            offload_mode: self.offload_mode,
            ..OffloadTelemetry::default()
        };
        let mut cpu_ram_layers = HashMap::new();
        let cpu_rope = if !ram_staged_indices.is_empty() {
            let mut tmp_loaded = Vec::new();
            for &l_idx in &ram_staged_indices {
                let cpu_layer = Slice::load_single_layer_with_cpu_cap(
                    &self.cfg,
                    self.source.as_ref(),
                    l_idx as usize,
                    &Device::Cpu,
                    &mut tmp_loaded,
                    cpu_expert_cache_cap,
                    Arc::clone(&gpu_expert_pool),
                )?;
                cpu_ram_layers.insert(l_idx, cpu_layer);
            }
            Some(Slice::rope_tables(&self.cfg, &Device::Cpu)?)
        } else {
            None
        };
        self.cpu_ram_layers = cpu_ram_layers;
        self.cpu_rope = cpu_rope;
        self.offload_scheduler =
            PhaseAwareOffloadScheduler::new(self.offload_cost_profile, self.offload_mode);
        self.offload_plan = offload_plan;
        self.offload_pool = offload_pool;
        self.ram_staged_indices = ram_staged_indices;

        if has_moe_layer {
            let storage_mode = self
                .source
                .gguf_storage_mode()
                .unwrap_or(crate::path_safety::GgufStorageMode::PureSafeReader);
            let host_ram_cap = if self.moe_cpu_repack == protocol::moe::CpuRepackMode::Off {
                0
            } else if self.max_ram_offload_bytes > 0 {
                self.max_ram_offload_bytes
            } else {
                256 * 1024 * 1024
            };
            self.moe_ext = super::moe_ext::MoeCandleExtension::try_new(
                &self.cfg,
                &profile,
                start,
                end,
                self.moe_cpu_repack,
                storage_mode,
                host_ram_cap,
                self.moe_activation_decay,
            )
            .map_err(|e| engine_err(e.to_string()))?;
            self.moe_splitter = Some(crate::moe::RooflineExpertSplitter::new(
                self.offload_cost_profile,
                self.offload_mode,
            ));
            self.moe_geometries = profile.moe_layers.clone();
            self.moe_plan = precomputed_moe_plan;
            self.gpu_expert_pool = Some(gpu_expert_pool);
            self.moe_placement_policy = Some(match self.moe_vram_policy_kind {
                crate::moe::placement_policy::MoeVramPolicyKind::Adaptive => {
                    Box::new(crate::moe::placement_policy::VramFirstAdaptivePolicy::new(
                        crate::moe::placement_policy::VramFirstAdaptiveConfig::default(),
                    ))
                }
                crate::moe::placement_policy::MoeVramPolicyKind::Legacy => {
                    Box::new(crate::moe::placement_policy::LegacyStaticSplitPolicy)
                }
            });
        } else {
            self.moe_ext = None;
            self.moe_plan = None;
            self.moe_splitter = None;
            self.gpu_expert_pool = None;
            self.moe_placement_policy = None;
            self.moe_geometries.clear();
        }
        // The old slice's caches mean nothing for the new layers.
        self.sessions.clear();
        self.spilled_sessions.clear();
        if let Some(pool) = self.kv_pool.as_mut() {
            pool.clear();
        }
        self.kv_pool = if self.kv_cache_config.cache_type_k.is_quantized()
            || self.kv_cache_config.cache_type_v.is_quantized()
        {
            let mut pool_cfg = self.kv_cache_config;
            pool_cfg.max_bytes = self.max_kv_cache_bytes;
            pool_cfg.max_tokens = u32::try_from(self.max_context_len).unwrap_or(u32::MAX);
            let dev_label = format!("{:?}:{start}..{end}", self.device);
            Some(
                KvCachePool::new(
                    dev_label,
                    slice_layer_count,
                    self.cfg.n_kv_heads,
                    self.cfg.head_dim,
                    pool_cfg,
                    MAX_SESSIONS,
                )
                .map_err(|e| engine_err(e.to_string()))?,
            )
        } else {
            None
        };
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
        if !self.ram_staged_indices.is_empty() {
            return self.load_slice(start, end);
        }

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
        self.forward_with_options(
            session,
            payload,
            adapter_id,
            target_wire_dtype,
            protocol::LogitsMode::FullChunkCapped,
        )
    }

    /// Run the loaded slice over `payload` for `session` with explicit logits projection mode.
    pub(super) fn forward_with_options(
        &mut self,
        session: u64,
        payload: &TensorPayload,
        adapter_id: Option<&str>,
        target_wire_dtype: WireDType,
        logits_mode: protocol::LogitsMode,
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
            .len()
            + self.ram_staged_indices.len();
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
        self.promote_spilled_session(session);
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
        let phase_clock = crate::telemetry::MonotonicClock::new();
        let mut phase_timer = crate::telemetry::StageTimer::new(&phase_clock);
        let embed_wire_in_t0 = crate::telemetry::Clock::now_nanos(&phase_clock);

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
        phase_timer.record_embed_wire_in(phase_timer.span_elapsed_ns(embed_wire_in_t0));

        let previous = self.sessions.get(&session);
        let mut new_layers = Vec::with_capacity(num_layers);
        let mut full_tq_for_prefix: Vec<(TurboQuantBatch, TurboQuantBatch)> = Vec::new();
        let store_prefix = raw_token_ids
            .as_ref()
            .is_some_and(|toks| toks.len() >= self.prefix_cache.block_tokens());
        let use_pool_kv = self.kv_pool.is_some() && !use_tq;
        let mut kv_pool = self.kv_pool.take();
        let mut scratch_k = std::mem::take(&mut self.scratch_k);
        let mut scratch_v = std::mem::take(&mut self.scratch_v);
        let mut moe_ext = self.moe_ext.take();
        let mut moe_splitter = self.moe_splitter.take();
        let mut moe_placement_policy = self.moe_placement_policy.take();
        let moe_plan = self.moe_plan.as_ref();
        let moe_geometries = &self.moe_geometries;
        let moe_phase = InferencePhase::classify(t, offset > 0 && t > 1);
        let offload_tel_snap = self.offload_telemetry;
        let source_ref = self.source.as_ref();
        let mut req_profile = super::model::RequestPhaseProfile::default();
        let embed_t0 = Instant::now();

        let mut run_one_layer = |local_idx: usize,
                                 global_layer_idx: u16,
                                 layer: &Layer,
                                 layer_dev: &Device,
                                 rope_t: &super::model::RopeTables,
                                 x: &mut Tensor,
                                 new_layers: &mut Vec<Option<SessionLayerKv>>,
                                 full_tq_for_prefix: &mut Vec<(
            TurboQuantBatch,
            TurboQuantBatch,
        )>|
         -> CResult<()> {
            let existing = previous
                .and_then(|c| c.layers.get(local_idx))
                .and_then(Option::as_ref);
            let prev_dense = match existing {
                Some(SessionLayerKv::Dense(pk, pv)) => {
                    Some((pk.to_device(layer_dev)?, pv.to_device(layer_dev)?))
                }
                Some(SessionLayerKv::PoolBacked) => {
                    if let (Some(pool), true) = (kv_pool.as_ref(), offset > 0) {
                        let elems = offset * cfg.n_kv_heads * cfg.head_dim;
                        if scratch_k.len() < elems {
                            scratch_k.resize(elems, 0.0);
                        }
                        if scratch_v.len() < elems {
                            scratch_v.resize(elems, 0.0);
                        }
                        pool.read_kv_range(
                            session,
                            local_idx,
                            0,
                            offset,
                            &mut scratch_k[..elems],
                            &mut scratch_v[..elems],
                        )
                        .map_err(|e| engine_err(e.to_string()))?;
                        let pk = Tensor::from_slice(
                            &scratch_k[..elems],
                            (1, cfg.n_kv_heads, offset, cfg.head_dim),
                            layer_dev,
                        )?;
                        let pv = Tensor::from_slice(
                            &scratch_v[..elems],
                            (1, cfg.n_kv_heads, offset, cfg.head_dim),
                            layer_dev,
                        )?;
                        Some((pk, pv))
                    } else {
                        None
                    }
                }
                Some(SessionLayerKv::TurboQuant(kv)) => {
                    let (mut pk, mut pv) = tq_kv_to_tensors(
                        &tq_codec,
                        &kv.0,
                        &kv.1,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                        layer_dev,
                    )?;
                    if let Some(kb) = layer.rotated_k_bias(cfg, rope_t, 0, offset)? {
                        pk = pk.add(&kb)?;
                    }
                    if let Some(vb) = layer.expanded_v_bias(cfg, offset)? {
                        pv = pv.add(&vb)?;
                    }
                    Some((pk, pv))
                }
                None => None,
            };
            let lora_ctx = adapter_id.map(|aid| (&self.lora_registry, aid, global_layer_idx));
            let (y, k_all, v_all, k_nobias_new, v_nobias_new) = if cfg
                .is_moe_layer(global_layer_idx as usize)
            {
                let (Some(ext), Some(splitter)) = (moe_ext.as_mut(), moe_splitter.as_mut()) else {
                    return Err(engine_err(format!(
                        "MoE layer {global_layer_idx} missing MoeCandleExtension"
                    )));
                };
                let geometry = moe_geometries
                    .iter()
                    .find(|g| g.layer_idx == global_layer_idx)
                    .cloned()
                    .unwrap_or_else(|| {
                        let expert_inter =
                            cfg.moe_intermediate_size.unwrap_or(cfg.intermediate_size);
                        let single_expert_bytes = (3usize
                            .saturating_mul(cfg.hidden_size)
                            .saturating_mul(expert_inter)
                            .saturating_mul(4))
                        .max(1) as u64;
                        protocol::moe::MoeLayerGeometry {
                            layer_idx: global_layer_idx,
                            num_experts: cfg.num_experts,
                            top_k: cfg.num_experts_per_tok,
                            num_shared_experts: cfg.num_shared_experts,
                            expert_intermediate_size: expert_inter,
                            hot_trunk_bytes: 0,
                            router_gate_bytes: 0,
                            shared_expert_bytes: 0,
                            single_expert_bytes,
                            routed_experts_total_bytes: single_expert_bytes
                                .saturating_mul(u64::from(cfg.num_experts)),
                            packed_3d_experts: false,
                        }
                    });
                let layer_split = if !layer_dev.is_cuda() {
                    crate::moe::LayerExpertSplit {
                        layer_idx: global_layer_idx,
                        hot_trunk_on_gpu: false,
                        gpu_resident_experts: 0..0,
                        cpu_ram_experts: 0..cfg.num_experts,
                        vram_bytes: 0,
                        ram_bytes: geometry.routed_experts_total_bytes,
                    }
                } else {
                    moe_plan
                        .and_then(|p| {
                            p.per_layer_splits
                                .iter()
                                .find(|s| s.layer_idx == global_layer_idx)
                                .cloned()
                        })
                        .unwrap_or(crate::moe::LayerExpertSplit {
                            layer_idx: global_layer_idx,
                            hot_trunk_on_gpu: true,
                            gpu_resident_experts: 0..cfg.num_experts,
                            cpu_ram_experts: 0..0,
                            vram_bytes: geometry.routed_experts_total_bytes,
                            ram_bytes: 0,
                        })
                };
                let mut moe_ctx = super::model::MoeForwardCtx {
                    source: source_ref,
                    ext,
                    splitter,
                    placement_policy: moe_placement_policy.as_mut(),
                    geometry,
                    layer_split,
                    offload_tel: &offload_tel_snap,
                    phase: moe_phase,
                    profile: &mut req_profile,
                };
                layer
                    .forward(
                        super::model::ForwardStep {
                            cfg,
                            rope_t,
                            x,
                            offset,
                            prev: prev_dense.as_ref(),
                            lora: lora_ctx,
                        },
                        Some(&mut moe_ctx),
                    )
                    .map_err(|err| match err {
                        super::CandleError::Tensor(t_err) => engine_err(format!(
                            "layer={global_layer_idx} op=moe_layer_forward device={layer_dev:?} input_device={:?}: {t_err}",
                            x.device()
                        )),
                        other => other,
                    })?
            } else {
                let layer_t0 = Instant::now();
                let out = layer
                        .forward(
                            super::model::ForwardStep {
                                cfg,
                                rope_t,
                                x,
                                offset,
                                prev: prev_dense.as_ref(),
                                lora: lora_ctx,
                            },
                            None,
                        )
                        .map_err(|err| match err {
                            super::CandleError::Tensor(t_err) => engine_err(format!(
                                "layer={global_layer_idx} op=dense_layer_forward device={layer_dev:?} input_device={:?}: {t_err}",
                                x.device()
                            )),
                            other => other,
                        })?;
                req_profile.attn_norm_ms += layer_t0.elapsed().as_secs_f64() * 1000.0;
                out
            };
            *x = y;

            if use_pool_kv {
                if let Some(pool) = kv_pool.as_mut() {
                    let k_new = k_all
                        .narrow(2, offset, t)?
                        .transpose(1, 2)?
                        .contiguous()?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    let v_new = v_all
                        .narrow(2, offset, t)?
                        .transpose(1, 2)?
                        .contiguous()?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    let tok_elems = cfg.n_kv_heads * cfg.head_dim;
                    for tok_off in 0..t {
                        let s = tok_off * tok_elems;
                        let e = s + tok_elems;
                        pool.append_token_kv(
                            session,
                            local_idx,
                            offset + tok_off,
                            &k_new[s..e],
                            &v_new[s..e],
                        )
                        .map_err(|err| engine_err(err.to_string()))?;
                    }
                }
                new_layers.push(Some(SessionLayerKv::PoolBacked));
            } else if use_tq {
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
                    let k_nb_all = match layer.rotated_k_bias(cfg, rope_t, 0, total_len)? {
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
            Ok(())
        };

        let mut updated_h2d: Option<(f32, u64)> = None;
        let mut step_gpu_prefetch_layers: u64 = 0;
        let mut step_cpu_ram_layers: u64 = 0;
        let mut step_h2d_bytes: u64 = 0;
        let mut step_h2d_ms: f64 = 0.0;
        let mut step_bounce_bytes: u64 = 0;

        let loop_res: CResult<()> = (|| {
            for (i, layer) in slice.layers.iter().enumerate() {
                run_one_layer(
                    i,
                    slice_start + i as u16,
                    layer,
                    &self.device,
                    &slice.rope,
                    &mut x,
                    &mut new_layers,
                    &mut full_tq_for_prefix,
                )?;
            }

            let gpu_layer_count = slice.layers.len();
            if !self.ram_staged_indices.is_empty() {
                let source_ref = self.source.as_ref();
                let profile = source_ref.memory_profile(cfg);
                let phase = InferencePhase::classify(t, offset > 0 && t > 1);
                let mut layer_targets: Vec<(u16, u64, OffloadExecTarget)> =
                    Vec::with_capacity(self.ram_staged_indices.len());
                for &layer_idx in &self.ram_staged_indices {
                    let layer_bytes = profile
                        .exact_layer_weight_bytes(layer_idx)
                        .unwrap_or(profile.per_layer_weight_bytes);
                    let target =
                        self.offload_scheduler
                            .decide(layer_idx, false, phase, layer_bytes, None);
                    layer_targets.push((layer_idx, layer_bytes, target));
                }

                let mut local_offset = gpu_layer_count;
                let mut cursor = 0usize;
                while cursor < layer_targets.len() {
                    let run_target = layer_targets[cursor].2;
                    let mut run_end = cursor + 1;
                    while run_end < layer_targets.len() && layer_targets[run_end].2 == run_target {
                        run_end += 1;
                    }
                    let run_slice = &layer_targets[cursor..run_end];
                    if run_target == OffloadExecTarget::ExecuteOnCpuRam {
                        let cpu_rope = self.cpu_rope.as_ref().ok_or_else(|| {
                            engine_err("missing CPU RoPE tables for ExecuteOnCpuRam")
                        })?;
                        step_bounce_bytes = step_bounce_bytes
                            .saturating_add((x.elem_count().saturating_mul(4)) as u64);
                        x = x.to_device(&Device::Cpu)?;
                        for &(layer_idx, _, _) in run_slice {
                            let layer = self.cpu_ram_layers.get(&layer_idx).ok_or_else(|| {
                                engine_err(format!("missing CPU-RAM cached layer {layer_idx}"))
                            })?;
                            run_one_layer(
                                local_offset,
                                layer_idx,
                                layer,
                                &Device::Cpu,
                                cpu_rope,
                                &mut x,
                                &mut new_layers,
                                &mut full_tq_for_prefix,
                            )?;
                            local_offset += 1;
                            step_cpu_ram_layers = step_cpu_ram_layers.saturating_add(1);
                        }
                        step_bounce_bytes = step_bounce_bytes
                            .saturating_add((x.elem_count().saturating_mul(4)) as u64);
                        x = x.to_device(&self.device)?;
                    } else {
                        let dev_ref = &self.device;
                        let pool = self.offload_pool.as_mut().ok_or_else(|| {
                            engine_err("missing offload buffer pool for RAM-staged layers")
                        })?;
                        let slot_cap = usize::try_from(profile.per_layer_weight_bytes.max(1))
                            .unwrap_or(usize::MAX);
                        let run_indices: Vec<u16> =
                            run_slice.iter().map(|&(idx, _, _)| idx).collect();
                        let run_bytes: u64 = run_slice
                            .iter()
                            .map(|&(_, b, _)| b)
                            .fold(0u64, u64::saturating_add);
                        pool.run_pipelined(
                            &run_indices,
                            &|layer_idx, slot| {
                                let mut tmp_loaded = Vec::new();
                                let layer = Slice::load_single_layer(
                                    cfg,
                                    source_ref,
                                    layer_idx as usize,
                                    dev_ref,
                                    &mut tmp_loaded,
                                )?;
                                slot.set_payload(
                                    layer_idx,
                                    slot_cap.min(slot.capacity_bytes()),
                                    layer,
                                )
                            },
                            |layer_idx, slot| {
                                let layer = slot.payload().ok_or_else(|| {
                                    engine_err(format!("staging slot missing layer {layer_idx}"))
                                })?;
                                run_one_layer(
                                    local_offset,
                                    layer_idx,
                                    layer,
                                    dev_ref,
                                    &slice.rope,
                                    &mut x,
                                    &mut new_layers,
                                    &mut full_tq_for_prefix,
                                )?;
                                local_offset += 1;
                                Ok(())
                            },
                        )?;
                        step_gpu_prefetch_layers =
                            step_gpu_prefetch_layers.saturating_add(run_indices.len() as u64);
                        step_h2d_bytes = step_h2d_bytes.saturating_add(run_bytes);
                        step_h2d_ms += f64::from(pool.last_step_h2d_ms());
                        updated_h2d = Some((pool.last_step_h2d_ms(), pool.total_h2d_transfers()));
                    }
                    cursor = run_end;
                }
            }
            Ok(())
        })();
        self.kv_pool = kv_pool;
        self.scratch_k = scratch_k;
        self.scratch_v = scratch_v;
        self.moe_ext = moe_ext;
        self.moe_splitter = moe_splitter;
        self.moe_placement_policy = moe_placement_policy;
        loop_res?;

        let output = match &slice.head {
            Some(head) => {
                let head_t0_ns = crate::telemetry::Clock::now_nanos(&phase_clock);
                match head.forward_with_mode(&x, cfg.rms_eps as f32, logits_mode, MAX_LOGIT_ROWS)? {
                    Some((logits, rows)) => {
                        let head_ns = phase_timer.span_elapsed_ns(head_t0_ns);
                        phase_timer.record_head_lm(head_ns);
                        req_profile.embed_head_ms += head_ns as f64 / 1_000_000.0;

                        let wire_t0_ns = crate::telemetry::Clock::now_nanos(&phase_clock);
                        let payload = tensor_to_wire_payload(
                            &logits,
                            WireDType::F32,
                            (offset + t - rows) as u32,
                        )?;
                        phase_timer.record_wire_out(phase_timer.span_elapsed_ns(wire_t0_ns));
                        payload
                    }
                    None => TensorPayload::new(
                        vec![1, 0, 0],
                        protocol::DataType::Fp32,
                        bytes::Bytes::new(),
                    ),
                }
            }
            None => {
                let wire_t0_ns = crate::telemetry::Clock::now_nanos(&phase_clock);
                let payload = tensor_to_wire_payload(&x, target_wire_dtype, offset as u32)?;
                phase_timer.record_wire_out(phase_timer.span_elapsed_ns(wire_t0_ns));
                payload
            }
        };
        let kv_commit_t0_ns = crate::telemetry::Clock::now_nanos(&phase_clock);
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
        if use_pool_kv {
            if let Some(pool) = self.kv_pool.as_mut() {
                pool.commit_session_len(session, committed_len)
                    .map_err(|e| engine_err(e.to_string()))?;
            }
        }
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
        phase_timer.record_kv_commit(phase_timer.span_elapsed_ns(kv_commit_t0_ns));

        let ms_to_ns = |ms: f64| -> u64 {
            if ms.is_finite() && ms > 0.0 {
                (ms * 1_000_000.0).round() as u64
            } else {
                0
            }
        };
        phase_timer.record_kv_attn(ms_to_ns(req_profile.kv_attn_ms));
        phase_timer.record_router_gate(ms_to_ns(req_profile.moe_router_ms));
        let cpu_excl_ns = ms_to_ns(req_profile.moe_cpu_compute_exclusive_ms);
        let gpu_excl_ns = ms_to_ns(req_profile.moe_gpu_compute_exclusive_ms);
        let gguf_ns = ms_to_ns(req_profile.gguf_load_ms);
        let h2d_ns = ms_to_ns(req_profile.h2d_ms);
        let d2h_ns = ms_to_ns(req_profile.d2h_ms);
        phase_timer.record_expert_exec(
            crate::moe::ExpertExecBranch::CpuRam,
            cpu_excl_ns.saturating_add(gguf_ns),
            gguf_ns,
            0,
            0,
        );
        phase_timer.record_expert_exec(
            crate::moe::ExpertExecBranch::ResidentGpu,
            gpu_excl_ns.saturating_add(h2d_ns).saturating_add(d2h_ns),
            0,
            h2d_ns,
            d2h_ns,
        );
        let phase_metrics = phase_timer.finalize_now();
        self.last_phase_metrics = Some(phase_metrics);

        if self.cfg.is_moe()
            && self
                .range
                .is_some_and(|r| (r.start..r.end).any(|idx| self.cfg.is_moe_layer(idx as usize)))
        {
            if let Some(ext) = self.moe_ext.as_mut() {
                ext.record_phase_metrics(&phase_metrics);
            }
            let total_req_ms = embed_t0.elapsed().as_secs_f64() * 1000.0;
            let gpu_stats = self.gpu_expert_pool_stats().unwrap_or_default();
            let gpu_cache_mb = gpu_stats.used_bytes as f64 / (1024.0 * 1024.0);
            if std::env::var_os("HARMONY_PROFILE_MOE").is_some() {
                tracing::info!(
                    session,
                    seq_offset = offset,
                    tokens = t,
                    total_ms = total_req_ms,
                    attn_norm_ms = req_profile.attn_norm_ms,
                    kv_attn_ms = phase_metrics.kv_attn_ms,
                    moe_router_ms = req_profile.moe_router_ms,
                    moe_gpu_expert_ms = req_profile.moe_gpu_expert_ms,
                    moe_cpu_expert_ms = req_profile.moe_cpu_expert_ms,
                    moe_gpu_compute_exclusive_ms = phase_metrics.moe_gpu_expert_compute_ms,
                    moe_cpu_compute_exclusive_ms = phase_metrics.moe_cpu_expert_compute_ms,
                    gguf_load_ms = req_profile.gguf_load_ms,
                    h2d_ms = req_profile.h2d_ms,
                    d2h_ms = req_profile.d2h_ms,
                    embed_head_ms = req_profile.embed_head_ms,
                    embed_or_wire_in_ms = phase_metrics.embed_or_wire_in_ms,
                    lm_head_ms = phase_metrics.head_lm_ms,
                    kv_commit_ms = phase_metrics.kv_commit_ms,
                    wire_out_ms = phase_metrics.wire_out_ms,
                    unaccounted_ms = phase_metrics.unaccounted_ms,
                    cache_hits = req_profile.expert_cache_hits,
                    cache_misses = req_profile.expert_cache_misses,
                    cache_evictions = req_profile.expert_cache_evictions,
                    gpu_cache_hits = gpu_stats.hits,
                    gpu_cache_misses = gpu_stats.misses,
                    gpu_cache_evictions = gpu_stats.evictions,
                    gpu_cache_mb,
                    oom_recoveries = req_profile.oom_recoveries,
                    "MoE forward phase breakdown"
                );
            } else {
                tracing::debug!(
                    session,
                    seq_offset = offset,
                    tokens = t,
                    total_ms = total_req_ms,
                    attn_norm_ms = req_profile.attn_norm_ms,
                    kv_attn_ms = phase_metrics.kv_attn_ms,
                    moe_router_ms = req_profile.moe_router_ms,
                    moe_gpu_expert_ms = req_profile.moe_gpu_expert_ms,
                    moe_cpu_expert_ms = req_profile.moe_cpu_expert_ms,
                    moe_gpu_compute_exclusive_ms = phase_metrics.moe_gpu_expert_compute_ms,
                    moe_cpu_compute_exclusive_ms = phase_metrics.moe_cpu_expert_compute_ms,
                    gguf_load_ms = req_profile.gguf_load_ms,
                    h2d_ms = req_profile.h2d_ms,
                    d2h_ms = req_profile.d2h_ms,
                    embed_head_ms = req_profile.embed_head_ms,
                    embed_or_wire_in_ms = phase_metrics.embed_or_wire_in_ms,
                    lm_head_ms = phase_metrics.head_lm_ms,
                    kv_commit_ms = phase_metrics.kv_commit_ms,
                    wire_out_ms = phase_metrics.wire_out_ms,
                    unaccounted_ms = phase_metrics.unaccounted_ms,
                    cache_hits = req_profile.expert_cache_hits,
                    cache_misses = req_profile.expert_cache_misses,
                    cache_evictions = req_profile.expert_cache_evictions,
                    gpu_cache_hits = gpu_stats.hits,
                    gpu_cache_misses = gpu_stats.misses,
                    gpu_cache_evictions = gpu_stats.evictions,
                    gpu_cache_mb,
                    oom_recoveries = req_profile.oom_recoveries,
                    "MoE forward phase breakdown"
                );
            }
        }
        if let Some((last_ms, total_transfers)) = updated_h2d {
            self.offload_telemetry.last_step_h2d_ms = last_ms;
            self.offload_telemetry.total_h2d_transfers = total_transfers;
        }
        self.offload_telemetry.offload_prefill_gpu_prefetch_layers = self
            .offload_telemetry
            .offload_prefill_gpu_prefetch_layers
            .saturating_add(step_gpu_prefetch_layers);
        self.offload_telemetry.offload_decode_cpu_ram_layers = self
            .offload_telemetry
            .offload_decode_cpu_ram_layers
            .saturating_add(step_cpu_ram_layers);
        self.offload_telemetry.offload_h2d_bytes = self
            .offload_telemetry
            .offload_h2d_bytes
            .saturating_add(step_h2d_bytes);
        self.offload_telemetry.offload_h2d_ms += step_h2d_ms;
        self.offload_telemetry.offload_activation_bounce_bytes = self
            .offload_telemetry
            .offload_activation_bounce_bytes
            .saturating_add(step_bounce_bytes);
        self.offload_telemetry.offload_phase_switches = self.offload_scheduler.phase_switches();
        self.offload_telemetry.offload_mode = self.offload_mode;
        Ok(output)
    }

    pub(super) fn evict(&mut self, session: u64, before: usize) -> CResult<()> {
        if before == 0 {
            self.sessions.remove(&session);
            self.spilled_sessions.remove(&session);
            if let Some(pool) = self.kv_pool.as_mut() {
                pool.evict_session(session);
            }
            if self.sessions.is_empty() {
                if let Some(pool) = self.offload_pool.as_mut() {
                    pool.clear_all();
                }
            }
            return Ok(());
        }
        self.promote_spilled_session(session);
        if let Some(pool) = self.kv_pool.as_mut() {
            pool.truncate_to(session, before)
                .map_err(|e| engine_err(e.to_string()))?;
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
                SessionLayerKv::PoolBacked => {}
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
        if let Some(pool) = self.kv_pool.as_ref() {
            let st = pool.stats();
            stored_bytes = stored_bytes.saturating_add(st.active_used_bytes);
            fp16_equivalent_bytes =
                fp16_equivalent_bytes.saturating_add(st.active_fp16_equivalent_bytes);
        }
        for cache in self.sessions.values().chain(self.spilled_sessions.values()) {
            let has_non_pool = cache
                .layers
                .iter()
                .flatten()
                .any(|l| !matches!(l, SessionLayerKv::PoolBacked));
            if has_non_pool {
                let num_layers = cache.layers.iter().filter(|l| l.is_some()).count();
                fp16_equivalent_bytes += (cache.len * kv_elems_per_tok * 2 * num_layers) as u64;
            }
            for layer in cache.layers.iter().flatten() {
                match layer {
                    SessionLayerKv::Dense(_, _) => {
                        stored_bytes += (cache.len * kv_elems_per_tok * 2) as u64;
                    }
                    SessionLayerKv::TurboQuant(kv) => {
                        stored_bytes += (kv.0.wire_bytes() + kv.1.wire_bytes()) as u64;
                    }
                    SessionLayerKv::PoolBacked => {}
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
                SessionLayerKv::PoolBacked => {
                    return Ok(None);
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
        let logits = exit_head
            .lm_head
            .forward_with_context(&normed, "op=exit_head")?;
        let logits_row = logits.flatten_all()?.to_vec1::<f32>()?;
        Ok(gate.evaluate(&logits_row, exited_at_layer, total_layers, threshold))
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        if let Some(pool) = self.kv_pool.as_mut() {
            pool.clear();
        }
        self.scratch_k.zeroize();
        self.scratch_v.zeroize();
        self.sessions.clear();
        self.spilled_sessions.clear();
    }
}
