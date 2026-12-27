//! `IsoMoE`-style deterministic routing-order merge, dual micro-batch coordinator,
//! and `M2`/`M5` KV rollback compatibility (`M7.3`).

use crate::kv_pool::KvCachePool;
use crate::moe::{ExpertExecBranch, ExpertSplitDecision, MoeError};
use crate::offload::{InferencePhase, OffloadBufferPool, StagingSlot};
use protocol::moe::MoeLayerGeometry;
use zeroize::Zeroize;

/// Default maximum merge scratch buffer budget per layer (64 MiB).
pub const DEFAULT_MAX_MERGE_SCRATCH_BYTES: usize = 64 * 1024 * 1024;

/// Single routed-expert output contribution produced by any [`ExpertExecBranch`].
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertContribution {
    /// Token index within the current micro-batch or sequence chunk.
    pub token_idx: usize,
    /// Canonical top-k router rank (`0..top_k`) assigned by the router gate.
    pub router_rank: u16,
    /// Routed expert index (`0..geometry.num_experts`).
    pub expert_id: u16,
    /// Execution branch that produced this contribution.
    pub branch: ExpertExecBranch,
    /// Router softmax weight (finite, non-negative).
    pub weight: f32,
    /// Output hidden vector of length `hidden_dim`.
    pub output: Vec<f32>,
}

impl Drop for ExpertContribution {
    fn drop(&mut self) {
        self.output.zeroize();
    }
}

/// Contiguous token slice `[start_token..end_token)` for dual micro-batch execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MicroBatchRange {
    /// Zero-based micro-batch index (`0` or `1`).
    pub batch_idx: usize,
    /// Inclusive start token index.
    pub start_token: usize,
    /// Exclusive end token index.
    pub end_token: usize,
}

impl MicroBatchRange {
    /// Number of tokens in this micro-batch.
    pub fn len(&self) -> usize {
        self.end_token.saturating_sub(self.start_token)
    }

    /// Returns `true` if this micro-batch contains zero tokens.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Pre-allocated, zeroized-on-drop accumulator that merges expert outputs strictly in
/// canonical routing order `(token_idx, router_rank, expert_id)`.
///
/// Note: `zeroize` wipes user-space heap buffers; OS-level `mlock` page pinning is separate.
pub struct ExpertOutputAccumulator {
    layer_idx: u16,
    max_tokens: usize,
    hidden_dim: usize,
    num_experts: u16,
    top_k: u16,
    max_contributions: usize,
    merged_scratch: Vec<f32>,
    weight_sums: Vec<f32>,
    token_counts: Vec<u16>,
    contributions: Vec<ExpertContribution>,
}

impl ExpertOutputAccumulator {
    /// Allocate a fixed-capacity accumulator bounded by `max_scratch_bytes`.
    pub fn new(
        geometry: &MoeLayerGeometry,
        max_tokens: usize,
        hidden_dim: usize,
        max_scratch_bytes: usize,
    ) -> Result<Self, MoeError> {
        geometry.validate()?;
        if max_tokens == 0 || hidden_dim == 0 {
            return Err(MoeError::Execution(
                "max_tokens and hidden_dim must be non-zero".to_string(),
            ));
        }
        let scratch_len = max_tokens
            .checked_mul(hidden_dim)
            .ok_or_else(|| MoeError::Budget("merge scratch length overflows usize".to_string()))?;
        let scratch_bytes = scratch_len
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| MoeError::Budget("merge scratch bytes overflow usize".to_string()))?;
        if scratch_bytes > max_scratch_bytes {
            return Err(MoeError::Budget(format!(
                "merge scratch ({scratch_bytes} bytes) exceeds max_scratch_bytes ({max_scratch_bytes} bytes)"
            )));
        }
        let max_contributions = max_tokens
            .checked_mul(geometry.top_k.max(1) as usize)
            .ok_or_else(|| MoeError::Budget("max_contributions overflows usize".to_string()))?;

        Ok(Self {
            layer_idx: geometry.layer_idx,
            max_tokens,
            hidden_dim,
            num_experts: geometry.num_experts,
            top_k: geometry.top_k,
            max_contributions,
            merged_scratch: vec![0.0f32; scratch_len],
            weight_sums: vec![0.0f32; max_tokens],
            token_counts: vec![0u16; max_tokens],
            contributions: Vec::with_capacity(max_contributions),
        })
    }

    /// Zero-based decoder layer index.
    pub fn layer_idx(&self) -> u16 {
        self.layer_idx
    }

    /// Maximum tokens this pre-allocated accumulator can hold.
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// Hidden dimension per token output vector.
    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    /// Number of staged expert contributions currently buffered.
    pub fn contribution_count(&self) -> usize {
        self.contributions.len()
    }

    /// Backing scratch buffer pointer (invariant across resets/reuses).
    pub fn scratch_buffer_ptr(&self) -> usize {
        self.merged_scratch.as_ptr() as usize
    }

    /// Read-only slice of the pre-allocated merge scratch buffer.
    pub fn scratch_slice(&self) -> &[f32] {
        &self.merged_scratch
    }

    /// Returns `true` iff every element of `merged_scratch` and `weight_sums` is zero.
    pub fn is_scratch_zeroed(&self) -> bool {
        self.merged_scratch.iter().all(|&v| v == 0.0) && self.weight_sums.iter().all(|&v| v == 0.0)
    }

    /// Validate and stage a single routed-expert contribution without reallocating.
    pub fn push(&mut self, contribution: ExpertContribution) -> Result<(), MoeError> {
        if contribution.token_idx >= self.max_tokens {
            return Err(MoeError::InvalidRouting {
                layer_idx: self.layer_idx,
                token_idx: contribution.token_idx,
                reason: format!(
                    "token_idx {} >= max_tokens {}",
                    contribution.token_idx, self.max_tokens
                ),
            });
        }
        if contribution.expert_id >= self.num_experts {
            return Err(MoeError::InvalidRouting {
                layer_idx: self.layer_idx,
                token_idx: contribution.token_idx,
                reason: format!(
                    "expert_id {} >= num_experts {}",
                    contribution.expert_id, self.num_experts
                ),
            });
        }
        if contribution.router_rank >= self.top_k {
            return Err(MoeError::InvalidRouting {
                layer_idx: self.layer_idx,
                token_idx: contribution.token_idx,
                reason: format!(
                    "router_rank {} >= top_k {}",
                    contribution.router_rank, self.top_k
                ),
            });
        }
        if !contribution.weight.is_finite() || contribution.weight < 0.0 {
            return Err(MoeError::InvalidRouting {
                layer_idx: self.layer_idx,
                token_idx: contribution.token_idx,
                reason: format!("invalid router weight {}", contribution.weight),
            });
        }
        if contribution.output.len() != self.hidden_dim {
            return Err(MoeError::InvalidRouting {
                layer_idx: self.layer_idx,
                token_idx: contribution.token_idx,
                reason: format!(
                    "output len {} != hidden_dim {}",
                    contribution.output.len(),
                    self.hidden_dim
                ),
            });
        }
        if contribution.output.iter().any(|v| !v.is_finite()) {
            return Err(MoeError::InvalidRouting {
                layer_idx: self.layer_idx,
                token_idx: contribution.token_idx,
                reason: "non-finite element in expert output".to_string(),
            });
        }
        if self.contributions.len() >= self.max_contributions {
            return Err(MoeError::Budget(format!(
                "contribution count exceeds fixed capacity {}",
                self.max_contributions
            )));
        }
        for existing in self
            .contributions
            .iter()
            .filter(|c| c.token_idx == contribution.token_idx)
        {
            if existing.expert_id == contribution.expert_id {
                return Err(MoeError::InvalidRouting {
                    layer_idx: self.layer_idx,
                    token_idx: contribution.token_idx,
                    reason: format!("duplicate expert_id {}", contribution.expert_id),
                });
            }
            if existing.router_rank == contribution.router_rank {
                return Err(MoeError::InvalidRouting {
                    layer_idx: self.layer_idx,
                    token_idx: contribution.token_idx,
                    reason: format!("duplicate router_rank {}", contribution.router_rank),
                });
            }
        }
        self.contributions.push(contribution);
        Ok(())
    }

    /// Sort all staged contributions in canonical `(token_idx, router_rank, expert_id)` order,
    /// normalize per-token weights, and return the merged `[num_tokens * hidden_dim]` output.
    pub fn finalize(&mut self, num_tokens: usize) -> Result<Vec<f32>, MoeError> {
        if num_tokens == 0 || num_tokens > self.max_tokens {
            return Err(MoeError::InvalidRouting {
                layer_idx: self.layer_idx,
                token_idx: num_tokens,
                reason: format!(
                    "num_tokens {num_tokens} out of bounds (1..={})",
                    self.max_tokens
                ),
            });
        }
        if self.contributions.is_empty() {
            return Err(MoeError::InvalidRouting {
                layer_idx: self.layer_idx,
                token_idx: 0,
                reason: "empty contribution set".to_string(),
            });
        }

        self.zeroize_scratch();

        self.contributions
            .sort_unstable_by_key(|c| (c.token_idx, c.router_rank, c.expert_id));

        for c in &self.contributions {
            if c.token_idx >= num_tokens {
                return Err(MoeError::InvalidRouting {
                    layer_idx: self.layer_idx,
                    token_idx: c.token_idx,
                    reason: format!(
                        "contribution token_idx {} >= num_tokens {num_tokens}",
                        c.token_idx
                    ),
                });
            }
            self.weight_sums[c.token_idx] += c.weight;
            self.token_counts[c.token_idx] = self.token_counts[c.token_idx].saturating_add(1);
        }

        for t in 0..num_tokens {
            if self.token_counts[t] == 0
                || !self.weight_sums[t].is_finite()
                || self.weight_sums[t] <= 0.0
            {
                return Err(MoeError::InvalidRouting {
                    layer_idx: self.layer_idx,
                    token_idx: t,
                    reason: format!(
                        "zero or invalid weight sum ({}) for token {t}",
                        self.weight_sums[t]
                    ),
                });
            }
        }

        for c in &self.contributions {
            let norm_w = c.weight / self.weight_sums[c.token_idx];
            let base = c.token_idx * self.hidden_dim;
            for d in 0..self.hidden_dim {
                self.merged_scratch[base + d] += norm_w * c.output[d];
            }
        }

        Ok(self.merged_scratch[..num_tokens * self.hidden_dim].to_vec())
    }

    /// Discard and zeroize all contributions and scratch state for `token_idx >= target_token_idx`.
    pub fn truncate_to(&mut self, target_token_idx: usize) {
        self.contributions
            .retain(|c| c.token_idx < target_token_idx);
        if target_token_idx < self.max_tokens {
            self.merged_scratch[target_token_idx * self.hidden_dim..].zeroize();
            self.weight_sums[target_token_idx..].zeroize();
            self.token_counts[target_token_idx..].zeroize();
        }
    }

    /// Clear all staged contributions and zeroize scratch buffers without reallocating.
    pub fn reset(&mut self) {
        self.zeroize_scratch();
        self.contributions.clear();
    }

    /// Consume the accumulator, run the same zeroization executed on `Drop`, and verify all zeros.
    pub fn drop_and_verify_zeroized(mut self) -> bool {
        self.zeroize_scratch();
        self.contributions.clear();
        self.is_scratch_zeroed()
    }

    fn zeroize_scratch(&mut self) {
        self.merged_scratch.as_mut_slice().zeroize();
        self.weight_sums.as_mut_slice().zeroize();
        self.token_counts.as_mut_slice().zeroize();
    }
}

impl Drop for ExpertOutputAccumulator {
    fn drop(&mut self) {
        self.zeroize_scratch();
        self.contributions.clear();
    }
}

/// Stateless helper that merges `contributions` in canonical routing order.
pub fn merge_expert_outputs(
    geometry: &MoeLayerGeometry,
    num_tokens: usize,
    hidden_dim: usize,
    max_scratch_bytes: usize,
    contributions: Vec<ExpertContribution>,
) -> Result<Vec<f32>, MoeError> {
    let mut acc =
        ExpertOutputAccumulator::new(geometry, num_tokens, hidden_dim, max_scratch_bytes)?;
    for c in contributions {
        acc.push(c)?;
    }
    acc.finalize(num_tokens)
}

type StageExpertFn<'a> =
    &'a (dyn Fn(u16, &mut StagingSlot<Vec<u8>>) -> Result<(), MoeError> + Sync);
type RunBranchFn<'a> = &'a mut dyn FnMut(
    &MicroBatchRange,
    ExpertExecBranch,
    &[u16],
) -> Result<Vec<ExpertContribution>, MoeError>;

/// Per-device dual micro-batch MoE coordinator backed by `M6`'s [`OffloadBufferPool`].
pub struct DualMicroBatchCoordinator {
    device_id: String,
    offload_pool: OffloadBufferPool<Vec<u8>>,
    accumulator: ExpertOutputAccumulator,
}

impl DualMicroBatchCoordinator {
    /// Construct a strictly per-device coordinator with `ring_slots` (`2..=MAX_STAGING_RING_SLOTS`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device_id: impl Into<String>,
        geometry: &MoeLayerGeometry,
        max_tokens: usize,
        hidden_dim: usize,
        ring_slots: usize,
        slot_capacity_bytes: usize,
        max_staging_bytes: usize,
        max_scratch_bytes: usize,
    ) -> Result<Self, MoeError> {
        let offload_pool =
            OffloadBufferPool::with_ring_slots(ring_slots, slot_capacity_bytes, max_staging_bytes)
                .map_err(|e| MoeError::Budget(e.to_string()))?;
        let accumulator =
            ExpertOutputAccumulator::new(geometry, max_tokens, hidden_dim, max_scratch_bytes)?;
        Ok(Self {
            device_id: device_id.into(),
            offload_pool,
            accumulator,
        })
    }

    /// Identifier of the device / slice that owns this coordinator.
    pub fn device_id(&self) -> &str {
        &self.device_id
    }

    /// Number of temporal DMA staging slots in this device's ring (`>= 2`).
    pub fn ring_slots(&self) -> usize {
        self.offload_pool.ring_slots()
    }

    /// Backing buffer pointers of the per-device DMA staging ring.
    pub fn slot_buffer_ptrs(&self) -> Vec<usize> {
        self.offload_pool.slot_buffer_ptrs()
    }

    /// Number of pool slot allocations performed at startup.
    pub fn pool_allocations(&self) -> u64 {
        self.offload_pool.allocations_count()
    }

    /// Total H2D transfers executed on this device's staging ring.
    pub fn total_h2d_transfers(&self) -> u64 {
        self.offload_pool.total_h2d_transfers()
    }

    /// Borrow the underlying [`ExpertOutputAccumulator`].
    pub fn accumulator(&self) -> &ExpertOutputAccumulator {
        &self.accumulator
    }

    /// Mutably borrow the underlying [`ExpertOutputAccumulator`].
    pub fn accumulator_mut(&mut self) -> &mut ExpertOutputAccumulator {
        &mut self.accumulator
    }

    /// Split `phase` into dual micro-batches for prefill/verify overlap, bypassing split for `Decode`.
    pub fn split_micro_batches(phase: InferencePhase) -> Vec<MicroBatchRange> {
        let tokens = phase.tokens();
        if matches!(phase, InferencePhase::Decode) || tokens <= 1 {
            return vec![MicroBatchRange {
                batch_idx: 0,
                start_token: 0,
                end_token: 1,
            }];
        }
        let mid = tokens.div_ceil(2);
        vec![
            MicroBatchRange {
                batch_idx: 0,
                start_token: 0,
                end_token: mid,
            },
            MicroBatchRange {
                batch_idx: 1,
                start_token: mid,
                end_token: tokens,
            },
        ]
    }

    /// Execute one MoE layer step across dual micro-batches and merge in canonical routing order.
    ///
    /// Dense layers (`!geometry.is_moe_layer()`) return an empty vector with zero overhead.
    pub fn execute_layer_step<S, R>(
        &mut self,
        geometry: &MoeLayerGeometry,
        decision: &ExpertSplitDecision,
        stage_expert_fn: &S,
        mut run_branch_fn: R,
    ) -> Result<Vec<f32>, MoeError>
    where
        S: Fn(u16, &mut StagingSlot<Vec<u8>>) -> Result<(), MoeError> + Sync,
        R: FnMut(
            &MicroBatchRange,
            ExpertExecBranch,
            &[u16],
        ) -> Result<Vec<ExpertContribution>, MoeError>,
    {
        self.execute_layer_step_dyn(geometry, decision, stage_expert_fn, &mut run_branch_fn)
    }

    fn execute_layer_step_dyn(
        &mut self,
        geometry: &MoeLayerGeometry,
        decision: &ExpertSplitDecision,
        stage_expert_fn: StageExpertFn<'_>,
        run_branch_fn: RunBranchFn<'_>,
    ) -> Result<Vec<f32>, MoeError> {
        geometry.validate()?;
        if !geometry.is_moe_layer() {
            return Ok(Vec::new());
        }
        if decision.layer_idx != geometry.layer_idx {
            return Err(MoeError::Execution(format!(
                "layer_idx mismatch: geometry={}, decision={}",
                geometry.layer_idx, decision.layer_idx
            )));
        }

        self.accumulator.reset();
        let batches = Self::split_micro_batches(decision.phase);

        for mb in &batches {
            if !decision.gpu_pcie_prefetch_experts.is_empty() {
                let mut staged_contribs = Vec::new();
                self.offload_pool
                    .run_pipelined(
                        &decision.gpu_pcie_prefetch_experts,
                        &|exp_id, slot| {
                            stage_expert_fn(exp_id, slot)
                                .map_err(|e| crate::candle_backend::engine_err(e.to_string()))
                        },
                        |exp_id, _slot| {
                            let items =
                                run_branch_fn(mb, ExpertExecBranch::GpuPciePrefetch, &[exp_id])
                                    .map_err(|e| {
                                        crate::candle_backend::engine_err(e.to_string())
                                    })?;
                            staged_contribs.extend(items);
                            Ok(())
                        },
                    )
                    .map_err(|e| MoeError::Execution(e.to_string()))?;
                for c in staged_contribs {
                    self.accumulator.push(c)?;
                }
            }

            for (branch, experts) in [
                (
                    ExpertExecBranch::ResidentGpu,
                    &decision.resident_gpu_experts,
                ),
                (ExpertExecBranch::CpuRam, &decision.cpu_ram_experts),
                (ExpertExecBranch::RemotePeer, &decision.remote_peer_experts),
            ] {
                if !experts.is_empty() {
                    let items = run_branch_fn(mb, branch, experts)?;
                    for c in items {
                        self.accumulator.push(c)?;
                    }
                }
            }
        }

        self.accumulator.finalize(decision.phase.tokens())
    }

    /// Roll back KV cache via `M2` [`KvCachePool::truncate_to`] and zeroize discarded MoE state.
    pub fn rollback_verify_step(
        &mut self,
        kv_pool: &mut KvCachePool,
        session_id: u64,
        target_pos: usize,
        batch_start_pos: usize,
    ) -> Result<(), MoeError> {
        kv_pool
            .truncate_to(session_id, target_pos)
            .map_err(|e| MoeError::Execution(e.to_string()))?;
        let keep_tokens = target_pos.saturating_sub(batch_start_pos);
        self.accumulator.truncate_to(keep_tokens);
        self.offload_pool.clear_all();
        Ok(())
    }
}
