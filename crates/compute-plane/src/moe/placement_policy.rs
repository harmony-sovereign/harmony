//! VRAM-first adaptive MoE expert placement policy (`C2`).
//!
//! Defines [`ExpertPlacementPolicy`], [`VramFirstAdaptivePolicy`],
//! [`LegacyStaticSplitPolicy`], and opt-in [`plan_prewarm_experts`].

use crate::moe::vram_cache::{ExpertCacheView, ExpertKey};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::str::FromStr;

/// Operator-selectable VRAM expert caching policy (`--moe-vram-policy`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MoeVramPolicyKind {
    /// Adaptive VRAM-first LRU/EWMA promotion with hysteresis and non-polluting prefill.
    #[default]
    Adaptive,
    /// Legacy static `0..K` expert cutoff policy for A/B benchmarking.
    Legacy,
}

impl fmt::Display for MoeVramPolicyKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Adaptive => f.write_str("adaptive"),
            Self::Legacy => f.write_str("legacy"),
        }
    }
}

impl FromStr for MoeVramPolicyKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "adaptive" => Ok(Self::Adaptive),
            "legacy" => Ok(Self::Legacy),
            other => Err(format!(
                "invalid MoE VRAM policy '{other}' (expected adaptive or legacy)"
            )),
        }
    }
}

/// Execution branch selected by [`ExpertPlacementPolicy`] for a single routed expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepExpertBranch {
    /// Already resident in [`crate::moe::vram_cache::BoundedGpuExpertPool`].
    GpuResident,
    /// Miss on decode that should be promoted into [`crate::moe::vram_cache::BoundedGpuExpertPool`].
    GpuPromote,
    /// Multi-token prefill miss executed via bounded transient scratch without polluting the pool.
    GpuTransientScratch,
    /// Executed on host CPU RAM.
    CpuRam,
}

/// Per-expert placement decision in a [`StepPlacementPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertDecision {
    pub expert_idx: u16,
    pub branch: StepExpertBranch,
}

/// Placement plan produced for one MoE layer forward step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepPlacementPlan {
    pub layer_idx: u16,
    pub decisions: Vec<ExpertDecision>,
    pub promote_experts: Vec<u16>,
    pub transient_scratch_experts: Vec<u16>,
    pub cpu_experts: Vec<u16>,
    pub resident_hits: usize,
}

impl StepPlacementPlan {
    /// Look up the [`StepExpertBranch`] assigned to `expert_idx`.
    pub fn branch_of(&self, expert_idx: u16) -> Option<StepExpertBranch> {
        self.decisions
            .iter()
            .find(|d| d.expert_idx == expert_idx)
            .map(|d| d.branch)
    }
}

/// Immutable per-layer step context passed to [`ExpertPlacementPolicy::decide_step`].
#[derive(Debug, Clone)]
pub struct ExpertStepContext<'a> {
    pub layer_idx: u16,
    pub num_experts: u16,
    pub seq_len: usize,
    pub routed_experts: &'a [u16],
    pub single_expert_bytes: u64,
    pub legacy_resident_cutoff: u16,
}

/// Policy trait deciding how routed experts in a single layer step execute and promote.
pub trait ExpertPlacementPolicy: Send + Sync {
    /// Human-readable policy name (`"adaptive"` or `"legacy"`).
    fn name(&self) -> &'static str;

    /// Compute the [`StepPlacementPlan`] for the current layer step.
    fn decide_step(
        &mut self,
        ctx: &ExpertStepContext<'_>,
        cache: &dyn ExpertCacheView,
    ) -> StepPlacementPlan;
}

/// Configuration parameters for [`VramFirstAdaptivePolicy`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VramFirstAdaptiveConfig {
    /// Sequence length threshold at or above which a step is treated as multi-token prefill.
    pub prefill_threshold: usize,
    /// Maximum number of new promotions per layer per decode step.
    pub max_promotions_per_layer_step: usize,
    /// Minimum EWMA score required to promote when free space is available (0.0 = eager fill).
    pub min_promotion_ewma: f64,
    /// Multiplicative hysteresis ratio over LRU victim EWMA required to evict & promote when full.
    pub hysteresis_ratio: f64,
    /// Number of steps an evicted or promoted expert remains in cooldown before re-eviction/re-promotion.
    pub cooldown_steps: u64,
    /// EWMA decay factor `alpha` in `(0.0, 1.0]`.
    pub ewma_decay: f64,
    /// Free-byte reserve kept during prefill before allowing any permanent promotion.
    pub prefill_scratch_reserve_bytes: u64,
}

impl Default for VramFirstAdaptiveConfig {
    fn default() -> Self {
        Self {
            prefill_threshold: 16,
            max_promotions_per_layer_step: 2,
            min_promotion_ewma: 0.0,
            hysteresis_ratio: 1.25,
            cooldown_steps: 16,
            ewma_decay: 0.25,
            prefill_scratch_reserve_bytes: 64 * 1024 * 1024,
        }
    }
}

/// VRAM-first adaptive MoE placement policy with EWMA hotness, hysteresis, and cooldown.
#[derive(Debug)]
pub struct VramFirstAdaptivePolicy {
    config: VramFirstAdaptiveConfig,
    step_counter: u64,
    ewma_scores: HashMap<ExpertKey, f64>,
    cooldown_until_step: HashMap<ExpertKey, u64>,
}

impl VramFirstAdaptivePolicy {
    /// Construct a new [`VramFirstAdaptivePolicy`] with the given configuration.
    pub fn new(config: VramFirstAdaptiveConfig) -> Self {
        Self {
            config,
            step_counter: 0,
            ewma_scores: HashMap::new(),
            cooldown_until_step: HashMap::new(),
        }
    }

    /// Return the current EWMA hotness score for `(layer_idx, expert_idx)`.
    pub fn ewma_score(&self, layer_idx: u16, expert_idx: u16) -> f64 {
        self.ewma_scores
            .get(&ExpertKey::new(layer_idx, expert_idx))
            .copied()
            .unwrap_or(0.0)
    }

    /// Record that `victim` was evicted so it enters cooldown.
    pub fn notify_evicted(&mut self, victim: ExpertKey) {
        self.cooldown_until_step.insert(
            victim,
            self.step_counter.saturating_add(self.config.cooldown_steps),
        );
    }

    fn in_cooldown(&self, key: ExpertKey) -> bool {
        self.cooldown_until_step
            .get(&key)
            .is_some_and(|&until| self.step_counter < until)
    }
}

impl ExpertPlacementPolicy for VramFirstAdaptivePolicy {
    fn name(&self) -> &'static str {
        "adaptive"
    }

    fn decide_step(
        &mut self,
        ctx: &ExpertStepContext<'_>,
        cache: &dyn ExpertCacheView,
    ) -> StepPlacementPlan {
        self.step_counter = self.step_counter.saturating_add(1);
        let alpha = if self.config.ewma_decay.is_finite() {
            self.config.ewma_decay.clamp(0.01, 1.0)
        } else {
            0.25
        };

        self.ewma_scores.retain(|_, score| {
            *score *= 1.0 - alpha;
            *score >= 1e-4
        });
        let mut seen_this_step = HashSet::with_capacity(ctx.routed_experts.len());
        for &expert_idx in ctx.routed_experts {
            if seen_this_step.insert(expert_idx) {
                let key = ExpertKey::new(ctx.layer_idx, expert_idx);
                let entry = self.ewma_scores.entry(key).or_insert(0.0);
                *entry += alpha;
            }
        }

        let is_prefill = ctx.seq_len >= self.config.prefill_threshold;
        let can_fit_pool = ctx.single_expert_bytes > 0
            && cache.capacity_bytes() > 0
            && ctx.single_expert_bytes <= cache.capacity_bytes();

        let mut projected_free = cache.free_bytes();
        let mut promotions_this_step = 0usize;
        let mut decisions = Vec::with_capacity(ctx.routed_experts.len());
        let mut promote_experts = Vec::new();
        let mut transient_scratch_experts = Vec::new();
        let mut cpu_experts = Vec::new();
        let mut resident_hits = 0usize;

        for &expert_idx in ctx.routed_experts {
            let key = ExpertKey::new(ctx.layer_idx, expert_idx);
            if cache.contains_gpu(ctx.layer_idx, expert_idx) {
                resident_hits += 1;
                decisions.push(ExpertDecision {
                    expert_idx,
                    branch: StepExpertBranch::GpuResident,
                });
            } else if can_fit_pool
                && promotions_this_step < self.config.max_promotions_per_layer_step
                && !self.in_cooldown(key)
            {
                let candidate_ewma = self.ewma_score(ctx.layer_idx, expert_idx);
                if is_prefill
                    && projected_free
                        < ctx
                            .single_expert_bytes
                            .saturating_add(self.config.prefill_scratch_reserve_bytes)
                {
                    transient_scratch_experts.push(expert_idx);
                    decisions.push(ExpertDecision {
                        expert_idx,
                        branch: StepExpertBranch::GpuTransientScratch,
                    });
                    continue;
                }
                if projected_free >= ctx.single_expert_bytes
                    && candidate_ewma >= self.config.min_promotion_ewma
                {
                    projected_free -= ctx.single_expert_bytes;
                    promotions_this_step += 1;
                    self.cooldown_until_step.insert(
                        key,
                        self.step_counter.saturating_add(self.config.cooldown_steps),
                    );
                    promote_experts.push(expert_idx);
                    decisions.push(ExpertDecision {
                        expert_idx,
                        branch: StepExpertBranch::GpuPromote,
                    });
                } else if projected_free < ctx.single_expert_bytes {
                    let allow_evict =
                        cache
                            .lru_victim_ewma()
                            .is_some_and(|(victim, cache_v_ewma)| {
                                let v_ewma = self
                                    .ewma_score(victim.layer_idx, victim.expert_idx)
                                    .max(cache_v_ewma);
                                let required = (v_ewma * self.config.hysteresis_ratio).min(0.95);
                                !self.in_cooldown(victim) && candidate_ewma >= required
                            });
                    if allow_evict {
                        if let Some((victim, _)) = cache.lru_victim_ewma() {
                            self.notify_evicted(victim);
                        }
                        promotions_this_step += 1;
                        self.cooldown_until_step.insert(
                            key,
                            self.step_counter.saturating_add(self.config.cooldown_steps),
                        );
                        promote_experts.push(expert_idx);
                        decisions.push(ExpertDecision {
                            expert_idx,
                            branch: StepExpertBranch::GpuPromote,
                        });
                    } else {
                        cpu_experts.push(expert_idx);
                        decisions.push(ExpertDecision {
                            expert_idx,
                            branch: StepExpertBranch::CpuRam,
                        });
                    }
                } else {
                    cpu_experts.push(expert_idx);
                    decisions.push(ExpertDecision {
                        expert_idx,
                        branch: StepExpertBranch::CpuRam,
                    });
                }
            } else {
                if is_prefill {
                    transient_scratch_experts.push(expert_idx);
                    decisions.push(ExpertDecision {
                        expert_idx,
                        branch: StepExpertBranch::GpuTransientScratch,
                    });
                } else {
                    cpu_experts.push(expert_idx);
                    decisions.push(ExpertDecision {
                        expert_idx,
                        branch: StepExpertBranch::CpuRam,
                    });
                }
            }
        }

        StepPlacementPlan {
            layer_idx: ctx.layer_idx,
            decisions,
            promote_experts,
            transient_scratch_experts,
            cpu_experts,
            resident_hits,
        }
    }
}

/// Legacy static `0..K` cutoff placement policy preserved for A/B benchmarking.
#[derive(Debug, Default, Clone, Copy)]
pub struct LegacyStaticSplitPolicy;

impl ExpertPlacementPolicy for LegacyStaticSplitPolicy {
    fn name(&self) -> &'static str {
        "legacy"
    }

    fn decide_step(
        &mut self,
        ctx: &ExpertStepContext<'_>,
        cache: &dyn ExpertCacheView,
    ) -> StepPlacementPlan {
        let can_fit_pool = ctx.single_expert_bytes > 0
            && cache.capacity_bytes() > 0
            && ctx.single_expert_bytes <= cache.capacity_bytes();

        let mut decisions = Vec::with_capacity(ctx.routed_experts.len());
        let mut promote_experts = Vec::new();
        let mut cpu_experts = Vec::new();
        let mut resident_hits = 0usize;

        for &expert_idx in ctx.routed_experts {
            if cache.contains_gpu(ctx.layer_idx, expert_idx) {
                resident_hits += 1;
                decisions.push(ExpertDecision {
                    expert_idx,
                    branch: StepExpertBranch::GpuResident,
                });
            } else if can_fit_pool && expert_idx < ctx.legacy_resident_cutoff {
                promote_experts.push(expert_idx);
                decisions.push(ExpertDecision {
                    expert_idx,
                    branch: StepExpertBranch::GpuPromote,
                });
            } else {
                cpu_experts.push(expert_idx);
                decisions.push(ExpertDecision {
                    expert_idx,
                    branch: StepExpertBranch::CpuRam,
                });
            }
        }

        StepPlacementPlan {
            layer_idx: ctx.layer_idx,
            decisions,
            promote_experts,
            transient_scratch_experts: Vec::new(),
            cpu_experts,
            resident_hits,
        }
    }
}

/// Plan opt-in round-robin prewarm experts across `0..num_layers` within `prewarm_budget_bytes`.
pub fn plan_prewarm_experts(
    num_layers: u16,
    num_experts: u16,
    single_expert_bytes: u64,
    prewarm_budget_bytes: u64,
) -> Vec<ExpertKey> {
    if num_layers == 0 || num_experts == 0 || single_expert_bytes == 0 || prewarm_budget_bytes == 0
    {
        return Vec::new();
    }
    let total_possible = (num_layers as u64).saturating_mul(num_experts as u64);
    let max_slots = (prewarm_budget_bytes / single_expert_bytes).min(total_possible) as usize;
    let mut plan = Vec::with_capacity(max_slots);
    'outer: for expert_idx in 0..num_experts {
        for layer_idx in 0..num_layers {
            if plan.len() >= max_slots {
                break 'outer;
            }
            plan.push(ExpertKey::new(layer_idx, expert_idx));
        }
    }
    plan
}
