//! Fixed-capacity numeric MoE expert activation tracker (`M7.4`).
//!
//! Pre-allocates contiguous EWMA hit-count tables at construction time with
//! checked capacity bounds against [`MAX_EXPERTS_PER_LAYER`]. Tracks strictly
//! numeric `(layer_idx, expert_idx)` activation frequencies and Shannon entropy
//! with zero prompt text, token IDs, or dynamic reallocation, and deterministically
//! zeroizes all state on [`ExpertActivationMap::reset`] and [`Drop`].

use crate::moe::MoeError;
use protocol::moe::{MoeConfigError, MAX_EXPERTS_PER_LAYER};
use zeroize::Zeroize;

/// Hard upper bound on total pre-allocated cells (`num_layers * experts_per_layer`)
/// to prevent unbounded heap allocation from untrusted configuration values.
pub const MAX_ACTIVATION_MAP_CELLS: usize = 256 * (MAX_EXPERTS_PER_LAYER as usize);

/// Default EWMA decay factor (`alpha`) for expert activation tracking.
pub const DEFAULT_ACTIVATION_DECAY: f64 = 0.25;

/// Fixed-capacity, zero-reallocation EWMA tracker for routed MoE expert activations.
#[derive(Debug, Clone)]
pub struct ExpertActivationMap {
    num_layers: u16,
    experts_per_layer: u16,
    decay: f64,
    ewma_counts: Vec<f64>,
    layer_steps: Vec<u64>,
}

impl ExpertActivationMap {
    /// Allocate a fixed-capacity activation map for `num_layers` x `experts_per_layer`.
    ///
    /// Rejects `num_layers == 0`, `experts_per_layer == 0`, `experts_per_layer > MAX_EXPERTS_PER_LAYER`,
    /// non-finite or out-of-range `decay` (`!(0.0 < decay <= 1.0)`), and total cell counts
    /// exceeding [`MAX_ACTIVATION_MAP_CELLS`].
    pub fn new(num_layers: u16, experts_per_layer: u16, decay: f64) -> Result<Self, MoeError> {
        if num_layers == 0 {
            return Err(MoeError::Budget(
                "ExpertActivationMap requires num_layers >= 1".to_string(),
            ));
        }
        if experts_per_layer == 0 || experts_per_layer > MAX_EXPERTS_PER_LAYER {
            return Err(MoeError::Config(MoeConfigError::TooManyExperts {
                count: experts_per_layer,
            }));
        }
        if !decay.is_finite() || decay <= 0.0 || decay > 1.0 {
            return Err(MoeError::Budget(format!(
                "activation decay must be finite and in (0.0, 1.0], got {decay}"
            )));
        }

        let total_cells = (num_layers as usize)
            .checked_mul(experts_per_layer as usize)
            .ok_or_else(|| {
                MoeError::Budget("ExpertActivationMap cell capacity overflow".to_string())
            })?;
        if total_cells > MAX_ACTIVATION_MAP_CELLS {
            return Err(MoeError::Budget(format!(
                "ExpertActivationMap cell count {total_cells} exceeds MAX_ACTIVATION_MAP_CELLS ({MAX_ACTIVATION_MAP_CELLS})"
            )));
        }

        Ok(Self {
            num_layers,
            experts_per_layer,
            decay,
            ewma_counts: vec![0.0_f64; total_cells],
            layer_steps: vec![0_u64; num_layers as usize],
        })
    }

    /// Number of tracked decoder layers.
    pub fn num_layers(&self) -> u16 {
        self.num_layers
    }

    /// Number of routed experts per layer.
    pub fn experts_per_layer(&self) -> u16 {
        self.experts_per_layer
    }

    /// Configured EWMA decay factor `alpha` in `(0.0, 1.0]`.
    pub fn decay(&self) -> f64 {
        self.decay
    }

    /// Total pre-allocated cell count (`num_layers * experts_per_layer`).
    pub fn capacity_cells(&self) -> usize {
        self.ewma_counts.len()
    }

    /// Recorded step count for `layer_idx`.
    pub fn layer_steps(&self, layer_idx: u16) -> Result<u64, MoeError> {
        self.validate_layer(layer_idx)?;
        Ok(self.layer_steps[layer_idx as usize])
    }

    fn validate_layer(&self, layer_idx: u16) -> Result<(), MoeError> {
        if layer_idx >= self.num_layers {
            return Err(MoeError::InvalidRouting {
                layer_idx,
                token_idx: 0,
                reason: format!(
                    "layer_idx {layer_idx} out of range for num_layers={}",
                    self.num_layers
                ),
            });
        }
        Ok(())
    }

    fn validate_expert(&self, layer_idx: u16, expert_idx: u16) -> Result<usize, MoeError> {
        self.validate_layer(layer_idx)?;
        if expert_idx >= self.experts_per_layer {
            return Err(MoeError::Config(MoeConfigError::InvalidExpertIndex {
                layer_idx,
                expert_idx,
                num_experts: self.experts_per_layer,
            }));
        }
        Ok((layer_idx as usize) * (self.experts_per_layer as usize) + (expert_idx as usize))
    }

    /// Record a single `(layer_idx, expert_idx)` activation with non-negative finite `weight`.
    ///
    /// Updates only the targeted expert's EWMA cell: `c = (1 - decay) * c + decay * weight`.
    pub fn record_hit(
        &mut self,
        layer_idx: u16,
        expert_idx: u16,
        weight: f64,
    ) -> Result<(), MoeError> {
        if !weight.is_finite() || weight < 0.0 {
            return Err(MoeError::InvalidRouting {
                layer_idx,
                token_idx: 0,
                reason: format!("invalid activation weight {weight}"),
            });
        }
        let cell = self.validate_expert(layer_idx, expert_idx)?;
        let keep = 1.0 - self.decay;
        self.ewma_counts[cell] = keep * self.ewma_counts[cell] + self.decay * weight;
        self.layer_steps[layer_idx as usize] =
            self.layer_steps[layer_idx as usize].saturating_add(1);
        Ok(())
    }

    /// Record a full routing step for `layer_idx`, decaying all experts in the layer once
    /// by `(1 - decay)` and adding `decay * weight` for each `(expert_idx, weight)` pair.
    ///
    /// Validates every entry before mutating any state.
    pub fn record_step(
        &mut self,
        layer_idx: u16,
        active_experts: &[(u16, f64)],
    ) -> Result<(), MoeError> {
        self.validate_layer(layer_idx)?;
        for &(expert_idx, weight) in active_experts {
            if !weight.is_finite() || weight < 0.0 {
                return Err(MoeError::InvalidRouting {
                    layer_idx,
                    token_idx: 0,
                    reason: format!("invalid activation weight {weight} for expert {expert_idx}"),
                });
            }
            let _ = self.validate_expert(layer_idx, expert_idx)?;
        }

        let start = (layer_idx as usize) * (self.experts_per_layer as usize);
        let end = start + (self.experts_per_layer as usize);
        let keep = 1.0 - self.decay;
        for val in &mut self.ewma_counts[start..end] {
            *val *= keep;
        }
        for &(expert_idx, weight) in active_experts {
            self.ewma_counts[start + (expert_idx as usize)] += self.decay * weight;
        }
        self.layer_steps[layer_idx as usize] =
            self.layer_steps[layer_idx as usize].saturating_add(1);
        Ok(())
    }

    /// Read the contiguous EWMA score slice for `layer_idx`.
    pub fn layer_scores(&self, layer_idx: u16) -> Result<&[f64], MoeError> {
        self.validate_layer(layer_idx)?;
        let start = (layer_idx as usize) * (self.experts_per_layer as usize);
        let end = start + (self.experts_per_layer as usize);
        Ok(&self.ewma_counts[start..end])
    }

    /// Compute Shannon entropy `H = -sum(p * ln(p))` (nats) of the layer's EWMA distribution.
    ///
    /// Returns `0.0` if no positive activations have been recorded for `layer_idx`.
    pub fn layer_entropy(&self, layer_idx: u16) -> Result<f64, MoeError> {
        let scores = self.layer_scores(layer_idx)?;
        let total: f64 = scores.iter().sum();
        if total <= 0.0 || !total.is_finite() {
            return Ok(0.0);
        }
        let mut entropy = 0.0_f64;
        for &count in scores {
            if count > 0.0 {
                let p = count / total;
                entropy -= p * p.ln();
            }
        }
        Ok(entropy.max(0.0))
    }

    /// Compute normalized Shannon entropy `H / ln(experts_per_layer)` clamped to `[0.0, 1.0]`.
    ///
    /// Returns `0.0` for single-expert layers or layers with zero recorded activations.
    pub fn layer_normalized_entropy(&self, layer_idx: u16) -> Result<f64, MoeError> {
        let entropy = self.layer_entropy(layer_idx)?;
        if self.experts_per_layer <= 1 || entropy == 0.0 {
            return Ok(0.0);
        }
        let max_entropy = (self.experts_per_layer as f64).ln();
        Ok((entropy / max_entropy).clamp(0.0, 1.0))
    }

    /// Return up to `top_n` experts in `layer_idx` sorted by EWMA score descending,
    /// breaking ties deterministically by `expert_idx` ascending.
    pub fn top_hot_experts(
        &self,
        layer_idx: u16,
        top_n: usize,
    ) -> Result<Vec<(u16, f64)>, MoeError> {
        let scores = self.layer_scores(layer_idx)?;
        if top_n == 0 {
            return Ok(Vec::new());
        }
        let mut ranked: Vec<(u16, f64)> = scores
            .iter()
            .enumerate()
            .map(|(idx, &score)| (idx as u16, score))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(top_n);
        Ok(ranked)
    }

    /// Deterministically zeroize all EWMA counts and step counters without freeing capacity.
    pub fn reset(&mut self) {
        self.ewma_counts.as_mut_slice().zeroize();
        self.layer_steps.as_mut_slice().zeroize();
    }
}

impl Drop for ExpertActivationMap {
    fn drop(&mut self) {
        self.reset();
    }
}
