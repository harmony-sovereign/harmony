//! Pluggable [`EarlyExitGate`] trait and calibrated softmax-margin gate.

use protocol::EarlyExitDecision;

/// Evaluates whether a non-terminal pipeline stage can exit early from its
/// projected vocabulary logits.
pub trait EarlyExitGate: Send + Sync {
    /// Inspect `logits_last_row` at `exited_at_layer` (of `total_layers`).
    /// Returns `Some(EarlyExitDecision)` when confidence meets `threshold`.
    fn evaluate(
        &self,
        logits_last_row: &[f32],
        exited_at_layer: u16,
        total_layers: u16,
        threshold: f32,
    ) -> Option<EarlyExitDecision>;
}

/// Calibrated softmax-margin early-exit gate (`p_top1 - p_top2 >= threshold` when
/// `exited_at_layer / total_layers >= min_depth_ratio`).
#[derive(Debug, Clone, Copy)]
pub struct SoftmaxMarginEarlyExitGate {
    /// Minimum fraction of `total_layers` that must execute before early exit is eligible (default `0.5`).
    pub min_depth_ratio: f32,
}

impl Default for SoftmaxMarginEarlyExitGate {
    fn default() -> Self {
        Self {
            min_depth_ratio: 0.5,
        }
    }
}

impl EarlyExitGate for SoftmaxMarginEarlyExitGate {
    fn evaluate(
        &self,
        logits_last_row: &[f32],
        exited_at_layer: u16,
        total_layers: u16,
        threshold: f32,
    ) -> Option<EarlyExitDecision> {
        if !threshold.is_finite() || !(0.0..1.0).contains(&threshold) {
            return None;
        }
        if total_layers == 0
            || exited_at_layer == 0
            || exited_at_layer >= total_layers
            || logits_last_row.is_empty()
        {
            return None;
        }
        let depth_ratio = f32::from(exited_at_layer) / f32::from(total_layers);
        if !self.min_depth_ratio.is_finite() || depth_ratio < self.min_depth_ratio {
            return None;
        }

        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        let mut second_val = f32::NEG_INFINITY;
        for (idx, &v) in logits_last_row.iter().enumerate() {
            if !v.is_finite() {
                return None;
            }
            if v > best_val {
                second_val = best_val;
                best_val = v;
                best_idx = idx;
            } else if v > second_val {
                second_val = v;
            }
        }

        let sum_exp: f64 = logits_last_row
            .iter()
            .map(|&v| f64::from(v - best_val).exp())
            .sum();
        if !sum_exp.is_finite() || sum_exp <= 0.0 {
            return None;
        }
        let p1 = 1.0 / sum_exp;
        let p2 = if logits_last_row.len() > 1 {
            f64::from(second_val - best_val).exp() / sum_exp
        } else {
            0.0
        };
        let margin = (p1 - p2).clamp(0.0, 1.0) as f32;
        if margin >= threshold {
            Some(EarlyExitDecision {
                token_id: best_idx as u32,
                confidence: margin,
                exited_at_layer,
            })
        } else {
            None
        }
    }
}

#[cfg(test)]
#[path = "early_exit_tests.rs"]
mod tests;
