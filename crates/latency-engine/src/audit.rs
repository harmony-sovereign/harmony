//! Optimistic-execution audit primitives: compare the activations two peers
//! produced for the same input.
//!
//! Honest replicas of the same layer range run the same deterministic
//! computation, so their outputs agree up to quantization noise. A corrupted
//! or malicious stage diverges.

use crate::{ActivationQuantizer, LatencyError, Result};
use protocol::TensorPayload;

/// Cosine similarity below this is treated as divergence.
pub const DEFAULT_COSINE_TOLERANCE: f32 = 0.99;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AuditComparison {
    /// Cosine similarity in `[-1, 1]`; `1.0` for two all-zero tensors.
    pub cosine: f32,
    /// Largest absolute element-wise difference.
    pub max_abs_error: f32,
}

impl AuditComparison {
    pub fn agrees(&self, cosine_tolerance: f32) -> bool {
        self.cosine >= cosine_tolerance
    }
}

/// Compare two payloads after expanding `Int8` to `Fp32`. Shapes must match.
pub fn compare_activations(a: &TensorPayload, b: &TensorPayload) -> Result<AuditComparison> {
    if a.shape != b.shape {
        return Err(LatencyError::QuantizationError(format!(
            "cannot compare tensors of shape {:?} and {:?}",
            a.shape, b.shape
        )));
    }
    let to_f32 = |p: &TensorPayload| {
        ActivationQuantizer::dequantize_payload(p).and_then(|d| {
            d.to_f32()
                .map_err(|e| LatencyError::QuantizationError(e.to_string()))
        })
    };
    let (x, y) = (to_f32(a)?, to_f32(b)?);
    if x.len() != y.len() {
        return Err(LatencyError::QuantizationError(
            "tensors differ in length".into(),
        ));
    }

    // NaN/inf in either tensor is never "agreement". Checked up front because
    // `f32::max` silently ignores NaN.
    if x.iter().chain(&y).any(|v| !v.is_finite()) {
        return Ok(AuditComparison {
            cosine: -1.0,
            max_abs_error: f32::INFINITY,
        });
    }

    let (mut dot, mut nx, mut ny, mut max_err) = (0f64, 0f64, 0f64, 0f32);
    for (&p, &q) in x.iter().zip(&y) {
        dot += f64::from(p) * f64::from(q);
        nx += f64::from(p) * f64::from(p);
        ny += f64::from(q) * f64::from(q);
        max_err = max_err.max((p - q).abs());
    }
    let cosine = match (nx > 0.0, ny > 0.0) {
        (false, false) => 1.0,
        (true, true) => (dot / (nx.sqrt() * ny.sqrt())) as f32,
        _ => 0.0,
    };
    Ok(AuditComparison {
        cosine,
        max_abs_error: max_err,
    })
}

#[cfg(test)]
#[path = "audit_tests.rs"]
mod tests;
