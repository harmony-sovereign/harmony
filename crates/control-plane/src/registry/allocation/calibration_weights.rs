//! Calibrated node bandwidth, throughput, and PCIe/P-state weight derivation.

use protocol::WorkerHardwareTelemetry;

/// Default CUDA memory bandwidth fallback (GB/s) when no calibration is present.
pub const DEFAULT_CUDA_BW_GBPS: f32 = 100.0;
/// Default CPU memory bandwidth fallback (GB/s) when no calibration is present.
pub const DEFAULT_CPU_BW_GBPS: f32 = 20.0;
/// Default PCIe H2D bandwidth fallback (GB/s) for CUDA workers.
pub const DEFAULT_CUDA_PCIE_GBPS: f32 = 8.0;

/// Sanitized, calibration-aware hardware metrics fed into [`super::NodeCapacityProfile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibratedNodeMetrics {
    pub est_bw_gbps: f32,
    pub measured_tok_s: Option<f32>,
    pub pcie_h2d_gbps: f32,
    pub pcie_penalty_factor: f64,
    pub pstate_penalty_factor: f64,
}

fn sanitize_positive_f32(val: Option<f32>, min: f32, max: f32) -> Option<f32> {
    val.and_then(|v| {
        if v.is_finite() && v > 0.0 {
            Some(v.clamp(min, max))
        } else {
            None
        }
    })
}

fn pstate_penalty(tag: Option<&str>) -> f64 {
    match tag {
        Some(s) if s.eq_ignore_ascii_case("p8") => 0.35,
        Some(s) if s.eq_ignore_ascii_case("p5") => 0.75,
        _ => 1.0,
    }
}

/// Derive sanitized bandwidth, throughput, and penalty factors from worker telemetry.
pub fn derive_calibrated_node_metrics(
    hw: &WorkerHardwareTelemetry,
    is_cuda: bool,
) -> CalibratedNodeMetrics {
    let pcie_h2d_gbps = if is_cuda {
        sanitize_positive_f32(Some(hw.pcie_h2d_gbps), 0.25, 256.0).unwrap_or(DEFAULT_CUDA_PCIE_GBPS)
    } else {
        0.0
    };
    let pcie_penalty_factor = if is_cuda && pcie_h2d_gbps < 4.0 {
        (f64::from(pcie_h2d_gbps) / 8.0).clamp(0.5, 1.0)
    } else {
        1.0
    };
    let pstate_penalty_factor = if is_cuda {
        pstate_penalty(hw.p_state_tag.as_deref())
    } else {
        1.0
    };

    let base_bw =
        sanitize_positive_f32(hw.calibrated_mem_bw_gbps, 1.0, 4000.0).unwrap_or(if is_cuda {
            DEFAULT_CUDA_BW_GBPS
        } else {
            DEFAULT_CPU_BW_GBPS
        });
    let combined_factor = pstate_penalty_factor * pcie_penalty_factor;
    let est_bw_gbps = (f64::from(base_bw) * combined_factor).max(1.0) as f32;
    let measured_tok_s = sanitize_positive_f32(hw.calibrated_tok_s, 0.1, 100_000.0)
        .map(|tok_s| (f64::from(tok_s) * combined_factor).max(0.1) as f32);

    CalibratedNodeMetrics {
        est_bw_gbps,
        measured_tok_s,
        pcie_h2d_gbps,
        pcie_penalty_factor,
        pstate_penalty_factor,
    }
}

/// Compute a composite positive layer-slice score from calibrated bandwidth, VRAM, and penalties.
pub fn compute_weighted_layer_score(hw: &WorkerHardwareTelemetry, is_cuda: bool) -> f64 {
    let m = derive_calibrated_node_metrics(hw, is_cuda);
    let mem_factor = if is_cuda {
        let vram_gb = f64::from(hw.vram_usable_mb) / 1024.0;
        1.0 + (vram_gb / 8.0).min(2.0)
    } else {
        let ram_gb = f64::from(hw.ram_usable_mb) / 1024.0;
        0.5 + (ram_gb / 32.0).min(1.0)
    };
    f64::from(m.est_bw_gbps) * mem_factor
}

#[cfg(test)]
#[path = "calibration_weights_tests.rs"]
mod tests;
