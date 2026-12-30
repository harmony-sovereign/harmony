use super::*;
use protocol::WorkerHardwareTelemetry;

fn base_cuda_hw(
    vram_usable_mb: u32,
    bw: Option<f32>,
    tok_s: Option<f32>,
) -> WorkerHardwareTelemetry {
    WorkerHardwareTelemetry {
        backend: "cuda".into(),
        gpu_name: Some("NVIDIA GPU".into()),
        gpu_ordinal: Some(0),
        gpu_count: 1,
        vram_total_mb: vram_usable_mb,
        vram_free_mb: vram_usable_mb,
        vram_usable_mb,
        ram_total_mb: 16384,
        ram_free_mb: 16384,
        ram_usable_mb: 16384,
        cpu_cores: 8,
        pcie_h2d_gbps: 8.0,
        calibrated_mem_bw_gbps: bw,
        calibrated_tok_s: tok_s,
        ..Default::default()
    }
}

#[test]
fn uncalibrated_workers_preserve_baseline_defaults() {
    let cuda = base_cuda_hw(8000, None, None);
    let m_cuda = derive_calibrated_node_metrics(&cuda, true);
    assert_eq!(m_cuda.est_bw_gbps, DEFAULT_CUDA_BW_GBPS);
    assert_eq!(m_cuda.measured_tok_s, None);
    assert_eq!(m_cuda.pstate_penalty_factor, 1.0);
    assert_eq!(m_cuda.pcie_penalty_factor, 1.0);

    let cpu = WorkerHardwareTelemetry {
        backend: "cpu".into(),
        ram_usable_mb: 16384,
        ..Default::default()
    };
    let m_cpu = derive_calibrated_node_metrics(&cpu, false);
    assert_eq!(m_cpu.est_bw_gbps, DEFAULT_CPU_BW_GBPS);
    assert_eq!(m_cpu.measured_tok_s, None);
    assert_eq!(m_cpu.pcie_h2d_gbps, 0.0);
}

#[test]
fn calibrated_gtx1070_vs_gtx1660_produces_higher_weighted_score() {
    let gtx1070 = base_cuda_hw(7680, Some(256.0), Some(18.0));
    let gtx1660 = base_cuda_hw(5120, Some(192.0), Some(12.0));

    let s1070 = compute_weighted_layer_score(&gtx1070, true);
    let s1660 = compute_weighted_layer_score(&gtx1660, true);
    assert!(s1070 > s1660);

    let s1070_dup = compute_weighted_layer_score(&gtx1070, true);
    assert!((s1070 - s1070_dup).abs() < 1e-9);
}

#[test]
fn p8_and_slow_pcie_penalize_effective_bandwidth_and_sanitize_nan() {
    let mut hw = base_cuda_hw(6000, Some(200.0), Some(15.0));
    hw.p_state_tag = Some("P8".into());
    hw.pcie_h2d_gbps = 2.0;
    let m = derive_calibrated_node_metrics(&hw, true);
    assert!(m.pstate_penalty_factor < 0.5);
    assert!(m.pcie_penalty_factor < 1.0);
    assert!(m.est_bw_gbps < 200.0);
    assert!(m.measured_tok_s.unwrap() < 15.0);

    let mut bad = base_cuda_hw(6000, Some(f32::NAN), Some(-5.0));
    bad.pcie_h2d_gbps = f32::INFINITY;
    bad.p_state_tag = Some("P5".into());
    let m_bad = derive_calibrated_node_metrics(&bad, true);
    assert!(m_bad.est_bw_gbps.is_finite() && m_bad.est_bw_gbps > 0.0);
    assert_eq!(m_bad.measured_tok_s, None);
    assert_eq!(m_bad.pcie_h2d_gbps, DEFAULT_CUDA_PCIE_GBPS);
    assert!(m_bad.pstate_penalty_factor < 1.0);
}
