use super::cost_model::{DenseLayerCostEstimator, LayerCostEstimator, MoeLayerCostEstimator};
use super::types::{ModelLayerProfile, NodeCapacityProfile, NodeRoleClass};
use protocol::{KvQuantMode, LayerRange};

fn qwen3_moe_model() -> ModelLayerProfile {
    ModelLayerProfile {
        total_layers: 48,
        embed_bytes: 512 * 1024 * 1024,
        head_bytes: 512 * 1024 * 1024,
        tie_word_embeddings: true,
        per_layer_pinned_bytes: vec![40 * 1024 * 1024; 48],
        per_layer_expert_bytes: vec![340 * 1024 * 1024; 48],
        kv_bytes_per_token_per_layer_fp16: 65_536,
        target_ctx: 2048,
        is_moe: true,
    }
}

fn node(
    peer_id: &str,
    role: NodeRoleClass,
    vram_mb: u64,
    ram_mb: u64,
    tok_s: Option<f32>,
) -> NodeCapacityProfile {
    NodeCapacityProfile {
        peer_id: peer_id.into(),
        host_ip: "10.0.0.1".into(),
        role,
        backend: if role.is_gpu() {
            "cuda".into()
        } else {
            "cpu".into()
        },
        vram_usable_mb: vram_mb,
        ram_usable_mb: ram_mb,
        link_rtt_ms: 1.0,
        measured_tok_s: tok_s,
        est_bw_gbps: if role.is_gpu() { 256.0 } else { 30.0 },
        pcie_h2d_gbps: 12.0,
        manual_range: None,
        healthy: true,
        kv_quant: KvQuantMode::Auto,
        max_slice_layers: None,
    }
}

#[test]
fn dense_and_moe_estimators_compute_weights_and_offload_penalty() {
    let model = qwen3_moe_model();
    let gpu_fit = node("g1", NodeRoleClass::GpuPrimary, 16_384, 16_384, None);
    let gpu_offload = node(
        "g2",
        NodeRoleClass::GpuWithRamOffload,
        2_048,
        32_768,
        Some(18.0),
    );
    let cpu = node("c1", NodeRoleClass::CpuInteriorOnly, 0, 16_384, None);

    let moe_est = MoeLayerCostEstimator::default();
    let dense_est = DenseLayerCostEstimator::default();

    let w_fit = moe_est.node_weight(&model, &gpu_fit);
    let w_offload = moe_est.node_weight(&model, &gpu_offload);
    let w_cpu = dense_est.node_weight(&model, &cpu);

    assert!(w_fit.memory_budget_bytes > 0);
    assert!(w_offload.memory_budget_bytes > w_offload.vram_bytes);
    assert_eq!(w_cpu.vram_bytes, 0);
    assert!(w_cpu.ram_bytes > 0);

    let slice = LayerRange { start: 0, end: 16 };
    let ms_fit = moe_est.estimate_stage_ms(&model, &gpu_fit, slice);
    let ms_offload = moe_est.estimate_stage_ms(&model, &gpu_offload, slice);
    assert!(ms_fit > 0.0);
    assert!(ms_offload > ms_fit);

    // Empty slice has 0 latency
    assert_eq!(
        dense_est.estimate_stage_ms(&model, &gpu_fit, LayerRange { start: 5, end: 5 }),
        0.0
    );
    assert_eq!(
        dense_est.estimate_slice_bytes(&model, &gpu_fit, slice),
        moe_est.estimate_slice_bytes(&model, &gpu_fit, slice)
    );
}
