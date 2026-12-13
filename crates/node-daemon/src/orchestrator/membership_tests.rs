//! Unit tests for `--layers auto` tail-gap absorption and memory budget enforcement.

use super::*;
use control_plane::{LayerPlan, PeerRegistry};
use protocol::{ExecutionMode, KvQuantMode, LayerRange};

#[test]
fn test_auto_layers_absorbs_small_tail_for_full_28_layer_coverage_when_budget_fits() {
    // Reproduce a 28-layer model where Node 1 holds [0..18) and Node 2 joins with
    // 8.6 GB (8806 MB) pledged RAM and max_slice_layers = 8.
    let reg = PeerRegistry::new(LayerPlan {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 8,
        vocab_fingerprint: 0,
    });
    let mut cap1 = protocol::PeerCapability {
        peer_id: "node-1".to_string(),
        available_ram_mb: 16_384,
        available_vram_mb: 0,
        compute_score: 8.0,
        rtt_bucket_ms: 1,
        layer_range: LayerRange { start: 0, end: 18 },
        quantization_capable: true,
        uptime_pct: 100.0,
        execution_mode: ExecutionMode::TensorSlice,
        listen_addr: "127.0.0.1:7777".to_string(),
        vocab_fingerprint: 0,
        answers_subqueries: false,
        token_input: true,
        total_layers: Some(28),
        advertised_models: vec!["qwen".to_string()],
        specialization: protocol::ComputeSpecialization::Balanced,
        advertised_adapters: Vec::new(),
        activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
    };
    reg.register(
        "node-1",
        protocol::PeerRegister {
            capability: cap1.clone(),
            role: protocol::NodeRole::Hybrid,
            load: protocol::LoadMetrics::default(),
            knowledge: None,
            kv_prefix_bloom: Vec::new(),
            kv_block_tokens: 0,
            admission: None,
        },
    )
    .unwrap();
    let _ = &mut cap1;

    // 8.6 GB = 8806 MB raw RAM (even without TurboQuant multiplier, 8806 / 512 = 17 layers >= 10).
    let pledged_ram_mb: u32 = (8.6 * 1024.0) as u32;
    let effective_mb =
        ((pledged_ram_mb as f32) * KvQuantMode::Auto.capacity_multiplier(false)).round() as u32;

    let claim =
        reg.claim_layers_with_rebalance("node-2", pledged_ram_mb, ExecutionMode::TensorSlice, true);
    assert_eq!(
        claim.range,
        Some(LayerRange { start: 18, end: 28 }),
        "expected Node 2 to absorb trailing 2 layers for 28/28 full coverage"
    );
    assert!(claim.remaining_uncovered.is_empty());

    // Also verify the node-daemon tail extension helper directly for legacy/short replies.
    let extended = extend_tail_slice_if_fits(
        LayerRange { start: 18, end: 26 },
        &[LayerRange { start: 26, end: 28 }],
        28,
        512,
        effective_mb,
    );
    assert_eq!(extended, LayerRange { start: 18, end: 28 });
}

#[test]
fn test_auto_layers_does_not_extend_tail_when_memory_budget_exceeded() {
    let reg = PeerRegistry::new(LayerPlan {
        total_layers: 28,
        layer_mem_mb: 512,
        max_slice_layers: 8,
        vocab_fingerprint: 0,
    });
    let cap1 = protocol::PeerCapability {
        peer_id: "node-1".to_string(),
        available_ram_mb: 16_384,
        available_vram_mb: 0,
        compute_score: 8.0,
        rtt_bucket_ms: 1,
        layer_range: LayerRange { start: 0, end: 18 },
        quantization_capable: true,
        uptime_pct: 100.0,
        execution_mode: ExecutionMode::TensorSlice,
        listen_addr: "127.0.0.1:7777".to_string(),
        vocab_fingerprint: 0,
        answers_subqueries: false,
        token_input: true,
        total_layers: Some(28),
        advertised_models: vec!["qwen".to_string()],
        specialization: protocol::ComputeSpecialization::Balanced,
        advertised_adapters: Vec::new(),
        activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
    };
    reg.register(
        "node-1",
        protocol::PeerRegister {
            capability: cap1,
            role: protocol::NodeRole::Hybrid,
            load: protocol::LoadMetrics::default(),
            knowledge: None,
            kv_prefix_bloom: Vec::new(),
            kv_block_tokens: 0,
            admission: None,
        },
    )
    .unwrap();

    // Budget only fits 8 layers (8 * 512 = 4096 MB); 10 layers (5120 MB) would exceed budget.
    let tight_budget_mb = 8 * 512;
    let claim = reg.claim_layers_with_rebalance(
        "node-2",
        tight_budget_mb,
        ExecutionMode::TensorSlice,
        true,
    );
    assert_eq!(claim.range, Some(LayerRange { start: 18, end: 26 }));
    assert_eq!(
        claim.remaining_uncovered,
        vec![LayerRange { start: 26, end: 28 }]
    );

    let not_extended = extend_tail_slice_if_fits(
        LayerRange { start: 18, end: 26 },
        &[LayerRange { start: 26, end: 28 }],
        28,
        512,
        tight_budget_mb,
    );
    assert_eq!(not_extended, LayerRange { start: 18, end: 26 });
}
