use super::types::*;
use protocol::{ClusterModelSpec, KvQuantMode, LayerRange};

fn sample_node(role: NodeRoleClass) -> NodeCapacityProfile {
    NodeCapacityProfile {
        peer_id: "peer-a".into(),
        host_ip: "10.0.0.1".into(),
        role,
        backend: if role.is_gpu() {
            "cuda".into()
        } else {
            "cpu".into()
        },
        vram_usable_mb: 8192,
        ram_usable_mb: 16384,
        link_rtt_ms: 1.5,
        measured_tok_s: Some(25.0),
        est_bw_gbps: 256.0,
        pcie_h2d_gbps: 12.0,
        manual_range: None,
        healthy: true,
        kv_quant: KvQuantMode::Auto,
        max_slice_layers: None,
    }
}

#[test]
fn objective_and_standby_reason_strings() {
    assert_eq!(AllocationObjective::default(), AllocationObjective::Latency);
    assert_eq!(AllocationObjective::Latency.as_str(), "latency");
    assert_eq!(AllocationObjective::Throughput.as_str(), "throughput");
    assert_eq!(AllocationObjective::Capacity.as_str(), "capacity");

    assert_eq!(
        StandbyReason::HurtsSerialLatency.to_string(),
        "hurts_serial_latency"
    );
    assert_eq!(
        StandbyReason::AllLayersCovered.as_str(),
        "all_layers_covered"
    );
    assert_eq!(
        StandbyReason::ConvergedNoRebalance.as_str(),
        "converged_no_rebalance"
    );
    assert_eq!(StandbyReason::OverlapConflict.as_str(), "overlap_conflict");
    assert_eq!(StandbyReason::ForcedGpuOnly.as_str(), "forced_gpu_only");
    assert_eq!(
        StandbyReason::InsufficientMemory.as_str(),
        "insufficient_memory"
    );
    assert_eq!(
        StandbyReason::InteriorPlacementUnavailable.as_str(),
        "interior_placement_unavailable"
    );
}

#[test]
fn node_role_and_sanitization_guards() {
    assert_eq!(NodeRoleClass::GpuPrimary.role_rank(), 0);
    assert_eq!(NodeRoleClass::GpuWithRamOffload.role_rank(), 1);
    assert_eq!(NodeRoleClass::CpuInteriorOnly.role_rank(), 2);
    assert_eq!(NodeRoleClass::CpuFallback.role_rank(), 3);
    assert!(NodeRoleClass::GpuPrimary.is_gpu());
    assert!(NodeRoleClass::GpuWithRamOffload.is_gpu());
    assert!(!NodeRoleClass::CpuInteriorOnly.is_gpu());
    assert!(!NodeRoleClass::CpuFallback.is_gpu());

    let mut gpu = sample_node(NodeRoleClass::GpuPrimary);
    gpu.link_rtt_ms = f32::NAN;
    gpu.est_bw_gbps = -1.0;
    gpu.pcie_h2d_gbps = f32::INFINITY;
    gpu.measured_tok_s = Some(0.0);
    assert_eq!(gpu.sanitized_rtt_ms(), 0.0);
    assert_eq!(gpu.sanitized_bw_gbps(), 100.0);
    assert_eq!(gpu.sanitized_pcie_gbps(), 8.0);
    assert_eq!(gpu.sanitized_measured_tok_s(), None);

    let mut cpu = sample_node(NodeRoleClass::CpuFallback);
    cpu.est_bw_gbps = 0.0;
    cpu.measured_tok_s = Some(f32::NAN);
    assert_eq!(cpu.sanitized_bw_gbps(), 20.0);
    assert_eq!(cpu.sanitized_measured_tok_s(), None);
}

#[test]
fn model_layer_profile_slice_and_kv_math() {
    let spec = ClusterModelSpec {
        total_layers: 4,
        tie_word_embeddings: true,
        embed_bytes: 100,
        head_bytes: 120,
        per_layer_pinned_bytes: vec![10, 10, 10, 10],
        per_layer_expert_bytes: vec![20, 20, 20, 20],
        kv_bytes_per_token_per_layer_fp16: 10,
        model_hash: "h".into(),
        expected_shard_roots: Vec::new(),
    };
    let model = ModelLayerProfile::from_cluster_spec(&spec, 5);
    assert!(model.is_moe);
    assert_eq!(model.layer_bytes(0), 30);
    assert_eq!(model.layer_bytes(99), 0);

    // Full slice 0..4 with tied embeddings: 4*30 + 100 (embed) + (120-100) (tail) + 4*5*10 (kv fp16)
    assert_eq!(
        model.slice_bytes(LayerRange { start: 0, end: 4 }, KvQuantMode::Fp16, false),
        120 + 100 + 20 + 200
    );
    // CPU Auto uses TurboQuant (div_ceil(5)): 200 / 5 = 40
    assert_eq!(model.kv_bytes_for_layers(4, KvQuantMode::Auto, true), 40);
    // Explicit TurboQuant on GPU also divides by 5
    assert_eq!(
        model.kv_bytes_for_layers(4, KvQuantMode::TurboQuant, false),
        40
    );
    // Empty/inverted range
    assert_eq!(
        model.slice_bytes(LayerRange { start: 2, end: 2 }, KvQuantMode::Fp16, false),
        0
    );
}
