//! Unit tests for `MoeCandleExtension` (`M7.5`).

use super::*;
use crate::candle_backend::CandleConfig;
use crate::loader::ModelMemoryProfile;
use crate::moe::{ExpertSplitDecision, DEFAULT_ACTIVATION_DECAY};
use crate::offload::{InferencePhase, OffloadTelemetry};
use crate::path_safety::GgufStorageMode;
use protocol::moe::{CpuRepackMode, MoeLayerGeometry};
use protocol::LayerRange;

fn tiny_dense_config() -> CandleConfig {
    CandleConfig::from_hf_json(
        r#"{"vocab_size":256,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":4}"#,
    )
    .unwrap()
}

#[test]
fn dense_model_bypasses_moe_extension_with_zero_overhead() {
    let cfg = tiny_dense_config();
    let profile = ModelMemoryProfile::default();
    let ext = MoeCandleExtension::try_new(
        &cfg,
        &profile,
        LayerRange {
            start: 0,
            end: cfg.n_layers,
        },
        CpuRepackMode::Auto,
        GgufStorageMode::PureSafeReader,
        1024 * 1024,
        DEFAULT_ACTIVATION_DECAY,
    )
    .unwrap();
    assert!(ext.is_none());
    let default_tel = MoeStepTelemetry::default();
    assert!(!default_tel.moe_is_active);
    assert_eq!(default_tel.moe_dense_pinned_bytes, 0);
}

#[test]
fn moe_model_initializes_extension_and_records_telemetry() {
    let mut cfg = tiny_dense_config();
    cfg.num_experts = 8;
    cfg.num_experts_per_tok = 2;
    let profile = ModelMemoryProfile {
        moe_layers: vec![
            MoeLayerGeometry {
                layer_idx: 0,
                num_experts: 8,
                top_k: 2,
                hot_trunk_bytes: 4096,
                routed_experts_total_bytes: 8192,
                single_expert_bytes: 1024,
                ..Default::default()
            },
            MoeLayerGeometry {
                layer_idx: 1,
                num_experts: 8,
                top_k: 2,
                hot_trunk_bytes: 4096,
                routed_experts_total_bytes: 8192,
                single_expert_bytes: 1024,
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    let mut ext = MoeCandleExtension::try_new(
        &cfg,
        &profile,
        LayerRange {
            start: 0,
            end: cfg.n_layers,
        },
        CpuRepackMode::Auto,
        GgufStorageMode::PureSafeReader,
        1024 * 1024,
        DEFAULT_ACTIVATION_DECAY,
    )
    .unwrap()
    .expect("MoE extension must initialize");

    assert!(ext.telemetry().moe_is_active);
    assert_eq!(ext.telemetry().moe_dense_pinned_bytes, 8192);
    assert!(!ext.cpu_kernel().simd_capability().as_str().is_empty());
    assert_eq!(ext.dual_layout_mut().used_repack_bytes(), 0);
    ext.activation_map_mut()
        .record_step(0, &[(0, 1.0), (1, 1.0)])
        .unwrap();

    let decision = ExpertSplitDecision {
        layer_idx: 0,
        phase: InferencePhase::Decode,
        resident_gpu_experts: vec![0],
        gpu_pcie_prefetch_experts: vec![1],
        cpu_ram_experts: vec![2, 3],
        remote_peer_experts: vec![4],
        estimated_cpu_branch_ms: 1.5,
        estimated_gpu_branch_ms: 1.0,
        estimated_step_ms: 1.5,
        branch_imbalance_ms: 0.5,
        thrash_fallback_triggered: false,
    };
    let offload_tel = OffloadTelemetry {
        moe_thrash_fallbacks: 2,
        ..Default::default()
    };
    ext.record_split_step(&decision, &offload_tel, 3, 512);
    let tel = ext.telemetry();
    assert_eq!(tel.moe_cpu_branch_experts, 2);
    assert_eq!(tel.moe_gpu_branch_experts, 2);
    assert_eq!(tel.moe_remote_expert_hops, 1);
    assert_eq!(tel.moe_replicated_hits, 3);
    assert!((tel.moe_branch_imbalance_ms - 0.5).abs() < 1e-9);
    assert_eq!(tel.moe_migration_bytes, 512);
    assert_eq!(tel.moe_thrash_fallbacks, 2);

    // Profile-driven MoE detection when config.num_experts == 0
    let dense_cfg = tiny_dense_config();
    let prof_ext = MoeCandleExtension::try_new(
        &dense_cfg,
        &profile,
        LayerRange {
            start: 0,
            end: dense_cfg.n_layers,
        },
        CpuRepackMode::Off,
        GgufStorageMode::PureSafeReader,
        1024 * 1024,
        DEFAULT_ACTIVATION_DECAY,
    )
    .unwrap()
    .expect("profile-driven MoE extension must initialize");
    assert!(prof_ext.telemetry().moe_is_active);
}

#[test]
fn moe_dense_pinned_bytes_uses_assigned_slice_range() {
    let mut cfg = tiny_dense_config();
    cfg.num_experts = 8;
    cfg.num_experts_per_tok = 2;
    cfg.n_layers = 4;
    let profile = ModelMemoryProfile {
        moe_layers: vec![
            MoeLayerGeometry {
                layer_idx: 0,
                num_experts: 8,
                top_k: 2,
                hot_trunk_bytes: 100,
                routed_experts_total_bytes: 1000,
                single_expert_bytes: 100,
                ..Default::default()
            },
            MoeLayerGeometry {
                layer_idx: 1,
                num_experts: 8,
                top_k: 2,
                hot_trunk_bytes: 200,
                routed_experts_total_bytes: 1000,
                single_expert_bytes: 100,
                ..Default::default()
            },
            MoeLayerGeometry {
                layer_idx: 2,
                num_experts: 8,
                top_k: 2,
                hot_trunk_bytes: 300,
                routed_experts_total_bytes: 1000,
                single_expert_bytes: 100,
                ..Default::default()
            },
            MoeLayerGeometry {
                layer_idx: 3,
                num_experts: 8,
                top_k: 2,
                hot_trunk_bytes: 400,
                routed_experts_total_bytes: 1000,
                single_expert_bytes: 100,
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    let ext = MoeCandleExtension::try_new(
        &cfg,
        &profile,
        LayerRange { start: 1, end: 3 },
        CpuRepackMode::Auto,
        GgufStorageMode::PureSafeReader,
        1024 * 1024,
        DEFAULT_ACTIVATION_DECAY,
    )
    .unwrap()
    .expect("MoE extension must initialize");
    assert_eq!(ext.telemetry().moe_dense_pinned_bytes, 500);
}
