//! Unit and adversarial tests for `moe::geometry` and `moe::plan` (`M7.1`).

use super::*;
use crate::candle_backend::CandleConfig;
use crate::loader::{ModelArtifactFormat, ModelMemoryProfile, ValidatedGgufTensor};
use crate::offload::compute_layer_offload_plan_with_ring_slots;
use candle_core::quantized::GgmlDType;
use protocol::moe::{
    MoeConfigError, MoeLayerGeometry, MoeSplitMode, TensorRole, MAX_EXPERTS_PER_LAYER,
};
use protocol::LayerRange;

fn gguf_tensor(name: &str, byte_len: u64) -> ValidatedGgufTensor {
    ValidatedGgufTensor {
        name: name.to_string(),
        ggml_dtype: GgmlDType::Q4K,
        dims: vec![128, 128],
        offset: 0,
        byte_len,
    }
}

fn dense_cfg(n_layers: u16) -> CandleConfig {
    let mut cfg = CandleConfig::tiny();
    cfg.n_layers = n_layers;
    cfg
}

fn moe_cfg(n_layers: u16, num_experts: u16, top_k: u16, num_shared: u16) -> CandleConfig {
    let mut cfg = CandleConfig::tiny();
    cfg.n_layers = n_layers;
    cfg.num_experts = num_experts;
    cfg.num_experts_per_tok = top_k;
    cfg.moe_intermediate_size = Some(192);
    cfg.num_shared_experts = num_shared;
    cfg
}

#[test]
fn classify_tensor_role_covers_gguf_and_hf_variants() {
    assert_eq!(
        classify_tensor_role("token_embd.weight", false),
        TensorRole::Embedding
    );
    assert_eq!(
        classify_tensor_role("model.embed_tokens.weight", false),
        TensorRole::Embedding
    );
    assert_eq!(
        classify_tensor_role("output_norm.weight", false),
        TensorRole::OutputHead
    );
    assert_eq!(
        classify_tensor_role("lm_head.weight", false),
        TensorRole::OutputHead
    );
    assert_eq!(
        classify_tensor_role("blk.0.ffn_gate_inp.weight", true),
        TensorRole::RouterGate
    );
    assert_eq!(
        classify_tensor_role("model.layers.0.mlp.gate.weight", true),
        TensorRole::RouterGate
    );
    assert_eq!(
        classify_tensor_role("blk.0.ffn_gate_shexp.weight", true),
        TensorRole::SharedExpert
    );
    assert_eq!(
        classify_tensor_role("model.layers.0.mlp.shared_expert.gate_proj.weight", true),
        TensorRole::SharedExpert
    );
    assert_eq!(
        classify_tensor_role("blk.0.ffn_gate_exps.weight", true),
        TensorRole::RoutedExpert { expert_idx: None }
    );
    assert_eq!(
        classify_tensor_role("blk.0.ffn_gate_up_exps.weight", true),
        TensorRole::RoutedExpert { expert_idx: None }
    );
    assert_eq!(
        classify_tensor_role("model.layers.0.mlp.experts.gate_up_proj", true),
        TensorRole::RoutedExpert { expert_idx: None }
    );
    assert_eq!(
        classify_tensor_role("blk.0.ffn_gate.17.weight", true),
        TensorRole::RoutedExpert {
            expert_idx: Some(17)
        }
    );
    assert_eq!(
        classify_tensor_role("model.layers.2.block_sparse_moe.experts.5.w1.weight", true),
        TensorRole::RoutedExpert {
            expert_idx: Some(5)
        }
    );
    assert_eq!(
        classify_tensor_role("blk.0.ffn_gate.weight", false),
        TensorRole::DenseFfn
    );
    assert_eq!(
        classify_tensor_role("model.layers.0.mlp.gate_proj.weight", false),
        TensorRole::DenseFfn
    );
    assert_eq!(
        classify_tensor_role("blk.0.attn_q.weight", true),
        TensorRole::AttentionAndNorm
    );
}

#[test]
fn dense_model_produces_empty_moe_layers_and_zero_overhead_plan() {
    let cfg = dense_cfg(4);
    let tensors = vec![
        gguf_tensor("token_embd.weight", 1_000_000),
        gguf_tensor("blk.0.attn_q.weight", 2_000_000),
        gguf_tensor("blk.0.ffn_gate.weight", 4_000_000),
        gguf_tensor("output.weight", 1_000_000),
    ];
    let geoms = extract_gguf_moe_geometries(&cfg, &tensors).unwrap();
    assert!(geoms.is_empty());

    let profile = ModelMemoryProfile {
        format: ModelArtifactFormat::GgufSingle,
        per_layer_weight_bytes: 6_000_000,
        stage0_embedding_bytes: 1_000_000,
        tail_head_bytes: 1_000_000,
        kv_bytes_per_token_per_layer: 1024,
        quantization_tag: "Q4K".to_string(),
        per_layer_weight_bytes_exact: vec![6_000_000; 4],
        moe_layers: geoms,
    };
    assert!(!profile.is_moe());
    assert!(profile.moe_layer(0).is_none());
    assert_eq!(profile.hot_trunk_slice_bytes(0, 4), 24_000_000);
    assert_eq!(profile.cold_routed_experts_slice_bytes(0, 4), 0);

    let slice = LayerRange::new(0, 4).unwrap();
    let baseline = compute_layer_offload_plan_with_ring_slots(
        &profile, slice, 20_000_000, 32_000_000, 1024, 1_000_000, 2,
    )
    .unwrap();
    let moe_plan = compute_role_aware_moe_plan(
        &profile,
        slice,
        MoeSplitMode::Auto,
        20_000_000,
        32_000_000,
        1024,
        1_000_000,
        2,
        0,
    )
    .unwrap();
    assert_eq!(moe_plan.effective_mode, MoeSplitMode::Layer);
    assert_eq!(moe_plan.fallback_layer_plan, baseline);
    assert_eq!(moe_plan.expert_staging_ring_bytes, 0);
}

#[test]
fn hybrid_and_packed_gguf_plus_hf_moe_geometries_are_exact() {
    // Hybrid model: layer 0 dense, layer 1 MoE with shared expert + packed 3D routed experts.
    let cfg = moe_cfg(2, 8, 2, 1);
    let tensors = vec![
        gguf_tensor("blk.0.attn_q.weight", 1_000_000),
        gguf_tensor("blk.0.ffn_gate.weight", 3_000_000),
        gguf_tensor("blk.1.attn_q.weight", 1_000_000),
        gguf_tensor("blk.1.ffn_gate_inp.weight", 64_000),
        gguf_tensor("blk.1.ffn_gate_shexp.weight", 2_000_000),
        gguf_tensor("blk.1.ffn_gate_up_exps.weight", 16_000_000),
        gguf_tensor("blk.1.ffn_down_exps.weight", 8_000_000),
    ];
    let geoms = extract_gguf_moe_geometries(&cfg, &tensors).unwrap();
    assert_eq!(geoms.len(), 2);
    assert!(!geoms[0].is_moe_layer());
    assert_eq!(geoms[0].hot_trunk_bytes, 4_000_000);
    assert!(geoms[1].is_moe_layer());
    assert!(geoms[1].packed_3d_experts);
    assert_eq!(geoms[1].hot_trunk_bytes, 3_064_000);
    assert_eq!(geoms[1].routed_experts_total_bytes, 24_000_000);
    assert_eq!(geoms[1].single_expert_bytes, 3_000_000);

    // HF Safetensors split-expert layout
    let hf_cfg = moe_cfg(1, 4, 2, 0);
    let hf_entries = vec![
        ("model.layers.0.self_attn.q_proj.weight", 500_000u64),
        ("model.layers.0.mlp.gate.weight", 16_000),
        ("model.layers.0.mlp.experts.0.gate_proj.weight", 1_000_000),
        ("model.layers.0.mlp.experts.1.gate_proj.weight", 1_200_000),
        ("model.layers.0.mlp.experts.2.gate_proj.weight", 1_000_000),
        ("model.layers.0.mlp.experts.3.gate_proj.weight", 1_000_000),
    ];
    let hf_geoms = extract_hf_moe_geometries(&hf_cfg, hf_entries).unwrap();
    assert_eq!(hf_geoms.len(), 1);
    assert!(!hf_geoms[0].packed_3d_experts);
    assert_eq!(hf_geoms[0].hot_trunk_bytes, 516_000);
    assert_eq!(hf_geoms[0].routed_experts_total_bytes, 4_200_000);
    assert_eq!(hf_geoms[0].single_expert_bytes, 1_200_000);
}

#[test]
fn invalid_moe_metadata_and_overflows_return_typed_errors() {
    let mut too_many = moe_cfg(1, MAX_EXPERTS_PER_LAYER + 1, 2, 0);
    assert!(matches!(
        extract_gguf_moe_geometries(&too_many, &[]).unwrap_err(),
        MoeError::Config(MoeConfigError::TooManyExperts { .. })
    ));
    too_many.num_experts = 8;
    too_many.num_experts_per_tok = 0;
    assert!(matches!(
        extract_gguf_moe_geometries(&too_many, &[]).unwrap_err(),
        MoeError::Config(MoeConfigError::InvalidTopK { .. })
    ));
    too_many.num_experts_per_tok = 9;
    assert!(matches!(
        extract_gguf_moe_geometries(&too_many, &[]).unwrap_err(),
        MoeError::Config(MoeConfigError::InvalidTopK { .. })
    ));
    too_many.num_experts = 64;
    too_many.num_experts_per_tok = 33;
    assert!(matches!(
        extract_gguf_moe_geometries(&too_many, &[]).unwrap_err(),
        MoeError::Config(MoeConfigError::InvalidTopK { .. })
    ));

    // Router gate tensor with num_experts == 0 (dense config with router)
    let dense = dense_cfg(1);
    let rogue_router = vec![gguf_tensor("blk.0.ffn_gate_inp.weight", 1024)];
    let router_only = extract_gguf_moe_geometries(&dense, &rogue_router).unwrap();
    assert_eq!(router_only.len(), 1);
    assert!(!router_only[0].is_moe_layer());

    // Routed expert tensors with num_experts == 0
    let rogue = vec![gguf_tensor("blk.0.ffn_gate_exps.weight", 1024)];
    assert!(matches!(
        extract_gguf_moe_geometries(&dense, &rogue).unwrap_err(),
        MoeError::Config(MoeConfigError::MalformedGeometry { layer_idx: 0, .. })
    ));

    // Out-of-range split expert index
    let small_moe = moe_cfg(1, 4, 2, 0);
    let oob_exp = vec![gguf_tensor("blk.0.ffn_gate.4.weight", 1024)];
    assert!(matches!(
        extract_gguf_moe_geometries(&small_moe, &oob_exp).unwrap_err(),
        MoeError::Config(MoeConfigError::InvalidExpertIndex {
            layer_idx: 0,
            expert_idx: 4,
            num_experts: 4
        })
    ));

    // u64::MAX byte overflow
    let overflow_tensors = vec![
        gguf_tensor("blk.0.attn_q.weight", u64::MAX),
        gguf_tensor("blk.0.ffn_gate_inp.weight", 1),
    ];
    assert!(matches!(
        extract_gguf_moe_geometries(&small_moe, &overflow_tensors).unwrap_err(),
        MoeError::Config(MoeConfigError::GeometryOverflow { layer_idx: 0 })
    ));
}

fn sample_moe_profile() -> ModelMemoryProfile {
    let geoms = vec![
        MoeLayerGeometry {
            layer_idx: 0,
            hot_trunk_bytes: 10_000_000,
            ..Default::default()
        },
        MoeLayerGeometry {
            layer_idx: 1,
            num_experts: 8,
            top_k: 2,
            num_shared_experts: 1,
            expert_intermediate_size: 256,
            hot_trunk_bytes: 10_000_000,
            router_gate_bytes: 100_000,
            shared_expert_bytes: 4_000_000,
            routed_experts_total_bytes: 80_000_000,
            single_expert_bytes: 10_000_000,
            packed_3d_experts: true,
        },
    ];
    ModelMemoryProfile {
        format: ModelArtifactFormat::GgufSingle,
        per_layer_weight_bytes: 90_000_000,
        stage0_embedding_bytes: 0,
        tail_head_bytes: 0,
        kv_bytes_per_token_per_layer: 1024,
        quantization_tag: "Q4K".to_string(),
        per_layer_weight_bytes_exact: vec![10_000_000, 90_000_000],
        moe_layers: geoms,
    }
}

#[test]
fn role_aware_plan_pins_hot_trunks_and_splits_routed_experts() {
    let profile = sample_moe_profile();
    assert!(profile.is_moe());
    assert_eq!(profile.hot_trunk_slice_bytes(0, 2), 20_000_000);
    assert_eq!(profile.cold_routed_experts_slice_bytes(0, 2), 80_000_000);

    let slice = LayerRange::new(0, 2).unwrap();
    let plan = compute_role_aware_moe_plan(
        &profile,
        slice,
        MoeSplitMode::Auto,
        75_000_000,
        100_000_000,
        1024,
        5_000_000,
        2,
        0,
    )
    .unwrap();
    assert_eq!(plan.effective_mode, MoeSplitMode::RoleAware);
    assert_eq!(plan.pinned_hot_trunk_vram_bytes, 20_000_000);
    assert_eq!(plan.expert_staging_ring_bytes, 20_000_000);
    assert_eq!(plan.resident_experts_vram_bytes, 30_000_000);
    assert_eq!(plan.offloaded_experts_ram_bytes, 50_000_000);
    assert!(plan.per_layer_splits[0].hot_trunk_on_gpu);
    assert!(plan.per_layer_splits[1].hot_trunk_on_gpu);
    assert_eq!(plan.per_layer_splits[1].gpu_resident_experts, 0..3);
    assert_eq!(plan.per_layer_splits[1].cpu_ram_experts, 3..8);

    let capped = compute_role_aware_moe_plan(
        &profile,
        slice,
        MoeSplitMode::RoleAware,
        75_000_000,
        100_000_000,
        1024,
        5_000_000,
        2,
        1,
    )
    .unwrap();
    assert_eq!(capped.per_layer_splits[1].gpu_resident_experts, 0..1);
    assert_eq!(capped.per_layer_splits[1].cpu_ram_experts, 1..8);

    let full_vram = compute_role_aware_moe_plan(
        &profile,
        slice,
        MoeSplitMode::Auto,
        200_000_000,
        0,
        1024,
        5_000_000,
        2,
        0,
    )
    .unwrap();
    assert_eq!(full_vram.expert_staging_ring_bytes, 0);
    assert_eq!(full_vram.offloaded_experts_ram_bytes, 0);
    assert_eq!(full_vram.per_layer_splits[1].gpu_resident_experts, 0..8);

    let cpu_only = compute_role_aware_moe_plan(
        &profile,
        slice,
        MoeSplitMode::RoleAware,
        0,
        200_000_000,
        1024,
        0,
        2,
        0,
    )
    .unwrap();
    assert!(!cpu_only.per_layer_splits[0].hot_trunk_on_gpu);
    assert_eq!(cpu_only.pinned_hot_trunk_vram_bytes, 0);
    assert_eq!(cpu_only.offloaded_experts_ram_bytes, 100_000_000);
    assert_eq!(cpu_only.per_layer_splits[1].cpu_ram_experts, 0..8);
}

#[test]
fn role_aware_plan_rejects_invalid_budgets_and_bounds() {
    let profile = sample_moe_profile();
    let slice = LayerRange::new(0, 2).unwrap();

    assert!(matches!(
        compute_role_aware_moe_plan(
            &profile,
            slice,
            MoeSplitMode::Auto,
            100_000_000,
            100_000_000,
            64,
            0,
            1,
            0
        ),
        Err(MoeError::Budget(_))
    ));
    assert!(matches!(
        compute_role_aware_moe_plan(
            &profile,
            slice,
            MoeSplitMode::Auto,
            100_000_000,
            100_000_000,
            64,
            0,
            2,
            17
        ),
        Err(MoeError::Budget(_))
    ));
    let empty_slice = LayerRange { start: 2, end: 2 };
    assert!(matches!(
        compute_role_aware_moe_plan(
            &profile,
            empty_slice,
            MoeSplitMode::RoleAware,
            100_000_000,
            100_000_000,
            64,
            0,
            2,
            0
        ),
        Err(MoeError::Budget(_))
    ));
    assert!(matches!(
        compute_role_aware_moe_plan(
            &profile,
            slice,
            MoeSplitMode::RoleAware,
            10_000_000,
            100_000_000,
            64,
            20_000_000,
            2,
            0
        ),
        Err(MoeError::Budget(_))
    ));
    assert!(matches!(
        compute_role_aware_moe_plan(
            &profile,
            slice,
            MoeSplitMode::RoleAware,
            15_000_000,
            100_000_000,
            64,
            0,
            2,
            0
        ),
        Err(MoeError::Budget(_))
    ));
    assert!(matches!(
        compute_role_aware_moe_plan(
            &profile,
            slice,
            MoeSplitMode::RoleAware,
            40_000_000,
            0,
            64,
            0,
            2,
            0
        ),
        Err(MoeError::Budget(_))
    ));
    assert!(matches!(
        compute_role_aware_moe_plan(
            &profile,
            slice,
            MoeSplitMode::RoleAware,
            40_000_000,
            10_000_000,
            64,
            0,
            2,
            0
        ),
        Err(MoeError::Budget(_))
    ));
    assert!(matches!(
        compute_role_aware_moe_plan(
            &profile,
            slice,
            MoeSplitMode::RoleAware,
            0,
            10_000_000,
            64,
            0,
            2,
            0
        ),
        Err(MoeError::Budget(_))
    ));
    let layer_mode = compute_role_aware_moe_plan(
        &profile,
        slice,
        MoeSplitMode::Layer,
        200_000_000,
        200_000_000,
        64,
        0,
        2,
        0,
    )
    .unwrap();
    assert_eq!(layer_mode.effective_mode, MoeSplitMode::Layer);
}

#[test]
fn role_aware_plan_and_geometry_cover_dense_fallback_and_overflow_branches() {
    // Exercise remaining tensor role patterns & non-layer names.
    assert_eq!(
        classify_tensor_role("gate.weight", true),
        TensorRole::RouterGate
    );
    assert_eq!(
        classify_tensor_role("unprefixed_tensor", false),
        TensorRole::AttentionAndNorm
    );
    assert_eq!(
        classify_tensor_role("model.layers.abc.attn_q.weight", false),
        TensorRole::AttentionAndNorm
    );
    assert_eq!(
        classify_tensor_role("blk.nodot", false),
        TensorRole::AttentionAndNorm
    );
    assert_eq!(
        classify_tensor_role("model.layers.nodot", false),
        TensorRole::AttentionAndNorm
    );
    assert_eq!(
        classify_tensor_role("blk.0.ffn_gate.nodot", true),
        TensorRole::DenseFfn
    );
    assert_eq!(
        classify_tensor_role("blk.0.ffn_gate.abc.weight", true),
        TensorRole::DenseFfn
    );
    assert_eq!(
        classify_tensor_role("model.layers.0.experts.nodot", true),
        TensorRole::AttentionAndNorm
    );
    assert_eq!(
        classify_tensor_role("model.layers.0.experts.abc.weight", true),
        TensorRole::AttentionAndNorm
    );
    let _ = extract_gguf_moe_geometries(
        &moe_cfg(1, 4, 2, 0),
        &[
            gguf_tensor("blk.nodot", 10),
            gguf_tensor("blk.abc.attn_q.weight", 10),
            gguf_tensor("model.layers.nodot", 10),
            gguf_tensor("blk.0.ffn_gate_inp.weight", 100),
            gguf_tensor("blk.0.ffn_gate_exps.weight", 400),
        ],
    )
    .unwrap();

    // Dense profile with explicit RoleAware mode (both GPU and CPU-only paths).
    let dense_profile = ModelMemoryProfile {
        format: ModelArtifactFormat::GgufSingle,
        per_layer_weight_bytes: 5_000_000,
        stage0_embedding_bytes: 0,
        tail_head_bytes: 0,
        kv_bytes_per_token_per_layer: 1024,
        quantization_tag: "Q4K".to_string(),
        per_layer_weight_bytes_exact: vec![5_000_000; 2],
        moe_layers: Vec::new(),
    };
    let slice = LayerRange::new(0, 2).unwrap();
    let dense_gpu = compute_role_aware_moe_plan(
        &dense_profile,
        slice,
        MoeSplitMode::RoleAware,
        50_000_000,
        50_000_000,
        64,
        0,
        2,
        0,
    )
    .unwrap();
    assert_eq!(dense_gpu.pinned_hot_trunk_vram_bytes, 10_000_000);
    assert_eq!(dense_gpu.resident_experts_vram_bytes, 0);

    let dense_cpu = compute_role_aware_moe_plan(
        &dense_profile,
        slice,
        MoeSplitMode::RoleAware,
        0,
        50_000_000,
        64,
        0,
        2,
        0,
    )
    .unwrap();
    assert!(!dense_cpu.per_layer_splits[0].hot_trunk_on_gpu);
    assert_eq!(dense_cpu.offloaded_experts_ram_bytes, 10_000_000);

    // Layer mode error propagation
    assert!(matches!(
        compute_role_aware_moe_plan(
            &dense_profile,
            slice,
            MoeSplitMode::Layer,
            0,
            0,
            64,
            0,
            2,
            0
        ),
        Err(MoeError::Budget(_))
    ));

    // Overflow in KV cache & expert staging ring & zero single_expert_bytes
    let mut zero_single_profile = sample_moe_profile();
    zero_single_profile.moe_layers[1].single_expert_bytes = 0;
    let zero_single_plan = compute_role_aware_moe_plan(
        &zero_single_profile,
        slice,
        MoeSplitMode::RoleAware,
        25_000_000,
        100_000_000,
        64,
        0,
        2,
        0,
    )
    .unwrap();
    assert_eq!(
        zero_single_plan.per_layer_splits[1].gpu_resident_experts,
        0..8
    );

    let mut huge_ring_profile = sample_moe_profile();
    huge_ring_profile.moe_layers[1].single_expert_bytes = u64::MAX;
    assert!(matches!(
        compute_role_aware_moe_plan(
            &huge_ring_profile,
            slice,
            MoeSplitMode::RoleAware,
            25_000_000,
            100_000_000,
            64,
            0,
            2,
            0
        ),
        Err(MoeError::Budget(_))
    ));

    let mut huge_kv_profile = sample_moe_profile();
    huge_kv_profile.kv_bytes_per_token_per_layer = u64::MAX;
    assert!(matches!(
        compute_role_aware_moe_plan(
            &huge_kv_profile,
            slice,
            MoeSplitMode::RoleAware,
            200_000_000,
            100_000_000,
            64,
            0,
            2,
            0
        ),
        Err(MoeError::Budget(_))
    ));
}
