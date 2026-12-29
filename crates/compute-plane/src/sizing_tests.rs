use super::*;
use crate::loader::ModelArtifactFormat;
use protocol::moe::MoeLayerGeometry;

fn qwen25_1_5b_config() -> CandleConfig {
    let mut cfg = CandleConfig::tiny();
    cfg.n_layers = 28;
    cfg.hidden_size = 1536;
    cfg.intermediate_size = 8960;
    cfg.vocab_size = 151936;
    cfg.n_heads = 12;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 128;
    cfg
}

fn qwen3_30b_a3b_config() -> CandleConfig {
    let mut cfg = CandleConfig::tiny();
    cfg.n_layers = 48;
    cfg.hidden_size = 2048;
    cfg.intermediate_size = 6144;
    cfg.vocab_size = 151936;
    cfg.n_heads = 32;
    cfg.n_kv_heads = 4;
    cfg.head_dim = 128;
    cfg.num_experts = 128;
    cfg.num_experts_per_tok = 8;
    cfg.moe_intermediate_size = Some(768);
    cfg
}

#[test]
fn stage_overhead_is_charged_only_to_stage0_and_terminal_without_tie_double_count() {
    let cfg = qwen25_1_5b_config();
    let spec = ModelMemorySpec::from_candle_config(&cfg, 2.0, true);
    let mid = spec.slice_bytes(4, 10, 2048, KvQuantMode::Fp16, false);
    assert_eq!(mid.stage0_embed_bytes, 0);
    assert_eq!(mid.tail_head_bytes, 0);

    let first = spec.slice_bytes(0, 14, 2048, KvQuantMode::Fp16, false);
    assert_eq!(first.stage0_embed_bytes, spec.embed_bytes);
    assert_eq!(first.tail_head_bytes, 0);

    let last = spec.slice_bytes(14, 28, 2048, KvQuantMode::Fp16, false);
    assert_eq!(last.stage0_embed_bytes, 0);
    assert_eq!(last.tail_head_bytes, spec.head_bytes);

    let whole = spec.slice_bytes(0, 28, 2048, KvQuantMode::Fp16, false);
    assert_eq!(whole.stage0_embed_bytes, spec.embed_bytes);
    assert_eq!(
        whole.tail_head_bytes,
        spec.head_bytes.saturating_sub(spec.embed_bytes)
    );
}

#[test]
fn moe_spec_separates_pinned_trunk_from_routed_experts_and_prefers_exact_profile() {
    let cfg = qwen3_30b_a3b_config();
    let spec = ModelMemorySpec::from_candle_config(&cfg, 0.5625, false);
    assert!(spec.is_moe_layer(0));
    assert!(spec.per_layer_expert_bytes[0] > spec.per_layer_pinned_bytes[0] * 10);

    let mut profile = ModelMemoryProfile {
        format: ModelArtifactFormat::GgufSingle,
        per_layer_weight_bytes: 380 * 1024 * 1024,
        stage0_embedding_bytes: 175 * 1024 * 1024,
        tail_head_bytes: 176 * 1024 * 1024,
        kv_bytes_per_token_per_layer: 4096,
        quantization_tag: "Q4_K_M".into(),
        per_layer_weight_bytes_exact: vec![380 * 1024 * 1024; 48],
        moe_layers: vec![
            MoeLayerGeometry {
                layer_idx: 0,
                num_experts: 128,
                top_k: 8,
                hot_trunk_bytes: 20 * 1024 * 1024,
                routed_experts_total_bytes: 360 * 1024 * 1024,
                ..MoeLayerGeometry::default()
            };
            48
        ],
    };
    profile.moe_layers[0].layer_idx = 0;
    let exact_spec = ModelMemorySpec::from_memory_profile(&cfg, &profile, false);
    assert_eq!(exact_spec.embed_bytes, 175 * 1024 * 1024);
    assert_eq!(exact_spec.head_bytes, 176 * 1024 * 1024);
    assert_eq!(exact_spec.per_layer_pinned_bytes[0], 20 * 1024 * 1024);
    assert_eq!(exact_spec.per_layer_expert_bytes[0], 360 * 1024 * 1024);
}

#[test]
fn kv_reserve_applies_turboquant_compression_on_cpu_auto() {
    let cfg = qwen25_1_5b_config();
    let spec = ModelMemorySpec::from_candle_config(&cfg, 2.0, true);
    let gpu_kv = spec.kv_reserve_bytes(14, 2048, KvQuantMode::Auto, false);
    let cpu_kv = spec.kv_reserve_bytes(14, 2048, KvQuantMode::Auto, true);
    assert!(gpu_kv > cpu_kv * 4);
}

#[test]
fn spillover_recommendation_respects_gpu_only_and_ram_cap() {
    let cfg = qwen3_30b_a3b_config();
    let spec = ModelMemorySpec::from_candle_config(&cfg, 0.5625, false);
    let slice = spec.slice_bytes(0, 16, 2048, KvQuantMode::Fp16, false);

    // Fits in 12 GB VRAM -> GpuOnly, 0 RAM offload.
    let fits =
        ModelMemorySpec::recommend_spillover(&slice, 12_288, 16_384, true, 256, None).unwrap();
    assert!(fits.fits_strictly_in_vram);
    assert_eq!(fits.recommended_ram_offload_mb, 0);

    // Exceeds 4096 MB VRAM with forced GpuOnly -> must error loudly.
    let forced_err = ModelMemorySpec::recommend_spillover(
        &slice,
        4096,
        16_384,
        true,
        256,
        Some(SpilloverPolicy::GpuOnly),
    )
    .unwrap_err();
    assert!(forced_err.contains("gpu-only"));

    // Exceeds 4096 MB VRAM without GpuOnly -> recommends GpuPreferred with exact RAM offload.
    let spilled =
        ModelMemorySpec::recommend_spillover(&slice, 4096, 16_384, true, 256, None).unwrap();
    assert!(!spilled.fits_strictly_in_vram);
    assert_eq!(spilled.policy, SpilloverPolicy::GpuPreferred);
    assert!(spilled.recommended_ram_offload_mb > 0);
}
