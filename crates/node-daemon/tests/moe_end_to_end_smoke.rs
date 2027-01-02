//! End-to-end synthetic M7.1 -> M7.5 MoE pipeline smoke test.

use compute_plane::kv_pool::KvCachePool;
use compute_plane::loader::ModelMemoryProfile;
use compute_plane::moe::{
    compute_role_aware_moe_plan, extract_hf_moe_geometries, CanonicalExpertTensor,
    CpuSimdCapability, DualLayoutPolicy, DualMicroBatchCoordinator, ExpertActivationMap,
    ExpertBranchSplitter, ExpertContribution, QuantWeightDType, QuantizedMoeCpuKernel,
    RooflineExpertSplitter,
};
use compute_plane::offload::{InferencePhase, OffloadCostProfile, OffloadMode, OffloadTelemetry};
use compute_plane::path_safety::{sha256_file_hex, GgufStorageMode};
use compute_plane::{CandleConfig, MoeCandleExtension};
use latency_engine::moe_placement::{
    select_expert_route, EntropyAwareReplicaPlanner, ExpertRouteTarget, LayerActivationSummary,
};
use latency_engine::placement::{DeviceProfile, DeviceTier};
use node_daemon::cli::MoeCliConfig;
use node_daemon::moe_migration::{ExpertMigrationController, MigrationCandidate};
use protocol::moe::{CpuRepackMode, MoeSplitMode};
use protocol::{KvCacheConfig, KvCacheDType, LayerRange};

#[test]
fn end_to_end_m7_1_through_m7_5_pipeline_smoke() {
    // M7.1: Extract GGUF MoE geometries and compute RoleAwareMoePlan
    let mut cfg = CandleConfig::from_hf_json(
        r#"{"vocab_size":256,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":4}"#,
    )
    .unwrap();
    cfg.num_experts = 8;
    cfg.num_experts_per_tok = 2;
    cfg.num_shared_experts = 1;

    let tensors = [
        ("model.layers.0.self_attn.q_proj.weight", 4096u64),
        ("model.layers.0.mlp.gate.weight", 512u64),
        ("model.layers.0.mlp.shared_expert.gate_proj.weight", 2048u64),
        ("model.layers.0.mlp.experts.0.gate_proj.weight", 2048u64),
        ("model.layers.0.mlp.experts.1.gate_proj.weight", 2048u64),
        ("model.layers.0.mlp.experts.2.gate_proj.weight", 2048u64),
        ("model.layers.0.mlp.experts.3.gate_proj.weight", 2048u64),
        ("model.layers.0.mlp.experts.4.gate_proj.weight", 2048u64),
        ("model.layers.0.mlp.experts.5.gate_proj.weight", 2048u64),
        ("model.layers.0.mlp.experts.6.gate_proj.weight", 2048u64),
        ("model.layers.0.mlp.experts.7.gate_proj.weight", 2048u64),
    ];
    let geometries = extract_hf_moe_geometries(&cfg, tensors).unwrap();
    assert_eq!(geometries.len(), 1);
    let profile = ModelMemoryProfile {
        moe_layers: geometries.clone(),
        per_layer_weight_bytes: 4096 + 512 + 2048 + 16384,
        kv_bytes_per_token_per_layer: 256,
        ..Default::default()
    };
    let moe_cli = MoeCliConfig::default();
    let plan = compute_role_aware_moe_plan(
        &profile,
        LayerRange { start: 0, end: 1 },
        moe_cli.split_mode,
        16384,
        64 * 1024,
        128,
        1024,
        2,
        moe_cli.expert_replicas,
    )
    .unwrap();
    assert_eq!(plan.effective_mode, MoeSplitMode::RoleAware);

    // M7.2: Roofline dual-branch split + telemetry
    let cost = OffloadCostProfile::pcie_gen3_x8_default();
    let mut splitter = RooflineExpertSplitter::new(cost, OffloadMode::Auto);
    let mut offload_tel = OffloadTelemetry::default();
    let split = splitter
        .split_active_experts(
            &geometries[0],
            &plan.per_layer_splits[0],
            &[0, 1],
            InferencePhase::Decode,
            None,
        )
        .unwrap();
    RooflineExpertSplitter::record_telemetry(&split, &mut offload_tel);

    // M7.3: DualMicroBatchCoordinator + M2 KvCachePool rollback
    let mut coord =
        DualMicroBatchCoordinator::new("cpu", &geometries[0], 8, 4, 2, 8192, 64 * 1024, 64 * 1024)
            .unwrap();
    let merged = coord
        .execute_layer_step(
            &geometries[0],
            &split,
            &|_exp_id, _slot| Ok(()),
            |_mb, branch, experts| {
                let mut out = Vec::new();
                for &e in experts {
                    out.push(ExpertContribution {
                        token_idx: 0,
                        router_rank: e,
                        expert_id: e,
                        branch,
                        weight: if e == 0 { 0.6 } else { 0.4 },
                        output: vec![if e == 0 { 1.0 } else { 2.0 }; 4],
                    });
                }
                Ok(out)
            },
        )
        .unwrap();
    assert!((merged[0] - 1.4).abs() < 1e-5);

    let mut kv_pool = KvCachePool::new(
        "cpu",
        1,
        2,
        64,
        KvCacheConfig {
            cache_type_k: KvCacheDType::Q8_0,
            cache_type_v: KvCacheDType::Q8_0,
            max_bytes: 1024 * 1024,
            max_tokens: 128,
        },
        2,
    )
    .unwrap();
    coord.rollback_verify_step(&mut kv_pool, 1, 0, 0).unwrap();

    // M7.4: Activation map -> replica planner -> route selection -> migration
    let mut act_map = ExpertActivationMap::new(1, 8, moe_cli.activation_decay).unwrap();
    act_map.record_step(0, &[(0, 0.9), (1, 0.1)]).unwrap();
    let summary = LayerActivationSummary {
        layer_idx: 0,
        normalized_entropy: act_map.layer_normalized_entropy(0).unwrap(),
        expert_scores: act_map.layer_scores(0).unwrap().to_vec(),
    };
    let devices = vec![
        DeviceProfile {
            peer_id: "node-a".to_string(),
            host_id: "host-a".to_string(),
            tier: DeviceTier::GpuVram,
            free_vram_bytes: 64 * 1024 * 1024,
            memory_bw_gbps: 200.0,
            compute_tflops: 20.0,
            link_rtt_ms: 0.5,
            link_jitter_ms: 0.1,
            authenticated: true,
            healthy: true,
            ..DeviceProfile::default()
        },
        DeviceProfile {
            peer_id: "node-b".to_string(),
            host_id: "host-b".to_string(),
            tier: DeviceTier::GpuVram,
            free_vram_bytes: 64 * 1024 * 1024,
            memory_bw_gbps: 200.0,
            compute_tflops: 20.0,
            link_rtt_ms: 0.5,
            link_jitter_ms: 0.1,
            authenticated: true,
            healthy: true,
            ..DeviceProfile::default()
        },
    ];
    let replica_plan = EntropyAwareReplicaPlanner
        .plan_layer(
            &devices,
            None,
            &geometries[0],
            Some(&summary),
            &moe_cli.to_placement_policy(),
        )
        .unwrap();
    let route = select_expert_route(
        "node-a",
        &replica_plan.expert_assignments[0],
        &devices,
        None,
        geometries[0].single_expert_bytes,
        Some(5.0),
        &moe_cli.to_placement_policy(),
    );
    assert!(matches!(
        route.target,
        ExpertRouteTarget::Local | ExpertRouteTarget::RemotePeer { .. }
    ));

    let mut mig_cfg = moe_cli.to_migration_config().unwrap();
    mig_cfg.require_manifest_signature = false;
    let mut mig = ExpertMigrationController::new(mig_cfg).unwrap();
    let mig_plan = mig
        .plan_migrations(
            100,
            10,
            true,
            &[MigrationCandidate {
                layer_idx: 0,
                expert_idx: 0,
                source_peer_id: "node-a".to_string(),
                target_peer_id: "node-b".to_string(),
                shard_bytes: 2048,
                priority_score: 0.9,
                already_covered_by_healthy_replica: false,
            }],
            None,
            &devices,
        )
        .unwrap();
    assert_eq!(mig_plan.planned.len(), 1);

    let tmp = std::env::temp_dir().join("harmony_m7_smoke_shard");
    let _ = std::fs::create_dir_all(&tmp);
    let shard_path = tmp.join("expert_0.gguf");
    std::fs::write(&shard_path, b"GGUF_SYNTHETIC_EXPERT").unwrap();
    let digest = sha256_file_hex(&shard_path).unwrap();
    std::fs::write(tmp.join("SHA256SUMS"), format!("{digest}  expert_0.gguf\n")).unwrap();
    let _ = mig
        .verify_and_activate_expert_shard(&tmp, "expert_0.gguf", None)
        .unwrap();
    let _ = std::fs::remove_dir_all(&tmp);

    // M7.5: QuantizedMoeCpuKernel + DualLayoutPolicy + MoeCandleExtension telemetry
    let w_bytes: Vec<u8> = [1.0f32; 32].iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut layout_policy =
        DualLayoutPolicy::new(CpuRepackMode::Auto, GgufStorageMode::PureSafeReader, 4096);
    let repacked = layout_policy
        .repack_into_separate_copy(
            &CanonicalExpertTensor {
                bytes: &w_bytes,
                dtype: QuantWeightDType::F32,
                rows: 1,
                cols: 32,
                is_cuda_prefill_eligible: false,
                is_moe: true,
            },
            CpuSimdCapability::Avx2,
        )
        .unwrap()
        .unwrap();
    let kernel = QuantizedMoeCpuKernel::new();
    let mut out = [0.0f32; 1];
    kernel
        .gemv_repacked(&repacked, &[1.0f32; 32], &mut out)
        .unwrap();
    assert!((out[0] - 32.0).abs() < 1e-5);

    let mut cfg = CandleConfig::from_hf_json(
        r#"{"vocab_size":256,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":4}"#,
    )
    .unwrap();
    assert!(MoeCandleExtension::try_new(
        &cfg,
        &ModelMemoryProfile::default(),
        protocol::LayerRange {
            start: 0,
            end: cfg.n_layers,
        },
        moe_cli.cpu_repack,
        GgufStorageMode::PureSafeReader,
        4096,
        moe_cli.activation_decay,
    )
    .unwrap()
    .is_none());

    cfg.num_experts = 8;
    cfg.num_experts_per_tok = 2;
    let mut ext = MoeCandleExtension::try_new(
        &cfg,
        &profile,
        protocol::LayerRange {
            start: 0,
            end: cfg.n_layers,
        },
        moe_cli.cpu_repack,
        GgufStorageMode::PureSafeReader,
        4096,
        moe_cli.activation_decay,
    )
    .unwrap()
    .unwrap();
    ext.record_split_step(&split, &offload_tel, 1, mig_plan.total_bytes);
    let tel = ext.telemetry();
    assert!(tel.moe_is_active);
    assert_eq!(tel.moe_replicated_hits, 1);
    assert_eq!(tel.moe_migration_bytes, 2048);
}
