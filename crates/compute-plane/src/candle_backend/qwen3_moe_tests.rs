//! Unit tests for `qwen3_moe` / `qwen3moe` execution, QK-norm, 3D GGUF expert slicing,
//! unsupported `ggml_type` diagnostics, `MoeCandleExtension` wiring, and multi-stage slicing (`M7.6`).

use super::*;
use crate::candle_backend::model::select_topk_routes;
use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
use candle_core::{Device, Tensor};
use candle_nn::ops::rms_norm;
use protocol::moe::{CpuRepackMode, MoeSplitMode};
use protocol::{InferenceEngine, SessionId, TensorPayload};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};

fn tiny_qwen3_moe_cfg(n_layers: u16) -> CandleConfig {
    let mut cfg = CandleConfig::tiny();
    cfg.n_layers = n_layers;
    cfg.hidden_size = 64;
    cfg.intermediate_size = 128;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 32; // explicit head_dim != hidden_size / n_heads (32 != 16)
    cfg.num_experts = 4;
    cfg.num_experts_per_tok = 2;
    cfg.moe_intermediate_size = Some(64);
    cfg.norm_topk_prob = true;
    cfg.attn_bias = false;
    cfg
}

#[test]
fn qwen3_moe_config_parsing_hf_and_gguf_and_validation() {
    let hf_json = r#"{
        "model_type": "qwen3_moe",
        "vocab_size": 1024,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "moe_intermediate_size": 768,
        "num_hidden_layers": 4,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "mlp_only_layers": [0],
        "decoder_sparse_step": 1,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0
    }"#;
    let cfg = CandleConfig::from_hf_json(hf_json).expect("valid qwen3_moe HF config");
    assert_eq!(cfg.head_dim, 128);
    assert_ne!(cfg.head_dim, cfg.hidden_size / cfg.n_heads);
    assert!(
        !cfg.attn_bias,
        "qwen3_moe must default attention_bias to false"
    );
    assert!(
        cfg.norm_topk_prob,
        "qwen3_moe must default norm_topk_prob to true"
    );
    assert_eq!(cfg.num_experts, 128);
    assert_eq!(cfg.num_experts_per_tok, 8);
    assert_eq!(cfg.moe_intermediate_size, Some(768));
    assert!(!cfg.is_moe_layer(0), "layer 0 is in mlp_only_layers");
    assert!(cfg.is_moe_layer(1));

    // Missing MoE metadata must fail fast.
    let bad_hf = r#"{
        "model_type": "qwen3_moe",
        "vocab_size": 1024,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": 4,
        "num_attention_heads": 32,
        "num_key_value_heads": 4
    }"#;
    assert!(CandleConfig::from_hf_json(bad_hf).is_err());

    // GGUF qwen3moe metadata with explicit key_length != embedding_length / head_count.
    let tmp = std::env::temp_dir().join(format!("harmony-qwen3moe-cfg-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let gguf_path = tmp.join("cfg.gguf");
    let emb_t = Tensor::zeros((260, 64), candle_core::DType::F32, &Device::Cpu).unwrap();
    let emb_q = QTensor::quantize(&emb_t, GgmlDType::F32).unwrap();
    let md = vec![
        (
            "general.architecture",
            gguf_file::Value::String("qwen3moe".into()),
        ),
        ("qwen3moe.embedding_length", gguf_file::Value::U32(64)),
        ("qwen3moe.feed_forward_length", gguf_file::Value::U32(128)),
        ("qwen3moe.block_count", gguf_file::Value::U32(2)),
        ("qwen3moe.attention.head_count", gguf_file::Value::U32(4)),
        ("qwen3moe.attention.head_count_kv", gguf_file::Value::U32(2)),
        ("qwen3moe.attention.key_length", gguf_file::Value::U32(32)),
        ("qwen3moe.expert_count", gguf_file::Value::U32(8)),
        ("qwen3moe.expert_used_count", gguf_file::Value::U32(2)),
        (
            "qwen3moe.expert_feed_forward_length",
            gguf_file::Value::U32(64),
        ),
    ];
    let md_refs: Vec<(&str, &gguf_file::Value)> = md.iter().map(|(k, v)| (*k, v)).collect();
    let tensor_refs = vec![("token_embd.weight", &emb_q)];
    gguf_file::write(
        &mut File::create(&gguf_path).unwrap(),
        &md_refs,
        &tensor_refs,
    )
    .unwrap();

    let (_, gguf_cfg) = GgufWeights::open(&gguf_path).expect("valid qwen3moe GGUF");
    assert_eq!(gguf_cfg.head_dim, 32);
    assert!(!gguf_cfg.attn_bias);
    assert!(gguf_cfg.norm_topk_prob);
    assert_eq!(gguf_cfg.num_experts, 8);
    assert_eq!(gguf_cfg.num_experts_per_tok, 2);
    assert_eq!(gguf_cfg.moe_intermediate_size, Some(64));
    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn qk_norm_applied_before_rope_matches_fp32_reference_and_changes_logits() {
    let head_dim = 8usize;
    let eps = 1e-6f32;
    let q = Tensor::from_vec(
        (0..2 * 3 * head_dim)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.4)
            .collect::<Vec<_>>(),
        (1, 2, 3, head_dim),
        &Device::Cpu,
    )
    .unwrap();
    let w = Tensor::from_vec(
        (0..head_dim)
            .map(|i| 0.8 + i as f32 * 0.05)
            .collect::<Vec<_>>(),
        head_dim,
        &Device::Cpu,
    )
    .unwrap();
    let got = rms_norm(&q.contiguous().unwrap(), &w, eps).unwrap();
    let q_vec = q.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let w_vec = w.to_vec1::<f32>().unwrap();
    let got_vec = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    for chunk_idx in 0..(2 * 3) {
        let base = chunk_idx * head_dim;
        let slice = &q_vec[base..base + head_dim];
        let mean_sq = slice.iter().map(|v| v * v).sum::<f32>() / (head_dim as f32);
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
        for d in 0..head_dim {
            let expected = slice[d] * inv_rms * w_vec[d];
            assert!(
                (got_vec[base + d] - expected).abs() < 1e-5,
                "mismatch at [{chunk_idx}, {d}]: got {}, expected {expected}",
                got_vec[base + d]
            );
        }
    }

    let cfg_with_qk = tiny_qwen3_moe_cfg(2);
    let mut with_qk = CandleSliceBackend::from_tiny_config(cfg_with_qk.clone(), 42).unwrap();
    with_qk.load_layer_slice(0, 2).await.unwrap();
    let out_with = with_qk
        .forward_activations(TensorPayload::from_token_ids(&[1, 5, 9]), SessionId(1))
        .await
        .unwrap()
        .to_f32()
        .unwrap();

    struct NoQkNorm(TinyWeights);
    impl WeightSource for NoQkNorm {
        fn layout(&self) -> Layout {
            self.0.layout()
        }
        fn contains(&self, name: &str) -> bool {
            if name.ends_with("q_norm.weight") || name.ends_with("k_norm.weight") {
                return false;
            }
            self.0.contains(name)
        }
        fn load(&self, name: &str, device: &Device) -> CResult<Tensor> {
            self.0.load(name, device)
        }
    }
    let mut without_qk = CandleSliceBackend::new(
        cfg_with_qk.clone(),
        std::sync::Arc::new(NoQkNorm(TinyWeights {
            cfg: cfg_with_qk,
            seed: 42,
        })),
    )
    .unwrap();
    without_qk.load_layer_slice(0, 2).await.unwrap();
    let out_without = without_qk
        .forward_activations(TensorPayload::from_token_ids(&[1, 5, 9]), SessionId(2))
        .await
        .unwrap()
        .to_f32()
        .unwrap();

    let max_diff = out_with
        .iter()
        .zip(out_without.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff > 1e-3,
        "omitting QK-norm must measurably change logits (max_diff={max_diff})"
    );
}

#[test]
fn gguf_3d_expert_slicing_matches_2d_and_rejects_malformed_bytes() {
    let tmp = std::env::temp_dir().join(format!("harmony-qwen3moe-slice-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let num_experts = 3usize;
    let out_dim = 4usize;
    let in_dim = 256usize;

    for (tag, dtype) in [
        ("q4_0", GgmlDType::Q4_0),
        ("q8_0", GgmlDType::Q8_0),
        ("q4k", GgmlDType::Q4K),
    ] {
        let mut experts_2d = Vec::with_capacity(num_experts);
        let mut flat_data = Vec::with_capacity(num_experts * out_dim * in_dim);
        for e in 0..num_experts {
            let vals: Vec<f32> = (0..out_dim * in_dim)
                .map(|idx| (((e * 37 + idx) % 29) as f32 - 14.0) * 0.05)
                .collect();
            flat_data.extend_from_slice(&vals);
            let t2 = Tensor::from_vec(vals, (out_dim, in_dim), &Device::Cpu).unwrap();
            experts_2d.push(QTensor::quantize(&t2, dtype).unwrap());
        }
        let t3 = Tensor::from_vec(flat_data, (num_experts, out_dim, in_dim), &Device::Cpu).unwrap();
        let q3 = QTensor::quantize(&t3, dtype).unwrap();
        let emb = QTensor::quantize(
            &Tensor::zeros((16, in_dim), candle_core::DType::F32, &Device::Cpu).unwrap(),
            GgmlDType::F32,
        )
        .unwrap();

        let gguf_path = tmp.join(format!("experts_{tag}.gguf"));
        let md = vec![
            (
                "general.architecture",
                gguf_file::Value::String("qwen3moe".into()),
            ),
            (
                "qwen3moe.embedding_length",
                gguf_file::Value::U32(in_dim as u32),
            ),
            (
                "qwen3moe.feed_forward_length",
                gguf_file::Value::U32(out_dim as u32),
            ),
            ("qwen3moe.block_count", gguf_file::Value::U32(1)),
            ("qwen3moe.attention.head_count", gguf_file::Value::U32(4)),
            ("qwen3moe.attention.head_count_kv", gguf_file::Value::U32(2)),
            ("qwen3moe.attention.key_length", gguf_file::Value::U32(64)),
            (
                "qwen3moe.expert_count",
                gguf_file::Value::U32(num_experts as u32),
            ),
            ("qwen3moe.expert_used_count", gguf_file::Value::U32(2)),
            (
                "qwen3moe.expert_feed_forward_length",
                gguf_file::Value::U32(out_dim as u32),
            ),
        ];
        let md_refs: Vec<(&str, &gguf_file::Value)> = md.iter().map(|(k, v)| (*k, v)).collect();
        let mut tensor_refs: Vec<(String, &QTensor)> = vec![
            ("token_embd.weight".into(), &emb),
            ("blk.0.ffn_gate_exps.weight".into(), &q3),
        ];
        for (e, qt) in experts_2d.iter().enumerate() {
            tensor_refs.push((format!("blk.0.ffn_gate.{e}.weight"), qt));
        }
        let refs: Vec<(&str, &QTensor)> =
            tensor_refs.iter().map(|(n, t)| (n.as_str(), *t)).collect();
        gguf_file::write(&mut File::create(&gguf_path).unwrap(), &md_refs, &refs).unwrap();

        let (weights, _) = GgufWeights::open(&gguf_path).unwrap();
        let probe = Tensor::from_vec(
            (0..in_dim)
                .map(|i| (i % 11) as f32 * 0.1)
                .collect::<Vec<_>>(),
            (1, in_dim),
            &Device::Cpu,
        )
        .unwrap();

        for e in 0..num_experts {
            let sliced_qm = weights
                .load_expert_qmatmul(
                    "blk.0.ffn_gate_exps.weight",
                    "nonexistent",
                    e,
                    num_experts,
                    &Device::Cpu,
                )
                .unwrap()
                .expect("sliced QMatMul");
            let ref_qm = weights
                .load_qmatmul(&format!("blk.0.ffn_gate.{e}.weight"), &Device::Cpu)
                .unwrap()
                .expect("2D ref QMatMul");
            let sliced_out = candle_core::Module::forward(&sliced_qm, &probe)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let ref_out = candle_core::Module::forward(&ref_qm, &probe)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            assert_eq!(
                sliced_out, ref_out,
                "3D slice mismatch for {tag} expert {e}"
            );
        }

        assert!(weights
            .load_expert_raw(
                "blk.0.ffn_gate_exps.weight",
                "nonexistent",
                0,
                num_experts + 1
            )
            .is_err());
        assert!(weights
            .load_expert_raw(
                "blk.0.ffn_gate_exps.weight",
                "nonexistent",
                num_experts,
                num_experts
            )
            .is_err());
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn gguf_unsupported_dtype_fails_fast_with_tensor_and_id() {
    let tmp = std::env::temp_dir().join(format!("harmony-qwen3moe-iq-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let gguf_path = tmp.join("bad_iq.gguf");

    // Build a minimal valid GGUF v3 file with 1 tensor (`blk.0.ffn_gate_exps.weight`) of F32,
    // then patch its ggml_type field from 0 (F32) to 20 (IQ4_NL, unsupported in Candle 0.11.1).
    let t = Tensor::zeros((4, 32), candle_core::DType::F32, &Device::Cpu).unwrap();
    let q = QTensor::quantize(&t, GgmlDType::F32).unwrap();
    let tensor_refs = vec![("blk.0.ffn_gate_exps.weight", &q)];
    gguf_file::write(&mut File::create(&gguf_path).unwrap(), &[], &tensor_refs).unwrap();

    let mut raw = Vec::new();
    File::open(&gguf_path)
        .unwrap()
        .read_to_end(&mut raw)
        .unwrap();
    // In GGUF v3 with 0 metadata KVs and 1 tensor:
    // header = 24 bytes, then u64 name_len, name bytes, u32 n_dims (2), u64 d0, u64 d1, u32 ggml_type (0).
    let name = b"blk.0.ffn_gate_exps.weight";
    let dtype_offset = 24 + 8 + name.len() + 4 + 16;
    assert_eq!(&raw[dtype_offset..dtype_offset + 4], &0u32.to_le_bytes());
    raw[dtype_offset..dtype_offset + 4].copy_from_slice(&20u32.to_le_bytes());
    let mut f = File::create(&gguf_path).unwrap();
    f.seek(SeekFrom::Start(0)).unwrap();
    f.write_all(&raw).unwrap();
    drop(f);

    let err = GgufWeights::open(&gguf_path)
        .err()
        .expect("IQ4_NL dtype 20 must fail fast");
    let msg = err.to_string();
    assert!(
        msg.contains("blk.0.ffn_gate_exps.weight") && msg.contains("20"),
        "error must name tensor and ggml_type ID: {msg}"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn moe_topk_routing_tiebreak_and_norm_topk_prob_match_reference() {
    // Ties at 0.25 across experts 1, 2, 3 must deterministically pick lowest expert indices (1, 2).
    let probs = [0.10f32, 0.25, 0.25, 0.25, 0.15];
    let normed = select_topk_routes(&probs, 2, true);
    assert_eq!(normed.len(), 2);
    assert_eq!(normed[0].0, 1);
    assert_eq!(normed[1].0, 2);
    assert!((normed[0].1 - 0.5).abs() < 1e-6);
    assert!((normed[1].1 - 0.5).abs() < 1e-6);

    let unnormed = select_topk_routes(&probs, 2, false);
    assert_eq!(unnormed, vec![(1, 0.25), (2, 0.25)]);
}

#[tokio::test]
async fn moe_forward_dual_branch_and_extension_telemetry_work() {
    let cfg = tiny_qwen3_moe_cfg(2);
    let mut backend = CandleSliceBackend::from_tiny_config(cfg.clone(), 77)
        .unwrap()
        .with_moe_split_mode(MoeSplitMode::RoleAware)
        .with_moe_cpu_repack(CpuRepackMode::Auto)
        .with_moe_expert_replicas(2)
        .with_moe_activation_decay(0.25);
    backend.load_layer_slice(0, 2).await.unwrap();

    let out = backend
        .forward_activations(TensorPayload::from_token_ids(&[2, 7, 13]), SessionId(1))
        .await
        .unwrap();
    assert_eq!(out.shape, vec![1, 3, cfg.vocab_size as u32]);
    let logits = out.to_f32().unwrap();
    assert!(logits.iter().all(|v| v.is_finite()));

    let tel = backend.moe_telemetry();
    assert!(tel.moe_is_active, "MoE telemetry must be active");
    assert!(
        tel.moe_cpu_branch_experts + tel.moe_gpu_branch_experts > 0,
        "expected non-zero expert branch count: {tel:?}"
    );
    assert_eq!(tel.moe_remote_expert_hops, 0);
}

#[tokio::test]
async fn qwen3_moe_multistage_half_open_slicing_matches_unsplit_logits() {
    let cfg = tiny_qwen3_moe_cfg(4);
    let prompt = [3u32, 11, 23, 5];

    let mut full = CandleSliceBackend::from_tiny_config(cfg.clone(), 101).unwrap();
    full.load_layer_slice(0, 4).await.unwrap();
    let full_logits = full
        .forward_activations(TensorPayload::from_token_ids(&prompt), SessionId(1))
        .await
        .unwrap()
        .to_f32()
        .unwrap();

    let mut s0 = CandleSliceBackend::from_tiny_config(cfg.clone(), 101).unwrap();
    s0.load_layer_slice(0, 2).await.unwrap();
    let hidden = s0
        .forward_activations(TensorPayload::from_token_ids(&prompt), SessionId(2))
        .await
        .unwrap();
    assert_eq!(
        hidden.shape,
        vec![1, prompt.len() as u32, cfg.hidden_size as u32]
    );

    let mut s1 = CandleSliceBackend::from_tiny_config(cfg.clone(), 101).unwrap();
    s1.load_layer_slice(2, 4).await.unwrap();
    let split_logits = s1
        .forward_activations(hidden, SessionId(2))
        .await
        .unwrap()
        .to_f32()
        .unwrap();

    assert_eq!(full_logits.len(), split_logits.len());
    let max_diff = full_logits
        .iter()
        .zip(split_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "split [0,2)+[2,4) logits must match unsplit [0,4) (max_diff={max_diff})"
    );
}

#[test]
fn linear_weight_device_inspection_and_context_error_reporting() {
    use super::model::LinearWeight;
    use candle_core::quantized::{GgmlDType, QMatMul, QTensor};

    let w = Tensor::zeros((8, 32), candle_core::DType::F32, &Device::Cpu).unwrap();
    let qt = QTensor::quantize(&w, GgmlDType::Q4_0).unwrap();
    let lw = LinearWeight::Quantized(QMatMul::from_qtensor(qt).unwrap());
    assert!(lw.device().is_cpu());
    assert_eq!(lw.kind_label(), "qtensor");

    // Deliberate k-dimension mismatch (input k=31 vs weight k=32) must include structured context.
    let bad_x = Tensor::zeros((1, 31), candle_core::DType::F32, &Device::Cpu).unwrap();
    let err = lw
        .forward_with_context(&bad_x, "layer=7 moe_expert=2 op=gate_proj")
        .unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("layer=7 moe_expert=2 op=gate_proj")
            && msg.contains("qtensor")
            && msg.contains("input=Cpu")
            && msg.contains("weight=Cpu"),
        "expected structured context in error, got: {msg}"
    );
}

#[test]
fn moe_expert_cache_respects_linear_device_and_reloads_on_mismatch() {
    use super::model::{CachedExpertWeights, LinearWeight, MoeLayer};
    use std::sync::{Arc, Mutex};

    let cfg = tiny_qwen3_moe_cfg(1);
    let weights = TinyWeights {
        cfg: cfg.clone(),
        seed: 55,
    };
    let router_t = Tensor::zeros(
        (cfg.hidden_size, cfg.num_experts as usize),
        candle_core::DType::F32,
        &Device::Cpu,
    )
    .unwrap();
    let moe = MoeLayer {
        layer_idx: 0,
        router_t,
        router_bias: None,
        gpu_expert_pool: Arc::new(Mutex::new(
            crate::moe::vram_cache::BoundedGpuExpertPool::new(0),
        )),
        expert_cache: Arc::new(Mutex::new(super::model::ExpertLruCache::with_capacity(
            super::model::DEFAULT_EXPERT_CACHE_CAP,
        ))),
    };

    // Seed expert 0 with linear weights whose `linear_device` is `None` (simulating a
    // different/unknown device) and wrong shape, so reusing it would fail.
    let bad_w =
        LinearWeight::Dense(Tensor::zeros((1, 1), candle_core::DType::F32, &Device::Cpu).unwrap());
    {
        let mut cache = super::lock(&moe.expert_cache);
        cache.upsert(
            0,
            CachedExpertWeights {
                linear_device: None,
                gate_linear: Some(bad_w.clone()),
                up_linear: Some(bad_w.clone()),
                down_linear: Some(bad_w),
                gate_raw: None,
                up_raw: None,
                down_raw: None,
                gate_repacked: None,
                up_repacked: None,
                down_repacked: None,
                gate_repacked_matrix: None,
                up_repacked_matrix: None,
                down_repacked_matrix: None,
            },
        );
    }

    let tok = Tensor::ones((1, cfg.hidden_size), candle_core::DType::F32, &Device::Cpu).unwrap();
    let out = moe
        .exec_expert_linear(&cfg, &weights, 0, &tok, &Device::Cpu)
        .expect("load_or_get_expert must reload when cached linear_device does not match");
    assert_eq!(out.len(), cfg.hidden_size);
    assert!(out.iter().all(|v| v.is_finite()));

    let cache = super::lock(&moe.expert_cache);
    let entry = cache
        .entries
        .get(&0)
        .map(|(_, e)| e)
        .expect("expert 0 cached");
    assert!(
        entry
            .linear_device
            .as_ref()
            .is_some_and(|d| d.same_device(&Device::Cpu)),
        "cached linear_device must be updated to Cpu"
    );
}

#[tokio::test]
async fn moe_cpu_cache_budget_scales_above_16_and_eliminates_evictions() {
    let mut cfg = tiny_qwen3_moe_cfg(2);
    cfg.num_experts = 32;
    cfg.num_experts_per_tok = 4;

    let mut backend = CandleSliceBackend::from_tiny_config(cfg.clone(), 77)
        .unwrap()
        .with_moe_split_mode(MoeSplitMode::RoleAware)
        .with_moe_cpu_repack(CpuRepackMode::Off)
        .with_moe_cpu_cache_bytes(256 * 1024 * 1024)
        .with_usable_vram_bytes(0);
    backend.load_layer_slice(0, 2).await.unwrap();

    let prefill: Vec<u32> = (0..12).map(|i| i % cfg.vocab_size as u32).collect();
    let _ = backend
        .forward_activations(TensorPayload::from_token_ids(&prefill), SessionId(21))
        .await
        .unwrap();
    for step in 0..8u32 {
        let tok = (step + 1) % cfg.vocab_size as u32;
        let _ = backend
            .forward_activations(
                TensorPayload::from_token_ids(&[tok]).with_sequence_offset(12 + step),
                SessionId(21),
            )
            .await
            .unwrap();
    }

    let (hits, misses, evictions) = backend.expert_cache_stats();
    assert!(hits > 0, "expected CPU expert cache hits, got {hits}");
    assert!(misses > 0, "expected CPU expert cache misses, got {misses}");
    assert_eq!(
        evictions, 0,
        "expected 0 evictions with 256 MiB CPU cache budget, got {evictions}"
    );
}

#[tokio::test]
async fn moe_cpu_ram_offload_and_role_aware_split_survive_prefill_and_decode() {
    let cfg = tiny_qwen3_moe_cfg(2);
    let mut backend = CandleSliceBackend::from_tiny_config(cfg.clone(), 88)
        .unwrap()
        .with_moe_split_mode(MoeSplitMode::RoleAware)
        .with_moe_cpu_repack(CpuRepackMode::Auto)
        .with_moe_expert_replicas(2)
        .with_ram_offload_bytes(64 * 1024 * 1024)
        .with_usable_vram_bytes(0);
    backend.load_layer_slice(0, 2).await.unwrap();

    // Prefill (t = 3 > 1)
    let prefill = backend
        .forward_activations(TensorPayload::from_token_ids(&[1, 4, 9]), SessionId(11))
        .await
        .unwrap()
        .to_f32()
        .unwrap();
    assert_eq!(prefill.len(), 3 * cfg.vocab_size);
    assert!(prefill.iter().all(|v| v.is_finite()));

    // Decode (t = 1 at offset = 3)
    let decode = backend
        .forward_activations(
            TensorPayload::from_token_ids(&[6]).with_sequence_offset(3),
            SessionId(11),
        )
        .await
        .unwrap()
        .to_f32()
        .unwrap();
    assert_eq!(decode.len(), cfg.vocab_size);
    assert!(decode.iter().all(|v| v.is_finite()));
}

#[tokio::test]
#[ignore = "opt-in MoE profiling microbenchmark: cargo test -p compute-plane moe_profiling_microbenchmark -- --ignored --nocapture"]
async fn moe_profiling_microbenchmark() {
    let mut cfg = tiny_qwen3_moe_cfg(4);
    cfg.num_experts = 32;
    cfg.num_experts_per_tok = 4;
    cfg.hidden_size = 256;
    cfg.intermediate_size = 512;
    cfg.moe_intermediate_size = Some(256);

    let mut backend = CandleSliceBackend::from_tiny_config(cfg.clone(), 42)
        .unwrap()
        .with_moe_split_mode(MoeSplitMode::RoleAware)
        .with_moe_cpu_repack(CpuRepackMode::Auto)
        .with_moe_expert_replicas(2)
        .with_ram_offload_bytes(256 * 1024 * 1024)
        .with_usable_vram_bytes(0);
    let load_t0 = std::time::Instant::now();
    backend.load_layer_slice(0, 4).await.unwrap();
    let load_ms = load_t0.elapsed().as_secs_f64() * 1000.0;

    let prefill_tokens: Vec<u32> = (1..=16).map(|i| i % cfg.vocab_size as u32).collect();
    let prefill_t0 = std::time::Instant::now();
    let _ = backend
        .forward_activations(
            TensorPayload::from_token_ids(&prefill_tokens),
            SessionId(99),
        )
        .await
        .unwrap();
    let prefill_ms = prefill_t0.elapsed().as_secs_f64() * 1000.0;

    let decode_t0 = std::time::Instant::now();
    for step in 0..16u32 {
        let tok = (step + 3) % cfg.vocab_size as u32;
        let _ = backend
            .forward_activations(
                TensorPayload::from_token_ids(&[tok]).with_sequence_offset(16 + step),
                SessionId(99),
            )
            .await
            .unwrap();
    }
    let decode_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;

    let tel = backend.moe_telemetry();
    let (hits, misses, evictions) = backend.expert_cache_stats();
    let hit_rate = if hits + misses > 0 {
        (hits as f64 / (hits + misses) as f64) * 100.0
    } else {
        0.0
    };
    eprintln!(
        "MoE microbenchmark: load={load_ms:.2}ms prefill(16tok)={prefill_ms:.2}ms decode(16tok)={decode_ms:.2}ms ({:.2} tok/s) | cache hits={hits} misses={misses} evictions={evictions} hit_rate={hit_rate:.1}% | tel={tel:?}",
        16000.0 / decode_ms.max(0.001)
    );
    assert!(tel.moe_is_active);
}

#[tokio::test]
async fn q4k_3d_gguf_expert_slice_repacks_when_force_and_matches_off_logits() {
    let tmp = std::env::temp_dir().join(format!("harmony-q4k-repack-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let gguf_path = tmp.join("q4k_moe.gguf");

    let vocab = 32usize;
    let hidden = 256usize;
    let inter = 256usize;
    let n_experts = 2usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;

    let make_f32 = |shape: &[usize], seed: f32| -> Tensor {
        let len: usize = shape.iter().product();
        let data: Vec<f32> = (0..len)
            .map(|i| (((i % 29) as f32) - 14.0) * 0.015 * seed)
            .collect();
        Tensor::from_vec(data, shape, &Device::Cpu).unwrap()
    };

    let emb_q = QTensor::quantize(&make_f32(&[vocab, hidden], 1.0), GgmlDType::F32).unwrap();
    let norm_q = QTensor::quantize(
        &Tensor::ones(hidden, candle_core::DType::F32, &Device::Cpu).unwrap(),
        GgmlDType::F32,
    )
    .unwrap();
    let q_norm_q = QTensor::quantize(
        &Tensor::ones(head_dim, candle_core::DType::F32, &Device::Cpu).unwrap(),
        GgmlDType::F32,
    )
    .unwrap();
    let k_norm_q = QTensor::quantize(
        &Tensor::ones(head_dim, candle_core::DType::F32, &Device::Cpu).unwrap(),
        GgmlDType::F32,
    )
    .unwrap();
    let wq_q = QTensor::quantize(
        &make_f32(&[n_heads * head_dim, hidden], 0.8),
        GgmlDType::F32,
    )
    .unwrap();
    let wk_q = QTensor::quantize(
        &make_f32(&[n_kv_heads * head_dim, hidden], 0.7),
        GgmlDType::F32,
    )
    .unwrap();
    let wv_q = QTensor::quantize(
        &make_f32(&[n_kv_heads * head_dim, hidden], 0.6),
        GgmlDType::F32,
    )
    .unwrap();
    let wo_q = QTensor::quantize(
        &make_f32(&[hidden, n_heads * head_dim], 0.9),
        GgmlDType::F32,
    )
    .unwrap();
    let gate_inp_q =
        QTensor::quantize(&make_f32(&[n_experts, hidden], 1.1), GgmlDType::F32).unwrap();
    let lm_head_q = QTensor::quantize(&make_f32(&[vocab, hidden], 0.5), GgmlDType::F32).unwrap();

    let gate_exps_q =
        QTensor::quantize(&make_f32(&[n_experts, inter, hidden], 1.2), GgmlDType::Q4K).unwrap();
    let up_exps_q =
        QTensor::quantize(&make_f32(&[n_experts, inter, hidden], 0.9), GgmlDType::Q4K).unwrap();
    let down_exps_q =
        QTensor::quantize(&make_f32(&[n_experts, hidden, inter], 1.1), GgmlDType::Q4K).unwrap();

    let md = vec![
        (
            "general.architecture",
            gguf_file::Value::String("qwen3moe".into()),
        ),
        (
            "qwen3moe.embedding_length",
            gguf_file::Value::U32(hidden as u32),
        ),
        (
            "qwen3moe.feed_forward_length",
            gguf_file::Value::U32(inter as u32),
        ),
        ("qwen3moe.block_count", gguf_file::Value::U32(1)),
        (
            "qwen3moe.attention.head_count",
            gguf_file::Value::U32(n_heads as u32),
        ),
        (
            "qwen3moe.attention.head_count_kv",
            gguf_file::Value::U32(n_kv_heads as u32),
        ),
        (
            "qwen3moe.attention.key_length",
            gguf_file::Value::U32(head_dim as u32),
        ),
        (
            "qwen3moe.expert_count",
            gguf_file::Value::U32(n_experts as u32),
        ),
        ("qwen3moe.expert_used_count", gguf_file::Value::U32(2)),
        (
            "qwen3moe.expert_feed_forward_length",
            gguf_file::Value::U32(inter as u32),
        ),
        (
            "qwen3moe.attention.layer_norm_rms_epsilon",
            gguf_file::Value::F32(1e-6),
        ),
        ("qwen3moe.rope.freq_base", gguf_file::Value::F32(10000.0)),
    ];
    let md_refs: Vec<(&str, &gguf_file::Value)> = md.iter().map(|(k, v)| (*k, v)).collect();
    let tensor_refs = vec![
        ("token_embd.weight", &emb_q),
        ("output_norm.weight", &norm_q),
        ("output.weight", &lm_head_q),
        ("blk.0.attn_norm.weight", &norm_q),
        ("blk.0.attn_q.weight", &wq_q),
        ("blk.0.attn_k.weight", &wk_q),
        ("blk.0.attn_v.weight", &wv_q),
        ("blk.0.attn_q_norm.weight", &q_norm_q),
        ("blk.0.attn_k_norm.weight", &k_norm_q),
        ("blk.0.attn_output.weight", &wo_q),
        ("blk.0.ffn_norm.weight", &norm_q),
        ("blk.0.ffn_gate_inp.weight", &gate_inp_q),
        ("blk.0.ffn_gate_exps.weight", &gate_exps_q),
        ("blk.0.ffn_up_exps.weight", &up_exps_q),
        ("blk.0.ffn_down_exps.weight", &down_exps_q),
    ];
    gguf_file::write(
        &mut File::create(&gguf_path).unwrap(),
        &md_refs,
        &tensor_refs,
    )
    .unwrap();

    let mut off_backend = CandleSliceBackend::from_file(&gguf_path)
        .unwrap()
        .with_moe_split_mode(MoeSplitMode::RoleAware)
        .with_moe_cpu_repack(CpuRepackMode::Off)
        .with_ram_offload_bytes(64 * 1024 * 1024)
        .with_usable_vram_bytes(0);
    off_backend.load_layer_slice(0, 1).await.unwrap();

    let mut force_backend = CandleSliceBackend::from_file(&gguf_path)
        .unwrap()
        .with_moe_split_mode(MoeSplitMode::RoleAware)
        .with_moe_cpu_repack(CpuRepackMode::Force)
        .with_ram_offload_bytes(64 * 1024 * 1024)
        .with_usable_vram_bytes(0);
    force_backend.load_layer_slice(0, 1).await.unwrap();

    let out_off = off_backend
        .forward_activations(TensorPayload::from_token_ids(&[1, 5]), SessionId(7))
        .await
        .unwrap();
    let out_force = force_backend
        .forward_activations(TensorPayload::from_token_ids(&[1, 5]), SessionId(8))
        .await
        .unwrap();

    assert_eq!(off_backend.repack_diagnostics().0, 0);
    assert!(
        force_backend.repack_diagnostics().0 > 0,
        "Q4K experts must activate RepackedWeightMatrix under CpuRepackMode::Force"
    );

    let off_logits = out_off.to_f32().unwrap();
    let force_logits = out_force.to_f32().unwrap();
    assert_eq!(off_logits.len(), force_logits.len());
    let max_diff = off_logits
        .iter()
        .zip(force_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 0.06,
        "Q4K repacked logits diverged from QMatMul baseline beyond Q8K activation quantization noise: max_diff={max_diff}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn try_repack_qtensor_diagnostics_and_unsupported_dtype_fallback() {
    use super::model::try_repack_qtensor;
    use super::moe_ext::MoeCandleExtension;
    use super::weights::RawQuantizedExpert;
    use crate::loader::ModelMemoryProfile;
    use crate::path_safety::GgufStorageMode;

    let mut cfg = tiny_qwen3_moe_cfg(1);
    cfg.hidden_size = 256;
    cfg.moe_intermediate_size = Some(256);
    let profile = ModelMemoryProfile::default();
    let mut ext = MoeCandleExtension::try_new(
        &cfg,
        &profile,
        protocol::LayerRange {
            start: 0,
            end: cfg.n_layers,
        },
        CpuRepackMode::Force,
        GgufStorageMode::PureSafeReader,
        64 * 1024 * 1024,
        0.9,
    )
    .unwrap()
    .unwrap();

    // Unsupported quantized dtype (Q6K) increments skipped counter once-logged.
    let q6k_raw = RawQuantizedExpert {
        bytes: vec![0u8; 210],
        ggml_dtype: GgmlDType::Q6K,
        rows: 1,
        cols: 256,
    };
    assert!(try_repack_qtensor(&q6k_raw, &mut ext).is_none());
    assert!(try_repack_qtensor(&q6k_raw, &mut ext).is_none());
    assert_eq!(ext.repack_diagnostics(), (0, 2));

    // Unquantized F32 returns None without incrementing skipped counter.
    let f32_raw = RawQuantizedExpert {
        bytes: vec![0u8; 16],
        ggml_dtype: GgmlDType::F32,
        rows: 2,
        cols: 2,
    };
    assert!(try_repack_qtensor(&f32_raw, &mut ext).is_none());
    assert_eq!(ext.repack_diagnostics(), (0, 2));

    // Malformed Q4K geometry returns None cleanly without panicking.
    let bad_q4k = RawQuantizedExpert {
        bytes: vec![0u8; 10],
        ggml_dtype: GgmlDType::Q4K,
        rows: 1,
        cols: 256,
    };
    assert!(try_repack_qtensor(&bad_q4k, &mut ext).is_none());
    assert_eq!(ext.repack_diagnostics(), (0, 2));
}
