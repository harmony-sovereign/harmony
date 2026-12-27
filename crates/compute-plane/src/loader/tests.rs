use super::gguf_safe::*;
use super::gguf_sharded::*;
use super::*;
use crate::candle_backend::{CandleConfig, CandleDevicePreference, CandleSliceBackend};
use crate::path_safety::ModelLoadSecurity;
use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
use candle_core::{Device, Tensor};
use protocol::InferenceEngine;
use std::fs::File;
use std::io::Cursor;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "harmony-loader-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn build_raw_gguf_header(version: u32, tensor_count: u64, kv_count: u64, extra: &[u8]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&version.to_le_bytes());
    buf.extend_from_slice(&tensor_count.to_le_bytes());
    buf.extend_from_slice(&kv_count.to_le_bytes());
    buf.extend_from_slice(extra);
    buf
}

#[test]
fn safe_gguf_parser_rejects_malformed_and_overflowing_headers() {
    // Too short
    let mut c = Cursor::new(b"GGUF");
    assert!(SafeGgufHeaderParser::validate_reader(&mut c, 4).is_err());

    // Bad magic
    let mut bad_magic = build_raw_gguf_header(3, 0, 0, &[]);
    bad_magic[0] = b'X';
    let len = bad_magic.len() as u64;
    assert!(SafeGgufHeaderParser::validate_reader(&mut Cursor::new(bad_magic), len).is_err());

    // Unsupported version (v1 and v4)
    for ver in [1u32, 4u32] {
        let buf = build_raw_gguf_header(ver, 0, 0, &[0u8; 32]);
        let len = buf.len() as u64;
        assert!(SafeGgufHeaderParser::validate_reader(&mut Cursor::new(buf), len).is_err());
    }

    // Excessive tensor_count
    let buf = build_raw_gguf_header(3, MAX_GGUF_TENSORS + 1, 0, &[0u8; 64]);
    let len = buf.len() as u64;
    assert!(SafeGgufHeaderParser::validate_reader(&mut Cursor::new(buf), len).is_err());

    // Excessive metadata_kv_count
    let buf = build_raw_gguf_header(3, 0, MAX_GGUF_METADATA_KV + 1, &[0u8; 64]);
    let len = buf.len() as u64;
    assert!(SafeGgufHeaderParser::validate_reader(&mut Cursor::new(buf), len).is_err());

    // Excessive string length
    let mut extra = Vec::new();
    extra.extend_from_slice(&(MAX_GGUF_STRING_BYTES + 1).to_le_bytes());
    let buf = build_raw_gguf_header(3, 0, 1, &extra);
    let len = buf.len() as u64;
    assert!(SafeGgufHeaderParser::validate_reader(&mut Cursor::new(buf), len).is_err());

    // Excessive array length
    let mut arr_extra = Vec::new();
    arr_extra.extend_from_slice(&3u64.to_le_bytes());
    arr_extra.extend_from_slice(b"arr");
    arr_extra.extend_from_slice(&9u32.to_le_bytes());
    arr_extra.extend_from_slice(&4u32.to_le_bytes());
    arr_extra.extend_from_slice(&(MAX_GGUF_ARRAY_ELEMENTS + 1).to_le_bytes());
    let buf = build_raw_gguf_header(3, 0, 1, &arr_extra);
    let len = buf.len() as u64;
    assert!(SafeGgufHeaderParser::validate_reader(&mut Cursor::new(buf), len).is_err());
}

#[test]
fn safe_gguf_parser_rejects_out_of_bounds_unaligned_and_overlapping_tensors() {
    let make_tensor_file = |offset_a: u64, offset_b: u64, pad_bytes: usize| -> Vec<u8> {
        let mut extra = Vec::new();
        for (name, off) in [("a", offset_a), ("b", offset_b)] {
            extra.extend_from_slice(&(name.len() as u64).to_le_bytes());
            extra.extend_from_slice(name.as_bytes());
            extra.extend_from_slice(&1u32.to_le_bytes()); // n_dims
            extra.extend_from_slice(&32u64.to_le_bytes()); // 32 f32s = 128 bytes
            extra.extend_from_slice(&0u32.to_le_bytes()); // F32
            extra.extend_from_slice(&off.to_le_bytes());
        }
        let mut buf = build_raw_gguf_header(3, 2, 0, &extra);
        let data_start = buf.len().div_ceil(32) * 32;
        buf.resize(data_start + pad_bytes, 0);
        buf
    };

    // Valid non-overlapping
    let valid = make_tensor_file(0, 128, 256);
    let len = valid.len() as u64;
    let parsed = SafeGgufHeaderParser::validate_reader(&mut Cursor::new(valid), len).unwrap();
    assert_eq!(parsed.tensors.len(), 2);

    // Out of bounds
    let oob = make_tensor_file(0, 128, 200);
    let oob_len = oob.len() as u64;
    assert!(SafeGgufHeaderParser::validate_reader(&mut Cursor::new(oob), oob_len).is_err());

    // Unaligned offset (not multiple of 32)
    let unaligned = make_tensor_file(0, 132, 300);
    let unaligned_len = unaligned.len() as u64;
    assert!(
        SafeGgufHeaderParser::validate_reader(&mut Cursor::new(unaligned), unaligned_len).is_err()
    );

    // Overlapping extents
    let overlap = make_tensor_file(0, 64, 256);
    let overlap_len = overlap.len() as u64;
    assert!(SafeGgufHeaderParser::validate_reader(&mut Cursor::new(overlap), overlap_len).is_err());
}

#[test]
fn quantized_embedding_row_lookup_matches_full_dequantization() {
    let dir = temp_dir("embed-rows");
    let gguf_path = dir.join("quant_embed.gguf");
    let vocab = 16usize;
    let hidden = 64usize; // divisible by Q4_0 / Q8_0 block_size (32)
    let data: Vec<f32> = (0..(vocab * hidden))
        .map(|i| ((i as f32) * 0.013).sin())
        .collect();
    let t = Tensor::from_vec(data, (vocab, hidden), &Device::Cpu).unwrap();
    let qt = QTensor::quantize(&t, GgmlDType::Q8_0).unwrap();

    let md = [
        (
            "general.architecture",
            gguf_file::Value::String("qwen2".into()),
        ),
        ("qwen2.block_count", gguf_file::Value::U32(1)),
        (
            "qwen2.embedding_length",
            gguf_file::Value::U32(hidden as u32),
        ),
        ("qwen2.feed_forward_length", gguf_file::Value::U32(128)),
        ("qwen2.attention.head_count", gguf_file::Value::U32(2)),
        ("qwen2.attention.head_count_kv", gguf_file::Value::U32(1)),
    ];
    let md_refs: Vec<(&str, &gguf_file::Value)> = md.iter().map(|(k, v)| (*k, v)).collect();
    let tensor_refs = vec![("token_embd.weight", &qt)];
    let mut f = File::create(&gguf_path).unwrap();
    gguf_file::write(&mut f, &md_refs, &tensor_refs).unwrap();
    drop(f);

    let (weights, _cfg) =
        GgufShardedWeights::open_with_security(&gguf_path, &ModelLoadSecurity::default()).unwrap();
    let full = weights.load("token_embd.weight", &Device::Cpu).unwrap();
    let ids = [3u32, 0, 15, 7];
    let subset = weights
        .load_embedding_rows("token_embd.weight", &ids, &Device::Cpu)
        .unwrap()
        .expect("Q8_0 embedding lookup should be supported");
    let ids_t = Tensor::from_vec(ids.to_vec(), ids.len(), &Device::Cpu).unwrap();
    let expected = full.index_select(&ids_t, 0).unwrap();

    let diff = (subset.sub(&expected).unwrap())
        .abs()
        .unwrap()
        .max(0)
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    assert!(diff < 1e-6, "max diff {diff}");

    // Out-of-bounds token id is rejected cleanly
    assert!(weights
        .load_embedding_rows("token_embd.weight", &[99], &Device::Cpu)
        .is_err());

    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn split_shard_gguf_discovery_loads_and_computes_accurate_7b_profile() {
    let dir = temp_dir("split-shards");
    let mut cfg = CandleConfig::tiny();
    cfg.n_layers = 2;

    let shard1 = dir.join("model-00001-of-00002.gguf");
    let shard2 = dir.join("model-00002-of-00002.gguf");

    let src = crate::candle_backend::TinyWeights {
        cfg: cfg.clone(),
        seed: 42,
    };
    let mut s1_qt = Vec::new();
    let mut s2_qt = Vec::new();
    let t_emb = src.load("model.embed_tokens.weight", &Device::Cpu).unwrap();
    s1_qt.push((
        "token_embd.weight".to_string(),
        QTensor::quantize(&t_emb, GgmlDType::Q8_0).unwrap(),
    ));
    for (i, dst) in [(0usize, &mut s1_qt), (1usize, &mut s2_qt)] {
        for (hf_tail, gg_tail) in [
            ("input_layernorm.weight", "attn_norm.weight"),
            ("self_attn.q_proj.weight", "attn_q.weight"),
            ("self_attn.k_proj.weight", "attn_k.weight"),
            ("self_attn.v_proj.weight", "attn_v.weight"),
            ("self_attn.o_proj.weight", "attn_output.weight"),
            ("post_attention_layernorm.weight", "ffn_norm.weight"),
            ("mlp.gate_proj.weight", "ffn_gate.weight"),
            ("mlp.up_proj.weight", "ffn_up.weight"),
            ("mlp.down_proj.weight", "ffn_down.weight"),
        ] {
            let hf_name = format!("model.layers.{i}.{hf_tail}");
            let gg_name = format!("blk.{i}.{gg_tail}");
            let dtype = if gg_tail.contains("norm") {
                GgmlDType::F32
            } else {
                GgmlDType::Q8_0
            };
            let t = src.load(&hf_name, &Device::Cpu).unwrap();
            dst.push((gg_name, QTensor::quantize(&t, dtype).unwrap()));
        }
    }
    let norm_t = src.load("model.norm.weight", &Device::Cpu).unwrap();
    s2_qt.push((
        "output_norm.weight".to_string(),
        QTensor::quantize(&norm_t, GgmlDType::F32).unwrap(),
    ));
    let head_t = src.load("lm_head.weight", &Device::Cpu).unwrap();
    s2_qt.push((
        "output.weight".to_string(),
        QTensor::quantize(&head_t, GgmlDType::Q8_0).unwrap(),
    ));

    let md = [
        (
            "general.architecture",
            gguf_file::Value::String("llama".into()),
        ),
        ("llama.block_count", gguf_file::Value::U32(2)),
        ("llama.embedding_length", gguf_file::Value::U32(128)),
        ("llama.feed_forward_length", gguf_file::Value::U32(256)),
        ("llama.attention.head_count", gguf_file::Value::U32(4)),
        ("llama.attention.head_count_kv", gguf_file::Value::U32(2)),
    ];
    let md_refs: Vec<(&str, &gguf_file::Value)> = md.iter().map(|(k, v)| (*k, v)).collect();
    let s1_refs: Vec<(&str, &QTensor)> = s1_qt.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let s2_refs: Vec<(&str, &QTensor)> = s2_qt.iter().map(|(n, t)| (n.as_str(), t)).collect();
    gguf_file::write(&mut File::create(&shard1).unwrap(), &md_refs, &s1_refs).unwrap();
    gguf_file::write(&mut File::create(&shard2).unwrap(), &[], &s2_refs).unwrap();

    let (found, fmt) = discover_gguf_shards(&dir, &ModelLoadSecurity::default()).unwrap();
    assert_eq!(fmt, ModelArtifactFormat::GgufSharded);
    assert_eq!(found.len(), 2);

    let (found_from_first, fmt2) =
        discover_gguf_shards(&shard1, &ModelLoadSecurity::default()).unwrap();
    assert_eq!(fmt2, ModelArtifactFormat::GgufSharded);
    assert_eq!(found_from_first.len(), 2);

    let mut gguf_backend = CandleSliceBackend::from_file_with_security(
        &dir,
        CandleDevicePreference::Cpu,
        &ModelLoadSecurity::default(),
    )
    .unwrap();
    gguf_backend.load_layer_slice(0, 2).await.unwrap();
    let payload = protocol::TensorPayload::from_token_ids(&[1, 2, 3]);
    let out = gguf_backend
        .forward_activations(payload, protocol::SessionId(1))
        .await
        .unwrap();
    assert_eq!(out.shape, vec![1, 3, 260]);

    // ModelMemoryProfile for Q4_K_M 7B vs GTX 1660 (4,637 MiB) + GTX 1070 (8,047 MiB)
    let profile_7b_q4 = ModelMemoryProfile {
        format: ModelArtifactFormat::GgufSingle,
        per_layer_weight_bytes: 145 * 1024 * 1024,
        stage0_embedding_bytes: 306 * 1024 * 1024,
        tail_head_bytes: 306 * 1024 * 1024,
        kv_bytes_per_token_per_layer: 2 * 4 * 128 * 2,
        quantization_tag: "Q4_K".to_string(),
        per_layer_weight_bytes_exact: Vec::new(),
        moe_layers: Vec::new(),
    };
    let stage0_mb = profile_7b_q4.estimated_slice_mb(0, 14, 28, 2048);
    let stage1_mb = profile_7b_q4.estimated_slice_mb(14, 28, 28, 2048);
    assert!(
        stage0_mb < 4637,
        "7B Q4_K_M stage0 ({stage0_mb} MiB) must fit on GTX 1660 (4637 MiB)"
    );
    assert!(
        stage1_mb < 8047,
        "7B Q4_K_M stage1 ({stage1_mb} MiB) must fit on GTX 1070 (8047 MiB)"
    );

    // Incomplete split-shard set is rejected
    std::fs::remove_file(&shard2).unwrap();
    assert!(discover_gguf_shards(&dir, &ModelLoadSecurity::default()).is_err());

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn candle_config_checked_layer_params_rejects_overflow() {
    let mut cfg = CandleConfig::tiny();
    cfg.hidden_size = usize::MAX / 2;
    cfg.intermediate_size = usize::MAX / 2;
    assert!(cfg.checked_layer_params().is_err());
    assert!(cfg.validate().is_err());
}

#[test]
fn safe_gguf_parser_validates_alignments_and_metadata_value_types() {
    let make_kv_file = |key: &str, vtype: u32, val_bytes: &[u8]| -> Vec<u8> {
        let mut extra = Vec::new();
        extra.extend_from_slice(&(key.len() as u64).to_le_bytes());
        extra.extend_from_slice(key.as_bytes());
        extra.extend_from_slice(&vtype.to_le_bytes());
        extra.extend_from_slice(val_bytes);
        let mut buf = build_raw_gguf_header(2, 0, 1, &extra);
        let aligned = buf.len().div_ceil(128) * 128;
        buf.resize(aligned, 0);
        buf
    };

    for (vtype, bytes, expected_align) in [
        (0u32, vec![16u8], 16u64),
        (1, vec![16u8], 16),
        (2, 64u16.to_le_bytes().to_vec(), 64),
        (3, 64i16.to_le_bytes().to_vec(), 64),
        (4, 32u32.to_le_bytes().to_vec(), 32),
        (5, 32i32.to_le_bytes().to_vec(), 32),
        (10, 128u64.to_le_bytes().to_vec(), 128),
        (11, 128i64.to_le_bytes().to_vec(), 128),
    ] {
        let buf = make_kv_file("general.alignment", vtype, &bytes);
        let len = buf.len() as u64;
        let hdr = SafeGgufHeaderParser::validate_reader(&mut Cursor::new(buf), len).unwrap();
        assert_eq!(hdr.alignment, expected_align);
    }

    for (vtype, bytes) in [
        (4u32, 24u32.to_le_bytes().to_vec()),
        (4, 0u32.to_le_bytes().to_vec()),
        (4, 8192u32.to_le_bytes().to_vec()),
        (1, vec![(-4i8) as u8]),
        (3, (-4i16).to_le_bytes().to_vec()),
        (5, (-4i32).to_le_bytes().to_vec()),
        (11, (-4i64).to_le_bytes().to_vec()),
        (8, 2u64.to_le_bytes().to_vec()),
    ] {
        let buf = make_kv_file("general.alignment", vtype, &bytes);
        let len = buf.len() as u64;
        assert!(SafeGgufHeaderParser::validate_reader(&mut Cursor::new(buf), len).is_err());
    }

    let mut str_bytes = Vec::new();
    str_bytes.extend_from_slice(&3u64.to_le_bytes());
    str_bytes.extend_from_slice(b"abc");
    let buf = make_kv_file("general.name", 8, &str_bytes);
    let len = buf.len() as u64;
    assert!(SafeGgufHeaderParser::validate_reader(&mut Cursor::new(buf), len).is_ok());

    let mut str_arr = Vec::new();
    str_arr.extend_from_slice(&8u32.to_le_bytes());
    str_arr.extend_from_slice(&1u64.to_le_bytes());
    str_arr.extend_from_slice(&2u64.to_le_bytes());
    str_arr.extend_from_slice(b"hi");
    let buf = make_kv_file("tok.tokens", 9, &str_arr);
    let len = buf.len() as u64;
    assert!(SafeGgufHeaderParser::validate_reader(&mut Cursor::new(buf), len).is_ok());

    let buf = make_kv_file("bad.type", 99, &[0u8; 8]);
    let len = buf.len() as u64;
    assert!(SafeGgufHeaderParser::validate_reader(&mut Cursor::new(buf), len).is_err());
}

#[test]
fn model_format_loaders_and_memory_profiles_cover_gguf_and_safetensors() {
    let dir = temp_dir("fmt-loaders");
    let cfg = CandleConfig::tiny();
    let fp16_prof = ModelMemoryProfile::from_fp16_config(&cfg, ModelArtifactFormat::GgufSingle);
    assert!(fp16_prof.estimated_layer_mb(cfg.max_positions) >= 1);
    assert!(fp16_prof.estimated_slice_mb(1, 2, cfg.n_layers, 128) >= 1);

    let st_prof = ModelMemoryProfile::from_safetensors_config(&cfg, candle_core::DType::BF16, true);
    assert_eq!(st_prof.quantization_tag, "BF16");

    assert!(discover_gguf_shards(&dir, &ModelLoadSecurity::default()).is_err());

    let st_dir = dir.join("st");
    std::fs::create_dir_all(&st_dir).unwrap();
    let cfg_json = serde_json::json!({
        "model_type": "llama",
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": 1,
        "num_attention_heads": cfg.n_heads,
        "num_key_value_heads": cfg.n_kv_heads,
    });
    std::fs::write(st_dir.join("config.json"), cfg_json.to_string()).unwrap();
    let emb = Tensor::zeros(
        (cfg.vocab_size, cfg.hidden_size),
        candle_core::DType::F16,
        &Device::Cpu,
    )
    .unwrap();
    let st_map = std::collections::HashMap::from([("model.embed_tokens.weight".to_string(), emb)]);
    candle_core::safetensors::save(&st_map, st_dir.join("model.safetensors")).unwrap();

    let st_loader = SafetensorsModelLoader::new(&st_dir, ModelLoadSecurity::default());
    let probed_st = st_loader.probe_profile().unwrap();
    assert_eq!(probed_st.format, ModelArtifactFormat::SafetensorsSharded);
    let src_st = st_loader
        .open_weight_source(&ModelLoadSecurity::default())
        .unwrap();
    assert!(src_st.contains("model.embed_tokens.weight"));

    let gguf_path = dir.join("one.gguf");
    let emb_f32 = Tensor::zeros(
        (cfg.vocab_size, cfg.hidden_size),
        candle_core::DType::F32,
        &Device::Cpu,
    )
    .unwrap();
    let qt = QTensor::quantize(&emb_f32, GgmlDType::Q8_0).unwrap();
    let md = [
        (
            "general.architecture",
            gguf_file::Value::String("llama".into()),
        ),
        ("llama.block_count", gguf_file::Value::U32(1)),
        (
            "llama.embedding_length",
            gguf_file::Value::U32(cfg.hidden_size as u32),
        ),
        (
            "llama.feed_forward_length",
            gguf_file::Value::U32(cfg.intermediate_size as u32),
        ),
        (
            "llama.attention.head_count",
            gguf_file::Value::U32(cfg.n_heads as u32),
        ),
        (
            "llama.attention.head_count_kv",
            gguf_file::Value::U32(cfg.n_kv_heads as u32),
        ),
    ];
    let md_refs: Vec<(&str, &gguf_file::Value)> = md.iter().map(|(k, v)| (*k, v)).collect();
    gguf_file::write(
        &mut File::create(&gguf_path).unwrap(),
        &md_refs,
        &[("token_embd.weight", &qt)],
    )
    .unwrap();

    let gguf_loader = GgufModelLoader::new(&gguf_path, ModelLoadSecurity::default());
    let probed_gg = gguf_loader.probe_profile().unwrap();
    assert_eq!(probed_gg.format, ModelArtifactFormat::GgufSingle);
    let src_gg = gguf_loader
        .open_weight_source(&ModelLoadSecurity::default())
        .unwrap();
    let empty_rows = src_gg
        .load_embedding_rows("token_embd.weight", &[], &Device::Cpu)
        .unwrap()
        .unwrap();
    assert_eq!(empty_rows.dims(), &[0, cfg.hidden_size]);
    assert!(src_gg.load("missing.weight", &Device::Cpu).is_err());

    let _ = std::fs::remove_dir_all(dir);
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_gguf_str_kv(buf: &mut Vec<u8>, key: &str, val: &str) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_gguf_str(buf, val);
}

fn push_gguf_str_array_kv(buf: &mut Vec<u8>, key: &str, vals: &[&str]) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        push_gguf_str(buf, v);
    }
}

fn push_gguf_f32_array_kv(buf: &mut Vec<u8>, key: &str, vals: &[f32]) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_gguf_i32_array_kv(buf: &mut Vec<u8>, key: &str, vals: &[i32]) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&5u32.to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

#[test]
fn gguf_safe_rejects_malformed_byte_tokens_and_tokenizer_array_parity_mismatch() {
    for bad_tok in ["<0x-1>", "<0x100>", "<0xZZ>", "<0x>", "<0x1>"] {
        let mut extra = Vec::new();
        push_gguf_str_array_kv(&mut extra, "tokenizer.ggml.tokens", &["<unk>", bad_tok]);
        let raw = build_raw_gguf_header(3, 0, 1, &extra);
        let len = raw.len() as u64;
        let err = SafeGgufHeaderParser::validate_reader(&mut Cursor::new(raw), len)
            .expect_err("malformed byte token must be rejected");
        assert!(
            err.to_string().contains("byte token"),
            "unexpected error for {bad_tok}: {err}"
        );
    }

    let mut extra_mismatch = Vec::new();
    push_gguf_str_array_kv(&mut extra_mismatch, "tokenizer.ggml.tokens", &["a", "b"]);
    push_gguf_f32_array_kv(&mut extra_mismatch, "tokenizer.ggml.scores", &[0.0]);
    let raw_mismatch = build_raw_gguf_header(3, 0, 2, &extra_mismatch);
    let len_mismatch = raw_mismatch.len() as u64;
    assert!(
        SafeGgufHeaderParser::validate_reader(&mut Cursor::new(raw_mismatch), len_mismatch)
            .is_err()
    );

    let mut extra_tt_mismatch = Vec::new();
    push_gguf_str_array_kv(&mut extra_tt_mismatch, "tokenizer.ggml.tokens", &["a", "b"]);
    push_gguf_i32_array_kv(
        &mut extra_tt_mismatch,
        "tokenizer.ggml.token_type",
        &[1, 1, 1],
    );
    let raw_tt = build_raw_gguf_header(3, 0, 2, &extra_tt_mismatch);
    let len_tt = raw_tt.len() as u64;
    assert!(SafeGgufHeaderParser::validate_reader(&mut Cursor::new(raw_tt), len_tt).is_err());

    let mut extra_ok = Vec::new();
    push_gguf_str_array_kv(&mut extra_ok, "tokenizer.ggml.tokens", &["<unk>", "<0x0A>"]);
    push_gguf_f32_array_kv(&mut extra_ok, "tokenizer.ggml.scores", &[0.0, -1.0]);
    push_gguf_i32_array_kv(&mut extra_ok, "tokenizer.ggml.token_type", &[2, 6]);
    let mut raw_ok = build_raw_gguf_header(3, 0, 3, &extra_ok);
    while !raw_ok.len().is_multiple_of(32) {
        raw_ok.push(0);
    }
    let len_ok = raw_ok.len() as u64;
    assert!(SafeGgufHeaderParser::validate_reader(&mut Cursor::new(raw_ok), len_ok).is_ok());
}

#[test]
fn gguf_safe_enforces_cumulative_metadata_allocation_budget() {
    let mut extra = Vec::new();
    let big_str = "x".repeat(4096);
    for i in 0..8 {
        push_gguf_str_kv(&mut extra, &format!("k.{i}"), &big_str);
    }
    let mut raw = build_raw_gguf_header(3, 0, 8, &extra);
    while !raw.len().is_multiple_of(32) {
        raw.push(0);
    }
    let len = raw.len() as u64;
    let err =
        SafeGgufHeaderParser::validate_reader_with_budget(&mut Cursor::new(&raw), len, 16 * 1024)
            .expect_err("metadata allocation exceeding budget must fail");
    assert!(err.to_string().contains("budget"));
    assert!(SafeGgufHeaderParser::validate_reader(&mut Cursor::new(&raw), len).is_ok());
}

#[test]
fn gguf_sharded_supports_pure_safe_reader_for_q4_0_and_exact_mixed_precision_profile() {
    let dir = temp_dir("q4-mixed");
    let gguf_path = dir.join("mixed-q4.gguf");

    let emb = Tensor::zeros((16, 32), candle_core::DType::F32, &Device::Cpu).unwrap();
    let q_emb = QTensor::quantize(&emb, GgmlDType::Q4_0).unwrap();
    let layer_w = Tensor::zeros((32, 32), candle_core::DType::F32, &Device::Cpu).unwrap();
    let q_blk0 = QTensor::quantize(&layer_w, GgmlDType::Q8_0).unwrap();
    let q_blk1 = QTensor::quantize(&layer_w, GgmlDType::Q4_0).unwrap();

    let md = [
        (
            "general.architecture",
            gguf_file::Value::String("llama".into()),
        ),
        ("llama.block_count", gguf_file::Value::U32(2)),
        ("llama.embedding_length", gguf_file::Value::U32(32)),
        ("llama.feed_forward_length", gguf_file::Value::U32(64)),
        ("llama.attention.head_count", gguf_file::Value::U32(2)),
        ("llama.attention.head_count_kv", gguf_file::Value::U32(2)),
    ];
    let md_refs: Vec<(&str, &gguf_file::Value)> = md.iter().map(|(k, v)| (*k, v)).collect();
    gguf_file::write(
        &mut File::create(&gguf_path).unwrap(),
        &md_refs,
        &[
            ("token_embd.weight", &q_emb),
            ("blk.0.attn_q.weight", &q_blk0),
            ("blk.1.attn_q.weight", &q_blk1),
        ],
    )
    .unwrap();

    let safe_sec =
        ModelLoadSecurity::default().with_gguf_storage_mode(GgufStorageMode::PureSafeReader);
    let loader = GgufModelLoader::new(&gguf_path, safe_sec.clone());
    assert_eq!(loader.storage_mode(), GgufStorageMode::PureSafeReader);
    assert!(loader.supported_ggml_dtypes().contains(&GgmlDType::Q4_0));
    assert!(loader.supported_ggml_dtypes().contains(&GgmlDType::Q4K));

    let profile = loader.probe_profile().unwrap();
    assert_eq!(profile.exact_layer_weight_bytes(0), Some(32 * 34));
    assert_eq!(profile.exact_layer_weight_bytes(1), Some(32 * 18));
    assert_eq!(profile.exact_slice_weight_bytes(0, 2), 32 * 34 + 32 * 18);

    let src = loader.open_weight_source(&safe_sec).unwrap();
    let rows = src
        .load_embedding_rows("token_embd.weight", &[0, 3], &Device::Cpu)
        .unwrap()
        .unwrap();
    assert_eq!(rows.dims(), &[2, 32]);
    let qmm = src
        .load_qmatmul("blk.1.attn_q.weight", &Device::Cpu)
        .unwrap();
    assert!(qmm.is_some());

    let _ = std::fs::remove_dir_all(dir);
}
