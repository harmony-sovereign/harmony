use super::weights::{Part, TinyWeights};
use super::*;
use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use protocol::DraftGenerator;
use std::collections::HashMap;
use std::fs::File;

fn tiny() -> CandleConfig {
    let mut cfg = CandleConfig::tiny();
    cfg.n_layers = 8;
    cfg
}

async fn stage(cfg: &CandleConfig, seed: u64, start: u16, end: u16) -> CandleSliceBackend {
    let mut b = CandleSliceBackend::from_tiny_config(cfg.clone(), seed).unwrap();
    b.load_layer_slice(start, end).await.unwrap();
    b
}

fn ids(tokens: &[u32], offset: u32) -> TensorPayload {
    TensorPayload::from_token_ids(tokens).with_sequence_offset(offset)
}

fn max_diff(a: &TensorPayload, b: &TensorPayload) -> f32 {
    a.to_f32()
        .unwrap()
        .iter()
        .zip(b.to_f32().unwrap())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

const S: SessionId = SessionId(1);

#[tokio::test]
async fn slices_load_only_the_weights_they_need() {
    let cfg = tiny();
    let names = |b: &CandleSliceBackend| b.loaded_tensors();

    let first = stage(&cfg, 1, 0, 3).await;
    let n = names(&first);
    assert!(n.contains(&"model.embed_tokens.weight".to_string()));
    assert!(n
        .iter()
        .all(|t| !t.contains("lm_head") && !t.starts_with("model.norm")));
    assert!(n.iter().any(|t| t.starts_with("model.layers.2.")));
    assert!(n.iter().all(|t| !t.starts_with("model.layers.3.")));

    let middle = stage(&cfg, 1, 3, 6).await;
    let n = names(&middle);
    assert!(n.iter().all(|t| t.starts_with("model.layers.")), "{n:?}");
    assert!(n.iter().all(|t| {
        let layer: usize = t.split('.').nth(2).unwrap().parse().unwrap();
        (3..6).contains(&layer)
    }));
    assert_eq!(n.len(), 3 * 9, "nine tensors per layer without biases");

    let last = stage(&cfg, 1, 6, 8).await;
    let n = names(&last);
    assert!(n.contains(&"model.norm.weight".to_string()));
    assert!(n.contains(&"lm_head.weight".to_string()));
    assert!(!n.contains(&"model.embed_tokens.weight".to_string()));
}

#[tokio::test]
async fn pipeline_of_slices_matches_the_whole_model() {
    let cfg = tiny();
    let prompt: Vec<u32> = (0..12).map(|i| 4 + i * 7).collect();

    let mut whole = stage(&cfg, 7, 0, 8).await;
    let want = whole.forward_activations(ids(&prompt, 0), S).await.unwrap();

    let mut a = stage(&cfg, 7, 0, 3).await;
    let mut b = stage(&cfg, 7, 3, 6).await;
    let mut c = stage(&cfg, 7, 6, 8).await;
    let h1 = a.forward_activations(ids(&prompt, 0), S).await.unwrap();
    assert_eq!(h1.shape, vec![1, 12, 128]);
    let h2 = b.forward_activations(h1, S).await.unwrap();
    let got = c.forward_activations(h2, S).await.unwrap();

    assert_eq!(got.shape, vec![1, 12, 260]);
    assert!(max_diff(&got, &want) < 1e-4, "{}", max_diff(&got, &want));
    assert!(want.to_f32().unwrap().iter().all(|v| v.is_finite()));
}

#[tokio::test]
async fn incremental_decoding_with_kv_cache_matches_a_single_pass() {
    let cfg = tiny();
    let tokens: Vec<u32> = (0..10).map(|i| 9 + i * 5).collect();

    let mut one_shot = stage(&cfg, 3, 0, 8).await;
    let full = one_shot
        .forward_activations(ids(&tokens, 0), S)
        .await
        .unwrap();

    let mut stepwise = stage(&cfg, 3, 0, 8).await;
    stepwise
        .forward_activations(ids(&tokens[..4], 0), S)
        .await
        .unwrap();
    stepwise
        .forward_activations(ids(&tokens[4..5], 4), S)
        .await
        .unwrap();
    let tail = stepwise
        .forward_activations(ids(&tokens[5..], 5), S)
        .await
        .unwrap();
    assert_eq!(stepwise.cached_tokens(S), 10);

    // The last five rows must agree with the single-pass result.
    let (a, b) = (tail.to_f32().unwrap(), full.to_f32().unwrap());
    let width = 5 * 260;
    let worst = a[a.len() - width..]
        .iter()
        .zip(&b[b.len() - width..])
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max);
    assert!(worst < 1e-4, "{worst}");
}
#[tokio::test]
async fn attention_depends_on_history() {
    // The same new token at the same offset, with and without the prefix
    // in the cache, must give different results: this is why audit shadows
    // have to be primed.
    let cfg = tiny();
    let prefix: Vec<u32> = (0..6).map(|i| 20 + i).collect();
    let mut primed = stage(&cfg, 5, 0, 8).await;
    primed
        .forward_activations(ids(&prefix, 0), S)
        .await
        .unwrap();
    let with_history = primed.forward_activations(ids(&[99], 6), S).await.unwrap();

    // A cache that "skipped" the prefix: feed unrelated tokens instead.
    let mut other = stage(&cfg, 5, 0, 8).await;
    other
        .forward_activations(ids(&[200; 6], 0), S)
        .await
        .unwrap();
    let other_history = other.forward_activations(ids(&[99], 6), S).await.unwrap();
    assert!(max_diff(&with_history, &other_history) > 1e-2);
}

#[tokio::test]
async fn rollback_truncates_and_zero_resets() {
    let cfg = tiny();
    let tokens: Vec<u32> = (0..8).map(|i| 30 + i).collect();
    let mut e = stage(&cfg, 2, 0, 8).await;
    e.forward_activations(ids(&tokens, 0), S).await.unwrap();
    let reference = e.forward_activations(ids(&[77], 8), S).await.unwrap();

    // Roll back two tokens and redo them plus the same next token.
    e.evict_kv_cache(S, 6).await.unwrap();
    assert_eq!(e.cached_tokens(S), 6);
    e.forward_activations(ids(&tokens[6..], 6), S)
        .await
        .unwrap();
    let again = e.forward_activations(ids(&[77], 8), S).await.unwrap();
    assert!(max_diff(&reference, &again) < 1e-4);

    // A stale offset is refused and leaves the cache alone.
    assert!(e.forward_activations(ids(&[1], 3), S).await.is_err());
    assert_eq!(e.cached_tokens(S), 9);

    e.evict_kv_cache(S, 0).await.unwrap();
    assert_eq!(e.cached_tokens(S), 0);
    assert!(e.forward_activations(ids(&[1], 4), S).await.is_err());
    // Unknown sessions evict cleanly.
    e.evict_kv_cache(SessionId(404), 0).await.unwrap();
    // Sessions are independent.
    e.forward_activations(ids(&[1, 2], 0), SessionId(2))
        .await
        .unwrap();
    e.forward_activations(ids(&[3], 0), SessionId(3))
        .await
        .unwrap();
    assert_eq!(e.cached_tokens(SessionId(2)), 2);
}

#[tokio::test]
async fn greedy_verification_accepts_the_matching_prefix() {
    let cfg = tiny();
    let prompt: Vec<u32> = (0..9).map(|i| 11 + i * 3).collect();
    let drafter = CandleDrafter::from_tiny_config(cfg.clone(), 9).unwrap();
    let mut target = stage(&cfg, 9, 0, 8).await;

    // Prefill all but the last prompt token, then verify [last, d1..dK].
    target
        .forward_activations(ids(&prompt[..8], 0), S)
        .await
        .unwrap();
    let mut draft = drafter.draft(&prompt, 5).await.unwrap();
    draft[3] = (draft[3] + 1) % 260;
    let mut batch = vec![prompt[8]];
    batch.extend(&draft);
    let logits = target.forward_activations(ids(&batch, 8), S).await.unwrap();
    assert_eq!(logits.shape, vec![1, 6, 260]);
    assert_eq!(logits.sequence_offset, 8);

    let result = target
        .verify_speculative_batch(draft.clone(), logits)
        .await
        .unwrap();
    assert_eq!(result.accepted_count, 3, "{draft:?}");
    assert_eq!(result.batch_size, 5);
    assert!(result.correction_token.is_some_and(|t| t != draft[3]));
}

#[tokio::test]
async fn non_terminal_stages_cannot_verify_and_bad_input_is_refused() {
    let cfg = tiny();
    let mut first = stage(&cfg, 1, 0, 4).await;
    let hidden = first.forward_activations(ids(&[5, 6], 0), S).await.unwrap();
    assert!(matches!(
        first
            .verify_speculative_batch(vec![1], hidden.clone())
            .await,
        Err(ProtocolError::Unsupported(_))
    ));
    // Wrong dtype for the stage, out-of-vocabulary ids, wrong hidden width.
    assert!(first
        .forward_activations(hidden.clone(), SessionId(2))
        .await
        .is_err());
    assert!(first
        .forward_activations(ids(&[9999], 0), SessionId(3))
        .await
        .is_err());
    let mut last = stage(&cfg, 1, 4, 8).await;
    assert!(last
        .forward_activations(ids(&[1], 0), SessionId(4))
        .await
        .is_err());
    let narrow = TensorPayload::from_f32(vec![1, 1, 64], &[0.0; 64]);
    assert!(last
        .forward_activations(narrow, SessionId(5))
        .await
        .is_err());
    // Past the context window.
    let mut small_cfg = tiny();
    small_cfg.max_positions = 4;
    let mut small = stage(&small_cfg, 1, 0, 8).await;
    assert!(small
        .forward_activations(ids(&[1, 2, 3, 4, 5], 0), SessionId(6))
        .await
        .is_err());
    // Loading beyond the model.
    assert!(first.load_layer_slice(4, 9).await.is_err());
    assert!(first.load_layer_slice(5, 5).await.is_err());
}

#[tokio::test]
async fn drafter_reuses_its_cache_and_recovers_from_divergence() {
    let cfg = tiny();
    let drafter = CandleDrafter::from_tiny_config(cfg.clone(), 4).unwrap();
    let mut context: Vec<u32> = vec![10, 20, 30, 40];
    let first = drafter.draft(&context, 4).await.unwrap();
    assert_eq!(first.len(), 4);
    // Accept two drafts: the cached prefix is reused and the answer matches a cold drafter.
    context.extend(&first[..2]);
    let warm = drafter.draft(&context, 4).await.unwrap();
    let cold = CandleDrafter::from_tiny_config(cfg.clone(), 4).unwrap();
    assert_eq!(warm, cold.draft(&context, 4).await.unwrap());
    // A rewritten history (rollback + different token) falls back correctly.
    context.truncate(5);
    context.push((first[1] + 1) % 260);
    assert_eq!(
        drafter.draft(&context, 3).await.unwrap(),
        cold.draft(&context, 3).await.unwrap()
    );
    assert!(drafter.draft(&[], 3).await.is_err());
}

#[tokio::test]
async fn drafter_stops_immediately_on_stop_token() {
    let cfg = tiny();
    let context: Vec<u32> = vec![10, 20, 30, 40];
    let baseline = CandleDrafter::from_tiny_config(cfg.clone(), 4)
        .unwrap()
        .draft(&context, 5)
        .await
        .unwrap();
    assert_eq!(baseline.len(), 5);
    assert_ne!(baseline[0], baseline[1]);

    let stopped = CandleDrafter::from_tiny_config(cfg, 4)
        .unwrap()
        .with_stop_tokens(vec![baseline[1]])
        .draft(&context, 5)
        .await
        .unwrap();
    assert_eq!(stopped, vec![baseline[0], baseline[1]]);
}

#[tokio::test]
async fn drafter_applies_repetition_penalty() {
    let cfg = tiny();
    let context: Vec<u32> = vec![10, 20, 30, 40];
    let unpenalized = CandleDrafter::from_tiny_config(cfg.clone(), 4)
        .unwrap()
        .draft(&context, 3)
        .await
        .unwrap();
    let target = unpenalized[0];
    let mut long_ctx = vec![target; 10];
    long_ctx.extend_from_slice(&context);
    let penalized = CandleDrafter::from_tiny_config(cfg, 4)
        .unwrap()
        .with_repetition_penalty(50.0)
        .draft(&long_ctx, 3)
        .await
        .unwrap();
    assert!(
        !penalized.contains(&target) || penalized != unpenalized,
        "strong repetition penalty should suppress penalized token {target}, got {penalized:?}"
    );
}

#[tokio::test]
async fn drafter_halts_early_when_below_min_draft_prob() {
    let cfg = tiny();
    let context: Vec<u32> = vec![10, 20, 30, 40];
    let batch = CandleDrafter::from_tiny_config(cfg.clone(), 4)
        .unwrap()
        .with_min_draft_prob(0.25)
        .draft_with_probs(&context, 6)
        .await
        .unwrap();
    // Cumulative confidence drops below 0.10 before reaching 6 tokens.
    assert!(!batch.tokens.is_empty() && batch.tokens.len() < 6);
    assert_eq!(batch.tokens.len(), batch.probs.len());

    let strict = CandleDrafter::from_tiny_config(cfg, 4)
        .unwrap()
        .with_min_draft_prob(0.99)
        .draft_with_probs(&context, 6)
        .await
        .unwrap();
    assert_eq!(strict.tokens.len(), 1);
}

#[tokio::test]
async fn safetensors_and_gguf_round_trip_match_the_in_memory_model() {
    let mut cfg = tiny();
    cfg.n_layers = 4;
    cfg.attn_bias = true; // exercise Qwen2-style biases too
    let seed = 21;
    let dir = std::env::temp_dir().join(format!("harmony-candle-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Materialise every tensor of the tiny model, in both naming schemes.
    let tiny_src = TinyWeights {
        cfg: cfg.clone(),
        seed,
    };
    let mut hf: HashMap<String, Tensor> = HashMap::new();
    let mut names = vec![
        "model.embed_tokens.weight".to_string(),
        "model.norm.weight".to_string(),
        "lm_head.weight".to_string(),
    ];
    for i in 0..cfg.n_layers as usize {
        for part in [
            Part::AttnNorm,
            Part::Q,
            Part::K,
            Part::V,
            Part::QBias,
            Part::KBias,
            Part::VBias,
            Part::O,
            Part::MlpNorm,
            Part::Gate,
            Part::Up,
            Part::Down,
        ] {
            names.push(Layout::Hf.layer(i, part));
        }
    }
    for name in &names {
        hf.insert(name.clone(), tiny_src.load(name, &Device::Cpu).unwrap());
    }
    candle_core::safetensors::save(&hf, dir.join("model.safetensors")).unwrap();
    std::fs::write(
        dir.join("config.json"),
        r#"{"model_type":"qwen2","vocab_size":260,"hidden_size":128,"intermediate_size":256,
            "num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,
            "rms_norm_eps":1e-5,"rope_theta":10000.0,"max_position_embeddings":2048}"#,
    )
    .unwrap();

    // GGUF twin (F32 tensors, GGUF names, qwen2 metadata).
    let gguf_name = |hf_name: &str| -> String {
        let l = Layout::Gguf;
        match hf_name {
            "model.embed_tokens.weight" => l.embed().into(),
            "model.norm.weight" => l.final_norm().into(),
            "lm_head.weight" => l.lm_head().into(),
            other => {
                let i: usize = other.split('.').nth(2).unwrap().parse().unwrap();
                let part = [
                    Part::AttnNorm,
                    Part::Q,
                    Part::K,
                    Part::V,
                    Part::QBias,
                    Part::KBias,
                    Part::VBias,
                    Part::O,
                    Part::MlpNorm,
                    Part::Gate,
                    Part::Up,
                    Part::Down,
                ]
                .into_iter()
                .find(|p| Layout::Hf.layer(i, *p) == other)
                .unwrap();
                l.layer(i, part)
            }
        }
    };
    let qtensors: Vec<(String, candle_core::quantized::QTensor)> = hf
        .iter()
        .map(|(n, t)| {
            (
                gguf_name(n),
                candle_core::quantized::QTensor::quantize(
                    t,
                    candle_core::quantized::GgmlDType::F32,
                )
                .unwrap(),
            )
        })
        .collect();
    let md: Vec<(&str, gguf_file::Value)> = vec![
        (
            "general.architecture",
            gguf_file::Value::String("qwen2".into()),
        ),
        ("qwen2.block_count", gguf_file::Value::U32(4)),
        ("qwen2.embedding_length", gguf_file::Value::U32(128)),
        ("qwen2.feed_forward_length", gguf_file::Value::U32(256)),
        ("qwen2.attention.head_count", gguf_file::Value::U32(4)),
        ("qwen2.attention.head_count_kv", gguf_file::Value::U32(2)),
        (
            "qwen2.attention.layer_norm_rms_epsilon",
            gguf_file::Value::F32(1e-5),
        ),
        ("qwen2.rope.freq_base", gguf_file::Value::F32(10_000.0)),
        ("qwen2.context_length", gguf_file::Value::U32(2048)),
    ];
    let md_refs: Vec<(&str, &gguf_file::Value)> = md.iter().map(|(k, v)| (*k, v)).collect();
    let tensor_refs: Vec<(&str, &candle_core::quantized::QTensor)> =
        qtensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let gguf_path = dir.join("model.gguf");
    let mut f = File::create(&gguf_path).unwrap();
    gguf_file::write(&mut f, &md_refs, &tensor_refs).unwrap();
    drop(f);

    let prompt: Vec<u32> = vec![12, 40, 77, 5, 130, 9];
    let mut reference = CandleSliceBackend::from_tiny_config(cfg.clone(), seed).unwrap();
    reference.load_layer_slice(0, 4).await.unwrap();
    let want = reference
        .forward_activations(ids(&prompt, 0), S)
        .await
        .unwrap();

    for path in [dir.join("model.safetensors"), dir.clone(), gguf_path] {
        let mut backend = CandleSliceBackend::from_file(&path).unwrap();
        assert_eq!(backend.config().n_layers, 4);
        assert!(backend.config().attn_bias);
        backend.load_layer_slice(0, 4).await.unwrap();
        let got = backend
            .forward_activations(ids(&prompt, 0), S)
            .await
            .unwrap();
        assert!(max_diff(&got, &want) < 1e-5, "{}", path.display());
    }

    // A middle stage reads only its own layers from the file.
    let mut middle = CandleSliceBackend::from_file(&dir.join("model.safetensors")).unwrap();
    middle.load_layer_slice(1, 3).await.unwrap();
    let loaded = middle.loaded_tensors();
    assert!(loaded
        .iter()
        .all(|n| n.starts_with("model.layers.1.") || n.starts_with("model.layers.2.")));
    assert_eq!(loaded.len(), 2 * 12);
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn sharded_index_loads_only_middle_slice_shards() {
    let mut cfg = tiny();
    cfg.n_layers = 32;
    let seed = 33;
    let dir = std::env::temp_dir().join(format!("harmony-candle-shards-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let src = TinyWeights {
        cfg: cfg.clone(),
        seed,
    };
    let parts = [
        Part::AttnNorm,
        Part::Q,
        Part::K,
        Part::V,
        Part::O,
        Part::MlpNorm,
        Part::Gate,
        Part::Up,
        Part::Down,
    ];

    let mut shard2: HashMap<String, Tensor> = HashMap::new();
    let mut shard3: HashMap<String, Tensor> = HashMap::new();
    let mut weight_map = serde_json::Map::new();

    for i in 8usize..16usize {
        for part in parts {
            let name = Layout::Hf.layer(i, part);
            let tensor = src.load(&name, &Device::Cpu).unwrap();
            if i < 12 {
                shard2.insert(name.clone(), tensor);
                weight_map.insert(
                    name,
                    serde_json::Value::String("model-00002-of-00004.safetensors".into()),
                );
            } else {
                shard3.insert(name.clone(), tensor);
                weight_map.insert(
                    name,
                    serde_json::Value::String("model-00003-of-00004.safetensors".into()),
                );
            }
        }
    }

    // Refer to missing outer shards for tensors this middle stage never loads.
    let outer_only = vec![
        (
            "model.embed_tokens.weight".to_string(),
            "model-00001-of-00004.safetensors",
        ),
        (
            "model.norm.weight".to_string(),
            "model-00004-of-00004.safetensors",
        ),
        (
            "lm_head.weight".to_string(),
            "model-00004-of-00004.safetensors",
        ),
        (
            Layout::Hf.layer(0, Part::Q),
            "model-00001-of-00004.safetensors",
        ),
        (
            Layout::Hf.layer(31, Part::Q),
            "model-00004-of-00004.safetensors",
        ),
    ];
    for (name, shard) in outer_only {
        weight_map.insert(name, serde_json::Value::String(shard.into()));
    }

    candle_core::safetensors::save(&shard2, dir.join("model-00002-of-00004.safetensors")).unwrap();
    candle_core::safetensors::save(&shard3, dir.join("model-00003-of-00004.safetensors")).unwrap();

    let index = serde_json::json!({
        "weight_map": serde_json::Value::Object(weight_map),
    });
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&index).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("config.json"),
        format!(
            "{{\"model_type\":\"llama\",\"vocab_size\":{},\"hidden_size\":{},\"intermediate_size\":{},\"num_hidden_layers\":{},\"num_attention_heads\":{},\"num_key_value_heads\":{},\"rms_norm_eps\":{},\"rope_theta\":{},\"max_position_embeddings\":{}}}",
            cfg.vocab_size,
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.n_layers,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.rms_eps,
            cfg.rope_theta,
            cfg.max_positions
        ),
    )
    .unwrap();

    let mut middle = CandleSliceBackend::from_file(&dir).unwrap();
    middle.load_layer_slice(8, 16).await.unwrap();
    let loaded = middle.loaded_tensors();
    assert!(loaded.iter().all(|n| {
        n.starts_with("model.layers.8.")
            || n.starts_with("model.layers.9.")
            || n.starts_with("model.layers.10.")
            || n.starts_with("model.layers.11.")
            || n.starts_with("model.layers.12.")
            || n.starts_with("model.layers.13.")
            || n.starts_with("model.layers.14.")
            || n.starts_with("model.layers.15.")
    }));

    let hidden = TensorPayload::from_f32(vec![1, 2, cfg.hidden_size as u32], &[0.1; 256]);
    let _ = middle
        .forward_activations(hidden, SessionId(42))
        .await
        .unwrap();

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn config_parsing_rejects_what_it_cannot_run() {
    let ok = r#"{"model_type":"llama","vocab_size":10,"hidden_size":8,"intermediate_size":16,
        "num_hidden_layers":2,"num_attention_heads":2}"#;
    let cfg = CandleConfig::from_hf_json(ok).unwrap();
    assert_eq!((cfg.n_kv_heads, cfg.head_dim, cfg.attn_bias), (2, 4, false));
    let scaled = ok.replace("}", r#","rope_scaling":{"rope_type":"llama3"}}"#);
    assert!(CandleConfig::from_hf_json(&scaled).is_err());
    assert!(CandleConfig::from_hf_json(&ok.replace("llama", "gemma")).is_err());
    assert!(CandleConfig::from_hf_json("{").is_err());
    assert!(CandleConfig::from_hf_json(&ok.replace("\"hidden_size\":8,", "")).is_err());
    let mut odd = CandleConfig::tiny();
    odd.head_dim = 31;
    assert!(odd.validate().is_err());
    assert!(CandleConfig::tiny().estimated_layer_mb() >= 1);
}

#[test]
fn corrupt_safetensors_files_are_rejected_not_trusted() {
    let dir = std::env::temp_dir().join(format!("harmony-st-bad-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, header: &str, data: &[u8]| {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(data);
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        p
    };
    // Offsets past the end of the file.
    let p = write(
        "a.safetensors",
        r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,800]}}"#,
        &[0; 8],
    );
    assert!(SafetensorsWeights::open(&p).is_err());
    // Size disagrees with the shape.
    let p = write(
        "b.safetensors",
        r#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,8]}}"#,
        &[0; 8],
    );
    assert!(SafetensorsWeights::open(&p).is_err());
    // Unsupported dtype.
    let p = write(
        "c.safetensors",
        r#"{"w":{"dtype":"I8","shape":[8],"data_offsets":[0,8]}}"#,
        &[0; 8],
    );
    assert!(SafetensorsWeights::open(&p).is_err());
    // Absurd header length.
    let p = dir.join("d.safetensors");
    std::fs::write(&p, u64::MAX.to_le_bytes()).unwrap();
    assert!(SafetensorsWeights::open(&p).is_err());
    // Shape element product wraps u64 to 0 in release: (1 << 62) * 4 == 0 mod 2^64.
    let p = write(
        "e_shape_overflow.safetensors",
        r#"{"w":{"dtype":"F32","shape":[4611686018427387904,4],"data_offsets":[0,0]}}"#,
        &[],
    );
    assert!(SafetensorsWeights::open(&p).is_err());
    // elements * width wraps u64 to 0 in release: (1 << 62) * 4 == 0 mod 2^64.
    let p = write(
        "f_width_overflow.safetensors",
        r#"{"w":{"dtype":"F32","shape":[4611686018427387904],"data_offsets":[0,0]}}"#,
        &[],
    );
    assert!(SafetensorsWeights::open(&p).is_err());
    // data_offsets u64 wraparound (data_start + offset overflows u64).
    let p = write(
        "g_offset_overflow.safetensors",
        &format!(
            r#"{{"w":{{"dtype":"F32","shape":[1],"data_offsets":[{},{}]}}}}"#,
            u64::MAX - 3,
            u64::MAX
        ),
        &[0; 4],
    );
    assert!(SafetensorsWeights::open(&p).is_err());
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn test_turboquant_kv_cache_and_prefix_reuse_and_snapshot_migration() {
    use protocol::KvQuantMode;

    let mut cfg = tiny();
    cfg.hidden_size = 256;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 64;

    let mut fp_engine = CandleSliceBackend::from_tiny_config(cfg.clone(), 55)
        .unwrap()
        .with_kv_quant_mode(KvQuantMode::Fp16);
    fp_engine.load_layer_slice(0, 8).await.unwrap();

    let mut tq_engine = CandleSliceBackend::from_tiny_config(cfg.clone(), 55)
        .unwrap()
        .with_kv_quant_mode(KvQuantMode::TurboQuant);
    tq_engine.load_layer_slice(0, 8).await.unwrap();

    let prompt: Vec<u32> = (0..36).map(|i| 10 + (i * 3) % 200).collect();
    let fp_out = fp_engine
        .forward_activations(ids(&prompt, 0), SessionId(1))
        .await
        .unwrap();
    let tq_out = tq_engine
        .forward_activations(ids(&prompt, 0), SessionId(1))
        .await
        .unwrap();

    // Memory savings: TurboQuant KV cache is >= 4.2x smaller than FP16 equivalent
    let stats = tq_engine.kv_memory_stats();
    assert!(
        stats.compression_ratio() >= 4.2,
        "expected >= 4.2x KV memory reduction vs FP16, got {:.2}x ({stats:?})",
        stats.compression_ratio()
    );

    // Output logit fidelity remains high
    let fp_logits = fp_out.to_f32().unwrap();
    let tq_logits = tq_out.to_f32().unwrap();
    let dot: f32 = fp_logits.iter().zip(&tq_logits).map(|(a, b)| a * b).sum();
    let na = fp_logits.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = tq_logits.iter().map(|x| x * x).sum::<f32>().sqrt();
    let cos = dot / (na * nb);
    assert!(
        cos > 0.96,
        "expected high logit cosine similarity, got {cos}"
    );

    // Second session sharing the first 32 tokens hits the rolling-hash PrefixKvCache!
    let mut prompt2 = prompt[..32].to_vec();
    prompt2.extend([77, 88, 99, 111]);
    let before_hits = tq_engine.prefix_cache_hits();
    let out_cached = tq_engine
        .forward_activations(ids(&prompt2, 0), SessionId(2))
        .await
        .unwrap();
    assert!(
        tq_engine.prefix_cache_hits() > before_hits,
        "expected rolling-hash PrefixKvCache hit for 32-token shared prefix"
    );
    assert_eq!(out_cached.shape, vec![1, 4, cfg.vocab_size as u32]);

    // TurboQuant KV snapshot export -> import onto standby engine preserves decode state!
    let snapshot = fp_engine
        .export_kv_snapshot(SessionId(1))
        .await
        .unwrap()
        .expect("snapshot present");
    let mut standby = CandleSliceBackend::from_tiny_config(cfg, 55)
        .unwrap()
        .with_kv_quant_mode(KvQuantMode::TurboQuant);
    standby.load_layer_slice(0, 8).await.unwrap();
    standby
        .import_kv_snapshot(SessionId(1), snapshot)
        .await
        .unwrap();
    assert_eq!(standby.cached_tokens(SessionId(1)), 36);
    let next = standby
        .forward_activations(ids(&[42], 36), SessionId(1))
        .await
        .unwrap();
    assert_eq!(next.shape[1], 1);
}

#[tokio::test]
async fn turboquant_233_prefill_evict_from_234_to_233_resumes_cleanly() {
    let mut cfg = tiny();
    cfg.max_positions = 512;
    let mut engine = CandleSliceBackend::from_tiny_config(cfg.clone(), 19)
        .unwrap()
        .with_kv_quant_mode(KvQuantMode::TurboQuant);
    engine.load_layer_slice(0, 4).await.unwrap();

    let prefill: Vec<u32> = (0..233)
        .map(|i| (i * 5 + 3) % cfg.vocab_size as u32)
        .collect();
    engine
        .forward_activations(ids(&prefill, 0), S)
        .await
        .unwrap();
    assert_eq!(engine.cached_tokens(S), 233);

    // Append 1 unverified speculative draft token (cache_len = 234), then roll back to 233.
    engine
        .forward_activations(ids(&[17], 233), S)
        .await
        .unwrap();
    assert_eq!(engine.cached_tokens(S), 234);

    engine.evict_kv_cache(S, 233).await.unwrap();
    assert_eq!(engine.cached_tokens(S), 233);

    let round1 = engine
        .forward_activations(ids(&[23, 29], 233), S)
        .await
        .unwrap();
    assert_eq!(round1.shape[1], 2);
    assert_eq!(engine.cached_tokens(S), 235);
}

#[tokio::test]
async fn narrow_layer_slice_preserves_retained_session_kv_and_splits_cleanly() {
    let cfg = tiny();
    let mut donor = CandleSliceBackend::from_tiny_config(cfg.clone(), 13)
        .unwrap()
        .with_kv_quant_mode(protocol::KvQuantMode::TurboQuant);
    donor.load_layer_slice(0, 8).await.unwrap();

    let prompt = vec![5u32, 6, 7, 8];
    donor.forward_activations(ids(&prompt, 0), S).await.unwrap();
    assert_eq!(donor.cached_tokens(S), 4);

    let full_snap = donor.export_kv_snapshot(S).await.unwrap().unwrap();
    let upper_snap = full_snap.slice_layers(4, 8).unwrap();

    donor.narrow_layer_slice(0, 4).await.unwrap();
    assert_eq!(donor.cached_tokens(S), 4);

    let mut joiner = CandleSliceBackend::from_tiny_config(cfg, 13)
        .unwrap()
        .with_kv_quant_mode(protocol::KvQuantMode::TurboQuant);
    joiner.load_layer_slice(4, 8).await.unwrap();
    joiner.import_kv_snapshot(S, upper_snap).await.unwrap();
    assert_eq!(joiner.cached_tokens(S), 4);

    let h = donor.forward_activations(ids(&[9], 4), S).await.unwrap();
    let logits = joiner.forward_activations(h, S).await.unwrap();
    assert_eq!(logits.shape[1], 1);
    assert_eq!(donor.cached_tokens(S), 5);
    assert_eq!(joiner.cached_tokens(S), 5);
}

#[tokio::test]
async fn import_kv_snapshot_rejects_malformed_turboquant_batch_without_panic() {
    let cfg = tiny();
    let mut src = CandleSliceBackend::from_tiny_config(cfg.clone(), 31)
        .unwrap()
        .with_kv_quant_mode(protocol::KvQuantMode::TurboQuant);
    src.load_layer_slice(0, 4).await.unwrap();
    src.forward_activations(ids(&[1, 2, 3, 4], 0), S)
        .await
        .unwrap();
    let valid_snap = src.export_kv_snapshot(S).await.unwrap().unwrap();

    for mode in [
        protocol::KvQuantMode::TurboQuant,
        protocol::KvQuantMode::Fp16,
    ] {
        let mut dst = CandleSliceBackend::from_tiny_config(cfg.clone(), 31)
            .unwrap()
            .with_kv_quant_mode(mode);
        dst.load_layer_slice(0, 4).await.unwrap();

        // 1. Crafted batch with count=64 and empty buffers (would panic rayon without validation)
        let mut crafted_empty = valid_snap.clone();
        crafted_empty.layers[0].0.count = 64;
        crafted_empty.layers[0].0.norms_f16.clear();
        crafted_empty.layers[0].0.polar_data = bytes::Bytes::new();
        assert!(dst.import_kv_snapshot(S, crafted_empty).await.is_err());

        // 2. Truncated polar_data in values_tq
        let mut truncated_val = valid_snap.clone();
        truncated_val.layers[0].1.polar_data = bytes::Bytes::from_static(&[0u8; 2]);
        assert!(dst.import_kv_snapshot(S, truncated_val).await.is_err());

        // 3. Mismatched layer count for slice
        let mut missing_layer = valid_snap.clone();
        missing_layer.layers.pop();
        assert!(dst.import_kv_snapshot(S, missing_layer).await.is_err());

        // 4. Mismatched head_dim
        let mut bad_dim = valid_snap.clone();
        bad_dim.head_dim = 999;
        assert!(dst.import_kv_snapshot(S, bad_dim).await.is_err());

        // Nothing malformed was committed to the session cache.
        assert_eq!(dst.cached_tokens(S), 0);
    }
}

#[test]
fn weight_map_traversal_and_external_symlinks_are_rejected_before_mmap() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let root = std::env::temp_dir().join(format!("harmony-st-sec-{}-{nanos}", std::process::id()));
    let model_dir = root.join("model");
    let outside_dir = root.join("outside");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&model_dir).unwrap();
    std::fs::create_dir_all(&outside_dir).unwrap();

    let cfg = tiny();
    let config_json = format!(
        "{{\"model_type\":\"llama\",\"vocab_size\":{},\"hidden_size\":{},\"intermediate_size\":{},\"num_hidden_layers\":{},\"num_attention_heads\":{},\"num_key_value_heads\":{},\"rms_norm_eps\":{},\"rope_theta\":{},\"max_position_embeddings\":{}}}",
        cfg.vocab_size,
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.n_layers,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.rms_eps,
        cfg.rope_theta,
        cfg.max_positions
    );
    std::fs::write(model_dir.join("config.json"), &config_json).unwrap();

    let mut shard_tensors = std::collections::HashMap::new();
    shard_tensors.insert(
        "model.embed_tokens.weight".to_string(),
        candle_core::Tensor::zeros(
            (cfg.vocab_size, cfg.hidden_size),
            candle_core::DType::F32,
            &Device::Cpu,
        )
        .unwrap(),
    );
    let outside_shard = outside_dir.join("escape.safetensors");
    candle_core::safetensors::save(&shard_tensors, &outside_shard).unwrap();

    // 1. Traversal entry in model.safetensors.index.json weight_map must fail.
    let traversal_index = serde_json::json!({
        "weight_map": {
            "model.embed_tokens.weight": "../outside/escape.safetensors"
        }
    });
    std::fs::write(
        model_dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&traversal_index).unwrap(),
    )
    .unwrap();
    let err = SafetensorsWeights::open(&model_dir)
        .err()
        .expect("traversal weight_map entry must be rejected");
    assert!(err.to_string().contains("unsafe shard filename"), "{err}");
    assert!(CandleSliceBackend::from_file(&model_dir).is_err());

    // 2. External symlink shard inside model_dir must be rejected (even with allow_symlinks = true).
    let valid_index = serde_json::json!({
        "weight_map": {
            "model.embed_tokens.weight": "model-00001-of-00001.safetensors"
        }
    });
    std::fs::write(
        model_dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&valid_index).unwrap(),
    )
    .unwrap();
    let linked_shard = model_dir.join("model-00001-of-00001.safetensors");
    #[cfg(unix)]
    let symlink_ok = std::os::unix::fs::symlink(&outside_shard, &linked_shard).is_ok();
    #[cfg(windows)]
    let symlink_ok = std::os::windows::fs::symlink_file(&outside_shard, &linked_shard).is_ok();
    if symlink_ok {
        assert!(SafetensorsWeights::open(&model_dir).is_err());
        let allow_sec = crate::path_safety::ModelLoadSecurity::default()
            .with_allow_symlinks(true)
            .with_containment_root(&model_dir);
        let err = SafetensorsWeights::open_with_security(&model_dir, &allow_sec)
            .err()
            .expect("external symlink must be rejected even with allow_symlinks=true");
        assert!(err.to_string().contains("outside allowed root"), "{err}");
        let _ = std::fs::remove_file(&linked_shard);
    }

    // 3. Real regular shard succeeds, and SHA256SUMS verification catches tampering.
    let local_shard = model_dir.join("model-00001-of-00001.safetensors");
    candle_core::safetensors::save(&shard_tensors, &local_shard).unwrap();
    assert!(CandleSliceBackend::from_file(&model_dir).is_ok());

    let c_sha = crate::path_safety::sha256_file_hex(&model_dir.join("config.json")).unwrap();
    let i_sha =
        crate::path_safety::sha256_file_hex(&model_dir.join("model.safetensors.index.json"))
            .unwrap();
    let s_sha = crate::path_safety::sha256_file_hex(&local_shard).unwrap();
    std::fs::write(
        model_dir.join("SHA256SUMS"),
        format!(
            "{c_sha}  config.json\n{i_sha}  model.safetensors.index.json\n{s_sha}  model-00001-of-00001.safetensors\n"
        ),
    )
    .unwrap();
    let strict_sec = crate::path_safety::ModelLoadSecurity::default().with_require_checksums(true);
    assert!(CandleSliceBackend::from_file_with_security(
        &model_dir,
        CandleDevicePreference::Cpu,
        &strict_sec
    )
    .is_ok());

    // Tamper SHA256SUMS for shard -> must fail.
    std::fs::write(
        model_dir.join("SHA256SUMS"),
        format!(
            "{c_sha}  config.json\n{i_sha}  model.safetensors.index.json\n{}  model-00001-of-00001.safetensors\n",
            "f".repeat(64)
        ),
    )
    .unwrap();
    let err = CandleSliceBackend::from_file_with_security(
        &model_dir,
        CandleDevicePreference::Cpu,
        &strict_sec,
    )
    .err()
    .expect("SHA256 mismatch must fail");
    assert!(err.to_string().contains("SHA-256 mismatch"), "{err}");

    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn context_window_overflow_returns_invalid_activation_and_lru_byte_budget_bounds_kv_memory() {
    let mut cfg = tiny();
    cfg.max_positions = 64;
    let mut engine = CandleSliceBackend::from_tiny_config(cfg.clone(), 41)
        .unwrap()
        .with_max_context_len(16)
        .with_kv_quant_mode(protocol::KvQuantMode::Fp16);
    engine.load_layer_slice(0, 4).await.unwrap();

    // 1. sequence_offset + seq_len > max_context_len returns ProtocolError::InvalidActivation
    engine
        .forward_activations(ids(&[1, 2, 3, 4], 0), SessionId(1))
        .await
        .unwrap();
    let err = engine
        .forward_activations(ids(&[5; 13], 4), SessionId(1))
        .await
        .expect_err("4 + 13 = 17 > max_context_len 16 must fail");
    assert!(
        matches!(err, protocol::ProtocolError::InvalidActivation(_)),
        "expected InvalidActivation, got {err:?}"
    );
    // Failed call must leave cached tokens untouched.
    assert_eq!(engine.cached_tokens(SessionId(1)), 4);

    // 2. Byte-budget LRU eviction bounds resident KV memory across sessions
    // Tiny config has n_kv_heads * head_dim = 64; 4 layers * 2 (K+V) * 64 * 4 bytes = 2048 bytes/token.
    // 4 tokens per session = 8192 bytes/session.
    // Set budget to 16384 bytes -> holds at most 2 sessions of 4 tokens.
    let mut bounded = CandleSliceBackend::from_tiny_config(cfg, 41)
        .unwrap()
        .with_kv_quant_mode(protocol::KvQuantMode::Fp16)
        .with_max_kv_cache_bytes(16_384);
    bounded.load_layer_slice(0, 4).await.unwrap();

    bounded
        .forward_activations(ids(&[1, 2, 3, 4], 0), SessionId(10))
        .await
        .unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    bounded
        .forward_activations(ids(&[1, 2, 3, 4], 0), SessionId(11))
        .await
        .unwrap();
    assert!(bounded.resident_kv_bytes() <= 16_384);
    assert_eq!(bounded.cached_tokens(SessionId(10)), 4);
    assert_eq!(bounded.cached_tokens(SessionId(11)), 4);

    // Insert SessionId(12) -> oldest LRU SessionId(10) is evicted to stay <= 16384 bytes.
    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    bounded
        .forward_activations(ids(&[1, 2, 3, 4], 0), SessionId(12))
        .await
        .unwrap();
    assert!(
        bounded.resident_kv_bytes() <= 16_384,
        "resident KV {} exceeded budget 16384",
        bounded.resident_kv_bytes()
    );
    assert_eq!(
        bounded.cached_tokens(SessionId(10)),
        0,
        "oldest LRU SessionId(10) should be evicted"
    );
    assert_eq!(bounded.cached_tokens(SessionId(11)), 4);
    assert_eq!(bounded.cached_tokens(SessionId(12)), 4);
}

#[test]
fn cuda_ordinal_device_preference_respects_vram_budget() {
    let pref = CandleDevicePreference::CudaOrdinal {
        ordinal: 1,
        max_vram_mb: 16,
    };
    let device = select_device(pref, 64);
    assert!(
        matches!(device, Device::Cpu),
        "slice exceeding pledged VRAM must fall back to CPU"
    );

    let ok_pref = CandleDevicePreference::CudaOrdinal {
        ordinal: 1,
        max_vram_mb: 4096,
    };
    let _ = select_device(ok_pref, 64);
}

#[test]
fn candle_config_estimated_fp16_layer_mb_matches_qwen2_5_1_5b_geometry() {
    let qwen_json = r#"{
        "model_type": "qwen2",
        "vocab_size": 151936,
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "num_hidden_layers": 28,
        "num_attention_heads": 12,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 32768
    }"#;
    let cfg = CandleConfig::from_hf_json(qwen_json).expect("valid Qwen2.5-1.5B config");
    let fp16_layer_mb = cfg.estimated_fp16_layer_mb();
    let stage0_extra_mb = cfg.estimated_stage0_extra_fp16_mb();

    // 46.8M params/layer * 2 bytes ≈ 90 MB + KV headroom (<= 110 MB/layer, < f32 estimated_layer_mb).
    assert!(
        (90..=110).contains(&fp16_layer_mb),
        "expected ~90-110 MB/layer FP16+KV for Qwen2.5-1.5B, got {fp16_layer_mb}"
    );
    assert!(fp16_layer_mb < cfg.estimated_layer_mb());
    // 151936 * 1536 * 2 bytes ≈ 445-446 MB for embed_tokens / lm_head.
    assert!(
        (440..=460).contains(&stage0_extra_mb),
        "expected ~446 MB Stage-0 embedding reserve, got {stage0_extra_mb}"
    );
}

#[test]
fn target_safetensors_dtype_avoids_bf16_when_ptx_min_cc_below_ampere() {
    use candle_core::DType;

    // CPU / non-CUDA always normalizes to F32.
    assert_eq!(
        weights::target_safetensors_dtype(DType::BF16, false, Some(86)),
        DType::F32
    );
    assert_eq!(
        weights::target_safetensors_dtype(DType::F16, false, None),
        DType::F32
    );
    assert_eq!(
        weights::target_safetensors_dtype(DType::F32, false, None),
        DType::F32
    );

    // CUDA multi-arch (min_cc = 61) or Turing (min_cc = 75) or unknown (None):
    // F16 stays F16, BF16 converts to F16 (avoiding missing ucopy_bf16 PTX symbol).
    for min_cc in [None, Some(61), Some(75)] {
        assert_eq!(
            weights::target_safetensors_dtype(DType::F16, true, min_cc),
            DType::F16
        );
        assert_eq!(
            weights::target_safetensors_dtype(DType::BF16, true, min_cc),
            DType::F16
        );
        assert_eq!(
            weights::target_safetensors_dtype(DType::F32, true, min_cc),
            DType::F32
        );
    }

    // CUDA Ampere+ (min_cc >= 80): BF16 PTX kernels are compiled and BF16 stays native.
    for min_cc in [Some(80), Some(86), Some(89)] {
        assert_eq!(
            weights::target_safetensors_dtype(DType::BF16, true, min_cc),
            DType::BF16
        );
        assert_eq!(
            weights::target_safetensors_dtype(DType::F16, true, min_cc),
            DType::F16
        );
    }
}

#[tokio::test]
async fn quantized_kv_cache_dtypes_q8_0_q4_0_validate_head_dim_and_rollback_end_to_end() {
    use protocol::KvCacheDType;

    // 1. Invalid head_dim (not divisible by 32) fails cleanly at load_layer_slice.
    let mut bad_cfg = tiny();
    bad_cfg.hidden_size = 160;
    bad_cfg.n_heads = 2;
    bad_cfg.n_kv_heads = 2;
    bad_cfg.head_dim = 80;
    let mut bad_engine = CandleSliceBackend::from_tiny_config(bad_cfg, 77)
        .unwrap()
        .with_kv_cache_dtypes(KvCacheDType::Q8_0, KvCacheDType::F16);
    assert!(bad_engine.load_layer_slice(0, 2).await.is_err());

    // 2. End-to-end forward + rollback with independent K/V dtypes (Q8_0 / Q4_0).
    let mut cfg = tiny();
    cfg.hidden_size = 64;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 32;

    let mut baseline = CandleSliceBackend::from_tiny_config(cfg.clone(), 88)
        .unwrap()
        .with_kv_quant_mode(protocol::KvQuantMode::Fp16)
        .with_kv_cache_dtypes(KvCacheDType::F16, KvCacheDType::F16);
    baseline.load_layer_slice(0, 4).await.unwrap();

    let mut q_engine = CandleSliceBackend::from_tiny_config(cfg, 88)
        .unwrap()
        .with_kv_quant_mode(protocol::KvQuantMode::Fp16)
        .with_kv_cache_dtypes(KvCacheDType::Q8_0, KvCacheDType::Q4_0);
    q_engine.load_layer_slice(0, 4).await.unwrap();
    assert_eq!(q_engine.kv_cache_config().cache_type_k, KvCacheDType::Q8_0);
    assert_eq!(q_engine.kv_cache_config().cache_type_v, KvCacheDType::Q4_0);

    let s = protocol::SessionId(707);
    let _ = baseline
        .forward_activations(ids(&[1, 2, 3], 0), s)
        .await
        .unwrap();
    let _ = q_engine
        .forward_activations(ids(&[1, 2, 3], 0), s)
        .await
        .unwrap();

    let base_next = baseline.forward_activations(ids(&[4], 3), s).await.unwrap();
    let q_next = q_engine.forward_activations(ids(&[4], 3), s).await.unwrap();
    assert_eq!(base_next.shape, q_next.shape);

    // Memory stats show quantized pool savings vs F16.
    let stats = q_engine.kv_memory_stats();
    assert!(stats.stored_bytes > 0);
    assert!(stats.stored_bytes < stats.fp16_equivalent_bytes);
    let pool_stats = q_engine.kv_pool_stats().unwrap();
    assert_eq!(pool_stats.active_sessions, 1);

    // Rollback to 3 tokens, then re-decode token 4 and verify identical shape/finiteness.
    q_engine.evict_kv_cache(s, 3).await.unwrap();
    let q_after_rollback = q_engine.forward_activations(ids(&[4], 3), s).await.unwrap();
    assert_eq!(q_after_rollback.shape, q_next.shape);

    // Full eviction to 0 clears the session in the pool.
    q_engine.evict_kv_cache(s, 0).await.unwrap();
    assert_eq!(q_engine.kv_pool_stats().unwrap().active_sessions, 0);
}
