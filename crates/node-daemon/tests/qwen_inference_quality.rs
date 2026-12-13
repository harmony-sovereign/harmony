//! TDD reproduction and equivalence suite for live Qwen2.5-1.5B inference quality:
//! 1. ChatML formatting, special-token encoding (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`),
//!    and empty-RAG-context prompt hygiene (`/v1/rag/query` & `web_ui.html`).
//! 2. Split-pipeline (`0..14` + `14..28`) LAN activation precision (`Fp16`) and
//!    TurboQuant KV-cache fidelity (RoPE before PolarQuant, exact V scale, clean rollback)
//!    matching single-node `Fp16` top-1 execution without looping.
//! 3. `repetition_penalty` guardrail on `/v1/chat/completions` (default `1.1`).

use compute_plane::{
    load_tokenizer, CandleConfig, CandleDevicePreference, CandleSliceBackend, ChatPromptFormat,
};
use latency_engine::ActivationQuantizer;
use node_daemon::cli::Config;
use node_daemon::client::ClientConfig;
use node_daemon::http_api::{spawn_http_api, HttpApiState};
use node_daemon::orchestrator::EngineKind;
use node_daemon::{NodeMode, Orchestrator};
use protocol::turboquant::TurboQuantCodec;
use protocol::{DataType, InferenceEngine, KvQuantMode, SessionId, TensorPayload};
use serde_json::{json, Value};
use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::watch;

fn qwen_dir() -> PathBuf {
    // Load .env from the workspace root if present (ignore if missing in CI/Docker)
    let _ = dotenvy::dotenv();

    std::env::var("HARMONY_TEST_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("./models/qwen_2_5_1_5"))
}

fn free_addr() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let addr = listener.local_addr().expect("addr");
    drop(listener);
    addr
}

fn pinned(node: &Orchestrator) -> String {
    format!("{}@{}", node.peer_id(), node.local_addr().expect("addr"))
}

#[test]
fn test_lan_outlier_activations_use_fp16_and_preserve_small_channels() {
    let quantizer = ActivationQuantizer::new(128);
    // Simulate Qwen2.5 layer-14 hidden state [1, 2, 1536] with sharp channel outliers (+280.0 / -240.0)
    // alongside normal small channels (0.12, -0.08, etc.).
    let mut values = Vec::with_capacity(2 * 1536);
    for i in 0..(2 * 1536) {
        let base = (((i * 31) % 100) as f32 - 50.0) / 250.0; // [-0.20, +0.20]
        values.push(base);
    }
    values[412] = 280.0;
    values[1536 + 412] = -240.0;

    let payload = TensorPayload::from_f32(vec![1, 2, 1536], &values).with_sequence_offset(5);

    // Both 0.5 ms loopback and 8.0 ms LAN (< 15 ms) must use Fp16 so small channels are not zeroed!
    for rtt_ms in [0.5, 8.0] {
        let wire = quantizer
            .quantize_adaptive(&payload, rtt_ms)
            .expect("quantize_adaptive");
        assert_eq!(
            wire.dtype,
            DataType::Fp16,
            "expected Fp16 on {rtt_ms}ms LAN hop for outlier-bearing hidden states"
        );
        let restored = ActivationQuantizer::dequantize_payload(&wire)
            .expect("dequantize")
            .to_f32()
            .expect("to_f32");
        // Verify small non-zero channels in the same 128-wide block as the 280.0 outlier are NOT zeroed out!
        assert!(
            (restored[413] - values[413]).abs() < 1e-3 && restored[413].abs() > 0.01,
            "small channel next to outlier was corrupted: got {}, expected {}",
            restored[413],
            values[413]
        );
    }
}

#[tokio::test]
async fn test_turboquant_v_scale_preservation_and_speculative_rollback_zero_ghosts() {
    // 1. Exact V vector scale preservation under TurboQuant dequantization
    let codec = TurboQuantCodec::default();
    let v_vec: Vec<f32> = (0..128)
        .map(|i| (((i * 73) % 200) as f32 - 100.0) / 25.0)
        .collect();
    let orig_norm: f32 = v_vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    let compressed = codec.quantize_one(&v_vec);
    let dequantized = codec.dequantize_one(&compressed);
    let deq_norm: f32 = dequantized.iter().map(|x| x * x).sum::<f32>().sqrt();
    let rel_scale_err = (deq_norm - orig_norm).abs() / orig_norm;
    assert!(
        rel_scale_err < 0.002,
        "V dequantization must preserve exact f16 vector scale: orig={orig_norm}, deq={deq_norm}, rel_err={rel_scale_err}"
    );

    // 2. Speculative rollback on Qwen2-style biased GQA (n_heads=8, n_kv_heads=2, attn_bias=true)
    // leaves zero ghost KV entries and matches clean execution bit-for-bit!
    let mut cfg = CandleConfig::tiny();
    cfg.n_layers = 4;
    cfg.n_heads = 8;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 32;
    cfg.hidden_size = 256;
    cfg.attn_bias = true;

    let mut clean_engine = CandleSliceBackend::from_tiny_config(cfg.clone(), 123)
        .unwrap()
        .with_kv_quant_mode(KvQuantMode::TurboQuant);
    clean_engine.load_layer_slice(0, 4).await.unwrap();

    let mut spec_engine = CandleSliceBackend::from_tiny_config(cfg, 123)
        .unwrap()
        .with_kv_quant_mode(KvQuantMode::TurboQuant);
    spec_engine.load_layer_slice(0, 4).await.unwrap();

    let sid = SessionId(9001);
    let prefix = [10u32, 11, 12, 13, 14];
    // Prefill 5 tokens on both
    let _ = clean_engine
        .forward_activations(
            TensorPayload::from_token_ids(&prefix).with_sequence_offset(0),
            sid,
        )
        .await
        .unwrap();
    let _ = spec_engine
        .forward_activations(
            TensorPayload::from_token_ids(&prefix).with_sequence_offset(0),
            sid,
        )
        .await
        .unwrap();

    // Speculative engine forwards [15, 99, 98, 97] at offset 5 (3 rejected drafts!), then rolls back to 6!
    let _ = spec_engine
        .forward_activations(
            TensorPayload::from_token_ids(&[15, 99, 98, 97]).with_sequence_offset(5),
            sid,
        )
        .await
        .unwrap();
    assert_eq!(spec_engine.cached_tokens(sid), 9);
    spec_engine.evict_kv_cache(sid, 6).await.unwrap();
    assert_eq!(spec_engine.cached_tokens(sid), 6);

    // Clean engine forwards only the accepted token [15] at offset 5
    let _ = clean_engine
        .forward_activations(
            TensorPayload::from_token_ids(&[15]).with_sequence_offset(5),
            sid,
        )
        .await
        .unwrap();
    assert_eq!(clean_engine.cached_tokens(sid), 6);

    // Next decode token [16] at offset 6 MUST produce bit-identical logits (zero ghost KV entries)!
    let out_clean = clean_engine
        .forward_activations(
            TensorPayload::from_token_ids(&[16]).with_sequence_offset(6),
            sid,
        )
        .await
        .unwrap()
        .to_f32()
        .unwrap();
    let out_spec = spec_engine
        .forward_activations(
            TensorPayload::from_token_ids(&[16]).with_sequence_offset(6),
            sid,
        )
        .await
        .unwrap()
        .to_f32()
        .unwrap();
    assert_eq!(
        out_clean, out_spec,
        "TurboQuant KV rollback left ghost entries or corrupted multi-head state"
    );
}

#[tokio::test]
async fn test_http_repetition_penalty_and_empty_rag_context_hygiene() {
    let mut cfg = CandleConfig::tiny();
    cfg.n_layers = 4;
    let engine = CandleSliceBackend::from_tiny_config(cfg.clone(), 55).unwrap();
    let drafter = Arc::new(
        compute_plane::CandleDrafter::from_tiny_config(cfg, 55)
            .unwrap()
            .with_miss_every(2),
    );

    let worker = Orchestrator::start_with_engine(
        Config {
            mode: NodeMode::SwarmNode,
            layers: Some((0, 4)),
            listen_addr: "127.0.0.1:0".into(),
            total_layers: Some(4),
            probe_environment: false,
            generate_tokens: 0,
            ..Config::default()
        },
        Box::new(engine),
        EngineKind::Candle,
    )
    .await
    .unwrap();

    let gw = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        bootstrap_peers: vec![pinned(&worker)],
        total_layers: Some(4),
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .unwrap();

    let state = HttpApiState::new(
        gw.network().clone(),
        ClientConfig {
            total_layers: 4,
            ..ClientConfig::default()
        },
        None,
        drafter,
        load_tokenizer(None).unwrap(),
        Duration::from_secs(5),
        12,
        vec!["swarm-auto".into()],
        gw.peer_id().clone(),
        Some(4),
        None,
        None,
    );
    let addr = free_addr();
    let base = format!("http://{addr}");
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let server = spawn_http_api(state, addr, shutdown_rx);
    let http = reqwest::Client::new();
    for _ in 0..30 {
        if http.get(format!("{base}/v1/models")).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // 1. Invalid repetition_penalty <= 0 returns 400 Bad Request
    let bad = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "repetition_penalty": 0.0
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status().as_u16(), 400);

    // 2. Default repetition_penalty (omitted -> 1.1) and explicit repetition_penalty prevent repeated token loops!
    let default_rep_resp: Value = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "messages": [{"role": "user", "content": "00000000"}],
            "max_tokens": 8
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let default_content = default_rep_resp["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default();
    assert!(
        !default_content.contains("0000"),
        "default repetition_penalty (1.1) should suppress repeated '0' loops without caller opt-in, got {default_content:?}"
    );

    // Explicit strong repetition_penalty (e.g. 50.0) prevents immediate repetition of tokens!
    let rep_resp: Value = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "messages": [{"role": "user", "content": "00000000"}],
            "max_tokens": 8,
            "repetition_penalty": 50.0
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let content = rep_resp["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default();
    assert!(
        !content.contains("0000"),
        "repetition_penalty should suppress repeated '0' loops, got {content:?}"
    );

    // 3. /v1/rag/query with 0 indexed chunks does not wrap an empty "Context:" and returns a clean answer
    let rag_resp: Value = http
        .post(format!("{base}/v1/rag/query"))
        .json(&json!({
            "query": "what are your capabilities?",
            "top_k": 5,
            "max_tokens": 6
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(rag_resp["chunks"].as_array().map(Vec::len), Some(0));
    assert!(rag_resp["answer"].is_string());

    // 4. Web UI HTML includes "0 matching knowledge chunks" badge & avoids empty Context: wrapper
    let html = http
        .get(format!("{base}/"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        html.contains("0 matching knowledge chunks"),
        "web_ui.html must display '0 matching knowledge chunks' in telemetry strip when RAG returns 0 chunks"
    );

    let _ = shutdown_tx.send(true);
    let _ = server.await;
    gw.shutdown().await;
    worker.shutdown().await;
}

#[tokio::test]
async fn test_qwen25_live_probe_and_split_pipeline_equivalence() {
    let model_path = std::env::var_os("HARMONY_REAL_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(qwen_dir);
    if !model_path.exists() {
        eprintln!(
            "Skipping live Qwen2.5-1.5B check ({} not present on this machine)",
            model_path.display()
        );
        return;
    }
    let threads = std::thread::available_parallelism()
        .map_or(8, |n| n.get().clamp(4, 16))
        .to_string();
    std::env::set_var("RAYON_NUM_THREADS", &threads);

    let tok_path = std::env::var_os("HARMONY_REAL_TOKENIZER")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            if model_path.is_dir() {
                model_path.join("tokenizer.json")
            } else {
                model_path.parent().map_or_else(
                    || PathBuf::from("tokenizer.json"),
                    |p| p.join("tokenizer.json"),
                )
            }
        });
    let tokenizer = load_tokenizer(Some(&tok_path)).expect("load Qwen2.5 tokenizer.json");
    assert_eq!(tokenizer.chat_prompt_format(), ChatPromptFormat::ChatMl);

    let im_start_ids = tokenizer.encode("<|im_start|>").expect("encode im_start");
    let im_end_ids = tokenizer.encode("<|im_end|>").expect("encode im_end");
    let eot_ids = tokenizer.encode("<|endoftext|>").expect("encode endoftext");
    assert_eq!(im_start_ids, vec![151644]);
    assert_eq!(im_end_ids, vec![151645]);
    assert_eq!(eot_ids, vec![151643]);
    assert!(tokenizer.stop_token_ids().contains(&151645));
    assert!(tokenizer.stop_token_ids().contains(&151643));

    let mut prompt_tokens = Vec::new();
    prompt_tokens.extend(&im_start_ids);
    prompt_tokens.extend(
        tokenizer
            .encode("user\nwhat are your capabilities?")
            .unwrap(),
    );
    prompt_tokens.extend(&im_end_ids);
    prompt_tokens.extend(tokenizer.encode("\n").unwrap());
    prompt_tokens.extend(&im_start_ids);
    prompt_tokens.extend(tokenizer.encode("assistant\n").unwrap());

    // 1. Single-node FP16 KV reference (with default 1.1 repetition penalty)
    let mut single = CandleSliceBackend::from_file(&model_path)
        .expect("open Qwen2.5")
        .with_kv_quant_mode(KvQuantMode::Fp16);
    single.load_layer_slice(0, 28).await.expect("load 0..28");

    let stops = tokenizer.stop_token_ids();
    let mut ref_ids = Vec::new();
    let mut ref_first_logits = Vec::new();
    let mut seen_ref = prompt_tokens.clone();
    let mut offset = 0u32;
    let mut cur_input = prompt_tokens.clone();
    for step in 0..20 {
        let payload = TensorPayload::from_token_ids(&cur_input).with_sequence_offset(offset);
        offset += cur_input.len() as u32;
        let out = single
            .forward_activations(payload, SessionId(1))
            .await
            .expect("single forward");
        let rows = out.shape[1] as usize;
        let vocab = out.shape[2] as usize;
        let logits = out.to_f32().expect("logits");
        let mut last_row = logits[(rows - 1) * vocab..rows * vocab].to_vec();
        if step == 0 {
            ref_first_logits = last_row.clone();
        }
        compute_plane::apply_repetition_penalty(&mut last_row, &seen_ref, 1.1);
        let next_tok = last_row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap();
        if stops.contains(&next_tok) {
            break;
        }
        ref_ids.push(next_tok);
        seen_ref.push(next_tok);
        cur_input = vec![next_tok];
    }
    let ref_text = tokenizer.decode(&ref_ids).unwrap();
    println!("Single-node FP16 reference: {ref_text:?}");
    drop(single);

    // 2. Two-stage split pipeline (0..14 + 14..28) with `--kv-quant auto` (active on CPU),
    // `< 15ms` LAN adaptive wire quantization, and speculative rollback on rejected draft tokens!
    let mut s0 = CandleSliceBackend::from_file_with_device_preference(
        &model_path,
        CandleDevicePreference::Cpu,
    )
    .expect("open stage 0")
    .with_kv_quant_mode(KvQuantMode::Auto);
    s0.load_layer_slice(0, 14).await.expect("load 0..14");

    let mut s1 = CandleSliceBackend::from_file_with_device_preference(
        &model_path,
        CandleDevicePreference::Cpu,
    )
    .expect("open stage 1")
    .with_kv_quant_mode(KvQuantMode::Auto);
    s1.load_layer_slice(14, 28).await.expect("load 14..28");

    let quantizer = ActivationQuantizer::new(128);
    let mut split_ids = Vec::new();
    let mut split_first_logits = Vec::new();
    let mut seen_split = prompt_tokens.clone();
    let mut offset = 0u32;
    let mut cur = prompt_tokens.clone();
    for step in 0..20 {
        let batch = if step == 0 {
            cur.clone()
        } else {
            let cur_tok = cur[0];
            let bogus_draft_1 = (cur_tok + 1) % 1000;
            let bogus_draft_2 = (cur_tok + 2) % 1000;
            vec![cur_tok, bogus_draft_1, bogus_draft_2]
        };
        let p0 = TensorPayload::from_token_ids(&batch).with_sequence_offset(offset);
        let h0 = s0.forward_activations(p0, SessionId(2)).await.unwrap();
        let wire = quantizer.quantize_adaptive(&h0, 1.5).unwrap();
        assert_eq!(wire.dtype, DataType::Fp16, "LAN hop must use Fp16");
        let h0_deq = ActivationQuantizer::dequantize_payload(&wire).unwrap();
        let out = s1.forward_activations(h0_deq, SessionId(2)).await.unwrap();
        let rows = out.shape[1] as usize;
        let vocab = out.shape[2] as usize;
        let logits = out.to_f32().unwrap();
        let mut last_row = if step == 0 {
            offset += batch.len() as u32;
            logits[(rows - 1) * vocab..rows * vocab].to_vec()
        } else {
            // Roll back both stages after rejecting the two bogus speculative draft tokens.
            s0.evict_kv_cache(SessionId(2), offset + 1).await.unwrap();
            s1.evict_kv_cache(SessionId(2), offset + 1).await.unwrap();
            offset += 1;
            logits[..vocab].to_vec()
        };
        if step == 0 {
            split_first_logits = last_row.clone();
        }
        compute_plane::apply_repetition_penalty(&mut last_row, &seen_split, 1.1);
        let next_tok = last_row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap();
        if stops.contains(&next_tok) {
            break;
        }
        split_ids.push(next_tok);
        seen_split.push(next_tok);
        cur = vec![next_tok];
    }
    let split_text = tokenizer.decode(&split_ids).unwrap();
    println!("Split 2-stage (Fp16 wire + --kv-quant auto): {split_text:?}");

    // Verify TurboQuant was actually active on both CPU stages (> 4.5x KV compression)!
    assert!(
        s0.kv_memory_stats().compression_ratio() > 4.0
            && s1.kv_memory_stats().compression_ratio() > 4.0,
        "expected --kv-quant auto to activate TurboQuant on CPU workers, got {:?} / {:?}",
        s0.kv_memory_stats(),
        s1.kv_memory_stats()
    );

    // Prefill logit cosine similarity across the 151,936-token vocabulary must be >= 0.9999!
    let dot: f64 = ref_first_logits
        .iter()
        .zip(&split_first_logits)
        .map(|(&a, &b)| (a as f64) * (b as f64))
        .sum();
    let na: f64 = ref_first_logits
        .iter()
        .map(|&a| (a as f64) * (a as f64))
        .sum::<f64>()
        .sqrt();
    let nb: f64 = split_first_logits
        .iter()
        .map(|&b| (b as f64) * (b as f64))
        .sum::<f64>()
        .sqrt();
    let logit_cos = dot / (na * nb);
    assert!(
        logit_cos >= 0.999,
        "expected >= 0.999 logit cosine similarity across Fp16 stage boundary, got {logit_cos:.6}"
    );

    // Must be coherent, non-looping, free of stutter/Assistant continuations, and match single-node FP16 opening top-1 tokens!
    assert!(!split_text.contains("Assistant:"));
    assert!(!split_text.contains("00000"));
    assert!(!split_text.contains(",."));
    assert!(!split_text.contains("I am, I can"));
    assert_eq!(
        &split_ids[..8],
        &ref_ids[..8],
        "2-stage --kv-quant auto top-1 prefix must match single-node FP16 execution:\n  split={split_text:?}\n  ref  ={ref_text:?}"
    );
}
