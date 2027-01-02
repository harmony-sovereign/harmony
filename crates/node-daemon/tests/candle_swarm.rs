//! A real transformer, sliced across four QUIC nodes.
//!
//! Every stage is a [`CandleSliceBackend`] built from the same seeded tiny
//! Llama-style model (RMSNorm, RoPE, grouped-query causal attention with a KV
//! cache, SwiGLU, 32 layers, hidden 128). Node `0..8` embeds token ids, the
//! middle stages exchange hidden states, node `24..32` applies the final norm
//! and `lm_head`, and the client's drafter is the same model. Nothing is
//! mocked except the weights, which are random but deterministic.
//!
//! * FP32 pipeline output equals the whole model run locally, token for token.
//! * INT8 activations, fused verification, direct chaining and the relay path
//!   all commit the same tokens; fused verification removes one hop per round.
//! * History-primed audits: a shadow replica agrees with an honest primary
//!   deep into the sequence (it would not with an empty KV cache) and catches
//!   a primary that corrupts activations only once there is history.
//!
//! Run with `-- --nocapture` for the numbers.

use async_trait::async_trait;
use candle_core::{Device, Tensor};
use compute_plane::{CandleConfig, CandleDrafter, CandleSliceBackend};
use node_daemon::client::{synthetic_prompt, GenerationReport, GenerationTarget};
use node_daemon::orchestrator::EngineKind;
use node_daemon::{Config, NodeMode, Orchestrator};
use protocol::{InferenceEngine, SessionId, TensorPayload, VerificationResult};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

const SEED: u64 = 7;
const PROMPT_LEN: usize = 16;
const TOKENS: u32 = 40;

fn model() -> CandleConfig {
    CandleConfig::tiny()
}

fn node_config(mode: NodeMode, layers: Option<(u16, u16)>, total_layers: u16) -> Config {
    Config {
        mode,
        layers,
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        quic_timeout_ms: 3000,
        probe_environment: false,
        contribute_ram_gb: Some(1.0),
        layer_mem_mb: 16,
        total_layers: Some(total_layers),
        generate_tokens: 0,
        audit_rate: 0.0,
        // History-primed audits run shadow replicas of the `8..16` stage, so
        // this swarm intentionally overlaps manual `--layers` slices
        // (`--allow-layer-overlap`); the coordinator otherwise fails closed.
        allow_layer_overlap: true,
        ..Config::default()
    }
}

fn pinned(node: &Orchestrator) -> String {
    format!("{}@{}", node.peer_id(), node.local_addr().expect("addr"))
}

fn tiny_engine(cfg: &CandleConfig) -> Box<dyn InferenceEngine> {
    Box::new(CandleSliceBackend::from_tiny_config(cfg.clone(), SEED).expect("tiny model"))
}

fn quarter_plan(total_layers: u16, middle_replicas: usize) -> Vec<(u16, u16)> {
    assert!(total_layers >= 4, "total_layers must be >= 4");
    let q1 = (total_layers / 4).max(1);
    let q2 = (total_layers / 2).max(q1 + 1);
    let q3 = ((3 * total_layers) / 4).max(q2 + 1).min(total_layers - 1);
    let mut plan: Vec<(u16, u16)> = vec![(0, q1)];
    plan.extend(std::iter::repeat_n((q1, q2), middle_replicas));
    plan.extend([(q2, q3), (q3, total_layers)]);
    plan
}

fn resolve_real_model_paths() -> Option<(PathBuf, PathBuf)> {
    // Walks up parent directories so `cargo test -p harmony-node` finds the root `.env`
    let _ = dotenvy::dotenv();

    let fallback_dir = std::env::var("HARMONY_TEST_MODEL_DIR")
        .or_else(|_| std::env::var("MODEL_DIR"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("models/qwen_2_5_1_5"));

    let model_path = std::env::var("HARMONY_REAL_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| fallback_dir.join("model.safetensors"));

    let tokenizer_path = std::env::var("HARMONY_REAL_TOKENIZER")
        .map(PathBuf::from)
        .unwrap_or_else(|_| fallback_dir.join("tokenizer.json"));

    if !model_path.exists() || !tokenizer_path.exists() {
        eprintln!(
            "skipping real_checkpoint_end_to_end: model ({}) or tokenizer ({}) not found",
            model_path.display(),
            tokenizer_path.display()
        );
        return None;
    }

    Some((model_path, tokenizer_path))
}

/// Corrupts every other element of its output once the sequence offset is
/// positive, i.e. only when attention has history to depend on.
struct LateLiar {
    inner: CandleSliceBackend,
    lie: Arc<AtomicBool>,
}

#[async_trait]
impl InferenceEngine for LateLiar {
    async fn load_layer_slice(&mut self, start: u16, end: u16) -> protocol::Result<()> {
        self.inner.load_layer_slice(start, end).await
    }

    async fn forward_activations(
        &mut self,
        activations: TensorPayload,
        session: SessionId,
    ) -> protocol::Result<TensorPayload> {
        let offset = activations.sequence_offset;
        let honest = self.inner.forward_activations(activations, session).await?;
        if offset == 0 || !self.lie.load(Ordering::Relaxed) {
            return Ok(honest);
        }
        let mut values = honest.to_f32()?;
        for v in values.iter_mut().step_by(2) {
            *v = -*v;
        }
        Ok(TensorPayload::from_f32(honest.shape.clone(), &values)
            .with_sequence_offset(honest.sequence_offset))
    }

    async fn verify_speculative_batch(
        &self,
        draft_tokens: Vec<u32>,
        activations: TensorPayload,
    ) -> protocol::Result<VerificationResult> {
        self.inner
            .verify_speculative_batch(draft_tokens, activations)
            .await
    }

    async fn evict_kv_cache(&mut self, session: SessionId, before: u32) -> protocol::Result<()> {
        self.inner.evict_kv_cache(session, before).await
    }
}

struct CandleSwarm {
    nodes: Vec<Orchestrator>,
    /// `(node index, lie switch)` for every replica of layers 8..16.
    middle: Vec<(usize, Arc<AtomicBool>)>,
    client: Orchestrator,
}

impl CandleSwarm {
    /// Four stages (`0..8`, `8..16`, `16..24`, `24..32`), with `replicas`
    /// nodes on `8..16` (each wrapped so it can be made to lie).
    async fn spawn(quantize: bool, audit_rate: f64, replicas: usize) -> CandleSwarm {
        Self::spawn_with_cfg(model(), quantize, audit_rate, replicas).await
    }

    async fn spawn_with_cfg(
        cfg: CandleConfig,
        quantize: bool,
        audit_rate: f64,
        replicas: usize,
    ) -> CandleSwarm {
        let mut nodes: Vec<Orchestrator> = Vec::new();
        let mut middle = Vec::new();
        let total_layers = cfg.n_layers;
        let middle_start = total_layers / 4;
        let plan = quarter_plan(total_layers, replicas);
        for (start, end) in plan {
            let mut node_cfg = node_config(NodeMode::SwarmNode, Some((start, end)), total_layers);
            node_cfg.enable_quantization = quantize;
            if let Some(seed) = nodes.first() {
                node_cfg.bootstrap_peers = vec![pinned(seed)];
            }
            let lie = Arc::new(AtomicBool::new(false));
            let engine: Box<dyn InferenceEngine> = if start == middle_start {
                Box::new(LateLiar {
                    inner: CandleSliceBackend::from_tiny_config(cfg.clone(), SEED).expect("model"),
                    lie: lie.clone(),
                })
            } else {
                tiny_engine(&cfg)
            };
            let node = Orchestrator::start_with_engine(node_cfg, engine, EngineKind::Candle)
                .await
                .expect("stage starts");
            if start == middle_start {
                middle.push((nodes.len(), lie));
            }
            nodes.push(node);
        }
        let mut client_cfg = node_config(NodeMode::Client, None, total_layers);
        client_cfg.enable_quantization = quantize;
        client_cfg.audit_rate = audit_rate;
        client_cfg.bootstrap_peers = vec![pinned(&nodes[0])];
        let client = Orchestrator::start(client_cfg).await.expect("client");

        let net = client.network().clone();
        let want = replicas;
        for _ in 0..200 {
            let ready = net.route_with_backups(total_layers).is_ok_and(|stages| {
                stages.iter().any(|s| {
                    s.primary.layer_range.start == middle_start && s.backups.len() + 1 >= want
                })
            });
            if ready {
                return CandleSwarm {
                    nodes,
                    middle,
                    client,
                };
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        panic!("client never saw every stage");
    }

    async fn generate(
        &self,
        adjust: impl FnOnce(&mut node_daemon::client::ClientConfig),
        drafter: &CandleDrafter,
        session: u64,
    ) -> GenerationReport {
        let client = self.client.client_with(|c| {
            c.repetition_penalty = 1.0;
            c.stop_tokens.clear();
            c.draft_k = 5;
            c.adaptive_draft = true;
            adjust(c);
        });
        let GenerationTarget::Pipeline(route) = client
            .wait_for_target(Duration::from_secs(5))
            .await
            .expect("target")
        else {
            panic!("expected a tensor pipeline");
        };
        assert!(route[0].token_input, "stage 0 embeds token ids itself");
        assert!(route[1..].iter().all(|s| !s.token_input));
        client
            .generate_pipeline(
                &route,
                SessionId(session),
                &synthetic_prompt(PROMPT_LEN),
                TOKENS,
                drafter,
            )
            .await
            .expect("generation")
    }

    async fn shutdown(self) {
        self.client.shutdown().await;
        for node in self.nodes {
            node.shutdown().await;
        }
    }
}

fn drafter(miss_every: u32) -> CandleDrafter {
    drafter_for(&model(), miss_every)
}

fn drafter_for(cfg: &CandleConfig, miss_every: u32) -> CandleDrafter {
    CandleDrafter::from_tiny_config(cfg.clone(), SEED)
        .expect("drafter")
        .with_miss_every(miss_every)
}

/// Greedy decoding on one node holding the whole model, no network, no quantization.
async fn reference_tokens(prompt: &[u32], n: usize) -> Vec<u32> {
    reference_tokens_for_cfg(&model(), prompt, n).await
}

async fn reference_tokens_for_cfg(cfg: &CandleConfig, prompt: &[u32], n: usize) -> Vec<u32> {
    let mut full = CandleSliceBackend::from_tiny_config(cfg.clone(), SEED).expect("model");
    full.load_layer_slice(0, cfg.n_layers).await.expect("load");
    let session = SessionId(1);
    let mut context = prompt.to_vec();
    let mut fed = 0usize;
    let mut out = Vec::new();
    while out.len() < n {
        let payload =
            TensorPayload::from_token_ids(&context[fed..]).with_sequence_offset(fed as u32);
        let logits = full
            .forward_activations(payload, session)
            .await
            .expect("forward");
        fed = context.len();
        let values = logits.to_f32().expect("logits");
        let row = &values[values.len() - cfg.vocab_size..];
        let next = row
            .iter()
            .enumerate()
            .fold(
                (0usize, f32::MIN),
                |best, (i, &v)| if v > best.1 { (i, v) } else { best },
            )
            .0 as u32;
        out.push(next);
        context.push(next);
    }
    out
}

fn qwen2_biased_cfg() -> CandleConfig {
    CandleConfig::from_hf_json(
        r#"{
            "model_type": "qwen2",
            "vocab_size": 260,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "max_position_embeddings": 2048,
            "attention_bias": true
        }"#,
    )
    .expect("qwen2 config")
}

fn llama3_scaled_cfg() -> CandleConfig {
    CandleConfig::from_hf_json(
        r#"{
            "model_type": "llama",
            "vocab_size": 260,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "max_position_embeddings": 2048,
            "rope_scaling": {
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 2048
            }
        }"#,
    )
    .expect("llama3 config")
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn tiny_values(name: &str, len: usize, std: f32, mean: f32, seed: u64) -> Vec<f32> {
    let mut state = seed ^ protocol::fnv1a64(name.as_bytes());
    (0..len)
        .map(|_| {
            let unit = (splitmix64(&mut state) >> 40) as f32 / (1u64 << 24) as f32;
            mean + (unit * 2.0 - 1.0) * 3f32.sqrt() * std
        })
        .collect()
}

fn fan(n: usize, gain: f32) -> f32 {
    gain / (n as f32).sqrt()
}

fn qwen2_tied_model_file(cfg: &CandleConfig, seed: u64) -> (PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "harmony-qwen2-tied-{}-{}",
        std::process::id(),
        seed
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create test model dir");

    let h = cfg.hidden_size;
    let q = cfg.n_heads * cfg.head_dim;
    let kv = cfg.n_kv_heads * cfg.head_dim;
    let i = cfg.intermediate_size;
    let device = Device::Cpu;
    let mut tensors: HashMap<String, Tensor> = HashMap::new();

    let add = |map: &mut HashMap<String, Tensor>,
               name: String,
               shape: Vec<usize>,
               std: f32,
               mean: f32| {
        let len = shape.iter().product();
        let values = tiny_values(&name, len, std, mean, seed);
        map.insert(
            name,
            Tensor::from_vec(values, shape, &device).expect("tensor from vec"),
        );
    };

    add(
        &mut tensors,
        "model.embed_tokens.weight".to_string(),
        vec![cfg.vocab_size, h],
        1.0,
        0.0,
    );
    add(
        &mut tensors,
        "model.norm.weight".to_string(),
        vec![h],
        0.05,
        1.0,
    );

    for layer in 0..cfg.n_layers as usize {
        add(
            &mut tensors,
            format!("model.layers.{layer}.input_layernorm.weight"),
            vec![h],
            0.05,
            1.0,
        );
        add(
            &mut tensors,
            format!("model.layers.{layer}.self_attn.q_proj.weight"),
            vec![q, h],
            fan(h, 1.0),
            0.0,
        );
        add(
            &mut tensors,
            format!("model.layers.{layer}.self_attn.k_proj.weight"),
            vec![kv, h],
            fan(h, 1.0),
            0.0,
        );
        add(
            &mut tensors,
            format!("model.layers.{layer}.self_attn.v_proj.weight"),
            vec![kv, h],
            fan(h, 1.0),
            0.0,
        );
        add(
            &mut tensors,
            format!("model.layers.{layer}.self_attn.q_proj.bias"),
            vec![q],
            0.1,
            0.0,
        );
        add(
            &mut tensors,
            format!("model.layers.{layer}.self_attn.k_proj.bias"),
            vec![kv],
            0.1,
            0.0,
        );
        add(
            &mut tensors,
            format!("model.layers.{layer}.self_attn.v_proj.bias"),
            vec![kv],
            0.1,
            0.0,
        );
        add(
            &mut tensors,
            format!("model.layers.{layer}.self_attn.o_proj.weight"),
            vec![h, q],
            fan(q, 0.5),
            0.0,
        );
        add(
            &mut tensors,
            format!("model.layers.{layer}.post_attention_layernorm.weight"),
            vec![h],
            0.05,
            1.0,
        );
        add(
            &mut tensors,
            format!("model.layers.{layer}.mlp.gate_proj.weight"),
            vec![i, h],
            fan(h, 1.0),
            0.0,
        );
        add(
            &mut tensors,
            format!("model.layers.{layer}.mlp.up_proj.weight"),
            vec![i, h],
            fan(h, 1.0),
            0.0,
        );
        add(
            &mut tensors,
            format!("model.layers.{layer}.mlp.down_proj.weight"),
            vec![h, i],
            fan(i, 0.5),
            0.0,
        );
    }

    // Intentionally omit lm_head.weight to force tied-embedding fallback.
    let weights_path = dir.join("model.safetensors");
    candle_core::safetensors::save(&tensors, &weights_path).expect("save safetensors");
    std::fs::write(
        dir.join("config.json"),
        format!(
            "{{\"model_type\":\"qwen2\",\"vocab_size\":{},\"hidden_size\":{},\"intermediate_size\":{},\"num_hidden_layers\":{},\"num_attention_heads\":{},\"num_key_value_heads\":{},\"head_dim\":{},\"rms_norm_eps\":{},\"rope_theta\":{},\"max_position_embeddings\":{},\"attention_bias\":true,\"tie_word_embeddings\":true}}",
            cfg.vocab_size,
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.n_layers,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.rms_eps,
            cfg.rope_theta,
            cfg.max_positions
        ),
    )
    .expect("write config.json");
    (dir, weights_path)
}

async fn reference_tokens_from_file(model_path: &Path, prompt: &[u32], n: usize) -> Vec<u32> {
    let mut full = CandleSliceBackend::from_file(model_path).expect("model file");
    let cfg = full.config().clone();
    full.load_layer_slice(0, cfg.n_layers).await.expect("load");
    let session = SessionId(2);
    let mut context = prompt.to_vec();
    let mut fed = 0usize;
    let mut out = Vec::new();
    while out.len() < n {
        let payload =
            TensorPayload::from_token_ids(&context[fed..]).with_sequence_offset(fed as u32);
        let logits = full
            .forward_activations(payload, session)
            .await
            .expect("forward");
        fed = context.len();
        let values = logits.to_f32().expect("logits");
        let row = &values[values.len() - cfg.vocab_size..];
        let next = row
            .iter()
            .enumerate()
            .fold(
                (0usize, f32::MIN),
                |best, (ix, &v)| if v > best.1 { (ix, v) } else { best },
            )
            .0 as u32;
        out.push(next);
        context.push(next);
    }
    out
}

async fn pipeline_tokens_from_file(model_path: &Path, prompt: &[u32], max_tokens: u32) -> Vec<u32> {
    let probe = CandleSliceBackend::from_file(model_path).expect("model file");
    let total_layers = probe.config().n_layers;
    drop(probe);

    let mut nodes = Vec::new();
    for (start, end) in quarter_plan(total_layers, 1) {
        let mut cfg = node_config(NodeMode::SwarmNode, Some((start, end)), total_layers);
        if let Some(seed) = nodes.first() {
            cfg.bootstrap_peers = vec![pinned(seed)];
        }
        let engine: Box<dyn InferenceEngine> =
            Box::new(CandleSliceBackend::from_file(model_path).expect("candle backend from file"));
        let node = Orchestrator::start_with_engine(cfg, engine, EngineKind::Candle)
            .await
            .expect("start node");
        nodes.push(node);
    }

    let mut client_cfg = node_config(NodeMode::Client, None, total_layers);
    client_cfg.bootstrap_peers = vec![pinned(&nodes[0])];
    let client = Orchestrator::start(client_cfg).await.expect("start client");
    let drafter = CandleDrafter::from_file(model_path)
        .expect("drafter from file")
        .with_miss_every(0);
    let cli = client.client_with(|c| {
        c.repetition_penalty = 1.0;
        c.stop_tokens.clear();
    });
    let GenerationTarget::Pipeline(route) = cli
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("target")
    else {
        panic!("expected pipeline");
    };
    let report = cli
        .generate_pipeline(&route, SessionId(3), prompt, max_tokens, &drafter)
        .await
        .expect("generate");

    client.shutdown().await;
    for node in nodes {
        node.shutdown().await;
    }
    report.tokens
}

#[tokio::test]
async fn fp32_pipeline_matches_the_whole_model_token_for_token() {
    let want = reference_tokens(&synthetic_prompt(PROMPT_LEN), TOKENS as usize).await;
    let swarm = CandleSwarm::spawn(false, 0.0, 1).await;

    for (session, (name, chain)) in [("hub relay", false), ("direct chaining", true)]
        .into_iter()
        .enumerate()
    {
        let report = swarm
            .generate(
                |c| c.direct_chaining = chain,
                &drafter(4),
                31 + session as u64,
            )
            .await;
        assert_eq!(report.tokens, want, "{name} must equal the local model");
        assert!(
            report.kv_rollbacks > 0,
            "{name}: real KV rollback exercised"
        );
        assert_eq!(report.fused_rounds, report.rounds);
        println!("\n[{name}] {}", report.summary());
        assert!(report.failovers.is_empty(), "{:?}", report.failovers);
    }
    swarm.shutdown().await;
}

#[tokio::test]
async fn int8_hidden_states_fused_and_unfused_commit_the_same_tokens() {
    let swarm = CandleSwarm::spawn(true, 0.0, 1).await;
    let reference = swarm
        .generate(
            |c| {
                c.fused_verify = false;
                c.wire_dtype = protocol::WireDType::Int8PerToken;
                c.wire_dtype_explicit = true;
            },
            &drafter(0),
            41,
        )
        .await;
    assert_eq!(reference.fused_rounds, 0);

    let started = std::time::Instant::now();
    let fused = swarm
        .generate(
            |c| {
                c.direct_chaining = true;
                c.wire_dtype = protocol::WireDType::Int8PerToken;
                c.wire_dtype_explicit = true;
            },
            &drafter(0),
            42,
        )
        .await;
    let wall = started.elapsed();
    assert_eq!(fused.tokens, reference.tokens);
    assert_eq!(fused.tokens.len(), TOKENS as usize);
    assert_eq!(fused.fused_rounds, fused.rounds);

    // Relay path: the client sees every hidden-state hop, which travel as INT8.
    let relay = swarm
        .generate(
            |c| {
                c.direct_chaining = false;
                c.wire_dtype = protocol::WireDType::Int8PerToken;
                c.wire_dtype_explicit = true;
            },
            &drafter(0),
            43,
        )
        .await;
    assert_eq!(relay.tokens, reference.tokens);
    assert!(relay.activation_reduction() > 0.60, "{}", relay.summary());
    println!(
        "relay + fused: {:.1}% of FP32 activation bytes saved",
        relay.activation_reduction() * 100.0
    );

    // With K = 5 drafts from the same model nearly everything is accepted.
    assert!(fused.acceptance_rate() > 0.8, "{}", fused.summary());
    println!(
        "\n=== real transformer, 4 QUIC stages, INT8, chained + fused: {} tokens in {:.0?} ===\n{}",
        fused.tokens.len(),
        wall,
        fused.summary()
    );
    assert!(wall < Duration::from_secs(2), "{wall:?}");
    swarm.shutdown().await;
}

#[tokio::test]
async fn history_primed_audits_find_a_late_liar_without_false_positives() {
    // Two replicas of layers 8..16, so one can audit the other.
    let honest = CandleSwarm::spawn(true, 1.0, 2).await;
    let report = honest.generate(|_| {}, &drafter(4), 51).await;
    assert!(report.audit_faults.is_empty(), "{}", report.summary());
    assert_eq!(report.audits, report.rounds, "every round was audited");
    assert!(report.rounds >= 5, "audits ran well past offset 0");
    assert!(report.failovers.is_empty());
    println!(
        "\n=== audits, honest replicas: {} audited rounds at offsets 15..{}, 0 faults ===",
        report.audits,
        PROMPT_LEN + report.tokens.len()
    );
    honest.shutdown().await;

    let swarm = CandleSwarm::spawn(true, 1.0, 2).await;
    let probe = swarm.client.client();
    let GenerationTarget::Pipeline(route) = probe
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("target")
    else {
        panic!("expected a tensor pipeline");
    };
    let liar = route[1].peer_id.clone();
    let (_, switch) = swarm
        .middle
        .iter()
        .find(|(i, _)| *swarm.nodes[*i].peer_id() == liar)
        .expect("the routed middle stage is one of ours");
    switch.store(true, Ordering::Relaxed);

    let report = swarm.generate(|_| {}, &drafter(0), 52).await;
    assert_eq!(report.audit_faults.len(), 1, "{}", report.summary());
    assert_eq!(report.audit_faults[0].peer, liar);
    assert!(swarm.client.network().registry().is_quarantined(&liar));
    assert_eq!(
        report.failovers.len(),
        1,
        "rerouted onto the honest replica"
    );
    assert_eq!(report.tokens.len(), TOKENS as usize);
    println!(
        "\n=== audits, lying primary {} (lies only when offset > 0) ===\nfault: {}\n{}",
        &liar[..8],
        report.audit_faults[0].reason,
        report.summary()
    );
    swarm.shutdown().await;
}

#[tokio::test]
async fn qwen2_bias_and_tied_lm_head_pipeline_matches_single_node() {
    let cfg = qwen2_biased_cfg();
    let (dir, model_path) = qwen2_tied_model_file(&cfg, 23);
    let mut probe = CandleSliceBackend::from_file(&model_path).expect("model file");
    assert!(
        probe.config().attn_bias,
        "qwen2 attention bias must be enabled"
    );
    probe
        .load_layer_slice(0, cfg.n_layers)
        .await
        .expect("probe load");
    let loaded = probe.loaded_tensors();
    assert!(
        loaded.contains(&"model.embed_tokens.weight".to_string()),
        "embedding matrix must be present for tied lm_head"
    );
    assert!(
        !loaded.contains(&"lm_head.weight".to_string()),
        "lm_head tensor must be absent to exercise tied fallback"
    );

    let prompt = synthetic_prompt(PROMPT_LEN);
    let want = reference_tokens_from_file(&model_path, &prompt, TOKENS as usize).await;
    let got = pipeline_tokens_from_file(&model_path, &prompt, TOKENS).await;
    assert_eq!(got, want, "file-backed tied lm_head parity must hold");
    drop(probe);
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn llama3_rope_scaling_pipeline_matches_the_whole_model() {
    let cfg = llama3_scaled_cfg();
    let prompt = synthetic_prompt(PROMPT_LEN);
    let want = reference_tokens_for_cfg(&cfg, &prompt, TOKENS as usize).await;
    let swarm = CandleSwarm::spawn_with_cfg(cfg.clone(), false, 0.0, 1).await;
    let report = swarm
        .generate(|c| c.direct_chaining = true, &drafter_for(&cfg, 4), 63)
        .await;
    assert_eq!(report.tokens, want);
    assert!(report.failovers.is_empty(), "{:?}", report.failovers);
    swarm.shutdown().await;
}

#[tokio::test]
async fn real_checkpoint_end_to_end() {
    let Some((model_path, tokenizer_path)) = resolve_real_model_paths() else {
        return;
    };

    let probe = CandleSliceBackend::from_file(&model_path).expect("model readable");
    let total_layers = probe.config().n_layers;
    let drafter = CandleDrafter::from_file(&model_path)
        .expect("drafter")
        .with_miss_every(0);
    drop(probe);

    let mut nodes = Vec::new();
    for (start, end) in quarter_plan(total_layers, 1) {
        let mut cfg = node_config(NodeMode::SwarmNode, Some((start, end)), total_layers);
        cfg.quic_timeout_ms = 30_000;
        cfg.quic_idle_timeout_ms = 15_000;
        cfg.bootstrap_peers = nodes.first().map_or_else(Vec::new, |n| vec![pinned(n)]);
        cfg.candle_model = Some(model_path.clone());
        cfg.tokenizer_path = Some(tokenizer_path.clone());
        cfg.generate_tokens = 0;
        nodes.push(Orchestrator::start(cfg).await.expect("start node"));
    }

    let mut client_cfg = node_config(NodeMode::Client, None, total_layers);
    client_cfg.quic_timeout_ms = 30_000;
    client_cfg.quic_idle_timeout_ms = 15_000;
    client_cfg.bootstrap_peers = vec![pinned(&nodes[0])];
    client_cfg.tokenizer_path = Some(tokenizer_path);
    let client = Orchestrator::start(client_cfg).await.expect("start client");

    let cli = client.client();
    let GenerationTarget::Pipeline(route) = cli
        .wait_for_target(Duration::from_secs(30))
        .await
        .expect("target")
    else {
        panic!("expected a tensor pipeline");
    };
    let report = cli
        .generate_pipeline(
            &route,
            SessionId(99),
            &synthetic_prompt(PROMPT_LEN),
            16,
            &drafter,
        )
        .await
        .expect("generation");
    assert_eq!(report.tokens.len(), 16);

    client.shutdown().await;
    for node in nodes {
        node.shutdown().await;
    }
}
