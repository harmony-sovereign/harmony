//! End-to-end integration tests for Phase 5 elastic horizontal scaling:
//! queue-aware EWMA replica fan-out and live slice splitting with BLAKE3 P2P
//! shard swarming + TurboQuant KV snapshot migration.

use async_trait::async_trait;
use candle_core::{Device, Tensor};
use compute_plane::{CandleConfig, CandleDrafter, CandleSliceBackend, MockBackend};
use node_daemon::cli::CliArgs;
use node_daemon::client::synthetic_prompt;
use node_daemon::orchestrator::EngineKind;
use node_daemon::{Config, NodeMode, Orchestrator};
use protocol::{
    DraftCandidateBatch, DraftGenerator, InferenceEngine, KvQuantMode, LayerRange, SessionId,
    TensorPayload, VerificationResult,
};
use serde_json::json;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, Notify};

fn pinned(node: &Orchestrator) -> String {
    format!("{}@{}", node.peer_id(), node.local_addr().expect("addr"))
}

struct DelayedMockEngine {
    inner: MockBackend,
    delay: Duration,
}

#[async_trait]
impl InferenceEngine for DelayedMockEngine {
    async fn load_layer_slice(&mut self, start: u16, end: u16) -> protocol::Result<()> {
        self.inner.load_layer_slice(start, end).await
    }

    async fn forward_activations(
        &mut self,
        activations: TensorPayload,
        sequence_id: SessionId,
    ) -> protocol::Result<TensorPayload> {
        tokio::time::sleep(self.delay).await;
        self.inner
            .forward_activations(activations, sequence_id)
            .await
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

    async fn evict_kv_cache(
        &mut self,
        session_id: SessionId,
        before_offset: u32,
    ) -> protocol::Result<()> {
        self.inner.evict_kv_cache(session_id, before_offset).await
    }
}

#[tokio::test]
async fn test_concurrent_gateway_requests_fan_out_across_equal_slice_replicas() {
    let stage0_a = Orchestrator::start_with_engine(
        Config {
            mode: NodeMode::SwarmNode,
            layers: Some((0, 16)),
            listen_addr: "127.0.0.1:0".into(),
            total_layers: Some(32),
            layer_mem_mb: 16,
            // Explicit slice-sized pledge: several simulated nodes share this host's
            // RAM-pledge ledger, and a default (half-of-what-is-left) request would
            // starve the concurrent test's nodes.
            contribute_ram_gb: Some(0.25),
            ping_interval_ms: 100,
            probe_environment: false,
            generate_tokens: 0,
            // Both Stage-0 peers intentionally serve `0..16` so concurrent
            // requests fan out across equal-slice replicas; overlapping manual
            // `--layers` requires the explicit `--allow-layer-overlap` opt-in.
            allow_layer_overlap: true,
            ..Config::default()
        },
        Box::new(DelayedMockEngine {
            inner: MockBackend::new().with_reference_target(),
            delay: Duration::from_millis(50),
        }),
        EngineKind::Mock,
    )
    .await
    .expect("stage0_a");

    let stage0_b = Orchestrator::start_with_engine(
        Config {
            mode: NodeMode::SwarmNode,
            layers: Some((0, 16)),
            listen_addr: "127.0.0.1:0".into(),
            bootstrap_peers: vec![pinned(&stage0_a)],
            total_layers: Some(32),
            layer_mem_mb: 16,
            // Explicit slice-sized pledge: several simulated nodes share this host's
            // RAM-pledge ledger, and a default (half-of-what-is-left) request would
            // starve the concurrent test's nodes.
            contribute_ram_gb: Some(0.25),
            ping_interval_ms: 100,
            probe_environment: false,
            generate_tokens: 0,
            // Intentional replica of Stage-0 (`0..16`); see `stage0_a`.
            allow_layer_overlap: true,
            ..Config::default()
        },
        Box::new(DelayedMockEngine {
            inner: MockBackend::new().with_reference_target(),
            delay: Duration::from_millis(50),
        }),
        EngineKind::Mock,
    )
    .await
    .expect("stage0_b");

    let stage1 = Orchestrator::start_with_engine(
        Config {
            mode: NodeMode::SwarmNode,
            layers: Some((16, 32)),
            listen_addr: "127.0.0.1:0".into(),
            bootstrap_peers: vec![pinned(&stage0_a)],
            total_layers: Some(32),
            layer_mem_mb: 16,
            // Explicit slice-sized pledge: several simulated nodes share this host's
            // RAM-pledge ledger, and a default (half-of-what-is-left) request would
            // starve the concurrent test's nodes.
            contribute_ram_gb: Some(0.25),
            ping_interval_ms: 100,
            probe_environment: false,
            generate_tokens: 0,
            // The swarm plan carries the intentional `0..16` replica overlap,
            // so manual workers must opt in to it as well.
            allow_layer_overlap: true,
            ..Config::default()
        },
        Box::new(MockBackend::new().with_reference_target()),
        EngineKind::Mock,
    )
    .await
    .expect("stage1");

    let gw_port_listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind port");
    let gw_http_addr = gw_port_listener.local_addr().expect("local addr");
    drop(gw_port_listener);

    let gateway = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        bootstrap_peers: vec![pinned(&stage0_a)],
        total_layers: Some(32),
        ping_interval_ms: 100,
        serve_http: true,
        http_listen_addr: gw_http_addr.to_string(),
        max_concurrent_generations: 4,
        probe_environment: false,
        generate_tokens: 4,
        // The gateway must accept both `0..16` replicas into its registry.
        allow_layer_overlap: true,
        ..Config::default()
    })
    .await
    .expect("gateway");

    for _ in 0..100 {
        let healthy = gateway.network().registry().healthy_infos();
        let s0_count = healthy
            .iter()
            .filter(|i| i.capability.layer_range == LayerRange { start: 0, end: 16 })
            .count();
        let s1_count = healthy
            .iter()
            .filter(|i| i.capability.layer_range == LayerRange { start: 16, end: 32 })
            .count();
        if s0_count >= 2 && s1_count >= 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let client = reqwest::Client::new();
    let url = format!("http://{gw_http_addr}/v1/chat/completions");
    let mut set = tokio::task::JoinSet::new();
    for idx in 0..4 {
        let c = client.clone();
        let u = url.clone();
        set.spawn(async move {
            let resp = c
                .post(&u)
                .json(&json!({
                    "model": "swarm-auto",
                    "messages": [{"role": "user", "content": format!("concurrent fanout prompt #{idx}")}],
                    "max_tokens": 4,
                    "stream": false
                }))
                .send()
                .await
                .expect("http response");
            assert_eq!(resp.status(), reqwest::StatusCode::OK);
        });
    }
    while let Some(res) = set.join_next().await {
        res.expect("request task");
    }

    let a_forwards = stage0_a.handler_stats().forwards.load(Ordering::Relaxed);
    let b_forwards = stage0_b.handler_stats().forwards.load(Ordering::Relaxed);
    assert!(
        a_forwards > 0 && b_forwards > 0,
        "expected concurrent requests to fan out to both Stage-0 replicas, got stage0_a={a_forwards}, stage0_b={b_forwards}"
    );

    gateway.shutdown().await;
    stage1.shutdown().await;
    stage0_b.shutdown().await;
    stage0_a.shutdown().await;
}

fn build_sharded_tiny_model(dir_full: &Path, dir_meta_only: &Path, cfg: &CandleConfig, seed: u64) {
    let _ = std::fs::remove_dir_all(dir_full);
    let _ = std::fs::remove_dir_all(dir_meta_only);
    std::fs::create_dir_all(dir_full).expect("create dir_full");
    std::fs::create_dir_all(dir_meta_only).expect("create dir_meta_only");

    let cfg_json = serde_json::to_string_pretty(&json!({
        "model_type": "llama",
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.n_layers,
        "num_attention_heads": cfg.n_heads,
        "num_key_value_heads": cfg.n_kv_heads,
        "rms_norm_eps": cfg.rms_eps,
        "rope_theta": cfg.rope_theta,
        "max_position_embeddings": cfg.max_positions,
    }))
    .expect("config json");
    std::fs::write(dir_full.join("config.json"), &cfg_json).expect("write config_full");
    std::fs::write(dir_meta_only.join("config.json"), &cfg_json).expect("write config_meta");

    let mut shard1: HashMap<String, Tensor> = HashMap::new();
    let mut shard2: HashMap<String, Tensor> = HashMap::new();
    let mut weight_map: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();

    let s1_name = "model-00001-of-00002.safetensors";
    let s2_name = "model-00002-of-00002.safetensors";

    let mk = |name: &str, shape: &[usize]| -> Tensor {
        let len: usize = shape.iter().product();
        let mut s = seed ^ protocol::fnv1a64(name.as_bytes());
        let data: Vec<f32> = (0..len)
            .map(|_| {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                let u = ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32;
                if name.ends_with("layernorm.weight") || name == "model.norm.weight" {
                    1.0 + (u * 2.0 - 1.0) * 0.05
                } else {
                    (u * 2.0 - 1.0) * 0.05
                }
            })
            .collect();
        Tensor::from_vec(data, shape, &Device::Cpu).expect("tensor")
    };

    let (h, q, kv, i, v) = (
        cfg.hidden_size,
        cfg.n_heads * cfg.head_dim,
        cfg.n_kv_heads * cfg.head_dim,
        cfg.intermediate_size,
        cfg.vocab_size,
    );
    shard1.insert(
        "model.embed_tokens.weight".to_string(),
        mk("model.embed_tokens.weight", &[v, h]),
    );
    weight_map.insert("model.embed_tokens.weight".into(), json!(s1_name));

    for l in 0..cfg.n_layers as usize {
        let target = if l < (cfg.n_layers as usize / 2) {
            (&mut shard1, s1_name)
        } else {
            (&mut shard2, s2_name)
        };
        let parts: [(&str, Vec<usize>); 9] = [
            ("input_layernorm.weight", vec![h]),
            ("self_attn.q_proj.weight", vec![q, h]),
            ("self_attn.k_proj.weight", vec![kv, h]),
            ("self_attn.v_proj.weight", vec![kv, h]),
            ("self_attn.o_proj.weight", vec![h, q]),
            ("post_attention_layernorm.weight", vec![h]),
            ("mlp.gate_proj.weight", vec![i, h]),
            ("mlp.up_proj.weight", vec![i, h]),
            ("mlp.down_proj.weight", vec![h, i]),
        ];
        for (suffix, shape) in parts {
            let name = format!("model.layers.{l}.{suffix}");
            target.0.insert(name.clone(), mk(&name, &shape));
            weight_map.insert(name, json!(target.1));
        }
    }
    shard2.insert("model.norm.weight".into(), mk("model.norm.weight", &[h]));
    weight_map.insert("model.norm.weight".into(), json!(s2_name));
    shard2.insert("lm_head.weight".into(), mk("lm_head.weight", &[v, h]));
    weight_map.insert("lm_head.weight".into(), json!(s2_name));

    candle_core::safetensors::save(&shard1, dir_full.join(s1_name)).expect("save shard1");
    candle_core::safetensors::save(&shard2, dir_full.join(s2_name)).expect("save shard2");

    let index_json = serde_json::to_string_pretty(&json!({ "weight_map": weight_map })).unwrap();
    std::fs::write(dir_full.join("model.safetensors.index.json"), &index_json)
        .expect("write index_full");
    std::fs::write(
        dir_meta_only.join("model.safetensors.index.json"),
        &index_json,
    )
    .expect("write index_meta");
}

struct PausedMidGenDrafter {
    inner: CandleDrafter,
    calls: AtomicUsize,
    round1_ready: mpsc::Sender<()>,
    resume_notify: Arc<Notify>,
}

#[async_trait]
impl DraftGenerator for PausedMidGenDrafter {
    async fn draft(&self, context: &[u32], k: u32) -> protocol::Result<Vec<u32>> {
        self.inner.draft(context, k).await
    }

    async fn draft_with_probs(
        &self,
        context: &[u32],
        k: u32,
    ) -> protocol::Result<DraftCandidateBatch> {
        let call_num = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        if call_num == 2 {
            let _ = self.round1_ready.send(()).await;
            self.resume_notify.notified().await;
        }
        self.inner.draft_with_probs(context, k).await
    }
}

#[tokio::test]
async fn test_live_slice_splitting_transfers_p2p_shards_and_migrates_turboquant_kv_without_dropping_inflight_session(
) {
    let mut cfg = CandleConfig::tiny();
    cfg.n_layers = 8;

    static NEXT_DIR: AtomicU64 = AtomicU64::new(0);
    let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
    let dir1 = std::env::temp_dir().join(format!("harmony-split-w1-{}-{id}", std::process::id()));
    let dir2 = std::env::temp_dir().join(format!("harmony-split-w2-{}-{id}", std::process::id()));
    build_sharded_tiny_model(&dir1, &dir2, &cfg, 7);

    let worker1 = Orchestrator::start(Config {
        mode: NodeMode::SwarmNode,
        candle_model: Some(dir1.clone()),
        layers: Some((0, 8)),
        kv_quant: KvQuantMode::TurboQuant,
        p2p_weights: true,
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        contribute_ram_gb: Some(0.25),
        layer_mem_mb: 16,
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("worker1 starts");

    let client_node = Orchestrator::start(Config {
        mode: NodeMode::Client,
        listen_addr: "127.0.0.1:0".into(),
        bootstrap_peers: vec![pinned(&worker1)],
        total_layers: Some(8),
        ping_interval_ms: 100,
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("client starts");

    let client = client_node.client_with(|c| {
        c.draft_k = 2;
        c.adaptive_draft = false;
        c.specu_progressive = false;
    });
    let target = client
        .wait_for_target(Duration::from_secs(5))
        .await
        .expect("initial single-worker route");

    let mut ref_backend = CandleSliceBackend::from_file(&dir1).expect("open reference candle");
    ref_backend.load_layer_slice(0, 8).await.expect("load ref");
    let ref_drafter = ref_backend.full_model_drafter().expect("ref drafter");

    let prompt = synthetic_prompt(6);
    let (tx, mut rx) = mpsc::channel::<()>(1);
    let resume = Arc::new(Notify::new());
    let paused_drafter = PausedMidGenDrafter {
        inner: ref_drafter,
        calls: AtomicUsize::new(0),
        round1_ready: tx,
        resume_notify: resume.clone(),
    };

    let gen_prompt = prompt.clone();
    let gen_handle = tokio::spawn(async move {
        client
            .generate(&target, SessionId(99), &gen_prompt, 12, &paused_drafter)
            .await
    });

    tokio::time::timeout(Duration::from_secs(10), rx.recv())
        .await
        .expect("round 1 timeout")
        .expect("round 1 signal");

    let worker2 = Orchestrator::start(Config {
        mode: NodeMode::SwarmNode,
        candle_model: Some(dir2.clone()),
        auto_assign_layers: true,
        rebalance_on_join: true,
        p2p_weights: true,
        kv_quant: KvQuantMode::TurboQuant,
        bootstrap_peers: vec![pinned(&worker1)],
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        contribute_ram_gb: Some(0.25),
        layer_mem_mb: 16,
        probe_environment: false,
        generate_tokens: 0,
        ..Config::default()
    })
    .await
    .expect("worker2 joins via live slice split");

    assert!(
        dir2.join("model-00002-of-00002.safetensors").is_file(),
        "worker2 must fetch upper shard via BLAKE3 P2P swarming"
    );
    assert!(
        !dir2.join("model-00001-of-00002.safetensors").exists(),
        "worker2 must not fetch lower shard 00001"
    );
    assert_eq!(
        worker1.assigned_layers(),
        Some(LayerRange { start: 0, end: 4 })
    );
    assert_eq!(
        worker2.assigned_layers(),
        Some(LayerRange { start: 4, end: 8 })
    );
    assert!(
        worker2.active_sessions().await >= 1,
        "worker2 must hold migrated TurboQuant KV state for SessionId(99)"
    );

    resume.notify_one();

    let report = gen_handle
        .await
        .expect("gen task")
        .expect("in-flight generation must complete with 0 dropped tokens and 0 errors");
    assert_eq!(report.tokens.len(), 12);
    assert!(
        report.failovers.is_empty(),
        "live slice split must resume seamlessly without failovers, got {:?}",
        report.failovers
    );
    assert!(
        worker2.handler_stats().forwards.load(Ordering::Relaxed) > 0,
        "worker2 must execute the remaining rounds of the split pipeline"
    );

    let parsed = <CliArgs as clap::Parser>::parse_from(["harmony", "--rebalance-on-join=false"]);
    assert!(!parsed.rebalance_on_join);

    worker2.shutdown().await;
    client_node.shutdown().await;
    worker1.shutdown().await;
    let _ = std::fs::remove_dir_all(&dir1);
    let _ = std::fs::remove_dir_all(&dir2);
}
