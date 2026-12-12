# GitHub Copilot Instructions for Harmony Sovereign Distributed Inference

This document governs all AI-assisted development in the **harmony** repository. It enforces architectural boundaries, code style, concurrency patterns, and testing conventions to ensure the system remains modular, maintainable, and production-grade.

---

## 1. Workspace Crate Architecture & Boundaries

The Rust workspace is organized into seven crates (alongside permissive TypeScript/Python SDKs and an MCP server under `sdks/`) with **strict unidirectional dependencies**:

Dependency Graph (arrows point "depends on"):

node-daemon (bin: harmony, AGPL-3.0-only)
  ├── control-plane   (AGPL-3.0-only OR Apache-2.0)
  ├── knowledge-plane (AGPL-3.0-only OR Apache-2.0)
  ├── compute-plane   (AGPL-3.0-only)
  ├── latency-engine  (AGPL-3.0-only)
  └── protocol        (Apache-2.0)

harmony-node (Apache-2.0 embeddable contributor SDK)
  ├── control-plane
  ├── knowledge-plane
  └── protocol

latency-engine  ──▶ protocol
compute-plane   ──▶ protocol
knowledge-plane ──▶ protocol
control-plane   ──▶ protocol
protocol        ──▶ (no internal dependencies)

Polyglot / External Consumers (Apache-2.0, over HTTP/SSE/JSONL):
  sdks/mcp-server (@harmony-sovereign/mcp-server) ──▶ sdks/typescript (@harmony-sovereign/sdk) ──▶ node-daemon HTTP API
  sdks/python (harmony-sovereign) ───────────────────────────────────────────────────────────────▶ node-daemon HTTP API
  examples/{openai-python,openai-typescript,open-webui,litellm} ─────────────────────────────────▶ node-daemon HTTP API

### Crate Responsibilities

| Crate | Purpose | License | Allowed Dependencies | Forbidden Dependencies |
| ------- | --------- | --------- | ---------------------- | ------------------------ |
| `protocol` | Core domain types, `DraftId`, traits, `WorkReceipt`, TurboQuant codecs, binary `ActivationHeader` & framing | `Apache-2.0` | `serde`, `bincode`, `thiserror`, `async-trait`, `ed25519-dalek`, `bytes`, `half`, `bytemuck` | Any other workspace crate |
| `control-plane` | QUIC mTLS transport, tuned `socket2`/Linux `SO_BUSY_POLL` UDP builder, peer registry, RTT, admission/allowlists, DNS/LAN discovery, routing | `AGPL-3.0-only OR Apache-2.0` | `protocol`, `tokio`, `quinn`, `rustls`, `rcgen`, `sha2`, `socket2`, `ed25519-dalek`, `blake3`, `hickory-resolver`, `bytes`, `serde`, `thiserror`, `async-trait`, `tracing`, Linux-only `libc` | `compute-plane`, `knowledge-plane`, `latency-engine`, `node-daemon` |
| `knowledge-plane` | Chunking, embeddings, hybrid vector + Tantivy BM25 index, RRF, `RAGRoute` Bloom/LSH routing, chunk enrichers & rerankers | `AGPL-3.0-only OR Apache-2.0` | `protocol`, `serde`, `serde_json`, `bincode`, `tantivy` (MIT pure Rust), `reqwest` (loopback-only embedder), `thiserror`, `async-trait` | `compute-plane`, `control-plane` (network glue lives only in `node-daemon` and `harmony-node`) |
| `compute-plane` | Inference execution, zero-`Vec<f32>` `wire_codec`, tokenizers, KV cache (`PrefixKvCache`, `settle_draft_idempotent`), DISCO / `ProgressiveSpeculationPolicy`, `SoftmaxMarginEarlyExitGate`, hot-swappable `LoraAdapterRegistry` | `AGPL-3.0-only` | `protocol`, `tokio`, `candle-core` / `candle-nn` (pure Rust; opt-in `metal`/`cuda`/`mkl`/`accelerate`), `tokenizers`, `llama-cpp-2` (opt-in `llama-cpp`), `reqwest`, `memmap2`, `rayon`, `bytes`, `half`, `bytemuck`, `serde`, `serde_json`, `thiserror`, `async-trait`, `tracing` | `control-plane`, `knowledge-plane`, `harmony-node` |
| `latency-engine` | Quantization, speculative coordinator, min-latency path solver, `KVCompass` Stage-0 cache router, P/D disaggregation `pd_scheduler`, prefill planner, audit comparison | `AGPL-3.0-only` | `protocol`, `serde`, `thiserror`, `async-trait` | Any other workspace crate |
| `harmony-node` | Embeddable Apache-2.0 Rust knowledge contributor | `Apache-2.0` | `protocol`, `control-plane`, `knowledge-plane`, `tokio`, `tracing`, `thiserror` | `compute-plane`, `latency-engine`, `node-daemon` |
| `node-daemon` | `harmony` CLI binary, HTTP API + 3-tier cache + Web UI/Dashboard, orchestration, DISCO settlement, LoRA QUIC sync, P/D handoff, audits, RLM planner | `AGPL-3.0-only` | All 5 core planes + `tokio`, `clap`, `anyhow`, `thiserror`, `tracing`, `tracing-subscriber`, `async-trait`, `sysinfo`, `starlark`, `serde`, `serde_json`, `axum`, `tokio-stream`, `reqwest`, `sha2`, `blake3`, `bytes` | `harmony-node`, external circular refs |

### Cross-Plane Communication

**Rule**: Never directly import types or traits across incompatible planes.

**Allowed**:

- `node-daemon` creates channels (`tokio::sync::mpsc`) and passes trait objects to decouple planes
- All planes import from `protocol` freely
- `latency-engine` is a pure utility (no network concerns)

**Forbidden**:

- `knowledge-plane` calling `compute-plane` functions directly
- `compute-plane` calling `control-plane` DHT operations
- Circular imports

**Example Anti-Pattern** (DON'T DO THIS):

```rust
// In crates/knowledge-plane/src/lib.rs
use crate::compute_plane::InferenceEngine;  // ❌ FORBIDDEN
let engine = compute_plane::MockBackend::new();  // Cross-plane direct instantiation
```

**Correct Pattern** (DO THIS):

```rust
// In crates/node-daemon/src/orchestrator/mod.rs
use compute_plane::InferenceEngine;
use knowledge_plane::FederatedRetriever;

let engine: Box<dyn InferenceEngine> = /* factory function */;
let retriever: Box<dyn FederatedRetriever> = /* factory function */;

let (tx, rx) = tokio::sync::mpsc::channel(100);
// Pass trait objects via channels, never concrete types
```

### Current Folder Structure & Crate Submodule Layout

Large subsystems are split into single-responsibility directory modules (`<module>/mod.rs` + focused submodules + `<module>/tests.rs`) and extracted `*_tests.rs` unit-test files, with production files kept well below ~800 lines:

```text
harmony/
├── Cargo.toml, Dockerfile, docker-compose.yml, plan.md, README.md, ARCHITECTURE.md, AGENTS.md
├── LICENSE-AGPL, LICENSE-APACHE, CLA.md, COMMERCIAL.md
├── .github/workflows/{ci.yml,release.yml}
├── crates/
│   ├── protocol/src/           # lib.rs, activation.rs, activation_tests.rs, error.rs, types.rs, messages.rs, serialization.rs, traits.rs,
│   │                           # turboquant/{mod.rs,math.rs,codebook.rs,codec.rs,hadamard_int4.rs,tests.rs}
│   ├── control-plane/src/      # lib.rs, discovery.rs, router.rs,
│   │                           # transport/{mod.rs,socket.rs,socket_tests.rs,tls.rs,sim.rs,tests.rs},
│   │                           # registry/{mod.rs,planner.rs,rebalance.rs,reputation.rs,tests.rs},
│   │                           # network/{mod.rs,admission.rs,lan_dns.rs,handler.rs,p2p_weights.rs,p2p_weights_tests.rs,rtt_receipts.rs,tests.rs}
│   ├── knowledge-plane/src/    # lib.rs, anti_rot.rs, bm25.rs, chunker.rs, dedup.rs, embedding.rs, enrich.rs, hrw.rs,
│   │                           # local_store.rs, lsh.rs, modality/{mod.rs,text_code.rs,pdf.rs,media.rs,tests.rs},
│   │                           # rag_route.rs, rerank.rs, retriever.rs, store.rs
│   ├── compute-plane/src/      # lib.rs, bridge_backend.rs, cache.rs, early_exit.rs, early_exit_tests.rs, engine.rs, llama_backend.rs, lora.rs, lora_tests.rs,
│   │                           # speculation.rs, tokenizer.rs, turboquant.rs, wire_codec.rs, wire_codec_tests.rs,
│   │                           # candle_backend/{mod.rs,config.rs,weights.rs,model.rs,kv_state.rs,verify.rs,drafter.rs,tests.rs}
│   ├── latency-engine/         # src/{lib.rs,audit.rs,kv_compass.rs,path_solver.rs,pd_scheduler.rs,pd_scheduler_tests.rs,prefill.rs,quantizer.rs,speculative.rs}, benches/quantize.rs
│   ├── harmony-node/           # src/{lib.rs,lib_tests.rs}, examples/embedded_knowledge_node.rs, tests/embedded_contributor_integration.rs
│   └── node-daemon/
│       ├── src/                # main.rs, lib.rs, cli.rs, cli_config.rs, onboarding.rs, profiler.rs, handler.rs, disco_settlement.rs, early_exit_handler.rs, hf_fetch.rs, lora_sync.rs,
│       │                       # rag.rs, rebalance_handler.rs, audit.rs, audit_log.rs, rlm_planner.rs, rlm_dispatch.rs,
│       │                       # client/{mod.rs,early_exit_sync.rs,pd_disagg.rs,pipeline.rs,whole_model.rs,tests.rs},
│       │                       # http_api/{mod.rs,auth.rs,cache.rs,dashboard_metrics.rs,chat.rs,rag_documents.rs,rag_research.rs,recommend.rs,recommend_tests.rs,scheduler.rs,scheduler_tests.rs,tools_json.rs,a2a.rs,web_assets.rs,tests.rs},
│       │                       # orchestrator/{mod.rs,builders.rs,membership.rs,model_catalog.rs,model_providers.rs,scanner.rs,query.rs,bench.rs,tests.rs}
│       ├── web/                # Strict-TS + esbuild bundled UI: package.json, tsconfig.json, src/{shared,chat,dashboard}/, dist/{chat,dashboard}.js, shared/theme.css, chat/{index.html,chat.css}, dashboard/{index.html,dashboard.css}, tests/
│       └── tests/              # 18 integration suites (*_swarm.rs, gateway_sdk_contracts.rs, governance_licensing.rs, ...)
├── sdks/
│   ├── typescript/             # @harmony-sovereign/sdk (src/{client,errors,http,index,metrics,receipts,sse,types}.ts, tests/sdk.test.ts)
│   ├── python/                 # harmony-sovereign (src/harmony_sovereign/{__init__,client,errors,metrics,models,receipts,sse}.py, tests/test_sdk.py)
│   ├── mcp-server/             # @harmony-sovereign/mcp-server (src/{cli,http,index,server}.ts, tests/mcp.test.ts)
│   └── test-vectors/           # work_receipt_vectors.json
├── deploy/
│   ├── compose/                # docker-compose.gpu.yml, prometheus.yml, smoke_test.{sh,ps1}, grafana/
│   ├── grafana/                # harmony-dashboard.json, prometheus.yml
│   ├── k8s/                    # kustomization.yaml, headless-service.yaml, worker-statefulset.yaml, gateway-deployment.yaml, examples
│   └── scripts/                # tune-host-network.sh (Linux sysctl + optional MTU 9000 setup)
└── examples/                   # openai-python/, openai-typescript/, open-webui/, litellm/
```

---

## 2. Concurrency & Async Rules

### Network I/O (QUIC via `quinn`; libp2p planned for the DHT)

- **All network I/O must run on `tokio` async runtime**
- Request/response RPC runs one exchange per QUIC bidirectional stream; use `tokio::select!` with a shutdown `watch` channel in every background loop
- Never block the QUIC event loop; offload CPU-bound work immediately

### Compute & GPU Inference (CPU-Bound)

- **All inference (llama.cpp forward pass, quantization, matrix ops) and CPU-bound knowledge tasks (Tantivy BM25 indexing/search, Bloom/rerank scoring) must run on dedicated worker threads**
- Use `tokio::task::spawn_blocking()` for one-off CPU work
- Use `rayon::ThreadPool` or OS worker threads for sustained CPU-bound tasks

**Example**:

```rust
#[async_trait]
impl InferenceEngine for LlamaCppBackend {
  async fn forward_activations(
    &mut self,
    activations: TensorPayload,
    sequence_id: u64,
  ) -> Result<TensorPayload> {
    // Clone data for blocking thread (avoid Arc overhead for single-shot)
    let model = self.model.clone();  // Arc<Mutex<Model>>
    let result = tokio::task::spawn_blocking(move || {
      model.lock().unwrap().forward_activations(&activations)
    })
    .await??;
    Ok(result)
  }
}
```

### Synchronization Primitives

- **Network layer**: Use `tokio::sync::*` (Mutex, RwLock, mpsc, Semaphore)
- **Blocking sections**: Use `std::sync::Mutex` or `parking_lot::Mutex` (no async await inside lock)
- **KV cache state machine**: Use `Arc<RwLock<KvCacheManager>>` with read-heavy optimizations

### Timeouts

Every network operation must have an explicit timeout:

```rust
tokio::time::timeout(Duration::from_secs(5), async {
  peer.fetch_activation_batch(batch_id).await
})
.map_err(|_| Error::NetworkTimeout)?;
```

---

## 3. Zero-Copy & Wire Serialization

### Protocol Buffers & Schema

All inter-node activations and control messages **must use `rkyv`, `prost`, or the existing `bincode` framing in `protocol::serialization`** (fixed-width little-endian, 4-byte length prefix, version byte, message-type tag). Do not add a second framing; extend `protocol::messages` instead.

**Forbidden on hot inference path**: JSON, MessagePack, BSON, any non-deterministic serialization.

### TensorPayload Wire Format

Every tensor transmitted must carry explicit metadata:

```rust
#[derive(Serialize, Deserialize)]
pub struct TensorPayload {
  /// Shape of tensor [batch, seq_len, hidden, ...]
  pub shape: Vec<u32>,
  /// Data type (must be explicit)
  pub dtype: DataType,
  /// Reference-counted byte buffer (`bytes::Bytes`, `O(1)` clone / `Bytes::from_owner` on LE)
  pub data: Bytes,
  /// For Int8/Int4: scale factors per block
  pub scale_factors: Option<Vec<f32>>,
  /// Sequence offset for cache tracking
  pub sequence_offset: u32,
}

#[derive(Serialize, Deserialize)]
pub enum DataType {
  Fp32,
  Fp16,
  Bf16,                             // Brain Float16 (2 B/elem)
  Int8PerToken,                     // [scales: T x f32 LE][quants: (T * H) x i8]
  Int8 { block_size: u16 },         // block size in elements
  Int4 { block_size: u16 },
  HadamardInt4 { block_size: u16 }, // per-row Walsh-Hadamard rotated INT4
  TokenIds,                         // little-endian u32 token ids
}
```

### QUIC Framing

Use the canonical length-prefixed header defined in `protocol::serialization`:

```text
Standard RPC:          [ len: u32 BE ][ version: u8 = 5 ][ type: u8 ][ bincode payload (fixed-width LE) ]
Binary Activation RPC: [ len: u32 BE ][ version: u8 = 5 ][ tag (51..=53) ][ ctrl_len: u32 LE ][ ctrl bincode ][ 40B ActivationHeader ("ASWT", v1) ][ raw tensor Bytes ]
```

Hot-path activation RPCs (`ForwardRequestBin = 51`, `ForwardResponseBin = 52`, `VerifyBatchRequestBin = 53`) use `encode_frame_chunks` + `quinn::SendStream::write_all_chunks` and `read_framed_body_bytes` + `decode_frame_body_bytes` (`Bytes::slice`) so tensor buffers never get copied into `bincode`.

**Never** send raw tensors without this header (risk of partial reads, version drift, or corruption).

### Activation Compression

- Use `--wire-dtype <f16|bf16|int8|f32>` (`HARMONY_WIRE_DTYPE`, default `f16`) on `CandleSliceBackend` stages (`supports_native_wire_dtypes() == true`, zero-`Vec<f32>` conversion via `compute_plane::wire_codec`); legacy `--enable-quantization=false` falls back to `f32`.
- On non-native `MockBackend` stages without an explicit `--wire-dtype`, `NodeHandler` uses `Fp16` / `Int8` on `<= 15 ms` LAN hops and `HadamardInt4` automatically on `> 15 ms` WAN hops.
- Dequantization happens directly inside `wire_payload_to_tensor` (`CandleSliceBackend`) or on receipt (no accumulation of errors).
- Document per-layer compression ratio in benchmarks.

---

## 4. Error Handling & Resilience

### Error Types

- **Library crates** (`protocol`, `control-plane`, etc.): Use `thiserror` with `#[error(...)]` derive
- **Binary** (`node-daemon`): Use `anyhow` for context enrichment and `.context("while doing X")`
- **Never** use `.unwrap()`, `.expect()`, or `.panic!()` in production code paths

**Example** (Good):

```rust
// crates/protocol/src/lib.rs
use thiserror::Error;

#[derive(Error, Debug)]
pub enum ProtocolError {
  #[error("Failed to parse tensor payload: {0}")]
  TensorParse(String),
  #[error("Unsupported data type: {0}")]
  UnsupportedDtype(String),
  #[error("Network error: {0}")]
  Network(#[from] tokio::io::Error),
}

// crates/node-daemon/src/main.rs
use anyhow::{Context, Result};

async fn forward_inference(batch: TensorPayload) -> Result<TensorPayload> {
  let result = peer.forward(batch).await
    .context("failed to forward inference to peer")?;
  Ok(result)
}
```

### Resilience Patterns

1. **Timeout + Retry**: Network ops must timeout; retry with exponential backoff
2. **Fallback Peers**: Always have warm standby for critical layers
3. **Graceful Degradation**: Drop to lower precision (INT4) if bandwidth constrained
4. **Logging, Not Logging**: Log errors that require human intervention (e.g., peer permanently offline), not transient timeouts

### Phase 4 Churn Handling

Every peer RPC must include:

- Explicit timeout (default 5 sec)
- Retry logic with max 3 attempts
- Fallback hook to failover controller
- Telemetry: success/failure ratio per peer

---

## 5. Testing & Benchmarking Conventions

### Unit Tests & Strict Test Separation

- **Strict Test Separation**: Production `.rs` files under `crates/*/src/` MUST NOT contain inline `#[cfg(test)] mod tests { ... }` bodies:
  - Single-file modules (`src/<module>.rs`) declare `#[cfg(test)] #[path = "<module>_tests.rs"] mod tests;` and place all unit tests in `src/<module>_tests.rs` (exception: `crates/protocol/src/lib.rs` exposes `pub mod tests;` for `crate::tests::MockInferenceEngine` with `#[path = "lib_tests.rs"]`).
  - Directory modules (`src/<module>/mod.rs`) declare `#[cfg(test)] mod tests;` and place all unit tests in `src/<module>/tests.rs`.
- **Naming**: `test_<function>_<scenario>` (e.g., `test_quantize_int8_round_trip`)
- **Determinism**: No randomness unless seeded; all tests must pass consistently
- **Coverage**: Every public function must have ≥ 1 unit test

### Integration Tests

- **Location**: `tests/` directory at crate root (e.g., `crates/node-daemon/tests/local_swarm_pipeline.rs`)
- **Naming**: `<feature>_integration.rs` (e.g., `speculative_decoding_integration.rs`)
- **Mock Backends**: Every crate must expose a `MockTransport` or `MockBackend` for deterministic testing without real network/inference

**Example Mock**:

```rust
// crates/compute-plane/src/engine.rs
pub struct MockBackend {
  layers_loaded: Vec<(u16, u16)>,
}

#[async_trait]
impl InferenceEngine for MockBackend {
  async fn forward_activations(&mut self, act: TensorPayload, _: u64) -> Result<TensorPayload> {
    // Deterministic mock: return sum of activations
    Ok(TensorPayload {
      shape: act.shape.clone(),
      dtype: DataType::Fp32,
      data: vec![/* computed deterministically */],
      scale_factors: None,
      sequence_offset: 0,
    })
  }
}
```

### Integration Test Requirements

Each crate must expose a `cfg(test)` module with helpers:

**`crates/control-plane/src/lib.rs`**:

```rust
#[cfg(test)]
pub mod test_harness {
  pub async fn setup_quic_swarm(num_peers: usize) -> Result<Vec<TestPeer>> { /* ... */ }
}
```

**`crates/compute-plane/src/lib.rs`**:

```rust
#[cfg(test)]
pub mod test_harness {
  pub fn mock_inference_pipeline(total_layers: u16) -> MockBackend { /* ... */ }
}
```

### Full-System Integration Tests

- **Location**: `crates/node-daemon/tests/`
- **Scenario**: Spin up 4 in-process QUIC peers with partitioned layers, execute speculative decoding, measure end-to-end latency

- **Assertions**:

  - Throughput ≥ 15 tokens/sec
  - TTFT < 2.0 seconds
  - Zero dropped sessions on simulated churn (< 1.5 sec failover)
  - Quantization compression ≥ 60%

**Example Outline**:

```rust
// crates/node-daemon/tests/local_swarm_pipeline.rs
#[tokio::test]
async fn test_4_node_speculative_pipeline() {
  let mut peers = spin_up_4_local_quic_peers().await;
  let mut client = SpeculativeClient::new(...);
  
  let start = Instant::now();
  let tokens = client.generate_tokens(query, max_tokens=100).await.unwrap();
  let elapsed = start.elapsed();
  
  assert!(elapsed < Duration::from_secs(10), "TTFT+100 tokens should be < 10s");
  assert_eq!(tokens.len(), 100);
}
```

### Real-Model Checkpoint Verification

When verifying real LLM execution (default local checkpoint path `D:\personal\development\harmony\models\qwen_2_5_1_5`):

- Environment variables: `HARMONY_REAL_MODEL`, `HARMONY_REAL_TOKENIZER`, `HARMONY_TEST_GGUF` (for optional `llama-cpp` tests), and `RAYON_NUM_THREADS` (`8` for real models; default `1` in `.cargo/config.toml` for tiny synthetic tests).
- Run in `--release` mode via PowerShell:

```powershell
$env:HARMONY_REAL_MODEL = 'D:\personal\development\harmony\models\qwen_2_5_1_5\model.safetensors'
$env:HARMONY_REAL_TOKENIZER = 'D:\personal\development\harmony\models\qwen_2_5_1_5\tokenizer.json'
$env:RAYON_NUM_THREADS = '8'
cargo test --release -p node-daemon --test candle_swarm real_checkpoint_end_to_end -- --ignored --exact --nocapture
cargo test --release -p node-daemon --test qwen_inference_quality -- --nocapture
```

### Cross-Language SDK & MCP Testing (Strict TDD)

All SDK, MCP server, and deployment changes must follow **Red → Green → Refactor** TDD:

- **Cryptographic Golden Vectors**: `sdks/test-vectors/work_receipt_vectors.json` (generated by `crates/node-daemon/tests/gateway_sdk_contracts.rs`) is the single source of truth for Ed25519 `WorkReceipt` verification across Rust, TypeScript (`@harmony-sovereign/sdk`), and Python (`harmony-sovereign`).
- **TypeScript SDK (`sdks/typescript`)**: Zero runtime dependencies (Web Crypto `Ed25519`, native `fetch`, `ReadableStream` SSE); validated with `pnpm --dir sdks/typescript test` (Vitest) and `tsc --noEmit`.
- **MCP Server (`sdks/mcp-server`)**: Uses `@modelcontextprotocol/server` v2 + `zod/v4` over `stdio` and Streamable HTTP (`/mcp`); validated with `pnpm --dir sdks/mcp-server test` using `@modelcontextprotocol/client`.
- **Python SDK (`sdks/python`)**: Sync + async parity (`HarmonySovereignClient` / `AsyncHarmonySovereignClient`); validated with `pytest`, `mypy --strict`, and `ruff check`.

### Benchmarking

- **Tool**: `criterion` crate for latency/throughput microbenchmarks
- **Location**: `crates/<name>/benches/` (e.g., `quantize.rs`, `speculative_verify.rs`)
- **Measurements**:
  - Quantize throughput (tokens/ms)
  - Dequantize accuracy (max error vs. FP32 baseline)
  - DHT lookup latency (p50, p95, p99)
  - Speculative verification speedup factor

**Example**:

```rust
// crates/latency-engine/benches/quantize.rs
fn bench_int8_quantize(c: &mut Criterion) {
  c.bench_function("quantize_1m_floats", |b| {
    b.iter(|| {
      let tensor = vec![1.5f32; 1_000_000];
      quantize_int8_block_scaled(&tensor, block_size=128)
    });
  });
}
```

---

## 6. Documentation & Comments

### Module & API Documentation

- **Module headers**: Every `.rs` file (`src/`, `tests/`, `benches/`, excluding extracted `*_tests.rs` / `tests.rs` unit-test modules) must start at line 1 with `//!` module-level documentation explaining its responsibility and invariants.
- **Public & internal doc comments**: Every `pub` item and key `pub(crate)` item must have a `///` doc comment (`cargo doc --workspace --no-deps` with `RUSTDOCFLAGS="-D warnings"` must pass).

### Code Comments

- **Golden rule**: Comment **why**, not **what**
- Always document tensor shapes, RoPE/quantization math (e.g., `H_P^T H_P = I`, RoPE bias linearity, outlier crest detection), KV offset invariants, and security/timeout bounds.
- Comments for subtle algorithmic decisions or gotchas (e.g., "LSH hashing is intentionally lossy for privacy")

```rust
/// Speculative batch of candidate tokens to verify against target pipeline.
///
/// Speculative decoding sends K candidate tokens in a single QUIC frame,
/// reducing network round-trips by 3-5x. The target pipeline verifies which
/// tokens would have been produced by the first layer, potentially accepting
/// multiple tokens in one network hop.
///
/// # Examples
/// ```ignore
/// let batch = SpeculativeBatch { tokens: vec![1, 2, 3, 4, 5], ..Default::default() };
/// let result = target_peer.verify(&batch).await?;
/// assert_eq!(result.accepted_count, 3);  // tokens 1-3 accepted
/// ```
#[derive(Serialize, Deserialize)]
pub struct SpeculativeBatch { ... }
```

### Architecture Decisions

Major design changes must be recorded as:

1. Comment in the relevant source file (e.g., "See ARCHITECTURE.md § Latency Mitigation")
2. Update `ARCHITECTURE.md` immediately
3. Cross-reference in PR description

---

## 7. Build, Lint & Format

### Cargo & Polyglot Workspace Commands

All development must pass across Rust, TypeScript, Python, and Docker Compose:

```bash
# Rust workspace
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Web UI (strict TypeScript + esbuild IIFE bundles + Vitest jsdom)
pnpm --dir crates/node-daemon/web run typecheck && pnpm --dir crates/node-daemon/web run build && pnpm --dir crates/node-daemon/web test

# TypeScript SDK & MCP server
pnpm --dir sdks/typescript typecheck && pnpm --dir sdks/typescript test && pnpm --dir sdks/typescript build
pnpm --dir sdks/mcp-server typecheck && pnpm --dir sdks/mcp-server test && pnpm --dir sdks/mcp-server build

# Python SDK
uv run --directory sdks/python --extra dev pytest
uv run --directory sdks/python --extra dev mypy --strict src tests
uv run --directory sdks/python --extra dev ruff check src tests

# Docker Compose & GPU/UI overrides
docker compose config --quiet
docker compose -f docker-compose.yml -f deploy/compose/docker-compose.gpu.yml config --quiet
docker compose -f docker-compose.yml -f examples/open-webui/docker-compose.override.yml config --quiet
```

### Feature Flags

- `llama-cpp`: Optional whole-model `llama-cpp-2` binding; needs cmake + libclang, so it is never required (default: false for CI). The default build is 100% pure Rust
- `metal` / `cuda`: Opt-in GPU kernels for the candle engine (dev-only; need their own toolchains)
- `mkl` / `accelerate`: Optional CPU BLAS acceleration for candle backends (must remain opt-in; default build cannot require external BLAS toolchains)
- `quantization-benchmarks`: Enable detailed quantization benchmarks

### Dependencies

- **Add new deps only to workspace `Cargo.toml`** under `[workspace.dependencies]`
- Justify every dependency in a comment (e.g., "libp2p: P2P networking + QUIC")
- Prefer `git` or `path` deps during development; pin versions before release

---

## 8. Deployment Checklist

Before shipping to production:

- [ ] All tests pass: `cargo test --workspace --release`
- [ ] Clippy passes with no warnings: `cargo clippy --workspace -- -D warnings`
- [ ] ARCHITECTURE.md reflects current implementation
- [ ] `.github/copilot-instructions.md` reviewed (this file)
- [ ] Benchmarks run; latency/throughput targets met
- [ ] Security audit: no `.unwrap()` on untrusted input, timeouts on all network calls
- [ ] Integration test for phase target passes (e.g., Phase 1: 25 tokens/sec)
- [ ] Git history cleaned (no merge commits; rebase-and-squash)
- [ ] Changelog updated (optional; can reference commits via Co-authored-by)

---

## 9. Copilot Agent Guidance

When requesting AI code generation, provide context:

1. **Crate**: Which crate does this change touch?
2. **Layer**: Which plane (control, knowledge, compute, latency)?
3. **Goal**: Explicit success criteria (e.g., "implement `InferenceEngine` trait for LlamaCppBackend with working MockBackend")
4. **Dependencies**: Specify allowed/forbidden crate imports
5. **Testing**: Describe the test scenario (e.g., "unit test: quantize+dequantize round-trip with error bounds")

**Example Prompt** (Good):

> Implement `ActivationQuantizer::quantize_int8_block_scaled()` in `crates/latency-engine/src/quantizer.rs`.
> Requirements:

> - Input: `&[f32]`, block_size (e.g., 128)
> - Output: `(Vec<i8>, Vec<f32>)` where Vec<f32> are scale factors
> - Add unit test: round-trip error < 0.5% for typical activation ranges
> - Forbidden: use `unwrap()` on computed scale factors
> - Add docstring explaining the LSH <-> quantization pipeline integration

---

## 10. References

- **This Repository**: ARCHITECTURE.md (read first!)
- **libp2p**: https://docs.rs/libp2p/
- **tokio**: https://tokio.rs/
- **rkyv**: https://rkyv.org/ (zero-copy serialization)
- **LanceDB**: https://github.com/lancedb/lancedb
- **thiserror**: https://docs.rs/thiserror/
- **Speculative Decoding Paper**: https://arxiv.org/abs/2211.17192

---

## 11. Baseline Sync Notes (AGENTS.md, ARCHITECTURE.md, README.md)

Use this section as the current source-of-truth checklist when generating or reviewing code.

### Protocol and Wire Compatibility

- Treat `protocol::serialization::WIRE_VERSION` as **5**.
- Keep framing docs aligned everywhere: `[len u32 BE][version u8][type u8][bincode payload]`.
- `ClaimLayersResponse` (tag `7`) carries `#[serde(default)]` `remaining_uncovered: Vec<LayerRange>` and `layer_mem_mb: u32` so `--layers auto` workers can report uncovered-span memory requirements without gossip races.
- `PublishCentroids` (tag `9`) carries `#[serde(default)]` `token_bloom_filter: Vec<u64>` (2048-bit 3-hash FNV-1a lexical Bloom filter, bounded `<= 64` `u64` words by `control-plane`), and `RagQueryRequest` (tag `24`) carries `#[serde(default)]` `query_text: Option<String>` for remote hybrid BM25 + TurboQuant RRF search.
- DISCO speculative decoding adds `DraftId`, `#[serde(default)]` `draft_id: Option<DraftId>` and `draft_probs: Vec<f32>` on `ForwardRequest` (tag `16`), and compact wire messages `DiscoDraftRequest` (`32`), `DiscoVerifyResponse` (`33`), and `DiscoCommitRequest` (`34`), forwarded by `ControlHandler` to `NodeHandler` / `disco_settlement`.
- `KVCompass` prefix discovery adds `#[serde(default)]` `kv_prefix_bloom: Vec<u64>` (`16 x u64` 1024-bit Bloom filter, bounded `<= 64` words by `control-plane`) and `kv_block_tokens: u16` on `PeerRegister` (`1`) and `PeerHeartbeat` (`3`), using shared rolling chain-hash helpers in `protocol::types` (`compute_kv_block_chain_hashes`, `kv_bloom_from_hashes`, `kv_bloom_contains`).
- Hot-swappable LoRA & Asymmetric P/D scheduling adds `ComputeSpecialization` and `AdapterDescriptor` on `PeerCapability` (`specialization`, `advertised_adapters`), `#[serde(default)]` `adapter_id: Option<String>` on `ForwardRequest` (`16`) and `VerifyBatchRequest` (`18`), `InferenceEngine` adapter hooks (`forward_activations_with_adapter`, `has_lora_adapter`, `register_lora_adapter_bytes`), and QUIC adapter streaming messages `AdapterManifestRequest` (`35`), `AdapterManifestResponse` (`36`), `AdapterChunkRequest` (`37`), and `AdapterChunkResponse` (`38`), forwarded by `ControlHandler` to `NodeHandler` / `lora_sync`.
- Confidence-gated early exit adds `EarlyExitDecision`, `#[serde(default)]` `early_exit_threshold: f32` (default `1.0` = disabled) on `ForwardRequest` (`16`), `#[serde(default)]` `early_exit: Option<EarlyExitDecision>` + `ForwardResponse::early_exit(...)` on `ForwardResponse` (`17`), and `InferenceEngine::evaluate_early_exit`.
- P2P weight swarming adds `ShardManifestRequest` (`39`), `ShardManifestResponse` (`40`), `ShardChunkRequest` (`41`), and `ShardChunkResponse` (`42`), served from `LocalShardCatalog` via `ControlHandler` (`control-plane::network::p2p_weights`) with path-traversal validation (`[A-Za-z0-9._-]+.safetensors`) and per-chunk + root BLAKE3 verification.
- Elastic horizontal scaling adds `#[serde(default)]` `queue_depth`, `rolling_tok_per_sec`, `kv_compressed_bytes`, `kv_fp16_equiv_bytes`, `forward_steps_total`, and `tokens_processed_total` on `LoadMetrics`, `allow_rebalance_split` / `split_donor_peer` / `split_donor_retained` on `ClaimLayersRequest`/`Response`, live-split wire messages `SplitSliceRequest` (`49`) and `SplitSliceResponse` (`50`), `KvSessionSnapshot::slice_layers`, and `InferenceEngine::narrow_layer_slice`.
- Zero-copy binary activation framing & wire quantization keep `WIRE_VERSION = 5` and add `TensorPayload.data: bytes::Bytes`, `DataType::{Bf16, Int8PerToken}`, `WireDType::{F32, F16, Bf16, Int8PerToken}`, `PeerCapability.activation_wire_version` (`ACTIVATION_WIRE_VERSION = 1`), `ForwardRequest.wire_dtype`, 40-byte LE `ActivationHeader` (`"ASWT"` v1 in `protocol::activation`), scatter/gather `encode_frame_chunks` / zero-copy `decode_frame_body_bytes` on tags `ForwardRequestBin` (`51`), `ForwardResponseBin` (`52`), and `VerifyBatchRequestBin` (`53`), `compute-plane::wire_codec` zero-`Vec<f32>` tensor conversions (`CandleSliceBackend::supports_native_wire_dtypes()`), and `control-plane::transport::socket` (`socket2` `16 MiB` `SO_RCVBUF`/`SO_SNDBUF` fallback, Linux-only `SO_BUSY_POLL`, `initial_rtt = 10 ms`, and `MTU 9000` DPLPMTUD).
- Any incompatible message-layout change must update protocol code and both docs (`ARCHITECTURE.md` and `README.md`) in the same change.

### CLI and Runtime Surface

- Keep subcommands and flags aligned with README examples:
  - `contribute` maps to swarm-node behavior.
  - `chat` maps to client query behavior.
  - `serve` runs the OpenAI-compatible HTTP API.
  - `bench` runs reproducible benchmark mode from the client path.
- `serve`, `chat`, and model-less bootstrap-connected `hybrid` nodes must tolerate omitted `--total-layers` by inspecting sibling `config.json` (`num_hidden_layers`) beside `--tokenizer-path` or starting from unknown (`0`) and dynamically adopting `total_layers` from registered stage peers (`PeerRegistry::adopt_or_verify_total_layers`, `NodeHandler::set_total_layers`, `InferenceEngine::set_total_layers_hint`).
- `contribute` with `--candle-model` or `--hf-model` and no `--layers` must default to auto-layer assignment.
- `--layers auto` (with `--kv-quant auto|turboquant|fp16` applying ~4.8x TurboQuant slice capacity sizing and logging actionable uncovered-span RAM/VRAM diagnostics), `--lan-discovery` / `--no-lan-discovery`, `--api-key` (with `HARMONY_API_KEY` env fallback), `--rate-limit-rpm`, `--cluster-secret` (with `HARMONY_CLUSTER_SECRET` env fallback), and global `--audit-log-path` are part of the supported CLI surface.
- `Orchestrator::build_client_config` defaults `repetition_penalty` to `1.1` and populates `stop_tokens` from the active tokenizer; `answer_query` truncates at stop tokens and `rag::render_prompt` omits `"Context:\n"` when `0` chunks match.
- Hybrid Federated RAG, Multi-Modal Ingestion & Anti-Context-Rot flags: `--rag-route-top-peers <N>` (default `3`, `1..=64`), `--rag-contextual-enrichment` (default `false`), `--rag-rerank-top-k <K>` (default `5`, `1..=32`), and `--rag-max-context-tokens <TOKENS>` (default `1500`). `ModalityRegistry` (`knowledge-plane::modality`) extracts text, Markdown, JSON/CSV/TSV, source code, pure-Rust PDF streams, and PNG/JPEG/GIF/WebP/WAV/MP3 metadata (+ optional `MediaCaptionHook`); `StructuralChunkEnricher` and `chunk_extracted_document` standardize `[doc: <filename> | section: <heading>]` headers; `QuicFederatedRetriever` prunes fan-out via `route_rag_silos`, `NodeHandler::rag_query` and `SwarmContributorNode` invoke `LocalVectorStore::search_hybrid` (Tantivy BM25 + dense/TurboQuant RRF `k = 60.0`), the gateway runs `HybridChunkReranker`, and `anti_rot::prune_and_order_u_curve` strips zero-overlap distractor sentences, orders passages via `u_curve_place`, and frames `[Doc <blake3_8> | <filename>]` system prefixes ahead of the user query for `KVCompass` Stage-0 prefix sharing.
- DISCO & Progressive Speculation flags: `--specu-progressive <BOOL>` (default `true`), `--specu-max-lookahead <N>` (default `8`, `1..=16`), and `--specu-min-draft-prob <P>` (default `0.25`). `ProgressiveSpeculationPolicy` starts at `gamma = 2` on `round_index == 0`, scales up to `--specu-max-lookahead` with RTT and acceptance (respecting `draft_k <= 1` no-speculation mode), and `CandleDrafter::with_min_draft_prob` halts drafting early after `>= 1` token when per-token prob `< min_prob` or cumulative prob `< 0.10`. `DraftGenerator::is_synthetic_mock` + `Orchestrator::should_clamp_synthetic_speculation` clamp `draft_k = 1`, `adaptive_draft = false`, and `specu_progressive = false` on model-less `Mock` / `TextOnly` gateways and non-hosting `Client` nodes without a real drafter, and `SwarmClient` (`pipeline.rs` / `whole_model.rs`) forces `gamma = 1` whenever a synthetic mock drafter targets `token_input` workers.
- Gateway caching & `KVCompass` flags: `--response-cache-entries <N>` (default `256`; `0` disables exact cache) and `--semantic-cache-threshold <THRESHOLD>` (default `None`, validated in `(0.0..=1.0]`). `http_api::cache` enforces Tier-1 `ExactResponseCache` (BLAKE3 `canonical_request_hash`), Tier-2 opt-in `SemanticResponseCache` (TurboQuant QJL similarity), and Tier-3 `SingleflightCoalescer` (fan-out SSE deltas + JSON completion across concurrent callers), reporting `swarm_telemetry.cache_hit` (`"exact" | "semantic" | "none"`), while `SwarmClient::wait_for_target_for_prompt` consults `latency_engine::select_stage_zero_replica`.
- Hot-Swappable LoRA & P/D Disaggregation flags: `--node-role <auto|prefill|decode|balanced>` (default `auto`), `--prefill-disagg-threshold <TOKENS>` (default `256`, `0` disables), `--lora-dir <PATH>` (default `None`), and `--lora-cache-mb <MB>` (default `512`). Gateway `/v1/chat/completions` parses `model: "<base-model>:<adapter-name>"` via `parse_model_adapter_spec`, workers stream missing Safetensors adapters on-demand over QUIC verified against `descriptor.blake3_hex`, `LoraAdapterRegistry` applies slice-local low-rank deltas without mutating base weights, and `plan_pd_disaggregation` + `client::pd_disagg` migrate `TurboQuant` `KvSessionSnapshot` state from `PrefillHeavy` to `DecodeHeavy` stages when `prompt_tokens >= prefill_disagg_threshold`.
- Confidence-Gated Early Exit flag: `--early-exit-threshold <THRESHOLD>` (default `1.0` = disabled; valid `[0.0..=1.0]`). Non-terminal stages at depth `>= 0.5` project their anchor hidden row through `exit_head` + `SoftmaxMarginEarlyExitGate`, truncate speculative draft tails back to the anchor position, and return `ForwardResponse::early_exit` without dialing downstream `remaining_hops`; `SkippedLayerKvBuffer` (`client::early_exit_sync`) concatenates skipped hidden states along `dim = 1` at `stage_offsets[s + 1]` on full-depth catch-up rounds.
- Contributor governance & P2P weight swarming flags: `--audit-min-sample-rate <RATE>` (default `0.05`), `--contributor-priority <BOOL>` (default `true`), `--max-concurrent-generations <N>` (default `4`), and `--p2p-weights` (default `false`). `PeerReputation` (`control-plane::registry::reputation`) decays shadow audit probabilities exponentially from `1.0` down to `--audit-min-sample-rate` and reverts to `1.0` + quarantines on fault; `ContributorPriorityScheduler` (`http_api::scheduler`) authenticates `X-Swarm-Peer-Id` via `PeerRegistry::is_verified_contributor`; and `hf_fetch::fetch_slice_artifacts_with_p2p` tries `ControlPlaneNetwork::fetch_shard_p2p` over QUIC before falling back to Hugging Face HTTP downloads.
- Elastic horizontal scaling flag: `--rebalance-on-join <BOOL>` (default `true`). `SwarmClient::wait_for_target` and `wait_for_target_for_prompt_guarded` bridge `PeerRegistry::healthy_infos()` into `latency_engine::solve_min_latency_pipeline` using `queue_aware_replica_score_ms`, `PeerRegistry::effective_queue_depth` (`heartbeat.queue_depth.max(gateway_inflight)` via `InflightRouteGuard`), and `HandlerStats.in_flight_forwards` (`InFlightGuard`). When a `--layers auto` worker joins a 100%-covered cluster with `--rebalance-on-join=true`, `plan_overload_slice_split` carves the upper half `[mid..end)` of the highest-load donor, `rebalance_handler` stages P2P shards, migrates `KvSessionSnapshot::slice_layers` over `ImportKvSnapshotRequest`, narrows the donor in-place via `InferenceEngine::narrow_layer_slice`, broadcasts `PeerRegister`, and `Client::recover` resumes `LayerMismatch` without dropping active sessions.
- Low-latency wire quantization & UDP tuning flags: `--wire-dtype <f16|bf16|int8|f32>` (`HARMONY_WIRE_DTYPE`, default `f16`; `--enable-quantization=false` falls back to `f32` when `--wire-dtype` is omitted) and `--udp-busy-poll-us <US>` (`HARMONY_UDP_BUSY_POLL_US`, default `50`, `0` disables Linux `SO_BUSY_POLL`; silently ignored on `EPERM`/`EACCES` in unprivileged pods). `deploy/scripts/tune-host-network.sh` configures bare-metal / Kubernetes host sysctls (`32 MiB` `rmem_max`/`wmem_max`, `busy_read`/`busy_poll=50`, optional `--iface <IFACE> --mtu 9000`).
- If CLI behavior changes, update tests in `crates/node-daemon/src/cli.rs` and README command snippets together.

### Build and Feature-Flag Portability

- BLAS acceleration (`mkl`, `accelerate`) must stay optional and feature-gated.
- The default workspace build (no extra features) must remain free of external BLAS toolchain requirements.
- If a feature flag changes startup/runtime behavior, document it in `README.md` and cover at least one CLI or integration test path.

### Container Packaging Invariants

- Production packaging uses a multi-stage build with a Rust builder and a minimal Debian runtime.
- Runtime image must include CA certificates and run as a non-root user.
- Optional feature selection via Docker build args (for example CUDA) must not break the default CPU-only image path.

### HTTP API and Streaming Contract

- `/`, `/dashboard`, `/assets/{*path}`, `/v1/models`, `/v1/chat/completions`, `/v1/rag/query`, `/v1/rag/documents`, `/v1/rag/documents/{id}`, `/v1/research/deep`, `/v1/swarm/status`, `/v1/swarm/recommend`, `/v1/swarm/profile`, `/metrics`, `/.well-known/agent.json`, `/v1/a2a/tasks`, and `/v1/a2a/tasks/{id}` are part of the supported API surface.
- `GET /` (`crates/node-daemon/web/chat/index.html` + `/assets/chat/chat.css` + `/assets/chat.js`) renders the flat dark-slate zero-gradient Web Chat Console (`#0b0f14` / `#11161d` / `#1e293b` / `#e2e8f0` / `#10b981` / `#06b6d4`) compiled via `esbuild` from strict TypeScript (`crates/node-daemon/web/src/chat/`), with `body.chat-page` `100dvh` scroll containment, `localStorage` (`harmony.console.state.v2`) multi-turn persistence, `New Chat / Clear` (`#new-chat-btn`), rolling compaction (`buildCompactedMessages`), synchronous `ContextDrawerController` (`#context-dropzone` drag/drop + clipboard `paste` upload + `#paste-snippet-btn` modal to `/v1/rag/documents`, removable `#context-doc-pills` with automatic `document_ids` context routing in `Chat`, live `#context-budget-pill`), and Deep Research `progress` timeline rendering. `GET /dashboard` (`crates/node-daemon/web/dashboard/index.html` + `/assets/dashboard/dashboard.css` + `/assets/dashboard.js`) renders the scrollable (`overflow-y: auto` on `body.dashboard-page` / `.dashboard-shell`) interactive SVG pipeline topology (grouped by `host_ip`, `FP16`/`INT8`/`INT4` animated token-flow pulses, `#node-inspector`, indexed corpus table, `ExponentialBackoffPoller` Live/Reconnecting status badge, and `SetupWizardController` Simple/Detailed onboarding advisor backed by `/v1/swarm/recommend` and `/v1/swarm/profile`).
- `/v1/chat/completions` supports OpenAI `tools`, `tool_choice` (`"none" | "auto" | "required" | {"type":"function","function":{"name":...}}`), and `response_format` (`"text" | "json_object" | "json_schema"`) via `http_api::tools_json` and deterministic `GrammarConstraint` logit masking (`JsonGrammarMasker` + `VocabMaskTable` + `GrammarConstrainedDrafter` + `CandleSliceBackend::verify_speculative_batch_constrained`), emitting OpenAI `tool_calls` + `finish_reason: "tool_calls"` in both JSON and SSE (`delta.tool_calls`) modes and keying `canonical_request_hash` / `semantic_scope_hash` on canonicalized tool/format specs.
- `GET /.well-known/agent.json`, `POST /v1/a2a/tasks`, and `GET /v1/a2a/tasks/{id}` (`http_api::a2a`) expose A2A Agent Card metadata and async Deep Research task execution (`submitted -> working -> completed|failed`) with `202 Accepted` polling and `status_update` / `artifact_update` SSE replay + live streaming.
- Streaming chat (`/v1/chat/completions`) and streaming deep research (`/v1/research/deep` with `stream: true`) use `TCP_NODELAY` SSE (`CancelOnDropStream` broadcasting `CancelSessionRequest` on disconnect) and must continue to emit typed JSON events (`progress` when 0 chunks trigger parametric fallback, `iteration_start`, `sub_query_dispatched`, `sub_query_completed`, `final_answer` carrying `total_latency_ms`, `ttft_ms`, `tokens_per_second`, `stage_hops`, `kv_quant_mode`, `parametric_fallback`, and `timeline_notice` for deep research) and a terminal `[DONE]` event. Deep research isolates each sub-agent on its own pruned slice (`isolate_sub_agent_sections`, `PlannerInput::new_isolated`), caps findings at `<= 250` tokens with `[filename#chunk]` citations (`finalize_distilled_finding`), and falls back cleanly to 0-chunk parametric synthesis via `PipelineFallbackAnswerer` / `OrchestratorPipelineAnswerer` without `"Context:\n"` prefixes or `422` errors.
- Incomplete pipeline coverage on `/v1/chat/completions` returns HTTP `503` naming the exact missing layer ranges (`[start..end]`).
- Chat prompt construction in `/v1/chat/completions` is tokenizer-driven: ChatML markers produce ChatML formatting, Llama 3 markers produce Llama 3 formatting, otherwise use plain role/content transcript formatting.
- ChatML marker tokens (`<|im_start|>`, `<|im_end|>`) must be encoded as single special token ids when ChatML mode is active (no literal subword splitting).
- Stop-token enforcement must be applied in both non-streaming and streaming paths using tokenizer-provided stop ids.
- When configured (`--api-key` or `HARMONY_API_KEY` / `--rate-limit-rpm`), bearer auth and per-client RPM limits must be enforced across `/v1/models`, `/v1/chat/completions`, `/v1/rag/query`, `/v1/research/deep`, and machine-readable `/v1/swarm/status` + `/metrics` requests with OpenAI-compatible `401`/`429` JSON errors.
- Error responses should preserve actionable context (include the underlying failure chain when available).
- `/metrics` should continue exposing `harmony_active_peers`, `harmony_verified_tokens_total`, `harmony_active_kv_sessions`, `harmony_tokens_per_second`, `harmony_peer_rtt_ms{peer_id=...}`, `harmony_requests_total`, `harmony_failovers_total`, `harmony_total_layers`, `harmony_model_info{model_id=...}`, `harmony_kv_compression_ratio`, `harmony_kv_saved_bytes`, `harmony_cache_hits_total{tier="exact|semantic|none"}`, `harmony_early_exits_total`, `harmony_last_early_exit_layer`, `harmony_adapter_info{adapter_id=...}`, `harmony_rag_route_peers_count`, `harmony_queue_requests_total{queue_tier="contributor|consumer"}`, `harmony_stage_forward_steps_total{peer_id=...,layer_range=...}`, `harmony_rag_silos`, `harmony_rag_indexed_documents`, and `harmony_rag_indexed_chunks`.
- `/v1/chat/completions` (`swarm_telemetry`), `/v1/rag/query`, `/v1/research/deep` (JSON + `final_answer` SSE), and `/v1/swarm/status` expose `cache_hit`, `early_exit_layer`, `active_adapter`, `rag_route_peers`, and `queue_tier`, matching `@harmony-sovereign/sdk` and `harmony-sovereign` Python SDK models.
- Any metrics name or label-cardinality change must be treated as a contract change and updated in `README.md`, `ARCHITECTURE.md`, and tests in the same patch.
- Browser requests with `Accept: text/html` to `/v1/swarm/status` or `/metrics` should render the dashboard HTML shell; API/scraper clients must still receive JSON and Prometheus text respectively.
- `?format=json` (`/v1/swarm/status`) and `?format=prom` (`/metrics`) force raw machine-readable payloads regardless of browser accept headers.

### Tokenizer Safety Rules (Do Not Relax)

- Any node that can participate in token-id generation/verification must advertise and match the swarm tokenizer fingerprint.
- Text-only runtimes that host no layers are exempt only when they truly do not exchange token ids.
- Tokenizer metadata (`chat_prompt_format`, `stop_token_ids`) is part of serve behavior and must stay consistent with tokenizer vocabulary detection logic.
- Registration and routing changes must preserve this invariant to avoid silent token corruption.

### Routing and Discovery Invariants

- `client`, `serve`, and model-less `hybrid` nodes may run with unknown `total_layers` (`0`), inspect sibling `config.json` (`num_hidden_layers`) beside `--tokenizer-path`, and dynamically adopt a consistent value via `PeerRegistry::adopt_or_verify_total_layers` from peer registrations; conflicting advertised totals are rejected.
- LAN discovery beacons are dial hints only: peers must still be connected with pinned identity and admitted only after authenticated registration.
- Tensor pipeline selection for equivalent layer slices must prefer healthy peers, then lower RTT, then lower active-session load.
- `/v1/swarm/status` should continue exposing per-peer RTT telemetry and verified-token credits when available.

### Work Accounting and KV Reuse Invariants

- Completed verification rounds should emit Ed25519-signed `WorkReceipt` records and credit `verified_tokens` to the corresponding peer.
- When `--audit-log-path` is configured, each signed receipt should also be appended as canonical JSONL with signature/public-key fields sufficient for offline verification.
- Multi-turn chat should attempt KV prefix reuse when a request extends a known token prefix, and fall back cleanly to a fresh session when reuse cannot be applied.
- `SwarmClient` allocates monotonic `DraftId` values across multi-turn calls; `DraftReplyDeduplicator` keys cached replies by `(SessionId, DraftId, sequence_offset)` and `KvCacheManager::settle_draft_idempotent` guarantees duplicate `ForwardRequest` / `DiscoDraftRequest` / `DiscoCommitRequest` retries never double-advance or corrupt KV state.
- Audit JSONL writes should be append-only and resilient to partial failures (log + continue, never panic on write path).

### Benchmark Invariants

- `harmony bench --prompts <N> --max-tokens <T>` should produce deterministic summary + JSON report output for a fixed seed/config.
- If benchmark mode starts without bootstrap peers, it should automatically launch a local 2-stage mock swarm for reproducible baseline runs.
- `bench` output schema changes are breaking and must be reflected in docs and tests together.

### Kubernetes Template Invariants

- `deploy/k8s/kustomization.yaml` remains the canonical deployment entrypoint.
- `kubectl apply -k deploy/k8s/` should work with repository-shipped templates.
- Secret and allowlist templates must stay aligned with runtime flags (`--cluster-secret-file`, `--allowed-peers-file`).

### Candle Sharded Weights Invariants

- For safetensors directories with `model.safetensors.index.json`, stage loading must resolve only shards needed for the local layer range.
- Missing shards outside the node's owned layer slice should not block startup for that slice.

### Open-Core Licensing, SDKs, MCP & Deployment Stack Invariants

- **Open-Core License Boundary**: Never introduce AGPL-3.0 dependencies into Apache-2.0 packages (`crates/protocol`, `crates/harmony-node`, `sdks/typescript`, `sdks/python`, `sdks/mcp-server`, `examples/`). Keep `LICENSE-AGPL`, `LICENSE-APACHE` copies, `CLA.md`, and `COMMERCIAL.md` intact (`governance_licensing` test).
- **SDK Parity & Zero-Dep TS Contract**: `@harmony-sovereign/sdk` must keep zero runtime `dependencies` in `sdks/typescript/package.json` (Web Crypto `Ed25519` + native `fetch`). Any gateway payload change on `/v1/rag/query`, `/v1/research/deep`, `/v1/swarm/status`, `/metrics`, or `WorkReceipt` JSONL must update `@harmony-sovereign/sdk`, `harmony-sovereign` (Python), and `sdks/test-vectors/work_receipt_vectors.json` in the same change.
- **MCP Server Contract**: `@harmony-sovereign/mcp-server` must keep tool definitions (`swarm_search_knowledge`, `swarm_deep_research`, `rag_ingest_document`, `rag_list_documents`, `rag_delete_document`) transport-agnostic across `stdio` and Streamable HTTP (`/mcp`), returning `{ isError: true }` on recoverable gateway errors.
- **Docker Compose & CI/Release Contract**: `docker-compose.yml`, `deploy/compose/docker-compose.gpu.yml`, and `examples/open-webui/docker-compose.override.yml` must pass `docker compose config --quiet`, and `.github/workflows/ci.yml` + `.github/workflows/release.yml` must stay aligned with workspace build/test commands.

### Test and Harness Expectations

- For deterministic speculative-verification tests, verifier mocks must return correction tokens (use the reference-target mock mode when appropriate).
- Keep focused integration suites healthy before full workspace gates:
  - `candle_swarm`
  - `qwen_inference_quality`
  - `http_chat_swarm`
  - `federated_rag_swarm`
  - `gateway_sdk_contracts`
  - `tokenizer_swarm`
  - `turboquant_wan_qol_swarm`
  - `lora_and_pd_swarm`
  - `harmony-node` (`embedded_contributor_integration`)

### Agent Coordination Alignment

- Follow `AGENTS.md` role boundaries for review, test generation, architecture evolution, and performance tuning.
- When code changes alter behavior assumptions, update:
  1. `ARCHITECTURE.md` (system behavior)
  2. `README.md` (user-facing commands/contracts)
  3. `.github/copilot-instructions.md` (agent constraints)
  4. `AGENTS.md` (cross-agent workflow expectations), if role guidance is affected.
