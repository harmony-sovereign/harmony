# Harmony Sovereign — System Architecture & Protocol Specification

## Executive Summary & Design Philosophy

This system architects a **network-first distributed inference and federated RAG platform** where consumer-grade devices (residential PCs, laptops, edge servers) collectively contribute compute (RAM, VRAM, storage) to run large language models and privacy-preserving knowledge retrieval without central coordination.

**Design Principle**: Treat **residential WAN latency and bandwidth** (not raw FLOPS) as the primary physical constraint. Every architectural layer—from P2P transport to speculative decoding to quantization—targets sustained throughput over wide-area hops rather than local cluster perfection.

---

## Core Requirements & Targets

### 1. Hardware Heterogeneity

- **GPU Support**: NVIDIA CUDA, Apple Metal (Unified Memory), AMD ROCm
- **CPU Fallback**: Serialized `llama.cpp` for inference on CPU-only peers
- **Memory Diversity**: Nodes range from 4 GB (edge) to 48+ GB (desktop) RAM; dynamic layer assignment ensures small nodes hold quantized layers, large nodes hold unquantized key layers

### 2. Churn & Failover

- **High Node Churn Tolerance**: Graceful failover within **< 1.5 seconds** without dropping active inference sessions
- **Warm Standbys**: Each active layer slice has shadow replica ready to take over
- **KV Cache Reconstruction**: Lost cache state reconstructed from prior activation history via deterministic replay

### 3. Privacy & Zero-Trust

- **Local-First Storage**: All documents chunked, embedded, and stored locally on contributor nodes
- **End-to-End Encryption**: IPFS payloads encrypted at rest; queries transmitted as semantic fingerprints (LSH hashes), not raw embeddings
- **Quantized Activations**: Layer outputs never transmitted as FP32; always INT8/INT4 block-scaled to prevent plaintext inference leakage
- **No Central Authority**: Peer discovery via Kademlia DHT; no metadata aggregation server

### 4. Performance SLOs

- **Throughput**: ≥ **15–20 tokens/sec** sustained over residential WAN (50–150 ms RTT hops)
- **Time-to-First-Token (TTFT)**: **< 2.0 seconds** from query to first token output
- **Context Retrieval Latency**: Top-k document retrieval **< 500 ms** across federated peers
- **Network Payload Reduction**: ≥ **70% compression** via INT8 activation quantization

---

## High-Level System Architecture Diagram

```mermaid
flowchart TB
    subgraph Entry["Client & Gateway Entry Layer (node-daemon / SDKs / MCP)"]
        REQ["User / Agent Request<br/>(OpenAI /v1/chat/completions · /v1/rag/* · /v1/research/deep · /v1/a2a/*)"]
        CACHE["3-Tier Gateway Cache<br/>(BLAKE3 Exact + TurboQuant QJL Semantic + Singleflight)"]
        EMBED["Query Embedder & LSH / Bloom Sketcher"]
        DRAFT["DISCO Progressive Speculator<br/>(Gamma = 2..8 + Pushdown JSON Grammar Masker)"]
        REQ --> CACHE
        CACHE --> EMBED
        CACHE --> DRAFT
    end

    subgraph L1["Layer 1: Control Plane (crates/control-plane)"]
        QUIC["Mutual-TLS 1.3 QUIC Mesh (quinn, BBR, MTU 9000, Linux SO_BUSY_POLL)"]
        REG["PeerRegistry & Gossip Directory<br/>(BLAKE3 Admission + Dynamic Peer Allowlist + DNS/LAN Seeds)"]
        ROUTE["Queue-Aware Path Solver + KVCompass Stage-0 Affinity + Asymmetric P/D Scheduler"]
        QUIC --> REG --> ROUTE
    end

    subgraph L2["Layer 2: Knowledge Plane — Federated RAG (crates/knowledge-plane)"]
        INGEST["Multi-Modal Extraction & Structural Enrichment<br/>(Text / Code / CSV / JSON / Pure-Rust PDF / Media)"]
        STORE["LocalVectorStore (.harmony/index.bin)<br/>(Tantivy BM25 + TurboQuant 3.5-bit + Zstd + BLAKE3 Dedup)"]
        RAGROUTE["RAGRoute Silo Pruning (LSH Hamming + QJL Inner Product + 2048-bit Bloom)<br/>+ Hybrid RRF (k = 60) + Reranker + U-Curve Anti-Context-Rot"]
        INGEST --> STORE --> RAGROUTE
    end

    subgraph L3["Layer 3: Compute & Inference Swarm (crates/compute-plane)"]
        SLICE["Sequential Layer-Sliced Pipeline<br/>(Stage 0 [0..14) -> Stage 1 [14..28) + Elastic Live Slice Split)"]
        KV["TurboQuant PrefixKvCache (~4.8x RAM Savings)<br/>+ Hot-Swappable Safetensors LoRA/DoRA + Confidence-Gated Early Exit"]
        ASWT["Zero-Copy ASWT v1 Binary Activation Framing<br/>(f16 / bf16 / Int8PerToken / HadamardInt4 over QUIC)"]
        SLICE --> KV --> ASWT
    end

    subgraph L4["Layer 4: Verification, Governance & Accounting (latency-engine + node-daemon)"]
        VERIFY["Terminal Fused DISCO Verification & Idempotent KV Settlement"]
        AUDIT["Risk-Adaptive History-Primed Shadow AuditLane & Quarantine"]
        RECEIPT["Tit-for-Tat Contributor Priority Queue + Ed25519 Signed WorkReceipt JSONL"]
        VERIFY --> AUDIT --> RECEIPT
    end

    EMBED --> L1
    DRAFT --> L1
    L1 --> L2
    L2 --> L3
    L1 --> L3
    L3 --> L4
    L4 -->|"SSE Stream / Verified JSON + Telemetry"| REQ
```

## Workspace Dependency Graph & Repository Structure

All workspace crates enforce strict unidirectional dependencies (see `.github/copilot-instructions.md` for full license and allowed-dependency matrices):

```mermaid
flowchart TD
    subgraph External["External Applications & Agent Clients (Apache-2.0)"]
        MCP["@harmony-sovereign/mcp-server<br/>(sdks/mcp-server)"]
        TS["@harmony-sovereign/sdk<br/>(sdks/typescript)"]
        PY["harmony-sovereign<br/>(sdks/python)"]
        EX["Drop-In Integrations<br/>(examples/openai-* · open-webui · litellm)"]
    end

    subgraph Binaries["Runtime & Embeddable Node Crates"]
        ND["node-daemon (bin: harmony)<br/>[AGPL-3.0-only + Commercial]"]
        WEB["@harmony-sovereign/web-ui<br/>(crates/node-daemon/web -> embedded assets)"]
        HN["harmony-node<br/>[Apache-2.0 Embeddable Contributor SDK]"]
    end

    subgraph Planes["Decoupled Core Planes"]
        CP["control-plane<br/>(QUIC mTLS · Registry · Admission · P2P Shards)"]
        KP["knowledge-plane<br/>(Modality · Tantivy BM25 · TurboQuant · RAGRoute)"]
        CMP["compute-plane<br/>(CandleSliceBackend · DISCO · LoRA · Grammar)"]
        LE["latency-engine<br/>(Path Solver · KVCompass · P/D · Quantizer · Audit)"]
    end

    PROTO["protocol<br/>(Wire Types · ASWT Binary Framing · TurboQuant · WorkReceipt)<br/>[Zero Internal Workspace Dependencies]"]

    MCP --> TS
    TS & PY & EX -->|"HTTP / SSE / JSONL (/v1/*, /metrics)"| ND
    WEB -.->|"esbuild bundle"| ND

    ND --> CP & KP & CMP & LE & PROTO
    HN --> CP & KP & PROTO
    CP & KP & CMP & LE --> PROTO
```

- `crates/protocol/src/`: wire types (`activation.rs`, `types.rs`, `messages.rs`, `serialization.rs`, `traits.rs`, `error.rs`) and `turboquant/` (`mod.rs`, `math.rs`, `codebook.rs`, `codec.rs`, `hadamard_int4.rs`).
- `crates/control-plane/src/`: `discovery.rs`, `router.rs`, `transport/` (`mod.rs`, `socket.rs`, `tls.rs`, `sim.rs`), `registry/` (`mod.rs`, `planner.rs`), `network/` (`mod.rs`, `admission.rs`, `lan_dns.rs`, `handler.rs`, `rtt_receipts.rs`).
- `crates/knowledge-plane/src/`: `bm25.rs`, `chunker.rs`, `embedding.rs`, `enrich.rs`, `local_store.rs`, `lsh.rs`, `rag_route.rs`, `rerank.rs`, `retriever.rs`, `store.rs`.
- `crates/compute-plane/src/`: `bridge_backend.rs`, `cache.rs`, `engine.rs`, `llama_backend.rs`, `lora.rs`, `speculation.rs`, `tokenizer.rs`, `turboquant.rs`, `wire_codec.rs`, and `candle_backend/` (`mod.rs`, `config.rs`, `weights.rs`, `model.rs`, `kv_state.rs`, `verify.rs`, `drafter.rs`).
- `crates/latency-engine/src/`: `audit.rs`, `kv_compass.rs`, `path_solver.rs`, `pd_scheduler.rs`, `prefill.rs`, `quantizer.rs`, `speculative.rs`, plus `benches/quantize.rs`.
- `crates/harmony-node/`: `src/lib.rs`, `examples/embedded_knowledge_node.rs`, `tests/embedded_contributor_integration.rs`.
- `crates/node-daemon/`: `src/` (`cli.rs`, `profiler.rs`, `handler.rs`, `disco_settlement.rs`, `hf_fetch.rs`, `lora_sync.rs`, `rag.rs`, `audit.rs`, `audit_log.rs`, `rlm_planner.rs`, `rlm_dispatch.rs`, `client/`, `http_api/` including `web_assets.rs`, `orchestrator/`), `web/` (`shared/`, `chat/`, `dashboard/`), and integration suites in `tests/`.
- `sdks/` (`typescript/`, `python/`, `mcp-server/`, `test-vectors/`), `deploy/` (`compose/`, `grafana/`, `k8s/`, `scripts/tune-host-network.sh`), `examples/` (`openai-python/`, `openai-typescript/`, `open-webui/`, `litellm/`), and `.github/workflows/` (`ci.yml`, `release.yml`).

---

## Detailed Design: Three Decoupled Planes

### Layer 1: Control Plane

**Responsibility**: Peer discovery, capability advertisement, pipeline path selection, and health monitoring.

**Implementation**:

- **Transport**: `libp2p` over QUIC (UDP-based, NAT-traversal friendly, connection multiplexing)
  - 0-RTT resumption for warm reconnects
  - Stream prioritization for control messages over data
  - **DHT**: Kademlia (libp2p standard) with extended peer records

  ```rust
  struct PeerCapability {
    peer_id: PeerId,
    available_ram_mb: u32,
    available_vram_mb: u32,
    compute_score: f32,  // GPU benchmark or CPU cores
    rtt_bucket_ms: u16,  // latency to query peer
    layer_range: (u16, u16),  // [start..end) layers this peer holds
    quantization_capable: bool,
    uptime_pct: f32,
  }
  ```

- **Protocols**:
  - **Identify**: Exchange peer info (addresses, protocols supported)
  - **Ping**: RTT measurement every 30 seconds
  - **AutoNAT**: Detect NAT status (relayed vs. public)
  - **Kademlia DHT**: Publish peer capabilities with 1-hour TTL; refresh at 55 min

**Geo-Aware Pipeline Routing**:

1. Query target model metadata: `total_layers`, `layer_dim`
2. Greedy selection: pick peers covering `[0..total_layers)` sorted by RTT
3. Prefer collocated clusters (same /24 subnet) but fall back to WAN
4. Reserve 1–2 warm-standby peers per layer span for instant failover

---

### Layer 2: Knowledge Plane (Federated RAG)

**Responsibility**: Document storage, embedding, and privacy-preserving retrieval across peer network.

**Local Per-Node**:

- **Chunking**: Fixed 512-token windows with 50-token overlap; store as `(text, metadata)`
- **Embedding Generation**: Off-line or low-priority inference using `nomic-embed-text` (768-dim) or `bge-m3` (1024-dim)
- **Vector Store**: Embedded `LanceDB` (Apache Arrow) with indices:
  - Flat index for small collections (<100k vectors)
  - IVF (Inverted File) for larger collections
  - In-memory pin to avoid page faults during query
- **LSH Hashing**: Project embeddings into K LSH bits; use as DHT routing key

  ```rust
  struct LshCentroidRecord {
    centroid_hash: u64,  // LSH fingerprint (K bits packed)
    peer_id: PeerId,
    chunk_cids: Vec<Cid>,  // IPFS content hashes
    embedding_dim: u16,
    num_chunks: u32,
  }
  ```

**Federated Top-k Retrieval**:

1. Client query → embedding → LSH hash
2. DHT lookup: find all peers with similar LSH centroid
3. Parallel RPC to each peer: `fetch_top_k(query_embedding, k=5)`
4. Merge & re-rank by similarity
5. Stream encrypted chunk payloads via IPFS or direct peer

**Privacy**:

- Queries transmitted as LSH hashes (lossy fingerprints), not raw embeddings
- Document payloads encrypted at rest on peer nodes
- IPFS CID resolution over encrypted tunnel (libp2p crypto)
- No aggregation of query patterns at central server

---

### Layer 3: Compute & Inference Swarm

**Responsibility**: Partitioned transformer execution with fault tolerance and speculative verification.

**Layer Partitioning Strategy**:

- Model with `N` total layers distributed across `P` peers
- Peer assignment: `layer_range = [start, end)` where `sum of ranges = [0, N)`
- Example for Llama-7B (32 layers) across 4 peers:
  - Peer A: `[0, 8)`
  - Peer B: `[8, 16)`
  - Peer C: `[16, 24)`
  - Peer D: `[24, 32)`

**Distributed KV Cache**:

- Session-keyed ring buffer tracking `(seq_id, offset, key_states, value_states)`
- Offset increments with each new token; on eviction, old offsets are dropped
- On peer failover, shadow replica has cache pre-synced
- Ring buffer size configurable per peer based on available VRAM

**Activation Flow**:

```mermaid
sequenceDiagram
    autonumber
    participant GW as Gateway (SwarmClient)
    participant S0 as Stage 0 Worker [0..8)
    participant S1 as Stage 1 Worker [8..16)
    participant S2 as Terminal Stage [16..24)

    GW->>S0: ForwardRequestBin (tag 51, TokenIds [anchor + draft_1..K], DraftId, remaining_hops)
    Note over S0: Embed tokens + causal forward [0..8)<br/>Stage uncommitted KV at offset p
    S0->>S1: ForwardRequestBin (ASWT v1 f16 / bf16 / int8 hidden states)
    Note over S1: Dequantize in wire_codec + forward [8..16)<br/>Optional SoftmaxMarginEarlyExitGate check
    S1->>S2: ForwardRequestBin (ASWT v1 quantized hidden states)
    Note over S2: Forward [16..24) + final_norm + lm_head<br/>Fused DISCO verify (accepted = a, next token)
    S2-->>S1: ForwardResponseBin (tag 52, VerificationResult, empty tensor payload)
    S1-->>S0: ForwardResponseBin (relay along chained stream)
    S0-->>GW: ForwardResponseBin (accepted_count = a, correction_or_bonus_token)
    GW->>S0: DiscoCommitRequest (tag 34, settle KV to p + 1 + a)
    GW->>S1: DiscoCommitRequest (tag 34, settle KV to p + 1 + a)
    GW->>S2: DiscoCommitRequest (tag 34, settle KV to p + 1 + a)
```

**Fault Tolerance**:

- Shadow replica (standby) receives same activations as primary
- If primary fails, shadow immediately becomes active
- State recovery: reconstruct lost activations from prior tokens (deterministic)
- Timeout for each layer: **500 ms** (ping if stalled, then failover)

**Inference Engine Trait**:

```rust
#[async_trait]
pub trait InferenceEngine: Send + Sync {
  async fn load_layer_slice(&mut self, start: u16, end: u16) -> Result<()>;
  async fn forward_activations(
    &mut self,
    activations: TensorPayload,
    session_id: SessionId,
  ) -> Result<TensorPayload>;
  async fn verify_speculative_batch(
    &mut self,
    draft_tokens: Vec<u32>,
    activations: TensorPayload,
    session_id: SessionId,
  ) -> Result<VerificationResult>;
  async fn evict_kv_cache(&mut self, session_id: SessionId, before_offset: u32) -> Result<()>;
}
```

---

### Layer 4: Verification & Incentives (Phase 4)

**Speculative Verification**:

- Client drafts `K=5..10` tokens using local SLM (1B–3B model)
- Sends all K candidates + prefix in single QUIC frame to target pipeline
- Target peer verifies: "which of these K tokens would layer 0 have produced?"
- Partial acceptance: if token j is wrong, truncate to j-1 and resume
- Reduces network round-trips by **3×–5×** compared to 1-token-at-a-time

**Fraud-Proof Sampling**:

- Random sampling: 5% of inference batches → re-compute on second peer
- Compare outputs; if mismatch → penalize dishonest peer (Phase 4)
- Low overhead; probabilistic guarantees

**Incentive Layer** (Optional; Phase 4+):

- Track per-peer: compute cycles, storage hosted, uptime, latency, error rates
- Reputation score: weighted average of historical accuracy
- Token rewards: settle with on-chain contract or local ledger
- Sybil resistance: require stake or proof-of-work for new peers

---

## Latency Mitigation Engine (Critical Path)

### Challenge

Over residential WAN (50–150 ms RTT), naïve 1-token-at-a-time generation achieves only **2–5 tokens/sec**. The bottleneck is the round-trip, not compute.

### Solution: Speculative Decoding + Compression + Pipelining

#### 1. Speculative Decoding over WAN

**Concept**: Local draft model generates K candidate tokens in parallel; network sends the full batch in one RTT.

**Sequence**:

1. Client holds SLM (1B–3B Llama) with prefix cache
2. SLM samples K=5 candidate tokens (500 ms, local only)
3. Encode all K in single protobuf: `SpeculativeBatch { tokens: [t1, t2, t3, t4, t5], sequence_id: 42 }`
4. Send to pipeline peer A (< 10 ms)
5. Peer A validates: computes layer [0..8] on all K in one pass (100 ms wall-clock; compute parallelized)
6. Result: "tokens [1, 2, 3] accepted, token 4 rejected" (1 RTT vs. 5 RTTs)
7. Client: truncate draft cache, resume from token 3+

**Expected Speedup**: 3× to 5× reduction in network round-trips.

**Throughput Impact**:

- Speculative generation: 500 ms local SLM for K=5
- Network latency: 150 ms RTT for batch
- Validation: 100 ms in pipeline
- Total: 750 ms for 5 tokens → **6.7 tokens/sec local** (before remote validation hits critical path)
- With pipelining (next token draft while remote validates): **15–20 tokens/sec** sustained ✓

#### 2. Activation Compression (Block-Scaled INT8/INT4)

**Problem**: Transformer activations (FP32 or FP16) produce 4–8 GB/sec bandwidth over QUIC when streaming to next layer.

**Solution**: Dynamic block-scaled quantization

- Split each tensor into blocks (e.g., 128 elements per block)
- Compute per-block scale factor `s = max_abs_val / 127`
- Quantize: `q_i = round(a_i / s)`
- Transmit: `[s_0, q_0..q_127, s_1, q_128..q_255, ...]` (dtype: `[f32, i8, i8, ...]`)
- Dequant on remote: `a_i = q_i * s` (1–2 μs per element in GPU kernel)

**Compression**:

- FP32 → INT8: 4× compression
- FP16 → INT8: 2× compression
- Activation shape example: `[batch=1, seq_len=512, hidden=4096]` over layer boundary
  - FP32: 8 MB
  - INT8: 2 MB (75% reduction)

**Accuracy Loss**: < 0.5% perplexity increase (empirically validated in later phases).

#### 3. Asynchronous Context Prefilling

**Problem**: Long context (8k–16k tokens) requires serial prefill before entering decode loop.

**Solution**: Chunked parallel prefill

- Split context into K chunks, assign to available peers in parallel
- Prefill each chunk independently; merge KV cache states
- Begin token generation while tail chunks still prefilling

**Timeline (Wavefront Micro-Batch Prefill Overlap — `AsyncPrefillScheduler::plan_wavefront_steps`)**:

```mermaid
gantt
    title Wavefront Micro-Batch Prefill Across 3 Pipeline Stages (12k Context = 3 x 4k Chunks)
    dateFormat X
    axisFormat %s ms

    section Stage 0 [0..10)
    Chunk 0 [0..4k)   :s0c0, 0, 100
    Chunk 1 [4k..8k)  :s0c1, 100, 200
    Chunk 2 [8k..12k) :s0c2, 200, 300

    section Stage 1 [10..20)
    Chunk 0 [0..4k)   :s1c0, 100, 200
    Chunk 1 [4k..8k)  :s1c1, 200, 300
    Chunk 2 [8k..12k) :s1c2, 300, 400

    section Stage 2 [20..30)
    Chunk 0 [0..4k)   :s2c0, 200, 300
    Chunk 1 [4k..8k)  :s2c1, 300, 400
    Chunk 2 [8k..12k) :s2c2, 400, 500

    section Decode Loop
    DISCO Speculative Decode Starts :milestone, m1, 500, 0
```

Result: **~50% reduction** in multi-stage prefill wall-clock latency compared to serial whole-prompt forwarding while strictly preserving per-stage causal `sequence_offset` ordering.

---

## Implementation Status (what the code does today)

**Transport.** Phases 1-3 use `quinn` directly rather than `libp2p`: each node generates an
ephemeral self-signed certificate, `PeerId = SHA-256(certificate)`, and both sides authenticate
with mutual TLS 1.3 (any certificate is accepted, but the handshake signature must verify, so a
peer must hold the key behind its identity). Dialing `peer_id@host:port` pins the identity; a
bare `host:port` is trust-on-first-use. libp2p returns with the Kademlia DHT. When two peers dial
each other at once both sides keep the connection dialed by the smaller peer id, so they converge
on one link instead of closing each other's. `TransportConfig::wan_profile()` configures BBR
congestion control, `8 MiB` per-stream / `32 MiB` per-connection receive windows, `10 ms` default `initial_rtt`, overlay-safe DPLPMTUD via `--mtu-profile <lan|wifi|vpn-overlay>` (`Lan = 1452`, `Wifi = 1360`, `VpnOverlay = 1280`, blackhole floor `1200`), and Wi-Fi-tolerant `5000 ms` idle timeout (`1000 ms` keep-alive), while `PriorityStreamPools` (`StreamClass::{Control = 100, Activation = 10, BulkTransfer = 0}`) isolates control RPCs from bulk prefill/shard transfers via `quinn::SendStream::set_priority`. `QuicTransport::peer_link_stats()` samples `quinn::Connection::stats()` every 500ms into `PeerPathSnapshot` (`rtt_ms`, `jitter_ms`, `loss_rate`, `retransmit_rate`, `congestion_events`, `current_mtu`, `estimated_bw_mbps`), feeding `LinkQualityEstimator`, offload-aware `CandidateStageNode` scoring, and `PinnedRouteCache` (`10s` anti-flap dwell/cooldown hysteresis). `TransportFaultClass` separates `TransientTransport` (bounded `[40ms, 100ms, 220ms]` jittered retries preserving `SessionId` and KV caches), `CodecMismatch` (per-peer `fp16` downgrade with zero KV eviction), and `HardStageFailure`. `transport::socket::bind_tuned_udp_socket` constructs UDP sockets via `socket2`, negotiating `16 MiB` `SO_RCVBUF` / `SO_SNDBUF` with progressive fallback (`8/4/2/1 MiB`), warning once if the OS caps buffers below target (pointing to `deploy/scripts/tune-host-network.sh`), and applying Linux-only `SO_BUSY_POLL` (`--udp-busy-poll-us`, default `50`, gracefully ignoring `EPERM`/`EACCES` in unprivileged containers).

**Model Loading & Hybrid VRAM/RAM Offload (`compute-plane`).** `ModelFormatLoader` and `ModelMemoryProfile` (`SafetensorsSharded`, `GgufSingle`, `GgufSharded`) replace FP32 `estimated_layer_mb()` sizing with format-accurate quantization profiles; `SafeGgufHeaderParser` enforces header/tensor/KV/string/array bounds and checked non-overlapping extents before `memmap2` or `candle_core` allocation; `GgufSharded` caches `Arc<memmap2::Mmap>` per shard and performs on-demand `token_embd.weight` row lookup; and `SafetensorsWeights::load` retains native `F16`/`BF16` on CUDA. `compute_layer_offload_plan` (`LayerOffloadPlan`) pins hot prefix layers in GPU VRAM (`--vram-budget-mb`, `--kv-vram-reserve-mb`) and stages overflow layers + cold `TurboQuant` KV blocks in host RAM (`--ram-offload-mb`) using `OffloadBufferPool` (`DEFAULT_STAGING_RING_SLOTS = 2` ping-pong H2D DMA ring overlapped with chunked prefill QUIC writes).

**Wire format (version 5).** One request/response per QUIC bidirectional stream:
`[len u32 BE][version u8][type u8][bincode payload]`, fixed-width little-endian, 64 MiB cap. Hot-path activation RPCs (`ForwardRequestBin = 51`, `ForwardResponseBin = 52`, `VerifyBatchRequestBin = 53`) use a detached control + raw binary frame layout: `[len u32 BE][5][tag][ctrl_len u32 LE][compact bincode control][40-byte LE ActivationHeader ("ASWT", v1)][raw tensor Bytes]`, transmitted via scatter/gather `quinn::SendStream::write_all_chunks` (`encode_frame_chunks`) and zero-copy sliced (`decode_frame_body_bytes` / `Bytes::slice`) on receipt. `TensorPayload.data` is backed by `bytes::Bytes` (`O(1)` clone and `Bytes::from_owner` on little-endian targets), and `PeerCapability` carries `#[serde(default)]` `activation_wire_version: u8` (`1`). Byte offset `7` of `ActivationHeader` carries `flags: u8` (`FLAG_QUANT_INT8 = 0x02` for interleaved per-token symmetric INT8 rows `[f32 scale LE][i8; H]`; `0x00` for `Fp16Codec` or legacy v1 planar `Int8PerToken` frames decoded transparently at `decode_binary_activation_parts`). Modular codecs sit behind `protocol::ActivationCodec` (`Fp16Codec`, `Int8PerTokenCodec`) and `compute_plane::candle_bridge`, governed by `protocol::WireQuantMode` (`DEFAULT_WIRE_QUANT = WireQuantMode::Fp16`, overridable via `--wire-quant <fp16|aswt-int8|int8|auto>` / `HARMONY_WIRE_QUANT` / `config.toml`) and negotiated per hop via `protocol::negotiate_hop_wire_dtype` with automatic `fp16` fallback when a downstream peer has `activation_wire_version < 1` or `!quantization_capable`. Outbound compression and fallback stats are tracked lock-free by `AswtWireTelemetry` and exposed via `/v1/swarm/status` (`activation_wire`) and `/metrics` (`harmony_aswt_bytes_sent_raw_total`, `harmony_aswt_bytes_sent_wire_total`, `harmony_aswt_frames_int8_total`, `harmony_aswt_frames_fp16_total`, `harmony_aswt_fp16_fallbacks_total`). Per-stage compute vs. network RTT telemetry (`StageHopTelemetry`) is carried backward-compatibly in `ForwardResponseBin` without bumping `WIRE_VERSION = 5`, and surfaced in `/metrics` (`harmony_stage_compute_seconds_total`, `harmony_stage_network_rtt_seconds_total`, `harmony_pipeline_cross_host_hops`), SSE `swarm_telemetry` + OpenAI `usage` final chunks, and `X-Harmony-Cache: HIT|MISS` response headers. Hardware-aware layer placement (`HardwareAwarePlanner`) and two-tier path solving (`SpilloverPolicy::GpuPreferred` default, `AllowCpuHotPath`, `GpuOnly`) keep co-located GPUs (e.g., `GTX 1660` `[0, 12)` + `GTX 1070` `[12, 28)`) on the active hot path while retaining CPU-only workers as warm failover standbys and automatically spilling over on multi-laptop or oversized-model clusters.
Messages: `PeerRegister` (`1`, carrying optional `#[serde(default)]` `kv_prefix_bloom: Vec<u64>` and `kv_block_tokens: u16`), `RegisterAck` (`2`), `PeerHeartbeat` (`3`, carrying optional `#[serde(default)]` `kv_prefix_bloom: Vec<u64>` and `kv_block_tokens: u16`), `Ping` (`4`),
`Pong` (`5`), `ClaimLayersRequest` (`6`), `ClaimLayersResponse` (`7`), `PeerDirectorySync` (`8`),
`PublishCentroids` (`9`, carrying optional `TurboQuantVector` `centroid_sketches` and `#[serde(default)]` `token_bloom_filter: Vec<u64>` bounded `<= 64` words by `control-plane`),
`ForwardRequest` (`16`), `ForwardResponse` (`17`), `VerifyBatchRequest` (`18`),
`VerifyBatchResponse` (`19`), `EvictCacheRequest` (`20`), `Ack` (`21`),
`RagQueryRequest` (`24`, carrying optional `#[serde(default)]` `query_text: Option<String>`), `RagQueryResponse` (`25`), `SubQueryRequest` (`26`),
`SubQueryResponse` (`27`), `CancelSessionRequest` (`28`), `ExportKvSnapshotRequest` (`29`),
`ExportKvSnapshotResponse` (`30`), `ImportKvSnapshotRequest` (`31`), `DiscoDraftRequest` (`32`),
`DiscoVerifyResponse` (`33`), `DiscoCommitRequest` (`34`), `AdapterManifestRequest` (`35`),
`AdapterManifestResponse` (`36`), `AdapterChunkRequest` (`37`), `AdapterChunkResponse` (`38`),
`ShardManifestRequest` (`39`), `ShardManifestResponse` (`40`), `ShardChunkRequest` (`41`),
`ShardChunkResponse` (`42`), `RagIngestRequest`/`Response` (`43`..`44`), `RagDocListRequest`/`Response` (`45`..`46`), `RagDocDeleteRequest`/`Response` (`47`..`48`), `SplitSliceRequest` (`49`), `SplitSliceResponse` (`50`), and `Error` (`255`).
`LoadMetrics` also carries `#[serde(default)]` `queue_depth`, `rolling_tok_per_sec`, `kv_compressed_bytes`, `kv_fp16_equiv_bytes`, `forward_steps_total`, and `tokens_processed_total` for queue-aware routing and cluster telemetry.
`TensorPayload` supports `Fp32`, `Fp16`, `Bf16`, `Int8PerToken` (interleaved `[f32 scale LE][i8; H]` per token row tagged with `FLAG_QUANT_INT8 = 0x02`, plus legacy `flags == 0x00` planar fallback), `Int8`, `Int4`, `HadamardInt4` (selected automatically on WAN hops with RTT `> 15 ms` for non-native stages when `--wire-dtype` is omitted), and `TokenIds`. On native `CandleSliceBackend` stages, `--wire-dtype <f16|bf16|int8|f32>` (`HARMONY_WIRE_DTYPE`, default `f16`) selects the non-terminal inter-stage wire representation and propagates via `ForwardRequest.wire_dtype`. `ForwardRequest` and `VerifyBatchRequest` also carry optional `repetition_penalty` and `penalty_tokens` for terminal-stage greedy verification, and
`ForwardRequest` additionally carries `#[serde(default)]` `draft_id: Option<DraftId>` and
`draft_probs: Vec<f32>` for idempotent DISCO settlement and scalar probability verification. Version 3 added `vocab_fingerprint` /
`answers_subqueries` to `PeerCapability`, `remaining_hops` to `ForwardRequest`, the sub-query pair
and `RpcErrorCode::RouteFailed`. Version 4 added `verify_draft_tokens` and `discard_output` to
`ForwardRequest`, `verification` to `ForwardResponse`, and `token_input` to `PeerCapability`
(fused verification and real-model stage input; see below). Version 5 adds `total_layers` and
`advertised_models` to `PeerCapability` for client-side model discovery and pipeline-size
inference, as well as `#[serde(default)]` `remaining_uncovered` and `layer_mem_mb` (plus `split_donor_peer` / `split_donor_retained` and `ClaimLayersRequest.allow_rebalance_split`) on
`ClaimLayersResponse` for post-claim uncovered-span diagnostics and live slice splitting. Nodes on different versions cannot talk.

**Peer exchange (mesh discovery).** One seed is enough. Registration replies carry the
responder's authoritative `self_record` plus its directory; heartbeat replies carry the directory
(`PeerDirectorySync`). Directory entries are *dial hints only*: a node dials the advertised
address with the advertised identity pinned, registers with the peer, and takes the peer's own
record. Gossip can therefore make a node dial an address but never inject a capability into its
routing table. Dialing is bounded (16 per sync, 128 mesh peers, 5 s per-peer backoff), skips
`ClientEdge` peers, and unspecified listen IPs are replaced by the observed remote IP. Liveness
comes from our own pings (successful ping refreshes the registry entry), heartbeats to every mesh
peer, and stale-entry eviction.

**Zero-config LAN bootstrap.** When enabled (`--lan-discovery`, default on local/private listen
addresses), each node broadcasts UDP beacons with `(peer_id, listen_port, wire_version,
vocab_fingerprint)`. Receivers only treat beacons as dial hints: they still establish QUIC with
the advertised `peer_id` pinned (TOFU identity checks stay intact), then require authenticated
registration before any routing entry is accepted.

**Cluster admission control.** When `--cluster-secret` (or `--cluster-secret-file` /
`HARMONY_CLUSTER_SECRET`) is configured, nodes attach keyed BLAKE3 admission tags to LAN beacons
and `PeerRegister` handshakes. The tag binds `peer_id`, wire version, tokenizer fingerprint,
timestamp, and nonce; invalid or missing tags are rejected before registry insertion.

**Enterprise peer allowlist.** `--allowed-peers` and `--allowed-peers-file` restrict swarm
membership to explicit approved peer identities. The allowlist file is reloaded dynamically, and
peers removed from the set are dropped from mesh routing.

**DNS seed discovery.** `--dns-seed` (repeatable) enables a 5-second background resolver loop for
headless-service A/AAAA records and SRV records (for example `_quic._udp.<service>`). Discovered
endpoints are deduplicated, dialed over QUIC, and admitted through identity/allowlist checks.

**Execution modes.** Every `PeerCapability` carries an `ExecutionMode`. `TensorSlice` peers chain
into a pipeline covering `0..total_layers`. `WholeModelToken` peers (llama-server, native GGUF)
register the full range, never appear in tensor chains or layer claims, and are chosen by a
load-balanced verifier selection (fewest active sessions, then RTT). A claim from a whole-model
worker returns the full range without consuming a tensor slice. Text-only runtimes (Ollama, LM
Studio) host no layers at all. For tensor routes with multiple peers serving the same slice,
`SwarmClient::wait_for_target` and `wait_for_target_for_prompt_guarded` bridge `PeerRegistry::healthy_infos()`
into `latency_engine::path_solver::solve_min_latency_pipeline` (falling back to `PipelineRouter::select_contiguous_dp`
for non-aligned overlaps) using `queue_aware_replica_score_ms` (`ewma_rtt_ms + queue_depth * ms_per_token`),
`PeerRegistry::effective_queue_depth` (`heartbeat.queue_depth.max(gateway_inflight)` tracked via RAII `InflightRouteGuard`
and worker `HandlerStats.in_flight_forwards` `InFlightGuard`), jitter penalties, and deterministic peer-id tie-breaks.

**Contributor layer onboarding & live slice splitting.** `PeerRegistry::recommend_layer_slice` chooses a contiguous slice
for new `TensorSlice` contributors by minimizing replication count first (uncovered layers are
preferred), then fitting the largest contiguous run that fits the node budget and `max_slice_layers`.
With `--layers auto` and `--kv-quant auto|turboquant`, RAM-constrained CPU workers apply a ~4.8×
TurboQuant capacity multiplier when sizing their slice. If a claim leaves layers uncovered,
`ClaimLayersResponse` reports `remaining_uncovered` and `layer_mem_mb` so the joining node logs
an actionable warning with the exact `[start..end]` gaps and minimum additional RAM (`turboquant`)
or VRAM/RAM (`fp16`) needed. With two equal contributors joining a
28-layer model, the first receives `0..14` and the second `14..28`. When `0..total_layers` is already
100% covered and `--rebalance-on-join=true` (default), `plan_overload_slice_split` (`control-plane::registry::rebalance`)
selects the highest-load healthy `TensorSlice` donor (`layer_count() >= 2`) and delegates its upper half
`[mid..end)`. `rebalance_handler` streams missing `.safetensors` shards via BLAKE3 P2P swarming (`--p2p-weights`),
loads `[mid..end)`, sends `SplitSliceRequest` (`49`) to the donor, and the donor migrates active `TurboQuant`
KV snapshots via `KvSessionSnapshot::slice_layers` + `ImportKvSnapshotRequest` (`31`), narrows in-place via
`InferenceEngine::narrow_layer_slice` without dropping active sessions, and broadcasts its updated registration
while `Client::recover` resumes `LayerMismatch` at the exact `sequence_offset`.

**Speculative decoding position protocol (DISCO + Progressive Lookahead).** `p` is the position of the last committed token
(its KV is not cached). A round forwards `[last_committed, draft_1..draft_K]` at offset `p`;
every stage requires its KV length to equal that offset. `ProgressiveSpeculationPolicy`
(`crates/compute-plane/src/speculation.rs`, `--specu-progressive=true`) starts at $\gamma = 2$ on
`round_index == 0` for minimal TTFT, scales lookahead up to `--specu-max-lookahead` (default `8`)
based on measured WAN RTT (`<= 15 ms` LAN caps at `4`, `<= 35 ms` at `6`, `> 35 ms` WAN up to `8`)
and rolling acceptance rate, and drops back to `2` when acceptance collapses (falling back to
`AdaptiveDraftController` when `--specu-progressive=false`, or fixed `1` when `--specu-draft-k 1`).
`CandleDrafter::with_min_draft_prob` (`--specu-min-draft-prob`, default `0.25`) halts drafting early
after at least 1 token whenever per-token confidence falls below threshold or cumulative confidence
drops below `0.10`, and `verify_disco_candidates` verifies candidates against scalar draft
probabilities without transmitting vocab logits. The verifier returns `a` accepted drafts plus its
own token at position `p+1+a` (correction, or bonus when `a == K`). The client commits `a+1` tokens
and settles every stage idempotently via `DiscoCommitRequest` (`KvCacheManager::settle_draft_idempotent`)
to length `p+1+a` when `a < K`. Monotonic per-client `DraftId` counters plus
`DraftReplyDeduplicator` (`crates/node-daemon/src/disco_settlement.rs`, keyed by
`(SessionId, DraftId, sequence_offset)`) make `ForwardRequest`, `DiscoDraftRequest`, and
`DiscoCommitRequest` retries idempotent across WAN packet loss and multi-turn KV prefix reuse.
Drafts come from a `DraftGenerator` (local SLM or the deterministic mock); a Gateway Speculation
Guard (`DraftGenerator::is_synthetic_mock`, `Orchestrator::should_clamp_synthetic_speculation`,
and `SwarmClient` clamping `gamma = 1` whenever a synthetic mock drafter targets `token_input`
workers) prevents unaligned mock drafts from proposing multi-token batches against real Candle or
whole-model workers. `SpeculativeCoordinator` tracks proposed / accepted / rejected tokens; long
prompts are split by
`AsyncPrefillScheduler` and prefilled chunk by chunk (when unchained across multiple stages and
chunks, `AsyncPrefillScheduler::plan_wavefront_steps` overlaps micro-batches in wavefront order
so `Stage s` processes `B+1` concurrently while `Stage s+1` processes `B`, preserving strict
per-stage `sequence_offset` ordering).

**Tokenizer consistency.** `--tokenizer-path` loads a HuggingFace `tokenizer.json` (pure-Rust
`tokenizers`); without it a byte-level tokenizer is used (ids 0-3 special, byte `b` = `4+b`).
Each layer-hosting or whole-model token node reports `vocab_fingerprint` (FNV-1a over the
id-sorted vocabulary), and `PeerRegistry::register` refuses registrations whose fingerprint differs
from the swarm's, because token ids are meaningless across vocabularies. Nodes that host no
layers report `0` and are exempt. The tokenizer also provides chat-format and stop-token metadata:
ChatML markers select ChatML prompt wrapping, Llama 3 markers select Llama 3 wrapping, and others
fall back to plain role/content transcripts. Serve-mode generation truncates output at tokenizer
stop ids in both streaming and non-streaming chat responses. `Orchestrator::build_client_config`
defaults `repetition_penalty` to `1.1` (matching `CandleDrafter` and `/v1/chat/completions`) and
populates `stop_tokens` from the active tokenizer, and `answer_query` unconditionally truncates at
stop ids. `--query` builds `Context:/Question:/Answer:` (omitting `"Context:\n"` when zero RAG
chunks match), fits it to 1024 tokens by dropping the lowest-ranked chunks, and
prints the decoded answer. The mock target emits printable ASCII byte tokens, so its output decodes
to valid but meaningless text.

**Serve/client model-size inference.** `client`, `serve`, and model-less bootstrap-connected
`hybrid` nodes can omit `--total-layers`: they inspect sibling `config.json` (`num_hidden_layers`)
next to `--tokenizer-path` when present, or start from `0` and dynamically adopt a consistent
value via `PeerRegistry::adopt_or_verify_total_layers` (propagated to `Orchestrator`,
`NodeHandler::set_total_layers`, and `InferenceEngine::set_total_layers_hint`); conflicting
advertisements are rejected.

`contribute` with `--candle-model` or `--hf-model` and no explicit `--layers` enables auto-layer
assignment by default.

**Serve status telemetry.** `GET /v1/swarm/status` includes peer-level `rtt_ms`, `listen_addr`, `host_ip`, `health_status`, `forward_steps`, `verified_tokens` credits derived from signed work receipts, cluster-aggregated `kv_quant_mode`/`kv_compression_ratio`/`kv_saved_bytes`, ordered `stages` (`StageHealth`), `rag_silos`/`indexed_documents`/`indexed_chunks`, governance indicators (`cluster_auth_enabled`, `api_auth_enabled`, `allowed_peers_count`, `audit_rate`), inferred total layers from peer advertisements, and `cache_hit`, `early_exit_layer`, `active_adapter`, `rag_route_peers`, and `queue_tier` (mirrored on `/v1/chat/completions`, `/v1/rag/query`, and `/v1/research/deep`, as well as `@harmony-sovereign/sdk` and `harmony-sovereign` Python SDK models).

**Prometheus telemetry endpoint.** `GET /metrics` exports OpenMetrics/Prometheus text for `harmony_active_peers`, `harmony_verified_tokens_total`, `harmony_active_kv_sessions`, `harmony_tokens_per_second`, `harmony_peer_rtt_ms{peer_id=...}`, `harmony_requests_total`, `harmony_failovers_total`, `harmony_total_layers`, `harmony_model_info{model_id=...}`, `harmony_kv_compression_ratio`, `harmony_kv_saved_bytes`, `harmony_cache_hits_total{tier="exact|semantic|none"}`, `harmony_early_exits_total`, `harmony_last_early_exit_layer`, `harmony_adapter_info{adapter_id=...}`, `harmony_rag_route_peers_count`, `harmony_queue_requests_total{queue_tier="contributor|consumer"}`, `harmony_stage_forward_steps_total{peer_id=...,layer_range=...}`, `harmony_rag_silos`, `harmony_rag_indexed_documents`, and `harmony_rag_indexed_chunks`.

**Gateway protection and accounting.** `serve` optionally enforces bearer auth (`--api-key` or
`HARMONY_API_KEY`) and per-client sliding-window request limits (`--rate-limit-rpm`) across API
and machine telemetry routes (`/v1/models`, `/v1/chat/completions`, `/v1/rag/query`,
`/v1/research/deep`, `/v1/swarm/status`, `/metrics`). After each successful verification round,
the gateway emits an Ed25519-signed `WorkReceipt` (`peer_id`, `session_id`, `layer_range`,
`verified_tokens`, `timestamp_ms`, `signature`) through an async signing worker (which drains all
buffered receipts on shutdown) and credits the verified token count to that peer
in the registry. When `--audit-log-path <FILE>` is set, every verified receipt is also appended to
canonical JSONL through that worker so operators and SDK clients (`@harmony-sovereign/sdk`,
`harmony-sovereign`) can verify execution logs offline.

**Embeddable Rust contributor SDK (`crates/harmony-node`).** Licensed under Apache-2.0,
`SwarmContributorNode` wraps `control-plane` and `knowledge-plane` directly (with zero dependency
on `compute-plane`, `latency-engine`, or `node-daemon`) so proprietary or open-source Rust services
can join a QUIC mTLS cluster with `--cluster-secret`, index disk/in-memory documents, hot-reload via
`.reindex().await`, publish LSH centroids + 2048-bit lexical token Bloom filters, and serve hybrid
`search_hybrid` `RagQueryRequest` RPCs in-process.

**Docker Compose & Kubernetes deployment references.** `docker-compose.yml` + `deploy/compose/`
launch a 2-stage worker pipeline (`0-14` + `14-28`), gateway (`:8000`), Prometheus (`2s` scrape),
and pre-provisioned Grafana dashboards, with an optional NVIDIA Container Toolkit override
(`deploy/compose/docker-compose.gpu.yml`) and automated smoke tests (`smoke_test.sh` /
`smoke_test.ps1`). `deploy/k8s/` ships a headless UDP service, a worker StatefulSet (PVC-backed
model cache + cluster-secret mount + DNS seeds), a gateway deployment with readiness/liveness
probes, and an optional privileged sysctl DaemonSet (`host-network-sysctl-daemonset.example.yaml`
mirroring `deploy/scripts/tune-host-network.sh` for 32 MiB UDP buffer limits, `SO_BUSY_POLL`, and
optional `MTU 9000` setup on Kubernetes nodes).

**Multi-turn KV prefix reuse.** The HTTP gateway keeps an LRU of
`(vocab_fingerprint, cached_prefix_tokens) -> SessionId`. When a new chat request extends a known
prefix, generation reuses that active session and prefills only the token delta. If reuse fails
(expired KV session, route churn), the gateway retries once with a fresh session.

**Reproducible benchmark command.** `harmony bench --prompts <N> --max-tokens <T>` runs
deterministic prompts, reports TTFT/decode throughput, and quantifies turn-2 KV-prefix speedup.
With `--bootstrap-peers` it measures the live swarm; without bootstrap peers it spins up an
in-process two-stage local swarm fallback.

**Direct stage chaining.** `ForwardRequest.remaining_hops` lets a stage forward its output to the
next stage and return the terminal response along the same path. The hop list is untrusted: the
next hop must continue the stage's own layer range, must not be the stage itself, is capped at 16
hops, and is only dialed if already connected or registered with that stage (identity pinned, 500 ms
handshake bound; the registered address wins over the hint). A broken link answers `RouteFailed`.
The saving comes from topology (inter-stage links faster than client links): with the client at
50 ms RTT and workers 10 ms apart a round drops from 270 ms to 152 ms (24.6 -> 43.4 tok/s). With
equal latencies everywhere nothing is saved. Verification is still a separate hop.

**Churn failover.** `PipelineRouter::select_pipeline_with_backups` lists, per stage, the other
`TensorSlice` peers serving the exact same range. On any round failure the client pings the stages
(300 ms), `mark_unhealthy`s the dead ones (excluded from routing for 10 s or until they
re-register or heartbeat), recomputes the route (a standby is promoted), evicts every stage to 0
(which forgets the session) and replays the committed context as chunked prefill, then resumes.
State is recoverable because every stage's cache length equals the next offset, so `(context, p)`
is the source of truth. If every stage answers the ping the fault is in a stage-to-stage link and
chaining is disabled for the rest of the generation. Whole-model peers are stateless: switch and
resend. Transport: a connection the peer closed on purpose (shutdown, quarantine) is reported gone
immediately rather than re-dialed, since node identities are ephemeral; other dead links re-dial
with `redial_timeout` (500 ms). Measured: 31 ms recovery, 33 tokens replayed (relay and chained),
< 1 ms for whole-model; target < 1.5 s. A silent crash (no `CONNECTION_CLOSE`) is noticed by the
QUIC idle timeout: keep-alive PINGs every 250 ms (`TransportConfig::keep_alive_interval`) and a
1200 ms `max_idle_timeout` mean the failure surfaces ~1.2 s after the peer vanishes; the pooled
connection is then gone, so the client's liveness probe fails immediately and recovery costs only
the rebuild (20-40 ms with real transformer KV caches). Measured (`churn_failover_swarm.rs`, peer
blackholed via `QuicTransport::simulate_crash`, which drops every datagram in and out): decoding
resumed ~1.24 s after the crash, inside the 1.5 s budget by about 250 ms. That margin is the whole
replay budget: a real engine re-prefilling a long context, or a lossy link, can exceed it. Short
idle timeouts also drop healthy links that stall for 1.2 s; seeds are re-dialed from their stored
address (peers that hung up deliberately are not). At most 3 recoveries per generation; no standby
means the generation fails once `recovery_wait` (3 s) passes.

**Optimistic audits (history-primed).** `--audit-rate` (default 0.05; deterministic sampler seeded
by session) selects rounds that run hop by hop so the client sees each stage's input and output.
Each stage's input is replayed on up to two shadow peers and compared by cosine similarity (0.99,
NaN/inf never agree); a fused terminal stage is compared by its verification outcome because its
logits never leave it. A peer that stands alone against every shadow is quarantined
(`PeerRegistry::quarantine`: removed, refuses registration and layer claims, disconnected,
`target: "security"` warning) and the round is discarded and recovered; if shadows split the
dissenters are quarantined.

Shadows are *primed* so causal attention agrees with the primary's real history. The client keeps an
`AuditLane` per generation: a scratch session on every peer involved, and `primed_offset` per peer.
To audit stage `i` at position `p` it (1) takes the lowest primed offset among the lane peers (new
peers count as 0 after a scratch reset) and rolls everyone ahead of it back to that offset;
(2) replays `context[start..p]` in chunks through the primary stages `0..i` in the scratch session,
feeding each shadow the hidden states of the stage before it, so every shadow's KV cache holds the
same history as the primary's; (3) runs the sampled batch on the shadows at offset `p`, compares, and
rolls the shadows back to `p`. It works for chained pipelines because priming recomputes the hidden
states from the committed tokens instead of reusing what the client saw. Any failure or a
3 s overrun yields `None` verdicts (never accusations) and forgets the primed state. Limits: one
shadow is ambiguous (primary blamed); priming costs one extra pass over the prefix then
incrementally, plus a scratch KV cache per lane peer until the generation ends; corruption under the
tolerance passes; there is no stake or reputation yet. Real-attention check: `candle_swarm.rs`
(honest replicas, 9 audited rounds at offsets 15+, no false positive; a primary that lies only when
`sequence_offset > 0` is caught).

**Recursive sub-queries (iterative RLM path).** `--deep-research`, or retrieved context over
`--rlm-context-threshold-chars`, runs a Starlark planner on the client (`spawn_blocking`) once per
iteration, up to `--max-rlm-iterations` (default 3, hard cap 5; arXiv:2512.24601-style recursive
decomposition). Before planning, `isolate_sub_agent_sections` prunes each retrieved chunk
independently against the question via `anti_rot::prune_and_order_u_curve` and passes isolated
slices + `[filename#chunk]` citations into `PlannerInput::new_isolated` (setting `context` to a
compact citation manifest rather than concatenating raw document bodies). Each sub-agent finding is
distilled via `finalize_distilled_finding` (`<= 250` tokens, `SUB_ANSWER_TOKENS = 220`, retaining
its `[filename#chunk]` tag) before `history` or `synthesize` consumes it. When zero chunks match,
`run_deep_research_with_events` emits `ResearchStreamEvent::Progress` (`"0 matching knowledge chunks — running parametric synthesis"`,
`parametric_fallback: true`) and `DEFAULT_SCRIPT` decomposes the question into two empty-context
analytical aspects followed by clean user-turn synthesis (`synthesize_with_mode(..., true)` without
any `"Context:\n"` prefix); both HTTP `/v1/research/deep` (`PipelineFallbackAnswerer`) and CLI
`Orchestrator::deep_research` (`OrchestratorPipelineAnswerer`) route sub-queries and synthesis over
tokenizer-formatted pipeline generation (`repetition_penalty = 1.1`, hard stop-token truncation)
when no dedicated `QueryAnswerer` is configured. Globals: `context`, `question`, `sections`, `iteration` (0-based) and `history`
(`[{"question","chunk","answer"}]` for every sub-query answered earlier). The sandbox has no I/O,
`load` is off, and tick, heap, call-stack and script-size limits apply (best-effort, not a boundary
against a hostile script). `llm_query(chunk, question)` only queues a `SubQueryRequest` and returns a
placeholder, because a synchronous host call cannot await the network; the answer is therefore
visible one iteration later through `history`, which is how a script branches on answers. After each
run: `final_answer` set means finish (synthesise it, or return it directly with `synthesize = False`);
otherwise queued calls on a non-final iteration are dispatched concurrently and their answers join
`history`; otherwise `result` is the outcome. Dispatch is round-robin over healthy
`answers_subqueries` peers (least loaded first), one retry on another peer, then the local
answerer; placeholders are filled and a final synthesis leaf call (not counted in the budget)
produces the answer. `--max-sub-queries` is cumulative over all iterations and checked before the
offending iteration dispatches anything. Handlers bound sub-query input (prompt 8 KiB, context
256 KiB, answer tokens 1024). The default script maps over the sections, then asks one follow-up
over the combined findings. Measured: 8 sections over 4 answerers at 150 ms each, 2 iterations,
9 sub-queries, first fan-out 153 ms vs about 1.2 s sequential. Mock and llama-server nodes answer;
Ollama / LM Studio nodes answer too; a native GGUF node has no text generation and does not.

**WAN simulation.** `TransportConfig::simulated_rtt_ms` / `simulated_jitter_ms` delay each
outbound request by half the RTT before it leaves and half before the response is returned, with a
fixed-seed generator, inside the per-hop timeout. Measured on the hub-relay path (4 remote stages,
INT8, 50 ms RTT +/-10 ms): K=1 7.0 tok/s, K=5 15.9 tok/s, K=8 24.0 tok/s, TTFT about 0.5 s. A relay
round is five sequential hops, so K=5 only just meets the 15 tok/s SLO; direct chaining (above)
cuts that when workers are close to each other.

**Hybrid Federated RAG, Multi-Modal Extraction, `RAGRoute` & Anti-Context-Rot.** Documents never leave their owner. At
ingestion time, `ModalityRegistry` (`knowledge-plane/src/modality/`) extracts section-annotated text
across `.txt`/`.md`/`.rst`, structured `.json`/`.csv`/`.tsv`, source code symbols, pure-Rust `.pdf`
streams (`flate2` `/FlateDecode` + literal/UTF-16BE operators), and PNG/JPEG/GIF/WebP/WAV/MP3 metadata
(with optional `MediaCaptionHook`). Chunks pass through `chunk_extracted_document` or `ChunkEnricher`
(`StructuralChunkEnricher` prepending `[doc: <filename> | section: <heading>]`, or
`ContextualChunkEnricher` via `--rag-contextual-enrichment` using `QueryAnswerer` for contextual
summaries) and are dual-indexed locally in `LocalVectorStore` (zstd-compressed chunk text + BLAKE3
dedup + two-speed Stage-1 Tantivy BM25 / Stage-2 TurboQuant 3.5-bit backfill) with 64-bit
random-hyperplane LSH signatures persisted to `.harmony/index.bin` (`bincode`, atomic write,
unchanged files skipped on restart) plus a 2048-bit (`32 x u64`) 3-hash FNV-1a `TokenBloomFilter`
hydrated on load. Peers publish only lossy `PublishCentroids` adverts (`<= 256` LSH centroids,
optional `centroid_sketches`, `token_bloom_filter` bounded `<= 64` words, `num_documents`, and
`corpus_epoch`). At query time, `QuicFederatedRetriever` uses `RAGRoute` (`route_rag_silos`) to
combine LSH Hamming gating, TurboQuant QJL centroid inner products, and Bloom lexical overlap,
pruning fan-out to the top `--rag-route-top-peers` (default `3`) silos over QUIC (1 s timeout,
one retry). Each queried silo runs `LocalVectorStore::search_hybrid`, fusing dense cosine/TurboQuant
scores with Tantivy BM25 hits via Reciprocal Rank Fusion (`reciprocal_rank_fusion`, `k_rrf = 60.0`)
when `RagQueryRequest.query_text` is present. The gateway merges responses (`merge_top_k`),
applies `HybridChunkReranker` (`ChunkReranker`, capped by `--rag-rerank-top-k`, default `5`), and
runs `anti_rot::prune_and_order_u_curve` (`--rag-max-context-tokens`, default `1500`) to strip
zero-overlap distractor sentences, arrange passages via `u_curve_place` (`[P0, P2, ..., P1]`), and
emit deterministic `[Doc <blake3_8> | <filename>]` system prefixes ahead of the user query for
`KVCompass` Stage-0 prefix cache reuse. The `VectorStore` trait remains the seam for LanceDB.

**Backends.** `MockBackend` (slices, deterministic target and drafter), `CandleSliceBackend`
(pure Rust, real layer slices), `LocalAiBridgeBackend` (HTTP runtimes) and `LlamaCppBackend`
(optional, native GGUF, needs cmake). Bridge and llama.cpp serve the *whole model* at the token level
(`TokenIds` payloads): stock llama.cpp and HTTP runtimes have no API to execute a layer subset or
export hidden states. Only llama-server accepts and returns token ids, so only it can draft or
verify.

**Pure-Rust layer-sliced engine & TurboQuant KV cache.** `CandleSliceBackend` (`compute-plane/src/candle_backend/mod.rs` and submodules `config.rs`, `weights.rs`, `model.rs`, `kv_state.rs`, `verify.rs`, `drafter.rs`, on
`candle-core` / `candle-nn`, CPU by default; `metal` / `cuda` / `mkl` / `accelerate` are opt-in features) implements a
Llama / Qwen2 decoder: RMSNorm, RoPE (HF half-rotation, or llama.cpp's interleaved layout for Llama
GGUF), grouped-query causal attention with a per-session KV cache, SwiGLU. Under `--kv-quant auto|turboquant`
(`crates/protocol/src/turboquant/mod.rs` & `crates/compute-plane/src/turboquant.rs`), KV tensors are
compressed via seeded fast Walsh-Hadamard rotation ($H^T H = I$), 2D PolarQuant codebooks (`3.5-bit` / `2.5-bit`),
and 1-bit QJL unbiased residual inner-product estimation (~4.8× RAM reduction), with `PrefixKvCache`
(`crates/compute-plane/src/cache.rs`) sharing compressed prefix KV blocks across turns (advertising
active 1024-bit `KVCompass` chain-hash Bloom filters via `InferenceEngine::prefix_kv_bloom` ->
`PeerHeartbeat` -> `PeerRegistry::healthy_infos`, consulted by `latency-engine::select_stage_zero_replica`
so Stage 0 routes to a cached replica iff prefill compute savings exceed the RTT penalty) and
`ExportKvSnapshotRequest`/`ImportKvSnapshotRequest` supporting WAN KV migration (`SwarmClient::migrate_kv_session`)
and `AuditLane` shadow priming. It instantiates only the
weights of its `LayerRange`: stage 0 loads `embed_tokens` + its layers, middle stages only their
layers, the terminal stage its layers + final norm + `lm_head` (tied embeddings fall back to the
embedding matrix). Weight sources read single tensors on demand: safetensors files or shards (header
parsed and bounds-checked by hand; F32/F16/BF16), GGUF (projection layers stay quantized through
`QMatMul`), or a seeded in-memory
generator (`from_tiny_config`) so every stage of a test model agrees without sharing files. The first stage takes `TokenIds` (`PeerCapability.token_input`), while downstream stages natively ingest and emit `Fp32`, `Fp16`, `Bf16`, or `Int8PerToken` hidden states directly through `compute-plane::wire_codec` (`Tensor::storage_and_layout()` + `bytemuck::cast_slice` / `Tensor::from_raw_buffer`, zero `to_vec1::<f32>()` intermediates, bypassing `NodeHandler::to_engine_input`/`to_wire` when `InferenceEngine::supports_native_wire_dtypes()` is `true`); the
terminal stage returns `Fp32` logits for the last 65 positions. KV state is committed only after a whole
pass succeeds, truncated by `evict_kv_cache(session, before)` (the trait now carries the session id)
and dropped at `0`. All tensor math runs in `spawn_blocking`. Compared with the whole model run on
one node, a 4-stage FP32 pipeline commits identical tokens (hub relay and chained); both safetensors
and GGUF round-trips match the in-memory model. Supported RoPE scaling metadata: `linear`,
`llama3`, `yarn`. Not supported (refused, not approximated): unsupported architectures,
sliding-window attention, batch > 1, non-`f32` compute. For sharded safetensors directories with
`model.safetensors.index.json`, each stage resolves and memory-maps only the shard files required
for its local layer slice. Performance:
candle's CPU matmul fans out over `RAYON_NUM_THREADS` and pays ~200 us of fork/join per call, which
dominates tiny models, so `.cargo/config.toml` defaults cargo-launched processes to one thread
(32-layer forward: 66 ms -> 5 ms); real models want the thread count raised. Seeded tiny model
(32 layers, hidden 128) over 4 localhost QUIC stages: 40 tokens in about 210-260 ms, TTFT 40-55 ms.
The path has not been run against a released checkpoint in this repository's tests.

`CandleDevicePreference` gates runtime device choice: `Cpu` pins CPU, `Auto { max_vram_mb }` uses
CUDA/Metal only when compiled in and when pledged VRAM covers the estimated slice footprint;
otherwise loading logs a fallback to CPU. For quantized MoE GGUF models (e.g. `Q4_K_M`), `MoeLayer::expert_cache`
is device-aware (preventing `tensor math: Invalid storage` mismatches), non-CUDA layers clamp to CPU-only,
and failures surface structured layer, op, and device error context.

**Hugging Face shard-only onboarding.** `--hf-model` downloads `config.json` and `tokenizer.json`
first, determines the assigned `LayerRange`, then (when the repo publishes
`model.safetensors.index.json`) fetches only shard files referenced by tensors needed for that
range; unsharded repos fall back to `model.safetensors`. Cache writes are atomic (`.part` then
rename).

**Fused verification.** `ForwardRequest.verify_draft_tokens` travels down the chain; the stage whose
range ends at the model's last layer (`NodeHandler::with_total_layers`) verifies against its own
logits and replies with `ForwardResponse.verification` and an empty payload, removing the separate
`VerifyBatchRequest` round trip. `discard_output` makes the terminal stage drop prefill output.
Terminal-stage logits are exempt from INT8 quantization (argmax near-ties), so fused and unfused
rounds commit identical tokens. Measured (client 50 ms, workers 10 ms apart, K=8): hub relay round
273 -> 218 ms (-20%), chained 156 -> 96 ms (-38%, 42.9 -> 62.8 tok/s).

**Hot-swappable LoRA / DoRA adapters & Asymmetric P/D disaggregation.** Nodes can host Safetensors
LoRA / DoRA adapters via `--lora-dir` (advertising `AdapterDescriptor` metadata with BLAKE3
digests in `PeerCapability.advertised_adapters`) while keeping frozen base transformer weights
unmutated. Gateway requests targeting `model: "<base-model>:<adapter-name>"` (`parse_model_adapter_spec`)
attach `adapter_id` to `ForwardRequest` / `VerifyBatchRequest`; any worker lacking that adapter
streams it on-demand from an advertising peer over QUIC (`AdapterManifestRequest` tag `35` /
`AdapterManifestResponse` tag `36` / `AdapterChunkRequest` tag `37` / `AdapterChunkResponse`
tag `38`), verifies `descriptor.blake3_hex`, and loads only its slice-local tensors into
`LoraAdapterRegistry` (`crates/compute-plane/src/lora.rs`, byte-bounded LRU via `--lora-cache-mb`).
For scheduling, `profiler::resolve_specialization` maps `--node-role <auto|prefill|decode|balanced>`
and hardware VRAM onto `ComputeSpecialization`. When `prompt_tokens >= --prefill-disagg-threshold`
(default `256`; `0` disables), `latency-engine::plan_pd_disaggregation` + `node-daemon::client::pd_disagg`
execute compute-bound prefill on `PrefillHeavy` stages, hand off `TurboQuant`-compressed
`KvSessionSnapshot`s via `SwarmClient::migrate_kv_session` (evicting prefill-only peers), and
complete memory-bound speculative decoding on `DecodeHeavy` stages.

**Confidence-gated early exit (dynamic layer skipping).** When `--early-exit-threshold` is set below
`1.0` (default `1.0` = disabled; valid `[0.0..=1.0]`), non-terminal `CandleSliceBackend` stages load
`exit_head: Option<Head>` (`final_norm` + `lm_head` or tied `embed_tokens`, also fetched by
`hf_fetch::fetch_slice_artifacts_for_early_exit` for sharded repos at depth `>= 0.5`). On each
forward pass, `early_exit_handler::maybe_handle_early_exit` evaluates `InferenceEngine::evaluate_early_exit`
via `SoftmaxMarginEarlyExitGate` (`crates/compute-plane/src/early_exit.rs`, requiring
`exited_at_layer / total_layers >= 0.5` and `p1 - p2 >= threshold`). When confidence passes, the
stage evicts any speculative draft tail back to the anchor token (`sequence_offset + keep_len`) and
returns `ForwardResponse::early_exit` immediately without dialing `remaining_hops` across WAN. On the
client, `SkippedLayerKvBuffer` (`crates/node-daemon/src/client/early_exit_sync.rs`) tracks per-stage
KV offsets (`stage_offsets`) and buffers unforwarded hidden states across consecutive early-exit
steps, concatenating them along `dim = 1` (`[1, missed_len + current_len, hidden_dim]`) at
`sequence_offset = stage_offsets[s + 1]` on the next full-depth verification round so downstream
stages catch up in one causal forward pass with zero `OffsetMismatch` errors.

**Contributor governance, risk-adaptive `AuditLane`, tit-for-tat priority queues & P2P weight swarming.**
`PeerReputation` (`crates/control-plane/src/registry/reputation.rs`) tracks verified tokens,
forwarded tokens, RAG chunks served, clean audits, and fault status per peer. New (`score == 0`) or
faulted peers start at `1.0` shadow audit rate, decaying exponentially down to
`--audit-min-sample-rate` (`0.05`) as verified contributions accumulate, and immediately revert to
`1.0` + quarantine upon `record_audit_fault`. `AuditSampler::sample_with_rate` applies the
route-maximum risk rate when `--audit-rate` is in `(0.0, 1.0)`. On the gateway,
`ContributorPriorityScheduler` (`crates/node-daemon/src/http_api/scheduler.rs`, governed by
`--contributor-priority` and `--max-concurrent-generations`) authenticates `X-Swarm-Peer-Id` strictly
against `PeerRegistry::is_verified_contributor` and dispatches verified contributors ahead of pure
consumers under contention. Finally, when `--p2p-weights` is enabled, `LocalShardCatalog` and
`ControlPlaneNetwork::fetch_shard_p2p` (`crates/control-plane/src/network/p2p_weights.rs`) stream
1 MiB `.safetensors` chunks over QUIC (`ShardManifestRequest`/`Response` and
`ShardChunkRequest`/`Response`, tags `39..=42`), rejecting path traversal outside
`[A-Za-z0-9._-]+.safetensors` and verifying per-chunk + root BLAKE3 digests before atomic rename,
with `hf_fetch::fetch_slice_artifacts_with_p2p` transparently falling back to Hugging Face HTTP on
miss.

**Agent-agnostic interoperability (OpenAI Tools / grammar masking, A2A & MCP).**
`protocol::GrammarConstraint` (`JsonObject`, `JsonSchema`, `ToolCall`) propagates on
`ForwardRequest` and `VerifyBatchRequest` (`prompt_token_len` tracking prompt boundary).
`compute-plane::grammar` (`JsonGrammarMasker`, `VocabMaskTable`, `GrammarConstrainedDrafter`) +
`grammar_pda.rs` run an incremental schema-aware JSON pushdown automaton that masks violating
tokens (`f32::NEG_INFINITY`) inside both `CandleDrafter` and `CandleSliceBackend` terminal
verification (`verify.rs::verify_greedy_constrained`), forcing first-pass valid JSON and OpenAI
tool calls without retry loops. At the gateway, `http_api::tools_json` resolves `tools`,
`tool_choice`, and `response_format` into `GrammarConstraint`, injects concise tool definitions,
keys `canonical_request_hash` / `semantic_scope_hash` on canonical tool/format specs, and emits
OpenAI `tool_calls` JSON and SSE (`delta.tool_calls`) payloads; `http_api::a2a` exposes
`GET /.well-known/agent.json`, `POST /v1/a2a/tasks`, and `GET /v1/a2a/tasks/{id}` with
`submitted -> working -> completed|failed` state history and SSE `status_update` /
`artifact_update` streaming; and `@harmony-sovereign/sdk` (`RagResource.{ingestDocument,listDocuments,deleteDocument}`) +
`@harmony-sovereign/mcp-server` expose `rag_ingest_document`, `rag_list_documents`, and
`rag_delete_document` alongside `swarm_search_knowledge` and `swarm_deep_research` over `stdio`
and Streamable HTTP (`/mcp`).

#### Hybrid Agentic & Federated RAG Sequence

The core `harmony-node` / `node-daemon` runtime remains strictly air-gapped inside the mutual-TLS QUIC perimeter; external web search and third-party APIs execute exclusively inside the opt-in SDK or MCP orchestrator layer:

```mermaid
sequenceDiagram
    autonumber
    participant User as "User / IDE"
    participant Orch as "Agent Orchestrator / IDE Client"
    participant Node as "Local harmony-node (Gateway & Runtime)"
    participant Tool as "External Tool / Web Search API"
    participant RAG as "Private Federated RAG (/v1/rag/query)"
    participant Log as "Audit Log (HARMONY_RECEIPTS_PATH)"

    User->>Orch: "Submit hybrid research task (public + private context)"
    Orch->>Node: "POST /v1/chat/completions (messages + OpenAI tools: [web_search])"
    Note over Node: "Air-gapped runtime applies JsonGrammarMasker (ToolCall constraint)"
    Node-->>Orch: "finish_reason: tool_calls (web_search arguments)"
    Orch->>Tool: "Execute opt-in outbound tool call (web_search / SaaS API)"
    Tool-->>Orch: "Return external search results"
    Orch->>Node: "POST /v1/rag/query (retrieve private silo context)"
    Node->>RAG: "RAGRoute pruned QUIC lookup (LSH + Bloom + Tantivy BM25)"
    RAG-->>Node: "Ranked private chunks with [filename#chunk] provenance"
    Node-->>Orch: "Return private RAG chunks"
    Orch->>Node: "POST /v1/chat/completions (external tool output + private RAG context)"
    Note over Node: "Generate grounded synthesis + emit Ed25519 WorkReceipt"
    Node->>Log: "Append signed WorkReceipt JSONL record"
    Node-->>Orch: "Grounded response + swarm_telemetry"
    Orch-->>User: "Return grounded answer (auditable offline via HARMONY_RECEIPTS_PATH)"
```

**Known gaps.** Silent-crash recovery has ~250 ms of headroom over the 1.5 s budget (1.2 s idle
timeout + replay), and failover replays the whole committed context (cheap for the tiny model, a full
prefill for a large one) with no KV replication to standbys; no NAT traversal; no Kademlia DHT (the
directory is full-gossip, fine for hundreds of peers, not millions); audits compare by tolerance
(one shadow is ambiguous, subtle corruption passes) and there is no stake, reputation or incentive
layer; the candle engine is `f32`-only, batch 1, and unverified
against a released checkpoint (its correctness rests on whole-model equivalence with seeded
weights and file round trips); candle has no GPU path in CI; a planner script reacts to answers
one iteration later, not inside a run; text-only runtimes cannot draft or verify; retrieved chunks
are not integrity-checked against the advertised centroids; the optional `llama-cpp` feature
(whole-model GGUF) needs cmake and libclang, and nothing else does. The default build is free of
cmake, libclang and C++, but is not literally pure Rust: `ring` (rustls' crypto provider under
QUIC) compiles bundled C and assembly with `cc`; replacing it would mean a pure-Rust rustls
provider.

## 4-Phase Implementation Roadmap & Success Criteria

### Phase 1: Local Swarm Foundation (Weeks 1–4)

**Goals**:

- Multi-node layer partitioning over QUIC (localhost or LAN)
- Basic llama.cpp inference binding
- Unit tests for layer forwarding
- **Success Criterion**: ≥ **25 tokens/sec** throughput across 4 local nodes holding 32 layers

**Deliverables**:

1. `crates/protocol`: Core types (PeerCapability, TensorPayload, LayerRange)
2. `crates/control-plane`: libp2p + QUIC minimal bootstrap (no DHT yet)
3. `crates/compute-plane`: MockBackend + LlamaCppBackend stub
4. `crates/node-daemon`: 4-node local integration test
5. `crates/latency-engine`: FP16↔INT8 quantizer unit tests

**Testing**:

- Deterministic mock transport (in-memory channels)
- Multi-layer forward pass validation
- KV cache correctness checks

---

### Phase 2: WAN Speculator Loop (Weeks 5–8)

**Goals**:

- Speculative decoding (local draft + remote validation)
- Simulated 50 ms RTT hops via QUIC delay injection
- Fallback retry logic on timeout
- **Success Criterion**: ≥ **15 tokens/sec** TTFT **< 2.0 seconds**

**Deliverables**:

1. `SpeculativeCoordinator`: Draft generation, remote verification, partial rollback
2. `AsyncPrefillScheduler`: Chunked context prefill
3. Chaos test harness: inject RTT jitter, random peer drops
4. End-to-end benchmark: measure tokens/sec and TTFT over simulated WAN

**Testing**:

- Deterministic speculative verification (same draft token sequence, same outputs)
- Partial acceptance (reject at token 3, resume from token 2)
- Timeout recovery (peer hangs, local SLM continues drafting)

---

### Phase 3: Vector DHT & Federated RAG (Weeks 9–12)

**Goals**:

- LanceDB local vector store with LSH indexing
- Kademlia DHT peer capability broadcasting
- Federated top-k retrieval over 10+ peers
- **Success Criterion**: Top-k document retrieval **< 500 ms** latency

**Deliverables**:

1. `LanceDbStore`: embedded vector DB with LSH centroid publishing
2. `PipelineRouter`: geo-aware peer selection
3. `FederatedRetriever`: parallel top-k RPC aggregation
4. Encrypted IPFS chunk resolution
5. Full-system integration test: 10 nodes, 10k docs each, concurrent queries

**Testing**:

- Deterministic retrieval order (consistency checks)
- Chunk encryption/decryption round-trip
- DHT churn: peers come/go, retrieval adapts

---

### Phase 4: Churn & Verification (Weeks 13–16)

**Status:** failover with replay-based KV reconstruction (graceful: 31 ms; silent crash: decoding
resumes ~1.24 s after the crash, target < 1.5 s), direct stage chaining, fused verification,
history-primed sampled audits with quarantine, a pure-Rust layer-sliced transformer, and the
iterative Starlark sub-query path are implemented and tested over real QUIC (see Implementation
Status). Not done: KV replication to standbys (recovery replays the committed context instead),
the 100-node / 1-hour chaos benchmark, and the incentive layer.

**Goals**:

- Warm-standby KV cache replication
- Sub-1.5-second failover without dropping sessions
- Fraud-proof sampling (random re-verification)
- Optimistic execution audits
- **Success Criterion**: 50 random node drops over 1-hour benchmark, zero dropped sessions

**Deliverables**:

1. `KvCacheManager`: ring-buffer session tracking + reconstruction
2. Failover test harness: chaos monkey randomly kills peers
3. Fraud-proof verifier: random re-execute 5% of batches
4. Incentive score tracker (optional block-chain settlement stub)
5. Full-system chaos test: 100-node simulation, 50 drops/hour, measure failover latency

**Testing**:

- Deterministic chaos (seed-based random drops)
- Correctness under state loss (reconstruct from offset)
- Latency SLO validation

---

## Success Metrics & Observability

### Key Performance Indicators (KPIs)

1. **Throughput**: Tokens/sec sustained over representative model + WAN topology
2. **TTFT**: Wall-clock seconds from query to first token output
3. **Latency Variance**: P95, P99 token generation latency
4. **Failover Time**: Seconds to resume after peer dropout
5. **Network Efficiency**: Bytes transmitted per token (target: < 100 KB/tok with INT8)
6. **Resource Utilization**: VRAM/RAM fragmentation, GPU utilization per node

### Observability

- **Metrics**: Prometheus scrape endpoints on each node (latency histograms, throughput counters, peer churn, and link/offload telemetry including `harmony_peer_loss_rate`, `harmony_peer_retransmits_total`, `harmony_peer_effective_mtu`, and `harmony_ram_offloaded_layers`, plus `retransmits`, `loss_rate`, `effective_mtu`, `offload_h2d_ms`, and `ram_offloaded_layers` in `StageHopTelemetry` and `/v1/swarm/status`).
- **Verification Harness (`scripts/verify_harmony.sh`)**: Supports `--ab-wire-quant` (`fp16` vs. `aswt-int8`) reporting `p50`/`p95` TTFT, `compute_ms`, `network_ms`, `wire_bytes`, `stage_hops`, `cross_host_hops`, and `retransmits`.
- **Tracing**: Jaeger distributed traces for end-to-end query path (control → knowledge → compute)
- **Logs**: Structured JSON logs (tracing crate) with session ID, peer ID, layer range for correlation

---

## Security & Privacy Considerations

1. **Transport & Peer Identity (`PeerId = SHA-256(DER)`):** Zero-CA mutual TLS 1.3 over QUIC (`quinn` + `rustls` `ring`, UDP `:7777`) with TLS session-ticket resumption disabled. `PeerTlsAcl` checks `--allowed-peers-file` (`HARMONY_ALLOWED_PEERS_FILE`) and `<data_dir>/revoked-peers.txt` live inside the TLS handshake, disconnecting revoked peers (`POST /v1/swarm/peers/{peer_id}/revoke`) immediately.
2. **Cluster Admission & Expiring Invites:** Keyed BLAKE3 admission proofs (`subtle::ConstantTimeEq`) protect `PeerRegister`, `RegisterAck`, and domain-separated `harmony-lan-beacon-v2` port-bound LAN beacons with a bounded `(PeerId, timestamp_ms, nonce)` replay cache. `harmony invite --ttl` generates expiring `?exp=&sig=` URIs without exposing the raw cluster secret.
3. **Air-Gapped Sovereignty (`--air-gapped` / `HARMONY_AIR_GAPPED=1`):** Blocks uncached Hugging Face HTTP fetches, disables UDP `:7778` LAN beacons, strips remote providers, rejects external `--dns-seed` resolution, gates `/.well-known/agent.json`, defaults `--rag-private=true`, and blocks HTTP redirects on loopback bridges (`Policy::none()`).
4. **Secret Hygiene & Audit Receipts:** Restricted `0o600` (Unix) / owner DACL (Windows) atomic secret storage (`identity.key`, `cluster.secret`, `receipt-signing.key`, `node-profile.json`, `config.toml`), `zeroize` in memory, `--api-key-file` / `--cluster-secret-file`, CSRF-protected `--rotate-token`, and Ed25519-signed `WorkReceipt` JSONL audit logs (`--audit-log-path`).
5. **Gateway & MCP Hardening:** Loopback `127.0.0.1:8787` default bind, native `rustls` HTTPS (`--http-tls-cert`/`--http-tls-key`), socket-IP rate limiting (`--trusted-proxies`) + 30 RPM failed-auth throttling, default-deny CORS (`--cors-allow-origins`), strict Web UI CSP, and `harmony-mcp` DNS-rebinding (`Host`/`Origin`) protection.
6. **Federated RAG & Sandbox Containment:** `--allow-remote-rag-write=false` default, `--rag-private` + `--rag-allowed-peers` read ACLs, `<untrusted_context>` XML fencing + `SwarmTokenizer::encode_untrusted`, Tantivy BM25 term/byte caps (`64` / `16 KiB`), PDF bomb caps (`32 MiB` / `25,000` objects), and hermetic Starlark planning (`LibraryExtension::Print` only).

---

## Deployment & Configuration

### Configuration Precedence

```mermaid
flowchart LR
    CLI["1. Explicit CLI Flags<br/>(harmony contribute / serve / chat)"] --> ENV["2. Environment Variables & .env<br/>(HARMONY_* / RAYON_NUM_THREADS / RUST_LOG)"]
    ENV --> SAVED["3. Persisted Wizard & Advisor State<br/>(~/.harmony/config.toml & node-profile.json)"]
    SAVED --> DEF["4. Built-In Safe Defaults<br/>(QUIC :7777 · HTTP :8787 · f16 wire · TurboQuant auto)"]
```

### Runtime Environment Variables

| Variable | Component | Default | Description |
| --- | --- | --- | --- |
| `HARMONY_CLUSTER_SECRET` | `node-daemon`, Compose | **Required** (set in `.env` for Compose; auto-generated on CLI seed) | Shared secret deriving keyed BLAKE3 admission proofs on LAN beacons and `PeerRegister` handshakes (`--cluster-secret`). Prefer `HARMONY_CLUSTER_SECRET_FILE`. |
| `HARMONY_CLUSTER_SECRET_FILE` | `node-daemon`, K8s | Unset | File path containing the shared cluster secret (`--cluster-secret-file`). |
| `HARMONY_API_KEY` | `node-daemon`, Compose, TS SDK, MCP | Auto-generated 256-bit CSPRNG token on `harmony serve` | Bearer token enforced on `/v1/*`, `/metrics`, and credential routes (`--api-key`). Prefer `HARMONY_API_KEY_FILE`. |
| `HARMONY_API_KEY_FILE` | `node-daemon`, MCP | Unset | File path containing the gateway Bearer token (`--api-key-file`). |
| `HARMONY_AIR_GAPPED` | `node-daemon` | `false` (`0`) | Enforces `--air-gapped`: blocks HF HTTP egress, disables UDP LAN beacons, rejects external DNS seeds, gates `/.well-known/agent.json`, defaults `HARMONY_RAG_PRIVATE=1`. |
| `HARMONY_HTTP_TLS_CERT` / `HARMONY_HTTP_TLS_KEY` | `node-daemon` | Unset | PEM cert chain & private key enabling native `rustls` HTTPS on `serve`. |
| `HARMONY_REQUIRE_AUTH_AGENT_CARD` | `node-daemon` | `false` (`true` if `--air-gapped`) | Requires Bearer auth + rate limiting on `GET /.well-known/agent.json`. |
| `HARMONY_TRUSTED_PROXIES` / `HARMONY_CORS_ORIGINS` | `node-daemon` | Empty | Trusted proxy CIDRs for `X-Forwarded-For` and explicit browser `Origin` CORS allowlist. |
| `HARMONY_ALLOW_REMOTE_RAG_WRITE` / `HARMONY_RAG_PRIVATE` / `HARMONY_RAG_ALLOWED_PEERS` | `node-daemon` | `false` / `true` under air-gap / empty | Remote QUIC RAG mutation opt-in, corpus privacy mode, and peer read ACL. |
| `HARMONY_HF_REVISION` / `HARMONY_REQUIRE_MODEL_CHECKSUMS` / `HARMONY_ALLOW_MODEL_SYMLINKS` | `node-daemon` | Unset / `false` / `false` | HF commit pin, SHA-256 verification enforcement, and contained symlink opt-in. |
| `HARMONY_ALLOWED_PEERS_FILE` | `node-daemon`, K8s | Unset | Dynamically reloaded newline-delimited 64-char SHA-256 peer allowlist (`--allowed-peers-file`). |
| `HARMONY_DNS_SEEDS` | `node-daemon`, K8s | `""` | Comma-separated `HOST[:PORT]` or `_quic._udp.<service>` SRV seeds (`--dns-seed`). |
| `HARMONY_DATA_DIR` | `node-daemon`, TS SDK, MCP | `~/.harmony` | Persistent state directory (`--data-dir`). |
| `HARMONY_WIRE_DTYPE` | `node-daemon` | `f16` | `f16` \| `bf16` \| `int8` \| `f32` native inter-stage activation wire dtype (`--wire-dtype`). |
| `HARMONY_UDP_BUSY_POLL_US` | `node-daemon` | `50` | Linux `SO_BUSY_POLL` microseconds (`0` = off; `--udp-busy-poll-us`). |
| `HARMONY_STAGE_TIMEOUT_SECS` | `node-daemon` | `60` (chained) / `45` (single) | Per-stage forward/prefill RPC timeout in seconds (`--stage-timeout-secs`). |
| `HARMONY_LOCAL_MIRROR` | `node-daemon` | `./models` | Base path or URL for the opt-in `local-mirror` model provider. |
| `RAYON_NUM_THREADS` | `node-daemon`, Compose | `4` (Compose) / physical cores (CLI) | CPU thread pool width for Candle matmuls and TurboQuant kernels. |
| `RUST_LOG` | `node-daemon`, Compose, K8s | `info` | Structured `tracing_subscriber` log filter (`error` \| `warn` \| `info` \| `debug` \| `trace`). |
| `NO_COLOR` | `node-daemon` | Unset | Non-empty disables ANSI intro banner cursor animation. |
| `HARMONY_GATEWAY_URL` (`HARMONY_URL`) | TS SDK, MCP, smoke tests, examples | `http://127.0.0.1:8787` (CLI) / `http://127.0.0.1:8000` (Compose) | Base HTTP(S) URL of the `harmony serve` gateway. |
| `MCP_TRANSPORT` / `MCP_HTTP_HOST` / `MCP_HTTP_PORT` / `MCP_HTTP_BEARER_TOKEN` | `@harmony-sovereign/mcp-server` | `stdio` / `127.0.0.1` / `3333` / unset | Transport mode, bind host/port, and Bearer auth token for `harmony-mcp`. |

### Persistent File Locations

```text
~/.harmony/                        # Root data directory (overridden by --data-dir or HARMONY_DATA_DIR)
├── config.toml                    # Interactive wizard topology, model source, and resource pledges (`0o600` / owner DACL)
├── node-profile.json              # Model Advisor hardware & workload profile + API token reveal state (`0o600` / owner DACL)
├── identity.key                   # Primary `:7777` self-signed TLS 1.3 cert + PKCS#8 key (`HARMONY_ID_V1` header)
├── cluster.secret                 # Auto-generated 32-byte CSPRNG hex secret (`0o600` / owner DACL)
├── receipt-signing.key            # Persistent 32-byte CSPRNG Ed25519 `WorkReceipt` signing seed (`0o600` / owner DACL)
├── revoked-peers.txt              # Live peer revocation denylist populated by `POST /v1/swarm/peers/{peer_id}/revoke`
└── nodes/
    └── port-<PORT>/               # Isolated co-located secondary worker state (`identity-<PORT>.key`, `config.toml`)

<knowledge_dir>/.harmony/
└── index.bin                      # Atomic bincode snapshot of LocalVectorStore (Zstd chunks + TurboQuant + LSH)
```

---

## Gateway HTTP & SDK Surface

When `harmony serve` runs (`NoDelayTcpListener` enforces `TCP_NODELAY` for real-time SSE token delivery,
and `CancelOnDropStream` broadcasts `CancelSessionRequest` on client disconnect to reclaim remote KV caches),
the HTTP gateway exposes both OpenAI-compatible endpoints and swarm-native endpoints:

- `GET /` (air-gap-safe flat dark-slate Web Chat Console compiled via `esbuild` from strict TypeScript under `crates/node-daemon/web/src/chat/`, zero gradients, `Chat` / `Federated RAG` / `Deep Research` mode switcher, `localStorage` multi-turn persistence + `New Chat / Clear` + rolling history compaction, synchronous `ContextDrawerController` with drag/drop, `Ctrl+V` clipboard image upload, and snippet modal wired to `/v1/rag/documents`, removable document pills with `document_ids` routing, live Context Budget meter, Deep Research `progress` timeline notices, Markdown + syntax highlighting + Copy, Stop button, and per-message telemetry strip) and `GET /dashboard` (scrollable `dashboard-page` compiled via `esbuild` from `crates/node-daemon/web/src/dashboard/`, interactive machine-grouped SVG topology with `FP16`/`INT8`/`INT4` token pulses, `#node-inspector`, Indexed Knowledge Corpus table, cluster-aggregated TurboQuant/RAGRoute/Governance KPIs, exponential-backoff `Live` / `Reconnecting` poller, and `SetupWizardController` Simple/Detailed setup advisor)
- `GET /v1/swarm/recommend` and `POST /v1/swarm/profile`: workload-aware capacity scanner (`SwarmScanner`, `ProviderRegistry`, `ModelBlueprint`) computing `1` / `2` / `3+` replica tiers (`floor(cluster_pool_gb / (weight_gb * 1.20))` capped by `total_nodes / nodes_per_replica`) with `350 MB` primary display VRAM reserve and atomic `<data_dir>/node-profile.json` persistence (CLI `harmony scan` / `harmony setup` inherit into `contribute`/`serve` when explicit CLI flags are omitted)
- `GET /v1/models` and `POST /v1/chat/completions` (JSON + SSE `[DONE]` streaming with three-tier caching in `http_api/cache.rs`: Tier-1 BLAKE3 `ExactResponseCache` via `--response-cache-entries`, Tier-2 opt-in TurboQuant QJL `SemanticResponseCache` via `--semantic-cache-threshold`, and Tier-3 `SingleflightCoalescer` fanning out deltas and completion outcomes across concurrent identical callers with `swarm_telemetry.cache_hit`, plus `KVCompass` Stage-0 affinity routing; returns HTTP `503` with exact missing layer spans `[start..end]` when pipeline coverage is incomplete)
- `POST /v1/rag/query`: `RAGRoute`-pruned (`--rag-route-top-peers`), hybrid Tantivy BM25 + TurboQuant RRF retrieval with gateway `HybridChunkReranker` (`--rag-rerank-top-k`), returning ranked chunks, owning `peer_id`, `hamming_distance`, score, `latency_ms`, `total_latency_ms`, `ttft_ms`, `tokens_per_second`, `stage_hops`, and `kv_quant_mode`
- `POST /v1/research/deep`: recursive Starlark sub-query fan-out supporting synchronous JSON and SSE event streaming (`iteration_start`, `sub_query_dispatched`, `sub_query_completed`, `final_answer` with `total_latency_ms`, `ttft_ms`, `tokens_per_second`, `stage_hops`, and `kv_quant_mode`, plus `[DONE]`)
- `GET /v1/swarm/status`, `GET /metrics`, `GET /healthz`, and `GET /readyz`: cluster layer coverage, `air_gapped` / `http_tls_enabled` status, per-peer RTT, throughput, `kv_quant_mode`, `kv_compression_ratio`, `kv_saved_bytes`, unauthenticated liveness (`/healthz`) & pipeline readiness (`/readyz`), and Prometheus counters/gauges (`harmony_kv_compression_ratio`, `harmony_kv_saved_bytes`)
- `POST /v1/swarm/peers/{peer_id}/revoke`, `POST /v1/swarm/token/rotate`, and `POST /v1/swarm/credentials/{reveal,ack}`: live TLS-layer peer revocation (`revoked-peers.txt`), CSRF-guarded Bearer token rotation, and one-time credential reveal (`Cache-Control: no-store`) restricted to loopback or HTTPS by default

Client SDKs (`@harmony-sovereign/sdk` in `sdks/typescript` with zero runtime dependencies and `keepAlive` fetch pooling,
`harmony-sovereign` in `sdks/python` with `httpx.Limits` keep-alive connection pooling), the MCP v2 server (`@harmony-sovereign/mcp-server` in `sdks/mcp-server`), and the embeddable Rust knowledge-contributor crate (`crates/harmony-node`) are licensed under **Apache-2.0** so external applications can integrate without copyleft obligations, while `WorkReceipt` JSONL logs are verified offline via Ed25519 over the canonical binary payload (`[peer_id_len u32 LE][peer_id][session_id u64 LE][layer_start u16 LE][layer_end u16 LE][verified_tokens u32 LE][timestamp_ms u64 LE]`).

---

## References & Related Work

- **libp2p**: https://libp2p.io/ (peer networking, DHT)
- **LanceDB**: https://github.com/lancedb/lancedb (vector storage)
- **llama.cpp**: https://github.com/ggerganov/llama.cpp (portable inference)
- **Speculative Decoding**: Leviathan et al., "Fast Inference from Transformers via Speculative Decoding" (ICML 2023)
- **LSH**: Gionis et al., "Similarity Search in High Dimensions via Hashing" (VLDB 1999)
- **Ring Buffers for KV Cache**: Mittal et al., "Pagedattention" (OSDI 2023)
- **INT8 Quantization**: Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference" (CVPR 2018)
