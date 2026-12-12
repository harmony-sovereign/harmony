# Harmony Sovereign

**Peer-to-peer decentralized LLM inference and Federated RAG across everyday home and office hardware over encrypted QUIC.**

[![License: AGPL-3.0 + Commercial](https://img.shields.io/badge/license-AGPL--3.0%20%2B%20Commercial-blue.svg)](LICENSE)
[![Rust Workspace](https://img.shields.io/badge/rust-workspace-orange.svg)](Cargo.toml)
[![TypeScript SDK](https://img.shields.io/badge/npm-%40harmony--sovereign%2Fsdk-cb3837.svg)](sdks/typescript)
[![MCP v2 Server](https://img.shields.io/badge/MCP-%40harmony--sovereign%2Fmcp--server-10b981.svg)](sdks/mcp-server)
[![Python SDK](https://img.shields.io/badge/pypi-harmony--sovereign-3776ab.svg)](sdks/python)

---

<p align="center">
  <img src="docs/assets/github_animated_terminal.gif" alt="Two nodes joining a Harmony swarm over QUIC, splitting layers, and streaming tokens locally" width="100%" />
</p>

---

## Why Harmony Sovereign?

- **Pool Heterogeneous Hardware:** Slice open-weight models (`Qwen 2.5`, `Llama 3.3`, `Mistral`) layer-by-layer across laptops, desktops, and GPUs in pure Rust (`candle` — zero C++/CUDA toolchain required by default).
- **Zero-Config Interactive CLI Wizard:** Launch `harmony` with zero flags to auto-scan hardware, create a swarm, generate a copyable `swarm://<PEER_ID>@<IP>:<PORT>?token=<SECRET>` join URI, and open the live Web Dashboard & Chat Console.
- **Federated RAG & Deep Research:** Keep documents local with hybrid Tantivy BM25 + TurboQuant vector indexing, `RAGRoute` silo pruning, and recursive Starlark sub-query fan-out.
- **Low-Latency QUIC Mesh:** Mutual-TLS QUIC transport (`ASWT` binary activation frames, `f16`/`bf16`/`int8` wire quantization, `DISCO` speculative decoding, and automatic churn failover).
- **Drop-In Ecosystem:** OpenAI-compatible HTTP API (`/v1/chat/completions`, `/v1/models`), TypeScript & Python SDKs, MCP v2 server (`@harmony-sovereign/mcp-server`), Docker Compose, and Kubernetes Kustomize manifests.

---

## Quick Start: 3-Minute Interactive Wizard

### Step 1 — Download, Verify SHA-256 & Launch Machine 1 (Gateway + Worker)

**Windows (`x86_64` PowerShell):**

```powershell
curl.exe -fsSL -O [https://github.com/harmony-sovereign/harmony/releases/latest/download/harmony-windows-x86_64.exe](https://github.com/harmony-sovereign/harmony/releases/latest/download/harmony-windows-x86_64.exe) `
  -O [https://github.com/harmony-sovereign/harmony/releases/latest/download/SHA256SUMS.txt](https://github.com/harmony-sovereign/harmony/releases/latest/download/SHA256SUMS.txt); `
$expected = (Select-String "harmony-windows-x86_64.exe" SHA256SUMS.txt).Line.Split()[0]; `
if ((Get-FileHash .\harmony-windows-x86_64.exe -Algorithm SHA256).Hash -ne $expected) { throw "SHA256 mismatch!" }; `
.\harmony-windows-x86_64.exe --open
```

**macOS (`Apple Silicon / arm64`):**

```bash
curl -fsSL -O [https://github.com/harmony-sovereign/harmony/releases/latest/download/harmony-macos-arm64](https://github.com/harmony-sovereign/harmony/releases/latest/download/harmony-macos-arm64) \
  -O [https://github.com/harmony-sovereign/harmony/releases/latest/download/SHA256SUMS.txt](https://github.com/harmony-sovereign/harmony/releases/latest/download/SHA256SUMS.txt) && \
shasum -a 256 --ignore-missing -c SHA256SUMS.txt && \
chmod +x ./harmony-macos-arm64 && ./harmony-macos-arm64 --open
```

**Linux (`x86_64`):**

```bash
curl -fsSL -O [https://github.com/harmony-sovereign/harmony/releases/latest/download/harmony-linux-x86_64](https://github.com/harmony-sovereign/harmony/releases/latest/download/harmony-linux-x86_64) \
  -O [https://github.com/harmony-sovereign/harmony/releases/latest/download/SHA256SUMS.txt](https://github.com/harmony-sovereign/harmony/releases/latest/download/SHA256SUMS.txt) && \
sha256sum --ignore-missing -c SHA256SUMS.txt && \
chmod +x ./harmony-linux-x86_64 && ./harmony-linux-x86_64 --open
```

> *NVIDIA CUDA builds (`harmony-windows-x86_64-cuda.exe`, `harmony-linux-x86_64-cuda`) and Linux ARM64 (`harmony-linux-arm64`) are also available on [GitHub Releases](https://github.com/harmony-sovereign/harmony/releases/latest), or build from source with `cargo build --release --bin harmony` (requires only Rust and a standard C linker for `ring` — no `cmake`, `libclang`, or CUDA toolkit needed).*

### Step 2 — Complete the 3-Prompt Hardware Wizard

The interactive wizard probes your CPU, RAM, and GPUs, then walks through 3 prompts:

1. **`[Step 1/3] Swarm Role`:** Choose **`[1] Create a new Swarm (Gateway + Worker)`**.
2. **`[Step 2/3] Model Weights & Layer Slice`:** Point to a local `.safetensors`/`.gguf` folder or pick a Hugging Face model (for example `Qwen/Qwen2.5-1.5B-Instruct`), and choose **`[1] auto`** layers so slices split dynamically across nodes.
3. **`[Step 3/3] Resource Allocation`:** Choose **`[1] Balanced`** (donates 50% of available RAM and 80% of usable VRAM after display reserve).

Once `/healthz` is ready, `harmony` opens your browser and prints the ready banner:

```text
=== Harmony Sovereign Ready ===
Dashboard: [http://127.0.0.1:8787/dashboard](http://127.0.0.1:8787/dashboard)
API Token: ••••••••5244
QUIC Mesh: 0.0.0.0:7777
Join URI:  swarm://<PEER_ID>@<LAN_IP>:7777?token=<SECRET>
Next node: run `harmony` on another terminal/machine and choose [2] Join an existing Swarm.
```

- **Web Chat Console:** `http://127.0.0.1:8787/` (Chat, Federated RAG, Deep Research, and file/snippet context drawer)
- **Telemetry Dashboard:** `http://127.0.0.1:8787/dashboard` (live pipeline topology, KV compression, RAG corpus, and Setup & Models advisor)

### Step 3 — Add Machine 2 (or Open a Second Terminal)

- **On a second machine:** Run `harmony`, choose **`[2] Join an existing Swarm (Worker only)`**, and paste the `swarm://<PEER_ID>@<LAN_IP>:7777?token=<SECRET>` Join URI.
- **In a second terminal on the same PC:** Run `harmony` again — it automatically detects port `7777` is already in use, prompts you to press Enter to join the local swarm using an isolated state directory (e.g. `~/.harmony/nodes/port-7779/`), and automatically claims or live-splits the remaining transformer layers.

### Step 4 — Verify the OpenAI-Compatible Endpoint

Copy the `API Token` printed in your startup banner (or inspect `~/.harmony/node-profile.json`) and test `/v1/chat/completions`:

```bash
curl [http://127.0.0.1:8787/v1/chat/completions](http://127.0.0.1:8787/v1/chat/completions) \
  -H "Authorization: Bearer <YOUR_API_TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "swarm-auto",
    "messages": [{"role": "user", "content": "Explain QUIC in one sentence."}]
  }'
```

---

## Explicit CLI Mode & Subcommands

For automation, headless servers, and CI scripts, use explicit subcommands and flags (saved settings in `~/.harmony/node-profile.json` are inherited automatically unless overridden):

```bash
# 1. Probe hardware/LAN mesh and rank models (writes node-profile.json with --apply)
harmony scan --workload coding --preset balanced --apply

# 2. Run the onboarding wizard (--detailed for full options, --start to launch)
harmony setup --detailed --start

# 3. Start a layer-slice worker with INT8 wire compression and local RAG documents
harmony contribute --hf-model Qwen/Qwen2.5-1.5B-Instruct --layers 0-14 \
                   --wire-dtype int8 --knowledge-dir ./notes --listen-addr 0.0.0.0:7777

# 4. Join a second worker with local model weights and automatic slice assignment
harmony contribute --candle-model ./qwen2.5-1.5b/ --layers auto \
                   --bootstrap-peers <PEER_ID>@192.168.1.10:7777

# 5. Serve the OpenAI-compatible HTTP gateway, Web UI, and Prometheus /metrics
harmony serve --bootstrap-peers <PEER_ID>@192.168.1.10:7777 --http-listen-addr 127.0.0.1:8787

# 6. Ask a single federated RAG / inference question from the CLI
harmony chat "How does Harmony Sovereign recover from a silent peer crash?" \
             --bootstrap-peers <PEER_ID>@192.168.1.10:7777

# 7. Benchmark throughput, TTFT, and multi-turn KV prefix reuse (spawns local fallback if no seed)
harmony bench --prompts 8 --max-tokens 64
```

### Optional Hardware Acceleration Features

Compile-time GPU and CPU BLAS backends are opt-in and off by default:

```bash
cargo build --release --features node-daemon/metal       # Apple Silicon / Metal
cargo build --release --features node-daemon/cuda        # NVIDIA CUDA
cargo build --release --features node-daemon/mkl         # Intel oneMKL (x86/x64)
cargo build --release --features node-daemon/accelerate  # Apple Accelerate (macOS)
cargo build --release --features llama-cpp               # Whole-model GGUF via llama.cpp (needs cmake + C++)
```

> **Tip (`RAYON_NUM_THREADS`):** [`.cargo/config.toml`](.cargo/config.toml) defaults `cargo run`/`cargo test` to 1 thread to keep tiny unit-test models fast. For real checkpoints, run the compiled `harmony` binary directly or export `RAYON_NUM_THREADS=<physical-cores>`.

---

## System Architecture Overview

```mermaid
flowchart TB
    subgraph Clients["Clients & Agent Ecosystem"]
        OAI["OpenAI Apps & Drop-In Clients<br/>(Open WebUI / LiteLLM)"]
        TSSDK["TypeScript SDK<br/>(@harmony-sovereign/sdk)"]
        PYSDK["Python SDK<br/>(harmony-sovereign)"]
        MCP["MCP v2 Server<br/>(@harmony-sovereign/mcp-server)"]
    end

    subgraph Gateway["Harmony Sovereign Gateway (harmony serve :8787 / :8000)"]
        CACHE["3-Tier Response Cache<br/>(BLAKE3 Exact + QJL Semantic + Singleflight)"]
        KVC["KVCompass & Queue-Aware Path Solver<br/>(Stage-0 Prefix Affinity + P/D Disaggregation)"]
        DISCO["DISCO Progressive Speculator<br/>(Adaptive Lookahead + Grammar Masking)"]
        RLM["Hermetic Starlark RLM Planner<br/>(Isolated Sub-Queries + Anti-Context-Rot)"]
        CACHE --> KVC --> DISCO
        CACHE --> RLM
    end

    subgraph Mesh["Mutual-TLS QUIC Mesh (UDP :7777, WIRE_VERSION = 5, ASWT Binary Frames)"]
        W0["Tensor-Slice Worker 1<br/>(contribute [0..14) · CandleSliceBackend)"]
        W1["Tensor-Slice Worker 2<br/>(contribute [14..28) · Fused Verify + Early Exit)"]
        EMB["Embedded Rust Contributor<br/>(harmony-node · In-Process Silo)"]
    end

    subgraph Knowledge["Local-First Federated Knowledge Silos"]
        S0["Worker 1 LocalVectorStore<br/>(Tantivy BM25 + TurboQuant 3.5-bit)"]
        S1["Worker 2 LocalVectorStore<br/>(Tantivy BM25 + TurboQuant 3.5-bit)"]
        S2["App-Embedded LocalVectorStore<br/>(LSH Centroids + 2048-bit Lexical Bloom)"]
    end

    OAI & TSSDK & PYSDK & MCP -->|"HTTP / SSE (/v1/chat/completions, /v1/rag/*, /v1/research/deep, /v1/a2a/*, /metrics)"| Gateway
    DISCO -->|"TokenIds + DraftId"| W0
    W0 -->|"ASWT f16 / bf16 / int8 + TurboQuant KV / LoRA"| W1
    W1 -->|"Verified Tokens + Signed WorkReceipt"| DISCO
    RLM & KVC -->|"RAGRoute Pruned Top-N Silos (QUIC)"| W0 & W1 & EMB
    W0 --- S0
    W1 --- S1
    EMB --- S2
```

For full protocol specifications — including `ASWT` zero-copy binary framing (`WIRE_VERSION = 5`), `DISCO` progressive speculation, `KVCompass`, P/D disaggregation, hot-swappable LoRA/DoRA streaming, sub-1.5s churn failover, and history-primed Byzantine execution audits — see [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`crates/protocol`](crates/protocol).

---

## SDKs, MCP Server & OpenAI Compatibility

| Integration | Location | Highlights |
| --- | --- | --- |
| **OpenAI Drop-In API** | [`examples/`](examples) | Set `OPENAI_BASE_URL=http://127.0.0.1:8787/v1` with any OpenAI client; includes [`openai-python`](examples/openai-python), [`openai-typescript`](examples/openai-typescript), [`open-webui`](examples/open-webui), and [`litellm`](examples/litellm). |
| **TypeScript SDK (`@harmony-sovereign/sdk`)** | [`sdks/typescript`](sdks/typescript) | Zero runtime dependencies; native `fetch` + `ReadableStream` SSE, `rag.{query,ingestDocument,listDocuments,deleteDocument}`, `research.deepStream`, and Web Crypto Ed25519 `WorkReceipt` verification. |
| **MCP v2 Server (`@harmony-sovereign/mcp-server`)** | [`sdks/mcp-server`](sdks/mcp-server) | Exposes `swarm_search_knowledge`, `swarm_deep_research`, `rag_ingest_document`, `rag_list_documents`, and `rag_delete_document` over `stdio` and Streamable HTTP (`/mcp`) via `harmony-mcp`. |
| **Python SDK (`harmony-sovereign`)** | [`sdks/python`](sdks/python) | `pip install harmony-sovereign` (`import harmony_sovereign`); full sync (`HarmonySovereignClient`) and async (`AsyncHarmonySovereignClient`) parity with strict `mypy` typing, SSE streaming, RAG corpus lifecycle, and Ed25519 receipt auditing. |
| **Embeddable Rust Crate (`harmony-node`)** | [`crates/harmony-node`](crates/harmony-node) | Embed an in-process mutual-TLS QUIC knowledge contributor (`.reindex()`, LSH + Bloom publishing, hybrid RAG) inside any Rust application. |

### OpenAI Drop-In Quick Snippet

```bash
export OPENAI_BASE_URL="[http://127.0.0.1:8787/v1](http://127.0.0.1:8787/v1)"
export OPENAI_API_KEY="${HARMONY_API_KEY:-local-dev}"
```

### Python SDK Quick Snippet

```bash
pip install harmony-sovereign
```

```python
import harmony_sovereign

with harmony_sovereign.HarmonySovereignClient(base_url="[http://127.0.0.1:8787](http://127.0.0.1:8787)") as client:
    print(client.cluster.status())
```

### Claude Desktop / Cursor / VS Code MCP Snippet

```json
{
  "mcpServers": {
    "harmony": {
      "command": "npx",
      "args": ["-y", "@harmony-sovereign/mcp-server"],
      "env": {
        "HARMONY_GATEWAY_URL": "[http://127.0.0.1:8787](http://127.0.0.1:8787)"
      }
    }
  }
}
```

---

## Agentic Workloads & Tool Orchestration

Harmony Sovereign supports both **inbound** agent access (where IDE agents and multi-agent systems invoke your local swarm) and **outbound** agentic tool loops (where your swarm drives external web search, databases, or third-party APIs).

### Inbound Agent Access (External Agents → Harmony)

- **MCP v2 Server (`@harmony-sovereign/mcp-server`):** Run via `npx -y @harmony-sovereign/mcp-server` (`stdio` default, or `MCP_TRANSPORT=http` for Streamable HTTP at `/mcp` and `/healthz`). Exposes `swarm_search_knowledge`, `swarm_deep_research`, `rag_ingest_document`, `rag_list_documents`, and `rag_delete_document` with `zod/v4` schema validation and recoverable `{ isError: true }` error handling.
- **Agent-to-Agent (`A2A`) Task Delegation:** Discover gateway capabilities at `GET /.well-known/agent.json`, enqueue asynchronous deep-research workflows via `POST /v1/a2a/tasks` (`202 Accepted` JSON or live SSE `status_update` / `artifact_update` events), and poll or replay streams at `GET /v1/a2a/tasks/{id}`.
- **Recursive Starlark Deep Research (`POST /v1/research/deep`):** Decompose complex prompts inside a hermetic client-side Starlark planner (`--max-rlm-iterations`, `--max-sub-queries`) with isolated sub-agent context slices and parallel `SubQueryRequest` fan-out across mesh workers.

### Outbound Agentic Tasks (Harmony → Web Search, Databases & SaaS APIs)

- **OpenAI `tools` & Grammar-Constrained Decoding (`/v1/chat/completions`):** Pass standard `tools`, `tool_choice` (`"none"`, `"auto"`, `"required"`, or `{"type":"function","function":{"name":...}}`), and `response_format` (`"json_object"` or `"json_schema"`). The gateway compiles schemas into `GrammarConstraint` logit masks (`JsonGrammarMasker` + `VocabMaskTable`) enforced during terminal `CandleSliceBackend` verification, returning valid `choices[0].message.tool_calls` (and SSE `delta.tool_calls`) with `finish_reason: "tool_calls"` on the first pass.
- Your application orchestrator executes those structured tool calls against external web search APIs, databases, or third-party MCP servers, appends `role: "tool"` results to `messages`, and calls `/v1/chat/completions` (or `/v1/rag/query`) to synthesize a grounded final answer.

### Security Boundary & Cryptographic Receipts (`HARMONY_RECEIPTS_PATH`)

- **Air-Gapped Core Rust Runtime by Default:** The Rust daemon (`harmony` / `node-daemon`) and embeddable contributor crate (`harmony-node`) **never** initiate outbound web search calls or contact third-party SaaS endpoints on their own. Inter-node tensor forwarding and Federated RAG stay strictly inside your mutual-TLS 1.3 QUIC perimeter (`--cluster-secret`, `--allowed-peers-file`, `--no-lan-discovery`).
- **Opt-In External Integrations at the SDK/MCP Layer:** Outbound internet access, SaaS connectors, and external tool execution live exclusively in your opt-in SDK or MCP orchestrator layer.
- **Verifiable Execution Audit Logs (`HARMONY_RECEIPTS_PATH`):** When the gateway runs with `--audit-log-path` (mirrored by `HARMONY_RECEIPTS_PATH`, default `./data/receipts/work_receipts.jsonl`), every verified decode round appends an Ed25519-signed `WorkReceipt` JSONL entry that SDK clients can verify offline.

<details>
<summary><strong>Expand Full Outbound Tool-Calling + Private RAG + Receipt Verification Examples (Python & TypeScript)</strong></summary>

#### Python (`openai` + `harmony-sovereign`) — Outbound `web_search` + Private RAG + Receipt Verification

```python
import json
import os
from harmony_sovereign import HarmonySovereignClient
from openai import OpenAI

gateway_url = os.environ.get("HARMONY_GATEWAY_URL", "[http://127.0.0.1:8787](http://127.0.0.1:8787)")
api_key = os.environ.get("HARMONY_API_KEY", "local-dev")

openai_client = OpenAI(base_url=f"{gateway_url.rstrip('/')}/v1", api_key=api_key)
harmony = HarmonySovereignClient(base_url=gateway_url, api_key=os.environ.get("HARMONY_API_KEY"))

tools = [{
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search public web documentation (opt-in orchestrator tool).",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}]

messages = [{"role": "user", "content": "Compare public QUIC RFC 9000 defaults with our internal runbook."}]
first = openai_client.chat.completions.create(
    model="swarm-auto", messages=messages, tools=tools, tool_choice="auto"
)

assistant_msg = first.choices[0].message
if first.choices[0].finish_reason == "tool_calls" and assistant_msg.tool_calls:
    call = assistant_msg.tool_calls[0]
    args = json.loads(call.function.arguments)
    public_hits = f"[web_search:{args['query']}] RFC 9000 initial max_udp_payload_size=1200, BBR pacing."
    private_rag = harmony.rag.query("internal QUIC MTU and failover runbook", top_k=3)
    private_ctx = "\n".join(c.text for c in private_rag.chunks)

    messages.extend([
        assistant_msg.model_dump(exclude_none=True),
        {"role": "tool", "tool_call_id": call.id, "content": f"{public_hits}\n\nPrivate RAG:\n{private_ctx}"},
    ])
    final = openai_client.chat.completions.create(model="swarm-auto", messages=messages)
    print(final.choices[0].message.content)

receipts_path = os.environ.get("HARMONY_RECEIPTS_PATH", "./data/receipts/work_receipts.jsonl")
pubkey = os.environ.get("HARMONY_SIGNER_PUBKEY")
if pubkey and os.path.exists(receipts_path):
    summary = harmony.receipts.verify_file(receipts_path, pubkey)
    print(f"Verified {summary.total_verified_tokens} tokens across {len(summary.receipts)} receipts.")
```

#### TypeScript (`openai` + `@harmony-sovereign/sdk`) — Outbound `web_search` + Private RAG + Receipt Verification

```ts
import { existsSync, readFileSync } from "node:fs";
import OpenAI from "openai";
import { HarmonySovereignClient } from "@harmony-sovereign/sdk";

const gatewayUrl = process.env["HARMONY_GATEWAY_URL"] ?? "[http://127.0.0.1:8787](http://127.0.0.1:8787)";
const apiKey = process.env["HARMONY_API_KEY"] ?? "local-dev";

const openai = new OpenAI({
  baseURL: `${gatewayUrl.replace(/\/+$/, "")}/v1`,
  apiKey,
});
const harmony = new HarmonySovereignClient({
  baseUrl: gatewayUrl,
  apiKey: process.env["HARMONY_API_KEY"],
});

const tools: OpenAI.Chat.Completions.ChatCompletionTool[] = [
  {
    type: "function",
    function: {
      name: "web_search",
      description: "Search public web documentation (opt-in orchestrator tool).",
      parameters: {
        type: "object",
        properties: { query: { type: "string" } },
        required: ["query"],
      },
    },
  },
];

const messages: OpenAI.Chat.Completions.ChatCompletionMessageParam[] = [
  {
    role: "user",
    content: "Compare public QUIC RFC 9000 defaults with our internal runbook.",
  },
];
const first = await openai.chat.completions.create({
  model: "swarm-auto",
  messages,
  tools,
  tool_choice: "auto",
});

const choice = first.choices[0];
if (choice?.finish_reason === "tool_calls" && choice.message.tool_calls?.[0]) {
  const call = choice.message.tool_calls[0];
  const args = JSON.parse(call.function.arguments) as { query: string };
  const publicHits = `[web_search:${args.query}] RFC 9000 initial max_udp_payload_size=1200, BBR pacing.`;
  const privateRag = await harmony.rag.query({
    query: "internal QUIC MTU and failover runbook",
    topK: 3,
  });
  const privateCtx = privateRag.chunks.map((c) => c.text).join("\n");

  messages.push(
    {
      role: "assistant",
      content: choice.message.content,
      tool_calls: choice.message.tool_calls,
    },
    {
      role: "tool",
      tool_call_id: call.id,
      content: `${publicHits}\n\nPrivate RAG:\n${privateCtx}`,
    },
  );
  const final = await openai.chat.completions.create({
    model: "swarm-auto",
    messages,
  });
  console.log(final.choices[0]?.message.content);
}

const receiptsPath = process.env["HARMONY_RECEIPTS_PATH"] ?? "./data/receipts/work_receipts.jsonl";
const pubkey = process.env["HARMONY_SIGNER_PUBKEY"];
if (pubkey && existsSync(receiptsPath)) {
  const lines = readFileSync(receiptsPath, "utf8")
    .split(/\r?\n/)
    .filter((l) => l.trim().length > 0);
  const summary = await harmony.receipts.verifyStream(lines, pubkey);
  console.log(
    `Verified ${summary.totalVerifiedTokens} tokens across ${summary.receipts.length} receipts.`,
  );
}
```

</details>

---

## Docker Compose & Kubernetes Deployment

### Docker Compose (2 Workers + Gateway + Prometheus + Grafana)

```bash
cp .env.example .env
docker compose up -d --build
./deploy/compose/smoke_test.sh   # or pwsh ./deploy/compose/smoke_test.ps1 on Windows
```

- **Endpoints:** Gateway `:8000`, Prometheus `:9090`, pre-provisioned Grafana `:3000`
- **NVIDIA GPU Override:** `docker compose -f docker-compose.yml -f deploy/compose/docker-compose.gpu.yml up -d --build`
- **Open WebUI Workspace (`:8080`):** `docker compose -f docker-compose.yml -f examples/open-webui/docker-compose.override.yml up -d`

### Kubernetes (Kustomize)

```bash
# Optional: raise Linux UDP rmem_max/wmem_max (32 MiB), SO_BUSY_POLL, and Jumbo MTU 9000 on nodes
sudo ./deploy/scripts/tune-host-network.sh

# Deploy headless UDP service, worker StatefulSet, gateway Deployment, PDB, and allowlist ConfigMap
kubectl apply -k deploy/k8s/
```

See [`deploy/k8s`](deploy/k8s) and [`deploy/scripts/tune-host-network.sh`](deploy/scripts/tune-host-network.sh) for secret, peer-allowlist, and kernel sysctl configuration.

---

## Configuration Reference

`harmony` loads `.env` automatically when present (explicit CLI flags always take precedence over environment variables, which take precedence over `~/.harmony/config.toml` and `~/.harmony/node-profile.json`). Copy [`.env.example`](.env.example) to `.env` to customize Docker Compose or local daemon defaults.

### Required (Production / Shared Network Deployments)

| Variable | CLI Flag Equivalent | Default | Description |
| --- | --- | --- | --- |
| `HARMONY_CLUSTER_SECRET` | `--cluster-secret` | Required in `.env` (Compose) / unset (CLI; non-loopback auto-generates `~/.harmony/cluster.secret`) | Shared secret deriving keyed BLAKE3 admission proofs on LAN discovery beacons and QUIC `PeerRegister` handshakes. **Override in production** (or mount via `HARMONY_CLUSTER_SECRET_FILE`). |

<details>
<summary><strong>Expand Full Optional Environment Variables Table (Runtime, Compose, SDK & MCP)</strong></summary>

| Variable | Component | Default | Valid Options & Description |
| --- | --- | --- | --- |
| `HARMONY_API_KEY` | `node-daemon`, Compose, TS SDK, MCP | `""` (disabled) | Bearer API key enforced across `/v1/*` and machine-readable `/metrics` (`--api-key`). Set in production whenever binding non-loopback interfaces. |
| `HARMONY_CLUSTER_SECRET_FILE` | `node-daemon` | Unset | File path containing the shared cluster admission secret (`--cluster-secret-file`). |
| `HARMONY_ALLOWED_PEERS_FILE` | `node-daemon` | Unset | Dynamic allowlist file with one 64-char SHA-256 hex peer ID per line (`--allowed-peers-file`). |
| `HARMONY_DNS_SEEDS` | `node-daemon` | `""` | Comma-separated `HOST[:PORT]` or `_quic._udp.<service>` SRV records polled every 5s (`--dns-seed`). |
| `HARMONY_DATA_DIR` | `node-daemon`, TS SDK, MCP | `~/.harmony` | Root directory for `config.toml`, `node-profile.json`, `identity.key`, and `cluster.secret` (`--data-dir`). |
| `HARMONY_WIRE_DTYPE` | `node-daemon` | `f16` | `f16` \| `bf16` \| `int8` \| `f32` — inter-stage activation wire dtype on native `CandleSliceBackend` hops (`--wire-dtype`). |
| `HARMONY_UDP_BUSY_POLL_US` | `node-daemon` | `50` | Linux `SO_BUSY_POLL` microseconds (`0` disables; ignored on non-Linux or unprivileged containers; `--udp-busy-poll-us`). |
| `HARMONY_STAGE_TIMEOUT_SECS` | `node-daemon` | `60` (chained) / `45` (single) | Integer `>= 1` seconds for per-stage forward/prefill RPC timeouts (`--stage-timeout-secs`). |
| `HARMONY_LOCAL_MIRROR` | `node-daemon` | `./models` | Local folder or internal mirror base URL when `--trusted-providers` includes `local-mirror`. |
| `RAYON_NUM_THREADS` | `node-daemon`, Compose | `4` (Compose) / physical cores (CLI) | CPU thread-pool width for pure-Rust Candle matmuls and TurboQuant kernels. |
| `RUST_LOG` | `node-daemon`, Compose, K8s | `info` | `error` \| `warn` \| `info` \| `debug` \| `trace` or `tracing_subscriber` filter string. |
| `NO_COLOR` | `node-daemon` | Unset | Any non-empty value disables multi-frame ANSI intro banner animation. |
| `HARMONY_IMAGE` | `docker-compose.yml` | `harmony:local` | Container image tag (set to `ghcr.io/harmony-sovereign/harmony:latest` to pull prebuilt multi-arch releases). |
| `MODEL_DIR` | `docker-compose.yml` | `./models` | Host weights folder mounted at `/models:ro` (leave empty for deterministic mock mode). |
| `TOTAL_LAYERS` | `docker-compose.yml` | `28` | Transformer layer count passed to `--total-layers` in Docker Compose. |
| `WORKER_1_LAYERS` / `WORKER_2_LAYERS` | `docker-compose.yml`, GPU override | `0-14` / `14-28` | Half-open `START-END` layer slice (or `auto`) assigned to Compose workers. |
| `LAYER_MEM_MB` | `docker-compose.yml` | `16` (Compose) / `512` (CLI) | Per-layer memory estimate in MB for slice budgeting (`--layer-mem-mb`). |
| `CONTRIBUTE_VRAM_GB` | `docker-compose.gpu.yml` | `8` | GPU VRAM budget in GB pledged per worker container in the NVIDIA GPU Compose override. |
| `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD` | `docker-compose.yml` | `admin` / `admin` | Initial Grafana administrator credentials on `:3000`. |
| `HARMONY_GATEWAY_URL` (`HARMONY_URL`) | TS SDK, MCP, smoke tests, examples | `http://127.0.0.1:8787` (CLI) / `http://127.0.0.1:8000` (Compose) | Base HTTP(S) URL of the `harmony serve` gateway (`HARMONY_URL` takes precedence when both are set). |
| `MCP_TRANSPORT` | `@harmony-sovereign/mcp-server` | `stdio` | `stdio` or `http` (Streamable HTTP at `/mcp`). |
| `MCP_HTTP_HOST` / `MCP_HTTP_PORT` | `@harmony-sovereign/mcp-server` | `127.0.0.1` / `3333` | Bind host (IP/hostname without port) and TCP port when `MCP_TRANSPORT=http`. |
| `HARMONY_RECEIPTS_PATH` | Smoke tests, TS example | `./data/receipts/work_receipts.jsonl` | Path to canonical JSONL `WorkReceipt` audit log emitted via `--audit-log-path`. |
| `HARMONY_SIGNER_PUBKEY` | `examples/openai-typescript` | `""` | Optional 64-char hex or base64 Ed25519 gateway verifying key for offline receipt signature verification. |

</details>

---

## Repository Layout, Testing & Dual Licensing

### Directory Structure

```text
harmony/
├── crates/
│   ├── protocol/         # Wire types, ASWT binary framing, TurboQuant codecs, Ed25519 receipts
│   ├── control-plane/    # QUIC mTLS transport, peer registry, gossip, admission, P2P shard sync
│   ├── knowledge-plane/  # Multi-modal extractors, Tantivy BM25 + TurboQuant store, RAGRoute, rerankers
│   ├── compute-plane/    # CandleSliceBackend, DISCO speculation, LoRA/DoRA registry, early exit, tokenizers
│   ├── latency-engine/   # Path solver, KVCompass, P/D scheduler, prefill planner, quantizer, audits
│   ├── harmony-node/     # Embeddable Rust knowledge-contributor crate
│   └── node-daemon/      # `harmony` CLI, wizard, HTTP API, Web UI (`web/`), Starlark RLM, orchestrator
├── sdks/                 # TypeScript (`@harmony-sovereign/sdk`), Python (`harmony-sovereign`), MCP (`@harmony-sovereign/mcp-server`), test vectors
├── deploy/               # Compose overrides/smoke tests, Prometheus/Grafana, Kustomize (`k8s/`), `tune-host-network.sh`
├── examples/             # OpenAI Python/TypeScript clients, Open WebUI override, LiteLLM proxy config
└── .github/workflows/    # CI gate (`ci.yml`) and multi-arch release pipeline (`release.yml`)
```

### Workspace Tests

```bash
# Rust workspace unit & integration suites
cargo test --workspace

# Web UI (strict TypeScript + esbuild bundles + Vitest)
pnpm --dir crates/node-daemon/web run typecheck
pnpm --dir crates/node-daemon/web run build
pnpm --dir crates/node-daemon/web test

# TypeScript SDK & MCP v2 server
pnpm --dir sdks/typescript test
pnpm --dir sdks/mcp-server test

# Python SDK (pytest + mypy --strict + ruff)
uv run --directory sdks/python --extra dev pytest
uv run --directory sdks/python --extra dev mypy --strict src tests
uv run --directory sdks/python --extra dev ruff check src tests

# Container & Kubernetes manifest validation
docker compose config --quiet
docker compose -f docker-compose.yml -f deploy/compose/docker-compose.gpu.yml config --quiet
kubectl apply --dry-run=client -k deploy/k8s/
```

<details>
<summary><strong>Optional Real-Checkpoint Test Variables (Test Fixtures Only)</strong></summary>

Real-model integration suites (`candle_swarm::real_checkpoint_end_to_end`, `qwen_inference_quality`, and optional `llama_backend_tests`) read the following test-only environment variables when present (kept out of `.env.example` so production deployments stay clean):

| Test Variable | Read By | Default / Fallback |
| --- | --- | --- |
| `HARMONY_TEST_MODEL_DIR` | `crates/node-daemon/tests/{candle_swarm,qwen_inference_quality}.rs` | `./models/qwen_2_5_1_5` |
| `HARMONY_REAL_MODEL` | `crates/node-daemon/tests/{candle_swarm,qwen_inference_quality}.rs` | `<HARMONY_TEST_MODEL_DIR>/model.safetensors` |
| `HARMONY_REAL_TOKENIZER` | `crates/node-daemon/tests/{candle_swarm,qwen_inference_quality}.rs` | `<HARMONY_TEST_MODEL_DIR>/tokenizer.json` |
| `HARMONY_TEST_GGUF` | `crates/compute-plane/src/llama_backend_tests.rs` | Skips test when unset (requires `--features llama-cpp`) |

</details>

### Dual Licensing & Contributions

Harmony Sovereign is **dual-licensed** ([`LICENSE`](LICENSE)):

- **Community / Home / Open-Source Edition (`AGPL-3.0-only`):** Free for personal, home, educational, and open-source use under the GNU Affero General Public License v3.0 ([`LICENSE-AGPL`](LICENSE-AGPL)).
- **Commercial / Office / Enterprise Edition ([`COMMERCIAL.md`](COMMERCIAL.md)):** Required for business, office, or commercial deployments without AGPL-3.0 copyleft obligations, as well as SLAs, enterprise extensions, and air-gapped bundles.
- **Contributor License Agreement ([`CLA.md`](CLA.md)):** External pull requests require agreeing to the terms in [`CLA.md`](CLA.md).