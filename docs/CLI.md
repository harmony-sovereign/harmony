# Harmony Sovereign CLI Reference

Complete command-line, environment-variable, and multi-node deployment reference for `harmony` (`node-daemon`) and `harmony-mcp` (`@harmony-sovereign/mcp-server`).

---

## 1. Invocation Modes, Flag Ordering & Precedence

### Bare TTY Launch vs. Explicit Subcommands

- **Interactive Wizard (TTY, zero flags):** Running `harmony` (or `.\harmony.exe` on Windows) without a subcommand or operational overrides launches the 3-step hardware probe and configuration wizard (`~/.harmony/config.toml`), or offers `[Enter]` reload on subsequent starts.
- **Explicit Subcommands:** Headless servers, Docker Compose, Kubernetes, and automation scripts pass explicit subcommands (`contribute`, `serve`, `chat`, `bench`, `scan`, `setup`, `invite`).

### `clap` Flag Ordering Rule

Because `harmony` uses `clap` subcommands, **`global = true` flags** (`--layers`, `--join`, `--air-gapped`, `--api-key-file`, `--cluster-secret-file`, `--http-tls-cert`, `--http-tls-key`, `--rag-private`, `--open`, etc.) may appear either before or after the subcommand, whereas **non-global root flags** (`--listen-addr`, `--bootstrap-peers`, `--hf-model`, `--candle-model`, `--model-path`, `--local-runtime-url`, `--tokenizer-path`, `--contribute-ram-gb`, `--contribute-vram-gb`, `--knowledge-dir`, `--mode`, etc.) **must appear before the subcommand**:

```bash
# Correct: non-global flags before `serve` / `contribute`
harmony --hf-model Qwen/Qwen2.5-7B-Instruct --listen-addr 0.0.0.0:7777 --layers auto serve --http-listen-addr 127.0.0.1:8787
```

### Configuration Precedence

1. **Explicit CLI flags** (`--api-key-file`, `--layers`, `--wire-quant`, `--wire-dtype`, ...)
2. **Environment variables & `.env`** (`HARMONY_*`, `RAYON_NUM_THREADS`, `RUST_LOG` — `.env` in CWD is auto-loaded via `dotenvy`)
3. **Persisted Wizard & Advisor state** (`~/.harmony/config.toml` including optional `wire_quant` and `~/.harmony/node-profile.json` — inherited when CLI flags are omitted)
4. **Built-in safe defaults** (`127.0.0.1:8787` HTTP, `0.0.0.0:7777` QUIC, `fp16` wire via `DEFAULT_WIRE_QUANT`, `auto` TurboQuant KV, `huggingface` provider)

### Persistent State Layout (`--data-dir` / `HARMONY_DATA_DIR`, default `~/.harmony`)

```text
~/.harmony/
├── config.toml            # Wizard topology, model source, resource pledges (0600 / owner DACL)
├── node-profile.json      # Hardware advisor profile & hashed/revealed api_token state (0600 / owner DACL)
├── identity.key           # Self-signed TLS 1.3 cert + Ed25519 PKCS#8 key for :7777 (`HARMONY_ID_V1`)
├── cluster.secret         # 256-bit CSPRNG hex cluster admission secret (0600 / owner DACL)
├── receipt-signing.key    # 32-byte CSPRNG Ed25519 signing seed for `WorkReceipt`s (0600 / owner DACL)
├── revoked-peers.txt      # Live denylist populated by `POST /v1/swarm/peers/{peer_id}/revoke`
└── nodes/
    └── port-<PORT>/       # Isolated state directory for co-located secondary local workers
```

---

## 2. Subcommand Reference

| Subcommand | Role / Mode | Subcommand-Specific Flags | Description |
| --- | --- | --- | --- |
| *(none — TTY)* | Interactive Wizard | *(none)* | Runs the 3-step hardware wizard or reloads `~/.harmony/config.toml`. |
| `contribute` | `NodeMode::SwarmNode` | *(uses root flags)* | Hosts transformer layers (and optional `--knowledge-dir` RAG silo) without running an HTTP gateway or driving queries. Auto-enables `--layers auto` when `--hf-model` or `--candle-model` is set without `--layers`. |
| `serve` | `NodeMode::Hybrid` (or `--mode client`) | `--http-listen-addr <HOST:PORT>` (default `127.0.0.1:8787`) | Starts the OpenAI-compatible HTTP(S) gateway, Web Chat Console (`/`), Telemetry Dashboard (`/dashboard`), A2A endpoints, and Prometheus `/metrics`. |
| `chat [TEXT]` | `NodeMode::Client` | Positional `[TEXT]` (falls back to `--query`) | Runs a single distributed inference / Federated RAG prompt and prints the answer to stdout. |
| `bench` | `NodeMode::Client` | `--prompts <N>` (default `8`), `--max-tokens <T>` (default `64`) | Runs a deterministic throughput, TTFT, and KV prefix reuse benchmark (spawns a local 2-stage fallback if no bootstrap peers are configured). |
| `scan` | Offline / Probe | `--workload <coding\|security\|general\|all-rounder>` (default `all-rounder`), `--preset <light\|balanced\|dedicated>` (default `balanced`), `--json`, `--apply` | Scans CPU/RAM/GPUs and LAN mesh capacity, ranks model blueprints, and prints launch commands (`--apply` persists `node-profile.json`). |
| `setup` | Interactive Onboarding | `--detailed`, `--start` | Runs the 2-step Simple onboarding advisor (`--detailed` unlocks RAM/VRAM/thread/provider overrides; `--start` launches immediately after saving). |
| `invite` | Invite Generator | `--ttl <DURATION>` (default `1h`; e.g. `15m`, `24h`, `7d`, or seconds), `--host <HOST>`, `--port <PORT>` | Emits a time-bounded BLAKE3-signed `swarm://<PEER_ID>@<HOST>:<PORT>?exp=<UNIX>&sig=<HEX>` URI without exposing the raw cluster secret. |

---

## 3. Complete Flag & Environment Variable Reference

### Table A — Security, Cluster Admission, TLS & Air-Gap Flags

| CLI Flag | Env Var | Default | Description |
| --- | --- | --- | --- |
| `--air-gapped` | `HARMONY_AIR_GAPPED` | `false` | Enclave mode: blocks Hugging Face HTTP egress, disables UDP LAN beacons (conflicts with `--lan-discovery`), strips remote providers, rejects non-loopback `--dns-seed`, gates `/.well-known/agent.json`, defaults `--rag-private=true`, and blocks loopback HTTP redirects. |
| `--join <SWARM_URI>` | — | Unset | Joins an existing swarm via `swarm://<PEER_ID>@<HOST>:<PORT>?token=<SECRET>` or expiring `?exp=<UNIX>&sig=<HEX>`. |
| `--cluster-secret-file <PATH>` | `HARMONY_CLUSTER_SECRET_FILE` | Unset | Reads the shared 256-bit cluster admission secret from a file (preferred over `--cluster-secret`). |
| `--cluster-secret <SECRET>` | `HARMONY_CLUSTER_SECRET` | Auto-generated `~/.harmony/cluster.secret` on seed | Shared secret deriving keyed BLAKE3 admission proofs. Passing on `argv` logs an OS process-table warning; prefer `--cluster-secret-file`. |
| `--allow-unauthenticated-cluster` | — | `false` | Explicitly permits binding without a `cluster_secret` or allowlist (local testing only; `HARMONY_ALLOW_UNAUTHENTICATED_SWARM` is rejected). |
| `--allowed-peers <PEER_ID,...>` | — | Empty | Comma-separated allowlist of exact 64-char SHA-256 hex `PeerId`s permitted to connect. |
| `--allowed-peers-file <PATH>` | `HARMONY_ALLOWED_PEERS_FILE` | Unset | Dynamically reloaded newline-delimited peer allowlist (`#` comments supported); removals disconnect active peers immediately. |
| `--api-key-file <PATH>` | `HARMONY_API_KEY_FILE` | Unset | Reads the HTTP gateway Bearer token from a file (preferred over `--api-key`). |
| `--api-key <SECRET>` | `HARMONY_API_KEY` | Auto-generated 256-bit CSPRNG token on `serve` | Bearer token enforced on `/v1/*`, `/metrics`, and credential endpoints. Passing on `argv` logs a process-table warning. |
| `--print-token` | — | `false` | Prints the active API token from `node-profile.json` if not yet revealed (otherwise fails closed and instructs `--rotate-token`), then exits. |
| `--rotate-token` | — | `false` | Generates a fresh 256-bit CSPRNG API token in `node-profile.json`, invalidating the previous token. |
| `--rotate-all-secrets` | — | `false` | Regenerates both the 256-bit API token and the auto-managed `cluster.secret`. |
| `--export-credentials [PATH]` | — | `harmony-credentials.env` (when flag passed without value) | Exports credentials (`0600` on Unix / owner DACL on Windows; JSON when ending in `.json`). Refuses if already revealed unless paired with `--rotate-token` or `--rotate-all-secrets`. |
| `--http-tls-cert <PEM_PATH>` | `HARMONY_HTTP_TLS_CERT` | Unset | PEM X.509 certificate chain enabling native `rustls` HTTPS on `serve` (requires `--http-tls-key`). |
| `--http-tls-key <PEM_PATH>` | `HARMONY_HTTP_TLS_KEY` | Unset | PEM private key matching `--http-tls-cert` (requires `--http-tls-cert`). |
| `--allow-remote-credential-reveal` | — | `false` | Allows `/v1/swarm/credentials/reveal` and `/v1/swarm/token/rotate` over non-loopback cleartext HTTP (not recommended; use HTTPS). |
| `--require-auth-agent-card` | `HARMONY_REQUIRE_AUTH_AGENT_CARD` | `false` (`true` under `--air-gapped`) | Requires Bearer auth + rate limiting on `GET /.well-known/agent.json`. |
| `--rate-limit-rpm <N>` | — | Unset | Per-client sliding-window RPM limit (`>= 1`). Note: failed auth attempts are always throttled at 30 RPM per IP. |
| `--trusted-proxies <CIDR,...>` | `HARMONY_TRUSTED_PROXIES` | Empty | CIDR ranges / single IPs trusted to supply `X-Forwarded-For` / `X-Real-IP`. Untrusted sources always rate-limit by TCP socket IP. |
| `--cors-allow-origins <ORIGIN,...>` | `HARMONY_CORS_ORIGINS` | Empty (deny cross-origin) | Explicit `http://` or `https://` browser origins allowed for CORS (wildcards `*` and `null` are rejected). |
| `--audit-log-path <FILE>` | — | Unset | Appends canonical JSONL Ed25519-signed `WorkReceipt` records (`0600` / owner DACL). |

### Table B — Model Sources, Integrity & Hardware Pledges

| CLI Flag | Env Var | Default | Description |
| --- | --- | --- | --- |
| `--hf-model <REPO_ID>` | — | Unset | Hugging Face repo ID (e.g. `Qwen/Qwen2.5-1.5B-Instruct` or `org/repo@<40-hex-sha>`). Conflicts with `--candle-model`, `--model-path`, `--local-runtime-url`. |
| `--hf-gguf-file <FILENAME>` | `HARMONY_HF_GGUF_FILE` | Unset | Specific quantized `.gguf` artifact (or split-shard prefix) to fetch from `--hf-model` without requiring `.safetensors` / `config.json`. |
| `--hf-revision <REV>` | `HARMONY_HF_REVISION` | Unset | Git revision (40-hex commit SHA, tag, or branch) for `--hf-model`. |
| `--hf-cache-dir <PATH>` | — | Default HF cache | Cache directory for `--hf-model` downloads (requires `--hf-model`). |
| `--candle-model <PATH>` | — | Unset | Local pure-Rust Candle model: single `.gguf` (including MoE such as `Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf` alongside `tokenizer.json` and `config.json` in the same directory), split-shard GGUF (`*-00001-of-0000N.gguf` or directory), `.safetensors` next to `config.json`, or directory of safetensors shards. |
| `--candle-draft-model <PATH>` | — | Unset | Local Candle draft model for speculative decoding (same vocab as `--tokenizer-path`). |
| `--model-path <PATH>` | — | Unset | Whole-model GGUF worker via `--features llama-cpp` (requires `cmake` + C++ toolchain). |
| `--local-runtime-url <URL>` | — | Unset | Loopback runtime bridge (Ollama, `llama-server`, LM Studio), e.g. `http://127.0.0.1:11434`. |
| `--embedding-model <NAME>` | — | Runtime default | Embedding model name on `--local-runtime-url`. |
| `--draft-model <NAME>` | — | Runtime default | Draft model name on `--local-runtime-url`. |
| `--tokenizer-path <PATH>` | — | Auto-resolved / byte-level | Path to Hugging Face `tokenizer.json` (nodes must match `vocab_fingerprint` to join). |
| `--require-model-checksums` | `HARMONY_REQUIRE_MODEL_CHECKSUMS` | `false` | Requires `SHA256SUMS` manifest or Hugging Face LFS `X-Linked-Etag` SHA-256 verification on all model artifacts. |
| `--allow-model-symlinks` | `HARMONY_ALLOW_MODEL_SYMLINKS` | `false` | Allows symlinked model/tokenizer/LoRA files if canonical target stays inside the model/cache root. |
| `--trusted-providers <PROVIDER,...>` | — | `huggingface` | Comma-separated allowlist (`huggingface`, `local-mirror`, `ollama`, `nvidia-ngc`). |
| `--p2p-weights` | — | `false` | Streams `.safetensors` and `.gguf` shards from mesh peers over QUIC with per-chunk + root BLAKE3/SHA-256 verification before Hugging Face HTTP fallback. |
| `--layers <START-END\|auto>` | — | Unset | Half-open transformer layer slice (`0-14`) or `auto`. |
| `--allow-layer-overlap` | `HARMONY_ALLOW_LAYER_OVERLAP` | `false` | Opt-in for overlapping manual `--layers` slices (intentional replicas / standbys / shadow-audit peers). Without it, the coordinator fails closed with `PlannerState::Conflict` and rejects the colliding registration. |
| `--auto-layers` (`--auto-assign-layers`) | — | `false` | Requests highest-priority uncovered slice fitting memory budget (conflicts with `--layers`). |
| `--total-layers <N>` | — | Inferred from model/peers | Explicit model layer count (must be `>= 1`). |
| `--contribute-ram-gb <GB>` | — | 50% available RAM | Pledged system RAM budget in GB. |
| `--contribute-vram-gb <GB>` | — | `0` (or free VRAM minus 350 MB on GPU builds) | Pledged discrete GPU VRAM budget in GB. |
| `--vram-budget-mb <MB>` | `HARMONY_VRAM_BUDGET_MB` | Auto-probed usable VRAM minus `350 MB` | Explicit usable GPU VRAM budget in MiB for hybrid layer/KV placement. |
| `--ram-offload-mb <MB>` | `HARMONY_RAM_OFFLOAD_MB` | `0` (strict VRAM-only) | Explicit host system-RAM ceiling in MiB for overflow transformer layers and cold `TurboQuant` KV blocks via double-buffered H2D staging. |
| `--kv-vram-reserve-mb <MB>` | `HARMONY_KV_VRAM_RESERVE_MB` | Auto-derived after weight + workspace + staging | Explicit GPU VRAM reserve in MiB for resident KV cache. |
| `--gpu-index <INDICES>` | `HARMONY_GPU_INDEX` | All detected GPUs | Comma-separated PCI-ordered CUDA GPU indices to target (e.g. `0` or `1`). |
| `--offload-mode <MODE>` | `HARMONY_OFFLOAD_MODE` | `auto` | Phase-aware offload execution mode: `auto`, `always-cpu-ram`, or `always-gpu-prefetch`. |
| `--moe-split-mode <MODE>` | `HARMONY_MOE_SPLIT_MODE` | `auto` | MoE tensor partitioning policy: `auto`, `layer`, or `role-aware`. |
| `--moe-cpu-repack <MODE>` | `HARMONY_MOE_CPU_REPACK` | `auto` | MoE CPU cache-line repacking policy: `auto`, `on`, `off`, or `force`. |
| `--moe-vram-policy <POLICY>` | `HARMONY_MOE_VRAM_POLICY` | `adaptive` | MoE GPU expert cache placement policy: `adaptive` (VRAM-first LRU/EWMA promotion) or `legacy` (static `0..K` cutoff). |
| `--prefill-chunk-size <TOKENS>` | `HARMONY_PREFILL_CHUNK_SIZE` | Auto (VRAM-guarded) | Explicit prefill chunk size in tokens (`>= 1`). |
| `--gpu-keepalive <MODE>` | `HARMONY_GPU_KEEPALIVE` | `off` | Unprivileged 1×1 CUDA keepalive pulse during CPU/network idle gaps: `off`, `auto`, or `on`. |
| `--calibrate-startup <BOOL>` | `HARMONY_CALIBRATE_STARTUP` | `true` | Runs a bounded (`<= 150 ms`) startup hardware micro-calibration cached per device fingerprint. |
| `--ram-page-cache-reserve-mb <MB>` | `HARMONY_RAM_PAGE_CACHE_RESERVE_MB` | Auto (`mmap` reserve) | Explicit OS page-cache RAM reserve in MiB for `mmap` GGUF shards (`0` when `no_mmap` is set). |
| `--moe-expert-replicas <N>` | `HARMONY_MOE_EXPERT_REPLICAS` | `2` | Maximum hot-expert replica slots per layer (`1..=16`). |
| `--layer-mem-mb <MB>` | — | `512` | Estimated memory per layer in MB for slice sizing when `--total-layers` is used without measured weights. |
| `--max-slice-layers <N>` | — | `8` | Upper bound on layers assigned to one slice request. |
| `--rebalance-on-join <BOOL>` | — | `true` | Live-splits the most-loaded worker's slice when a `--layers auto` worker joins a 100%-covered cluster. |

### Table C — Federated RAG, Privacy ACLs & Deep Research

| CLI Flag | Env Var | Default | Description |
| --- | --- | --- | --- |
| `--knowledge-dir <PATH>` | — | Unset | Indexes Markdown, text, JSON, CSV/TSV, source code, PDF, and image/audio metadata into `LocalVectorStore`. |
| `--allow-remote-rag-write` | `HARMONY_ALLOW_REMOTE_RAG_WRITE` | `false` | Permits remote QUIC peers to ingest/delete docs (`RagIngestRequest` / `RagDocDeleteRequest`). Disabled by default. |
| `--rag-private[=BOOL]` | `HARMONY_RAG_PRIVATE` | `true` under `--air-gapped` or gateway-only local corpus; else `false` | Suppresses `PublishCentroids` and rejects remote QUIC RAG reads from peers outside `--rag-allowed-peers`. |
| `--rag-allowed-peers <PEER_ID,...>` | `HARMONY_RAG_ALLOWED_PEERS` | Empty | Explicit allowlist of `PeerId`s permitted to query/list (and write if `--allow-remote-rag-write`) RAG over QUIC. |
| `--rag-top-k <K>` | — | `3` | Context chunks retrieved for CLI `--query`. |
| `--rag-route-top-peers <N>` | — | `3` (`1..=64`) | Maximum knowledge silos queried per `RAGRoute` federated lookup. |
| `--rag-rerank-top-k <K>` | — | `5` (`1..=32`) | Maximum reranked chunks retained by gateway `ChunkReranker`. |
| `--rag-max-context-tokens <TOKENS>` | — | `1500` (or workload preset) | Extractive context token budget retained after anti-context-rot U-curve ordering. |
| `--rag-contextual-enrichment` | — | `false` | Enables ingestion-time local LLM chunk summary enrichment. |
| `--query <TEXT>` | — | Unset | Runs a single Federated RAG / inference prompt (requires `--mode client` or `hybrid`). |
| `--deep-research` | — | `false` | Routes `--query` through the sandboxed Starlark recursive planner. |
| `--rlm-context-threshold-chars <CHARS>` | — | `16000` | Auto-triggers recursive planner when retrieved context exceeds this character threshold. |
| `--max-rlm-iterations <N>` | — | `3` (clamped `1..=5`) | Maximum Starlark planner iterations. |
| `--max-sub-queries <N>` | — | `16` | Cumulative sub-query cap across all planner iterations. |
| `--rlm-max-concurrency <N>` | — | Auto-sized to active replicas | Caps parallel Starlark sub-query fan-out. |
| `--rlm-script <PATH>` | — | Built-in `DEFAULT_SCRIPT` | Custom Starlark planner script path. |

### Table D — QUIC Mesh, Wire Quantization, Speculation, Caching, LoRA, Early Exit & Governance

| CLI Flag | Env Var | Default | Description |
| --- | --- | --- | --- |
| `--mode <MODE>` | — | `hybrid` (`swarm-node` on `contribute`, `client` on `chat`/`bench`) | `swarm-node`, `client`, or `hybrid`. |
| `--listen-addr <HOST:PORT>` | — | `0.0.0.0:7777` | UDP listen address for QUIC transport. |
| `--bootstrap-peers <[PEER_ID@]HOST:PORT,...>` | — | Empty | Comma-separated seed peers (pin identity with `PEER_ID@HOST:PORT`). |
| `--dns-seed <HOST[:PORT]>` | `HARMONY_DNS_SEEDS` | Empty | Repeatable A/AAAA or `_quic._udp` SRV DNS discovery seeds polled every 5s. |
| `--lan-discovery` / `--no-lan-discovery` | — | Auto on private/loopback `--listen-addr`; off on public or `--air-gapped` | Controls UDP `:7778` signed LAN discovery beacons. |
| `--wire-dtype <DTYPE>` | `HARMONY_WIRE_DTYPE` | `f16` | Explicit low-level activation dtype override (`f16`, `bf16`, `int8`, or `f32`; takes precedence over `--wire-quant`). |
| `--wire-quant <MODE>` | `HARMONY_WIRE_QUANT` | `fp16` | Activation wire quantization policy (`fp16`, `aswt-int8`, `int8`, or `auto`: keeps sub-1ms loopback in `fp16` and promotes `>= 1 ms` or non-loopback hops to per-token symmetric `int8` with automatic `fp16` fallback on legacy peers). Also persisted via `wire_quant` in `~/.harmony/config.toml`. |
| `--spillover-policy <POLICY>` | `HARMONY_SPILLOVER_POLICY` | `gpu-preferred` | CPU/GPU hot-path placement policy: `gpu-preferred` (excludes CPU-only workers when GPUs cover `[0, total_layers)` and retains them as warm standbys), `allow-cpu-hot-path`, or `gpu-only`. |
| `--allow-cpu-hot-path` | `HARMONY_ALLOW_CPU_HOT_PATH` | `false` | Shorthand override for `--spillover-policy allow-cpu-hot-path` (testing / explicit mixed CPU+GPU routing). |
| `--force-pipeline-stages <N>` | `HARMONY_FORCE_PIPELINE_STAGES` | Unset | Caps per-node auto-slice width to `ceil(total_layers / N)` to force an `N`-stage split for testing. |
| `--kv-quant <MODE>` | — | `auto` | `auto` (~5× TurboQuant on CPU, FP16 on GPU), `turboquant`, or `fp16`. |
| `--enable-quantization <BOOL>` | — | `true` | Legacy toggle (`false` selects `f32` when `--wire-dtype` is omitted). |
| `--udp-busy-poll-us <US>` | `HARMONY_UDP_BUSY_POLL_US` | `50` | Linux `SO_BUSY_POLL` microseconds (`0` disables). |
| `--quic-timeout-ms <MS>` | — | `5000` | Per-hop QUIC control/RPC timeout (ms). |
| `--stage-timeout-secs <SECS>` | `HARMONY_STAGE_TIMEOUT_SECS` | `60` chained / `45` single | Stage forward/prefill RPC timeout (`>= 1` sec). |
| `--mtu-profile <PROFILE>` | `HARMONY_MTU_PROFILE` | `lan` (`1452`) | Overlay-safe DPLPMTUD upper-bound profile: `lan` (`1452`), `wifi` (`1360`), or `vpn-overlay` (`1280`), with automatic blackhole floor `1200`. Overridden by explicit `--mtu-upper-bound`. |
| `--quic-idle-timeout-ms <MS>` | — | `5000` | QUIC connection idle timeout (ms). |
| `--quic-keep-alive-ms <MS>` | — | `1000` | QUIC keep-alive interval (ms). |
| `--ping-interval-ms <MS>` | — | `2000` | RTT ping and heartbeat interval (ms). |
| `--session-ttl-secs <SECS>` | — | `600` | Idle KV session eviction TTL (seconds). |
| `--generate-tokens <N>` | — | `32` | Demo token count (`0` disables startup demo). |
| `--swarm-wait-secs <SECS>` | — | `120` | Client wait timeout for full pipeline layer coverage. |
| `--simulate-wan-rtt-ms <MS>` / `--simulate-wan-jitter-ms <MS>` | — | `0` / `0` | Artificial WAN latency and jitter injection for testing. |
| `--specu-draft-k <K>` | — | `5` | Baseline speculative decoding draft length. |
| `--specu-progressive <BOOL>` | — | `true` | RTT- and confidence-adaptive lookahead starting at `gamma = 2`. |
| `--specu-max-lookahead <N>` | — | `8` (`1..=16`) | Maximum speculative lookahead depth `gamma`. |
| `--specu-min-draft-prob <P>` | — | `0.25` | Minimum token draft probability before halting drafting early. |
| `--fused-verify <BOOL>` | — | `true` | Verifies drafts on the terminal stage inside forward call. |
| `--direct-chaining <BOOL>` | — | `true` | Forwards activations directly peer-to-peer between stages. |
| `--response-cache-entries <N>` | — | `256` | BLAKE3 exact-match LRU capacity (`0` disables). |
| `--semantic-cache-threshold <F>` | — | Unset | Opt-in TurboQuant QJL cosine similarity threshold in `(0.0..=1.0]`. |
| `--node-role <ROLE>` | — | `auto` | P/D specialization override: `auto`, `prefill`, `decode`, or `balanced`. |
| `--prefill-disagg-threshold <TOKENS>` | — | `256` | Prompt token threshold for disaggregated Prefill/Decode (`0` disables). |
| `--lora-dir <PATH>` | — | Unset | Directory of hot-swappable LoRA / DoRA Safetensors adapters. |
| `--lora-cache-mb <MB>` | — | `512` | Resident LoRA / DoRA adapter LRU capacity (MB). |
| `--early-exit-threshold <F>` | — | `1.0` (disabled) | Confidence margin in `[0.0..=1.0]` for stage-boundary early exit. |
| `--audit-rate <RATE>` | — | `0.05` | Baseline shadow-audit probability (`0..=1`). |
| `--audit-min-sample-rate <RATE>` | — | `0.05` | Minimum risk-adaptive shadow audit probability for high-reputation peers. |
| `--contributor-priority <BOOL>` | — | `true` | Prioritizes verified contributors ahead of pure consumers under gateway contention. |
| `--max-concurrent-generations <N>` | — | `4` | Maximum concurrent gateway generations admitted before queuing. |
| `--data-dir <PATH>` | `HARMONY_DATA_DIR` | `~/.harmony` | Persistent state directory. |
| `--open` | — | `false` | Auto-opens the Web Dashboard when `/healthz` is ready. |
| `--no-anim` | `NO_COLOR` | `false` | Disables animated ANSI startup display. |

### Table E — `harmony-mcp` CLI Flags & Env Vars (`@harmony-sovereign/mcp-server`)

| CLI Flag | Env Var | Default | Description |
| --- | --- | --- | --- |
| `--transport <MODE>` | `MCP_TRANSPORT` | `stdio` | `stdio` or `http` (Streamable HTTP at `/mcp`). |
| `--gateway-url <URL>` | `HARMONY_URL` / `HARMONY_GATEWAY_URL` | Auto-discovered / `http://127.0.0.1:8787` | Base HTTP(S) URL of the Harmony gateway. |
| `--api-key-file <PATH>` | `HARMONY_API_KEY_FILE` | Unset | Reads the Harmony gateway Bearer token from a file (preferred over `--api-key`). |
| `--api-key <SECRET>` | `HARMONY_API_KEY` | Auto-discovered from `node-profile.json` | Harmony gateway Bearer token (passing on `argv` logs an OS process-table warning). |
| `--host <HOST>` | `MCP_HTTP_HOST` | `127.0.0.1` | Bind host when `--transport http` is active. |
| `--port <PORT>` | `MCP_HTTP_PORT` | `3333` | TCP listen port when `--transport http` is active. |
| `--mcp-auth-token <SECRET>` | `MCP_HTTP_BEARER_TOKEN` | Unset | Bearer token required on `/mcp` HTTP requests (mandatory when `--host` is non-loopback unless `--allow-unauthenticated-http`). |
| `--allowed-origins <ORIGIN,...>` | `MCP_ALLOWED_ORIGINS` | Empty (deny cross-origin) | Browser `Origin` allowlist for `/mcp`. |
| `--allowed-hosts <HOST[:PORT],...>` | `MCP_ALLOWED_HOSTS` | Bound authority | Extra `Host` header entries permitted for DNS-rebinding defense. |
| `--max-body-bytes <BYTES>` | `MCP_MAX_BODY_BYTES` | `16777216` (`16 MiB`) | Maximum HTTP request body size accepted on `/mcp`. |
| `--allow-unauthenticated-http` | `MCP_ALLOW_UNAUTHENTICATED_HTTP` | `false` | Explicitly permits unauthenticated non-loopback HTTP MCP binding (not recommended). |

---

## 4. Multi-Node Deployment Recipes

### Recipe A — Single-PC 2-Worker Local Split (`0-14` & `14-28`)

```bash
# Terminal 1: Seed + Gateway hosting layers [0..14) on UDP :7777 and HTTP :8787
harmony --candle-model ./models/qwen_2_5_7b --tokenizer-path ./models/qwen_2_5_7b/tokenizer.json \
  --listen-addr 127.0.0.1:7777 --layers 0-14 serve --http-listen-addr 127.0.0.1:8787 --open

# Terminal 2: Worker hosting layers [14..28) on UDP :7778
harmony --candle-model ./models/qwen_2_5_7b --tokenizer-path ./models/qwen_2_5_7b/tokenizer.json \
  --listen-addr 127.0.0.1:7778 --layers 14-28 --bootstrap-peers 127.0.0.1:7777 contribute
```

### Recipe B — Two-Machine LAN Swarm (Expiring Invite + Firewall)

Open inbound **`UDP 7777`** on Machine 1 (`sudo ufw allow 7777/udp` on Linux or Windows Defender Firewall):

```bash
# Machine 1 (Seed + Gateway):
harmony --hf-model Qwen/Qwen2.5-14B-Instruct --layers auto serve --open

# Machine 1 (in another shell): generate a 15-minute signed invite without exposing raw cluster.secret
harmony invite --ttl 15m

# Machine 2 (Worker): paste the generated swarm:// URI
harmony --hf-model Qwen/Qwen2.5-14B-Instruct --layers auto \
  --join "swarm://<PEER_ID>@<LAN_IP>:7777?exp=<UNIX>&sig=<BLAKE3>" contribute
```

### Recipe C — Strict Air-Gapped / Offline Enclave

Pre-stage `.safetensors`, `config.json`, `tokenizer.json`, and `SHA256SUMS` inside `/opt/models/qwen2.5-14b`, and distribute `cluster.secret` and `allowed-peers.txt` out-of-band:

```bash
export HARMONY_AIR_GAPPED=1
export HARMONY_LOCAL_MIRROR=/opt/models

# Seed + Gateway (no HF HTTP egress, no UDP LAN beacons, checksums enforced, private RAG)
harmony --air-gapped --require-model-checksums --trusted-providers local-mirror \
  --candle-model /opt/models/qwen2.5-14b --layers auto \
  --cluster-secret-file /etc/harmony/cluster.secret \
  --allowed-peers-file /etc/harmony/allowed-peers.txt \
  --api-key-file /etc/harmony/api.key \
  serve --http-listen-addr 127.0.0.1:8787

# Verify readiness and air_gapped=true
curl -fsS http://127.0.0.1:8787/readyz
curl -fsS -H "Authorization: Bearer $(cat /etc/harmony/api.key)" "http://127.0.0.1:8787/v1/swarm/status?format=json"
```

### Recipe D — Tailscale / Multi-Subnet WAN Swarm with Native HTTPS & Secret Files

```bash
# Gateway / Seed over Tailscale with native rustls HTTPS, INT8 wire compression, and 120 RPM rate limit
harmony --no-lan-discovery --wire-dtype int8 \
  --cluster-secret-file /etc/harmony/cluster.secret \
  --allowed-peers-file /etc/harmony/allowed-peers.txt \
  --api-key-file /etc/harmony/api.key \
  --http-tls-cert /etc/harmony/gateway.crt --http-tls-key /etc/harmony/gateway.key \
  --rate-limit-rpm 120 --hf-model Qwen/Qwen2.5-14B-Instruct --layers auto \
  serve --http-listen-addr 100.64.0.10:8787
```

### Recipe E — Live Peer Revocation & Token Rotation

```bash
# Permanently revoke a compromised peer across active QUIC links, TLS handshakes, and revoked-peers.txt
curl -fsS -X POST -H "Authorization: Bearer $(cat /etc/harmony/api.key)" \
  "http://127.0.0.1:8787/v1/swarm/peers/<64_HEX_PEER_ID>/revoke"

# Rotate the local 256-bit API token and export a fresh 0600 credentials file
harmony --rotate-token --export-credentials ./harmony-credentials.env
```

### Recipe F — Verified 3-Node Hybrid K3s + Windows Dual-GPU Pipeline (`Qwen/Qwen2.5-Coder-1.5B-Instruct`)

Layer slices use **half-open `[start, end)`** semantics (`--layers START-END`). For a 28-layer model (`Qwen/Qwen2.5-Coder-1.5B-Instruct`), the hardware-aware planner (`--spillover-policy gpu-preferred`, default) automatically places the hot path across the two co-located Windows GPUs under `--layers auto` (`--max-slice-layers` uncapped when omitted) and keeps `optiplex-worker-1` (`harmony-worker-0`, CPU-only) in the warm standby pool:

- **Windows GTX 1660 (6 GB VRAM, GPU 0):** `0..12` (`[0, 12)`, or `[0, 13)` depending on free VRAM ratio)
- **Windows GTX 1070 (8 GB VRAM, GPU 1):** `12..28` (`[12, 28)`, or `[13, 28)`)
- **`optiplex-worker-1` (`harmony-worker-0`, Linux CPU RAM):** warm standby backup (`0` hot-path steps while GPUs cover `[0, 28)`; automatically spills over for larger models such as `14B+` or 3-laptop low-memory splits)

> **HTTP Gateway Cache & Telemetry Headers:** `/v1/chat/completions` returns `X-Harmony-Cache: HIT|MISS`, `X-Harmony-Cache-Tier: exact|semantic|none`, `X-Harmony-Wire-Quant`, `X-Harmony-Stage-Hops`, and `X-Harmony-Cross-Host-Hops` (plus `Cache-Control: no-cache, no-transform` and `X-Accel-Buffering: no` for SSE). Pass `X-Harmony-Cache-Bypass: 1` (or `Cache-Control: no-cache`) to force a cold pipeline run; see `scripts/verify_harmony.sh`.

> **Off-by-one pitfall & gateway role:** Because ranges are half-open `[start, end)`, `0-12` covers layers `0..11` and `12-28` covers `12..27`. Leaving a gap (e.g., `0-12`, `13-28`) leaves layer `12` uncovered and keeps `/readyz` at `503 warming_up`. The `harmony-gateway` (`serve`) pod does **not** host compute layers by default.

Always pin `--hf-revision 2e1fd397ee46e1388853d2af2c993145b0f1098a` across every node to avoid `revision="main"` warnings and tokenizer/weight drift when using `--hf-model`. For local GGUF / MoE models (e.g. `Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf`), place `tokenizer.json` and `config.json` in the same directory as the `.gguf` file and pass `--candle-model <path-to-gguf>`.

#### Hybrid K3s + Windows Multi-GPU Deployment Workflow

- **K3s Gateway (`harmony-gateway`):** Serves QUIC mesh (`7777`) and HTTP API/dashboard (`8787`, `/readyz`, `/v1/swarm/status`, `/v1/models`, `/v1/chat/completions`), loading the GGUF from its PVC.
- **K3s CPU Worker (`harmony-worker`):** Mounts `/var/lib/harmony-models` read-only with a unique `mountPath` (remove any conflicting `/models` mount before patching) and acts as a CPU worker or `Standby` peer when GPUs cover all layers.
- **Windows Multi-GPU Workers:** Run one `harmony.exe` process per GPU using distinct `--listen-addr` ports (`7777`, `7778`), separate `--data-dir` paths, `--gpu-index 0` / `--gpu-index 1`, and `--no-lan-discovery`.

```powershell
# Terminal 1 — Windows GPU 0
.\harmony.exe --listen-addr 0.0.0.0:7777 --gpu-index 0 `
  --candle-model C:\models\Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf `
  --offload-mode auto --moe-split-mode auto --moe-cpu-repack auto --moe-expert-replicas 2 `
  --wire-quant aswt-int8 --spillover-policy gpu-preferred --no-lan-discovery `
  --layers auto --data-dir C:\harmony\gpu0 --bootstrap-peers 192.168.0.10:7777 contribute

# Terminal 2 — Windows GPU 1
.\harmony.exe --listen-addr 0.0.0.0:7778 --gpu-index 1 `
  --candle-model C:\models\Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf `
  --offload-mode auto --moe-split-mode auto --moe-cpu-repack auto --moe-expert-replicas 2 `
  --wire-quant aswt-int8 --spillover-policy gpu-preferred --no-lan-discovery `
  --layers auto --data-dir C:\harmony\gpu1 --bootstrap-peers 192.168.0.10:7777 contribute
```

**Startup order (`--rebalance-on-join=false`):**
1. Start or restart `harmony-gateway` (with `harmony-worker` scaled to `0` if you want GPUs to lead).
2. Start the Windows GPU workers and wait for `connected to bootstrap peer`.
3. Scale `harmony-worker` to `1` once the GPU workers are connected so `plan_epoch=1` converges cleanly with `overlaps=0, gaps=0`.

**Quick verification:**

```bash
# 1. Confirm converged Cluster Plan Table in gateway logs
kubectl logs deploy/harmony-gateway | grep -A 8 "Cluster Plan Table"

# 2. Check readiness, swarm status, and run a chat smoke test
curl -kfsS https://127.0.0.1:8787/readyz
curl -kfsS -H "Authorization: Bearer <API_KEY>" https://127.0.0.1:8787/v1/swarm/status
curl -kfsS -H "Authorization: Bearer <API_KEY>" -H "Content-Type: application/json" \
  https://127.0.0.1:8787/v1/chat/completions \
  -d '{"model":"swarm-auto","max_tokens":32,"messages":[{"role":"user","content":"ping"}]}'
```

> **Known Limitations:** On hosts with multiple GPUs, automatic VRAM pledging currently sums free VRAM across detected GPUs even when targeting a single `--gpu-index`; tune balance with manual `--layers` ranges or `--contribute-vram-gb` if needed. Peers that initially join as `Standby` under `--rebalance-on-join=false` may need a restart to pick up a later `plan_epoch` assignment after a coordinator replan.

When scaling the Kubernetes cluster to zero while idle:


---

## 5. Dual-GPU MoE & Prefill OOM Operations Runbook

### Windows Power Management (`P5`/`P8` Downclock Prevention)

When a co-located Windows CUDA worker stalls in CPU-bound MoE fallback or inter-stage network waits, Windows WDDM may drop the GPU into `P5`/`P8` (`405 MHz` memory clock, ~10× slower `lm_head` and attention):

1. Open **NVIDIA Control Panel → Manage 3D settings → Program Settings**.
2. Add `harmony.exe` and set **Power management mode → Prefer maximum performance**.
3. If `PowerStateMonitor` still logs `IdleDownclock` at cool temperatures (`< 78°C`), optionally enable `--gpu-keepalive auto` (keeps unprivileged 1×1 CUDA pulses active only during non-thermal downclocking).

### Live GPU P-State & Thermal Telemetry (`nvidia-smi`)

```bash
nvidia-smi --query-gpu=index,pci.bus_id,name,pstate,clocks.current.graphics,clocks.current.memory,temperature.gpu,memory.used,memory.free --format=csv,noheader,nounits
```

- **Healthy load:** `pstate = P0` or `P2`, `temperature.gpu < 78`.
- **Thermal throttle:** `temperature.gpu >= 82` or `hw_thermal_slowdown` active — improve airflow/fan curve; do **not** force `--gpu-keepalive on`.

### Sizing `--vram-budget-mb` on Desktop GPU 0

When GPU 0 drives a desktop display (WDDM / compositor), size `--vram-budget-mb` below physical free VRAM to leave headroom for desktop allocations, KV cache, and workspace:

```powershell
# Example: 6 GiB GTX 1660 with ~5024 MiB free -> clamp to 4400 MiB (auto-clamped if higher)
.\harmony.exe --gpu-index 0 --vram-budget-mb 4400 --moe-vram-policy adaptive contribute ...
```

### A/B Benchmarking `--moe-cpu-repack` & `--moe-vram-policy`

Compare repacked parallel/SIMD CPU fallback (`on`) against unrepacked Candle `QMatMul` (`off`), or adaptive VRAM promotion (`adaptive`) against the static `0..K` baseline (`legacy`):

```bash
# Baseline vs. tuned A/B
harmony --candle-model ./models/qwen3-30b-a3b-q4_k_m.gguf --moe-cpu-repack off --moe-vram-policy legacy bench
harmony --candle-model ./models/qwen3-30b-a3b-q4_k_m.gguf --moe-cpu-repack on  --moe-vram-policy adaptive bench
```

### Authenticated HTTP Gateway Verification (`KEY` Guard)

Always verify `KEY` is non-empty before issuing authenticated gateway checks:

```bash
test -n "${KEY:-}" || { echo "ERROR: KEY is unset or empty" >&2; exit 1; }
curl -fsS http://127.0.0.1:8787/readyz
curl -fsS -H "Authorization: Bearer ${KEY}" http://127.0.0.1:8787/v1/swarm/status
curl -fsS -H "Authorization: Bearer ${KEY}" -H "Content-Type: application/json" \
  http://127.0.0.1:8787/v1/chat/completions \
  -d '{"model":"swarm-auto","max_tokens":32,"messages":[{"role":"user","content":"ping"}]}'
```

```bash
kubectl scale deploy/harmony-gateway --replicas=0
kubectl scale statefulset/harmony-worker --replicas=0
# Or in k9s: select the Deployment/StatefulSet -> press `s` -> enter `0`
```
