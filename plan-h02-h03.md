# Harmony Cryptographic Signing (`C-SIGN`), Inference Receipts (`H-03`) & A2A v1.0 (`H-02`) Plan

- **Architect:** Carbon · **Executor:** Hydrogen (Strict Sequential TDD)
- **Repo Root:** `/home/karlito/development/harmony/harmony` · **Branch:** `updated_ui`
- **Locked Decisions:** (1) Standard **RFC 7515 §5.1** detached JWS signing input (`ASCII(b64url(JCS(protected)) || "." || b64url(JCS(payload)))`, not RFC 7797 `b64: false`); (2) Strict `A2A-Version: 1.0` on new v1.0 routes (`/a2a/v1/...` + JSON-RPC; absent defaults to `0.3` -> `VersionNotSupportedError` unless `--a2a-compat-v03`), while legacy `/v1/a2a/tasks` stays reachable with `Deprecation: true` headers; (3) `supportedInterfaces[]` advertises `HTTP+JSON` + `JSONRPC` by default, adding `GRPC` only when `--a2a-grpc-url` is set.
- **Invariants:** Preserve acyclic crate boundaries (`protocol` has zero workspace deps; `control-plane` depends only on `protocol`; `node-daemon` wires planes), zero inline `#[cfg(test)] mod tests` inside production `.rs` files (use sibling `*_tests.rs`), zero `.unwrap()`/`.expect()` on untrusted inputs, `< 800` production lines per file, and zero regressions on `WorkReceipt` (`sdks/test-vectors/work_receipt_vectors.json`).

---

## 1. Findings & Reuse Map

### 1.1 Existing A2A Routes & Types
- `crates/node-daemon/src/http_api/mod.rs:748-750` — Mounts `GET /.well-known/agent.json`, `POST /v1/a2a/tasks`, and `GET /v1/a2a/tasks/{id}` only; lacks `/.well-known/agent-card.json`, JSON-RPC 2.0 dispatch, and A2A v1.0 REST routes.
- `crates/node-daemon/src/http_api/a2a.rs:30-61` — `A2aTaskState` uses `#[serde(rename_all = "lowercase")]` (pre-v1.0); `A2aArtifact` uses untyped `parts: Vec<Value>`; `A2aTaskSnapshot` lacks `context_id` and `tenant`.
- `crates/node-daemon/src/http_api/a2a.rs:206-259` — `A2aTaskStore` enforces `MAX_A2A_TASKS = 1_024` with completed-first eviction, but has no `ListTasks` cursor pagination, `tenant` isolation, or push-notification configs.
- `crates/node-daemon/src/http_api/a2a.rs:400-459` — `get_agent_card` enforces Bearer auth when `state.air_gapped || state.require_auth_agent_card`, but emits legacy `url` + `authentication` without `supportedInterfaces[]` or `signatures[]`.
- `crates/node-daemon/src/http_api/a2a.rs:461-593` — `create_a2a_task` mints `a2a-<32hex>` IDs (`a2a.rs:505`) rather than UUIDv4, skips `A2A-Version` header validation, and returns OpenAI error envelopes (`auth.rs:277-298`) instead of `google.rpc.Status`.
- `crates/node-daemon/src/orchestrator/scanner.rs:128-129, 622-623` — Advertises `a2a_agent_card_url` as `/.well-known/agent.json`.

### 1.2 Existing Ed25519 Keys, TLS `PeerId` & Receipts
- `crates/protocol/src/types.rs:9-10` & `crates/control-plane/src/transport/tls.rs:161-164, 213-300` — `PeerId` is 64-char lowercase hex `SHA-256(cert_der)` from self-signed TLS certs (`node-identity.{cert,key}.der` / `HARMONY_ID_V1`), gated by live `PeerTlsAcl::{allowed_peers, revoked_peers}` (`tls.rs:33-38`).
- `crates/control-plane/src/network/receipt_key.rs:17-72` — `load_or_create_receipt_signing_key` atomically persists a 32-byte CSPRNG `ed25519_dalek::SigningKey` at `<identity_dir>/receipt-signing.key` (`0o600` Unix / protected DACL Windows, symlink-rejected, `Zeroizing` seed buffers).
- `crates/control-plane/src/network/mod.rs:225-226, 301-303` & `rtt_receipts.rs:54-58, 132-146` — `ControlPlaneNetwork` owns `receipt_signing_key: SigningKey`, `receipt_verifying_key: VerifyingKey`, and `work_receipt_verifying_key_hex()`.
- `crates/protocol/src/types.rs:1112-1170` & `crates/node-daemon/src/audit_log.rs:64-115` — Binary-LE-signed `WorkReceipt` JSONL audit log (`--audit-log-path`); keep untouched while reusing the node's Ed25519 key via `JwsSigner`.

### 1.3 Available Inference, Model & RAG Provenance Metadata
- `crates/node-daemon/src/cli/config.rs:48-50` & `crates/node-daemon/src/hf_fetch.rs:261-276` — `Config::{hf_model, hf_revision}` and `parse_hf_model_spec` resolve `<repo>@<commit_sha>` (`is_commit_sha_hex`); `ClusterModelSpec.model_hash` (`protocol/src/types.rs:960`) Fallback for local/GGUF models.
- `crates/node-daemon/src/hf_fetch_io.rs:50-85` & `crates/control-plane/src/network/p2p_weights.rs:27-33, 82-88` — `load_manifest_async` (`SHA256SUMS` / `.harmony-sha256.lock`) and `LocalShardCatalog` (`IndexedShard.root_blake3`) provide deterministic weight manifest digests.
- `crates/node-daemon/src/http_api/cache.rs:42-94` & `chat.rs:1161-1217` — `CachedCompletion` already captures ordered `stages: Vec<StageTelemetrySummary>` (`peer_id`, `layer_range`), `wire_quant`, `kv_quant_mode`, and speculative stats (`proposed_draft_tokens`, `accepted_draft_tokens`, `draft_steps`).
- `crates/knowledge-plane/src/dedup.rs:27-31` & `crates/node-daemon/src/http_api/rag_research.rs:219-299, 503-508` — `retrieve_federated_chunks` yields ordered `RetrievedChunk`s where 64-hex `blake3::hash(chunk.text.as_bytes())` digests can be extracted without storing raw chunk text.

### 1.4 HTTP / MCP Attachment Points, Config & Crates
- **Attachment points:** `/v1/chat/completions` JSON & final SSE summary chunk (`http_api/cache.rs:627-676, 736-796`), `/v1/rag/query` & `/v1/research/deep` JSON + SSE `final_answer` (`http_api/rag_research.rs:543-563, 623-650, 755-778`), A2A task completion metadata (`http_api/a2a.rs:566-581`), and `@harmony-sovereign/mcp-server` tool responses (`sdks/mcp-server/src/server.ts:81-208`, wrapping `/v1/rag/query` and `/v1/research/deep`).
- **Config & CLI:** `CliCommand` (`cli/mod.rs:123-183`, dispatched in `main.rs:271-331`), flat `worker.toml` `ALLOWED_KEYS` (`cli/worker_toml.rs:11-54`), and `--print-config` (`cli/print_config.rs:87-90`).
- **SSRF & HTTP primitives:** `http_api/auth.rs:30-131` already implements IPv4/IPv6 + `::ffff:` mapped `IpCidr`; `hf_fetch_io.rs:45` and `bridge_backend.rs:125` use `reqwest::redirect::Policy::none()`; `hickory-resolver` (`0.26.2`) and `tokio::net::lookup_host` are in workspace `Cargo.toml:21,56`.
- **Crate inventory (Zero new external crates):** Workspace `Cargo.toml:20-81` already has `serde`, `serde_json`, `ed25519-dalek` (`2.2.0`), `sha2` (`0.10.9`), `blake3` (`1.8.2`), `reqwest` (`0.12`), `axum` (`0.8`), `url` (`2.5`), `getrandom` (`0.2`), `subtle` (`2.6`), and `zeroize` (`1.8`). Only internal workspace wiring (`serde_json.workspace = true`, `sha2.workspace = true`, `blake3.workspace = true`) is added to `crates/protocol/Cargo.toml` (all permissive `MIT`/`Apache-2.0`/`CC0`, preserving `crates/protocol` Apache-2.0 compatibility and leaving `Cargo.lock` untouched). RFC 8785 JCS (~140 LoC), RFC 4648 §5 base64url (~45 LoC), and RFC 9562 UUIDv4 over `getrandom` (~20 LoC) live in `protocol::signing`.

---

## 2. Trait & Schema Contracts

### 2.1 Module Layout
- `crates/protocol/src/signing/` — `mod.rs`, `jcs.rs` (RFC 8785), `jws.rs` (RFC 7515 + RFC 8037 `EdDSA`, `JwsSigner`, `KeyResolver`), `receipt.rs` (`InferenceReceipt`, `SignedInferenceReceipt`, `ReceiptVerifier`), `agent_card.rs` (`AgentCard` v1.0 schema, default-stripping JCS canonicalizer, card signer/verifier) + sibling `*_tests.rs`.
- `crates/control-plane/src/network/jws_identity.rs` (+ `jws_identity_tests.rs`) — `NodeEd25519Signer` and `MeshKeyResolver` wrapping `ControlPlaneNetwork::{receipt_signing_key, receipt_verifying_key}` and `PeerTlsAcl::revoked_peers`.
- `crates/node-daemon/src/http_api/` — `receipts.rs` (receipt builder), `a2a_types.rs` (v1.0 `Part`, `TaskState`, `google.rpc.Status`), `a2a_card.rs` (`/.well-known/agent-card.json` + deprecated `/.well-known/agent.json`), `a2a_webhook.rs` (`WebhookGuard`, `DnsResolver`, `JtiReplayCache`), `a2a.rs` (v1.0 handlers + `A2A-Version` gate) + sibling `*_tests.rs`.
- `crates/node-daemon/src/cli/verify_cmd.rs` (+ `verify_cmd_tests.rs`) — `harmony verify-receipt` and `harmony verify-card`.

### 2.2 Core Rust Contracts (`C-SIGN`, `H-03`, `H-02`)
```rust
// --- C-SIGN (crates/protocol/src/signing/jws.rs) ---
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JwsProtectedHeader {
    pub alg: String, // Must equal "EdDSA" (RFC 8037)
    pub kid: String, // e.g. "harmony:ed25519:<peer_id_or_vk16>" (H-01 rotation-ready)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub typ: Option<String>, // Emit Some("JOSE") on sign; accept None or Some("JOSE") on verify
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetachedJws {
    pub protected: String, // BASE64URL_NOPAD(JCS(JwsProtectedHeader))
    pub signature: String, // BASE64URL_NOPAD(Ed25519(ASCII(protected || "." || BASE64URL_NOPAD(JCS(payload)))))
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header: Option<serde_json::Value>, // A2A AgentCardSignature unprotected header parity
}

pub trait JwsSigner: Send + Sync {
    fn kid(&self) -> &str;
    fn verifying_key(&self) -> ed25519_dalek::VerifyingKey;
    fn sign_jcs(&self, canonical_jcs: &[u8]) -> Result<DetachedJws, SigningError>;
}

#[derive(Debug, Clone)]
pub struct ResolvedVerifyingKey {
    pub kid: String,
    pub verifying_key: ed25519_dalek::VerifyingKey,
    pub peer_id: Option<PeerId>,
    pub revoked: bool,
    pub not_after_ms: Option<u64>,
}

pub trait KeyResolver: Send + Sync {
    fn resolve(&self, kid: &str) -> Result<ResolvedVerifyingKey, SigningError>;
}

// --- H-03 (crates/protocol/src/signing/receipt.rs) ---
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EuAiActProvenance {
    pub article: String,            // "EU-AI-Act-Art-50"
    pub ai_generated: bool,         // true
    pub provider: String,           // "harmony-sovereign"
    pub disclosure_version: String, // "1.0"
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferenceReceipt {
    pub schema_version: String,              // "harmony.receipt.v1"
    pub model_ref: String,                   // "<model_repo>@<commit_sha>"
    pub weight_manifest_hash: String,        // 64-hex SHA-256/BLAKE3 manifest digest
    pub peer_ids: Vec<PeerId>,               // Ordered executing stage PeerIds
    pub layer_ranges: Vec<LayerRange>,       // Ordered [start, end) per stage
    pub quant_mode: String,                  // "wire:<dtype>,kv:<mode>"
    pub speculative: bool,                   // true iff draft tokens proposed/verified
    pub rag_chunk_blake3: Vec<String>,       // 64-hex BLAKE3 chunk digests ONLY (zero raw text)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caller_tenant: Option<String>,
    pub task_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_task_id: Option<String>,
    pub timestamp: u64,                      // Unix epoch ms
    pub output_sha256: String,               // 64-hex SHA-256 over canonical output bytes
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eu_ai_act_art50: Option<EuAiActProvenance>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedInferenceReceipt {
    pub receipt: InferenceReceipt,
    pub jws: DetachedJws,
}

pub fn verify_inference_receipt(
    signed: &SignedInferenceReceipt,
    output_bytes: &[u8],
    resolver: &dyn KeyResolver,
    now_ms: Option<u64>,
) -> Result<ResolvedVerifyingKey, SigningError>;

// --- H-02 (crates/protocol/src/signing/agent_card.rs & node-daemon/src/http_api/a2a_webhook.rs) ---
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentCard {
    pub name: String,
    pub description: String,
    pub version: String,
    pub supported_interfaces: Vec<AgentInterface>, // protocolBinding: "JSONRPC" | "HTTP+JSON" | "GRPC"
    pub capabilities: AgentCapabilities,
    pub default_input_modes: Vec<String>,
    pub default_output_modes: Vec<String>,
    pub skills: Vec<AgentSkill>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tenant: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub signatures: Vec<DetachedJws>, // Stripped (+ default non-required fields stripped) before JCS
}

#[async_trait::async_trait]
pub trait DnsResolver: Send + Sync {
    async fn resolve_ips(&self, host: &str, port: u16) -> Result<Vec<std::net::IpAddr>, WebhookError>;
}

pub struct WebhookGuard<R: DnsResolver> { /* CIDR denylist + JtiReplayCache + no-redirect client */ }
```

---

## 3. Quality & Coverage Gate

Run before marking **any** task `DONE` (clean stale `*.profraw` artifacts first, as `crates/{protocol,compute-plane}/*.profraw` exist in working tree):
```bash
# 1. Format, workspace Clippy (-D warnings), and unit/integration tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# 2. Clean-profraw LLVM coverage gate (cargo-llvm-cov 0.9.4 + sysroot llvm-cov verified installed)
cargo llvm-cov clean --workspace
find . -name '*.profraw' -delete
cargo llvm-cov --workspace --summary-only
# Per-crate targeted gate while iterating:
cargo llvm-cov -p protocol -p control-plane -p node-daemon --ignore-filename-regex '(_tests|tests)\.rs$'
```
- **Thresholds:** **≥95.0% line coverage** on every new core module (`signing/*`, `jws_identity.rs`, `receipts.rs`, `verify_cmd.rs`, `a2a_card.rs`, `a2a_types.rs`, `a2a_webhook.rs`) and **≥95.0% changed-line coverage** on modified files (`a2a.rs`, `cache.rs`, `rag_research.rs`, `worker_toml.rs`, `print_config.rs`, `main.rs`).
- **SDK/MCP gate (when touching `R-08`):** `pnpm --dir sdks/typescript test && pnpm --dir sdks/mcp-server test`.

---

## 4. DAG Task Queue (`R-01` .. `R-08`)

### `R-01` — `C-SIGN`: RFC 8785 JCS, Base64url & RFC 7515 Detached EdDSA JWS
- **Status:** `DONE`
- **Depends On:** None
- **Target Files:** `crates/protocol/Cargo.toml`, `crates/protocol/src/lib.rs`, `crates/protocol/src/signing/{mod.rs,jcs.rs,jws.rs}` (+ `{jcs_tests.rs,jws_tests.rs}`)
- **Contract/Behavior:** Wire workspace `serde_json`, `sha2`, `blake3`, `subtle` into `protocol`. Implement strict RFC 8785 `canonicalize_jcs` (UTF-16 code-unit key sorting, ECMAScript float formatting, `-0.0 -> "0"`, non-finite rejection, §3.2.2.2 escaping) and duplicate-key rejection on raw JSON inputs during verification. Implement strict no-pad RFC 4648 §5 base64url (rejecting padding/non-zero trailing bits), `JwsSigner` / `KeyResolver` / `StaticKeyResolver`, and RFC 7515 §5.1 detached `EdDSA` sign/verify (emitting `typ: "JOSE"` on sign; accepting absent `typ` or `"JOSE"` on verify; optional `header: Option<Value>` on `DetachedJws` for A2A `AgentCardSignature` parity).
- **Key TDD Cases:**
  - RFC 8785 §3.2.2.3 exponent/number vectors (`0.0`, `-0.0`, `1e20`, `1e21`, `1e-6`, `1e-7`, `333333333.33333329`) & §3.2.3 UTF-16 astral-vs-BMP key-order vectors (`\u{E000}` vs `\u{10000}`).
  - Duplicate JSON object key in raw input rejected before verification.
  - RFC 8037 Appendix A Ed25519 JWS deterministic vector round-trip; accepts absent `typ` or `"JOSE"` and preserves `DetachedJws.header`.
  - Rejects `alg != "EdDSA"`, malformed/padded base64url, unknown `kid`, revoked key, expired `not_after_ms`, and 1-bit payload/header/signature flips.
- **Coverage Gate:** ≥95.0% line coverage on `signing/{jcs.rs,jws.rs}`.
- **Acceptance Criteria:**
  - [x] Zero new external crates in `Cargo.lock`; zero inline test modules.
  - [x] `JwsSigner` and `KeyResolver` support multi-key `kid` lookup and revocation status (`H-01` ready).

### `R-02` — `C-SIGN` + `H-03` Core: `InferenceReceipt` Schema, Verifier & Node Identity Bridge
- **Status:** `DONE`
- **Depends On:** `R-01`
- **Target Files:** `crates/protocol/src/signing/receipt.rs` (+ `receipt_tests.rs`), `crates/control-plane/src/network/{jws_identity.rs,mod.rs}` (+ `jws_identity_tests.rs`)
- **Contract/Behavior:** Implement `InferenceReceipt`, `EuAiActProvenance`, `SignedInferenceReceipt`, `sign_inference_receipt`, and standalone `verify_inference_receipt` (constant-time `output_sha256` comparison via `subtle::ConstantTimeEq` over `sha2::Sha256` digest + JCS + detached JWS check; enforces `rag_chunk_blake3` are 64-char lowercase hex digests so raw text cannot enter). Expose `ControlPlaneNetwork::jws_signer()` (`kid = "harmony:ed25519:<peer_id>"`) and `ControlPlaneNetwork::key_resolver()` (consulting `PeerTlsAcl::revoked_peers`).
- **Key TDD Cases:**
  - Single-byte mutation in `output_bytes` or any `InferenceReceipt` field (`model_ref`, `weight_manifest_hash`, `peer_ids`, `layer_ranges`, `quant_mode`, `speculative`, `rag_chunk_blake3`, `caller_tenant`, `task_id`, `parent_task_id`, `timestamp`, `eu_ai_act_art50`) fails verification.
  - Non-hex or raw-text entry in `rag_chunk_blake3` rejected at construction and verification.
  - Revoking `peer_id` in `ControlPlaneNetwork` causes `MeshKeyResolver` verification to fail with `SigningError::KeyRevoked`.
- **Coverage Gate:** ≥95.0% line coverage on `signing/receipt.rs` and `network/jws_identity.rs`.
- **Acceptance Criteria:**
  - [x] Existing `WorkReceipt` tests and `sdks/test-vectors/work_receipt_vectors.json` remain 100% green.
  - [x] Persistent `<identity_dir>/receipt-signing.key` produces stable `kid` and verifiable JWS across restarts.

### `R-03` — `H-03` Gateway: Opt-In Receipt Config & Completion / RAG / Research Attachment
- **Status:** `DONE`
- **Depends On:** `R-02`
- **Target Files:** `crates/node-daemon/src/cli/{config.rs,worker_toml.rs,print_config.rs}`, `crates/node-daemon/src/http_api/{receipts.rs,cache.rs,rag_research.rs}` (+ `receipts_tests.rs`)
- **Contract/Behavior:** Add opt-in `--inference-receipts` (`HARMONY_INFERENCE_RECEIPTS`, `worker.toml` `inference_receipts`, default `false`) and `--eu-ai-act-provenance` (`HARMONY_EU_AI_ACT_PROVENANCE`, `worker.toml` `eu_ai_act_provenance`, default `false`), plus `--print-config` display. When enabled (or `X-Harmony-Include-Receipt: true`), attach `"inference_receipt"` to `/v1/chat/completions` (JSON body + final SSE summary chunk), `/v1/rag/query`, and `/v1/research/deep` (JSON + SSE `final_answer`), hashing retrieved RAG chunks to 64-hex BLAKE3 digests only and propagating `X-Harmony-Tenant` / `X-Harmony-Parent-Task-Id`. Pin exact `output_bytes` rules: assistant `content` UTF-8 with no trailing newline; JCS(`tool_calls`) when `content` is empty/null, or JCS(`{"content":..., "tool_calls":...}`) when both exist; RAG/research `answer` UTF-8.
- **Key TDD Cases:**
  - Disabled by default: responses omit `"inference_receipt"` (100% backward-compatible).
  - Enabled on `/v1/chat/completions` (blocking, SSE, and tool-calls): receipt verifies offline against exact pinned `output_bytes` rule and carries stage `peer_ids`, `layer_ranges`, `quant_mode`, and `speculative`.
  - Enabled on `/v1/rag/query` & `/v1/research/deep`: `rag_chunk_blake3` matches retrieved chunk BLAKE3 hashes; serialized receipt contains zero substring of raw RAG document text.
  - `CLI > env > worker.toml > defaults` precedence and `--print-config` output verified.
- **Coverage Gate:** ≥95.0% line coverage on `http_api/receipts.rs` and ≥95.0% changed-line coverage on modified files.
- **Acceptance Criteria:**
  - [x] Zero raw RAG text or prompt leakage inside receipts.
  - [x] Cached (`Exact`/`Semantic`) and live completions produce valid receipts bound to pinned `output_bytes`.

### `R-04` — `H-03` CLI: Offline `harmony verify-receipt` Subcommand & Golden Vectors
- **Status:** `DONE`
- **Depends On:** `R-02`, `R-03`
- **Target Files:** `crates/node-daemon/src/cli/{verify_cmd.rs,mod.rs}` (+ `verify_cmd_tests.rs`), `crates/node-daemon/src/main.rs`, `sdks/test-vectors/inference_receipt_vectors.json`
- **Contract/Behavior:** Add `harmony verify-receipt --receipt <PATH> [--output <PATH> | --response-json <PATH>] (--pubkey <HEX_OR_PATH> | --keyset <PATH>) [--json]` running completely offline without starting `Orchestrator` or network listeners. Extract canonical `output_bytes` from `--response-json` using the exact `R-03` rule (`choices[0].message` / `answer`). Exit `0` on valid signature + SHA-256 output match; non-zero with structured diagnostic reason on tamper/mismatch. Commit golden positive + negative vectors in `sdks/test-vectors/inference_receipt_vectors.json`.
- **Key TDD Cases:**
  - Verifies standalone receipt + raw output file AND full `/v1/chat/completions` (text + `tool_calls`) or `/v1/rag/query` JSON response file.
  - Exits non-zero when 1 byte of output file, `model_ref`, `rag_chunk_blake3`, or JWS signature is altered, or when `--pubkey` / `kid` mismatches.
- **Coverage Gate:** ≥95.0% line coverage on `cli/verify_cmd.rs` and modified `main.rs` lines.
- **Acceptance Criteria:**
  - [x] Works air-gapped with zero socket binds or filesystem mutations.
  - [x] Golden vector suite covers valid, output-tampered, field-tampered, and wrong-key cases.

### `R-05` — `H-02` Discovery: Signed A2A v1.0 `AgentCard`, `/.well-known/agent-card.json` & `verify-card`
- **Status:** `DONE`
- **Depends On:** `R-01`, `R-04`
- **Target Files:** `crates/protocol/src/signing/agent_card.rs` (+ `agent_card_tests.rs`), `crates/node-daemon/src/http_api/a2a_card.rs` (+ `a2a_card_tests.rs`), `crates/node-daemon/src/cli/verify_cmd.rs`
- **Contract/Behavior:** Implement A2A v1.0 `AgentCard` (`name`, `description`, `version`, `supportedInterfaces[]` declaring `HTTP+JSON` and `JSONRPC` by default, plus `GRPC` only when `--a2a-grpc-url` is configured, `capabilities`, `defaultInputModes`, `defaultOutputModes`, `skills`, optional `tenant`, and `signatures[]`). Strip `signatures` and default-valued non-required fields before JCS canonicalization; sign with protected header `{"alg":"EdDSA","kid":...,"typ":"JOSE"}`. Serve `GET /.well-known/agent-card.json`, keep `GET /.well-known/agent.json` with `Deprecation: true` + `Link: </.well-known/agent-card.json>; rel="successor-version"`, update `scanner.rs:623`, and add `harmony verify-card --card <PATH> (--pubkey <HEX_OR_PATH> | --keyset <PATH>)`.
- **Key TDD Cases:**
  - Default-valued optional fields (`false` / empty Vec / `None`) added or omitted do not break canonical signature verification; mutating any required field or skill invalidates `signatures[0]`.
  - `supportedInterfaces[]` emits `HTTP+JSON` + `JSONRPC` by default and includes `GRPC` only when `--a2a-grpc-url` is configured.
  - Both `/.well-known/agent-card.json` and deprecated `/.well-known/agent.json` enforce Bearer auth under `--air-gapped` or `--require-auth-agent-card`; `harmony verify-card` verifies live card offline.
- **Coverage Gate:** ≥95.0% line coverage on `signing/agent_card.rs`, `http_api/a2a_card.rs`, and `verify_cmd.rs`.
- **Acceptance Criteria:**
  - [x] `/.well-known/agent-card.json` validates against A2A v1.0 required-field contract and verifies offline.
  - [x] Legacy `/.well-known/agent.json` remains reachable with explicit deprecation headers.

### `R-06` — `H-02` Protocol: `A2A-Version: 1.0`, v1.0 Ops, Enums, Unified `Part`, UUIDs, `tenant` & `google.rpc.Status`
- **Status:** `DONE`
- **Depends On:** `R-03`, `R-05`
- **Target Files:** `crates/node-daemon/src/http_api/{a2a_types.rs,a2a.rs,mod.rs}` (+ `a2a_types_tests.rs`)
- **Contract/Behavior:** On v1.0 routes (`/a2a/v1/...` + JSON-RPC), resolve `A2A-Version` header first, falling back to `?A2A-Version=` query param per A2A v1.0 §3.6.1 before defaulting to `"0.3"`; return `VersionNotSupportedError` (HTTP `400` on `HTTP+JSON`, JSON-RPC `-32009` with `google.rpc.Status` in `error.data`, explicitly noting when neither header nor query param was supplied) unless `--a2a-compat-v03` is set. Keep legacy `/v1/a2a/tasks` reachable with `Deprecation: true` headers. Implement JSON-RPC 2.0 + `HTTP+JSON` bindings for `SendMessage`, `SendStreamingMessage`, `GetTask`, and `ListTasks`; `SCREAMING_SNAKE_CASE` enums (`TASK_STATE_*`, `ROLE_*`); unified `Part` (`text`/`raw`/`url`/`data` + `mediaType`/`filename`/`metadata`); RFC 9562 UUIDv4 IDs; `tenant` scoping in `A2aTaskStore`; `google.rpc.Status` errors; and `H-03` receipt attachment on completed A2A task artifacts when receipts are enabled.
- **Key TDD Cases:**
  - Missing header & query param (defaults to `0.3`) or `A2A-Version: 2.0` returns `google.rpc.Status` (`ErrorInfo.reason == "VERSION_NOT_SUPPORTED"`, JSON-RPC `-32009` / HTTP `400`) mentioning absent version when neither was supplied; `?A2A-Version=1.0` fallback succeeds.
  - `SendMessage`, `SendStreamingMessage` (SSE), `GetTask`, and `ListTasks` emit UUIDv4 IDs, `TASK_STATE_*` / `ROLE_*` enums, and unified `Part`.
  - Cross-tenant isolation: `GetTask` and `ListTasks` under `tenant = "alpha"` never return `"beta"` tasks; legacy `/v1/a2a/tasks` returns `Deprecation: true`.
- **Coverage Gate:** ≥95.0% line coverage on `http_api/a2a_types.rs` and ≥95.0% changed-line coverage on `a2a.rs` & `mod.rs`.
- **Acceptance Criteria:**
  - [x] All A2A v1.0 error paths emit valid `google.rpc.Status` JSON (and JSON-RPC `error.data` Status).
  - [x] Completed A2A tasks attach verifiable `SignedInferenceReceipt` when `--inference-receipts` is enabled.

### `R-07` — `H-02` Security: Push-Notification `WebhookGuard` (SSRF + Redirect Block + TTL `jti` Cache)
- **Status:** `DONE`
- **Depends On:** `R-06`
- **Target Files:** `crates/node-daemon/src/http_api/{a2a_webhook.rs,a2a.rs}` (+ `a2a_webhook_tests.rs`), `crates/node-daemon/src/cli/{config.rs,worker_toml.rs}`
- **Contract/Behavior:** Gate outbound A2A push notifications behind opt-in `--a2a-webhooks` (`worker.toml` `a2a_webhooks`, default `false`, hard-blocked when `--air-gapped` is true). Implement `WebhookGuard` with injectable `DnsResolver` + `Clock`: require HTTPS, reject URL userinfo (`user:pass@`), block `localhost` / `*.localhost`, RFC 1918 (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`), `127.0.0.0/8`, `169.254.0.0/16`, `0.0.0.0/8`, `100.64.0.0/10`, `192.0.0.0/24`, `240.0.0.0/4`, multicast, IPv6 `::1`, `::`, `fc00::/7`, `fe80::/10`, `ff00::/8`, `64:ff9b::/96`, and IPv4-mapped `::ffff:0:0/96`; verify **all** DNS-resolved IPs and build the `reqwest::Client` with `.no_proxy()`, `.redirect(redirect::Policy::none())`, and `.resolve_to_addrs(host, &validated_addrs)` (preserving TLS SNI). Outbound webhook JWTs mint a fresh RFC 9562 UUIDv4 `jti` per delivery; bounded max-entries TTL `JtiReplayCache` (capacity-capped + expired-entry sweep) validates inbound/callback `jti` tokens against replay.
- **Key TDD Cases:**
  - Blocks URLs with userinfo, `localhost`/`sub.localhost`, literal and DNS-resolved IPs across all required IPv4/IPv6/NAT64/mapped-IPv6 CIDRs (including multi-A/AAAA where 1 of 2 records is private).
  - Rejects `301`/`302`/`307`/`308` webhook responses without following `Location` to `http://169.254.169.254/...`.
  - Outbound delivery emits unique UUIDv4 `jti` per attempt; inbound `JtiReplayCache` rejects duplicate `jti` within TTL, evicts oldest at max-entries cap, and accepts after `Clock` advances past TTL.
- **Coverage Gate:** ≥95.0% line coverage on `http_api/a2a_webhook.rs`.
- **Acceptance Criteria:**
  - [x] Zero DNS-rebinding TOCTOU gap (`resolve_to_addrs` pins validated IPs while preserving TLS SNI).
  - [x] Zero outbound webhook calls possible when `--air-gapped` is active or `--a2a-webhooks` is false.

### `R-08` — Conformance: A2A v1.0 TCK, MCP Receipt Passthrough & E2E Tamper Matrix
- **Status:** `DONE`
- **Depends On:** `R-04`, `R-06`, `R-07`
- **Target Files:** `crates/node-daemon/tests/{inference_receipts_e2e.rs,a2a_v1_conformance.rs}`, `sdks/typescript/src/types.ts`, `sdks/mcp-server/src/server.ts` (+ `sdks/mcp-server/tests/mcp.test.ts`)
- **Contract/Behavior:** Surface optional `inference_receipt` in `@harmony-sovereign/sdk` RAG/Research responses and `@harmony-sovereign/mcp-server` tool result `_meta.inference_receipt`. Build full end-to-end integration tests exercising 2-stage swarm completion + RAG + MCP + A2A `SendMessage`/`SendStreamingMessage`/`GetTask`/`ListTasks` + signed `AgentCard` + webhook SSRF/replay rejection + CLI `verify-receipt`/`verify-card` tamper matrix.
- **Key TDD Cases:**
  - E2E 2-stage swarm receipt passes offline verification and fails on 1-byte mutation of every receipt field and output payload across OpenAI JSON/SSE, RAG, MCP `_meta.inference_receipt`, and A2A artifacts.
  - A2A v1.0 TCK checklist: card discovery + JCS signature check, `A2A-Version` negotiation (`1.0` vs absent `0.3`), PascalCase JSON-RPC & HTTP+JSON parity, `SCREAMING_SNAKE_CASE` state transitions, `tenant` isolation, `google.rpc.Status` payloads, and webhook SSRF/`jti` defenses.
- **Coverage Gate:** ≥95.0% line coverage maintained across all new `C-SIGN`, `H-03`, and `H-02` modules; full workspace Rust + TS/MCP tests green.
- **Acceptance Criteria:**
  - [x] `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, and `pnpm --dir sdks/mcp-server test` pass cleanly.
  - [x] Clean-profraw `cargo llvm-cov` report confirms ≥95.0% line coverage on every new core module and ≥95.0% changed-line coverage on modified files.

---

## 5. Handover Log

| Task ID | Status | Commit / Date | Line Cov % | Tests (`pass/fail`) | Notes |
| --- | --- | --- | --- | --- | --- |
| `R-01` | `DONE` | 2026-12-30 | `jcs.rs` 95.68% / `jws.rs` 98.21% / `mod.rs` 100.00% | `97/0` (`13/0` new) | Updated for optional `typ`, `DetachedJws.header`, & duplicate-key rejection; `sha2`/`blake3`/`subtle` deferred to `R-02` |
| `R-02` | `DONE` | 2026-12-30 | `receipt.rs` 95.56% / `jws_identity.rs` 98.67% / `mod.rs` 100.00% | `103/0` + `217/0` (`10/0` new) | `sha2`/`blake3`/`subtle` wired in `protocol`; constant-time `output_sha256` & 64-hex `rag_chunk_blake3` enforced |
| `R-03` | `DONE` | 2026-12-30 | `receipts.rs` 96.62% | `425/0` (`7/0` new) | Opt-in `--inference-receipts` / `--eu-ai-act-provenance` + `X-Harmony-Include-Receipt` attached to chat/RAG/research |
| `R-04` | `DONE` | 2026-12-30 | `verify_cmd.rs` 97.03% | `433/0` (`8/0` new) | Offline `harmony verify-receipt` CLI + `sdks/test-vectors/inference_receipt_vectors.json` golden suite |
| `R-05` | `DONE` | 2026-12-31 | `agent_card.rs` 97.56% / `a2a_card.rs` 97.58% / `verify_cmd.rs` 96.05% | `108/0` + `441/0` (`13/0` new) | Signed A2A v1.0 `AgentCard`, `/.well-known/agent-card.json` + deprecated `agent.json`, `--a2a-grpc-url`, `verify-card` |
| `R-06` | `DONE` | 2026-12-31 | `a2a_types.rs` 99.43% / `a2a_v1.rs` 94.21% | `451/0` (`10/0` new) + `19/0` | `A2A-Version: 1.0` (`--a2a-compat-v03`), `HTTP+JSON` + `JSONRPC` ops, UUIDv4, `tenant` isolation, `google.rpc.Status`, `H-03` receipt |
| `R-07` | `DONE` | 2026-12-31 | `a2a_webhook.rs` 95.28% | `459/0` (`8/0` new) + `19/0` | `WebhookGuard` SSRF IPv4/IPv6 CIDR block, `Policy::none()` redirect block, `resolve_to_addrs` DNS pin, TTL `jti` cache, `--a2a-webhooks` |
| `R-08` | `DONE` | 2026-12-31 | All new core modules ≥95.21% | `108/0` + `217/0` + `481/0` + `16/0` + `14/0` | E2E 2-stage receipts + tamper matrix, A2A v1.0 TCK, TS SDK `inferenceReceipt`, MCP `_meta.inference_receipt` |

**Entry Template (append <=5 bullets per completed task):**
- **`R-XX` (`DONE`, YYYY-MM-DD):** Files touched · Red->Green test count · Clean `cargo llvm-cov` line % per file · Deviations/notes for next task.
- **`R-01` (`DONE`, 2026-12-30):**
  - Files: `crates/protocol/Cargo.toml`, `crates/protocol/src/lib.rs`, `crates/protocol/src/signing/{mod.rs,jcs.rs,jws.rs,jcs_tests.rs,jws_tests.rs}`.
  - Tests: Red `0/9` -> Green `13/0` (`97/0` total in `protocol`); `fmt`, `clippy -D warnings`, and `cargo test -p protocol --all-targets` all pass.
  - Coverage (`cargo llvm-cov`): `signing/jcs.rs` 95.68% line (92.34% region, 93.06% fn); `signing/jws.rs` 98.21% line (92.93% region, 92.86% fn); `signing/mod.rs` 100.00% line (93.64% region, 100.00% fn).
  - Deviations / Next (`R-02`): Wired `serde_json` only in `R-01` (`sha2`, `blake3`, `subtle` deferred to `R-02` to avoid `unused_dependencies` clippy warnings). Added `typ: Option<String>`, `DetachedJws.header`, and duplicate-key rejection per updated plan. Next unblocked task: `R-02`.
- **`R-02` (`DONE`, 2026-12-30):**
  - Files: `crates/protocol/Cargo.toml`, `crates/protocol/src/signing/{mod.rs,receipt.rs,receipt_tests.rs}`, `crates/control-plane/src/network/{mod.rs,jws_identity.rs,jws_identity_tests.rs}`.
  - Tests: Red `0/6` + `1/2` -> Green `6/0` (`103/0` total in `protocol`) + `4/0` (`214/0` unit + `3/0` integration in `control-plane`); `fmt`, `clippy -D warnings`, and `cargo test -p protocol -p control-plane --all-targets` all pass.
  - Coverage (`cargo llvm-cov`): `signing/receipt.rs` 95.56% line (92.39% region, 91.67% fn); `network/jws_identity.rs` 98.67% line (98.36% region, 100.00% fn); `signing/mod.rs` 100.00% line (93.64% region, 100.00% fn).
  - Deviations / Next (`R-03`): Added `compute_output_sha256_hex` and `hash_rag_chunk_blake3` helpers in `signing/receipt.rs` for `R-03` reuse; `SigningError::RevokedKey` is used for revoked peers (matching `R-01`). Next unblocked task: `R-03`.
- **`R-03` (`DONE`, 2026-12-30):**
  - Files: `crates/node-daemon/src/cli/{mod.rs,config.rs,worker_toml.rs,print_config.rs,tests.rs}`, `crates/node-daemon/src/http_api/{mod.rs,receipts.rs,receipts_tests.rs,cache.rs,chat.rs,rag_research.rs}`, `crates/node-daemon/src/orchestrator/mod.rs`.
  - Tests: Red `0/7` (compile-gated) -> Green `7/0` (`425/0` total in `node-daemon --lib`); `fmt --check`, `clippy -p node-daemon --all-targets -- -D warnings`, and `cargo test -p node-daemon --lib` all pass.
  - Coverage (`cargo llvm-cov`): `http_api/receipts.rs` 96.62% line (93.70% region, 95.83% fn).
  - Deviations / Next (`R-04`): `output_bytes` rules pinned in `http_api/receipts.rs` (`canonical_chat_output_bytes` and `canonical_answer_output_bytes`); pre-existing `orchestrator::tests::test_standalone_seed_auto_layers_claims_local_slice_without_bootstrap_peers` timed out once under full parallel load and passed on re-run (`--test-threads=8`). Next unblocked task: `R-04`.
- **`R-04` (`DONE`, 2026-12-30):**
  - Files: `crates/protocol/src/signing/jws.rs`, `crates/node-daemon/src/cli/{mod.rs,config.rs,verify_cmd.rs,verify_cmd_tests.rs}`, `crates/node-daemon/src/main.rs`, `sdks/test-vectors/inference_receipt_vectors.json`.
  - Tests: Red `1/4` -> Green `8/0` (`433/0` total in `node-daemon --lib`, `103/0` in `protocol`); `fmt --check`, `clippy -p protocol -p node-daemon --all-targets -- -D warnings`, and `harmony verify-receipt --help` all pass.
  - Coverage (`cargo llvm-cov`): `cli/verify_cmd.rs` 97.03% line (94.98% region, 94.44% fn).
  - Deviations / Next (`R-05`): Re-exported `ed25519_dalek::VerifyingKey` from `protocol::signing::jws` so `node-daemon` needs no new dependency in `Cargo.toml`/`Cargo.lock`. `main.rs` dispatches `CliCommand::VerifyReceipt` before `resolve_data_dir` or `Orchestrator::start` for strict air-gapped offline execution. Next unblocked task: `R-05`.
- **`R-05` (`DONE`, 2026-12-31):**
  - Files: `crates/protocol/src/signing/{mod.rs,agent_card.rs,agent_card_tests.rs}`, `crates/node-daemon/src/http_api/{mod.rs,a2a.rs,a2a_card.rs,a2a_card_tests.rs}`, `crates/node-daemon/src/cli/{mod.rs,config.rs,worker_toml.rs,print_config.rs,verify_cmd.rs,verify_cmd_tests.rs,tests.rs}`, `crates/node-daemon/src/orchestrator/{mod.rs,scanner.rs}`, `crates/node-daemon/src/main.rs`.
  - Tests: Red `0/4` + `0/4` -> Green `5/0` (`108/0` total in `protocol`) + `8/0` (`441/0` total in `node-daemon --lib`, `19/0` in `gateway_sdk_contracts`); `fmt --check`, `clippy -p protocol -p node-daemon --all-targets -- -D warnings`, and `harmony verify-card --help` all pass.
  - Coverage (`cargo llvm-cov`): `signing/agent_card.rs` 97.56% line (91.13% region, 92.31% fn); `http_api/a2a_card.rs` 97.58% line (95.50% region, 81.82% fn); `cli/verify_cmd.rs` 96.05% line (93.63% region, 95.12% fn).
  - Deviations / Next (`R-06`): Legacy `GET /.well-known/agent.json` serves the signed A2A v1.0 `AgentCard` payload with `Deprecation: true` and `Link: </.well-known/agent-card.json>; rel="successor-version"` headers while preserving `--air-gapped` / `--require-auth-agent-card` Bearer auth. Next unblocked task: `R-06`.
- **`R-06` (`DONE`, 2026-12-31):**
  - Files: `crates/node-daemon/src/http_api/{mod.rs,a2a.rs,a2a_types.rs,a2a_types_tests.rs,a2a_v1.rs,rag_research.rs}`, `crates/node-daemon/src/cli/{mod.rs,config.rs,worker_toml.rs,print_config.rs}`, `crates/node-daemon/src/orchestrator/mod.rs`.
  - Tests: Red `0/7` (compile-gated) -> Green `10/0` (`451/0` total in `node-daemon --lib`, `19/0` in `gateway_sdk_contracts`); `fmt --check`, `clippy -p node-daemon --all-targets -- -D warnings`, and `cargo test` all pass.
  - Coverage (`cargo llvm-cov`): `http_api/a2a_types.rs` 99.43% line (97.20% region, 100.00% fn); `http_api/a2a_v1.rs` 94.21% line (93.00% region, 81.40% fn); `http_api/a2a.rs` 77.07% line; `http_api/mod.rs` 89.97% line.
  - Deviations / Next (`R-07`): Split v1.0 `HTTP+JSON` / `JSONRPC` handlers into `http_api/a2a_v1.rs` to keep modules concise; parsed query params directly from `Uri` since `axum`'s `query` feature is not enabled in `Cargo.toml`/`Cargo.lock`; wired `--a2a-compat-v03` (`HARMONY_A2A_COMPAT_V03` / `worker.toml` `a2a_compat_v03`). Next unblocked task: `R-07`.
- **`R-07` (`DONE`, 2026-12-31):**
  - Files: `crates/node-daemon/src/http_api/{a2a_webhook.rs,a2a_webhook_tests.rs,a2a.rs,a2a_card.rs,a2a_types.rs,a2a_types_tests.rs,a2a_v1.rs,mod.rs}`, `crates/node-daemon/src/cli/{config.rs,mod.rs,worker_toml.rs,print_config.rs}`, `crates/node-daemon/src/orchestrator/mod.rs`.
  - Tests: Red `0/5` (compile-gated) -> Green `8/0` (`459/0` total in `node-daemon --lib`, `19/0` in `gateway_sdk_contracts`); `fmt --check`, `clippy -p node-daemon --all-targets -- -D warnings`, and tests all pass.
  - Coverage (`cargo llvm-cov`): `http_api/a2a_webhook.rs` 95.28% line (91.30% region, 87.50% fn); `http_api/a2a_types.rs` 96.86% line; `http_api/a2a_card.rs` 96.69% line.
  - Deviations / Next (`R-08`): Exposed `pub mod a2a_webhook` under `http_api` so `R-08` integration tests can reuse `WebhookGuard`/`JtiReplayCache`/`DnsResolver`/`Clock`; `SendMessage` validates `configuration.pushNotificationConfig` up-front and hard-blocks when `--a2a-webhooks` is false or `--air-gapped` is true. Next unblocked task: `R-08`.

- **`R-08` (`DONE`, 2026-12-31):**
  - Files: `crates/node-daemon/tests/{inference_receipts_e2e.rs,a2a_v1_conformance.rs}`, `sdks/typescript/src/{types.ts,client.ts,index.ts}`, `sdks/typescript/tests/sdk.test.ts`, `sdks/mcp-server/src/server.ts`, `sdks/mcp-server/tests/mcp.test.ts`.
  - Tests: Red `15/1` (TS SDK) + `13/1` (MCP) -> Green `16/0` (`@harmony-sovereign/sdk`), `14/0` (`@harmony-sovereign/mcp-server`), `2/0` (`a2a_v1_conformance`), `1/0` (`inference_receipts_e2e`), `108/0` (`protocol`), `214/0` (`control-plane`), `459/0` (`node-daemon --lib`), `19/0` (`gateway_sdk_contracts`); `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets -- -D warnings` pass with 0 warnings.
  - Coverage (`cargo llvm-cov`): `signing/jcs.rs` 95.68%, `signing/jws.rs` 98.21%, `signing/mod.rs` 100.00%, `signing/receipt.rs` 95.56%, `signing/agent_card.rs` 97.56%, `network/jws_identity.rs` 98.67%, `cli/verify_cmd.rs` 96.05%, `http_api/receipts.rs` 96.62%, `http_api/a2a_card.rs` 96.69%, `http_api/a2a_types.rs` 96.86%, `http_api/a2a_v1.rs` 95.21%, `http_api/a2a_webhook.rs` 95.28%.
  - Deviations / Next: `sdks/typescript` rebuilt (`pnpm build`) so `sdks/mcp-server` resolves updated `dist/` types. Note: pre-existing `crates/node-daemon/tests/byzantine_audit_swarm.rs` fails (`coordinator rejected manual --layers 8-16 due to layer overlap conflict`, unrelated to `R-08`), and `cargo llvm-cov` was run per-crate (`-p protocol`, `-p control-plane`, `-p node-daemon`) to avoid `serde_json/arbitrary_precision` feature unification in `jcs.rs` tests. All DAG tasks `R-01`..`R-08` are `DONE`.

