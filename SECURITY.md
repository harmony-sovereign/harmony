# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.1.1` (`main` & 0.1.1) | Yes |

---

## Reporting a Vulnerability

**Please do not open public GitHub issues for suspected security vulnerabilities.**

- **Primary Channel:** [GitHub Private Vulnerability Reporting](https://github.com/harmony-sovereign/harmony/security/advisories/new)
- **Email:** `security@harmonysovereign.com`

Please include the affected component (`node-daemon`, `control-plane`, `knowledge-plane`, `compute-plane`, `protocol`, SDKs, or MCP server), Harmony version or commit SHA, reproduction steps or proof of concept, and impact assessment.

**Response Targets:**

- Acknowledgement within **48 hours**
- Initial triage and severity assessment within **7 days**
- Coordinated remediation, regression tests, and advisory publication (with reporter credit unless anonymity is requested)

---

## Security Architecture & Threat Model

Harmony Sovereign is engineered around defense-in-depth across transport, admission, storage, gateway HTTP/MCP surfaces, and local model/RAG sandboxing:

### 1. Transport, Peer Identity & Live Revocation

- **CA-Less Mutual TLS 1.3 over QUIC (`quinn` + `rustls` `ring`):** Each node generates a self-signed Ed25519 leaf certificate (`~/.harmony/identity.key`) and derives `PeerId = hex(SHA-256(SPKI/DER))`. Session-ticket resumption is disabled so allowlist and revocation changes apply to every new connection.
- **Live TLS-Layer ACL (`PeerTlsAcl` / `PeerCertVerifier`):** `--allowed-peers` / `--allowed-peers-file` (`HARMONY_ALLOWED_PEERS_FILE`) and `<data_dir>/revoked-peers.txt` are checked directly inside the TLS handshake. Removing a peer from `allowed-peers.txt` or calling `POST /v1/swarm/peers/{peer_id}/revoke` persists revocation atomically and disconnects active QUIC sessions immediately.
- **Pre-Admission Frame Caps & Wire Bounds:** Unauthenticated peers cannot exceed `MAX_UNADMITTED_FRAME_LEN` (32 KiB); `bincode` deserialization enforces strict allocation caps, and tensor activations validate rank (`<= 4`), sequence length (`<= 32,768`), and checked element counts (`ProtocolError::InvalidActivation`). Cross-peer `Message::Error` frames are sanitized via `sanitize_peer_error` to strip host paths, OS errors, and internal stack traces while logging full details locally.
- **Safe GGUF Header Pre-Validation & Checked Arithmetic:** `SafeGgufHeaderParser` validates magic, version (`2 | 3`), tensor/metadata caps (`16,384` tensors, `8,192` KV pairs, `16 MiB` strings, `64 MiB` header, `1,048,576` array elements), and checked non-overlapping tensor extents before any `memmap2` or `candle_core` allocation. `CandleConfig`, `Slice::rope_tables` (`MAX_WIRE_SEQ_LEN = 32_768`), and `build_drafter` enforce checked arithmetic and canonical directory containment.

### 2. Cluster Admission & Discovery

- **Mandatory 256-Bit Cluster Admission:** LAN beacons (`harmony-lan-beacon-v2` port-bound MACs with bounded `(PeerId, timestamp_ms, nonce)` replay protection) and `PeerRegister` / `RegisterAck` handshakes use keyed BLAKE3 proofs verified in constant time (`subtle::ConstantTimeEq`). Known public/placeholder secrets are rejected on non-loopback interfaces.
- **Time-Bounded Invites:** `harmony invite --ttl <DURATION>` produces BLAKE3-signed `swarm://<PEER_ID>@<HOST>:<PORT>?exp=<UNIX>&sig=<HEX>` URIs without leaking the raw `cluster.secret`.
- **DNS Discovery:** `--dns-seed` uses the system/local resolver without falling back to external public resolvers (`8.8.8.8`).

### 3. Secret Storage & Memory Hygiene

- **Restricted File Permissions (`control_plane::secret_fs`):** `identity.key`, `node-identity.key.der`, `receipt-signing.key`, `cluster.secret`, `node-profile.json`, `config.toml`, `revoked-peers.txt`, exported credentials, and `--audit-log-path` JSONL files are created atomically with `0o600` (`0o700` dirs) on Unix and protected owner + `SYSTEM` + `Administrators` DACLs on Windows, rejecting symlinks.
- **In-Memory Zeroization & Constant-Time Auth:** Private key material, `AdmissionConfig`, `Config`, `ChildCommandSpec`, `SwarmNodeBuilder`, `AdmissionProof`, and gateway secret caches (`HttpApiState::{api_key, cluster_secret}`) are wrapped in `zeroize::Zeroizing` / `ZeroizeOnDrop` with custom `fmt::Debug` redacting secrets as `"[REDACTED]"`. Bearer token verification hashes both provided and expected tokens with `blake3::hash` before `subtle::ConstantTimeEq` comparison to eliminate length timing side-channels.
- **Process-Table Hygiene:** `--api-key-file` (`HARMONY_API_KEY_FILE`) and `--cluster-secret-file` (`HARMONY_CLUSTER_SECRET_FILE`) are preferred; passing `--api-key` or `--cluster-secret` on `argv` logs a startup security-audit warning (`cli_secret_in_argv`).
- **One-Time Credential Reveal & Ed25519 Receipt Keys:** Auto-generated 256-bit API tokens and cluster secrets are revealed once on creation/rotation and redacted thereafter unless rotated (`--rotate-token`, `--rotate-all-secrets`, `POST /v1/swarm/token/rotate`). `WorkReceipt`s are signed by a persistent CSPRNG `receipt-signing.key`.

### 4. HTTP Gateway, Web UI & MCP Hardening

- **Loopback Default & Native `rustls` HTTPS:** `harmony serve` binds `127.0.0.1:8787` by default, auto-generates a 256-bit Bearer token if none is supplied, and supports native TLS via `--http-tls-cert` / `--http-tls-key`. Credential reveal/rotation over cleartext non-loopback HTTP is rejected unless `--allow-remote-credential-reveal` is explicitly passed.
- **Rate Limiting, Proxy Trust & CORS:** Requests are rate-limited by peer TCP `SocketAddr` (trusting `X-Forwarded-For` / `X-Real-IP` only from `--trusted-proxies`), failed authentication is capped at 30 RPM per IP, and cross-origin browser reads are denied by default (`--cors-allow-origins`).
- **CSRF & Browser Security Headers:** Token rotation requires `X-Harmony-Action: rotate-token` and same-origin `Origin`/`Sec-Fetch-Site` validation. Web UI routes emit strict `Content-Security-Policy` (`default-src 'self'; script-src 'self'; object-src 'none'; frame-ancestors 'none'`), `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `X-Content-Type-Options: nosniff`.
- **MCP Streamable HTTP Hardening (`harmony-mcp`):** Enforces `Host` and `Origin` allowlists against DNS rebinding, requires `MCP_HTTP_BEARER_TOKEN` on non-loopback binds, caps request bodies (`16 MiB` default), and warns if secrets are passed on `argv`.
- **Forensic Audit Logging:** Security-relevant denials, revocations, rotations, and auth failures emit structured tracing events under `target: "harmony::security_audit"`.

### 5. Air-Gap Enclave, Model Integrity, RAG Isolation & Sandboxing

- **Strict `--air-gapped` (`HARMONY_AIR_GAPPED=1`):** Blocks uncached Hugging Face HTTP fetches, disables UDP `:7778` LAN discovery beacons, restricts providers to local-filesystem `local-mirror`, rejects external `--dns-seed` resolution, gates `GET /.well-known/agent.json`, defaults `--rag-private=true`, and pairs with `Policy::none()` redirect blocking on loopback bridges (and `huggingface.co` / `hf.co` HTTPS-only redirect filtering otherwise).
- **Model Integrity & Path Containment:** Supports immutable `org/repo@<40-hex-sha>` pinning, `--hf-revision`, `--require-model-checksums` (`SHA256SUMS` / LFS `X-Linked-Etag`), canonical path containment inside the model/cache root, and `--p2p-weights` per-chunk + root BLAKE3 verification.
- **Federated RAG Isolation & Prompt-Injection Defense:** Remote QUIC mutations (`RagIngestRequest` / `RagDocDeleteRequest`) are disabled unless `--allow-remote-rag-write` is set; `--rag-private` + `--rag-allowed-peers` enforce read ACLs; untrusted chunks are wrapped in `<untrusted_context>` XML fences and encoded via `SwarmTokenizer::encode_untrusted`; Tantivy BM25 queries are capped (`MAX_BM25_QUERY_TERMS = 64`, `MAX_RAG_QUERY_TEXT_BYTES = 16,384`); and PDF ingestion enforces `32 MiB` input/decompression caps and `25,000` object caps.
- **Hermetic Starlark Planner:** Deep Research scripts run without file, network, clock, process, or `load` access (`LibraryExtension::Print` only), bounded by `200,000` ticks, `64 MiB` heap, `64` call-stack depth, and `16 KiB` script size on `spawn_blocking`.

---

## Verifying Official Release Artifacts

Every tagged GitHub release ships checksums, Sigstore Cosign signatures, and SLSA build-provenance attestations:

```bash
# 1. Verify binary SHA-256 against SHA256SUMS.txt
grep '  harmony-linux-x86_64$' SHA256SUMS.txt | sha256sum -c -

# 2. Verify keyless Sigstore Cosign signature on SHA256SUMS.txt
cosign verify-blob \
  --certificate SHA256SUMS.txt.pem \
  --signature SHA256SUMS.txt.sig \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  --certificate-identity-regexp '^https://github\.com/harmony-sovereign/harmony/\.github/workflows/release\.yml@' \
  SHA256SUMS.txt

# 3. Verify GitHub build provenance attestation
gh attestation verify ./harmony-linux-x86_64 --owner harmony-sovereign
```
