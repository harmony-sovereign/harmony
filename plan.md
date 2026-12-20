Inspected the Harmony repository (`/home/karlito/development/harmony/harmony`) at `HEAD = 0e34141` (`wireQuantMode`).

- **`git status` / `git diff` summary**: `Cargo.toml` and `Cargo.lock` already carry a local uncommitted patch adding `"rustls-tls"` to workspace `reqwest` (pulling `hyper-rustls 0.27.11` with `ring` and `webpki-roots 1.0.12`, with zero `aws-lc-rs` crates in the graph), alongside untracked `deploy/k8s-homelab/`.

Below is the copy-pasteable `plan.md` for the repository root.

````markdown
# Harmony Homelab Deployment Stabilization Plan (`0e34141`)

Target baseline: commit `0e34141` (`wireQuantMode` branch).
 Note on local working tree (`git status` / `git diff`): `Cargo.toml` and `Cargo.lock` already contain a local uncommitted patch adding `"rustls-tls"` to workspace `reqwest` (`hyper-rustls 0.27.11`, `webpki-roots 1.0.12`); keep and verify that patch as part of Step 1 below.

---

## 1. Verified Root Causes

### Issue 1 (P0) — Hugging Face Xet Bridge Deterministic SHA-256 Mismatch
- **Confirmed (`crates/node-daemon/src/hf_fetch_io.rs:42-61`, `267-283`, `340-377`, `448-454`):**
  1. `build_hf_client()` (`hf_fetch_io.rs:44-58`) uses `reqwest::redirect::Policy::custom(...)` with `attempt.follow()` (line 49), automatically following up to 10 redirects across `huggingface.co` / `*.hf.co`.
  2. When `client.get(&url).send().await` (`hf_fetch_io.rs:341-345`) resolves `model.safetensors`, Hugging Face Hub's `HTTP 302` carries `x-linked-etag: "c1b9b30e..."` (the real LFS file SHA-256) and redirects to `https://us.aws.cdn.hf.co/xet-bridge-us/...`. Auto-redirecting discards all `302` headers and returns only the final `HTTP 200` response.
  3. The Xet Bridge `200` response omits `x-linked-etag` and `x-checksum-sha256` and returns `etag: "b6cf5fd6..."` (a 64-hex-char Xet CAS hash). `extract_header_sha256` (`hf_fetch_io.rs:268-281`) falls back to `"etag"`, validates `is_sha256_hex` (true for any 64-char hex string), and sets `expected_sha = Some("b6cf5fd6...")`, causing `stream_verified_to_part` (`hf_fetch_io.rs:450-453`) to fail deterministically after streaming all 3.08 GB.

### Issue 2 (P0) — `reqwest` TLS Feature & `--locked` Build
- **Confirmed (`Cargo.toml:38`, `Dockerfile:26-28`):**
  1. At `0e34141`, workspace `reqwest` was declared as `reqwest = { version = "0.12", default-features = false, features = ["json"] }` with no TLS backend, causing `reqwest` to fail immediately on `https://` URLs with `invalid URL, scheme is not http`.
  2. Workspace TLS crates exclusively use `ring` (`Cargo.toml:32-34`: `quinn` `rustls-ring`, `rustls` `ring`, `tokio-rustls` `ring`; explicit `rustls::crypto::ring::default_provider()` at `crates/control-plane/src/transport/tls.rs:302` and `crates/node-daemon/src/http_api/tls.rs:47`, with no `CryptoProvider::install_default()`).
  3. Verified via `cargo tree`: enabling `"rustls-tls"` on `reqwest 0.12.28` resolves `__rustls-ring` + `hyper-rustls 0.27.11` (`ring`) + `webpki-roots 1.0.12` and introduces **zero** `aws-lc-rs` dependencies, avoiding any `rustls 0.23` dual-provider panic.
  4. Audited all workspace `reqwest` callers (`hf_fetch_io.rs`, `compute-plane/src/bridge_backend.rs`, `knowledge-plane/src/embedding.rs`, `node-daemon/src/cli/launch.rs`): `Response::chunk()` is built into core `reqwest` without `stream`, and loopback bridges use `.json()` over `http://`. No other `reqwest` features are missing.

### Issue 3 (P1) — `pre-admission frame rejected` Swallowing & Stale Gateway Peer State
- **Confirmed — `TransportError` Swallowing (`crates/control-plane/src/transport/mod.rs:360-378`, `386-388`, `430-436`, `459-470`):**
  - When `read_inbound_frame_bytes` returns `Err(e)` for an unadmitted peer, `serve_stream` calls `close_rejected_connection(peer, conn, b"pre-admission frame rejected")` without passing `e`. The `WARN` security audit log records only the static reason string while `serve_connection` (`transport/mod.rs:387`) logs `error = %e` at `debug!`, hiding it under `RUST_LOG=info`.
- **Confirmed — Stale Gateway State (`mesh_peers: 1, known_peers: 0, peers: [], covered_layers: 0`):**
  1. **Warmup window with `local_record() == None` (`crates/control-plane/src/network/mod.rs:307-314`, `crates/node-daemon/src/orchestrator/mod.rs:737,786`, `crates/node-daemon/src/orchestrator/membership.rs:184-392`):** The worker binds UDP `:7777` in `ControlPlaneNetwork::start` with `local.capability = None` *before* `join_swarm` downloads and loads shards (which then failed on Issue 1 before ever reaching `set_local_capability` at `membership.rs:392`). When the gateway dials the worker via `--dns-seed` (`harmony-headless`, which selects `app: harmony-worker` only) and calls `register_with` (`network/mod.rs:643-678`), the worker replies `RegisterAck { accepted: true, self_record: None, peers: [] }` (`network/handler.rs:181-186`). Gateway inserts the worker into `self.mesh` (`mesh_peers: 1`) and `self.bootstrap` (`lan_dns.rs:480-485`), while `absorb()` (`network/mod.rs:752-777`) skips registry insertion because `self_record` is `None` (`known_peers: 0`). Because the worker is not in `gateway.registry`, `eviction_loop` (`rtt_receipts.rs:376`) never evicts it from `mesh`; because it is in `gateway.bootstrap`, `record_ping_failure` (`rtt_receipts.rs:260-261`) never drops it either.
  2. **`heartbeat_loop` broken against restarted / warming peers (`crates/control-plane/src/network/rtt_receipts.rs:322-355` vs `transport/mod.rs:248-262, 397-405`):**
     - On clean worker shutdown (`SIGTERM`) or `close_rejected_connection`, `ApplicationClosed` causes the gateway to insert the worker's persistent `PeerId` (`--data-dir`) into `transport.shared.departed` (`transport/mod.rs:404`). `heartbeat_loop` (`rtt_receipts.rs:330`) checks `has_departed(&peer)` even for `bootstrap_addrs` seeds and permanently stops redialing.
     - Whenever a new QUIC connection is opened to a restarted worker (e.g. by `dns_discovery_loop` at `lan_dns.rs:691` or `heartbeat_loop` at `rtt_receipts.rs:336`), the restarted worker has an empty `admitted_peers` set, while the gateway still has the worker in `gateway.mesh`. If `heartbeat_loop` sends `Message::PeerHeartbeat` (`tag = 2`) before `PeerRegister` completes on that connection, the worker's transport `AdmissionGate` (`transport/mod.rs:254-262`) rejects `tag = 2` before `ControlHandler` runs, logs `pre-admission frame rejected`, and closes the connection. The gateway receives `TransportError::Io` rather than `TransportError::Remote { code: RpcErrorCode::Rejected }`, so the `RpcErrorCode::Rejected => net.register_with(&peer)` recovery branch (`rtt_receipts.rs:348-353`) never fires.
     - Furthermore, while `!net.registry.contains(&peer)` (worker returned `self_record: None` during weight download), `heartbeat_loop` sends `PeerHeartbeat` (which only returns `PeerDirectorySync` excluding `from`, and `discover()` at `network/mod.rs:831` drops the worker's self-hosted `"0.0.0.0:7777"` record because `dialable_addr("0.0.0.0:7777")` is `None`) rather than re-running `register_with(&peer)` to absorb `self_record` once ready.
  3. **Duplicate startup DNS seed dials & closed-connection `Io` misclassification (`crates/control-plane/src/network/lan_dns.rs:430-496, 632-723` & `transport/mod.rs:231-235, 332, 430-436`):**
     - `ControlPlaneNetwork::start` (`network/mod.rs:365`) spawns `dns_discovery_loop`, whose `tokio::time::interval` ticks immediately at `t = 0` (while `local_register().is_none()`) and dials `--dns-seed` concurrently with `join_swarm`'s `bootstrap_dns_seeds()` (`membership.rs:164`). The second connection closes the first with `b"superseded"` (`transport/mod.rs:332`). Any idle pooled stream on the first connection (opened by `bootstrap_dns_seeds`'s pre-admission `ping_peer` at `lan_dns.rs:487`) fails `recv.read_exact` with `TransportError::Io("connection lost")`, which `serve_stream` (`transport/mod.rs:430-435`) misclassifies as `peer_admission_denied` (`pre-admission frame rejected`) if admission has not yet completed.
- **Unconfirmed (Open Hypothesis until `%e` logging runs in cluster):**
  - Because `serve_stream` discarded `%e` at `00:14:36.676806Z` (~9–10 ms offset from gateway `00:14:36.666732Z`/`00:14:36.667528Z` across the two hosts), the exact single `00:14:36.676806Z` log line was either **(a)** `TransportError::Io` from the concurrent `dns_discovery_loop` + `bootstrap_dns_seeds` connection supersede on the pre-admission `Ping` stream, or **(b)** `TransportError::Codec("message type tag 2 rejected before cluster admission")` from an early `PeerHeartbeat` hitting an unadmitted worker session. Both underlying defects are confirmed in source and fixed below.

---

## 2. Scope & Non-Goals

- **In Scope:**
  - `Cargo.toml` and `Cargo.lock` (`reqwest` `rustls-tls` feature and lockfile sync for `--locked` Docker builds).
  - `crates/node-daemon/src/hf_fetch_io.rs` and `crates/node-daemon/src/hf_fetch_tests.rs` (manual redirect following, Hub SHA-256 preservation, Xet/CDN `etag` isolation, throttled shard download `INFO` progress logs, regression tests).
  - `crates/control-plane/src/transport/mod.rs`, `crates/control-plane/src/network/{mod.rs,lan_dns.rs,rtt_receipts.rs}`, and sibling test modules `crates/control-plane/src/{transport/tests.rs,network/tests.rs}`.
- **Non-Goals (Do NOT Modify):**
  - No changes to `deploy/k8s/`, `deploy/k8s-homelab/`, Kubernetes Secrets, ConfigMaps, or PVCs.
  - No wire protocol breaking changes (`WIRE_VERSION` and frame layout remain unchanged).
  - Follow workspace convention: **zero inline `#[cfg(test)] mod tests` blocks** in `src/*.rs`; all new tests go in existing sibling test files (`hf_fetch_tests.rs`, `transport/tests.rs`, `network/tests.rs`).

---

## 3. Ordered Implementation Steps

### Step 1 — `Cargo.toml` & `Cargo.lock`: Enable `reqwest` `rustls-tls`
- **`Cargo.toml` (`[workspace.dependencies]`, line 38):**
  - Ensure `reqwest` is configured as:
    ```toml
    reqwest = { version = "0.12", default-features = false, features = ["json", "rustls-tls"] }
    ```
- **`Cargo.lock`:**
  - Keep/refresh lockfile entries via `cargo check --workspace --all-targets --locked` (or `cargo update -p reqwest --precise 0.12.28` if unlocked refresh is needed) so `cargo build --release --locked --bin harmony` succeeds with zero unrelated crate upgrades and zero `aws-lc-rs` crates in `cargo tree`.

### Step 2 — `crates/node-daemon/src/hf_fetch_io.rs`: Manual HF Redirects, Digest Isolation & Throttled Progress Logging
1. **Disable auto-redirects in `build_hf_client()` (`hf_fetch_io.rs:42-61`):**
   - Replace `reqwest::redirect::Policy::custom(...)` with `reqwest::redirect::Policy::none()`.
2. **Parameterize `extract_header_sha256` (`hf_fetch_io.rs:267-283`):**
   - Change signature to `pub(super) fn extract_header_sha256(headers: &reqwest::header::HeaderMap, allow_generic_etag: bool) -> Option<String>`.
   - Always check `["x-linked-etag", "x-checksum-sha256"]`; check `"etag"` **only** when `allow_generic_etag` is `true`.
3. **Manual redirect loop in `download_if_missing_with_options` (`hf_fetch_io.rs:340-367`):**
   - Extract a helper `send_hf_get_following_redirects(client: &reqwest::Client, initial_url: &str) -> Result<(reqwest::Response, usize, Option<String>)>` with `const MAX_HF_REDIRECTS: usize = 10;`:
     - Parse `current_url = reqwest::Url::parse(initial_url)?`, track `hops = 0usize` and `redirect_sha: Option<String> = None`.
     - Loop: send `client.get(current_url.clone()).send().await` (attach context referencing `initial_url` rather than presigned CDN query strings).
     - Match redirect statuses (`301 | 302 | 303 | 307 | 308`):
       - If `hops >= MAX_HF_REDIRECTS`, `bail!("too many Hugging Face redirects (max {MAX_HF_REDIRECTS}) for {initial_url}")`.
       - If `redirect_sha.is_none()`, set `redirect_sha = extract_header_sha256(resp.headers(), false)` (capturing Hub `x-linked-etag` / `x-checksum-sha256`, never generic `etag`).
       - Read `reqwest::header::LOCATION`, resolve relative/absolute target via `current_url.join(loc_str)?`.
       - Enforce `is_allowed_hf_redirect_url(&next_url)`; on failure, `bail!("blocked Hugging Face redirect to disallowed target {}://{}", next_url.scheme(), next_url.host_str().unwrap_or("<unknown>"))`.
       - Increment `hops += 1`, set `current_url = next_url`, and continue.
     - On non-redirect response, return `Ok((resp, hops, redirect_sha))`.
   - Back in `download_if_missing_with_options`:
     - Preserve `404` + `optional => Ok(false)` and `!status.is_success() => bail!(...)`.
     - Compute `let header_sha = redirect_sha.or_else(|| extract_header_sha256(response.headers(), hops == 0));`.
       - Direct responses (`hops == 0`) still accept 64-hex `etag` when `x-linked-etag` / `x-checksum-sha256` are absent.
       - Redirected CDN/Xet responses (`hops > 0`) **never** treat generic `200` `etag` as a file SHA-256; if Hub headers and `SHA256SUMS` lack a digest, `expected_sha` is `None` (triggering the existing `security.require_checksums` rejection at lines 368-375, and skipping `.harmony-sha256.lock` recording when checksums are optional).
     - Keep manifest conflict check (`manifest != header => bail!(...)`) and `record_verified_lock_entry` unchanged.
4. **Throttled `INFO` progress logging in `stream_verified_to_part` (`hf_fetch_io.rs:398-464`):**
   - Read `let total_bytes = response.content_length();` before the chunk loop.
   - Track `downloaded_bytes: u64 = 0`, `started = std::time::Instant::now()`, `last_log = started`, and `last_pct_bucket: u64 = 0` (`const PROGRESS_MIN_BYTES: u64 = 16 * 1024 * 1024; const PROGRESS_LOG_INTERVAL: Duration = Duration::from_secs(30);`).
   - On each chunk, increment `downloaded_bytes += chunk.len() as u64`:
     - When `total_bytes.is_some_and(|t| t >= PROGRESS_MIN_BYTES)`: compute `pct_bucket = ((downloaded_bytes.saturating_mul(100)) / total).min(100) / 10`; if `pct_bucket > last_pct_bucket || last_log.elapsed() >= PROGRESS_LOG_INTERVAL`, update `last_pct_bucket = pct_bucket`, `last_log = Instant::now()`, and log `tracing::info!(artifact = %rel_path, downloaded_mb = downloaded_bytes / (1024 * 1024), total_mb = total / (1024 * 1024), progress_pct = (downloaded_bytes.saturating_mul(100)) / total, elapsed_secs = started.elapsed().as_secs(), "downloading Hugging Face artifact")`.
     - When `total_bytes.is_none()` and `last_log.elapsed() >= PROGRESS_LOG_INTERVAL`: update `last_log` and log `tracing::info!(artifact = %rel_path, downloaded_mb = downloaded_bytes / (1024 * 1024), elapsed_secs = started.elapsed().as_secs(), "downloading Hugging Face artifact")`.

### Step 3 — `crates/control-plane/src/transport/mod.rs`: Log Pre-Admission `TransportError` & Avoid Closed-Connection False Denials
1. **Expose live connection `stable_id` helper on `QuicTransport` (`transport/mod.rs`, near `is_connected` lines 915-920):**
   - Add `pub(crate) fn connection_stable_id(&self, peer: &str) -> Option<usize>` returning `lock(&self.shared.pool).get(peer).filter(|l| l.conn.close_reason().is_none()).map(|l| l.conn.stable_id())`.
2. **Include `%e` in `close_rejected_connection` (`transport/mod.rs:360-378`):**
   - Update signature to `fn close_rejected_connection(&self, peer: &str, conn: &quinn::Connection, reason: &[u8], error: Option<&TransportError>)` (or pass `detail: &dyn std::fmt::Display`).
   - Emit `error = %detail` in the `warn!(target: "harmony::security_audit", event = "peer_admission_denied", ...)` log while keeping the wire `conn.close(1u32.into(), reason)` payload short (`b"pre-admission frame rejected"` / `b"pre-admission stream timed out"`).
3. **Skip false-positive rejection when connection already closed under an idle stream (`transport/mod.rs:430-436`, `459-470`):**
   - In both `Err(e)` arms of `serve_stream`, when `!self.is_peer_admitted(peer)`:
     - If `matches!(e, TransportError::Io(_)) && conn.close_reason().is_some()` (the connection was already closed, e.g., `b"superseded"` or remote disconnect while a pooled pre-admission `Ping` stream awaited reuse), do **not** call `close_rejected_connection`; simply `return Err(e)`.
     - Otherwise, stop/reset the stream and call `self.close_rejected_connection(peer, conn, b"pre-admission frame rejected", Some(&e))`.

### Step 4 — `crates/control-plane/src/network/{mod.rs,lan_dns.rs,rtt_receipts.rs}`: Prevent Duplicate Startup DNS Dials & Self-Heal Stale/Restarted Mesh Peers
1. **Track outbound registered connection IDs (`crates/control-plane/src/network/mod.rs`):**
   - Add `mesh_conn_ids: Mutex<HashMap<PeerId, usize>>` to `ControlPlaneNetwork` (initialized empty in `ControlPlaneNetwork::start`).
   - In `register_with` (`network/mod.rs:673-677`), after `self.mark_peer_admitted(peer)` and `lock(&self.mesh).insert(peer.to_string())`, record the current connection ID:
     ```rust
     if let Some(cid) = self.transport.connection_stable_id(peer) {
         lock(&self.mesh_conn_ids).insert(peer.to_string(), cid);
     }
     ```
   - Clean up `lock(&self.mesh_conn_ids).remove(peer)` in `forget_peer` (`network/mod.rs:1036-1041`) and `eviction_loop` (`rtt_receipts.rs:381-383`).
2. **Allow `discover()` to refresh already-connected / bootstrap peers advertising `0.0.0.0` (`crates/control-plane/src/network/mod.rs:831-833`):**
   - When `!self.registry.contains(&id)`, resolve the dial address with fallback to observed/bootstrap addresses:
     ```rust
     let Some(addr) = dialable_addr(&record.capability.listen_addr)
         .or_else(|| self.transport.remote_addr(&id))
         .or_else(|| lock(&self.bootstrap_addrs).get(&id).copied())
     else {
         continue;
     };
     ```
3. **Eliminate duplicate startup DNS seed dials (`crates/control-plane/src/network/lan_dns.rs:451-489, 652`):**
   - In `dns_discovery_loop` (`lan_dns.rs:652`, right after `tokio::select!` tick): add `if net.local_register().is_none() { continue; }` (matching `lan_discovery_loop`'s `should_ignore_lan_beacon_peer` guard at `lan_dns.rs:363`) so `dns_discovery_loop` does not open a duplicate unauthenticated connection at `t = 0` while `bootstrap_dns_seeds()` is running.
   - In `bootstrap_dns_seeds()` (`lan_dns.rs:480`), also record `lock(&self.dns_dial_attempts).insert(addr, Instant::now());` for connected addresses so the first post-capability `dns_discovery_loop` tick respects `DIAL_BACKOFF` if `self_record` is still warming up.
4. **Fix `heartbeat_loop` reconnection and re-registration (`crates/control-plane/src/network/rtt_receipts.rs:319-356`):**
   - Check `let bootstrap_addr = lock(&net.bootstrap_addrs).get(&peer).copied();` and `let is_bootstrap = bootstrap_addr.is_some();`.
   - When `!net.transport.is_connected(&peer)`:
     - Resolve `addr = bootstrap_addr.or_else(|| net.registry.capability_of(&peer).and_then(|c| super::dialable_addr(&c.listen_addr)))`. If `addr.is_none()`, remove unreachable non-bootstrap orphan from `net.mesh` (`if !is_bootstrap { lock(&net.mesh).remove(&peer); lock(&net.mesh_conn_ids).remove(&peer); }`) and `return`.
     - Only skip on `net.transport.has_departed(&peer)` when `!is_bootstrap` (persistent-identity bootstrap / `--dns-seed` nodes send `ApplicationClosed` on pod restart and must be re-dialed once `net.try_claim_dial(&peer)` allows).
     - After `net.transport.connect_within(addr, Some(&peer), redial).await` succeeds, immediately call `let _ = net.register_with(&peer).await; return;` instead of sending an unadmitted `PeerHeartbeat` (`tag = 2`).
   - When `net.transport.is_connected(&peer)` is `true`:
     - Check whether the active QUIC connection has completed `register_with` and whether `net.registry.contains(&peer)`:
       ```rust
       let current_cid = net.transport.connection_stable_id(&peer);
       let registered_on_conn = current_cid.is_some()
           && lock(&net.mesh_conn_ids).get(&peer).copied() == current_cid;
       if !registered_on_conn || !net.registry.contains(&peer) {
           let _ = net.register_with(&peer).await;
           return;
       }
       ```
       This ensures:
       1. A connection freshly opened by `dns_discovery_loop` to a restarted worker never sends an unadmitted `PeerHeartbeat` (`tag = 2`).
       2. A gateway whose initial `RegisterAck` had `self_record: None` (while the worker was downloading/loading shards) polls `register_with(&peer)` on heartbeat ticks until `self_record` becomes `Some(...)` and populates `gateway.registry`.
     - Keep the `PeerHeartbeat` `RpcErrorCode::Rejected => net.register_with(&peer)` arm, and if `PeerHeartbeat` fails with `TransportError::Io(_)` while `is_connected` is now false, clear `lock(&net.mesh_conn_ids).remove(&peer)` so the next tick re-registers cleanly.

---

## 4. Security & Compatibility Invariants

- **SSRF & Redirect Safety (`is_allowed_hf_redirect_url`):** Preserves HTTPS-only enforcement, max 10 redirect hops, no username/password userinfo, no IP literals (`127.0.0.1`, `169.254.169.254`, `[::1]`), and strict `huggingface.co` / `*.huggingface.co` / `hf.co` / `*.hf.co` host suffix validation on every manual hop.
- **Checksum Integrity (`--require-model-checksums`):** Never trusts generic `etag` headers from redirected CDN/Xet responses (`hops > 0`); preserves Hub `x-linked-etag` / `x-checksum-sha256` verification, `SHA256SUMS` conflict rejection (`manifest != header`), atomic `.part` cleanup on mismatch, and `.harmony-sha256.lock` recording only for verified SHA-256 digests.
- **Air-Gapped Mode (`--air-gapped`):** `client` remains `None` in air-gapped mode, blocking before any outbound HTTP call.
- **Pre-Admission DoS & Auth Gate:** Unadmitted QUIC connections remain capped at `MAX_UNADMITTED_FRAME_LEN` (32 KiB) and restricted to `MessageType::Ping | MessageType::PeerRegister` before payload allocation; replay cache (`admission_replay_cache`) and `PeerTlsAcl` TLS handshake verification remain untouched (`register_with` generates a fresh monotonic nonce per registration attempt).
- **Single Rustls Crypto Provider:** Workspace compiles only `rustls/ring` (`aws-lc-rs` absent), preventing multi-provider ambiguity panics.

---

## 5. Test Plan

### A. `crates/node-daemon/src/hf_fetch_tests.rs`
Use a local loopback `tokio_rustls::TlsAcceptor` (`rcgen::generate_simple_self_signed(vec!["huggingface.co".into(), "us.aws.cdn.hf.co".into()])`) and a `reqwest::Client` built with `.redirect(reqwest::redirect::Policy::none()).resolve("huggingface.co", addr).resolve("us.aws.cdn.hf.co", addr).add_root_certificate(reqwest::Certificate::from_der(&cert_der)?)` passed to `super::io::download_if_missing_with_options`, testing real `rustls-tls` HTTPS and unmodified `is_allowed_hf_redirect_url`:
1. `hf_xet_redirect_preserves_302_x_linked_etag_over_cdn_200_xet_etag`:
   - `https://huggingface.co:{port}/.../resolve/{sha}/model.safetensors` returns `302 Found` with `x-linked-etag: "<real_body_sha256>"` and `Location: https://us.aws.cdn.hf.co:{port}/xet-bridge-us/model.safetensors`.
   - CDN endpoint returns `200 OK` with no `x-linked-etag` and `etag: "<different_64_hex_xet_cas_hash>"` plus the shard bytes.
   - Assert download succeeds under `require_checksums: true`, file exists on disk, and `.harmony-sha256.lock` records `<real_body_sha256>` (not the Xet `etag`).
2. `hf_redirect_without_hub_digest_ignores_cdn_200_etag_and_enforces_require_checksums`:
   - Hub `302` omits `x-linked-etag` and `x-checksum-sha256`; CDN `200` returns a 64-hex `etag` that does *not* match body SHA-256; no `SHA256SUMS` manifest.
   - Assert `require_checksums: true` fails with `"without SHA-256 digest"` (`--require-model-checksums`), and `require_checksums: false` succeeds without a false SHA-256 mismatch and does **not** write the CDN `etag` into `.harmony-sha256.lock`.
3. `hf_direct_200_preserves_etag_verification_manifest_conflict_and_hop_cap`:
   - Direct (`hops == 0`) `200 OK` with 64-hex `etag` verifies body and records `.harmony-sha256.lock`; conflicting `SHA256SUMS` entry vs Hub `302` `x-linked-etag` fails with `"conflicting SHA-256 digests"`; `> 10` `302` hops fails with `"too many Hugging Face redirects"`.

### B. `crates/control-plane/src/transport/tests.rs`
1. `pre_admission_rejected_frame_logs_underlying_transport_error`:
   - Attach a scoped `tracing::Subscriber` capturing `target == "harmony::security_audit"` events (including `error` and `reason` fields).
   - Send a disallowed pre-admission message (`Message::Ack`, tag `21`) over an unadmitted `QuicTransport` with an `AdmissionGate`.
   - Assert the captured `peer_admission_denied` `WARN` event includes `reason = "pre-admission frame rejected"` **and** `error` containing `"message type tag 21 rejected before cluster admission"`.
2. `superseded_unadmitted_connection_with_idle_ping_stream_does_not_emit_admission_denied`:
   - Unadmitted client connects (`conn_1`), sends `Message::Ping` (leaving a warm pooled bidi stream waiting in `serve_stream`), then opens a second connection (`conn_2`) superseding `conn_1`.
   - Assert zero `peer_admission_denied` security audit warnings are emitted when `conn_1` closes.

### C. `crates/control-plane/src/network/tests.rs`
1. `gateway_absorbs_warming_worker_and_recovers_across_persistent_id_restarts`:
   - Start `gateway` and `worker` with matching `AdmissionConfig` (`secret_key`), shared `AllowlistConfig` containing both `PeerId`s, and a persistent `identity_dir` for `worker`.
   - Phase 1 (Warmup): Connect `gateway` to `worker` (`connect_bootstrap` + `gateway.set_local_capability` + `gateway.register_with_bootstrap`) **before** `worker.set_local_capability` is called (`worker.local_record()` is `None`). Assert `gateway.mesh_peers().len() == 1` and `gateway.registry().registered().is_empty()`.
   - Phase 2 (Weights ready): Call `worker.set_local_capability(0..28)` + `worker.enable_local_hosting()`. Wait for `gateway` heartbeat tick and assert `gateway.registry().contains(worker_id)` and `gateway.route(28)` succeeds without manual intervention.
   - Phase 3 (Two worker restarts with persistent `PeerId`): Shut down `worker` (`ApplicationClosed`), restart a new `ControlPlaneNetwork` on the same `listen_addr` and `identity_dir` (same `PeerId`, fresh empty `admitted_peers`), set capability `0..28`, and assert `gateway` automatically re-dials, re-registers without triggering `pre-admission frame rejected`, and restores `gateway.route(28)` across two consecutive restarts.

---

## 6. Verification Commands

Run from the repository root:

```bash
# 1. Verify lockfile consistency and single-provider (ring-only) TLS graph
cargo check --workspace --all-targets --locked
cargo tree --locked -i rustls -e features,normal

# 2. Targeted unit & integration regression suites
cargo test --locked -p node-daemon hf_fetch::tests
cargo test --locked -p control-plane transport::tests
cargo test --locked -p control-plane network::tests

# 3. Full workspace tests & lint check (optional clippy)
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings

# 4. Exact Dockerfile release build check
cargo build --release --locked --bin harmony
```

---

## 7. Deferred Follow-Ups (Notes Only — Out of Scope for This Plan)

1. **`deploy/k8s/` `allowed-peers.txt` Mount & Hot-Reload (`deploy/k8s/gateway-deployment.yaml:103-105,118-124`, `deploy/k8s/worker-statefulset.yaml:87-89,100-104`):**
   - Verified that `deploy/k8s/` (and `deploy/k8s-homelab/`) mounts the `harmony-allowed-peers` ConfigMap as a directory at `/etc/harmony` with `items` projection and **does not use `subPath`**. Kubelet atomic `..data` symlink swaps therefore remain compatible with `allowlist_reload_loop` (`crates/control-plane/src/network/admission.rs:433-466`), which hashes file content via BLAKE3 (`std::fs::read_to_string` follows the symlink). Avoid introducing `subPath: allowed-peers.txt` in custom overlays (which freezes the bind-mounted inode and breaks hot-reload), and note kubelet's ~60–90s ConfigMap sync propagation window.
2. **Worker Kubernetes Readiness Probe (`deploy/k8s/worker-statefulset.yaml:64-71`):**
   - `grep -qi ':1E61 ' /proc/net/udp /proc/net/udp6` checks only whether UDP `:7777` (`0x1E61`) is bound. Because `ControlPlaneNetwork::start` binds `:7777` before `join_swarm` downloads/mmaps multi-GB shards, Kubernetes marks worker pods `Ready` minutes before layers are loaded. Note `harmony-headless` sets `publishNotReadyAddresses: true` (`deploy/k8s/headless-service.yaml:9`) so bootstrap DNS discovery works regardless, but a future readiness marker file (e.g. touching `/tmp/harmony.ready` after `join_swarm` finishes) or lightweight local health probe would make `kubectl rollout status` / pod `Ready` reflect actual layer-serving readiness.
3. **Pinning `--hf-revision` (`deploy/k8s/gateway-deployment.yaml:46-47`, `deploy/k8s/worker-statefulset.yaml:41-42`):**
   - Pin `Qwen/Qwen2.5-Coder-1.5B-Instruct@<40-char-commit-sha>` (or `--hf-revision <SHA>` / `HARMONY_HF_REVISION`) across gateway and worker manifests so cached metadata, `tokenizer.json` vocab fingerprints, and `.safetensors` shards cannot drift across mutable `main` branch updates on Hugging Face Hub.
````