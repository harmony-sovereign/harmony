# Harmony Mixed-GPU Stability, Cross-Process Cache Coordination & Multi-GPU Supervision Plan

> **Architect:** Gemini Carbon (Staff Systems Architect)  
> **Target Branch / Base Commit:** `wireQuantMode` @ `8cafd7b` (`fix: preserve HF Xet x-linked-etag digest, rustls-tls, and peer recovery`)  
> **Execution Agents:** Gemini Hydrogen (Parallel Track Implementers)  
> **Methodology:** Strict Red → Green → Refactor TDD, Disjoint Worktree Ownership, Hardware-Gated Release

---

## 1. Architecture & Design Invariants

Every task across PR 1, PR 2, and PR 3 MUST uphold the following invariants (in addition to `.github/copilot-instructions.md` and `AGENTS.md`):

1. **Strict Unidirectional Crate & Open-Core Boundaries:**
   - `protocol` (`Apache-2.0`) has zero internal dependencies.
   - `control-plane` (`AGPL-3.0-only OR Apache-2.0`), `knowledge-plane` (`AGPL-3.0-only OR Apache-2.0`), `compute-plane` (`AGPL-3.0-only`), and `latency-engine` (`AGPL-3.0-only`) depend internally **only** on `protocol`.
   - `harmony-node` (`Apache-2.0`) never depends on `compute-plane`, `latency-engine`, or `node-daemon`.
   - Vendored `candle-kernels 0.11.1` (`MIT OR Apache-2.0`) MUST live at `vendor/candle-kernels` (outside `crates/*`) wired via `[patch.crates-io]` in the workspace root `Cargo.toml` so `crates/node-daemon/tests/governance_licensing.rs` and Apache-2.0 boundaries remain 100% intact.
2. **100% Backward Compatibility & Wire Stability:**
   - `protocol::serialization::WIRE_VERSION` remains **`5`** and `ACTIVATION_WIRE_VERSION` remains **`1`**. No wire-breaking message layout changes are permitted in PR 1 or PR 2.
   - Single-GPU `harmony contribute`, CPU-only `harmony contribute`, `harmony serve`, `harmony chat`, `harmony bench`, and explicit single-worker invocations MUST retain identical behavior when multi-GPU supervision is not triggered or when `--gpu-index <N>` / `--no-multi-gpu` is passed.
3. **Zero Hidden Global State & Pure Testable Boundaries:**
   - Never mutate process-wide environment variables (`std::env::set_var` / `remove_var`) at runtime inside multi-threaded async Rust (`set_var` is unsound across threads on Unix and race-prone). Pass `CUDA_DEVICE_ORDER=PCI_BUS_ID` / `CUDA_VISIBLE_DEVICES` **only** on `tokio::process::Command` child-process builders, or select explicit ordinals via `Device::new_cuda(ordinal)`.
   - Extract hardware-independent pure Rust traits/functions (arch-list parsing, MTU bounds validation, OS shard lock guards, rejection rate-limiters, VRAM layer partitioners, ephemeral port allocators) so 100% of logic is unit-tested on CPU-only Linux/macOS/Windows CI without physical GPUs or network interfaces.
4. **Cross-Platform Windows + Linux Parity:**
   - Every filesystem lock, atomic `.part` rename, UDP port bind, and subprocess lifecycle signal MUST work cleanly on both Windows (NTFS, Winsock2, MSVC + `nvcc` 12.6, Job/Ctrl+C termination) and Linux (ext4/xfs/overlayfs, BSD sockets, K8s pods).
   - Never rely on advisory lockfile existence alone (`create_new` without OS descriptor locking deadlocks permanently after `SIGKILL` / `TerminateProcess`). Always bind locks to OS file handles (`flock` on Unix via `libc`; `LockFileEx` on Windows via `windows-sys`) so the kernel releases locks automatically on abnormal process exit.
5. **Fail-Loudly on Unsupported CUDA Compute Capabilities — Never Silently Corrupt:**
   - Device kernels guarded out for older SM architectures (`moe_wmma*.cu` on `__CUDA_ARCH__ < 700` for `fp16` or `< 800` for `bf16`) MUST execute `__trap();` in `#elif defined(__CUDA_ARCH__)` rather than silently no-oping and returning uninitialized zeroed output tensors.
   - Runtime supervisor discovery (Track E) MUST compare each GPU's compute capability against build-time `compute_plane::HARMONY_CUDA_MIN_CC` and skip unsupported cards with an actionable `WARN` log rather than crashing mid-inference.
6. **Minimal Diffs, Strict Test Separation & Zero Production Panics:**
   - Production `.rs` files under `crates/*/src/` MUST obey `#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]`, start at line 1 with `//!` module docs, stay well below ~800 lines, and place all unit tests in `*_tests.rs` or `<module>/tests.rs` (zero inline `#[cfg(test)] mod tests { ... }` blocks in production `src/` files).
   - Do not add heavy external crates. Reuse crates already present in `Cargo.lock` (`libc 0.2.183`, `windows-sys 0.59.0`, `tokio`, `sha2`, `blake3`, `socket2`, `tracing`, `thiserror`, `anyhow`).

---

## 2. Current Codebase Map (Verified Against `wireQuantMode` @ `8cafd7b`)

> **Workspace Root:** `/home/karlito/development/harmony/harmony`  
> **Platform Availability Note:** Inspection host is Linux without local NVIDIA GPUs (`nvidia-smi` / `nvcc` not installed locally) and without `candle-kernels` pre-populated in `~/.cargo/registry/src`. `candle-kernels 0.11.1` (`checksum = 8dc057aec95c3b1a0e595227cd039c1436da596f79ccc9e025ba17d070315851`) and `cudaforge 0.1.6` sources were verified verbatim against their published crates.io `0.11.1` / `0.1.6` tarballs on `docs.rs`. Physical `sm_61` + `sm_75` compilation and GGUF execution are gated on the Windows dual-GPU rig (`192.168.0.179`) in Section 6.

### 2.1 Verified Workspace Members & Key Dependencies (`Cargo.toml` / `Cargo.lock`)

| Path | Package / Role | Relevant Dependencies Verified in `Cargo.lock` |
| :--- | :--- | :--- |
| `Cargo.toml` | Workspace root (`resolver = "2"`, 7 members under `crates/*`) | `candle-core = 0.11.1`, `candle-nn = 0.11.1`, `candle-kernels = 0.11.1` (transitive via `candle-core/cuda`), `cudaforge = 0.1.6`, `quinn = 0.11.9`, `rustls = 0.23.x`, `socket2 = 0.5`, `libc = 0.2.183`, `windows-sys = 0.59.0` (transitive), `tempfile = 3.10` |
| `Dockerfile` | Multi-stage Debian `bookworm-slim` container build | Copies `Cargo.toml`, `Cargo.lock`, `crates/` (lines 11–18). **Must be updated in Phase 0/Track A** to also `COPY vendor ./vendor` once `[patch.crates-io]` points to `vendor/candle-kernels`. |
| `crates/node-daemon/tests/governance_licensing.rs` | Enforces open-core licensing & forbidden dependencies | Inspects `crates/*` and `sdks/*`. Placing vendored CUDA kernels under `vendor/candle-kernels` (`MIT OR Apache-2.0`) keeps `governance_licensing` green. |

### 2.2 Verified File & Line Map for PR 1 & PR 2 Seams

| Subsystem | Verified File Path | Verified Structs / Functions & Exact Line Numbers | Field-Finding Verification / Discrepancy Notes |
| :--- | :--- | :--- | :--- |
| **CUDA Kernels (External -> Vendor)** | `candle-kernels 0.11.1`:<br>• `build.rs`<br>• `src/compatibility.cuh`<br>• `src/moe/moe_wmma.cu`<br>• `src/moe/moe_wmma_gguf.cu`<br>• `src/lib.rs` | • `build.rs:14–31` (11 PTX files via `build_ptx`)<br>• `build.rs:34–98` (15 static `.cu` files compiled into `libmoe.a` via `cudaforge::KernelBuilder`; lines `54–59` only set `-DNO_BF16_KERNEL` when `compute_cap < 80`)<br>• `compatibility.cuh:48–56` (`atomicAdd(__half*, __half)` guards `__CUDA_ARCH__ < 600` as `NO_OP` and calls 16-bit `atomicAdd(address, val)` unconditionally for `>= 600`, failing on `sm_61` Pascal because native `__half` `atomicAdd` requires `sm_70+`)<br>• `moe_wmma.cu:12` (`#include <mma.h>`), `moe_wmma.cu:26` (`using namespace nvcuda::wmma;`), `moe_wmma.cu:241` (`extern "C" void moe_gemm_wmma(...)`)<br>• `moe_wmma_gguf.cu:11` (`#include <mma.h>`), `moe_wmma_gguf.cu:23` (`using namespace nvcuda::wmma;`), `moe_wmma_gguf.cu:325` (`extern "C" void moe_gemm_gguf(...)` dispatching to `moe_gemm_gguf_prefill_kernel` when `m > 8`) | **Confirmed + Multi-Arch Nuance:** `cudaforge 0.1.6` emits `-gencode=arch=compute_XX,code=sm_XX`. In a multi-arch fatbin (`61,75,86,89`), `half` WMMA requires `__CUDA_ARCH__ >= 700` AND `nv_bfloat16` WMMA requires `__CUDA_ARCH__ >= 800` (`sm_75` lacks `bf16` WMMA). Both thresholds must be guarded in `moe_wmma.cu` and `moe_wmma_gguf.cu`. |
| **Candle CUDA Device Selection** | `crates/compute-plane/src/candle_backend/mod.rs` | • `CandleDevicePreference` (`lines 117–128`: `Cpu`, `Auto { max_vram_mb: u32 }`)<br>• `select_device` (`lines 130–160`; line `143` hardcodes `Device::new_cuda(0)`)<br>• `crates/compute-plane/src/candle_backend/kv_state.rs:260–266` (`use_turboquant_kv`: `KvQuantMode::Auto` enables TurboQuant iff `self.ram_constrained_auto && matches!(self.device, Device::Cpu)`) | **Confirmed Root Cause of Obs #5 & #7:** `Device::new_cuda(0)` always grabs runtime ordinal `0` (`FASTEST_FIRST` unless `CUDA_DEVICE_ORDER=PCI_BUS_ID` is set). Also explains why CPU `optiplex-worker-1` advertised `turboquant` while CUDA workers advertised `fp16` (`1.0x`) under `--kv-quant auto`. |
| **QUIC Transport & DPLPMTUD** | • `crates/control-plane/src/transport/mod.rs`<br>• `crates/control-plane/src/transport/tls.rs`<br>• `crates/control-plane/src/transport/tests.rs`<br>• `crates/node-daemon/src/orchestrator/mod.rs` | • `TransportConfig` (`transport/mod.rs:103–136`, field `mtu_discovery_upper_bound: u16` at `line 125`)<br>• `TransportConfig::default()` (`transport/mod.rs:156`, defaults to `9000`)<br>• `QuicTransport::bind` (`transport/mod.rs:606–610`, calls `endpoint_cfg.max_udp_payload_size(...)` if `>= 1200`)<br>• `build_quinn_transport_config` (`transport/tls.rs:344–348`, calls `mtu.upper_bound(...)` if `>= 1200`)<br>• `transport/tests.rs:390` (`assert_eq!(cfg.mtu_discovery_upper_bound, 9000)`)<br>• `orchestrator/mod.rs:679–692` (constructs `TransportConfig { ..TransportConfig::default() }` at `line 691`) | **Confirmed:** `9000` causes `(1200 + 9000) / 2 = 5100`-byte initial DPLPMTUD probe -> Winsock `10040` (`WSAEMSGSIZE`) on `NlMtu = 1500` Wi-Fi/Ethernet. |
| **CLI & Config Parsing** | • `crates/node-daemon/src/cli/mod.rs`<br>• `crates/node-daemon/src/cli/config.rs`<br>• `crates/node-daemon/src/cli/swarm_config.rs`<br>• `crates/node-daemon/src/main.rs` | • `Config` struct (`cli/mod.rs:124–339`), `CommonArgs` (`cli/mod.rs:416–715`)<br>• `Config::from_common` & validation (`cli/config.rs:150–680`)<br>• `SavedSwarmConfig` (`cli/swarm_config.rs`)<br>• `main.rs:28–75` (`CliCommand::Run(cfg)` -> `node_daemon::run(*cfg).await`) | **Discrepancy vs. Old Docs:** CLI lives in `crates/node-daemon/src/cli/*.rs` directory module (not flat `src/cli.rs`). |
| **HF Weight Fetch & Cache Locking** | • `crates/node-daemon/src/hf_fetch.rs`<br>• `crates/node-daemon/src/hf_fetch_io.rs`<br>• `crates/node-daemon/src/hf_fetch_tests.rs` | • `VERIFIED_LOCK_FILENAME = ".harmony-sha256.lock"` (`hf_fetch_io.rs:49`)<br>• `record_verified_lock_entry` (`hf_fetch_io.rs:86–126`, writes `.harmony-sha256.lock.part` -> rename without OS lock)<br>• `ensure_shard_downloaded` (`hf_fetch_io.rs:189–240`)<br>• `download_if_missing_with_options` (`hf_fetch_io.rs:334–430`)<br>• `stream_verified_to_part` (`hf_fetch_io.rs:442–550`; line `454` uses fixed `format!("{}.part", target.display())`) | **Confirmed Root Cause of Obs #3:** `.harmony-sha256.lock` is a checksum manifest, NOT an advisory lock. Two workers sharing `--hf-cache-dir` stream concurrently into the identical `model.safetensors.part` and collide on `rename` (`os error 2`). |
| **Gateway Allowlist & Admission** | • `crates/control-plane/src/transport/tls.rs`<br>• `crates/control-plane/src/transport/mod.rs`<br>• `crates/control-plane/src/network/handler.rs`<br>• `crates/control-plane/src/network/lan_dns.rs`<br>• `deploy/k8s-homelab/allowed-peers.txt` | • `AllowlistClientVerifier::verify_client_cert` (`transport/tls.rs:265–291`) & `AllowlistServerVerifier::verify_server_cert` (`transport/tls.rs:293–318`) return `CertificateError::ApplicationVerificationFailure` silently<br>• `QuicTransport::run_accept_loop` (`transport/mod.rs:703–716`) logs `incoming handshake failed` only at `debug!`<br>• `NetHandler::handle` (`network/handler.rs:64–111`) rejects disallowed `PeerRegister`/`ClaimLayers` and invalid `AdmissionProof` without `warn!`<br>• `run_lan_listener` (`network/lan_dns.rs:117–131`) silently drops disallowed beacons<br>• `deploy/k8s-homelab/allowed-peers.txt` currently requires 4 `sha256:...` entries (2 for the single dual-GPU Windows host) | **Confirmed Root Cause of Obs #6:** All 3 rejection layers drop/refuse non-allowlisted peers without a single `WARN` line. |
| **GPU Profiler & Node Orchestrator** | • `crates/node-daemon/src/profiler.rs`<br>• `crates/node-daemon/src/orchestrator/builders.rs`<br>• `crates/node-daemon/src/orchestrator/membership.rs`<br>• `crates/node-daemon/src/orchestrator/runner.rs` | • `detect_nvidia` / `parse_nvidia_smi` (`profiler.rs:187–229`, runs `nvidia-smi --query-gpu=name,memory.total,memory.free`, ignoring `CUDA_VISIBLE_DEVICES`, PCI bus ID, and compute capability)<br>• `default_gpu_vram_pledge_gb` (`orchestrator/builders.rs:54–64`, reserves `350 MB`)<br>• `build_engine` (`orchestrator/builders.rs:196–315`) & `join_swarm` (`orchestrator/membership.rs:146–240`) | **Confirmed Root Cause of Obs #5:** `profiler.rs` reports all physical GPUs via `nvidia-smi` regardless of `CUDA_VISIBLE_DEVICES`, while `CandleSliceBackend` binds CUDA ordinal `0`. |

### 2.3 Baseline Verification Commands

```bash
# Workspace formatting & lint gates
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings

# Targeted fast unit suites for PR 1 & PR 2 crates
cargo test -p compute-plane --lib
cargo test -p control-plane --lib
cargo test -p node-daemon --lib
cargo test -p node-daemon --test governance_licensing
```

---

## 3. Shared Contracts & Disjoint File Ownership Matrix

All new CLI flags, environment variables, constants, error cases, and structured log fields are frozen here **up front** so Tracks A–D (PR 1) and Track E (PR 2) integrate cleanly without drift.

### 3.1 Frozen Public Contracts

#### A. Build-Time CUDA Architecture Contract (Track A -> Track E)
- **Build Env Var `HARMONY_CUDA_ARCHS`**: Comma-separated SM numeric list (accepts `"61,75,86,89"` or `"sm_61,sm_75"`).
  - Precedence when compiling `vendor/candle-kernels` and `crates/compute-plane` (`--features cuda`):
    1. `HARMONY_CUDA_ARCHS` if set and non-empty (parsed, validated `>= 60`, deduplicated, sorted ascending).
    2. Else `CUDA_COMPUTE_CAP` if set and non-empty (single-arch override compatibility with upstream `candle-kernels` / `cudaforge`).
    3. Else default multi-arch matrix: **`61,75,86,89`** (`Pascal`, `Turing`, `Ampere`, `Ada`) + PTX virtual-arch fallback `-gencode=arch=compute_<max_cc>,code=compute_<max_cc>` (`compute_89`) so Hopper/Blackwell (`sm_90+`) JIT-compile cleanly.
  - Base PTX virtual target for the 11 PTX modules (`affine.cu` .. `unary.cu`): `compute_<min_cc>` (default `compute_61`), which NVIDIA drivers forward-JIT onto all `>= min_cc` GPUs.
- **Exported Rust Compile-Time Constant (`crates/compute-plane/src/lib.rs`)**:
  ```rust
  /// Minimum NVIDIA SM compute capability (e.g., `Some(61)` for `sm_61`) compiled into
  /// static CUDA kernels when the `cuda` feature is enabled; `None` on non-CUDA builds.
  pub const HARMONY_CUDA_MIN_CC: Option<u32> = ...;
  ```

#### B. DPLPMTUD Upper-Bound Contract (Phase 0 + Track B)
- **Transport Default Constant (`crates/control-plane/src/transport/mod.rs`)**:
  ```rust
  /// Safe cross-platform DPLPMTUD upper bound (1500 Ethernet/Wi-Fi MTU minus IPv4/IPv6,
  /// UDP, and VXLAN/PPPoE overhead), preventing 5100-byte initial probes from triggering
  /// Windows Winsock 10040 (`WSAEMSGSIZE`) or blackholing on non-jumbo paths.
  pub const DEFAULT_MTU_DISCOVERY_UPPER_BOUND: u16 = 1452;
  pub const MIN_QUIC_MTU_UPPER_BOUND: u16 = 1200;
  ```
  - **Design Tradeoff Decision:** Changing `TransportConfig::default().mtu_discovery_upper_bound` from `9000` to `1452` (rather than `cfg!(windows)` branching inside `node-daemon`) keeps `control-plane` and `harmony-node` safe out-of-the-box on Windows Wi-Fi, consumer Linux Wi-Fi/Ethernet (`MTU 1500`), and Kubernetes CNI VXLAN overlays (`MTU 1450`) with identical deterministic behavior across OSes. Operators with verified end-to-end Jumbo frames (`deploy/scripts/tune-host-network.sh --mtu 9000`) opt in explicitly via `--mtu-upper-bound 9000` (`HARMONY_MTU_UPPER_BOUND=9000`). `transport/tests.rs:390` is intentionally updated to assert `DEFAULT_MTU_DISCOVERY_UPPER_BOUND` (`1452`), paired with explicit `0` / `< 1200` / `1452` / `9000` unit tests.
- **Validation Semantics (`validate_mtu_upper_bound(bound: u16) -> Result<u16, String>`)**:
  - `bound == 0`: **Valid** — disables DPLPMTUD (`transport.mtu_discovery_config(None)` and omits `endpoint_cfg.max_udp_payload_size`), pinning QUIC packets to the RFC 9000 `1200`-byte minimum.
  - `1..=1199`: **Rejected** at CLI/config parse time AND `QuicTransport::bind` (`TransportError::Bind`) with actionable error: `"--mtu-upper-bound must be 0 (disable DPLPMTUD) or >= 1200 (RFC 9000 QUIC minimum), got <N>"`.
  - `1200..=65527`: **Valid** — enables DPLPMTUD up to `bound` and configures `endpoint_cfg.max_udp_payload_size(bound)`.
- **CLI Flag & Env Var (`crates/node-daemon/src/cli/`)**:
  - `--mtu-upper-bound <BYTES>` / `HARMONY_MTU_UPPER_BOUND` (`u16`, default `1452`, persisted as `Option<u16>` in `SavedSwarmConfig`).

#### C. Cross-Process `hf_fetch` Lock & Staging Contract (Track C)
- **Per-Artifact OS Lockfile Path**: `<cache_dir>/.harmony-lock.<sanitized_rel_path>.lock` (never deleted while held; safe to persist as a 0-byte inode in `<cache_dir>` so concurrent openers never race on `unlink` vs `open`!).
- **Scoped Staging `.part` Path**: `<target>.<pid>.<monotonic_nonce>.part` (e.g., `model.safetensors.18432.1.part`), wrapped in an RAII `PartFileGuard` that removes the `.part` file on `Drop` unless `.commit_rename(&target)` succeeds.
- **Cross-Process Acquisition Flow**:
  1. Fast-path unlocked check: if `<target>` exists and passes `verify_cached_artifact`, return immediately without locking.
  2. Acquire exclusive blocking OS file lock (`spawn_blocking` -> `flock(LOCK_EX)` on Unix / `LockFileEx(LOCKFILE_EXCLUSIVE_LOCK)` on Windows) on `<cache_dir>/.harmony-lock.<artifact>.lock`.
  3. **Post-lock re-check**: reload manifest / `.harmony-sha256.lock`; if the winning peer finished downloading `<target>` while we waited, verify `<target>` and return `Ok(CacheOutcome::ReusedAfterWait)` with **zero** duplicate HTTP transfers!
  4. Sweep stale orphaned `<artifact>.*.part` files older than a configurable grace threshold **only while holding the exclusive artifact lock** (guarantees no live peer owns them).
  5. Stream into `<target>.<pid>.<nonce>.part`, `flush()` + `sync_all()`, verify SHA-256, atomically rename to `<target>`, update `.harmony-sha256.lock` under its own `.harmony-lock.sha256-manifest.lock` OS lock + PID-scoped `.part`, then release the artifact lock.

#### D. Structured Gateway Allowlist / Admission Rejection Log Contract (Track D)
- **Structured `tracing::warn!` Event Fields** (consistent across TLS handshake, RPC `PeerRegister`/`ClaimLayers`, and LAN beacons):
  - `peer_id`: `&str` (`64`-hex SHA-256 cert fingerprint when extractable, or `"unverified"` / `"missing_client_cert"`)
  - `remote_addr`: `Option<SocketAddr>` (populated from `incoming.remote_address()` on QUIC accept, beacon sender `SocketAddr` on LAN UDP, or peer registry/transport address on RPC)
  - `stage`: `"tls_handshake" | "rpc_allowlist" | "rpc_admission" | "lan_beacon"`
  - `reason`: `"peer_not_in_allowlist" | "peer_revoked" | "invalid_cert_der" | "missing_client_cert" | "admission_proof_invalid"`
  - `suppressed_count`: `u64` (number of identical `(key, stage, reason)` rejections suppressed since the previous emitted `WARN` in the window)
- **Rate-Limiter Contract (`RejectionLogLimiter`)**:
  - Pure, `Mutex`-protected bounded map (max `1024` keys, LRU/oldest-eviction so spoofed IPs cannot grow memory unboundedly), default window `Duration::from_secs(30)`.
  - First rejection for `(peer_or_ip_key, stage, reason)` logs immediately (`suppressed_count = 0`); repeats within `30s` increment counter silently; first repeat after window expiry logs `WARN` with `suppressed_count = N` and resets window.
  - Note on TLS handshake correlation: `AllowlistClientVerifier` records the rejected `peer_id` into a tiny bounded recent-rejection slot shared with `QuicTransport` (or `PeerCertRejectionSlot`), allowing `QuicTransport::run_accept_loop` (which owns `remote = incoming.remote_address()`) to emit the single enriched `WARN` containing **both** `peer_id` and `remote_addr`!

#### E. Multi-GPU Supervisor CLI & Runtime Contract (PR 2 — Track E)
- **New CLI Flags (`harmony contribute` / `CommonArgs` in PR 2)**:
  - `--gpu-index <INDICES>`: optional comma-separated PCI-ordered CUDA GPU indices (e.g., `--gpu-index 1` for single-GPU child worker or manual selection; `--gpu-index 0,1` for subset). Env: `HARMONY_GPU_INDEX`.
  - `--no-multi-gpu`: boolean flag disabling automatic multi-GPU supervisor fan-out when `>= 2` eligible GPUs are detected (falls back to single-process behavior on fastest eligible GPU). Env: `HARMONY_NO_MULTI_GPU`.
  - `--vram-headroom-mb <MB>`: configurable WDDM / display / CUDA context headroom subtracted per GPU before layer partitioning (default: `768` MB on Windows WDDM, `512` MB on Linux). Env: `HARMONY_VRAM_HEADROOM_MB`.
- **Internal Child-Worker Guard Flag**:
  - `--supervisor-child` (hidden clap flag `#[arg(long, hide = true)]`) prevents infinite recursion when the parent `harmony contribute` supervisor spawns per-GPU child processes.

### 3.2 Disjoint File Ownership Matrix (Zero-Conflict Parallel Worktrees)

| Phase / Track | Exclusive File Whitelist (Create / Modify) | Forbidden Files (Owned Elsewhere) |
| :--- | :--- | :--- |
| **Phase 0 (PR 1 Seam Stub)** | • `Cargo.toml` (workspace `[patch.crates-io]` + platform `[workspace.dependencies]` entries)<br>• `Dockerfile` (`COPY vendor ./vendor`)<br>• `vendor/candle-kernels/Cargo.toml` + unmodified upstream `candle-kernels 0.11.1` baseline files (vendored verbatim before Track A patches)<br>• `crates/node-daemon/src/cli/mod.rs`<br>• `crates/node-daemon/src/cli/config.rs`<br>• `crates/node-daemon/src/cli/swarm_config.rs` | All `compute-plane`, `control-plane` logic, `hf_fetch*`, and `orchestrator/*` |
| **Track A (PR 1 — CUDA & Multi-Arch)** | • `vendor/candle-kernels/build.rs`<br>• `vendor/candle-kernels/src/compatibility.cuh`<br>• `vendor/candle-kernels/src/moe/moe_wmma.cu`<br>• `vendor/candle-kernels/src/moe/moe_wmma_gguf.cu`<br>• `vendor/candle-kernels/src/lib.rs`<br>• `crates/compute-plane/build.rs` *(new)*<br>• `crates/compute-plane/src/cuda_arch.rs` *(new)*<br>• `crates/compute-plane/src/cuda_arch_tests.rs` *(new)*<br>• `crates/compute-plane/src/lib.rs` | `crates/control-plane/**`, `crates/node-daemon/**`, root `Cargo.toml` |
| **Track B (PR 1 — Safe MTU & Validation)** | • `crates/control-plane/src/transport/mod.rs` *(MTU constants, `Default`, & `validate_mtu_upper_bound` only — Note: coordinate with Track D via `rejection_log.rs` hook or merge B before D if touching `run_accept_loop`; see note below)*<br>• `crates/control-plane/src/transport/tls.rs` *(lines 340–355 `build_quinn_transport_config` only — see note below)*<br>• `crates/control-plane/src/transport/tests.rs`<br>• `crates/node-daemon/src/orchestrator/mod.rs`<br>• `crates/node-daemon/src/cli/config_tests.rs`<br>• `crates/node-daemon/src/cli/swarm_config_tests.rs` | `vendor/**`, `crates/compute-plane/**`, `hf_fetch*`, `network/*` |
| **Track C (PR 1 — Cross-Process `hf_fetch` Lock)** | • `crates/node-daemon/Cargo.toml` *(only if wiring workspace-declared `libc`/`windows-sys` target-specific deps — moved to Phase 0 `0.1` so Track C needs zero `Cargo.toml` edits!)*<br>• `crates/node-daemon/src/shard_lock.rs` *(new)*<br>• `crates/node-daemon/src/shard_lock_tests.rs` *(new)*<br>• `crates/node-daemon/src/hf_fetch.rs`<br>• `crates/node-daemon/src/hf_fetch_io.rs`<br>• `crates/node-daemon/src/hf_fetch_tests.rs` | `crates/control-plane/**`, `crates/compute-plane/**`, `cli/**`, `orchestrator/**` |
| **Track D (PR 1 — Gateway Rejection Logging)** | • `crates/control-plane/src/network/rejection_log.rs` *(new)*<br>• `crates/control-plane/src/network/rejection_log_tests.rs` *(new)*<br>• `crates/control-plane/src/network/mod.rs`<br>• `crates/control-plane/src/network/handler.rs`<br>• `crates/control-plane/src/network/lan_dns.rs`<br>• `crates/control-plane/src/network/tests.rs`<br>• `crates/control-plane/src/transport/rejection.rs` *(new)*<br>• `crates/control-plane/src/transport/rejection_tests.rs` *(new)* | `crates/node-daemon/**`, `crates/compute-plane/**`, `vendor/**` |
| **Track E (PR 2 — Multi-GPU Supervisor)** | *(Runs after PR 1 merges)*<br>• `crates/compute-plane/src/candle_backend/mod.rs` + `tests.rs` (`CandleDevicePreference::CudaOrdinal`)<br>• `crates/node-daemon/src/cli/{mod.rs,config.rs,config_tests.rs}`<br>• `crates/node-daemon/src/profiler.rs` + `profiler_tests.rs`<br>• `crates/node-daemon/src/supervisor/{mod.rs,gpu_discovery.rs,partitioner.rs,port_alloc.rs,process.rs,tests.rs}` *(new directory module)*<br>• `crates/node-daemon/src/lib.rs`<br>• `crates/node-daemon/src/orchestrator/{runner.rs,builders.rs}` | `vendor/**`, `crates/protocol/**` |
| **Track F (PR 3 — Design Contract Only)** | Architectural blueprint & acceptance criteria in Section 5 (Track F) — **zero source edits during PR 1 & PR 2**. | All production code during PR 1 & PR 2 |

> **Disjoint Seam Note Between Track B and Track D in `crates/control-plane/src/transport/`:**  
> To guarantee **zero** merge conflicts between Track B and Track D inside `transport/mod.rs` and `transport/tls.rs`, **Phase 0 (`0.2`)** adds the 1-line module declaration `pub mod rejection;` in `crates/control-plane/src/transport/mod.rs` plus a no-op hook `rejection::record_tls_rejection(...)` / `rejection::log_handshake_failure(...)` stub in `transport/rejection.rs` wired at `transport/tls.rs:277,305` and `transport/mod.rs:709`. Track B then owns `transport/{mod.rs,tls.rs,tests.rs}` exclusively, while Track D owns `transport/{rejection.rs,rejection_tests.rs}` and `network/{mod.rs,handler.rs,lan_dns.rs,rejection_log.rs,rejection_log_tests.rs,tests.rs}` exclusively!

---

## 4. Dependency & Merge Graph

```text
                       ┌──────────────────────────────────────────┐
                       │  Base: wireQuantMode @ 8cafd7b           │
                       └────────────────────┬─────────────────────┘
                                            │
                       ┌────────────────────▼─────────────────────┐
                       │  PR 1 / Phase 0: Shared Seams (0.1, 0.2) │
                       │  • Vendor baseline candle-kernels 0.11.1 │
                       │  • Cargo.toml [patch.crates-io] + OS lock│
                       │  • CLI --mtu-upper-bound + rejection stub│
                       └───┬───────────┬───────────┬───────────┬──┘
                           │           │           │           │
         ┌─────────────────▼─┐ ┌───────▼─────────┐ │ ┌─────────▼─────────┐
         │ Track A (Worktree)│ │ Track B (WkTree)│ │ │ Track D (Worktree)│
         │ A.1 Arch parser   │ │ B.1 MTU bounds  │ │ │ D.1 Rate limiter  │
         │ A.2 Pascal+WMMA   │ │ B.2 Default 1452│ │ │ D.2 TLS+Accept log│
         │ A.3 Multi-gencode │ │ B.3 CLI->Orch   │ │ │ D.3 RPC+LAN log   │
         │ A.4 compute-plane │ │ B.4 Suite tests │ │ └─────────┬─────────┘
         └─────────┬─────────┘ └───────┬─────────┘ │           │
                   │                   │   ┌───────▼─────────┐ │
                   │                   │   │ Track C (WkTree)│ │
                   │                   │   │ C.1 OS FileLock │ │
                   │                   │   │ C.2 PartGuard   │ │
                   │                   │   │ C.3 hf_fetch_io │ │
                   │                   │   └───────┬─────────┘ │
                   └───────────┬───────┴───────────┴───────────┘
                               │
          ┌────────────────────▼─────────────────────────┐
          │ PR 1 Integration Branch (Linux CI Gate)      │
          │ cargo fmt + clippy + cargo test --workspace  │
          └────────────────────┬─────────────────────────┘
                               │
          ┌────────────────────▼─────────────────────────┐
          │ PR 1 Hardware Verification Gates (Rig 6.1–6.5)│
          │ • MSVC + CUDA 12.6 dual-arch build           │
          │ • Quantized GGUF across sm_61 + sm_75        │
          │ • 2-proc concurrent hf_fetch (0 os error 2)  │
          │ • Wi-Fi MTU 1500 join (0 Winsock 10040)      │
          │ • Gateway allowlist WARN + rate-limit check  │
          └────────────────────┬─────────────────────────┘
                               │
                        [ MERGE PR 1 ]
                               │
          ┌────────────────────▼─────────────────────────┐
          │ PR 2: Track E — Multi-GPU Worker Supervisor  │
          │ E.1 CudaOrdinal + PCI-ordered GPU discovery  │
          │ E.2 HARMONY_CUDA_MIN_CC filter + WARN skip   │
          │ E.3 Pure VRAM-weighted layer partitioner     │
          │ E.4 Ephemeral UDP port allocator (7777->0)   │
          │ E.5 Child process supervisor + Ctrl+C/backoff│
          │ E.6 Rig Gate 6.6: 1-cmd dual-GPU contribute  │
          └────────────────────┬─────────────────────────┘
                               │
                        [ MERGE PR 2 ]
                               │
          ┌────────────────────▼─────────────────────────┐
          │ PR 3: Track F — Single Host Identity & Polish│
          │ F.1 Host identity delegation / sub-workers   │
          │ F.2 Release matrix, DLLs, firewall, LNK4098  │
          │ F.3 CUDA dummy-forward startup warmup        │
          │ F.4 CUDA-native TurboQuant KV parity         │
          └──────────────────────────────────────────────┘
```

---

## 5. Track-by-Track Executable Tasks (TDD-First)

Status Legend: `[ ]` Not started · `[~]` In progress · `[x]` Complete · `[!]` Blocked / `PENDING_HARDWARE_VERIFICATION`

---

### Phase 0 — Shared Workspace Seams & Unmodified Vendor Baseline (Merges Into PR 1 Branch Before Fan-Out)

#### Task `0.1` — Vendor Unmodified `candle-kernels 0.11.1` & Declare OS File-Lock Dependencies
- **Status:** `[x]`
- **Allowed Files:**
  - `Cargo.toml`
  - `Cargo.lock`
  - `Dockerfile`
  - `crates/node-daemon/Cargo.toml`
  - `vendor/candle-kernels/**` *(unmodified `candle-kernels 0.11.1` crate tarball extracted verbatim)*
- **Design & Modularity Notes:**
  - Extract the exact published `candle-kernels 0.11.1` (`sha256 = 8dc057aec95c3b1a0e595227cd039c1436da596f79ccc9e025ba17d070315851`) into `vendor/candle-kernels/` **unmodified** in Phase 0 so `git diff` in Track A clearly isolates our surgical CUDA/build patches from upstream vendor code.
  - Add `[patch.crates-io]` to root `Cargo.toml`:
    ```toml
    [patch.crates-io]
    candle-kernels = { path = "vendor/candle-kernels" }
    ```
  - Wire zero-new-external-crate OS lock dependencies in `crates/node-daemon/Cargo.toml` using crates already resolved in `Cargo.lock`:
    - `[target.'cfg(unix)'.dependencies] libc = { workspace = true }`
    - `[target.'cfg(windows)'.dependencies] windows-sys = { workspace = true }` (add `windows-sys = { version = "0.59", features = ["Win32_Foundation", "Win32_Storage_FileSystem", "Win32_System_IO"] }` under `[workspace.dependencies]` in root `Cargo.toml`, matching `windows-sys 0.59.0` already in `Cargo.lock`).
  - Update `Dockerfile` builder stages (after `COPY crates ./crates`) to also `COPY vendor ./vendor` so multi-stage container builds resolve `[patch.crates-io]`.
- **Test First (Red):**
  - Run `cargo test -p node-daemon --test governance_licensing` after placing `vendor/candle-kernels` to verify open-core license checks pass with `vendor/` outside `crates/`.
- **Implementation (Green):**
  - Populate `vendor/candle-kernels`, update `Cargo.toml`, `crates/node-daemon/Cargo.toml`, `Dockerfile`, and refresh `Cargo.lock` (`candle-kernels` source switches from crates.io registry to local path).
- **Verification Command:**
  - `cargo check --workspace --all-targets && cargo test -p node-daemon --test governance_licensing`
- **Rollback / Safety Check:**
  - Confirm `git diff Cargo.lock` changes only `candle-kernels` (removing registry `source`/`checksum`) and `node-daemon`'s target-conditional `libc`/`windows-sys` edges.

#### Task `0.2` — CLI `--mtu-upper-bound` Stub & Disjoint Transport Rejection Hook
- **Status:** `[x]`
- **Allowed Files:**
  - `crates/node-daemon/src/cli/mod.rs`
  - `crates/node-daemon/src/cli/config.rs`
  - `crates/node-daemon/src/cli/swarm_config.rs`
  - `crates/control-plane/src/transport/mod.rs`
  - `crates/control-plane/src/transport/tls.rs`
  - `crates/control-plane/src/transport/rejection.rs` *(new stub)*
- **Design & Modularity Notes:**
  - Add `pub mtu_upper_bound: u16` (default `1452`) to `Config` (`crates/node-daemon/src/cli/mod.rs`), `--mtu-upper-bound <BYTES>` (`env = "HARMONY_MTU_UPPER_BOUND"`) to `CommonArgs`, and `#[serde(default)] pub mtu_upper_bound: Option<u16>` to `SavedSwarmConfig` (`cli/swarm_config.rs`), wired in `Config::from_common` (`cli/config.rs`) with validation rejecting `1..=1199`.
  - Add `pub mod rejection;` to `crates/control-plane/src/transport/mod.rs` with stub functions `record_tls_rejection(...)` and `notify_handshake_failed(...)` called at `transport/tls.rs:277,305` and `transport/mod.rs:709` so Track B and Track D have 100% disjoint file sets.
- **Test First (Red):**
  - Verify `Config::default().mtu_upper_bound == 1452` compiles across all existing CLI tests (`cargo test -p node-daemon --lib cli::`).
- **Implementation (Green):**
  - Minimal CLI field + serde config persistence + `transport/rejection.rs` pass-through stub.
- **Verification Command:**
  - `cargo test -p control-plane --lib transport:: && cargo test -p node-daemon --lib cli::`
- **Rollback / Safety Check:**
  - Ensure `SavedSwarmConfig` uses `#[serde(default, skip_serializing_if = "Option::is_none")]` so existing `config.toml` files deserialize without error.

---

### PR 1 / Track A (P0) — Vendored `candle-kernels 0.11.1` Pascal Fixes & Multi-Arch Build Matrix

#### Task `A.1` — Pure CUDA Arch-Matrix Parser & `compute_plane::HARMONY_CUDA_MIN_CC` Export
- **Status:** `[x]`
- **Allowed Files:**
  - `crates/compute-plane/build.rs` *(new)*
  - `crates/compute-plane/src/cuda_arch.rs` *(new)*
  - `crates/compute-plane/src/cuda_arch_tests.rs` *(new)*
  - `crates/compute-plane/src/lib.rs`
- **Design & Modularity Notes:**
  - Because Cargo scopes `cargo:rustc-env` to the crate whose `build.rs` emits it, `crates/compute-plane/build.rs` and `crates/compute-plane/src/cuda_arch.rs` define the canonical pure-Rust arch-matrix parser (`parse_cuda_arch_list(harmony_archs: Option<&str>, cuda_compute_cap: Option<&str>) -> Result<Vec<u32>, String>`):
    - Default when both unset: `vec![61, 75, 86, 89]`.
    - Accepts `"61,75,86,89"`, `"sm_61, sm_75"`, or `"7.5"` (`75`).
    - Rejects empty tokens, non-numeric garbage, or SM `< 60` (`Kepler/Maxwell` unsupported by Candle).
    - Sorts ascending and deduplicates; `min_cc = archs[0]`, `max_cc = *archs.last()`.
  - When `CARGO_FEATURE_CUDA` is set in `crates/compute-plane/build.rs`, emit `cargo:rerun-if-env-changed=HARMONY_CUDA_ARCHS`, `cargo:rerun-if-env-changed=CUDA_COMPUTE_CAP`, and `cargo:rustc-env=HARMONY_CUDA_MIN_CC={min_cc}`.
  - In `crates/compute-plane/src/cuda_arch.rs` (re-exported in `crates/compute-plane/src/lib.rs`), expose `pub const HARMONY_CUDA_MIN_CC: Option<u32>` (`option_env!("HARMONY_CUDA_MIN_CC")` parsed via `const fn` on `#[cfg(feature = "cuda")]`, `None` when `not(feature = "cuda")`) and `pub fn is_gpu_cc_supported(device_cc: u32, min_cc: Option<u32>) -> bool`.
- **Test First (Red):**
  - Write unit tests in `crates/compute-plane/src/cuda_arch_tests.rs`:
    1. `test_parse_cuda_arch_list_default_matrix` -> `Ok(vec![61, 75, 86, 89])`, `min = 61`, `max = 89`.
    2. `test_parse_cuda_arch_list_custom_and_prefixed` -> `"sm_86, 61, 7.5, sm_61"` -> `Ok(vec![61, 75, 86])`.
    3. `test_parse_cuda_arch_list_fallback_cuda_compute_cap` -> `(None, Some("75"))` -> `Ok(vec![75])`.
    4. `test_parse_cuda_arch_list_rejects_pre_pascal_and_invalid` -> `Some("52,61")` -> `Err(...)`, `Some("abc")` -> `Err(...)`.
    5. `test_is_gpu_cc_supported_matrix` -> `(61, Some(61)) == true`, `(52, Some(61)) == false`, `(61, None) == true`.
- **Implementation (Green):**
  - Implement `cuda_arch.rs`, `build.rs`, and export `HARMONY_CUDA_MIN_CC`, `parse_cuda_arch_list`, and `is_gpu_cc_supported` from `crates/compute-plane/src/lib.rs`.
- **Verification Command:**
  - `cargo test -p compute-plane --lib cuda_arch && cargo clippy -p compute-plane --all-targets -- -D warnings`
- **Rollback / Safety Check:**
  - Default CPU `cargo test -p compute-plane` MUST require zero CUDA headers or `nvcc`.

#### Task `A.2` — Patch `compatibility.cuh`, `moe_wmma.cu`, and `moe_wmma_gguf.cu` for Pascal (`sm_61`) & Turing (`sm_75`)
- **Status:** `[x]`
- **Allowed Files:**
  - `vendor/candle-kernels/src/compatibility.cuh`
  - `vendor/candle-kernels/src/moe/moe_wmma.cu`
  - `vendor/candle-kernels/src/moe/moe_wmma_gguf.cu`
- **Design & Modularity Notes:**
  - **`vendor/candle-kernels/src/compatibility.cuh` (lines 48–56)**:
    - Replace the broken `#if (__CUDA_ARCH__ < 600) NO_OP #else atomicAdd(address, val)` block for `atomicAdd(__half* address, __half val)` with a 32-bit aligned `atomicCAS` loop whenever `#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)` (covering `sm_60`, `sm_61`, `sm_62` where native 16-bit `__half` `atomicAdd` does not exist; `sm_60` only added `double` `atomicAdd`, while `__half` `atomicAdd` arrived in Volta `sm_70`), keeping native `atomicAdd(address, val)` for `__CUDA_ARCH__ >= 700`:
      ```cuda
      #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
      __device__ __forceinline__ __half atomicAdd(__half* address, __half val) {
        unsigned int* address_as_ui =
            reinterpret_cast<unsigned int*>(reinterpret_cast<size_t>(address) & ~static_cast<size_t>(2));
        unsigned int old = *address_as_ui;
        unsigned int assumed;
        do {
          assumed = old;
          unsigned short half_raw = (reinterpret_cast<size_t>(address) & 2)
              ? static_cast<unsigned short>(old >> 16)
              : static_cast<unsigned short>(old & 0xffffu);
          __half sum = __hadd(val, __ushort_as_half(half_raw));
          unsigned short sum_raw = __half_as_ushort(sum);
          old = (reinterpret_cast<size_t>(address) & 2)
              ? ((old & 0xffffu) | (static_cast<unsigned int>(sum_raw) << 16))
              : ((old & 0xffff0000u) | static_cast<unsigned int>(sum_raw));
          old = atomicCAS(address_as_ui, assumed, old);
        } while (assumed != old);
        unsigned short prev_raw = (reinterpret_cast<size_t>(address) & 2)
            ? static_cast<unsigned short>(old >> 16)
            : static_cast<unsigned short>(old & 0xffffu);
        return __ushort_as_half(prev_raw);
      }
      #endif
      ```
      *(Fixes `reduce.cu` PTX/SASS compilation on `sm_61`, and returns the previous `__half` value accurately for both even- and odd-aligned 16-bit addresses.)*
  - **`vendor/candle-kernels/src/moe/moe_wmma.cu` & `vendor/candle-kernels/src/moe/moe_wmma_gguf.cu`**:
    - Guard `#include <mma.h>` and `using namespace nvcuda::wmma;` behind `#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)` (or guard device WMMA usage inside a trait/device-arch block).
    - **Critical Dual-Arch Threshold Guard:** Because multi-arch compilation (`sm_61, sm_75, sm_86, sm_89`) compiles every instantiated kernel template across all 4 `__CUDA_ARCH__` passes (`610`, `750`, `860`, `890`):
      - `half` WMMA device bodies MUST be compiled only under `#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)` and emit `__trap();` on `__CUDA_ARCH__ < 700` (`sm_61`).
      - `nv_bfloat16` WMMA device bodies MUST be compiled only under `#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)` and emit `__trap();` on `__CUDA_ARCH__ < 800` (`sm_61` AND `sm_75`, because Turing `sm_75` only supports `fp16`/`int8` WMMA, NOT `nv_bfloat16` WMMA!).
      - Keep `extern "C" void moe_gemm_wmma(...)` and `extern "C" void moe_gemm_gguf(...)` host signatures unconditionally defined so `candle-kernels/src/ffi.rs` links cleanly without undefined symbols, andnote that on `moe_gemm_gguf`, `m <= 8` decode uses non-WMMA `moe_gemm_gguf_small_m_kernel` (which works natively on `sm_61`!) while dense models (`Qwen2.5`, `Llama-3`) use `mmq_gguf.cu` / `mmvq_gguf.cu` / `quantized.cu` (all non-WMMA DP4A/FP16 kernels!).
- **Test First (Red):**
  - Add a host-executable build-script source-audit unit test (or `cuda_arch_tests.rs` vendor source contract test) asserting:
    1. `vendor/candle-kernels/src/compatibility.cuh` contains `__CUDA_ARCH__ < 700` and `atomicCAS` and does NOT contain `NO_OP` for `__half` `atomicAdd`.
    2. `vendor/candle-kernels/src/moe/moe_wmma.cu` and `moe_wmma_gguf.cu` contain `__CUDA_ARCH__ >= 700`, `__CUDA_ARCH__ >= 800`, and `__trap()`.
- **Implementation (Green):**
  - Apply the surgical guards to `compatibility.cuh`, `moe_wmma.cu`, and `moe_wmma_gguf.cu`.
- **Verification Command:**
  - `cargo test -p compute-plane --lib` (plus Windows CUDA 12.6 `nvcc` compilation in Rig Gate 6.1).
- **Rollback / Safety Check:**
  - Verify zero non-WMMA kernels (`mmq_gguf`, `mmvq_gguf`, `moe_gguf`, `quantized.cu`) are altered or disabled on `sm_61`.

#### Task `A.3` — Multi-Arch `-gencode` & PTX Fallback in `vendor/candle-kernels/build.rs`
- **Status:** `[x]`
- **Allowed Files:**
  - `vendor/candle-kernels/build.rs`
  - `vendor/candle-kernels/src/lib.rs`
- **Design & Modularity Notes:**
  - Update `vendor/candle-kernels/build.rs`:
    - Emit `cargo:rerun-if-env-changed=HARMONY_CUDA_ARCHS` and `cargo:rerun-if-env-changed=CUDA_COMPUTE_CAP`.
    - Resolve the sorted arch list using the same `HARMONY_CUDA_ARCHS` -> `CUDA_COMPUTE_CAP` -> `[61, 75, 86, 89]` precedence (`min_cc`, `max_cc`).
    - For **PTX kernels** (`build_ptx`, 11 files): pass `.compute_cap(min_cc)` so PTX is emitted for `compute_<min_cc>` (e.g., `compute_61`), ensuring forward JIT compatibility across `sm_61`, `sm_75`, `sm_86`, `sm_89`, and newer GPUs.
    - For **static `libmoe.a` kernels** (`build_lib`, 15 files):
      - `cudaforge 0.1.6` emits `-gencode=arch=compute_<base>,code=sm_<base>` from `.compute_cap(min_cc)`.
      - Append `.arg(format!("-gencode=arch=compute_{cc},code=sm_{cc}"))` for each remaining `cc` in `&archs[1..]` (`75`, `86`, `89`) AND append PTX forward-compatibility fallback `.arg(format!("-gencode=arch=compute_{max_cc},code=compute_{max_cc}"))`.
      - Only pass `-DNO_BF16_KERNEL` if `max_cc < 80` (because Task `A.2` guards `nv_bfloat16` device instantiations cleanly for `__CUDA_ARCH__ < 800`, keeping `bf16` active on `sm_86`/`sm_89` even when `min_cc == 61`!).
    - Emit `println!("cargo:rustc-env=HARMONY_CUDA_MIN_CC={min_cc}");` and export `pub const HARMONY_CUDA_MIN_CC: u32` in `vendor/candle-kernels/src/lib.rs`.
- **Test First (Red):**
  - Extract the `gencode_args_for_archs(&[u32]) -> (usize, Vec<String>, bool)` helper inside `crates/compute-plane/src/cuda_arch.rs` (mirrored in `vendor/candle-kernels/build.rs`) and write unit tests in `cuda_arch_tests.rs` verifying:
    - `[61, 75, 86, 89]` -> `base_cc = 61`, extra args `["-gencode=arch=compute_75,code=sm_75", "-gencode=arch=compute_86,code=sm_86", "-gencode=arch=compute_89,code=sm_89", "-gencode=arch=compute_89,code=compute_89"]`, `disable_bf16 = false`.
    - `[61, 75]` -> `base_cc = 61`, extra args `["-gencode=arch=compute_75,code=sm_75", "-gencode=arch=compute_75,code=compute_75"]`, `disable_bf16 = true`.
- **Implementation (Green):**
  - Wire multi-arch `-gencode` generation in `vendor/candle-kernels/build.rs` and `HARMONY_CUDA_MIN_CC` in `vendor/candle-kernels/src/lib.rs`.
- **Verification Command:**
  - `cargo test -p compute-plane --lib && cargo check --workspace` (Linux CPU CI) -> mark Task `A.4` `[!]` `PENDING_HARDWARE_VERIFICATION` until Rig Gates 6.1 & 6.2 pass on the Windows CUDA 12.6 machine.
- **Rollback / Safety Check:**
  - Setting `CUDA_COMPUTE_CAP=75` (with `HARMONY_CUDA_ARCHS` unset) falls back to single-arch `sm_75` + `compute_75` PTX for fast local developer rebuilds.

#### Task `A.4` — Hardware Verification Gate Placeholder (Dual-GPU Build + Quantized GGUF)
- **Status:** `[x]`
- **Allowed Files:** Progress log update in `plan.md` Section 7 only.
- **Verification Command:** Execute Section 6.1 (MSVC + CUDA 12.6 multi-arch build + `cuobjdump --list-elf`) and Section 6.2 (Quantized `Q4_K_M` GGUF distributed inference across `sm_61` GTX 1070 + `sm_75` GTX 1660). PR 1 MUST NOT merge until `A.4` flips to `[x]`.

---

### PR 1 / Track B (P0) — Safe DPLPMTUD Default (`1452`), `--mtu-upper-bound`, and Validation

#### Task `B.1` — Transport MTU Bounds Validation & Safe `1452` Default
- **Status:** `[x]`
- **Allowed Files:**
  - `crates/control-plane/src/transport/mod.rs`
  - `crates/control-plane/src/transport/tls.rs`
  - `crates/control-plane/src/transport/tests.rs`
- **Design & Modularity Notes:**
  - Define `pub const DEFAULT_MTU_DISCOVERY_UPPER_BOUND: u16 = 1452;` and `pub const MIN_QUIC_MTU_UPPER_BOUND: u16 = 1200;` in `crates/control-plane/src/transport/mod.rs` (re-exported from `control_plane::transport` and `control_plane`).
  - Add pure validator `pub fn validate_mtu_discovery_upper_bound(bound: u16) -> std::result::Result<u16, String>`:
    - `0` -> `Ok(0)` (explicitly disables DPLPMTUD).
    - `1..=1199` -> `Err(...)` (rejects invalid sub-RFC-9000 bounds instead of silently ignoring them as `>= 1200` previously did!).
    - `1200..=65527` -> `Ok(bound)` (`65527` is max IPv4 UDP payload `65535 - 8`, also checked by `quinn`).
    - `65528..=u16::MAX` -> `Err(...)`.
  - Update `TransportConfig::default()` (`transport/mod.rs:156`) from `9000` to `DEFAULT_MTU_DISCOVERY_UPPER_BOUND` (`1452`).
  - In `QuicTransport::bind` (`transport/mod.rs:606`) and `build_quinn_transport_config` (`transport/tls.rs:344`):
    - Call `validate_mtu_discovery_upper_bound(cfg.mtu_discovery_upper_bound)` at the top of `QuicTransport::bind`, returning `TransportError::Bind(...)` on invalid `< 1200` (non-zero) bounds.
    - When `cfg.mtu_discovery_upper_bound == 0`, call `transport.mtu_discovery_config(None)` explicitly in `build_quinn_transport_config` (note: `quinn::TransportConfig::default()` enables a default ~1452 MTU discovery config unless `.mtu_discovery_config(None)` is explicitly called! Calling `.mtu_discovery_config(None)` ensures `0` genuinely disables DPLPMTUD probes!).
    - When `cfg.mtu_discovery_upper_bound >= 1200`, configure `mtu.upper_bound(bound)` and `endpoint_cfg.max_udp_payload_size(bound)`.
- **Test First (Red):**
  - In `crates/control-plane/src/transport/tests.rs`:
    1. Update line `390` to `assert_eq!(cfg.mtu_discovery_upper_bound, DEFAULT_MTU_DISCOVERY_UPPER_BOUND);` (`1452`).
    2. `test_validate_mtu_upper_bound_zero_disables` (`0` -> `Ok(0)`, `QuicTransport::bind` succeeds and connects cleanly over loopback).
    3. `test_validate_mtu_upper_bound_rejects_below_1200` (`1`, `576`, `1199` -> `Err`, `QuicTransport::bind` returns `Err(TransportError::Bind(_))`).
    4. `test_validate_mtu_upper_bound_accepts_1452_and_9000` (`1200`, `1452`, `9000` -> `Ok`, `QuicTransport::bind` + ping round-trip succeeds).
    5. `test_validate_mtu_upper_bound_rejects_above_max_udp_payload` (`65528`, `u16::MAX` -> `Err`).
- **Implementation (Green):**
  - Implement constants, `validate_mtu_discovery_upper_bound`, `TransportConfig::default()`, `mtu_discovery_config(None)` on `0`, and `QuicTransport::bind` check.
- **Verification Command:**
  - `cargo test -p control-plane --lib transport::`
- **Rollback / Safety Check:**
  - Verify existing simulated WAN / QUIC mTLS tests in `crates/control-plane/src/transport/tests.rs` and `network/tests.rs` all pass at `1452`.

#### Task `B.2` — Wire `--mtu-upper-bound` Through `cli` Tests & `Orchestrator`
- **Status:** `[x]`
- **Allowed Files:**
  - `crates/node-daemon/src/orchestrator/mod.rs`
  - `crates/node-daemon/src/cli/config_tests.rs`
  - `crates/node-daemon/src/cli/swarm_config_tests.rs`
- **Design & Modularity Notes:**
  - In `crates/node-daemon/src/orchestrator/mod.rs:679–692`, pass `mtu_discovery_upper_bound: config.mtu_upper_bound,` explicitly into `TransportConfig { ... }`.
  - Ensure `cli/config.rs` (from Phase 0 `0.2`) calls `control_plane::transport::validate_mtu_discovery_upper_bound` so CLI validation and transport validation share a single source of truth.
- **Test First (Red):**
  - Add unit tests in `crates/node-daemon/src/cli/config_tests.rs` and `swarm_config_tests.rs`:
    1. `test_cli_mtu_upper_bound_defaults_to_1452`
    2. `test_cli_mtu_upper_bound_zero_disables_dplpmtud`
    3. `test_cli_mtu_upper_bound_rejects_sub_1200` (`--mtu-upper-bound 1199` fails with clear message mentioning `0` and `1200`)
    4. `test_cli_mtu_upper_bound_accepts_9000_jumbo`
    5. `test_saved_swarm_config_roundtrips_mtu_upper_bound` (and CLI flag overrides saved `config.toml` value).
- **Implementation (Green):**
  - Wire `mtu_discovery_upper_bound: config.mtu_upper_bound` in `orchestrator/mod.rs` and verify CLI/config tests pass.
- **Verification Command:**
  - `cargo test -p node-daemon --lib cli:: && cargo test -p node-daemon --lib orchestrator::`
- **Rollback / Safety Check:**
  - Confirm `deploy/scripts/tune-host-network.sh` users can pass `--mtu-upper-bound 9000` or `HARMONY_MTU_UPPER_BOUND=9000` to restore Jumbo-frame probing on 10GbE Linux clusters.

---

### PR 1 / Track C (P0) — Cross-Process `hf_fetch` Locking & Atomic Scoped `.part` Downloads

#### Task `C.1` — Cross-Platform OS Exclusive `FileLock` & Scoped `PartFileGuard` (`shard_lock.rs`)
- **Status:** `[x]`
- **Allowed Files:**
  - `crates/node-daemon/src/shard_lock.rs` *(new)*
  - `crates/node-daemon/src/shard_lock_tests.rs` *(new)*
  - `crates/node-daemon/src/hf_fetch.rs` *(only `#[path = "shard_lock.rs"] pub(crate) mod shard_lock;` or module hook)*
- **Design & Modularity Notes:**
  - Build a focused, dependency-light `shard_lock` module with two composable primitives:
    1. **`ExclusiveFileLock`**:
       - Opens/creates `<lock_dir>/.harmony-lock.<sanitized_name>.lock` with `OpenOptions::new().read(true).write(true).create(true).truncate(false)` (rejecting symlinks via `symlink_metadata` when `!allow_symlinks`).
       - Acquires an OS-level descriptor lock:
         - `#[cfg(unix)]`: `libc::flock(file.as_raw_fd(), libc::LOCK_EX)` (blocking inside `spawn_blocking`) and `try_lock_exclusive` using `LOCK_EX | LOCK_NB` (`EWOULDBLOCK` -> `WouldBlock`).
         - `#[cfg(windows)]`: `windows_sys::Win32::Storage::FileSystem::LockFileEx(handle, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &mut overlapped)` (blocking inside `spawn_blocking`) and `LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY` for `try_lock_exclusive`.
       - Releases automatically in `Drop` (`flock(LOCK_UN)` / `UnlockFileEx` + file handle close), and **does not unlink** the 0-byte `.lock` file on drop (unlinking a lockfile while another process has opened the old inode before `flock` causes classic two-inode split-brain!).
    2. **`PartFileGuard`**:
       - Generates a unique sibling staging path `<target>.<pid>.<atomic_counter>.part` (e.g. `model.safetensors.4192.1.part`).
       - Implements `Drop`: if `!self.committed`, best-effort `std::fs::remove_file(&self.part_path)` cleans up partial downloads on HTTP error, SHA-256 mismatch, panic, or task cancellation!
       - `pub fn sweep_orphaned_parts(dir: &Path, artifact_name: &str, max_age: Duration) -> usize`: called **only while holding `ExclusiveFileLock` for `artifact_name`**; deletes stale `<artifact_name>.*.part` and legacy `<artifact_name>.part` files left behind by a previously `SIGKILL`'d process (since we hold the exclusive lock for `artifact_name`, zero live cooperative processes are writing `<artifact_name>*.part` right now!).
- **Test First (Red):**
  - Write unit tests in `crates/node-daemon/src/shard_lock_tests.rs`:
    1. `test_try_lock_exclusive_blocks_second_handle` (acquiring second non-blocking lock on same path returns `WouldBlock`; dropping first guard immediately allows second to acquire).
    2. `test_blocking_lock_serializes_concurrent_threads` (8 OS threads increment a shared file counter without races).
    3. `test_part_file_guard_cleans_up_on_drop_and_error` (uncommitted guard deletes `<target>.<pid>.<n>.part` on drop).
    4. `test_part_file_guard_commit_renames_atomically_and_leaves_no_part` (committed guard atomically replaces `target` and leaves zero `.part` files).
    5. `test_sweep_orphaned_parts_removes_legacy_and_stale_scoped_parts_only_for_target_artifact` (removes `model.safetensors.part` and `model.safetensors.9999.0.part`, but NEVER touches `tokenizer.json.1234.0.part`!).
- **Implementation (Green):**
  - Implement `ExclusiveFileLock`, `acquire_artifact_lock_async`, `PartFileGuard`, and `sweep_orphaned_parts` in `crates/node-daemon/src/shard_lock.rs`.
- **Verification Command:**
  - `cargo test -p node-daemon --lib hf_fetch::shard_lock`
- **Rollback / Safety Check:**
  - Verify `#[cfg(windows)]` `LockFileEx` signature against `windows-sys 0.59` docs/headers and `cargo clippy --all-targets`.

#### Task `C.2` — Integrate Post-Lock Re-Check & Manifest Locking Into `hf_fetch_io.rs`
- **Status:** `[x]`
- **Allowed Files:**
  - `crates/node-daemon/src/hf_fetch.rs`
  - `crates/node-daemon/src/hf_fetch_io.rs`
  - `crates/node-daemon/src/hf_fetch_tests.rs`
- **Design & Modularity Notes:**
  - Update `download_if_missing_with_options` (`hf_fetch_io.rs:334`), `ensure_shard_downloaded` (`hf_fetch_io.rs:189`), and `record_verified_lock_entry` (`hf_fetch_io.rs:86`):
    1. Ensure `cache_dir` exists (`tokio::fs::create_dir_all(cache_dir).await`), then acquire `acquire_artifact_lock_async(cache_dir, rel_path, security.allow_symlinks).await?` around the check-and-download critical section for `rel_path` (covering both P2P fetch and HTTP fetch!).
    2. **Post-Lock Existence + Digest Re-Check**: Immediately after acquiring the artifact lock, re-load `load_manifest_async(cache_dir, security)` (so any digest newly appended to `.harmony-sha256.lock` by the winning worker is visible!) and re-check `tokio::fs::symlink_metadata(&target)`:
       - If `target` now exists and passes `verify_cached_artifact`, log `info!(artifact = %rel_path, "reusing Hugging Face artifact downloaded by co-located worker")` and return `Ok(true)` with **zero** HTTP requests!
       - If `target` exists after waiting on the lock but **fails** `verify_cached_artifact` (e.g., corrupted manual file when checksums are not pinned), return the verification error cleanly (or re-download only when safe).
    3. While holding the artifact lock, call `sweep_orphaned_parts(cache_dir, rel_path, Duration::ZERO)` before starting a new transfer so crashed `<rel_path>*.part` remnants never accumulate multi-GB disk bloat.
    4. Replace fixed `format!("{}.part", target.display())` in `stream_verified_to_part` (`hf_fetch_io.rs:454`) and `record_verified_lock_entry` (`hf_fetch_io.rs:117`) with `PartFileGuard` (`<target>.<pid>.<nonce>.part`), and protect `record_verified_lock_entry` read-modify-write of `.harmony-sha256.lock` with its own `acquire_artifact_lock_async(cache_dir, VERIFIED_LOCK_FILENAME, security.allow_symlinks)` so concurrent completions of *different* shards (`shard-00001` and `shard-00002`) never clobber each other's entries in `.harmony-sha256.lock`!
- **Test First (Red):**
  - Add deterministic async + multi-process tests in `crates/node-daemon/src/hf_fetch_tests.rs`:
    1. `test_concurrent_tasks_sharing_cache_dir_download_shard_only_once`: Spin up local mock HTTP server counting `GET /.../model.safetensors` hits with a 150ms streaming delay; launch 4 concurrent `fetch_slice_artifacts_with_base` callers against the same `cache_dir`; assert all 4 succeed, `GET` counter for `model.safetensors` equals **`1`**, `.harmony-sha256.lock` is valid, and zero `.part` files remain.
    2. `test_two_subprocesses_concurrent_hf_fetch_zero_rename_collision`: Spawn **2 real child OS processes** (re-invoking the test binary filtered to a child helper env var) sharing the same `tempdir` cache and hitting the mock HTTP server simultaneously; assert both exit `0`, HTTP shard hit count == `1`, zero `os error 2`, and zero `.part` leftovers.
    3. `test_concurrent_distinct_shards_preserve_all_verified_lock_entries`: Download `model-00001-of-00002.safetensors` and `model-00002-of-00002.safetensors` concurrently; assert `.harmony-sha256.lock` contains **both** digests (no lost update).
    4. `test_aborted_download_cleans_up_scoped_part_file`: Simulate mid-stream HTTP disconnect / SHA-256 mismatch; assert zero `*.part` files remain in `cache_dir`.
- **Implementation (Green):**
  - Wire `ExclusiveFileLock` and `PartFileGuard` into `hf_fetch_io.rs`.
- **Verification Command:**
  - `cargo test -p node-daemon --lib hf_fetch`
- **Rollback / Safety Check:**
  - Verify all 25+ existing `hf_fetch_tests.rs` tests (Xet `x-linked-etag`, `--air-gapped`, `--require-model-checksums`, SSRF redirect blocking, symlink rejection) remain 100% green.

---

### PR 1 / Track D (P1, Pulled Into PR 1) — Structured Rate-Limited Gateway Rejection `WARN` Logging

#### Task `D.1` — Pure Bounded `RejectionLogLimiter` (`network/rejection_log.rs`)
- **Status:** `[x]`
- **Allowed Files:**
  - `crates/control-plane/src/network/rejection_log.rs` *(new)*
  - `crates/control-plane/src/network/rejection_log_tests.rs` *(new)*
  - `crates/control-plane/src/network/mod.rs`
- **Design & Modularity Notes:**
  - Create `RejectionLogLimiter` in `crates/control-plane/src/network/rejection_log.rs` (and re-export for `transport::rejection`):
    - Key: `(String /* peer_id or remote IP */, RejectionStage, RejectionReason)`.
    - Configurable cooldown window (default `Duration::from_secs(30)`) and max tracked keys (default `1024`, evicting oldest `last_emitted` entry when full so hostile UDP/QUIC scanners cannot exhaust gateway RAM).
    - Pure clock-injectable method `pub fn check_at(&self, key: &str, stage: RejectionStage, reason: RejectionReason, now: Instant) -> Option<u64>`:
      - Returns `Some(0)` on first sight -> caller emits `tracing::warn!`.
      - Returns `None` during cooldown while incrementing `suppressed`.
      - Returns `Some(suppressed)` on first event at `now >= window_start + cooldown`, resetting `window_start = now` and `suppressed = 0`.
    - Helper `pub fn emit_rejection_warn(&self, peer_id: Option<&str>, remote_addr: Option<SocketAddr>, stage: RejectionStage, reason: RejectionReason)` unifying the exact structured `tracing::warn!` fields across all layers.
- **Test First (Red):**
  - Write unit tests in `crates/control-plane/src/network/rejection_log_tests.rs`:
    1. `test_limiter_emits_first_event_and_suppresses_within_window`
    2. `test_limiter_reports_suppressed_count_after_window_expires`
    3. `test_limiter_isolates_distinct_peers_and_reasons`
    4. `test_limiter_evicts_oldest_entry_at_capacity_bound` (`1025` distinct spoofed IPs keep map len `<= 1024`).
- **Implementation (Green):**
  - Implement `RejectionLogLimiter`, `RejectionStage`, and `RejectionReason`.
- **Verification Command:**
  - `cargo test -p control-plane --lib network::rejection_log`
- **Rollback / Safety Check:**
  - Confirm `std::sync::Mutex` is never held across `.await` and `PoisonError::into_inner` recovery is used (zero `.unwrap()`).

#### Task `D.2` — TLS Handshake Allowlist Rejection Correlation & `WARN` Emission
- **Status:** `[x]`
- **Allowed Files:**
  - `crates/control-plane/src/transport/rejection.rs`
  - `crates/control-plane/src/transport/rejection_tests.rs` *(new)*
- **Design & Modularity Notes:**
  - Implement the `transport/rejection.rs` hooks wired in Phase 0 (`0.2`):
    - When `AllowlistClientVerifier` or `AllowlistServerVerifier` rejects an incoming/outgoing peer certificate (`!allowed.contains(&id)` or invalid cert DER), `record_tls_rejection` records `(Instant, peer_id, RejectionReason)` in a small bounded ring buffer (e.g., `32` entries) AND schedules/emits via `RejectionLogLimiter`:
      - On `QuicTransport::run_accept_loop` (`notify_handshake_failed(remote_addr, &err)`), match the handshake failure with the recorded TLS rejection (or emit with `remote_addr` + `peer_id` directly!) so the operator sees **one single clear `WARN` line**:
        ```text
        WARN control_plane::transport::rejection: rejected unauthorized peer connection
             peer_id="9b9b336fc2f7..." remote_addr=192.168.0.179:7777
             stage="tls_handshake" reason="peer_not_in_allowlist" suppressed_count=0
        ```
      - Note: Operators can copy-paste `sha256:<peer_id>` straight from the `WARN` log into `allowed-peers.txt` (which reloads dynamically every `2s`!) to admit a legitimate new GPU node without restarting the gateway!
- **Test First (Red):**
  - Write unit/integration tests in `crates/control-plane/src/transport/rejection_tests.rs` using `tracing_subscriber::fmt::MakeWriter` capture buffer:
    1. `test_non_allowlisted_client_handshake_emits_warn_with_peer_id_and_remote_addr`
    2. `test_repeated_non_allowlisted_handshakes_are_rate_limited` (5 rapid dial attempts from the same rejected peer emit exactly `1` `WARN` line within the 30s window).
- **Implementation (Green):**
  - Complete `crates/control-plane/src/transport/rejection.rs`.
- **Verification Command:**
  - `cargo test -p control-plane --lib transport::rejection`
- **Rollback / Safety Check:**
  - Confirm normal non-allowlist network glitches (e.g. abrupt EOF before client cert) stay rate-limited or `debug!` without false-positive `"peer_not_in_allowlist"` claims.

#### Task `D.3` — Control-Plane RPC & LAN Beacon Admission Rejection `WARN` Logging
- **Status:** `[x]`
- **Allowed Files:**
  - `crates/control-plane/src/network/handler.rs`
  - `crates/control-plane/src/network/lan_dns.rs`
  - `crates/control-plane/src/network/tests.rs`
- **Design & Modularity Notes:**
  - Hold an `Arc<RejectionLogLimiter>` on `ControlPlaneNetwork`.
  - In `NetHandler::handle` (`network/handler.rs:64–111`):
    - When `!self.is_peer_allowed(caller_peer_id)` rejects `PeerRegister` or `ClaimLayers` (e.g., peer was dynamically removed from `allowed-peers.txt` or added to `revoked-peers.txt` after TLS connect), call `self.rejection_limiter.emit_rejection_warn(Some(caller_peer_id), caller_addr, RejectionStage::RpcAllowlist, reason)`.
    - When `verify_peer_admission` rejects an invalid `--cluster-secret` / invite proof, call `self.rejection_limiter.emit_rejection_warn(Some(caller_peer_id), caller_addr, RejectionStage::RpcAdmission, RejectionReason::AdmissionProofInvalid)`.
  - In `run_lan_listener` (`network/lan_dns.rs:117–131`):
    - When a LAN discovery UDP beacon fails allowlist or `verify_lan_admission`, emit through the same `RejectionLogLimiter` (`stage = "lan_beacon"`, `peer_id = beacon.peer_id`, `remote_addr = Some(src_addr)`), preventing 2-second LAN broadcast beacons from flooding logs (1 `WARN` per 30s with `suppressed_count`).
- **Test First (Red):**
  - Add tests in `crates/control-plane/src/network/tests.rs` capturing `WARN` logs:
    1. `test_wrong_cluster_secret_registration_emits_rate_limited_warn`
    2. `test_revoked_peer_rpc_emits_warn_with_peer_id`
    3. `test_disallowed_lan_beacon_emits_single_warn_not_flood`.
- **Implementation (Green):**
  - Wire `RejectionLogLimiter` into `ControlPlaneNetwork`, `handler.rs`, and `lan_dns.rs`.
- **Verification Command:**
  - `cargo test -p control-plane --lib network::`
- **Rollback / Safety Check:**
  - Verify all existing admission, dynamic allowlist reload, and revocation tests in `crates/control-plane/src/network/tests.rs` stay green.

---

### PR 2 / Track E (P1, Ships After PR 1 Merges) — Native Multi-GPU Worker Supervision in `harmony contribute`

#### Task `E.1` — PCI-Ordered GPU Discovery Adapter & `CandleDevicePreference::CudaOrdinal`
- **Status:** `[x]`
- **Allowed Files:**
  - `crates/compute-plane/src/candle_backend/mod.rs`
  - `crates/compute-plane/src/candle_backend/tests.rs`
  - `crates/node-daemon/src/profiler.rs`
  - `crates/node-daemon/src/profiler_tests.rs`
  - `crates/node-daemon/src/supervisor/mod.rs` *(new)*
  - `crates/node-daemon/src/supervisor/gpu_discovery.rs` *(new)*
  - `crates/node-daemon/src/supervisor/tests.rs` *(new)*
  - `crates/node-daemon/src/lib.rs`
- **Design & Modularity Notes:**
  - **Fix `Observation #5` (Discovery vs. Selection Mismatch):**
    1. Extend `CandleDevicePreference` (`crates/compute-plane/src/candle_backend/mod.rs:117`) with:
       ```rust
       CudaOrdinal { ordinal: usize, max_vram_mb: u32 },
       ```
       calling `Device::new_cuda(ordinal)` instead of hardcoded `0` when an in-process ordinal is requested, while preserving `Auto { max_vram_mb }` (`Device::new_cuda(0)`) for 100% backward compatibility.
    2. Upgrade `nvidia-smi` probing in `profiler.rs` / `supervisor/gpu_discovery.rs` to query:
       `nvidia-smi --query-gpu=index,pci.bus_id,uuid,name,memory.total,memory.free,compute_cap --format=csv,noheader,nounits` (keeping a fallback parser for 3-column legacy `parse_nvidia_smi` output!).
    3. Sort discovered NVIDIA GPUs deterministically by normalized **PCI Bus ID** ascending (matching `CUDA_DEVICE_ORDER=PCI_BUS_ID` ordinals `0..N`!) rather than `FASTEST_FIRST` heuristic ordering.
    4. Implement a pure `filter_visible_gpus(gpus: &[DiscoveredGpu], cuda_visible_devices: Option<&str>, explicit_gpu_indices: Option<&[usize]>) -> Result<Vec<DiscoveredGpu>>` function that respects `CUDA_VISIBLE_DEVICES` (integer indices, `GPU-...` UUID prefixes, `-1`/empty disabling GPUs) **and** `--gpu-index` so `profiler` / `builders` NEVER log masked-out GPUs as active devices on a single-GPU child worker!
- **Test First (Red):**
  - Write unit tests in `crates/node-daemon/src/supervisor/tests.rs` and `profiler_tests.rs`:
    1. `test_parse_extended_nvidia_smi_orders_by_pci_bus_id` (simulating reversed GTX 1660 `00000000:01:00.0` + GTX 1070 `00000000:02:00.0` with `compute_cap` `7.5` -> `75` and `6.1` -> `61`).
    2. `test_filter_visible_gpus_respects_cuda_visible_devices_index_and_uuid` (`CUDA_VISIBLE_DEVICES=1` returns only the 1070 and hides the 1660 from child worker startup logs!).
    3. `test_filter_visible_gpus_respects_explicit_gpu_index_and_errors_on_out_of_range`.
- **Implementation (Green):**
  - Implement `CudaOrdinal`, extended `nvidia-smi` parser, PCI Bus ID sorting, and `CUDA_VISIBLE_DEVICES` / `--gpu-index` filtering.
- **Verification Command:**
  - `cargo test -p compute-plane --lib candle_backend && cargo test -p node-daemon --lib supervisor::`
- **Rollback / Safety Check:**
  - Existing 3-column `parse_nvidia_smi` callers and unit tests in `profiler_tests.rs` MUST remain unbroken.

#### Task `E.2` — Compute Capability Gate (`HARMONY_CUDA_MIN_CC`) With Actionable `WARN` Skip
- **Status:** `[x]`
- **Allowed Files:**
  - `crates/node-daemon/src/supervisor/gpu_discovery.rs`
  - `crates/node-daemon/src/supervisor/tests.rs`
- **Design & Modularity Notes:**
  - Add pure filter `partition_supported_gpus(gpus: Vec<DiscoveredGpu>, min_cc: Option<u32>) -> (Vec<DiscoveredGpu>, Vec<SkippedGpu>)`:
    - Compares each `gpu.compute_cap` (e.g., `61`, `75`, `52`) against `compute_plane::HARMONY_CUDA_MIN_CC`.
    - GPUs with `cc < min_cc` are moved to `SkippedGpu` and logged with:
      `WARN` (`gpu_index`, `name`, `gpu_cc`, `min_compiled_cc`, `"skipping GPU below compiled HARMONY_CUDA_MIN_CC; rebuild with HARMONY_CUDA_ARCHS if supported"`).
    - If `0` GPUs remain eligible after filtering: fall back cleanly to CPU worker mode (unless explicit `--gpu-index` targeted an unsupported GPU, in which case fail fast with an actionable `anyhow` error).
- **Test First (Red):**
  - Unit tests in `supervisor/tests.rs`:
    1. `test_skips_maxwell_sm52_when_min_cc_is_61_and_keeps_sm61_sm75`
    2. `test_explicit_gpu_index_on_unsupported_cc_returns_actionable_error`
    3. `test_non_cuda_build_min_cc_none_does_not_claim_cuda_workers`.
- **Implementation (Green):**
  - Implement `partition_supported_gpus` and structured `WARN` emission.
- **Verification Command:**
  - `cargo test -p node-daemon --lib supervisor::`
- **Rollback / Safety Check:**
  - Confirm `sm_61` + `sm_75` both pass when `HARMONY_CUDA_MIN_CC == Some(61)`.

#### Task `E.3` — Pure VRAM-Weighted Layer Partitioner With Configurable WDDM/OS Headroom
- **Status:** `[x]`
- **Allowed Files:**
  - `crates/node-daemon/src/supervisor/partitioner.rs` *(new)*
  - `crates/node-daemon/src/supervisor/mod.rs`
  - `crates/node-daemon/src/supervisor/tests.rs`
- **Design & Modularity Notes:**
  - Implement a 100% pure, deterministic layer partitioner `plan_multi_gpu_slices(input: &MultiGpuPartitionInput) -> Vec<GpuWorkerAssignment>`:
    - Inputs: `gpus: &[DiscoveredGpu]`, `headroom_mb: u32` (default `768` MB on Windows WDDM, `512` MB on Linux), `requested_range: Option<LayerRange>` (if user passed `--layers 8..28`, partition `8..28` proportionally across the local GPUs!; if `--layers auto` / omitted and `total_layers` is known locally, can either let each child run `--layers auto` sequentially with `--contribute-vram-gb` sized to `usable_vram_mb` **OR** partition a known span deterministically), `layer_mem_mb: Option<u32>`, `max_slice_layers: Option<u16>`.
    - **Crucial Cluster Coordination Insight:** On our real homelab topology (`optiplex-worker-1` already serving `0..8` on K8s + Windows desktop joining with GTX 1660 `6 GB` + GTX 1070 `8 GB` for remaining `8..28`):
      - When `--layers <START..END>` is explicitly provided on the multi-GPU host (e.g., `--layers 8..28`), `plan_multi_gpu_slices` splits `8..28` (`20` layers) proportionally by `usable_vram_mb = free_vram_mb.saturating_sub(headroom_mb)` using largest-remainder integer rounding capped by `--max-slice-layers`:
        - Example: GTX 1660 (`6144 - 768 = 5376 MB`, ~41.2%) -> `8` layers (`8..16`); GTX 1070 (`8192 - 768 = 7424 MB`, ~56.9%) -> `12` layers (`16..28`) — **matching the exact `8..16` + `16..28` hardware validation topology automatically!**
      - When `--layers` is omitted (`--layers auto`), the supervisor calculates each GPU's exact `usable_vram_gb` (after subtracting `headroom_mb`) and launches children **sequentially** (waiting for child 0 to claim its VRAM-sized uncovered slice from the gateway before spawning child 1!), so `PeerRegistry`'s cluster-wide `ClaimLayers` planner assigns `8..16` to GPU 0 and `16..28` to GPU 1 without race conditions or needing prior knowledge of `optiplex-worker-1`'s `0..8` slice!
- **Test First (Red):**
  - Write unit tests in `crates/node-daemon/src/supervisor/tests.rs`:
    1. `test_partition_explicit_span_8_to_28_across_6gb_1660_and_8gb_1070_with_wddm_headroom` -> asserts contiguous `8..16` (8 layers) and `16..28` (12 layers), zero gaps, zero overlap.
    2. `test_partition_respects_max_slice_layers_cap`
    3. `test_partition_drops_gpu_with_insufficient_usable_vram_for_one_layer`
    4. `test_partition_auto_layers_computes_per_gpu_vram_pledge_and_sequential_stagger`.
- **Implementation (Green):**
  - Implement `plan_multi_gpu_slices` in `supervisor/partitioner.rs`.
- **Verification Command:**
  - `cargo test -p node-daemon --lib supervisor::`
- **Rollback / Safety Check:**
  - Assert invariant `slices[i].end == slices[i+1].start` and union equals requested span whenever an explicit `--layers` range is partitioned.

#### Task `E.4` — Dynamic / Ephemeral Free UDP Port Allocator (Avoiding `os error 10048`)
- **Status:** `[x]`
- **Allowed Files:**
  - `crates/node-daemon/src/supervisor/port_alloc.rs` *(new)*
  - `crates/node-daemon/src/supervisor/mod.rs`
  - `crates/node-daemon/src/supervisor/tests.rs`
- **Design & Modularity Notes:**
  - Implement `allocate_worker_listen_addrs(base_listen: SocketAddr, worker_count: usize) -> std::io::Result<Vec<SocketAddr>>`:
    - Worker 0 tries binding UDP on `base_listen` (e.g., `0.0.0.0:7777`); if occupied (`EADDRINUSE` / Windows `WSAEADDRINUSE` `os error 10048`), logs an `INFO` fallback notice and probes `base_port + 1 .. base_port + 64` before falling back to OS ephemeral port `:0`.
    - Workers `1..worker_count` probe distinct sequential free UDP ports (`base_port + 1`, `base_port + 2`, ..., falling back to `:0`) while holding temporary `UdpSocket` reservations until all `worker_count` distinct ports are selected so two children never pick the same port, then releasing right before staggered child spawn (with automatic retry in the child if a race steals the port).
    - Also disable duplicate `:7778` LAN UDP listener conflicts on children `1..N` (or pass `--no-lan-discovery` to children `1..N` when `--bootstrap-peers` is provided) if `:7778` doesn't use `SO_REUSEPORT` on Windows.
- **Test First (Red):**
  - Write unit tests in `crates/node-daemon/src/supervisor/tests.rs`:
    1. `test_port_allocator_assigns_distinct_ports_for_dual_gpu_workers`
    2. `test_port_allocator_falls_back_cleanly_when_default_7777_is_occupied` (pre-bind a real local `UdpSocket` on a test port, call `allocate_worker_listen_addrs`, assert zero `AddrInUse` / `10048` error and distinct free ports returned).
- **Implementation (Green):**
  - Implement `supervisor/port_alloc.rs`.
- **Verification Command:**
  - `cargo test -p node-daemon --lib supervisor::`
- **Rollback / Safety Check:**
  - Preserve IPv4 vs IPv6 bind family (`0.0.0.0` vs `[::]` vs explicit NIC IP `192.168.0.179`).

#### Task `E.5` — Child-Process Supervisor Lifecycle, Isolated `gpu-<N>/` State, `Ctrl+C`, and Crash Backoff
- **Status:** `[x]`
- **Allowed Files:**
  - `crates/node-daemon/src/supervisor/process.rs` *(new)*
  - `crates/node-daemon/src/supervisor/mod.rs`
  - `crates/node-daemon/src/supervisor/tests.rs`
  - `crates/node-daemon/src/cli/mod.rs`
  - `crates/node-daemon/src/cli/config.rs`
  - `crates/node-daemon/src/cli/config_tests.rs`
  - `crates/node-daemon/src/orchestrator/runner.rs`
  - `crates/node-daemon/src/orchestrator/builders.rs`
- **Design & Modularity Notes:**
  - Add `--gpu-index`, `--no-multi-gpu`, `--vram-headroom-mb`, and hidden `--supervisor-child` to `cli/{mod.rs,config.rs}`.
  - In `orchestrator/runner.rs` (`pub async fn run(config: Config)`):
    - Trigger `supervisor::should_supervise_multi_gpu(&config, &discovered_gpus)` **only** when:
      `config.mode == NodeMode::SwarmNode` (`harmony contribute`) && `!config.supervisor_child` && `!config.no_multi_gpu` && eligible CUDA GPUs `>= 2` (either auto-detected or `--gpu-index 0,1`).
    - Single-GPU hosts, `--no-multi-gpu`, or `--gpu-index 0` (single index) run in-process (setting `CandleDevicePreference::CudaOrdinal` if single `--gpu-index <N>` was requested!) with **100% backward compatibility**.
    - For each supervised GPU worker `i` (PCI-ordered GPU `pci_idx`):
      - Spawn `std::env::current_exe()` with `--supervisor-child`:
        - Child env: `.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID")` and `.env("CUDA_VISIBLE_DEVICES", pci_idx.to_string())` (never mutating parent `std::env`!).
        - Shared `--hf-cache-dir` (protected across processes by PR 1 Track C's `ExclusiveFileLock`!).
        - Isolated `--data-dir <base_data_dir>/gpu-<pci_idx>` (distinct persistent Ed25519/TLS identity — and on startup, the supervisor prints a clean summary banner listing every child's `sha256:<peer_id>` pre-loaded via `control_plane::load_or_create_identity_file` so operators using `allowed-peers.txt` get all Peer IDs upfront in one terminal!).
        - Distinct `--listen-addr <allocated_addr>` and calculated `--contribute-vram-gb` / `--layers`.
        - Prefix child stdout/stderr lines with `[gpu-<pci_idx> | <short_gpu_name>]` so one terminal shows crystal-clear interleaved telemetry.
      - **Graceful Shutdown & Crash Backoff:**
        - Listen on `tokio::signal::ctrl_c()` (and `SIGTERM` on Unix); broadcast shutdown to all children, wait up to `5s` for graceful deregistration, then `child.kill().await`. Use `.kill_on_drop(true)` on every `tokio::process::Command` as a safety net.
        - Exponential restart backoff (`1s -> 2s -> 4s -> ... -> max 30s`, resetting after `60s` healthy uptime; max `5` consecutive rapid crashes within `60s` before halting that GPU slot with `ERROR`).
- **Test First (Red):**
  - Write unit & mock-child process supervisor tests in `crates/node-daemon/src/supervisor/tests.rs` and `cli/config_tests.rs`:
    1. `test_should_supervise_triggers_only_on_multi_gpu_contribute_and_never_in_supervisor_child`
    2. `test_build_child_command_isolates_data_dir_shares_hf_cache_and_sets_pci_bus_id_env`
    3. `test_supervisor_restarts_crashed_child_with_exponential_backoff_and_caps_crash_loop` (using a lightweight mock command spawner trait `ChildProcessSpawner` so tests run deterministically in `< 100ms` with `tokio::time::pause()`!).
    4. `test_supervisor_propagates_shutdown_signal_to_all_children`.
- **Implementation (Green):**
  - Implement `ChildProcessSpawner` trait + `TokioChildSpawner`, `supervisor/process.rs`, CLI flags, and `runner.rs` entry hook.
- **Verification Command:**
  - `cargo test -p node-daemon --lib supervisor:: && cargo test -p node-daemon --lib cli:: && cargo clippy --workspace --all-targets -- -D warnings`
- **Rollback / Safety Check:**
  - `--no-multi-gpu` immediately bypasses the supervisor in production if any host-specific subprocess quirk arises.

#### Task `E.6` — Hardware Verification Gate (Single-Command Dual-GPU `harmony contribute`)
- **Status:** `[x]`
- **Allowed Files:** Progress log update in `plan.md` Section 7 only.
- **Verification Command:** Execute Section 6.6 on the Windows dual-GPU host (`192.168.0.179`).

---

### PR 3 / Track F (P2) — Single Host Identity, Packaging, CUDA Warmup & `kv_quant_mode` Parity (Design Contract Only)

> **Scope Rule:** Do **NOT** modify production code for Track F during PR 1 or PR 2. Track F defines the architectural contract and acceptance criteria for PR 3 once PR 1 and PR 2 are baked in production.

#### Blueprint `F.1` — Single Host Admission Identity for Multi-GPU Machines
- **Problem:** Today (`deploy/k8s-homelab/allowed-peers.txt`), mTLS peer identity equals `sha256(cert_der)` per QUIC endpoint, forcing operators to paste 2+ hashes into `allowed-peers.txt` for a single multi-GPU desktop.
- **Proposed Architecture (Option 1 — Host-Signed Sub-Worker Delegation Certificate, Recommended over Option 2 In-Process Multiplexing):**
  - **Tradeoff Analysis:**
    - *Option 1 (Delegated Host Attestation in `PeerRegister` / X.509 SAN extension, `WIRE_VERSION = 5` compatible):* Parent supervisor holds `<data_dir>/node-identity.key.der` (`host_peer_id`, the **only** hash listed in `allowed-peers.txt`). Each `gpu-<N>` child retains its own isolated process + QUIC port + ephemeral/child cert `worker_peer_id` (preserving distinct `PeerId` routing keys in `PeerRegistry`!), and presents an Ed25519/ECDSA `HostDelegationProof` signed by `host_peer_id` (either inside a custom X.509v3 extension read by `AllowlistClientVerifier` during TLS handshake, or via shared host TLS cert + distinct `sub_worker_id` in `PeerRegister`).Wait: X.509 delegation extension in the child's self-signed mTLS cert lets `AllowlistClientVerifier` verify `host_pubkey` signature over `child_cert_pubkey` right at the TLS handshake while `peer_id_from_cert_der` still derives a unique 64-hex `PeerId` per GPU stage for `PeerRegistry`, `WorkReceipt`, and RTT routing — requiring **zero** `PeerRegistry` primary-key refactor and **one** `allowed-peers.txt` entry per physical machine!
    - *Option 2 (Single-Process Multi-Engine `NodeHandler`):* Shares one QUIC socket across multiple `CandleSliceBackend` instances; rejected for PR 3 because CUDA context faults or OOM in one GPU take down all GPUs in the process and require rewriting `PeerCapability` from single `LayerRange` to `Vec<LayerRange>` (breaking `WIRE_VERSION = 5`).
- **PR 3 Acceptance Criteria:**
  - `allowed-peers.txt` contains **1** `sha256:<host_peer_id>` entry for an `N`-GPU supervised host; all `N` GPU children pass mTLS allowlist verification; revoking `sha256:<host_peer_id>` immediately evicts all `N` children; forged delegation proofs are rejected and logged via Track D's `RejectionLogLimiter`.

#### Blueprint `F.2` — Prebuilt CUDA Release Matrix, DLL Bundling, Firewall Helper & `LNK4098` Cleanup
- **Problem:** End contributors on Windows currently need VS 2019 Build Tools + CUDA 12.6 Toolkit (`nvcc`) installed locally, hit benign MSVC `LINK : warning LNK4098: defaultlib 'LIBCMT' conflicts with use of other libs`, and must manually configure Windows Defender Firewall UDP rules (`Private` vs `Public` Wi-Fi profiles).
- **Proposed Architecture & Acceptance Criteria:**
  1. Extend `.github/workflows/release.yml` with opt-in CUDA build jobs (`harmony-x86_64-pc-windows-msvc-cuda12.zip` and `harmony-x86_64-unknown-linux-gnu-cuda12.tar.gz`) built with `HARMONY_CUDA_ARCHS="61,75,86,89" --features cuda`.
  2. Audit `cudarc` dynamic loading (`cudart64_12.dll` / `nvcuda.dll` driver API): `cudarc` loads `nvcuda.dll` (shipped with every NVIDIA Windows display driver!) dynamically for PTX + driver launches, while `libmoe.a` compiled by `nvcc` links statically against `cudadevrt`/`cudart_static.lib` (causing `LIBCMT` vs Rust's `/MD` `msvcrt` `LNK4098` warning). Pass `-Xcompiler=/MD` in `vendor/candle-kernels/build.rs` on `cfg!(target_env = "msvc")` to align `nvcc` host object CRT flags with Rust's dynamic CRT and eliminate `LNK4098` cleanly!
  3. Ship `deploy/scripts/configure-windows-firewall.ps1` (idempotent, least-privilege `New-NetFirewallRule` scoped to `harmony.exe`, UDP `7777-7785`, `-RemoteAddress LocalSubnet` when profile is `Public`/`Private`, never opening `0.0.0.0/0` blindly on public hotspots).

#### Blueprint `F.3` — Optional Startup Dummy-Forward CUDA Warmup (`--cuda-warmup`)
- **Problem:** Field telemetry measured `6,466 ms` cold TTFT vs `747 ms` warm TTFT due to first-request NVIDIA driver PTX->SASS JIT compilation (`compute_61` PTX JIT on `sm_75`) and cuBLAS workspace allocation.
- **Proposed Architecture & Acceptance Criteria:**
  - After `load_layer_slice(start, end)` completes on a CUDA `CandleSliceBackend` (and **before** broadcasting `PeerRegister` readiness to the gateway!), run a `1`-token synthetic dummy forward pass on a disposable scratch `SessionId(u64::MAX)` and immediately evict that scratch KV entry.
  - Gate behind `--cuda-warmup <BOOL>` (default `true` on CUDA workers, `false` in unit tests).
  - **Acceptance Criteria:** First real user `/v1/chat/completions` TTFT after worker registration drops within `1.3x` of warm steady-state TTFT (`< 1,100 ms` on the homelab rig), with zero residual KV sessions (`harmony_active_kv_sessions == 0` at idle).

#### Blueprint `F.4` — Cross-OS `kv_quant_mode` Telemetry & Native CUDA TurboQuant Investigation
- **Verified Finding (From Codebase Audit of `builders.rs:207` & `kv_state.rs:260`):**
  - `optiplex-worker-1` (Linux CPU) advertised `kv_quant_mode: turboquant` while Windows CUDA workers advertised `kv_quant_mode: fp16` (`kv_compression_ratio: 1.0`) because `--kv-quant auto` enables TurboQuant only when `ram_constrained_auto && matches!(self.device, Device::Cpu)`.
  - **PR 3 Acceptance Criteria:** Investigate and benchmark CUDA-native TurboQuant KV quantization vs `fp16` on VRAM-constrained GPUs (e.g., 6 GB GTX 1660) without CPU-GPU round-trip stalls, and surface explicit `kv_quant_mode` telemetry across heterogeneous CPU+CUDA stages.

---

## 6. Hardware Verification Gates (`192.168.0.179` + `lenovo-k8s-m1`)

| Gate | Scope | Verification Criteria | Status |
| :--- | :--- | :--- | :--- |
| **6.1** | Multi-Arch Windows CUDA 12.6 + MSVC Build (`A.4`) | Compile `harmony.exe` with `--features node-daemon/cuda`; verify `cuobjdump --list-elf` (`sm_61`, `sm_75`, `sm_86`, `sm_89`), `cuobjdump --list-ptx` (`sm_89`), and all 11 `.ptx` targets `.target sm_61`. | `[x]` **PASS** (`0832d94`) |
| **6.2** | Quantized `Q4_K_M` GGUF Mixed-GPU Inference (`A.4`) | Run 2-stage GGUF inference across GTX 1070 (`sm_61`) + GTX 1660 (`sm_75`); verify coherent output and zero CUDA trap/arch errors. | `[x]` **PASS** (`0832d94`) |
| **6.3** | Cross-Process `hf_fetch` Lock (`Track C`) | Launch 2 concurrent workers sharing a fresh NTFS `--hf-cache-dir`; verify single HTTP download, `reusing Hugging Face artifact downloaded by co-located` log, 0 `.part` leftovers, 0 `os error 2`. | `[x]` **PASS** (`0832d94`) |
| **6.4** | Default `1452` DPLPMTUD MTU on Windows `1500`-MTU Wi-Fi (`Track B`) | Join gateway with `HARMONY_MTU_UPPER_BOUND` unset; verify default `1452` and 0 Winsock `10040` (`WSAEMSGSIZE`) errors. | `[x]` **PASS** (`0832d94`) |
| **6.5** | Gateway Rejection `WARN` Logging & Rate Limit (`Track D`) | Trigger back-to-back unlisted peer handshakes against `harmony-gateway`; verify structured `WARN` (`stage="tls_handshake"`, `reason="peer_not_in_allowlist"`, `suppressed_count=0`) and rate-limited suppression of repeats. | `[x]` **PASS** (`0832d94`) |
| **6.6** | Single-Command Dual-GPU `harmony contribute` (`Track E`) | Run single-command `harmony contribute` on `192.168.0.179` without manual `CUDA_VISIBLE_DEVICES` or dual terminals; verify `nvidia-smi` memory on both GPUs, coherent inference, and clean `Ctrl+C` exit. | `[x]` **PASS** (`2bffbb1`) |

---

## 7. Agent Progress Log

- **PR 1 (`feat/pr1-integration` @ `0832d94`) — Hardware Verification Passed (Gates 6.1–6.5):**
  - **Gate 6.1 (`A.4`):** `cargo build --release --locked --features node-daemon/cuda --bin harmony` compiled `vendor/candle-kernels v0.11.1` (`11/11 PTX`, `15/15 static kernels`, `libmoe.a` = `135,955,870` B) in `17m 07s`. `cuobjdump --list-elf` confirmed `sm_61: 12`, `sm_75: 12`, `sm_86: 12`, `sm_89: 12`; `cuobjdump --list-ptx` confirmed `sm_89: 12`; all 11 PTX modules report `.target sm_61`.
  - **Gate 6.2 (`A.4`):** Standalone Windows loopback (`127.0.0.1:17777`–`17779`) with `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` across GTX 1070 (`sm_61`, `0-14`) and GTX 1660 (`sm_75`, `14-28`) completed 32 tokens in 3.0s (`10.6 tok/s`, TTFT `2.3s`, `0 fault(s)`).
  - **Gate 6.3 (`Track C`):** Two concurrent workers on `C:\harmony\hf-cache-locktest` downloaded `model.safetensors` (`3,087,467,144` B) once; second worker reused it cleanly (`0` `.part` files, `0` `os error 2`; follow-up note: manifest lockfile uses `.harmony-lock..harmony-sha256.lock.lock` double-dot naming).
  - **Gate 6.4 (`Track B`):** Default `1452` MTU joined `192.168.0.10:7777` with `0` Winsock `10040` warnings.
  - **Gate 6.5 (`Track D`):** `localhost/harmony:0832d94` gateway emitted 1 rate-limited `WARN` for two unlisted joins ~1.6s apart (`peer_id=423494c3...`, `stage="tls_handshake"`, `reason="peer_not_in_allowlist"`, `suppressed_count=0`).
- **PR 2 / Track E (`feat/pr2-track-e-multi-gpu-supervisor`) — Gate 6.6 Initial Run & Fixes:**
  - Initial Gate 6.6 on `192.168.0.179` verified PCI discovery (`gpu-0` GTX 1660 `sm_75`, `gpu-1` GTX 1070 `sm_61`), WDDM `768 MB` headroom (`4008 MB` / `7299 MB`), distinct ports (`7777` / `7778`), shared `hf-cache`, and bounded crash backoff (`1s -> 16s`, halted at `rapid_crashes=6`), while exposing 2 bugs + 1 polish item:
    1. Fixed supervisor banner `peer_id` mismatch by adding `control_plane::load_or_create_identity_dir` (`node-identity.{cert,key}.der`) instead of `load_or_create_identity_file("node-identity.key")`.
    2. Fixed silent truncation in `plan_multi_gpu_slices`: explicit `--layers START-END` now redistributes remaining capacity across GPUs and returns an actionable error with `--max-slice-layers` / VRAM hint instead of dropping layers.
    3. Passed `HARMONY_CLUSTER_SECRET` via child `env` instead of `--cluster-secret` on `argv` to eliminate `cli_secret_in_argv` warnings.
  - **Gate 6.6 (`E.6`) — PASS on `192.168.0.179` (`feat/pr2-track-e-multi-gpu-supervisor` @ `2bffbb1`):**
    - **Check A — Explicit `--layers` capacity guard (`--layers 8-28`, default `--max-slice-layers=8`):** Exited with `ExitCode=1` (zero silent layer drops) with actionable hint (`Increase --max-slice-layers to at least 13`).
    - **Check B — Single-command dual-GPU startup (`--layers 8-28 --max-slice-layers 13`, no `CUDA_VISIBLE_DEVICES`, no second terminal):**
      - Banner `peer_id` matched `control plane listening` verbatim for both children: `gpu-0` (GTX 1660, `sm_75`, `0.0.0.0:7777`, `sha256:62376f64...`, `4011 MB` pledged, `8..15` / `7` layers, `estimated_slice_mb=1253`, `accepted=1`) and `gpu-1` (GTX 1070, `sm_61`, `0.0.0.0:7778`, `sha256:1207a190...`, `7299 MB` pledged, `15..28` / `13` layers, `estimated_slice_mb=2327`, `accepted=1`).
      - Zero `cli_secret_in_argv` warnings (authenticated via `HARMONY_CLUSTER_SECRET` env var); reused `C:\harmony\hf-cache` with zero re-download; discovered `optiplex-worker-1` (`7e2501be`) and peer `1207a190` via gossip; both `serving` in ~3.9s.
    - **Live E2E & teardown (`9980c80`, same slice topology & compute path):** `/readyz` `200 OK` (`28/28` layers); `/v1/chat/completions` valid Rust hello world (`finish_reason: "stop"`, `stage_hops: 3`, `4.83 tok/s`, TTFT `1256.8 ms`, total `3519.3 ms`); `nvidia-smi` active VRAM (`2903 MiB` on GTX 1660, `3713 MiB` on GTX 1070); clean `Ctrl+C` teardown (`0` `harmony*` processes remaining, GTX 1070 `0 MiB` used, GTX 1660 `1258 MiB` desktop baseline).
    - **Non-blocking note for Track F:** Gateway retained two retired pre-supervisor Peer IDs (`9b9b336f`, `073229d3`) as `HEALTHY` alongside their replacements sharing the same `ip:port` (`192.168.0.179:7777` / `7778`); Track F Blueprint `F.1` (single host identity) and allowlist pruning address this.

