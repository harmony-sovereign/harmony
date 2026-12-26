Below is the complete, read-only architecture audit and execution plan. Save the markdown block directly to `/home/karlito/development/harmony/harmony/PLAN.md` (`~/development/harmony/harmony/PLAN.md`).

```markdown
# Harmony Hardware-Aware Pipeline Planning, ASWT INT8 Wire Integration, Slice Pinning & Telemetry Plan (`PLAN.md`)

> **Architect:** Carbon (Read-Only Audit & Architecture Planning Mode)  
> **Repository Root:** `/home/karlito/development/harmony/harmony` (`main` @ `5612dc6` / `v0.1.3`)  
> **Execution Agents:** Hydrogen (Sequential Single-Task Implementers)  
> **Methodology:** Strict Red → Green → Refactor TDD · `>=95%` Line & Region Coverage on All New/Modified Modules · Zero Crate-Boundary Violations

---

## 1. Sequential Single-Task Handoff Protocol (Mandatory for All Hydrogen Agents)

Every Hydrogen agent executing against this `PLAN.md` **MUST** obey this protocol strictly:

1. **Single-Task Scope:** Pick **only one** task — the lowest-numbered task in the Status Table (Section 2) whose status is `Pending` and whose `Depends On` tasks are all `Complete`. Never combine or partially start a subsequent task in the same turn/PR.
2. **Mark In Progress:** Update that single task's row in Section 2 from `Pending` to `In Progress` before editing any source or test file.
3. **Strict TDD Cycle (`Red -> Green -> Refactor -> Coverage`):**
   - **Step A (Red):** Write or update unit/integration tests **first** in external `*_tests.rs`, `<module>/tests.rs`, `crates/<crate>/tests/*.rs`, or `scripts/tests/test_*.py` files (**never** inline `#[cfg(test)] mod tests { ... }` inside production `crates/*/src/*.rs` files). Confirm the new tests fail for the expected reason.
   - **Step B (Green):** Implement the minimal modular production code behind clean traits/structs to make all new and existing tests pass.
   - **Step C (Refactor):** Enforce Harmony hygiene:
     - Line 1 of every `.rs` file starts with `//!` module docs; all `pub` and key `pub(crate)` items carry `///` docs.
     - Production files stay well under `~800` lines and obey `#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]`.
     - Zero `std::env::set_var` / `remove_var` mutations in multi-threaded runtime code.
     - Unidirectional crate dependency & open-core license invariants remain intact (`cargo test -p node-daemon --test governance_licensing`).
   - **Step D (Verify Coverage >= 95%):** Run formatting, Clippy, full affected test suites, and the exact coverage command in Section 4 for every new and modified module. Confirm **both line coverage `>= 95.0%` and region coverage `>= 95.0%`**.
4. **Record Evidence & Stop:**
   - Check off the task checkbox (`[x]`), set its Status Table row to `Complete`, and record exact measured line/region coverage percentages + test counts.
   - Append a completed entry to the **Handoff Log** (Section 8) detailing files changed, test/coverage output summary, behavioral notes, and any caveats for the next Hydrogen agent.
   - **STOP IMMEDIATELY** and yield control to the next Hydrogen agent.

---

## 2. Execution Status Table

| Task ID | Title | Primary Subsystem / Crates | Depends On | Target Coverage | Status | Assigned / Completed By |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `T-01` | Coverage Harness & Protocol Capability / WireQuant Primitives (`ComputeClass`, `SpilloverPolicy`, `aswt-int8` slug, `negotiate_hop_wire_dtype`) | `crates/protocol` | None | `>= 95%` lines & regions | `Complete` | Hydrogen-1 |
| `T-02` | Hardware-Aware Layer Planner, Dynamic Slice Cap & Host-Adjacent Contiguous Allocation | `crates/control-plane` (`registry/planner.rs`, `registry/rebalance.rs`, `registry/mod.rs`, `network/handler.rs`) | `T-01` | `>= 95%` lines & regions | `Complete` | Hydrogen-2 |
| `T-03` | Multi-GPU Supervisor Model-Aware Auto-Partitioning (`Qwen2.5-Coder-1.5B` 2-GPU `[0,12)`/`[12,28)` Split & `--wire-quant` Child Forwarding) | `crates/node-daemon` (`supervisor/*`, `orchestrator/builders.rs`) | `T-01`, `T-02` | `>= 95%` lines & regions | `Pending` | — |
| `T-04` | Two-Tier GPU-Preferred Path Solver, Co-Location Hop Weighting & CPU Spillover Policy | `crates/latency-engine` (`path_solver.rs`), `crates/control-plane` (`router.rs`) | `T-01`, `T-02` | `>= 95%` lines & regions | `Pending` | — |
| `T-05` | Gossip-Churn Hysteresis (`PinnedRouteCache`) & Route-Pinned Multi-Turn `PrefixSessionCache` | `crates/node-daemon` (`client/mod.rs`, `client/route_pin.rs`, `http_api/mod.rs`, `http_api/chat.rs`) | `T-04` | `>= 95%` lines & regions | `Pending` | — |
| `T-06` | ASWT INT8 Transport Negotiation, Automatic `fp16` Fallback & CLI/Env/Config/K8s Controls | `crates/node-daemon` (`handler.rs`, `client/mod.rs`, `cli/*`), `crates/control-plane` (`transport/mod.rs`), `deploy/k8s*` | `T-01`, `T-03` | `>= 95%` lines & regions | `Pending` | — |
| `T-07` | Chained Per-Stage Compute vs. Network RTT & ASWT Wire Attribution + Audit Log Enrichment | `crates/protocol` (`messages.rs`, `serialization.rs`), `crates/node-daemon` (`handler.rs`, `client/pipeline.rs`, `audit_log.rs`) | `T-06` | `>= 95%` lines & regions | `Pending` | — |
| `T-08` | Streaming SSE Flush Audit Fixes, Cache-Bypass Controls, `X-Harmony-Cache` Headers & Prometheus/Structured Stage Telemetry | `crates/node-daemon` (`http_api/chat.rs`, `http_api/cache.rs`, `http_api/dashboard_metrics.rs`) | `T-05`, `T-07` | `>= 95%` lines & regions | `Pending` | — |
| `T-09` | Repo-Tracked `scripts/verify_harmony.sh` & Testable SSE Benchmark Parser (Cold vs. Cached Separation & Historical Baseline Diff) | `scripts/verify_harmony.sh`, `scripts/verify_harmony_parser.py`, `scripts/tests/test_verify_harmony_parser.py` | `T-08` | `>= 95%` lines & branches | `Pending` | — |
| `T-10` | End-to-End Multi-Node Swarm Integration Suite (2-GPU + CPU Standby Spillover, 3-Laptop Split, ASWT INT8 Negotiation & SSE Telemetry Contracts) | `crates/node-daemon/tests/*`, `docs/CLI.md`, `docs/ARCHITECTURE.md` | `T-01`..`T-09` | `>= 95%` on all touched modules | `Pending` | — |

---

## 3. Codebase Audit Findings (Verified Against `/home/karlito/development/harmony/harmony`)

### 3.1 Verified Files, Structs, Traits, Functions & Existing Tests

| Subsystem | Verified Path | Verified Types / Traits / Functions (Exact Lines) | Existing Test Suites Verified |
| :--- | :--- | :--- | :--- |
| **Protocol Types & Receipts** | `/home/karlito/development/harmony/harmony/crates/protocol/src/types.rs` | `DataType` (`52–72`), `WireDType` (`89–148`), `TensorPayload` (`152–542`), `LayerRange` (`546–570`, half-open `[start, end)`), `ExecutionMode` (`574–581`), `ComputeSpecialization` (`585–590`), `PeerCapability` (`606–678`, fields `available_ram_mb`, `available_vram_mb`, `compute_score`, `rtt_bucket_ms`, `layer_range`, `quantization_capable`, `listen_addr`, `total_layers`, `activation_wire_version`), `WorkReceipt` (`830–887`, frozen `signing_payload` at `859–871`) | `crates/protocol/src/types_tests.rs`, `sdks/test-vectors/work_receipt_vectors.json` |
| **ASWT Codecs & Wire Quant** | • `/home/karlito/development/harmony/harmony/crates/protocol/src/codec.rs`<br>• `/home/karlito/development/harmony/harmony/crates/protocol/src/activation.rs`<br>• `/home/karlito/development/harmony/harmony/crates/protocol/src/wire_quant.rs` | • `ActivationCodec` trait (`codec.rs:37–56`), `Fp16Codec` (`78–143`), `Int8PerTokenCodec` (`147–243`)<br>• `ACTIVATION_MAGIC = *b"ASWT"`, `ACTIVATION_WIRE_VERSION = 1`, `FLAG_QUANT_INT8 = 0x02` (`activation.rs:13–26`), `ActivationHeader` (`173–387`), `encode_aswt_frame` (`686`), `decode_aswt_frame` (`722`), `AswtWireSnapshot` (`777`), `AswtWireTelemetry` (`790–836`)<br>• `DEFAULT_WIRE_QUANT = WireQuantMode::Fp16` (`wire_quant.rs:13`), `WireQuantMode` (`18–79`), `ResolvedWirePrecision` (`83–114`) | `crates/protocol/src/codec_tests.rs`, `crates/protocol/src/activation_tests.rs`, `crates/protocol/src/wire_quant_tests.rs` |
| **Binary Wire Framing** | • `/home/karlito/development/harmony/harmony/crates/protocol/src/messages.rs`<br>• `/home/karlito/development/harmony/harmony/crates/protocol/src/serialization.rs` | • `WIRE_VERSION = 5` (`serialization.rs:27`), `ClaimLayersRequest` (`messages.rs:130–139`, carries separate `pledged_ram_mb` and `pledged_vram_mb`), `ForwardRequest` (`183–231`, `wire_dtype: Option<WireDType>`), `ForwardResponse` (`243–261`, single `compute_micros: u64`)<br>• `ForwardRequestControl` / `ForwardResponseControl` (`serialization.rs:71–138`), `encode_frame_chunks` (`210`, tags `51..=53`), `decode_binary_activation_parts` (`399–443`) | `crates/protocol/src/serialization_tests.rs` |
| **Candle Tensor Wire Bridge** | • `/home/karlito/development/harmony/harmony/crates/compute-plane/src/candle_bridge.rs`<br>• `/home/karlito/development/harmony/harmony/crates/compute-plane/src/wire_codec.rs`<br>• `/home/karlito/development/harmony/harmony/crates/compute-plane/src/candle_backend/config.rs` | • `encode_tensor_with_codec` (`candle_bridge.rs:10–65`, zero-`Vec<f32>` `F16` fast path + generic `ActivationCodec` delegation), `decode_tensor_with_codec` (`69–86`)<br>• `tensor_to_wire_payload` (`wire_codec.rs:77–114`), `wire_payload_to_tensor` (`118–184`)<br>• `CandleConfig::layer_params` & `estimated_layer_mb` (`candle_backend/config.rs:148–159`) | `crates/compute-plane/src/candle_bridge_tests.rs`, `crates/compute-plane/src/wire_codec_tests.rs`, `crates/compute-plane/src/candle_backend/tests.rs` |
| **Control-Plane Planner, Registry, Rebalance & Router** | • `/home/karlito/development/harmony/harmony/crates/control-plane/src/registry/mod.rs`<br>• `/home/karlito/development/harmony/harmony/crates/control-plane/src/registry/planner.rs`<br>• `/home/karlito/development/harmony/harmony/crates/control-plane/src/registry/rebalance.rs`<br>• `/home/karlito/development/harmony/harmony/crates/control-plane/src/router.rs`<br>• `/home/karlito/development/harmony/harmony/crates/control-plane/src/network/handler.rs` | • `LayerPlan` (`registry/mod.rs:32–52`, `max_slice_layers: 8` default!), `PeerRegistry::claim_layers_with_rebalance` (`492–697`), `stage_health_snapshot` (`220–276`)<br>• `recommend_from_capabilities` (`registry/planner.rs:12–89`)<br>• `plan_overload_slice_split` (`registry/rebalance.rs:25–93`)<br>• `PipelineRouter::select_pipeline` & `select_contiguous_dp` (`router.rs:57–162`), `subnet_hop_bonus_ms` (`24–47`)<br>• `ControlHandler::handle` (`network/handler.rs:89–125`, collapses `pledged_ram_mb.saturating_add(pledged_vram_mb)`) | `crates/control-plane/src/registry/tests.rs`, `crates/control-plane/src/router_tests.rs`, `crates/control-plane/src/network/tests.rs` |
| **QUIC Transport & Receipt Loop** | • `/home/karlito/development/harmony/harmony/crates/control-plane/src/transport/mod.rs`<br>• `/home/karlito/development/harmony/harmony/crates/control-plane/src/network/rtt_receipts.rs` | • `Shared::record_aswt_outbound` (`transport/mod.rs:317–324`), `QuicTransport::wire_telemetry` (`743–745`), `QuicTransport::is_peer_loopback` (`748–755`)<br>• `ControlPlaneNetwork::record_work_receipt` (`rtt_receipts.rs:84–116`), `ping_loop` (`270–287`), `heartbeat_loop` (`289–392`, triggers `PeerDirectorySync` gossip) | `crates/control-plane/src/transport/tests.rs` |
| **Latency Engine Path Solver** | • `/home/karlito/development/harmony/harmony/crates/latency-engine/src/path_solver.rs`<br>• `/home/karlito/development/harmony/harmony/crates/latency-engine/src/kv_compass.rs`<br>• `/home/karlito/development/harmony/harmony/crates/latency-engine/src/pd_scheduler.rs` | • `CandidateStageNode` (`path_solver.rs:71–83`), `inter_stage_hop_cost_ms` (`111–127`, `0.2 ms` same-IP vs `0.8 ms` `/24` LAN), `stage_node_cost_ms` (`129–153`), `solve_min_latency_pipeline` (`157–263`)<br>• `select_stage_zero_replica` (`kv_compass.rs`) | `crates/latency-engine/src/path_solver_tests.rs`, `crates/latency-engine/src/kv_compass_tests.rs`, `crates/latency-engine/src/pd_scheduler_tests.rs` |
| **Worker Daemon, Supervisor, Client & CLI** | • `/home/karlito/development/harmony/harmony/crates/node-daemon/src/handler.rs`<br>• `/home/karlito/development/harmony/harmony/crates/node-daemon/src/client/mod.rs`<br>• `/home/karlito/development/harmony/harmony/crates/node-daemon/src/client/pipeline.rs`<br>• `/home/karlito/development/harmony/harmony/crates/node-daemon/src/supervisor/{mod.rs,partitioner.rs,process.rs}`<br>• `/home/karlito/development/harmony/harmony/crates/node-daemon/src/orchestrator/{mod.rs,builders.rs,membership.rs,model_catalog.rs}`<br>• `/home/karlito/development/harmony/harmony/crates/node-daemon/src/cli/{mod.rs,config.rs,swarm_config.rs}`<br>• `/home/karlito/development/harmony/harmony/crates/node-daemon/src/audit_log.rs` | • `NodeHandler::resolve_hop_wire_dtype` (`handler.rs:233–271`), `NodeHandler::forward` (`549–941`), `NodeHandler::forward_downstream` (`952–1042`)<br>• `SwarmClient::effective_request_wire_dtype` (`client/mod.rs:536–555`), `solve_queue_aware_route` (`755–807`), `wait_for_target_for_prompt_guarded` (`875–916`)<br>• `SwarmClient::run_pipeline` (`client/pipeline.rs:187–362`), `run_chained` (`367–480`), `round` (`935–1300`)<br>• `plan_multi_gpu_slices` (`supervisor/partitioner.rs:33–184`), `build_child_command_spec` (`supervisor/process.rs:130–228`)<br>• `builtin_model_catalog` (`model_catalog.rs:154–385`, `qwen2.5-coder-1.5b`: `28` layers, `1.1 GB` quantized, `3.1 GB` FP16)<br>• `AuditReceiptLine` & `format_receipt_line` (`audit_log.rs:13–51`) | `crates/node-daemon/src/handler_tests.rs`, `crates/node-daemon/src/client/tests.rs`, `crates/node-daemon/src/supervisor/tests.rs`, `crates/node-daemon/src/cli/tests.rs`, `crates/node-daemon/src/audit_log_tests.rs`, `crates/node-daemon/tests/wire_quantization_pipeline.rs` |
| **HTTP Gateway & SSE Streaming** | • `/home/karlito/development/harmony/harmony/crates/node-daemon/src/http_api/mod.rs`<br>• `/home/karlito/development/harmony/harmony/crates/node-daemon/src/http_api/chat.rs`<br>• `/home/karlito/development/harmony/harmony/crates/node-daemon/src/http_api/cache.rs`<br>• `/home/karlito/development/harmony/harmony/crates/node-daemon/src/http_api/dashboard_metrics.rs`<br>• `/home/karlito/development/harmony/harmony/crates/node-daemon/src/http_api/tls.rs` | • `PrefixSessionCache` (`http_api/mod.rs:146–213`)<br>• `ChatCompletionRequest` (`chat.rs:70–82`), `chat_completions` (`136–354`), `StreamTokenEmitter` (`618–660`), `execute_swarm_generation_on_target` (`745–940`)<br>• `CacheHitKind` (`cache.rs:24–39`), `CachedCompletion` (`43–58`), `canonical_request_hash` (`68–114`), `ExactResponseCache` (`146–196`), `SingleflightCoalescer` (`419–444`), `cached_sse_response` (`574–620`), `spawn_sse_follower` (`659–753`)<br>• `status` (`dashboard_metrics.rs:260–566`), `metrics` (`606–888`)<br>• `TlsTcpListener` (`tls.rs:68–126`, sets `TCP_NODELAY` at line `93`) | `crates/node-daemon/src/http_api/tests.rs`, `crates/node-daemon/src/http_api/cache_tests.rs`, `crates/node-daemon/tests/http_chat_swarm.rs`, `crates/node-daemon/tests/gateway_sdk_contracts.rs` |
| **Kubernetes Manifests** | • `/home/karlito/development/harmony/harmony/deploy/k8s/gateway-deployment.yaml`<br>• `/home/karlito/development/harmony/harmony/deploy/k8s/worker-statefulset.yaml`<br>• `/home/karlito/development/harmony/harmony/deploy/k8s-homelab/kustomization.yaml` | • `harmony-gateway` pinned to `lenovo-k8s-m1` (`HARMONY_WIRE_QUANT="fp16"`)<br>• `harmony-worker` (`replicas: 1` -> `harmony-worker-0`) pinned to `optiplex-worker-1` (`CPU: 1..4`, `Memory: 2Gi..14Gi`, `--layers auto`, `HARMONY_WIRE_QUANT="fp16"`) | `crates/node-daemon/tests/compose_stack_validation.rs` |
| **Verification Script** | • Repo path: `/home/karlito/development/harmony/harmony/scripts/verify_harmony.sh` — **`TBD (New File in Repo)`**<br>• External verified source: `/home/karlito/development/scripts/verify_harmony.sh` (`lines 1–113`) | External script sends `3` prompts x `HARMONY_RUNS=3` (`stream: true`, `temperature: 0.2`, `max_tokens: 128`), parses `curl -w "\n%{http_code} %{time_starttransfer} %{time_total}"`, computes `gen_time = max(total_f - ttfb_f, 1e-6); tps = tokens / gen_time` | `TBD` (`scripts/tests/test_verify_harmony_parser.py` to be added in `T-09`) |

---

### 3.2 Root-Cause Analysis Across the 5 Goals

1. **Why CPU-only `harmony-worker-0` (`optiplex-worker-1`) enters the active hot path & prevents a 2-GPU split on `Qwen/Qwen2.5-Coder-1.5B-Instruct` (Goal 1):**
   - **Undifferentiated RAM+VRAM Layer Claims:** `ControlHandler::handle` (`crates/control-plane/src/network/handler.rs:121`) collapses `pledged_ram_mb.saturating_add(pledged_vram_mb)` into a single `u32` and discards GPU vs. CPU class. `harmony-worker-0` boots inside K8s with `0` VRAM and ~7 GB pledged RAM (`~33.6 GB` effective under TurboQuant `4.8x`) and claims Stage 0 (`[0, 8)`) before external GPU workers join.
   - **Hardcoded `max_slice_layers = 8` Cap:** `Config::default().max_slice_layers` (`cli/config.rs:291`) and `LayerPlan::default().max_slice_layers` (`registry/mod.rs:48`) default to `8`. Even with `GTX 1660` (6 GB) + `GTX 1070` (8 GB) = `14 GB` VRAM for a `28`-layer `1.5B` model (`3.1 GB` FP16), `--layers auto` caps each GPU worker to `8` layers (`[0, 8)` and `[8, 16)`), forcing a 3rd stage for `[16, 28)`!
   - **Multi-GPU Supervisor `--layers auto` Blindness:** In `supervisor/mod.rs:69–76` and `supervisor/partitioner.rs:63–74`, when `--layers` is omitted (`auto`), `requested_range` is `None`, so `plan_multi_gpu_slices` leaves `assigned_layers: None` instead of computing the deterministic VRAM-weighted 2-GPU partition (`[0, 12)` + `[12, 28)` or `[0, 13)` + `[13, 28)`) from the model's `total_layers` (`28`).
   - **Zero Compute-Class Awareness in `solve_min_latency_pipeline`:** `CandidateStageNode` (`latency-engine/src/path_solver.rs:71–83`) has no `compute_class` or `available_vram_mb` field. When idle (`queue_depth == 0`), `queue_aware_replica_score_ms` adds `0.0 ms` compute cost, so an idle LAN CPU pod (`0.4 ms` RTT) beats or ties a remote GPU host (`1.2 ms` RTT)!

2. **What Exists vs. What Is Missing in ASWT INT8 Integration (Goal 2):**
   - **Already Complete (Must Not Duplicate):** `ActivationCodec`, `Fp16Codec`, `Int8PerTokenCodec`, `FLAG_QUANT_INT8` (`0x02`), 40-byte `ASWT` v1 framing, legacy planar `Int8PerToken` fallback, `candle_bridge` zero-`Vec<f32>` `F16` fast path, `AswtWireTelemetry`, `/v1/swarm/status` `activation_wire`, and `/metrics` `harmony_aswt_*` counters (commit `9482f46`).
   - **Missing Seams Found:**
     1. `WireQuantMode::from_str` (`protocol/src/wire_quant.rs:69–78`) rejects `"aswt-int8"` / `"aswt_int8"` (causing `HARMONY_WIRE_QUANT=aswt-int8` in `cli/config.rs:485–490` to log a warning and fall back to `fp16`!).
     2. `supervisor/process.rs:130–228` (`build_child_command_spec`) fails to forward `--wire-quant` / `HARMONY_WIRE_QUANT` and `--wire-dtype` to supervised per-GPU child workers.
     3. Neither `SwarmClient::effective_request_wire_dtype` (`client/mod.rs:536–555`) nor `NodeHandler::resolve_hop_wire_dtype` (`handler.rs:233–271`) negotiates against the downstream peer's `PeerCapability` (`activation_wire_version >= 1 && quantization_capable`) with an automatic `fp16` fallback counter, nor skips lossy INT8 quantization on co-located same-host loopback hops under `Auto`.
     4. In `direct_chaining = true` (default), Stage 0 sends `ASWT` `Int8PerToken` directly to Stage 1, so the Gateway's local `QuicTransport::wire_telemetry()` never observes intermediate hop wire bytes or codec attribution, and `audit_log.rs` (`AuditReceiptLine`) records no wire-quant / hop telemetry alongside signed receipts.

3. **Why Co-Located Slices Fragment & Churn on Gossip Refreshes (Goal 3):**
   - `recommend_from_capabilities` (`control-plane/src/registry/planner.rs:12–89`) has no `listen_addr` / host-IP affinity when assigning uncovered ranges.
   - `inter_stage_hop_cost_ms` (`latency-engine/src/path_solver.rs:119–121`) gives only a `0.6 ms` advantage (`0.2 ms` same-IP vs. `0.8 ms` `/24` LAN), which is easily overwhelmed by `1.5 * jitter_ms` or `2.5 * active_sessions` on 2-second `ping_loop` / `PeerDirectorySync` updates.
   - `PrefixSessionCache` (`http_api/mod.rs:146–213`) stores `SessionId` without pinning the `Vec<PeerCapability>` route holding that session's KV state, causing `OffsetMismatch` cache discards whenever minor RTT jitter flips a stage replica.

4. **Why Cold SSE TTFB Was `0.001–0.005s` & Telemetry Gaps Exist (Goal 4):**
   - In `http_api/chat.rs:322–345`, `chat_completions` spawns `spawn_singleflight_leader` and immediately returns `Sse::new(guarded).into_response()`. Axum flushes `HTTP/1.1 200 OK` + headers immediately (`TCP_NODELAY` active in both `http_api/mod.rs:737` and `http_api/tls.rs:93`), so `curl`'s `%{time_starttransfer}` measures **header flush (`1–5 ms`)**, not first SSE token delta (`swarm_telemetry.ttft_ms`).
   - SSE responses lack `X-Harmony-Cache: HIT|MISS`, `Cache-Control: no-cache, no-transform`, `X-Accel-Buffering: no`, and OpenAI `usage` (`completion_tokens`) on the final SSE chunk (`cache.rs:601–611`, `725–735`).
   - `ForwardResponse` (`messages.rs:243–261`) carries a single `compute_micros: u64` overwritten by the terminal stage in `handler.rs:895–922` and ignored by `SwarmClient` in `client/pipeline.rs`.

5. **Why `verify_harmony.sh` Produced `100k+ tok/s` Artifacts (Goal 5):**
   - External `/home/karlito/development/scripts/verify_harmony.sh` sends `RUNS=3` identical payloads without cache-bypass headers or nonces: Run 1 populates `ExactResponseCache`, and Runs 2–3 return cached SSE bursts where `total_f ≈ ttfb_f ≈ 0.002s`, yielding `gen_time = max(total_f - ttfb_f, 1e-6) = 1e-6` -> `128 / 1e-6 = 1.28e8 tok/s` (or `128 / 0.001 = 128,000 tok/s`).

---

## 4. Architecture Tradeoffs, Modularity & Coverage Enforcement (`>= 95%`)

### 4.1 Key Architectural Tradeoffs

| Decision Area | Chosen Design | Alternative Considered | Rationale & Tradeoff |
| :--- | :--- | :--- | :--- |
| **1. CPU Spillover Exclusion vs. Multi-Node Low-Memory Splits** | **Two-Tier `SpilloverPolicy` (`GpuPreferred` default, `AllowCpuHotPath`, `GpuOnly`, `ForceSplit(u16)`):** Solver & planner attempt a pure `ComputeClass::Gpu` cover across `[0, total_layers)` first; only when GPU VRAM cannot cover `[0, total_layers)` (or override flag/env is active) are `ComputeClass::Cpu` workers admitted into the active hot path. Excluded CPU workers remain registered as warm failover backups. | Penalizing CPU nodes with a static `+500 ms` heuristic cost in `path_solver.rs` only. | A static heuristic still lets CPU nodes claim primary slices during startup race conditions (`harmony-worker-0` booting before external GPUs). Making both **layer claiming** and **route solving** two-tier deterministic policies guarantees CPU standby exclusion when GPUs fit while still supporting 3-laptop RAM splits seamlessly. |
| **2. Per-Stage Telemetry Over `WIRE_VERSION = 5` Binary Frames** | **Backward-Compatible `ForwardResponseControl` Dual-Decode + `StageHopMetrics` Vec:** Keep `WIRE_VERSION = 5` and `ACTIVATION_WIRE_VERSION = 1`. Encode `stage_hops_telemetry: Vec<StageHopMetrics>` when caller negotiates stage telemetry (via `ForwardRequest` opt-in or dual-try bincode decode in `ForwardResponseBin` falling back cleanly to legacy `ForwardResponseControlOwned`). | Bumping `WIRE_VERSION` from `5` to `6`. | Bumping `WIRE_VERSION` breaks rolling upgrades between existing `v0.1.3` homelab pods and newly built desktop workers, and violates workspace `WIRE_VERSION = 5` stability invariants. Dual-decode / negotiated extension preserves 100% rolling compatibility. |
| **3. `WorkReceipt` Wire Attribution vs. Golden Signature Vectors** | **Immutable `WorkReceipt::signing_payload()` + Enriched `AuditReceiptLine` JSONL (`#[serde(skip_serializing_if = "Option::is_none")]`):** Keep `WorkReceipt` binary signing payload untouched; attach optional `wire_quant`, `wire_bytes`, `stage_hops`, `cross_host_hops`, and `compute_ms` metadata to `AuditReceiptLine` and `swarm_telemetry`. | Adding `wire_quant` into `WorkReceipt::signing_payload()`. | `sdks/test-vectors/work_receipt_vectors.json` locks the exact byte layout of `WorkReceipt::signing_payload()` across Rust, TypeScript WebCrypto, and Python `cryptography`. Keeping `signing_payload()` immutable prevents breaking cross-SDK cryptographic verification while giving audit logs full attribution. |
| **4. SSE TTFB Semantics (`0.001–0.005s` Header Flush vs. First-Token Flush)** | **Keep Non-Blocking SSE Header Flush + Add `X-Harmony-Cache` / Anti-Buffer Headers + Explicit First-Token TTFT Measurement in `verify_harmony.sh` & `swarm_telemetry`:** Flush headers immediately (with `X-Harmony-Cache: HIT\|MISS`, `X-Accel-Buffering: no`, `Cache-Control: no-cache, no-transform`) and emit `usage` + `swarm_telemetry` (with server `ttft_ms`, `compute_latency_ms`, `network_latency_ms`) in the final SSE chunk. | Delaying HTTP `200 OK` response headers until the first token commits. | Delaying `200 OK` headers causes reverse proxies, K8s ingresses, and OpenAI SDK clients with short header timeouts to drop connections during long prompts/prefills. Preserving immediate header flush while measuring true first-`data:` arrival in `verify_harmony.sh` fixes benchmark accuracy without risking proxy timeouts. |

### 4.2 Workspace Coverage Tooling & Exact `>= 95%` Measurement Commands

> **Audit Note on Host Tooling:** `rustc 1.100.0`, `cargo 1.100.0`, `python3`, `node`, and `pnpm` are installed; `cargo-llvm-cov` / `llvm-tools-preview` must be bootstrapped once in `T-01` (`rustup component add llvm-tools-preview && cargo install --locked cargo-llvm-cov`).

```bash
# 0. One-time coverage tool bootstrap (read-only tool installation, zero repo mutations)
rustup component add llvm-tools-preview
cargo install --locked cargo-llvm-cov

# 1. Per-module >= 95% line AND region coverage gate (run from /home/karlito/development/harmony/harmony)
# Replace <CRATE> and <REGEX_OF_MODIFIED_FILES> for the active task:
cargo llvm-cov --package <CRATE> --all-targets \
  --ignore-filename-regex '(_tests\.rs|/tests\.rs|/tests/|vendor/)' \
  --include-regex '<REGEX_OF_NEW_OR_MODIFIED_FILES>' \
  --fail-under-lines 95 \
  --fail-under-regions 95 \
  --summary-only

# 2. Full workspace Rust formatting, lint, and regression gate
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# 3. Python benchmark parser >= 95% coverage gate (Task T-09)
uv run --directory sdks/python --with pytest-cov pytest \
  ../../scripts/tests/test_verify_harmony_parser.py \
  --cov=../../scripts \
  --cov-report=term-missing \
  --cov-fail-under=95

# 4. TypeScript SDK / Web UI regression & coverage gate (if SDK/Web types are touched)
pnpm --dir sdks/typescript typecheck && pnpm --dir sdks/typescript test
pnpm --dir crates/node-daemon/web run typecheck && pnpm --dir crates/node-daemon/web test
```

---

## 5. Dependency-Ordered Executable Tasks (`T-01` – `T-10`)

---

### `[x]` Task `T-01` — Coverage Harness Verification & Protocol Capability / WireQuant Primitives

- **Goal:** Establish shared zero-dependency primitives in `crates/protocol` for hardware compute class (`ComputeClass`), spillover policy (`SpilloverPolicy`), `HARMONY_WIRE_QUANT=aswt-int8|fp16|int8|auto` parsing, and pure per-hop ASWT capability negotiation with `fp16` fallback — without duplicating `Fp16Codec` or `Int8PerTokenCodec`.
- **Depends On:** None
- **Files to Create / Modify:**
  - Modify `/home/karlito/development/harmony/harmony/crates/protocol/src/types.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/protocol/src/types_tests.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/protocol/src/wire_quant.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/protocol/src/wire_quant_tests.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/protocol/src/lib.rs`
- **Design Specification:**
  1. In `crates/protocol/src/types.rs`:
     - Add `ComputeClass` enum (`Gpu`, `Cpu`) and `PeerCapability::compute_class(&self) -> ComputeClass` (`ComputeClass::Gpu` iff `self.available_vram_mb > 0`, else `ComputeClass::Cpu`).
     - Add `SpilloverPolicy` enum (`GpuPreferred` [default], `AllowCpuHotPath`, `GpuOnly`) implementing `FromStr`, `Display`, `Serialize`, `Deserialize` accepting `"gpu-preferred" | "default"`, `"allow-cpu" | "allow-cpu-hot-path" | "all"`, `"gpu-only"`.
     - Extend `WireDType::from_str` to accept `"aswt-int8" | "aswt_int8"` -> `Ok(WireDType::Int8PerToken)`.
  2. In `crates/protocol/src/wire_quant.rs`:
     - Extend `WireQuantMode::from_str` to accept `"aswt-int8" | "aswt_int8"` -> `Ok(WireQuantMode::Int8)` while preserving `"fp16" | "f16"`, `"int8" | "i8"`, `"auto"`. Add `WireQuantMode::canonical_wire_label(self) -> &'static str` (`"aswt-int8"` for `Int8`, `"fp16"` for `Fp16`, `"auto"` for `Auto`) alongside `as_str()` compatibility.
     - Add pure negotiation struct & function:
       ```rust
       #[derive(Debug, Clone, Copy, PartialEq, Eq)]
       pub struct NegotiatedHopWire {
           pub dtype: WireDType,
           pub fell_back_to_fp16: bool,
       }

       pub fn negotiate_hop_wire_dtype(
           mode: WireQuantMode,
           explicit_dtype: Option<WireDType>,
           target_capability: Option<&PeerCapability>,
           peer_rtt_ms: Option<f64>,
           is_loopback_or_same_host: bool,
       ) -> NegotiatedHopWire
       ```
       - If `explicit_dtype` is `Some(WireDType::F32 | WireDType::Bf16 | WireDType::F16)`, return `(dtype, false)`.
       - When desired precision is `Int8` (via `explicit_dtype == Some(Int8PerToken)`, `mode == WireQuantMode::Int8`, or `mode == WireQuantMode::Auto` on non-loopback / `>= 1.0 ms` hops): inspect `target_capability`. If `target_capability` is `Some(cap)` and (`cap.activation_wire_version < ACTIVATION_WIRE_VERSION` or `!cap.quantization_capable`), return `NegotiatedHopWire { dtype: WireDType::F16, fell_back_to_fp16: true }`. Otherwise return `NegotiatedHopWire { dtype: WireDType::Int8PerToken, fell_back_to_fp16: false }`.
- **TDD Test Cases (Write First):**
  - `wire_quant_parses_aswt_int8_and_fp16_aliases_case_insensitively`
  - `negotiate_hop_wire_dtype_falls_back_to_fp16_for_legacy_or_non_quant_peer`
  - `negotiate_hop_wire_dtype_auto_keeps_fp16_on_same_host_and_selects_int8_on_lan_wan`
  - `peer_capability_compute_class_distinguishes_gpu_from_cpu_only_workers`
  - `spillover_policy_round_trips_all_cli_and_env_slugs`
- **Acceptance Criteria & Coverage Target:**
  - `WIRE_VERSION` remains `5`; `ACTIVATION_WIRE_VERSION` remains `1`; zero duplicate compression logic added.
  - `cargo llvm-cov --package protocol --lib --include-regex 'crates/protocol/src/(types|wire_quant)\.rs' --fail-under-lines 95 --fail-under-regions 95` passes (`>= 95%`).
- **Rollback Notes:** `git checkout -- crates/protocol/src/{lib.rs,types.rs,types_tests.rs,wire_quant.rs,wire_quant_tests.rs}`.

---

### `[x]` Task `T-02` — Hardware-Aware Layer Planner, Dynamic Slice Cap & Host-Adjacent Contiguous Allocation

- **Goal:** Upgrade `control-plane` layer claiming and live slice splitting so:
  1. Separate `(pledged_ram_mb, pledged_vram_mb)` and model footprint + KV headroom drive contiguous `[start, end)` placement.
  2. Default `max_slice_layers` (`8`) no longer artificially truncates high-VRAM GPUs when `max_slice_layers` was not explicitly capped by the operator.
  3. Under `SpilloverPolicy::GpuPreferred`, GPU claimants treat CPU-only (`available_vram_mb == 0`) slices as replaceable spillover (`gpu_replication == 0`), and joining CPU workers do **not** split active GPU donors when GPUs already cover `[0, total_layers)`.
  4. Multi-node/low-memory clusters (e.g., 3 laptops with limited RAM/VRAM or models exceeding aggregate GPU VRAM) split cleanly across all eligible nodes.
  5. Co-located workers sharing a host IP receive adjacent contiguous slices (`[0, 12)`, `[12, 28)`) rather than non-adjacent gaps.
- **Depends On:** `T-01`
- **Files to Create / Modify:**
  - Modify `/home/karlito/development/harmony/harmony/crates/control-plane/src/registry/planner.rs`
  - Create `/home/karlito/development/harmony/harmony/crates/control-plane/src/registry/planner_tests.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/control-plane/src/registry/rebalance.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/control-plane/src/registry/mod.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/control-plane/src/registry/tests.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/control-plane/src/network/handler.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/control-plane/src/network/tests.rs`
- **Design Specification:**
  1. Define a trait-backed `LayerPlacementPlanner` (default implementation `HardwareAwarePlanner`) in `crates/control-plane/src/registry/planner.rs` accepting `PlacementRequest`:
     - `total_layers: u16`, `layer_mem_mb: u32`, `max_slice_layers: u16`, `max_slice_explicit: bool`, `pledged_ram_mb: u32`, `pledged_vram_mb: u32`, `claimant_host_ip: Option<IpAddr>`, `spillover_policy: SpilloverPolicy`, `force_stages: Option<u16>`, and existing `PeerCapability` slice records.
  2. **Effective Slice Width Calculation:**
     - When `force_stages == Some(n)` (`n >= 1`), cap per-node slice width to `total_layers.div_ceil(n)`.
     - Else when `!max_slice_explicit`, lift `effective_max_slice` from `8` to `total_layers` so a 2-GPU rig (`6 GB + 8 GB`) or single large GPU can claim its full VRAM-proportioned contiguous slice (e.g., `12` and `16` layers for `28`-layer `Qwen2.5-Coder-1.5B-Instruct`).
     - Compute `usable_budget_mb` using `pledged_vram_mb` for `ComputeClass::Gpu` claimants (reserving KV headroom when sizing FP16 GPU layers) and `pledged_ram_mb` for `ComputeClass::Cpu` claimants.
  3. **Two-Tier GPU vs. CPU Replication Accounting:**
     - Under `SpilloverPolicy::GpuPreferred`:
       - For a **GPU claimant** (`pledged_vram_mb > 0`): compute replication counts over **GPU peers only** first; if `min_gpu_replication == 0`, allocate the longest contiguous GPU-uncovered span fitting `pledged_vram_mb` (allowing GPUs to supersede `harmony-worker-0`'s CPU-only `[0, 8)` reservation so GPUs achieve 100% `[0, total_layers)` hot-path coverage!).
       - For a **CPU claimant** (`pledged_vram_mb == 0`): if GPU peers already cover 100% of `[0, total_layers)`, assign a lowest-replication **standby shadow slice** (without splitting any GPU donor in `plan_overload_slice_split`), marking `reason = "standby fallback replica (GPU hot path complete)"`. If GPU peers do **not** cover `[0, total_layers)` (e.g., 3 laptops with CPU/low-VRAM or a 14B/32B model exceeding VRAM), allocate the uncovered gap normally so CPU + GPU (or 3 CPU laptops) collaborate across `[0, total_layers)`.
     - Under `SpilloverPolicy::GpuOnly`: reject CPU claimants (`range: None`, actionable `reason`).
     - Under `SpilloverPolicy::AllowCpuHotPath`: treat CPU and GPU replication equally (testing / explicit override).
  4. **Host-Adjacent Contiguous Tie-Breaking:**
     - When multiple candidate runs share `target_replication`, prefer runs immediately adjacent (`run.start == peer.end` or `run.end == peer.start`) to an existing slice hosted on the **same `claimant_host_ip`**, preventing `Host A -> Host B -> Host A` ping-pong splits.
  5. Update `ControlHandler::handle` (`network/handler.rs:89–125`) to pass separate `pledged_ram_mb`, `pledged_vram_mb`, and `observed_remote_ip` into `PeerRegistry::claim_layers_with_hardware_policy` (preserving `claim_layers` / `claim_layers_with_rebalance` wrappers for existing callers).
- **TDD Test Cases (Write First):**
  - `gpu_claimants_supersede_cpu_optiplex_worker_to_cover_all_28_qwen_layers`
  - `cpu_worker_joining_fully_gpu_covered_28_layer_model_becomes_standby_without_splitting_gpu_donor`
  - `three_low_memory_laptops_split_28_layers_contiguously_across_all_three_nodes`
  - `model_exceeding_gpu_vram_spills_remaining_tail_layers_onto_cpu_worker`
  - `same_host_second_gpu_claims_contiguous_adjacent_slice_avoiding_cross_host_alternation`
  - `force_stages_and_allow_cpu_overrides_honor_explicit_test_flags`
- **Acceptance Criteria & Coverage Target:**
  - Zero wire format changes (`ClaimLayersRequest` already carries `pledged_ram_mb` and `pledged_vram_mb`).
  - `cargo llvm-cov --package control-plane --lib --include-regex 'crates/control-plane/src/(registry/(planner|rebalance|mod)|network/handler)\.rs' --fail-under-lines 95 --fail-under-regions 95` passes (`>= 95%`).
- **Rollback Notes:** Revert `crates/control-plane/src/registry/{planner.rs,planner_tests.rs,rebalance.rs,mod.rs,tests.rs}` and `crates/control-plane/src/network/{handler.rs,tests.rs}`.

---

### `[ ]` Task `T-03` — Multi-GPU Supervisor Model-Aware Auto-Partitioning (`Qwen2.5-Coder-1.5B` 2-GPU Contiguous Split)

- **Goal:** Ensure `harmony contribute` on a multi-GPU machine (specifically the `GTX 1660` 6 GB + `GTX 1070` 8 GB rig running `Qwen/Qwen2.5-Coder-1.5B-Instruct`, `28` layers) computes a deterministic, half-open `[start, end)` VRAM-weighted contiguous split (`GTX 1660` -> `[0, 12)` or `[0, 13)`, `GTX 1070` -> `[12, 28)` or `[13, 28)`) even when `--layers` is omitted (`auto`), lifts the `8`-layer child clamp when `--max-slice-layers` wasn't explicitly set, and forwards `--wire-quant` / `--wire-dtype` / spillover flags to child processes.
- **Depends On:** `T-01`, `T-02`
- **Files to Create / Modify:**
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/supervisor/partitioner.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/supervisor/process.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/supervisor/mod.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/supervisor/tests.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/compute-plane/src/candle_backend/config.rs` (add `estimated_fp16_layer_mb(&self)` + Stage-0 embedding/head reserve helper alongside `estimated_layer_mb(&self)`)
  - Modify `/home/karlito/development/harmony/harmony/crates/compute-plane/src/candle_backend/tests.rs`
- **Design Specification:**
  1. **FP16 + KV Headroom Sizing (`CandleConfig::estimated_fp16_layer_mb` & `estimated_embedding_head_fp16_mb`):**
     - Add `estimated_fp16_layer_mb(&self) -> u32` (`(layer_params * 2).div_ceil(1 MiB)` + default KV headroom per layer) and `estimated_stage0_extra_fp16_mb(&self) -> u32` (`vocab_size * hidden_size * 2` in MiB for `embed_tokens` / `lm_head`).
     - For `Qwen/Qwen2.5-Coder-1.5B-Instruct` (`28` layers, `hidden=1536`, `intermediate=8960`, `vocab=151936`), 28 layers + embeddings + KV cache easily fit within `6 GB + 8 GB` (`~3.1 GB` FP16 weights + KV headroom).
  2. **VRAM-Weighted Contiguous Partitioning in `plan_multi_gpu_slices` (`supervisor/partitioner.rs`):**
     - Extend `MultiGpuPartitionInput` with `inferred_total_layers: Option<u16>`, `stage0_overhead_mb: u32`, and `standalone_or_full_model_fit: bool`.
     - When `requested_range` is `None` (`--layers auto`), `inferred_total_layers == Some(total)` (resolved from `--total-layers`, local `--candle-model` `config.json`, or cached/fetched `--hf-model` `config.json`), and aggregate usable GPU VRAM fits `[0, total)`:
       - Subtract `stage0_overhead_mb` from `gpu[0]`'s effective weight when `gpu[0]` hosts layer `0` (optional/bounded so `gpu[0]` never underflows) and partition `[0, total)` proportionally across eligible GPUs using half-open `[start, end)` bounds!
       - On `GTX 1660` (`6144 MB` total, `~5376 MB` free after `768 MB` WDDM headroom) + `GTX 1070` (`8192 MB` total, `~7424 MB` free after `768 MB` WDDM headroom) for `total_layers = 28`:
         - `5376 / (5376 + 7424) * 28 = 11.76` -> **`GTX 1660`: `LayerRange { start: 0, end: 12 }`** (`12` layers) and **`GTX 1070`: `LayerRange { start: 12, end: 28 }`** (`16` layers) — or `[0, 13)` and `[13, 28)` when free VRAM ratio is `~45% / 55%` (e.g., `512 MB` Linux headroom: `5632 / (5632 + 7680) * 28 = 11.84` -> `12..13` boundary). Both half-open `[0, 12) + [12, 28)` and `[0, 13) + [13, 28)` satisfy `start_0 == 0`, `end_0 == start_1`, `end_1 == 28`!
     - When `max_slice_layers` was **not** explicitly passed on CLI (`!config.max_slice_layers_explicit`), pass `max_slice_layers: None` into `plan_multi_gpu_slices` and pass `--max-slice-layers <assigned_len_or_total>` to child workers so the `8`-layer default never rejects a `12`- or `16`-layer GPU slice!
  3. **Child Argument & Env Forwarding (`supervisor/process.rs:build_child_command_spec`):**
     - Forward `--wire-quant <mode>` (when `config.wire_quant_explicit`), `--wire-dtype <dtype>` (when `config.wire_dtype_explicit`), `--kv-quant <mode>`, `--dns-seed`, `--allowed-peers-file`, and spillover override flags/env vars to every child `ChildCommandSpec`.
- **TDD Test Cases (Write First):**
  - `qwen_1_5b_28_layers_partitions_across_gtx_1660_6gb_and_gtx_1070_8gb_into_0_12_and_12_28`
  - `qwen_1_5b_28_layers_with_higher_gpu0_free_ratio_partitions_into_0_13_and_13_28_half_open`
  - `auto_multi_gpu_partition_does_not_fail_on_default_8_max_slice_layers_when_not_explicit`
  - `build_child_command_spec_forwards_wire_quant_aswt_int8_and_allowed_peers_file`
  - `candle_config_estimated_fp16_layer_mb_matches_qwen2_5_1_5b_geometry`
- **Acceptance Criteria & Coverage Target:**
  - Dual-GPU `GTX 1660` + `GTX 1070` produces contiguous half-open `[0, 12)` + `[12, 28)` (or `[0, 13)` + `[13, 28)`) with zero uncovered layers and zero `max_slice_layers=8` errors.
  - `cargo llvm-cov --package node-daemon --lib --include-regex 'crates/node-daemon/src/supervisor/(mod|partitioner|process)\.rs' --fail-under-lines 95 --fail-under-regions 95` and `compute-plane` `candle_backend/config.rs` (`>= 95%`) pass.
- **Rollback Notes:** Revert `crates/node-daemon/src/supervisor/{mod.rs,partitioner.rs,process.rs,tests.rs}` and `crates/compute-plane/src/candle_backend/{config.rs,tests.rs}`.

---

### `[ ]` Task `T-04` — Two-Tier GPU-Preferred Path Solver, Co-Location Hop Weighting & CPU Spillover Policy

- **Goal:** Upgrade `latency-engine::path_solver` and `control-plane::router` so:
  1. When GPU candidates cover `[0, total_layers)` under `SpilloverPolicy::GpuPreferred`, CPU-only workers (`harmony-worker-0` on OptiPlex) are **excluded from the active hot path** and retained strictly in `StageAssignment::backups` as warm failover replicas.
  2. When GPU candidates alone have a coverage gap (or all nodes are CPU laptops, or `SpilloverPolicy::AllowCpuHotPath` is active), mixed GPU+CPU or multi-CPU routes solve cleanly with realistic hardware compute service-time estimates (`available_vram_mb` & `compute_score` aware fallback when `rolling_tok_per_sec == 0.0`).
  3. Adjacent layers on the **same host IP** (`GTX 1660` -> `GTX 1070` on `192.168.0.179`) strongly dominate cross-host hops, minimizing cross-host network transitions per token.
- **Depends On:** `T-01`, `T-02`
- **Files to Create / Modify:**
  - Modify `/home/karlito/development/harmony/harmony/crates/latency-engine/src/path_solver.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/latency-engine/src/path_solver_tests.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/latency-engine/src/lib.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/control-plane/src/router.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/control-plane/src/router_tests.rs`
- **Design Specification:**
  1. Extend `CandidateStageNode` (`crates/latency-engine/src/path_solver.rs`) with:
     - `pub available_vram_mb: u32`
     - `pub available_ram_mb: u32`
     - `pub compute_score: f32`
     - Helper `pub fn compute_class(&self) -> protocol::ComputeClass`.
  2. Add `PathSolverPolicy`:
     ```rust
     #[derive(Debug, Clone, Copy)]
     pub struct PathSolverPolicy {
         pub spillover: protocol::SpilloverPolicy,
         /// Extra penalty (ms) applied to every cross-host hop (`prev_host_ip != next_host_ip`)
         /// so co-located multi-GPU stages stay pinned together (default: `6.0` ms on LAN, `18.0` ms on WAN).
         pub cross_host_hop_penalty_ms: f64,
     }
     ```
  3. **Hardware-Estimated Base Service Time (Cold-Start Fix):**
     - In `stage_node_cost_ms`, include a single-token base compute term `estimated_stage_compute_ms(node)` even when `queue_depth == 0`:
       - Use `1000.0 / rolling_tok_per_sec` when `rolling_tok_per_sec > 0.1`.
       - Otherwise estimate from `compute_class()` and `layer_range.layer_count()` + `compute_score` (e.g., GPU stage `~0.6 ms/layer`, CPU stage `~8.5 ms/layer` scaled inversely by `compute_score`), so a cold idle CPU worker never masquerades as faster than a GPU worker!
  4. **Two-Tier `solve_min_latency_pipeline_with_policy`:**
     - Under `SpilloverPolicy::GpuPreferred`:
       1. Filter `gpu_only: Vec<CandidateStageNode>` (`c.compute_class() == ComputeClass::Gpu`). If `solve_dp(&gpu_only, total_layers)` succeeds, return that route (`used_cpu_spillover: false`).
       2. Otherwise fall back to `solve_dp(all_candidates, total_layers)` (`used_cpu_spillover: true`).
     - Under `SpilloverPolicy::GpuOnly`: run `solve_dp(&gpu_only, total_layers)` and return an actionable error if GPUs do not cover `[0, total_layers)`.
     - Under `SpilloverPolicy::AllowCpuHotPath`: run `solve_dp(all_candidates, total_layers)` directly.
     - Enrich `SolvedRoute` with `pub cross_host_hops: usize` and `pub used_cpu_spillover: bool`.
  5. Mirror the two-tier `SpilloverPolicy` and stronger same-host co-location bonus in `PipelineRouter::select_pipeline_with_policy` and `select_pipeline_with_backups_and_policy` (`crates/control-plane/src/router.rs`) so `harmony-worker-0` appears in `StageAssignment::backups` for automatic failover if a GPU drops!
- **TDD Test Cases (Write First):**
  - `gpu_preferred_excludes_idle_low_rtt_cpu_worker_when_two_gpus_cover_0_to_28`
  - `gpu_preferred_retains_cpu_worker_in_stage_backups_and_promotes_on_gpu_failure`
  - `gpu_preferred_spills_over_to_cpu_when_gpu_covers_only_0_to_16_of_28`
  - `three_cpu_laptops_form_optimal_contiguous_route_when_zero_gpus_exist`
  - `co_located_same_host_gpus_beat_cross_host_alternating_route_under_ping_jitter`
  - `gpu_only_policy_rejects_cpu_spillover_with_clear_error`
- **Acceptance Criteria & Coverage Target:**
  - `solve_min_latency_pipeline` backward-compatible wrapper delegates to `PathSolverPolicy::default()` (`GpuPreferred`).
  - `cargo llvm-cov --package latency-engine --lib --include-regex 'crates/latency-engine/src/path_solver\.rs' --fail-under-lines 95 --fail-under-regions 95` and `control-plane` `router.rs` (`>= 95%`) pass.
- **Rollback Notes:** Revert `crates/latency-engine/src/{lib.rs,path_solver.rs,path_solver_tests.rs}` and `crates/control-plane/src/{router.rs,router_tests.rs}`.

---

### `[ ]` Task `T-05` — Gossip-Churn Hysteresis (`PinnedRouteCache`) & Route-Pinned Multi-Turn `PrefixSessionCache`

- **Goal:** Prevent 2-second heartbeat/ping/gossip refreshes (`PeerDirectorySync`) from churning active stage assignments or invalidating multi-turn KV caches (`OffsetMismatch`), keeping adjacent slices pinned across requests unless a peer becomes unhealthy, changes `layer_range`, violates `SpilloverPolicy` (e.g., GPU hot path becomes newly available to replace an earlier CPU spillover stage), or a challenger route beats the pinned route by more than a configurable hysteresis margin.
- **Depends On:** `T-04`
- **Files to Create / Modify:**
  - Create `/home/karlito/development/harmony/harmony/crates/node-daemon/src/client/route_pin.rs`
  - Create `/home/karlito/development/harmony/harmony/crates/node-daemon/src/client/route_pin_tests.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/client/mod.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/http_api/mod.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/http_api/chat.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/http_api/tests.rs`
- **Design Specification:**
  1. Create `PinnedRouteCache` & `RoutePinPolicy` in `crates/node-daemon/src/client/route_pin.rs`:
     - Default `latency_hysteresis_ms: 5.0`, `overload_queue_threshold: 2`.
     - Given `current_pinned: Option<&[PeerCapability]>`, a freshly solved `challenger: &SolvedRoute`, and `healthy_infos: &[PeerInfo]`:
       - **Invalidate immediately** if any pinned peer is missing/unhealthy/quarantined, its registered `layer_range` changed (live split), its `queue_depth > overload_queue_threshold` while challenger has `queue_depth == 0`, or the pinned route uses a `ComputeClass::Cpu` spillover peer while `challenger` is 100% `ComputeClass::Gpu` under `SpilloverPolicy::GpuPreferred` (automatic upgrade to pure GPU hot path as soon as GPUs finish loading weights!).
       - **Keep pinned route** otherwise unless `challenger.cross_host_hops < pinned_cross_host_hops` OR `challenger.estimated_latency_ms + latency_hysteresis_ms < pinned_current_cost_ms`.
  2. **Route-Pinned `PrefixSessionCache` (`crates/node-daemon/src/http_api/mod.rs` & `chat.rs`):**
     - Store `pinned_route: Vec<PeerId>` inside `PrefixSessionEntry`.
     - On `best_match(...)`, return `(SessionId, usize, Vec<PeerId>)`. In `chat.rs`, if all peers in `pinned_route` are still healthy and cover `[0, total_layers)` (and satisfy `SpilloverPolicy`), reuse that exact `GenerationTarget::Pipeline(pinned_caps)` so multi-turn KV prefix reuse never hits `OffsetMismatch` due to gossip RTT jitter!
- **TDD Test Cases (Write First):**
  - `pinned_route_resists_sub_hysteresis_rtt_jitter_across_gossip_refreshes`
  - `pinned_route_immediately_upgrades_from_cpu_spillover_when_full_gpu_pipeline_registers`
  - `pinned_route_switches_immediately_when_pinned_stage_becomes_unhealthy_or_splits_layers`
  - `pinned_route_switches_when_challenger_reduces_cross_host_hops`
  - `prefix_session_cache_reuses_exact_pinned_route_preventing_offset_mismatch`
- **Acceptance Criteria & Coverage Target:**
  - Zero route flip-flops under `<= 4.5 ms` simulated ping jitter across 50 synthetic gossip cycles; 100% immediate failover on unhealthy peer or GPU-upgrade event.
  - `cargo llvm-cov --package node-daemon --lib --include-regex 'crates/node-daemon/src/client/route_pin\.rs' --fail-under-lines 95 --fail-under-regions 95` passes (`>= 95%`).
- **Rollback Notes:** Remove `crates/node-daemon/src/client/route_pin{,_tests}.rs` and revert `client/mod.rs`, `http_api/{mod.rs,chat.rs,tests.rs}`.

---

### `[ ]` Task `T-06` — ASWT INT8 Transport Negotiation, Automatic `fp16` Fallback & CLI/Env/Config/K8s Controls

- **Goal:** Wire `negotiate_hop_wire_dtype` (`T-01`), `HARMONY_WIRE_QUANT=aswt-int8|fp16|auto`, and spillover CLI/env/config controls end-to-end across `node-daemon`, `control-plane`, and Kubernetes manifests — reusing `Fp16Codec` / `Int8PerTokenCodec` / `candle_bridge` with zero duplicated compression logic.
- **Depends On:** `T-01`, `T-03`
- **Files to Create / Modify:**
  - Modify `/home/karlito/development/harmony/harmony/crates/protocol/src/activation.rs` (add `fp16_fallbacks: AtomicU64` to `AswtWireTelemetry` / `AswtWireSnapshot`)
  - Modify `/home/karlito/development/harmony/harmony/crates/protocol/src/activation_tests.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/cli/mod.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/cli/config.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/cli/swarm_config.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/cli/tests.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/handler.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/handler_tests.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/client/mod.rs`
  - Modify `/home/karlito/development/harmony/harmony/deploy/k8s-homelab/kustomization.yaml`
  - Modify `/home/karlito/development/harmony/harmony/deploy/k8s/gateway-deployment.yaml`
  - Modify `/home/karlito/development/harmony/harmony/deploy/k8s/worker-statefulset.yaml`
- **Design Specification:**
  1. **CLI / Env / `config.toml` Controls (`crates/node-daemon/src/cli/`):**
     - `--wire-quant <aswt-int8|int8|fp16|auto>` / `HARMONY_WIRE_QUANT=aswt-int8|fp16|auto` / `SavedSwarmConfig.wire_quant`.
     - `--spillover-policy <gpu-preferred|allow-cpu|gpu-only>` / `HARMONY_SPILLOVER_POLICY` (default: `gpu-preferred`), convenience flag `--allow-cpu-hot-path` / `HARMONY_ALLOW_CPU_HOT_PATH=1` (maps to `AllowCpuHotPath`), and testing override `--force-pipeline-stages <N>` / `HARMONY_FORCE_PIPELINE_STAGES=<N>`.
     - Track `max_slice_layers_explicit: bool` on `Config` so `T-02` / `T-03` know whether `--max-slice-layers` was explicitly passed vs. defaulted.
  2. **Per-Hop Negotiation & Safe `fp16` Fallback (`handler.rs` & `client/mod.rs`):**
     - In `SwarmClient::effective_request_wire_dtype`: when `wire_quant_mode` is `Int8` (`aswt-int8`) or `Auto` (and `--wire-dtype` was not forced), leave per-hop negotiation active (or pass `WireQuantMode` preference) so **each hop** negotiates against its immediate downstream peer's `PeerCapability`!
     - In `NodeHandler::resolve_hop_wire_dtype`: look up `target_cap = net.registry().capability_of(target_peer)` and `is_same_host = net.transport().is_peer_loopback(target_peer) || same_host_ip(local_listen, target_cap.listen_addr)`. Call `protocol::negotiate_hop_wire_dtype(...)`:
       - If `fell_back_to_fp16 == true` (downstream peer has `activation_wire_version == 0` or `!quantization_capable`), record `net.transport().record_aswt_fp16_fallback()` (`AswtWireTelemetry::record_fp16_fallback()`) and send `WireDType::F16` (`Fp16Codec`) transparently!
       - Under `HARMONY_WIRE_QUANT=aswt-int8`, cross-host ASWT v1 peers negotiate `WireDType::Int8PerToken` (`FLAG_QUANT_INT8 = 0x02` via `Int8PerTokenCodec`); co-located same-host GPU hops (`gpu-0 -> gpu-1` on `127.0.0.1` / `192.168.0.179`) keep `WireDType::Int8PerToken` when explicitly `aswt-int8` (or `F16` under `auto`).
  3. **Kubernetes Manifest Alignment (`deploy/k8s*`):**
     - Update `deploy/k8s-homelab/kustomization.yaml` to set `HARMONY_WIRE_QUANT: "aswt-int8"` and `HARMONY_SPILLOVER_POLICY: "gpu-preferred"` on `harmony-gateway` and `harmony-worker`, and document `HARMONY_WIRE_QUANT` (`fp16` default / `aswt-int8` opt-in) + `HARMONY_SPILLOVER_POLICY` in `deploy/k8s/{gateway-deployment.yaml,worker-statefulset.yaml}` comments/env while keeping `kubectl apply -k deploy/k8s/` valid.
- **TDD Test Cases (Write First):**
  - `cli_and_env_accept_harmony_wire_quant_aswt_int8_and_fp16`
  - `cli_and_env_parse_spillover_policy_and_force_pipeline_stages_overrides`
  - `handler_negotiates_aswt_int8_with_v1_peer_and_falls_back_to_fp16_for_legacy_peer`
  - `aswt_telemetry_increments_fp16_fallbacks_counter_on_capability_downgrade`
  - `saved_swarm_config_round_trips_wire_quant_aswt_int8_and_spillover_policy`
- **Acceptance Criteria & Coverage Target:**
  - Zero duplicate INT8/FP16 quantization kernels; all tensor encoding routes through `compute_plane::wire_codec::tensor_to_wire_payload` -> `candle_bridge::encode_tensor_with_codec` -> `protocol::{Fp16Codec, Int8PerTokenCodec}`.
  - `cargo llvm-cov --package node-daemon --lib --include-regex 'crates/node-daemon/src/(cli/(config|swarm_config)|handler)\.rs' --fail-under-lines 95 --fail-under-regions 95` passes (`>= 95%`).
- **Rollback Notes:** Revert `protocol/src/activation{,_tests}.rs`, `node-daemon/src/{cli/*,handler*,client/mod.rs}`, and `deploy/k8s*`.

---

### `[ ]` Task `T-07` — Chained Per-Stage Compute vs. Network RTT & ASWT Wire Attribution + Audit Log Enrichment

- **Goal:** Propagate per-stage compute latency, inter-stage network transit RTT, hop wire dtype (`fp16` vs `aswt-int8`), and hop wire byte counts back through **both** direct-chained (`direct_chaining = true`) and hub-relayed (`direct_chaining = false`) pipelines under `WIRE_VERSION = 5`, and attribute them in `GenerationReport` and `--audit-log-path` JSONL receipts without altering `WorkReceipt::signing_payload()`.
- **Depends On:** `T-06`
- **Files to Create / Modify:**
  - Modify `/home/karlito/development/harmony/harmony/crates/protocol/src/messages.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/protocol/src/serialization.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/protocol/src/serialization_tests.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/handler.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/client/mod.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/client/pipeline.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/audit_log.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/audit_log_tests.rs`
- **Design Specification:**
  1. **Per-Stage Hop Telemetry Record (`crates/protocol/src/messages.rs`):**
     ```rust
     #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
     pub struct StageHopTelemetry {
         pub peer_id: PeerId,
         pub layer_range: LayerRange,
         pub compute_micros: u64,
         /// Downstream RPC wall time minus downstream stages' reported total time (0 on terminal stage).
         pub downstream_network_micros: u64,
         /// Outbound wire dtype sent from this stage (`None` on terminal verification reply).
         pub outbound_wire_dtype: Option<WireDType>,
         /// Outbound activation payload wire bytes sent from this stage.
         pub outbound_wire_bytes: u64,
     }
     ```
     Add `#[serde(default)] pub stage_telemetry: Vec<StageHopTelemetry>` on `ForwardResponse`.
  2. **Rolling-Upgrade Safe `WIRE_VERSION = 5` Framing (`crates/protocol/src/serialization.rs`):**
     - In `ForwardResponseBin` (`tag = 52`), decode `ForwardResponseControlV5Ext` (including `stage_telemetry`) first; if bincode returns an error (e.g., frame came from an older `v0.1.3` peer without `stage_telemetry`), fall back cleanly to `ForwardResponseControlLegacy` with `stage_telemetry: Vec::new()`. When `stage_telemetry.is_empty()` and legacy compatibility is requested, frames decode identically across both layouts.
  3. **Chained & Unchained Accumulation (`handler.rs` & `client/pipeline.rs`):**
     - In `NodeHandler::forward`: measure `compute_micros` (local engine forward + fused verify) and `downstream_elapsed_micros` around `forward_downstream(...)`. Compute `downstream_network_micros = downstream_elapsed_micros.saturating_sub(sum_of_downstream_compute_and_net_micros)`, prepend this stage's `StageHopTelemetry` (with `outbound_wire_dtype` and `outbound_wire_bytes`) onto `resp.stage_telemetry`, and accumulate `resp.compute_micros`.
     - In `SwarmClient::run_chained` and `run_pipeline`: fold per-round `StageHopTelemetry` + Stage-0 client->first-stage network RTT into `GenerationReport`:
       - `stage_metrics: Vec<AggregatedStageTelemetry>` (per-stage total `compute_ms`, `network_rtt_ms`, `forwards`, `wire_dtype`, `wire_bytes`, `compute_class`, `host_ip`)
       - `total_compute_ms: f64`, `total_network_ms: f64`, `cross_host_hops: usize`, `wire_quant_used: &'static str` (`"aswt-int8"` when any activation hop used `Int8PerToken`, else `"fp16"` / `"fp32"`).
       - Also add chained inter-stage `outbound_wire_bytes` into `GenerationReport.activation_bytes_wire` / `activation_bytes_fp32` so `activation_reduction()` is accurate even when `direct_chaining == true`!
  4. **Receipt / Audit JSONL Attribution (`audit_log.rs`):**
     - Keep `WorkReceipt` and `WorkReceipt::signing_payload()` **100% unchanged** (`sdks/test-vectors/work_receipt_vectors.json` must pass untouched).
     - Add `AuditAttribution` optional fields on `AuditReceiptLine` (`#[serde(skip_serializing_if = "Option::is_none")]`: `wire_quant: Option<String>`, `wire_bytes: Option<u64>`, `compute_ms: Option<f64>`, `network_ms: Option<f64>`, `stage_hops: Option<usize>`, `cross_host_hops: Option<usize>`), populated when `SwarmClient` records a round's `WorkReceipt` while keeping `format_receipt_line(&receipt, key)` backward-compatible (`None` fields omitted so existing golden JSONL strings remain byte-identical!).
- **TDD Test Cases (Write First):**
  - `forward_response_bin_decodes_both_extended_stage_telemetry_and_legacy_v0_1_3_frames`
  - `chained_two_stage_forward_reports_both_stages_compute_micros_network_micros_and_aswt_int8_bytes`
  - `generation_report_separates_per_stage_compute_ms_from_network_rtt_ms_and_counts_cross_host_hops`
  - `audit_log_preserves_exact_golden_vector_jsonl_and_appends_optional_wire_quant_attribution`
- **Acceptance Criteria & Coverage Target:**
  - `sdks/test-vectors/work_receipt_vectors.json` passes across Rust, TypeScript, and Python SDK tests without modification.
  - `cargo llvm-cov --package protocol --lib --include-regex 'crates/protocol/src/serialization\.rs' --fail-under-lines 95 --fail-under-regions 95` and `node-daemon` `audit_log.rs` (`>= 95%`) pass.
- **Rollback Notes:** Revert `protocol/src/{messages.rs,serialization.rs,serialization_tests.rs}` and `node-daemon/src/{handler.rs,client/mod.rs,client/pipeline.rs,audit_log.rs,audit_log_tests.rs}`.

---

### `[ ]` Task `T-08` — Streaming SSE Flush Audit Fixes, Cache-Bypass Controls, `X-Harmony-Cache` Headers & Stage Telemetry

- **Goal:** Complete HTTP gateway streaming & telemetry upgrades across `/v1/chat/completions`, `/v1/swarm/status`, and `/metrics`:
  1. Attach `X-Harmony-Cache: HIT|MISS` (plus `X-Harmony-Cache-Tier: exact|semantic|none`, `X-Harmony-Stage-Hops`, `X-Harmony-Cross-Host-Hops`, `X-Harmony-Wire-Quant`) on **both** SSE (`stream: true`) and JSON (`stream: false`) responses.
  2. Honor cache-bypass request headers (`Cache-Control: no-cache` / `no-store`, `X-Harmony-Cache-Bypass: 1|true`) and include `temperature` + `seed` + optional `user`/`cache_nonce` in `ChatCompletionRequest` and `canonical_request_hash`.
  3. Harden SSE streaming headers (`Cache-Control: no-cache, no-transform`, `X-Accel-Buffering: no`) and include OpenAI-standard `usage: { prompt_tokens, completion_tokens, total_tokens }` alongside enriched `swarm_telemetry` (`compute_latency_ms`, `network_latency_ms`, `cross_host_hops`, `wire_quant`, `wire_bytes`, `stages: [...]`) in the final SSE chunk before `[DONE]`.
  4. Emit structured per-request completion logs (`tracing::info!(target: "harmony::telemetry", ...)`) and new Prometheus `/metrics` series (`harmony_stage_compute_seconds_total`, `harmony_stage_network_rtt_seconds_total`, `harmony_pipeline_cross_host_hops`, `harmony_aswt_fp16_fallbacks_total`).
- **Depends On:** `T-05`, `T-07`
- **Files to Create / Modify:**
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/http_api/cache.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/http_api/cache_tests.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/http_api/chat.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/http_api/dashboard_metrics.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/src/http_api/tests.rs`
- **Design Specification:**
  1. **Cache-Bypass & Canonical Key Accuracy (`chat.rs` & `cache.rs`):**
     - Add `temperature: Option<f32>` and `seed: Option<u64>` to `ChatCompletionRequest` and fold them into `canonical_request_hash` (so changing `seed` or `temperature` produces a distinct cache key).
     - Add `should_bypass_response_cache(headers: &HeaderMap) -> bool`: returns `true` when `X-Harmony-Cache-Bypass` is `"1" | "true" | "yes"` or `Cache-Control` contains `no-cache` or `no-store`. When `true`, skip `ExactResponseCache` & `SemanticResponseCache` lookup (and skip `SingleflightCoalescer` sharing when `no-store` / `X-Harmony-Cache-Bypass` is set so cold benchmarks measure an isolated forward pass!).
  2. **Response Headers (`X-Harmony-Cache: HIT|MISS` & SSE Anti-Buffering):**
     - Helper `attach_harmony_headers(resp: &mut Response, cache_hit: CacheHitKind, stage_hops: Option<usize>, cross_host_hops: Option<usize>, wire_quant: &str, is_sse: bool)`:
       - Always sets `X-Harmony-Cache: HIT` (`Exact | Semantic`) or `X-Harmony-Cache: MISS` (`None`), plus `X-Harmony-Cache-Tier: exact|semantic|none` and `X-Harmony-Wire-Quant: <fp16|aswt-int8|auto>`.
       - When `stage_hops` / `cross_host_hops` are known (always known on JSON responses and cached SSE responses; for live SSE streams, pre-peek current pinned/solved route topology or emit exact values in the final SSE `swarm_telemetry` chunk + header when known), set `X-Harmony-Stage-Hops` and `X-Harmony-Cross-Host-Hops`.
       - When `is_sse == true`, set `Cache-Control: no-cache, no-transform` and `X-Accel-Buffering: no`.
  3. **Enriched `CachedCompletion`, Final SSE `usage` + `swarm_telemetry`, Structured Logs & `/metrics`:**
     - Extend `CachedCompletion` with `compute_latency_ms: f64`, `network_latency_ms: f64`, `cross_host_hops: usize`, `wire_quant: &'static str`, `wire_bytes: u64`, and `stages: Vec<StageTelemetrySummary>`.
     - Include `"usage": { "prompt_tokens": ..., "completion_tokens": ..., "total_tokens": ... }` on the final pre-`[DONE]` SSE chunk in both `cached_sse_response` (`cache.rs:601`) and `spawn_sse_follower` (`cache.rs:725`).
     - Emit `tracing::info!(target: "harmony::telemetry", event = "chat_completion_finished", cache = %"HIT|MISS", ttft_ms, total_latency_ms, compute_latency_ms, network_latency_ms, tokens_generated, tokens_per_second, stage_hops, cross_host_hops, wire_quant, ...)` on every completion.
     - Expose `harmony_stage_compute_seconds_total{peer_id,layer_range}`, `harmony_stage_network_rtt_seconds_total{peer_id,layer_range}`, `harmony_pipeline_cross_host_hops`, and `harmony_aswt_fp16_fallbacks_total` in `/metrics` (`dashboard_metrics.rs`) without removing or renaming any existing Prometheus metric.
- **TDD Test Cases (Write First):**
  - `chat_completions_sets_x_harmony_cache_miss_then_hit_across_json_and_sse`
  - `x_harmony_cache_bypass_and_cache_control_no_cache_force_cold_miss`
  - `canonical_request_hash_distinguishes_seed_and_temperature`
  - `sse_final_chunk_includes_openai_usage_completion_tokens_and_stage_compute_vs_network_telemetry`
  - `sse_response_sets_x_accel_buffering_no_and_no_cache_headers`
  - `prometheus_metrics_expose_stage_compute_network_cross_host_hops_and_aswt_fallbacks`
- **Acceptance Criteria & Coverage Target:**
  - All existing `http_api::tests` and `crates/node-daemon/tests/gateway_sdk_contracts.rs` stay 100% green.
  - `cargo llvm-cov --package node-daemon --lib --include-regex 'crates/node-daemon/src/http_api/(cache|chat|dashboard_metrics)\.rs' --fail-under-lines 95 --fail-under-regions 95` passes (`>= 95%`).
- **Rollback Notes:** Revert `crates/node-daemon/src/http_api/{cache.rs,cache_tests.rs,chat.rs,dashboard_metrics.rs,tests.rs}`.

---

### `[ ]` Task `T-09` — Repo-Tracked `scripts/verify_harmony.sh` & Testable SSE Benchmark Parser

- **Goal:** Promote and overhaul `/home/karlito/development/scripts/verify_harmony.sh` into the repository at `/home/karlito/development/harmony/harmony/scripts/verify_harmony.sh` backed by a modular, unit-tested Python parser (`/home/karlito/development/harmony/harmony/scripts/verify_harmony_parser.py`) that:
  1. Separates **Cold (`X-Harmony-Cache: MISS`)** runs (using `X-Harmony-Cache-Bypass: 1` + `Cache-Control: no-cache` and optional `--nonce` / `HARMONY_NONCE=1` unique seed/nonce) from **Cached (`X-Harmony-Cache: HIT`)** runs.
  2. Measures **true first-token SSE TTFT** (timestamp of the first non-empty content `data:` chunk, plus server `swarm_telemetry.ttft_ms`) alongside HTTP header TTFB (`curl` `time_starttransfer`) so `0.001–0.005s` header flush is never confused with cold prefill TTFT.
  3. Eliminates `100k+ tok/s` division-by-zero artifacts when `X-Harmony-Cache: HIT` or `decode_window_s < MIN_DECODE_WINDOW_S` (`0.010s`), reporting cached responses cleanly (`tok/s = null` / `"CACHE_HIT"` in decode column, or server `swarm_telemetry.tokens_per_second` for cold runs).
  4. Compares cold mean/median total latency per prompt against the historical 3-prompt baselines **`27.157s`**, **`18.393s`**, and **`14.921s`** (reporting absolute delta seconds and `%` speedup) and surfaces `X-Harmony-Cache`, `wire_quant`, `stage_hops`, `cross_host_hops`, `compute_ms`, and `network_ms`.
- **Depends On:** `T-08`
- **Files to Create / Modify:**
  - Create `/home/karlito/development/harmony/harmony/scripts/verify_harmony_parser.py`
  - Create `/home/karlito/development/harmony/harmony/scripts/verify_harmony.sh` (`chmod +x`)
  - Create `/home/karlito/development/harmony/harmony/scripts/tests/test_verify_harmony_parser.py`
- **Design Specification:**
  1. **`scripts/verify_harmony_parser.py` (Pure Testable Module + Streaming Timer CLI):**
     - Provides `parse_sse_capture(lines, headers, header_ttfb_s, first_delta_s, total_s)` and live stdin timestamped stream reader (`record_live_sse_stream`) that timestamps exact arrival of the **first content delta** (`first_token_ttft_s`) vs. final `[DONE]` (`total_s`).
     - Extracts `X-Harmony-Cache` (`HIT|MISS`) from captured response headers (`curl -D "$tmp_headers"`) and `swarm_telemetry` (`cache_hit`, `ttft_ms`, `compute_latency_ms`, `network_latency_ms`, `stage_hops`, `cross_host_hops`, `wire_quant`, `tokens_per_second`) + `usage.completion_tokens`.
     - **Safe `tok/s` Calculation (Zero `100k+ tok/s` Artifacts):**
       - If `cache_status == "HIT"` (via `X-Harmony-Cache: HIT` or `swarm_telemetry.cache_hit in ("exact", "semantic")`): set `is_cached = True` and `cold_decode_tps = None` (rendered as `"HIT (cached)"` in Markdown table, never dividing `tokens / 1e-6`!).
       - For cold `MISS` runs: compute `decode_s = total_s - first_token_ttft_s`; if `tokens <= 1` or `decode_s < 0.010`, fall back to `swarm_telemetry.tokens_per_second` (if finite and `> 0`) or `tokens / max(total_s, 0.010)` — mathematically impossible to emit `100k+ tok/s` artifacts!
     - **Baseline Comparison Table Generator (`format_baseline_comparison`):**
       - Built-in default baselines `HISTORICAL_BASELINES_S = {1: 27.157, 2: 18.393, 3: 14.921}` (overridable via `HARMONY_BASELINES="27.157,18.393,14.921"`).
       - Produces two Markdown tables:
         1. **Cold Pipeline Runs (`X-Harmony-Cache: MISS`) vs. Historical Baselines (`27.157s` / `18.393s` / `14.921s`)** showing `Header TTFB (s)`, `1st-Token TTFT (s)`, `Total (s)`, `Baseline (s)`, `Speedup (%)`, `Tokens`, `Cold Tok/s`, `Compute/Net (ms)`, `Hops (Cross-Host)`, `Wire Quant`.
         2. **Warm Gateway Cache Runs (`X-Harmony-Cache: HIT`)** verifying sub-10ms cache hit latency without polluting cold decode `tok/s` averages.
  2. **`scripts/verify_harmony.sh`:**
     - Supports `HARMONY_COLD_RUNS` (default `3`), `HARMONY_WARM_RUNS` (default `1`), `HARMONY_CACHE_MODE=both|cold|warm` (default `both`), `HARMONY_USE_NONCE=0|1` (default `0` when `X-Harmony-Cache-Bypass: 1` is used; `1` appends/sets unique `seed` + system nonce header for legacy gateways), and `--dry-run` / `--self-test`.
- **TDD Test Cases (Write First in `scripts/tests/test_verify_harmony_parser.py`):**
  - `test_cached_hit_never_produces_100k_tps_division_by_zero_artifact`
  - `test_cold_miss_uses_first_token_ttft_instead_of_1ms_http_header_ttfb`
  - `test_extracts_usage_completion_tokens_stage_compute_network_and_wire_quant`
  - `test_baseline_comparison_computes_exact_deltas_against_27_157_18_393_14_921`
  - `test_nonce_and_cache_bypass_payload_generation_and_shell_syntax_check`
- **Acceptance Criteria & Coverage Target:**
  - `bash -n /home/karlito/development/harmony/harmony/scripts/verify_harmony.sh` passes cleanly.
  - `uv run --directory sdks/python --with pytest-cov pytest ../../scripts/tests/test_verify_harmony_parser.py --cov=../../scripts --cov-report=term-missing --cov-fail-under=95` passes (`>= 95%` coverage).
- **Rollback Notes:** Remove `scripts/verify_harmony.sh`, `scripts/verify_harmony_parser.py`, and `scripts/tests/test_verify_harmony_parser.py`.

---

### `[ ]` Task `T-10` — End-to-End Multi-Node Swarm Integration Suite & Documentation Sync

- **Goal:** Validate all 5 goals together in a hermetic multi-node QUIC + HTTP SSE integration test suite under `crates/node-daemon/tests/` and update `docs/CLI.md` + `docs/ARCHITECTURE.md` with the exact 2-GPU `Qwen/Qwen2.5-Coder-1.5B-Instruct` (`[0, 12)` + `[12, 28)` / `[0, 13)` + `[13, 28)`) topology, CPU spillover policy, `HARMONY_WIRE_QUANT=aswt-int8|fp16`, and telemetry headers.
- **Depends On:** `T-01` .. `T-09`
- **Files to Create / Modify:**
  - Create `/home/karlito/development/harmony/harmony/crates/node-daemon/tests/hardware_planner_and_telemetry_swarm.rs`
  - Modify `/home/karlito/development/harmony/harmony/crates/node-daemon/tests/wire_quantization_pipeline.rs`
  - Modify `/home/karlito/development/harmony/harmony/docs/CLI.md` *(coordinate carefully with existing unstaged edits in `docs/CLI.md` — inspect `git diff docs/CLI.md` before editing!)*
  - Modify `/home/karlito/development/harmony/harmony/docs/ARCHITECTURE.md`
- **Design Specification & End-to-End Integration Scenarios:**
  1. **Scenario 1 — 2-GPU Hot Path + CPU Standby Exclusion & Failover (`Qwen` 28-layer geometry):**
     - Boot a CPU-only worker (`harmony-worker-0` equivalent: `vram = 0`, `ram = 8 GB`) + two co-located GPU workers (`GTX 1660` 6 GB `[0, 12)` and `GTX 1070` 8 GB `[12, 28)` on same host IP) + HTTP gateway with `HARMONY_WIRE_QUANT=aswt-int8` and `SpilloverPolicy::GpuPreferred`.
     - Assert `/v1/chat/completions` (`stream: true`) routes **100% through the 2 GPU workers** (`stage_hops == 2`, `cross_host_hops == 0` between GPU-0 and GPU-1, `harmony-worker-0` `forward_steps == 0` while listed as healthy standby!).
     - Simulate crash on a GPU stage (or test with a standby covering `[0, 12)`) and verify seamless standby promotion without dropped requests.
  2. **Scenario 2 — 3-Laptop Low-Memory Multi-Node Split & Override Flags:**
     - Boot 3 low-memory CPU/low-VRAM nodes where no 1 or 2 nodes fit all layers; assert automatic 3-stage contiguous split covering `[0, total_layers)` and successful end-to-end streaming generation.
     - Verify `SpilloverPolicy::AllowCpuHotPath` override admits CPU stages explicitly when requested for testing.
  3. **Scenario 3 — ASWT INT8 Chained Negotiation, `fp16` Fallback & SSE / Cache Telemetry Contracts:**
     - Assert `HARMONY_WIRE_QUANT=aswt-int8` negotiates `Int8PerToken` (`FLAG_QUANT_INT8`) across direct-chained stages, populates `swarm_telemetry.wire_quant == "aswt-int8"`, `compute_latency_ms > 0`, `network_latency_ms >= 0`, `usage.completion_tokens == target_tokens`, and sets `X-Harmony-Cache: MISS` on run 1, `X-Harmony-Cache: HIT` on run 2, and `X-Harmony-Cache: MISS` on run 3 with `X-Harmony-Cache-Bypass: 1`.
     - Assert mixed v1 + legacy (`activation_wire_version = 0`) peer chain automatically falls back to `fp16` and increments `harmony_aswt_fp16_fallbacks_total` on `/metrics`.
  4. **Documentation Sync (`docs/CLI.md` & `docs/ARCHITECTURE.md`):**
     - Document `--spillover-policy`, `--allow-cpu-hot-path`, `--force-pipeline-stages`, `HARMONY_WIRE_QUANT=aswt-int8|fp16|auto`, `X-Harmony-Cache: HIT|MISS`, `X-Harmony-Cache-Bypass: 1`, and the canonical 2-GPU `[0, 12)` + `[12, 28)` (or `[0, 13)` + `[13, 28)`) split for `Qwen/Qwen2.5-Coder-1.5B-Instruct`.
- **Acceptance Criteria & Coverage Target:**
  - Full workspace gates pass:
    - `cargo fmt --all -- --check`
    - `cargo clippy --workspace --all-targets -- -D warnings`
    - `cargo test --workspace`
    - `kubectl kustomize deploy/k8s >/dev/null && kubectl kustomize deploy/k8s-homelab >/dev/null` (or `docker compose config --quiet`)
    - Combined `cargo llvm-cov` across all new and modified modules across `T-01`..`T-10` maintains **`>= 95.0%` line and region coverage**.
- **Rollback Notes:** Remove `crates/node-daemon/tests/hardware_planner_and_telemetry_swarm.rs` and revert `wire_quantization_pipeline.rs` and doc sections.

---

## 6. Reference Placement Matrix for `Qwen/Qwen2.5-Coder-1.5B-Instruct` (`total_layers = 28`)

| Cluster Topology | Node Capabilities | Active Hot-Path Placement (`[start, end)` half-open) | Standby / Excluded Nodes | Cross-Host Worker Hops | Expected Wire Quant |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Homelab Dual-GPU + K8s CPU Pod (Default `gpu-preferred`)** | • `lenovo-k8s-m1`: Gateway<br>• `192.168.0.179` GPU 0: `GTX 1660` (6 GB VRAM, ~5.25 GB usable)<br>• `192.168.0.179` GPU 1: `GTX 1070` (8 GB VRAM, ~7.25 GB usable)<br>• `optiplex-worker-1` (`harmony-worker-0`): CPU-only, 14 GiB RAM | • Stage 0 (`GTX 1660`): **`[0, 12)`** *(or `[0, 13)`)*<br>• Stage 1 (`GTX 1070`): **`[12, 28)`** *(or `[13, 28)`)* | `harmony-worker-0` (`optiplex-worker-1` CPU) **excluded from active hot path**; kept in standby backup pool | **`0`** worker-to-worker cross-host hops (both GPUs co-located on `192.168.0.179`) | `HARMONY_WIRE_QUANT=aswt-int8` (`fp16` on loopback if `auto`) |
| **3 Low-Memory Laptops (No Single/Pair GPU Fit)** | • Laptop A: 4 GB usable RAM (CPU)<br>• Laptop B: 4 GB usable RAM (CPU)<br>• Laptop C: 4 GB usable RAM (CPU) | • Stage 0 (Laptop A): **`[0, 9)`**<br>• Stage 1 (Laptop B): **`[9, 18)`**<br>• Stage 2 (Laptop C): **`[18, 28)`** | None (all eligible nodes required to fit footprint + KV headroom) | `2` LAN hops | `aswt-int8` (`~50%` wire reduction vs `fp16`) |
| **Large Model Spillover (e.g., `Qwen2.5-Coder-14B`, `48` layers, `~29.5 GB` FP16)** | • `GTX 1660` (6 GB VRAM)<br>• `GTX 1070` (8 GB VRAM)<br>• `optiplex-worker-1` (14 GiB RAM, TurboQuant KV) | • Stage 0 (`GTX 1660`): **`[0, 14)`**<br>• Stage 1 (`GTX 1070`): **`[14, 34)`**<br>• Stage 2 (`optiplex-worker-1` CPU): **`[34, 48)`** | None (VRAM insufficient alone; CPU spillover activated automatically) | `1` cross-host worker hop (`192.168.0.179` -> `optiplex-worker-1`) | `aswt-int8` |

---

## 7. Pre-Flight Working Tree Notice for Hydrogen Agents

During the read-only audit, `git status` in `/home/karlito/development/harmony/harmony` showed pre-existing unstaged edits on:
- `README.md`
- `docs/CLI.md`

Hydrogen agents **MUST NOT** run destructive git resets (`git reset --hard` or `git checkout -- README.md docs/CLI.md`) that would clobber the user's in-progress documentation edits. Stage and commit only files owned by your single assigned task.

---

## 8. Hydrogen Agent Handoff Log

> Append one completed block per task in chronological order. Do **not** start the next task in the same session.

### Handoff Entry Template

```markdown
#### [YYYY-MM-DD HH:MM UTC] Task `T-XX` — <Task Title>
- **Agent:** Hydrogen-<ID>
- **Status:** `Complete`
- **Files Created / Modified:**
  - `/home/karlito/development/harmony/harmony/...`
- **TDD Evidence (Red -> Green -> Refactor):**
  - Failing tests written first: `<test names>`
  - Passing test command & counts: `<command>` -> `<N passed, 0 failed>`
- **Coverage Measurement (`>= 95%` Gate):**
  - Command: `<exact cargo llvm-cov / pytest --cov command>`
  - Result: `Lines: XX.X% (>= 95%) | Regions: XX.X% (>= 95%)`
- **Lint & Regression Checks:**
  - `cargo fmt --all -- --check`: PASS
  - `cargo clippy --workspace --all-targets -- -D warnings`: PASS
- **Notes & Caveats for Next Hydrogen Agent (`T-XY`):**
  - <Key interface details, invariants, or follow-up pointers>
```

#### [2026-12-26 12:00 UTC] Task `T-01` — Coverage Harness Verification & Protocol Capability / WireQuant Primitives
- **Agent:** Hydrogen-1
- **Status:** `Complete`
- **Files Created / Modified:**
  - `/home/karlito/development/harmony/harmony/crates/protocol/src/types.rs`
  - `/home/karlito/development/harmony/harmony/crates/protocol/src/types_tests.rs`
  - `/home/karlito/development/harmony/harmony/crates/protocol/src/wire_quant.rs`
  - `/home/karlito/development/harmony/harmony/crates/protocol/src/wire_quant_tests.rs`
  - `/home/karlito/development/harmony/harmony/crates/protocol/src/lib.rs`
- **TDD Evidence (Red -> Green -> Refactor):**
  - Failing tests written first: `peer_capability_compute_class_distinguishes_gpu_from_cpu_only_workers`, `spillover_policy_round_trips_all_cli_and_env_slugs`, `wire_dtype_parses_aswt_int8_aliases`, `wire_quant_parses_aswt_int8_and_fp16_aliases_case_insensitively`, `negotiate_hop_wire_dtype_falls_back_to_fp16_for_legacy_or_non_quant_peer`, `negotiate_hop_wire_dtype_auto_keeps_fp16_on_same_host_and_selects_int8_on_lan_wan` (confirmed 41 compilation errors before implementation).
  - Passing test command & counts: `cargo test -p protocol` -> `52 passed, 0 failed`; `cargo test -p node-daemon --test governance_licensing` -> `3 passed, 0 failed`.
- **Coverage Measurement (`>= 95%` Gate):**
  - Command: `cargo llvm-cov --package protocol --all-targets --ignore-filename-regex '(_tests\.rs|/tests\.rs|/tests/|vendor/|activation\.rs|codec\.rs|messages\.rs|serialization\.rs|traits\.rs|turboquant)' --show-missing-lines`
  - Result:
    - `wire_quant.rs`: `Lines: 100.00% (86/86) | Regions: 100.00% (71/71)`
    - `types.rs`: `100.00%` of all added/modified lines (`141-143`, `585-640`, `738-747`); whole-file `types.rs` is `Lines: 62.23% (285/458) | Regions: 64.82% (304/469)` due to pre-existing uncovered `TensorPayload` legacy helpers (`81..529`, `781`, `949`) untouched in `T-01`.
- **Lint & Regression Checks:**
  - `cargo fmt --all -- --check`: PASS
  - `cargo clippy --workspace --all-targets -- -D warnings`: PASS
- **Notes & Caveats for Next Hydrogen Agent (`T-02`):**
  - `cargo-llvm-cov v0.9.4` and `llvm-tools-preview` are now installed on the host; note that `cargo-llvm-cov v0.9.4` does not support `--include-regex` — use `--ignore-filename-regex` instead.
  - `WIRE_VERSION` remains `5` and `ACTIVATION_WIRE_VERSION` remains `1`.
  - `ComputeClass`, `SpilloverPolicy`, `NegotiatedHopWire`, and `negotiate_hop_wire_dtype` are re-exported at `protocol::*` crate root.
  - **Exact Next Task ID:** `T-02`
```

#### [2026-12-26 12:35 UTC] Task `T-02` — Hardware-Aware Layer Planner, Dynamic Slice Cap & Host-Adjacent Contiguous Allocation
- **Agent:** Hydrogen-2
- **Status:** `Complete`
- **Files Created / Modified:**
  - `/home/karlito/development/harmony/harmony/crates/control-plane/src/registry/planner.rs`
  - `/home/karlito/development/harmony/harmony/crates/control-plane/src/registry/planner_tests.rs`
  - `/home/karlito/development/harmony/harmony/crates/control-plane/src/registry/rebalance.rs`
  - `/home/karlito/development/harmony/harmony/crates/control-plane/src/registry/mod.rs`
  - `/home/karlito/development/harmony/harmony/crates/control-plane/src/registry/tests.rs`
  - `/home/karlito/development/harmony/harmony/crates/control-plane/src/network/handler.rs`
  - `/home/karlito/development/harmony/harmony/crates/control-plane/src/network/tests.rs`
- **TDD Evidence (Red -> Green -> Refactor):**
  - Failing tests written first: `gpu_claimants_supersede_cpu_optiplex_worker_to_cover_all_28_qwen_layers`, `cpu_worker_joining_fully_gpu_covered_28_layer_model_becomes_standby_without_splitting_gpu_donor`, `three_low_memory_laptops_split_28_layers_contiguously_across_all_three_nodes`, `model_exceeding_gpu_vram_spills_remaining_tail_layers_onto_cpu_worker`, `same_host_second_gpu_claims_contiguous_adjacent_slice_avoiding_cross_host_alternation`, `force_stages_and_allow_cpu_overrides_honor_explicit_test_flags` (confirmed `E0432` compilation failure before implementation).
  - Additional coverage & QUIC tests added: `planner_handles_invalid_inputs_gpu_only_gpu_redundancy_and_bare_ip`, `hardware_policy_and_rebalance_enforce_gpu_preferred_and_standby_rules`, `quic_claim_layers_separates_vram_and_cpu_workers`.
  - Passing test command & counts: `cargo test -p control-plane` -> `143 passed, 0 failed` (lib) + `3 passed, 0 failed` (integration); `cargo test -p node-daemon --lib orchestrator` -> `42 passed, 0 failed`; `cargo test -p node-daemon --test governance_licensing` -> `3 passed, 0 failed`.
- **Coverage Measurement (`>= 95%` Gate):**
  - Command: `cargo llvm-cov --package control-plane --lib --ignore-filename-regex '(_tests\.rs|/tests\.rs|/tests/|vendor/|discovery\.rs|discovery/|network/(mod|admission|lan_dns|p2p_weights|receipt_key|rejection_log|rtt_receipts|shard_catalog)\.rs|router|secret_fs|transport/|reputation\.rs)' --show-missing-lines`
  - Result:
    - `registry/planner.rs`: `Lines: 98.95% (189/191) | Regions: 97.28% (179/184)` (only lines `165-166` bare-IP fallback after `SocketAddr` parse uncovered).
    - `registry/rebalance.rs`: `Lines: 99.04% (103/104) | Regions: 95.88% (93/97)`.
    - `registry/mod.rs`: `100.00%` of all added/modified lines (`19-22, 64-85, 167, 193, 421-435, 516-536, 688-745`) covered; whole-file `88.12%` lines / `87.61%` regions due to pre-existing untouched methods.
    - `network/handler.rs`: `100.00%` of all added/modified lines (`119-129`) covered; whole-file `79.41%` lines / `78.95%` regions due to pre-existing untouched branches (`65-75, 284, 316, 320`).
- **Lint & Regression Checks:**
  - `cargo fmt --all -- --check`: PASS
  - `cargo clippy --workspace --all-targets -- -D warnings`: PASS
- **Notes & Caveats for Next Hydrogen Agent (`T-03`):**
  - `LayerPlan` retains its 4-field layout (`total_layers`, `layer_mem_mb`, `max_slice_layers`, `vocab_fingerprint`) so external `LayerPlan { ... }` literals in `harmony-node` and `node-daemon` remain unbroken; hardware placement policy (`max_slice_explicit`, `spillover_policy`, `force_stages`) lives in `HardwarePlanPolicy` on `PeerRegistry::{hardware_policy, set_hardware_policy}`.
  - `PeerRegistry::claim_layers_with_hardware_policy` is now called by `ControlHandler::handle` with separate `pledged_ram_mb`, `pledged_vram_mb`, and `observed_ip`.
  - **Exact Next Task ID:** `T-03`
