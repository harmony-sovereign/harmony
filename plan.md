# Low-Latency Wire Protocol, Activation Quantization & QUIC/UDP Tuning Blueprint

> **Overall Status:** ALL PHASES COMPLETED

## 1. Current Hot-Path Audit

### 1.1 Activation Serialization & Tensor Conversion Hot Path

1. **Wire Tensor Representation (`crates/protocol/src/types.rs:50-214`)**:
   - The codebase uses `protocol::types::TensorPayload` (no `TensorData` struct exists) containing `shape: Vec<u32>`, `dtype: DataType` (`Fp32`, `Fp16`, `Int8 { block_size: u16 }`, `Int4 { block_size: u16 }`, `TokenIds`, `HadamardInt4 { block_size: u16 }`), `data: Vec<u8>`, `scale_factors: Option<Vec<f32>>`, and `sequence_offset: u32`.
   - `TensorPayload::from_f32` (`types.rs:122-130`) and `TensorPayload::from_f16` (`types.rs:153-159`) iterate scalar-by-scalar into a newly allocated `Vec<u8>`.
   - `TensorPayload::to_f32` (`types.rs:133-150`) and `TensorPayload::to_f16_as_f32` (`types.rs:162-179`) allocate a fresh `Vec<f32>` on every decode.
2. **Engine Output / Input Copies (`crates/compute-plane/src/candle_backend/kv_state.rs:446-455, 550-565`)**:
   - **Decode into `CandleSliceBackend`** (`kv_state.rs:453-454`): only accepts `(None, DataType::Fp32)`, calling `payload.to_f32()` (allocating `Vec<f32>`) followed by `Tensor::from_vec(...)`.
   - **Encode out of `CandleSliceBackend`** (`kv_state.rs:556-563`): calls `x.flatten_all()?.to_vec1::<f32>()?` (allocating `Vec<f32>`) followed by `TensorPayload::from_f32(...)` (allocating `Vec<u8>`).
3. **Worker Dequantize / Requantize Hop (`crates/node-daemon/src/handler.rs:297-344`, `crates/latency-engine/src/quantizer.rs:106-283`)**:
   - `NodeHandler::to_engine_input` (`handler.rs:297-313`) offloads `ActivationQuantizer::dequantize_payload` to `spawn_blocking`, allocating an intermediate `Vec<f32>` and re-packing into an `Fp32` `TensorPayload` (`Vec<u8>`) before `CandleSliceBackend` unpacks it back to `Vec<f32>` again.
   - `NodeHandler::to_wire` (`handler.rs:318-344`) offloads `quantizer.quantize_payload_fp16` / `quantizer.quantize_adaptive` to `spawn_blocking`, unpacking `Fp32` `Vec<u8>` -> `Vec<f32>` and re-encoding into `Fp16`/`Int8`/`HadamardInt4` `Vec<u8>`.
4. **RPC Wire Framing (`crates/protocol/src/serialization.rs:60-223`)**:
   - `encode_frame_bytes(msg: &Message)` runs two `bincode` passes (`codec().serialized_size(m)` + `codec().serialize_into(...)`) over `Message::ForwardRequest` (tag `16`), `Message::ForwardResponse` (tag `17`), and `Message::VerifyBatchRequest` (tag `18`), copying `TensorPayload.data: Vec<u8>` into a monolithic `BytesMut` buffer.
   - On receipt, `read_framed_body` (`crates/control-plane/src/transport/mod.rs:182-193`) allocates `vec![0u8; body_len]`, and `decode_frame_body` (`serialization.rs:146-204`) deserializes via `bincode`, allocating another `Vec<u8>` for `TensorPayload.data`.

### 1.2 QUIC Stream Send/Receive Paths (`quinn`)

- **Transport Core (`crates/control-plane/src/transport/mod.rs`)**:
  - **Outbound**: `QuicTransport::request` / `QuicTransport::request_with_timeout` (`mod.rs:588-638`) encodes via `encode_frame_bytes(msg)` and calls `QuicTransport::exchange_once` (`mod.rs:640-687`), reusing a warm `(quinn::SendStream, quinn::RecvStream)` from `PeerLink.idle_streams` (`MAX_POOLED_STREAMS_PER_PEER = 16`) or opening one with `conn.open_bi().await`, writing with `send.write_all(frame).await`, and reading the response via `read_framed_body(&mut recv).await`.
  - **Inbound**: `Shared::serve_connection` (`mod.rs:266-292`) accepts streams via `conn.accept_bi().await` and spawns `Shared::serve_stream` (`mod.rs:294-337`), which loops on `read_framed_body(&mut recv)` -> `decode_frame_body(&body)` -> `self.handler.handle(peer, request)` -> `encode_frame_bytes(&response)` -> `send.write_all(&frame).await`.
- **Pipeline Dispatch Modes**:
  1. **Chained forward (`--direct-chaining=true`)**:
     - Client entry: `SwarmClient::run_chained` (`crates/node-daemon/src/client/pipeline.rs:365-476`) populates `ForwardRequest.remaining_hops: Vec<PipelineHop>` and dispatches to Stage 0 via `call_stage_within` (`crates/node-daemon/src/client/mod.rs:413-434`).
     - Stage-to-stage relay: `NodeHandler::forward` (`crates/node-daemon/src/handler.rs:346-647`) runs the local slice, compresses via `to_wire`, and relays to `remaining_hops[0]` in `NodeHandler::forward_downstream` (`handler.rs:658-746`) via `net.transport().request_with_timeout(...)`.
  2. **Wavefront prefill (`!chained && route.len() > 1 && chunk_ranges.len() > 1`)**:
     - `SwarmClient::prefill` (`crates/node-daemon/src/client/pipeline.rs:537-649`) computes diagonal micro-batch schedules via `AsyncPrefillScheduler::plan_wavefront_steps` (`crates/latency-engine/src/prefill.rs:40-72`) and spawns concurrent per-stage `ForwardRequest` RPCs in a `tokio::task::JoinSet` calling `call_stage_within`.
  3. **Single-stage / hub-relayed `forward` & decoupled `verify`**:
     - `SwarmClient::run_pipeline` (`crates/node-daemon/src/client/pipeline.rs:187-360`) iterates `route.iter().enumerate()` (including `SkippedLayerKvBuffer::prepare_stage_input` catch-up on early exit) and invokes `call_stage_within` per hop.
     - Decoupled verification (`--fused-verify=false`) in `SwarmClient::round` (`pipeline.rs:1128-1174`) sends `Message::VerifyBatchRequest` via `call_stage_within`.

### 1.3 `quinn::Endpoint` & `quinn::TransportConfig` Construction

- **`QuicTransport::bind` (`crates/control-plane/src/transport/mod.rs:372-448`)**:
  - Binds via `std::net::UdpSocket::bind(listen)` (`mod.rs:379`) without `socket2` buffer sizing (`SO_RCVBUF` / `SO_SNDBUF` left at OS defaults) or Linux `SO_BUSY_POLL`.
  - Wraps the socket via `runtime.wrap_udp_socket(udp)` inside `FaultySocket` (`crates/control-plane/src/transport/sim.rs:55-101`).
  - Constructs the endpoint via `quinn::Endpoint::new_with_abstract_socket(quinn::EndpointConfig::default(), Some(identity.server), socket, runtime)` (`mod.rs:388-394`). Note: `quinn::EndpointConfig::default()` caps `max_udp_payload_size` at `1452` bytes.
- **`tls::build_identity` (`crates/control-plane/src/transport/tls.rs:170-232`)**:
  - Builds `quinn::TransportConfig::default()` (`tls.rs:196`) from `control_plane::TransportConfig` (`transport/mod.rs:80-151`):
    - `stream_receive_window_bytes`: `8 MiB` (`8 * 1024 * 1024`)
    - `connection_receive_window_bytes`: `32 MiB` (`32 * 1024 * 1024`)
    - `send_window_bytes`: `32 MiB` (`32 * 1024 * 1024`)
    - `initial_rtt`: currently **`40 ms`** (`Duration::from_millis(40)` at `transport/mod.rs:133`)
    - `mtu_discovery_config`: **unset** (defaults to `1452` upper bound; never probes `MTU 9000` Jumbo frames)
    - `enable_bbr`: `true` (`quinn::congestion::BbrConfig::default()`)

### 1.4 Workspace & Crate Dependency Audit (`Cargo.toml` vs `Cargo.lock`)

| Crate | In `[workspace.dependencies]`? | Currently in Crate `Cargo.toml`s | Transitive in `Cargo.lock`? | Plan Action (Zero Unused-Dep Warnings) |
| :--- | :--- | :--- | :--- | :--- |
| `candle-core` | **Yes** (`0.11`, `Cargo.toml:46`) | `compute-plane` (`[dependencies]`), `node-daemon` (`[dev-dependencies]`) | Yes (`0.11.1`) | Keep as-is (forbidden in `protocol` & `control-plane`). |
| `socket2` | **Yes** (`0.5`, `features = ["all"]`, `Cargo.toml:50`) | `control-plane` (`[dependencies]`, used in `network/lan_dns.rs:86`) | Yes (`0.5.10`) | Reuse existing `socket2` in `control-plane`; do **not** add to `node-daemon`. |
| `bytes` | **Yes** (`1.12`, `features = ["serde"]`, `Cargo.toml:55`) | `protocol`, `control-plane`, `compute-plane`, `node-daemon` | Yes (`1.12.x`) | Reuse existing `bytes::Bytes` / `BytesMut` across all four crates. |
| `half` | **No** | None | Yes (`2.7.1` via `candle-core`) | Add `half = { version = "2.7", default-features = false, features = ["std", "bytemuck"] }` to `[workspace.dependencies]`; add **only** to `protocol` and `compute-plane`. |
| `bytemuck` | **No** | None | Yes (`1.25.2` via `candle-core`) | Add `bytemuck = { version = "1.25" }` to `[workspace.dependencies]`; add **only** to `protocol` and `compute-plane`. |
| `libc` | **No** | None | Yes (`0.2.191`) | Add `libc = "0.2"` to `[workspace.dependencies]`; add **only** under `[target.'cfg(target_os = "linux")'.dependencies]` in `crates/control-plane/Cargo.toml` so Windows (`win32`) and macOS never compile an unused `libc` dependency. |

*(License check: `half`, `bytemuck`, and `libc` are dual `MIT OR Apache-2.0`, preserving `Apache-2.0` compatibility for `protocol`, `control-plane`, and `harmony-node`.)*

---

## 2. Zero-Copy Binary Activation Framing (`crates/protocol/`)

### 2.1 Fixed-Size 40-Byte Little-Endian Activation Header (`crates/protocol/src/activation.rs`)

Create `crates/protocol/src/activation.rs` (unit tests in `crates/protocol/src/activation_tests.rs`) defining `ActivationHeader` (`ACTIVATION_HEADER_BYTES = 40`) with natural alignment and explicit little-endian encoding:

```text
Offset  Size  Field        Type       Description
------  ----  -----------  ---------  ---------------------------------------------------------------
0..4    4 B   magic        [u8; 4]    *b"ASWT" ([0x41, 0x53, 0x57, 0x54] — Harmony Sovereign Wire Tensor)
4       1 B   version      u8         ACTIVATION_WIRE_VERSION = 1
5       1 B   dtype        u8         WireTensorDType tag:
                                        0 = F32, 1 = F16, 2 = Bf16, 3 = Int8PerToken,
                                        4 = TokenIds, 5 = Int8Block, 6 = HadamardInt4
6       1 B   ndim         u8         Active tensor rank in 0..=4 (0 = empty discard/verified payload)
7       1 B   flags        u8         Reserved flags byte (must be 0 in v1; keeps 8-byte alignment)
8..16   8 B   session_id   u64 (LE)   SessionId.0 in little-endian
16..20  4 B   seq_pos      u32 (LE)   SequenceOffset.0 / TensorPayload.sequence_offset in LE
20..36  16 B  shape        [u32; 4]   4 x u32 (LE); dims[0..ndim] active, dims[ndim..4] = 0
36..40  4 B   payload_len  u32 (LE)   Exact byte length of contiguous raw payload following byte 40
------  ----
Total:  40 bytes fixed header + `payload_len` raw contiguous tensor bytes
```

- **Bounds & Invariant Checks Before Allocation**:
  1. `magic == *b"ASWT"`
  2. `version == ACTIVATION_WIRE_VERSION` (`1`)
  3. `flags == 0`
  4. `dtype` maps to a valid `WireTensorDType`
  5. `ndim <= 4` and unused trailing `shape[ndim as usize..4]` slots are `0`
  6. Checked `usize` product of `shape[..ndim as usize]` matches `expected_payload_len(dtype, &shape[..ndim]) == payload_len as usize` and `payload_len as usize <= MAX_FRAME_LEN - ACTIVATION_HEADER_BYTES`.

### 2.2 Zero-Copy `Bytes` Backing & Scatter/Gather QUIC Framing

1. **Migrate `TensorPayload.data` from `Vec<u8>` to `bytes::Bytes` (`crates/protocol/src/types.rs:92, 102`)**:
   - Change `pub data: Bytes` and `TensorPayload::new(shape: Vec<u32>, dtype: DataType, data: impl Into<Bytes>) -> Self`.
   - Because `Bytes` implements `Deref<Target = [u8]>` and `From<Vec<u8>>` (with `serde` feature already enabled in workspace `Cargo.toml`), all existing slice/len/iteration callsites compile unchanged while `TensorPayload::clone()` drops from an $O(N)$ heap copy to an $O(1)$ atomic refcount bump.
   - Add zero-copy owner wrapper on little-endian targets (`#[cfg(target_endian = "little")]`): `Bytes::from_owner(...)` wrapping `Vec<f32>` / `Vec<half::f16>` / `Vec<half::bf16>` via `bytemuck::cast_slice` so converting owned typed buffers into `TensorPayload` performs **zero allocations and zero memcpys**.

2. **Detached Control + Raw Binary Activation Frame on QUIC Streams (`crates/protocol/src/serialization.rs` & `crates/control-plane/src/transport/mod.rs`)**:
   - Keep `WIRE_VERSION = 5` and add dedicated hot-path message tags in `MessageType` (`crates/protocol/src/messages.rs:535`):
     - `ForwardRequestBin = 51`
     - `ForwardResponseBin = 52`
     - `VerifyBatchRequestBin = 53`
   - Frame body layout for `51..=53`:

     ```text
     [ len: u32 BE ]
     [ WIRE_VERSION (5): u8 ][ tag (51|52|53): u8 ][ ctrl_len: u32 LE ]
     [ compact bincode control metadata (no tensor bytes; < 96 B typical) ]
     [ 40-byte LE ActivationHeader ("ASWT", v1, dtype, ndim, session_id, seq_pos, shape, payload_len) ]
     [ raw contiguous tensor payload (payload_len bytes — untouched by bincode) ]
     ```

   - **Zero-copy write path (`encode_frame_chunks(msg: &Message) -> Result<Vec<Bytes>>` + `quinn::SendStream::write_all_chunks`)**.
   - **Zero-copy read path (`read_framed_body_bytes` + `decode_frame_body_bytes(body: Bytes)`)**.

### 2.3 Backward-Compatibility & Fail-Fast Version Checks

- Outer `WIRE_VERSION` mismatch, un-upgraded v5 peer tag `51..=53` rejection, inner `ActivationHeader` magic/version fail-fast, and `#[serde(default)] pub activation_wire_version: u8` on `PeerCapability`.

---

## 3. Wire-Level Activation Quantization (`crates/protocol/` & `crates/compute-plane/`)

### 3.1 `WireDType` & `DataType` Extensions (`crates/protocol/src/types.rs`)

- Extend `protocol::DataType` with `Bf16` (`size_in_bytes(n) = n * 2`) and `Int8PerToken` (`wire_bytes` = `rows * 4 + n`).
- Add `WireDType` (`F32 = 0`, `#[default] F16 = 1`, `Bf16 = 2`, `Int8PerToken = 3`).

### 3.2 Encode/Decode Math & Zero-`Vec<f32>` Tensor Conversion Paths

- Create `crates/compute-plane/src/wire_codec.rs` (unit tests in `crates/compute-plane/src/wire_codec_tests.rs`) paired with pure-byte codecs in `crates/protocol/src/activation.rs`:
  - `F32`, `F16` (`±65504.0` clamp), `Bf16`, `Int8PerToken` (`[scales: T x f32 LE][quants: (T * H) x i8]`).
  - Extend `ActivationQuantizer::dequantize_payload` in `crates/latency-engine/src/quantizer.rs` for `DataType::Bf16` and `DataType::Int8PerToken`.

### 3.3 End-to-End Propagation of `--wire-dtype <f16|bf16|int8|f32>` (`HARMONY_WIRE_DTYPE`)

- CLI & Env parsing (`cli.rs`, `cli_config.rs`), `ClientConfig`, `InputSpec`, `ForwardRequest.wire_dtype`, `NodeHandler` direct decode/encode & downstream relay.

---

## 4. QUIC & UDP Socket Tuning (`crates/control-plane/` & `crates/node-daemon/`)

### 4.1 Cross-Platform `socket2` UDP Socket Builder (`crates/control-plane/src/transport/socket.rs`)

- `16 MiB` `SO_RCVBUF` / `SO_SNDBUF` with progressive fallback `[8 MiB, 4 MiB, 2 MiB, 1 MiB]` and once-per-process capped-buffer warning.
- Linux-only `SO_BUSY_POLL` (`#[cfg(target_os = "linux")]`) wired to `--udp-busy-poll-us` (default `50`), silently ignoring `EPERM`/`EACCES`.

### 4.2 `quinn::TransportConfig` & `quinn::EndpointConfig` Tuning (`crates/control-plane/src/transport/{mod.rs,tls.rs}`)

- `initial_rtt = 10ms`
- `MTU 9000` DPLPMTUD (`MtuDiscoveryConfig::upper_bound(9000)` + `EndpointConfig::max_udp_payload_size(9000)`)
- Flow-control windows (`>= 8 MiB`: `stream_receive_window = 8 MiB`, `receive_window = 32 MiB`, `send_window = 32 MiB`)

---

## 5. Bare-Metal Host Sysctl Script (`deploy/scripts/tune-host-network.sh`)

- Executable, idempotent `/etc/sysctl.d/99-harmony-quic.conf` writer & `sysctl` applier supporting `--dry-run`, `--no-persist`, and `--iface <IFACE> --mtu <9000>`.

---

## 6. Ordered TDD Execution Checklist

### Phase 1: Workspace Dependencies & `crates/protocol` Binary Activation Framing `[COMPLETED]`

- [x] Update `Cargo.toml` `[workspace.dependencies]` with `half`, `bytemuck`, and `libc`, and add workspace deps to `crates/protocol/Cargo.toml`, `crates/compute-plane/Cargo.toml`, and Linux-only `libc` to `crates/control-plane/Cargo.toml`.
- [x] **RED:** Write failing tests in `crates/protocol/src/activation_tests.rs` & `crates/protocol/src/serialization_tests.rs` covering 40-byte `ActivationHeader` layout, fail-fast magic/version/bounds errors, `WireDType::{F32, F16, Bf16, Int8PerToken}` accuracy/clamping/zero-row/size invariants, and zero-copy `ForwardRequestBin` (`51`), `ForwardResponseBin` (`52`), and `VerifyBatchRequestBin` (`53`) framing.
- [x] **GREEN:** Migrate `TensorPayload.data` to `bytes::Bytes`, add `DataType::{Bf16, Int8PerToken}` + `WireDType` + `PeerCapability.activation_wire_version`, implement `crates/protocol/src/activation.rs`, and implement `encode_frame_chunks` / `decode_frame_body_bytes` in `crates/protocol/src/serialization.rs`.
- [x] **GATE:** Pass `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test -p protocol`.

### Phase 2: `crates/latency-engine` & `crates/compute-plane` Wire Quantization & Direct Tensor Conversion `[COMPLETED]`

- [x] **RED:** Write failing tests in `crates/latency-engine/src/quantizer_tests.rs` & `crates/compute-plane/src/wire_codec_tests.rs` covering `Bf16` and `Int8PerToken` dequantize + cosine similarity `>= 0.999`, `tensor_to_wire_payload` / `wire_payload_to_tensor` across all 4 `WireDType`s without `to_vec1::<f32>()`, NaN/Inf rejection, and `CandleSliceBackend::forward_activations` direct ingestion/emission.
- [x] **GREEN:** Implement `Bf16` and `Int8PerToken` arms in `crates/latency-engine/src/quantizer.rs`, implement `crates/compute-plane/src/wire_codec.rs`, and wire `InferenceEngine::supports_native_wire_dtypes` + `CandleSliceBackend` direct `wire_codec` conversions.
- [x] **GATE:** Pass `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test -p latency-engine -p compute-plane`.

### Phase 3: `crates/control-plane` UDP Socket Tuning, `quinn` Transport Tuning & Scatter/Gather Framing `[COMPLETED]`

- [x] **RED:** Write failing tests in `crates/control-plane/src/transport/socket_tests.rs` & `crates/control-plane/src/transport/tests.rs` covering `bind_tuned_udp_socket` (IPv4/IPv6, `16 MiB` buffer fallback, `udp_busy_poll_us`), `TransportConfig::default()` (`10ms` `initial_rtt`, `MTU 9000`, `>= 8 MiB` windows), and `QuicTransport` `write_all_chunks` + `read_framed_body_bytes` over warm pooled streams.
- [x] **GREEN:** Implement `crates/control-plane/src/transport/socket.rs`, update `crates/control-plane/src/transport/tls.rs` and `crates/control-plane/src/transport/mod.rs` for `socket2` binding, `MtuDiscoveryConfig::upper_bound(9000)`, `EndpointConfig::max_udp_payload_size(9000)`, `initial_rtt = 10ms`, and scatter/gather QUIC stream I/O.
- [x] **GATE:** Pass `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test -p control-plane`.

### Phase 4: `crates/node-daemon` CLI/Env Flags, Pipeline Wiring & Host Sysctl Script `[COMPLETED]`

- [x] **RED:** Write failing tests in `crates/node-daemon/src/cli_tests.rs` & `crates/node-daemon/tests/wire_quantization_pipeline.rs` covering `--wire-dtype` (`HARMONY_WIRE_DTYPE`, default `f16`, `--enable-quantization=false` fallback) & `--udp-busy-poll-us` (`HARMONY_UDP_BUSY_POLL_US`, default `50`), plus multi-stage `CandleSliceBackend` QUIC integration tests across chained forward, wavefront prefill, and hub-relayed forward for `f16`, `bf16`, `int8`, and `f32`.
- [x] **GREEN:** Wire `--wire-dtype` and `--udp-busy-poll-us` through `cli.rs`, `cli_config.rs`, `orchestrator/mod.rs`, `client/{mod.rs,pipeline.rs,early_exit_sync.rs}`, and `handler.rs`, and create `deploy/scripts/tune-host-network.sh`.
- [x] **GATE:** Pass `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace`.

---

## Execution Log

| Phase | Status | Modified / Created Files | Verification Notes |
| :--- | :--- | :--- | :--- |
| Phase 1 | COMPLETED | `Cargo.toml`, `crates/protocol/Cargo.toml`, `crates/compute-plane/Cargo.toml`, `crates/control-plane/Cargo.toml`, `crates/protocol/src/{lib.rs,activation.rs,activation_tests.rs,types.rs,messages.rs,serialization.rs,serialization_tests.rs}`, workspace `PeerCapability`/`collect` updates | `cargo fmt --all -- --check` ok; `cargo clippy --workspace --all-targets -- -D warnings` ok; `cargo test -p protocol` 32/32 passed |
| Phase 2 | COMPLETED | `crates/protocol/src/traits.rs`, `crates/latency-engine/src/{quantizer.rs,quantizer_tests.rs}`, `crates/compute-plane/src/{lib.rs,wire_codec.rs,wire_codec_tests.rs}`, `crates/compute-plane/src/candle_backend/{mod.rs,kv_state.rs}` | `cargo fmt --all -- --check` ok; `cargo clippy --workspace --all-targets -- -D warnings` ok; `compute-plane` 67/67 & `latency-engine` 29/29 passed |
| Phase 3 | COMPLETED | `crates/control-plane/src/transport/{socket.rs,socket_tests.rs,tls.rs,mod.rs,tests.rs}` | `cargo fmt --all -- --check` ok; `cargo clippy --workspace --all-targets -- -D warnings` ok; `cargo test -p control-plane` 87/87 passed |
| Phase 4 | COMPLETED | `crates/protocol/src/{messages.rs,serialization.rs,serialization_tests.rs}`, `crates/node-daemon/src/{cli.rs,cli_config.rs,cli_tests.rs,handler.rs,handler_tests.rs,early_exit_handler.rs,audit.rs,disco_settlement_tests.rs}`, `crates/node-daemon/src/orchestrator/mod.rs`, `crates/node-daemon/src/client/{mod.rs,pipeline.rs,early_exit_sync.rs}`, `crates/node-daemon/tests/{wire_quantization_pipeline.rs,candle_swarm.rs,chained_pipeline_swarm.rs,turboquant_wan_qol_swarm.rs}`, `deploy/scripts/tune-host-network.sh` | `cargo fmt --all -- --check` ok; `cargo clippy --workspace --all-targets -- -D warnings` ok; `cargo test --workspace` all workspace unit & integration tests passed |
