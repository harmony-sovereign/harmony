# Changelog

All notable changes to Harmony Sovereign will be documented in this file.
Format follows [Keep a Changelog 2.0.0](https://keepachangelog.com/en/2.0.0/)
and versioning follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- **Coordinator-Published P2P Shard-Root Pinning (`protocol`, `control-plane`, `node-daemon`)**
  - Bumped `WIRE_VERSION` to `6` and added `ShardRootPin { shard_name, total_bytes, root_blake3 }` as `ClusterModelSpec::expected_shard_roots`, published in every `ClusterAssignmentResponse` from the coordinator's resolved shard catalog (`LocalShardCatalog::shard_roots`), which is indexed for both sha256-anchored HF caches and local `--candle-model` directories.
  - `ControlPlaneNetwork::fetch_shard_p2p` now takes the coordinator pin set and is fail-closed when it is non-empty: a shard whose name is absent from the pins, or whose donor manifest `root_blake3` / `total_bytes` disagrees, is rejected instead of being accepted on donor self-certification; an empty pin set keeps the unpinned local/dev path.
- **Quantized GGUF, Split-Shard Loading & Format-Accurate Memory Profiling (`compute-plane`, `control-plane`, `node-daemon`)**
  - Added `ModelFormatLoader`, `ModelMemoryProfile`, `SafeGgufHeaderParser` (enforcing header/tensor/KV/string/array caps and checked non-overlapping extents before allocation), and `GgufSharded` (`Arc<memmap2::Mmap>` per shard, split-shard `*-00001-of-0000N.gguf` discovery, and on-demand `token_embd.weight` row lookup).
  - Preserved native `F16`/`BF16` in `SafetensorsWeights::load` on CUDA, extended `--hf-gguf-file` (`HARMONY_HF_GGUF_FILE`) in `hf_fetch` and `.gguf` P2P shard validation in `p2p_weights`, and replaced FP32 `estimated_layer_mb()` assumptions with `ModelMemoryProfile`.
- **Controlled System-RAM Offloading & Double-Buffered DMA/QUIC Overlap (`compute-plane`, `node-daemon`)**
  - Added `--vram-budget-mb`, `--ram-offload-mb`, and `--kv-vram-reserve-mb` CLI/env knobs and fixed `derive_max_kv_cache_bytes` to subtract weight VRAM, workspace headroom, and staging ring bytes.
  - Added `compute_layer_offload_plan` (`LayerOffloadPlan`) and `OffloadBufferPool` ping-pong H2D DMA staging ring with chunked prefill QUIC overlap, recording `offload_h2d_ms` and `ram_offloaded_layers`.
- **Wi-Fi-Resilient QUIC, Overlay-Safe MTU & Per-Hop `WireCodecNegotiator` (`protocol`, `control-plane`, `node-daemon`)**
  - Added version-tolerant trailing-extension decoding on `ForwardRequestControl` and `VerifyBatchRequestControl` under `WIRE_VERSION = 5`.
  - Added `WireCodecNegotiator` (`WireQuantDirective::{InheritPeerPolicy, PreferMode, ForceDType}`) so gateway `HARMONY_WIRE_QUANT=fp16` no longer overrides worker-to-worker `aswt-int8` hops.
  - Added `StreamClass` priority-isolated QUIC stream pools (`Control = 100`, `Activation = 10`, `BulkTransfer = 0`), `--mtu-profile <lan|wifi|vpn-overlay>` (`1452`/`1360`/`1280`, floor `1200`), Wi-Fi-tolerant `5000 ms` idle timeout (`1000 ms` keepalive), and `TransportFaultClass` (`TransientTransport`, `CodecMismatch`, `HardStageFailure`) with KV-preserving bounded retries.
- **Link-Aware Stage Planner, QUIC Path Stats & Extended Telemetry (`control-plane`, `latency-engine`, `node-daemon`, `scripts/`)**
  - Added `PeerPathSnapshot` (`QuicTransport::peer_link_stats()` 500ms background sampler reading `quinn::Connection::stats()`), `LinkQualityEstimator`, offload/loss-aware `CandidateStageNode` scoring, and `10s` anti-flap dwell/cooldown hysteresis in `PinnedRouteCache`.
  - Exposed `retransmits`, `loss_rate`, `effective_mtu`, `offload_h2d_ms`, and `ram_offloaded_layers` in `StageHopTelemetry`, `/v1/swarm/status`, and `/metrics` (`harmony_peer_loss_rate`, `harmony_peer_retransmits_total`, `harmony_peer_effective_mtu`, `harmony_ram_offloaded_layers`), plus `--ab-wire-quant` and `p50`/`p95` TTFT reporting in `scripts/verify_harmony.sh` and `scripts/verify_harmony_parser.py`.

### Security

- Enforced `SafeGgufHeaderParser` caps, checked arithmetic in `CandleConfig` and `Slice::rope_tables` (`MAX_WIRE_SEQ_LEN = 32_768`), canonical containment in `build_drafter`, redacted `Debug` + `Zeroizing` on secrets (`Config`, `ChildCommandSpec`, `SwarmNodeBuilder`, `AdmissionProof`), cross-peer error sanitization (`sanitize_peer_error`), and fixed-width BLAKE3 + `subtle::ConstantTimeEq` bearer token comparison.

## [0.1.2] - 2026-12-19

### Added

- **Wire Compression Policy & Configuration (`crates/protocol`, `crates/node-daemon`)**
  - Added `WireQuantMode` (`Fp16`, `Int8`, `Auto`), `ResolvedWirePrecision` (`Fp16`, `Int8`), and single-source-of-truth default `DEFAULT_WIRE_QUANT = WireQuantMode::Fp16` in `crates/protocol/src/wire_quant.rs` (re-exported from `crates/protocol/src/lib.rs`).
  - Added `Display`, case-insensitive `FromStr`, `Serialize`/`Deserialize`, and `WireQuantMode::resolve(peer_rtt_ms, is_loopback)`: `Auto` keeps loopback and measured `< 1.0 ms` links on `Fp16`, and switches `>= 1.0 ms` RTT or any non-loopback NIC hop to `Int8`.
  - Exposed `--wire-quant <fp16|int8|auto>` global CLI flag, `HARMONY_WIRE_QUANT` env parsing (logs a warning and falls back to `DEFAULT_WIRE_QUANT` on invalid values), and `#[serde(default)] pub wire_quant: Option<WireQuantMode>` on `SavedSwarmConfig` (`~/.harmony/config.toml`), with wizard wiring in `crates/node-daemon/src/cli/wizard.rs`.
  - Added startup logging in `Orchestrator::launch` (`Wire activation codec: fp16 (default)`, `int8 (per-token symmetric)`, or `auto (adaptive fp16 <-> int8)`) and dynamic per-hop resolution via `NodeHandler::resolve_hop_wire_dtype` (propagating `wire_quant_mode` into `ClientConfig`).
- **Modular `ActivationCodec` Trait & `candle` Bridge (`crates/protocol`, `crates/compute-plane`)**
  - Added `CodecError` (`InvalidShape`, `ElementCountMismatch`, `InvalidLength`, `NonFinite`) and `ActivationCodec: Send + Sync` (`precision`, `encode`, `decode`) in `crates/protocol/src/codec.rs`.
  - Implemented `Fp16Codec` (`2 * N` bytes; clamps finite floats to `±65504.0` and rejects `NaN`/`Inf`) and `Int8PerTokenCodec` (interleaved `[f32 scale LE][i8; hidden_dim]` per token row totaling `num_tokens * (4 + hidden_dim)` bytes, mapping all-zero rows to `scale = 1.0`, `q = 0`).
  - Added `crates/compute-plane/src/candle_bridge.rs` (`encode_tensor_with_codec`, `decode_tensor_with_codec`) supporting `DType::{F16, BF16, F32}` across CPU/GPU devices, including a zero-`Vec<f32>` fast path for `F16` + `Fp16Codec`.
- **`ASWT` `FLAG_QUANT_INT8` Framing, Legacy Fallback & Telemetry (`crates/protocol`, `crates/control-plane`, `crates/node-daemon`)**
  - Allocated `FLAG_QUANT_INT8 = 0x02` (`VALID_ACTIVATION_FLAGS = FLAG_QUANT_INT8`) at byte offset `7` of the 40-byte `ActivationHeader` (`ACTIVATION_WIRE_VERSION = 1`).
  - Added `encode_aswt_frame`, `decode_aswt_frame`, `encode_legacy_planar_int8_bytes`, `decode_legacy_planar_int8_bytes`, and `reinterleave_legacy_planar_int8` in `crates/protocol/src/serialization.rs` (re-exported from `crates/protocol/src/lib.rs`).
  - Added lock-free `AswtWireTelemetry` and `AswtWireSnapshot` (`bytes_sent_raw`, `bytes_sent_wire`, `frames_int8`, `frames_fp16`), wired into `QuicTransport` outbound request/response paths alongside `QuicTransport::wire_telemetry()` and `QuicTransport::is_peer_loopback(peer)`.
  - Exposed `activation_wire` (`bytes_sent_raw`, `bytes_sent_wire`, `frames_int8`, `frames_fp16`, `wire_quant_mode`) on `/v1/swarm/status?format=json` and additive Prometheus counters `harmony_aswt_{bytes_sent_raw_total,bytes_sent_wire_total,frames_int8_total,frames_fp16_total}` on `/metrics`.
- **Network Benchmark Harness, Documentation & Tests**
  - Added `benchmarks/network_matrix.py` (pure Python 3 stdlib streaming benchmark against `/v1/chat/completions` and `/v1/swarm/status` wire telemetry) with `--dry-run` and `--print-netem` (`tc qdisc netem` profiles for `LAN 1GbE`, `Wi-Fi 7`, `Wi-Fi 6 Congested`, and `Tailscale WAN`).
  - Updated `docs/CLI.md` and `docs/ARCHITECTURE.md` with `--wire-quant`, `HARMONY_WIRE_QUANT`, `config.toml` `wire_quant`, `ASWT` `FLAG_QUANT_INT8 = 0x02` interleaved layout and legacy planar fallback, `AswtWireTelemetry` metrics, and `DEFAULT_WIRE_QUANT`.
  - Added sibling unit test suites (`wire_quant_tests.rs`, `codec_tests.rs`, `candle_bridge_tests.rs`, `wire_codec_tests.rs`, `activation_tests.rs`, `serialization_tests.rs`, `cli/{tests,swarm_config_tests,launch_tests,wizard_tests}.rs`, `handler_tests.rs`, `http_api/dashboard_metrics` tests, and `control-plane` transport tests), keeping zero inline `#[cfg(test)] mod tests` blocks in `crates/*/src/*.rs`.

### Changed

- Delegated `crates/compute-plane/src/wire_codec.rs` (`WireDType::F16` / `DataType::Fp16` and `WireDType::Int8PerToken` / `DataType::Int8PerToken`) through `candle_bridge` with `Fp16Codec` and `Int8PerTokenCodec`.
- Preserved `--wire-dtype <f16|bf16|int8|f32>` (`HARMONY_WIRE_DTYPE`) and `--enable-quantization=false` as explicit low-level overrides.
- Updated `ActivationHeader::from_payload` to tag `Int8PerToken` frames with `FLAG_QUANT_INT8`, keep `0x00` for `F16`, and reject unknown flag bits or `FLAG_QUANT_INT8` on non-`Int8PerToken` dtypes.

### Fixed

- Converted `NodeHandler::supports_native_wire_dtypes` to an `AtomicBool` (`set_supports_native_wire_dtypes` / `supports_native_wire_dtypes`) and invoked it in `crates/node-daemon/src/orchestrator/membership.rs` after loading `CandleSliceBackend` for `--hf-model` and `--p2p-weights` workers, preventing unintended fallback to `Fp32` re-encoding caused by the initial `MockBackend` placeholder.

### Compatibility

- `decode_binary_activation_parts` transparently converts legacy unflagged (`flags == 0x00`) planar `Int8PerToken` payloads into canonical interleaved rows at the decode boundary while preserving zero-copy `Bytes::slice` for modern frames.
- Default wire behavior remains `Fp16` (`DEFAULT_WIRE_QUANT`) until post-benchmark promotion to `Auto` or `Int8`.
