//! Shared wire types, little-endian [`TensorPayload`] containers, peer capability
//! descriptors, and Ed25519-signed [`WorkReceipt`] accounting records.

use crate::error::{ProtocolError, Result};
use bytes::Bytes;
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};

/// Transport-level peer identity: lowercase hex SHA-256 of the peer's TLS certificate.
pub type PeerId = String;

/// Unique session identifier for inference query.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SessionId(pub u64);

/// Sequence offset within a session (token position in generated sequence).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SequenceOffset(pub u32);

/// Monotonic per-session speculative draft round identifier for idempotent WAN settlement.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct DraftId(pub u64);

/// Stage-boundary confidence-gated early-exit token decision.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EarlyExitDecision {
    pub token_id: u32,
    pub confidence: f32,
    pub exited_at_layer: u16,
}

/// Deterministic grammar constraint enforced on drafter and terminal verifier logits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GrammarConstraint {
    /// Any valid RFC 8259 JSON object (`{ ... }`).
    JsonObject,
    /// Strict JSON Schema object (`required` keys, property primitive/object/array types, `enum` values).
    JsonSchema { name: String, schema_json: String },
    /// OpenAI function tool-call JSON envelope (`{"name":"<fn>","arguments":{...}}`).
    ToolCall {
        /// JSON-serialized list of allowed `{"name": ..., "parameters": ...}` tool schemas.
        tools_json: String,
        /// `Some(fn_name)` when `tool_choice` forces a specific function; `None` when `"required"`.
        forced_tool_name: Option<String>,
    },
}

/// Data type for tensor payloads, with block-scaling support for quantization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DataType {
    Fp32,
    Fp16,
    /// Brain Float16 (`bf16`): 8-bit exponent + 7-bit mantissa, 2 bytes/element.
    Bf16,
    /// Per-token symmetric INT8 (`[scales: T x f32 LE][quants: (T * H) x i8]`).
    Int8PerToken,
    Int8 {
        block_size: u16,
    },
    Int4 {
        block_size: u16,
    },
    /// Little-endian `u32` token ids. Used by token-level stages (e.g. an
    /// HTTP runtime) that expose no hidden-state tensor hooks.
    TokenIds,
    /// Walsh-Hadamard rotated 4-bit block-scaled activations for high-RTT WAN hops.
    HadamardInt4 {
        block_size: u16,
    },
}

impl DataType {
    /// Returns the size in bytes for a tensor with this dtype and given element count.
    pub fn size_in_bytes(&self, element_count: usize) -> usize {
        match self {
            DataType::Fp32 | DataType::TokenIds => element_count * 4,
            DataType::Fp16 | DataType::Bf16 => element_count * 2,
            DataType::Int8 { .. } | DataType::Int8PerToken => element_count,
            DataType::Int4 { .. } | DataType::HadamardInt4 { .. } => element_count.div_ceil(2),
        }
    }
}

/// Selectable wire activation quantization dtype (`--wire-dtype <f16|bf16|int8|f32>`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum WireDType {
    /// Unquantized 32-bit IEEE-754 float (4 bytes/element).
    F32 = 0,
    /// 16-bit IEEE-754 float (2 bytes/element, default).
    #[default]
    F16 = 1,
    /// 16-bit Brain Float16 (2 bytes/element, full `f32` exponent range).
    Bf16 = 2,
    /// Per-token symmetric INT8 (`4` bytes `f32` scale + `1` byte/`elem` per row).
    Int8PerToken = 3,
}

impl WireDType {
    /// Canonical lowercase CLI / env identifier.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Int8PerToken => "int8",
        }
    }

    /// Convert to the matching [`DataType`].
    pub fn to_data_type(self) -> DataType {
        match self {
            Self::F32 => DataType::Fp32,
            Self::F16 => DataType::Fp16,
            Self::Bf16 => DataType::Bf16,
            Self::Int8PerToken => DataType::Int8PerToken,
        }
    }

    /// Map a [`DataType`] to a [`WireDType`] when applicable.
    pub fn from_data_type(dtype: &DataType) -> Option<Self> {
        match dtype {
            DataType::Fp32 => Some(Self::F32),
            DataType::Fp16 => Some(Self::F16),
            DataType::Bf16 => Some(Self::Bf16),
            DataType::Int8PerToken => Some(Self::Int8PerToken),
            _ => None,
        }
    }
}

impl std::str::FromStr for WireDType {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f16" | "fp16" => Ok(Self::F16),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "int8" | "i8" | "int8_per_token" | "int8-per-token" | "aswt-int8" | "aswt_int8" => {
                Ok(Self::Int8PerToken)
            }
            "f32" | "fp32" => Ok(Self::F32),
            other => Err(format!(
                "invalid --wire-dtype '{other}'; expected f16, bf16, int8, or f32"
            )),
        }
    }
}

/// Tensor payload with explicit dtype, shape, and optional quantization scale factors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorPayload {
    /// Tensor shape (e.g., [batch, seq_len, hidden_dim])
    pub shape: Vec<u32>,

    /// Data type of the payload
    pub dtype: DataType,

    /// Reference-counted serialized tensor data (`O(1)` clone)
    pub data: Bytes,

    /// Scale factors for Int8/Int4 (one per block)
    pub scale_factors: Option<Vec<f32>>,

    /// Sequence offset for cache tracking
    pub sequence_offset: u32,
}

#[cfg(target_endian = "little")]
struct OwnedPodSlice<T>(Vec<T>);

#[cfg(target_endian = "little")]
impl<T: bytemuck::NoUninit> AsRef<[u8]> for OwnedPodSlice<T> {
    fn as_ref(&self) -> &[u8] {
        bytemuck::cast_slice(&self.0)
    }
}

impl TensorPayload {
    pub fn new(shape: Vec<u32>, dtype: DataType, data: impl Into<Bytes>) -> Self {
        Self {
            shape,
            dtype,
            data: data.into(),
            scale_factors: None,
            sequence_offset: 0,
        }
    }

    pub fn total_elements(&self) -> usize {
        if self.shape.is_empty() {
            return 0;
        }
        self.shape
            .iter()
            .try_fold(1usize, |acc, &x| acc.checked_mul(x as usize))
            .unwrap_or(usize::MAX)
    }

    /// Checked element count enforcing `shape.len() <= MAX_ACTIVATION_RANK` (`4`).
    pub fn checked_total_elements(&self) -> Result<usize> {
        crate::activation::checked_tensor_elements(&self.shape)
    }

    /// Construct a [`TensorPayload`] while enforcing `shape.len() <= 4`, checked element
    /// count, and exact payload byte length for the declared [`DataType`].
    pub fn try_new(shape: Vec<u32>, dtype: DataType, data: impl Into<Bytes>) -> Result<Self> {
        let payload = Self::new(shape, dtype, data);
        payload.validate_payload_bytes()?;
        Ok(payload)
    }

    /// Validate `shape.len() <= 4`, checked element count, and exact payload byte length.
    pub fn validate_payload_bytes(&self) -> Result<usize> {
        let elems = self.checked_total_elements()?;
        let expected_bytes = match self.dtype {
            DataType::Fp32 | DataType::TokenIds => elems
                .checked_mul(4)
                .ok_or_else(|| ProtocolError::InvalidActivation("byte size overflow".into()))?,
            DataType::Fp16 | DataType::Bf16 => elems
                .checked_mul(2)
                .ok_or_else(|| ProtocolError::InvalidActivation("byte size overflow".into()))?,
            DataType::Int8 { .. } => elems,
            DataType::Int4 { .. } | DataType::HadamardInt4 { .. } => elems.div_ceil(2),
            DataType::Int8PerToken => {
                if elems == 0 {
                    0
                } else {
                    let hidden_dim = self.shape.last().copied().unwrap_or(0) as usize;
                    let rows = if self.shape.len() >= 2 && hidden_dim > 0 {
                        elems / hidden_dim
                    } else if hidden_dim > 0 {
                        1
                    } else {
                        0
                    };
                    rows.checked_mul(4)
                        .and_then(|s| s.checked_add(elems))
                        .ok_or_else(|| {
                            ProtocolError::InvalidActivation(
                                "Int8PerToken byte size overflow".into(),
                            )
                        })?
                }
            }
        };
        if self.data.len() != expected_bytes {
            return Err(ProtocolError::InvalidActivation(format!(
                "{:?} payload length {} does not match expected {expected_bytes} for shape {:?}",
                self.dtype,
                self.data.len(),
                self.shape
            )));
        }
        Ok(elems)
    }

    /// Validate tensor shape, element count, payload byte length, and sequence bounds
    /// against `max_context_len`, returning `seq_len` (`shape.get(1).copied().unwrap_or(0)`).
    pub fn validate_activation(
        &self,
        max_context_len: u32,
        check_seq_plus_offset: bool,
    ) -> Result<u32> {
        self.validate_payload_bytes()?;
        let seq_len = self.shape.get(1).copied().unwrap_or(0);
        if seq_len > max_context_len {
            return Err(ProtocolError::InvalidActivation(format!(
                "activation seq_len {seq_len} exceeds max_context_len {max_context_len}"
            )));
        }
        if check_seq_plus_offset {
            let end = self.sequence_offset.checked_add(seq_len).ok_or_else(|| {
                ProtocolError::InvalidActivation(format!(
                    "sequence_offset {} + seq_len {seq_len} overflows u32",
                    self.sequence_offset
                ))
            })?;
            if end > max_context_len {
                return Err(ProtocolError::InvalidActivation(format!(
                    "positions {}..{end} exceed max_context_len {max_context_len}",
                    self.sequence_offset
                )));
            }
        } else if self.sequence_offset > max_context_len {
            return Err(ProtocolError::InvalidActivation(format!(
                "sequence_offset {} exceeds max_context_len {max_context_len}",
                self.sequence_offset
            )));
        }
        Ok(seq_len)
    }

    pub fn with_sequence_offset(mut self, offset: u32) -> Self {
        self.sequence_offset = offset;
        self
    }

    /// Checked constructor for an `Fp32` payload enforcing `shape.len() <= 4` and element count match.
    pub fn try_from_f32(shape: Vec<u32>, values: &[f32]) -> Result<Self> {
        let total = crate::activation::checked_tensor_elements(&shape)?;
        if values.len() != total {
            return Err(ProtocolError::InvalidActivation(format!(
                "Fp32 value count {} != expected {total} for shape {shape:?}",
                values.len()
            )));
        }
        Ok(Self::from_f32(shape, values))
    }

    /// Checked constructor for an `Fp16` payload enforcing `shape.len() <= 4` and element count match.
    pub fn try_from_f16(shape: Vec<u32>, values: &[f32]) -> Result<Self> {
        let total = crate::activation::checked_tensor_elements(&shape)?;
        if values.len() != total {
            return Err(ProtocolError::InvalidActivation(format!(
                "Fp16 value count {} != expected {total} for shape {shape:?}",
                values.len()
            )));
        }
        Ok(Self::from_f16(shape, values))
    }

    /// Checked constructor for a `TokenIds` payload of shape `[1, n]`.
    pub fn try_from_token_ids(tokens: &[u32]) -> Result<Self> {
        let len = u32::try_from(tokens.len()).map_err(|_| {
            ProtocolError::InvalidActivation("TokenIds length exceeds u32::MAX".into())
        })?;
        let data = Self::from_token_ids(tokens).data;
        Self::try_new(vec![1, len], DataType::TokenIds, data)
    }

    /// Build an `Fp32` payload (little-endian) from raw floats.
    pub fn from_f32(shape: Vec<u32>, values: &[f32]) -> Self {
        #[cfg(target_endian = "little")]
        let data = Bytes::copy_from_slice(bytemuck::cast_slice(values));
        #[cfg(not(target_endian = "little"))]
        let data = {
            let mut buf = bytes::BytesMut::with_capacity(values.len() * 4);
            for v in values {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            buf.freeze()
        };
        Self::new(shape, DataType::Fp32, data)
    }

    /// Wrap an owned `Vec<f32>` with zero copy on little-endian targets.
    pub fn from_f32_owned(shape: Vec<u32>, values: Vec<f32>) -> Self {
        #[cfg(target_endian = "little")]
        {
            Self::new(
                shape,
                DataType::Fp32,
                Bytes::from_owner(OwnedPodSlice(values)),
            )
        }
        #[cfg(not(target_endian = "little"))]
        {
            Self::from_f32(shape, &values)
        }
    }

    /// Wrap an owned `Vec<half::f16>` with zero copy on little-endian targets.
    pub fn from_f16_owned(shape: Vec<u32>, values: Vec<half::f16>) -> Self {
        #[cfg(target_endian = "little")]
        {
            Self::new(
                shape,
                DataType::Fp16,
                Bytes::from_owner(OwnedPodSlice(values)),
            )
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut buf = bytes::BytesMut::with_capacity(values.len() * 2);
            for v in values {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            Self::new(shape, DataType::Fp16, buf.freeze())
        }
    }

    /// Wrap an owned `Vec<half::bf16>` with zero copy on little-endian targets.
    pub fn from_bf16_owned(shape: Vec<u32>, values: Vec<half::bf16>) -> Self {
        #[cfg(target_endian = "little")]
        {
            Self::new(
                shape,
                DataType::Bf16,
                Bytes::from_owner(OwnedPodSlice(values)),
            )
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut buf = bytes::BytesMut::with_capacity(values.len() * 2);
            for v in values {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            Self::new(shape, DataType::Bf16, buf.freeze())
        }
    }

    /// Build a `Bf16` payload (little-endian Brain Float16) from `f32` values.
    pub fn from_bf16(shape: Vec<u32>, values: &[f32]) -> Result<Self> {
        let total = crate::activation::checked_tensor_elements(&shape)?;
        if values.len() != total {
            return Err(ProtocolError::InvalidActivation(format!(
                "Bf16 value count {} != expected {total} for shape {shape:?}",
                values.len()
            )));
        }
        let data = crate::activation::encode_bf16_bytes(values)?;
        Ok(Self::new(shape, DataType::Bf16, data))
    }

    /// Decode a `Bf16` payload back into `f32` values.
    pub fn to_bf16_as_f32(&self) -> Result<Vec<f32>> {
        if self.dtype != DataType::Bf16 {
            return Err(ProtocolError::UnsupportedDtype(format!("{:?}", self.dtype)));
        }
        let elems = self.checked_total_elements()?;
        crate::activation::decode_bf16_bytes(&self.data, elems)
    }

    /// Build an `Int8PerToken` payload (`[scales: T x f32 LE][quants: (T * H) x i8]`).
    pub fn from_int8_per_token(shape: Vec<u32>, values: &[f32]) -> Result<Self> {
        let total = crate::activation::checked_tensor_elements(&shape)?;
        if values.len() != total {
            return Err(ProtocolError::InvalidActivation(format!(
                "Int8PerToken value count {} != expected {total} for shape {shape:?}",
                values.len()
            )));
        }
        let hidden_dim = shape.last().copied().unwrap_or(0) as usize;
        let rows = if shape.len() >= 2 && hidden_dim > 0 {
            total / hidden_dim
        } else if hidden_dim > 0 {
            1
        } else {
            0
        };
        let data = crate::activation::encode_int8_per_token_bytes(values, rows, hidden_dim)?;
        Ok(Self::new(shape, DataType::Int8PerToken, data))
    }

    /// Decode an `Int8PerToken` payload back into `f32` values.
    pub fn to_int8_per_token_as_f32(&self) -> Result<Vec<f32>> {
        if self.dtype != DataType::Int8PerToken {
            return Err(ProtocolError::UnsupportedDtype(format!("{:?}", self.dtype)));
        }
        let total = self.checked_total_elements()?;
        let hidden_dim = self.shape.last().copied().unwrap_or(0) as usize;
        let rows = if self.shape.len() >= 2 && hidden_dim > 0 {
            total / hidden_dim
        } else if hidden_dim > 0 {
            1
        } else {
            0
        };
        crate::activation::decode_int8_per_token_bytes(&self.data, rows, hidden_dim)
    }

    /// Decode an `Fp32` payload back into floats.
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        if self.dtype != DataType::Fp32 {
            return Err(ProtocolError::UnsupportedDtype(format!("{:?}", self.dtype)));
        }
        let expected_elems = self.checked_total_elements()?;
        crate::activation::decode_f32_bytes(&self.data, expected_elems)
    }

    /// Build an `Fp16` payload (little-endian IEEE-754 binary16) from `f32` values.
    pub fn from_f16(shape: Vec<u32>, values: &[f32]) -> Self {
        let mut data = Vec::with_capacity(values.len().saturating_mul(2));
        for &v in values {
            data.extend_from_slice(&crate::turboquant::f32_to_f16_bits(v).to_le_bytes());
        }
        Self::new(shape, DataType::Fp16, data)
    }

    /// Decode an `Fp16` payload back into `f32` values.
    pub fn to_f16_as_f32(&self) -> Result<Vec<f32>> {
        if self.dtype != DataType::Fp16 {
            return Err(ProtocolError::UnsupportedDtype(format!("{:?}", self.dtype)));
        }
        let expected_elems = self.checked_total_elements()?;
        let expected_bytes = expected_elems
            .checked_mul(2)
            .ok_or_else(|| ProtocolError::InvalidActivation("Fp16 byte length overflow".into()))?;
        if self.data.len() != expected_bytes {
            return Err(ProtocolError::TensorParse(format!(
                "Fp16 payload length {} does not match expected {expected_bytes}",
                self.data.len()
            )));
        }
        Ok(self
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| crate::turboquant::f16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect())
    }

    /// Build a `TokenIds` payload of shape `[1, n]`.
    pub fn from_token_ids(tokens: &[u32]) -> Self {
        let mut data = Vec::with_capacity(tokens.len().saturating_mul(4));
        for t in tokens {
            data.extend_from_slice(&t.to_le_bytes());
        }
        Self::new(vec![1, tokens.len() as u32], DataType::TokenIds, data)
    }

    /// Decode a `TokenIds` payload.
    pub fn to_token_ids(&self) -> Result<Vec<u32>> {
        if self.dtype != DataType::TokenIds {
            return Err(ProtocolError::UnsupportedDtype(format!("{:?}", self.dtype)));
        }
        let expected_elems = self.checked_total_elements()?;
        let expected_bytes = expected_elems.checked_mul(4).ok_or_else(|| {
            ProtocolError::InvalidActivation("TokenIds byte length overflow".into())
        })?;
        if self.data.len() != expected_bytes {
            return Err(ProtocolError::TensorParse(format!(
                "TokenIds payload length {} does not match expected {expected_bytes}",
                self.data.len()
            )));
        }
        Ok(self
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect())
    }

    /// Bytes this payload occupies on the wire (data plus scale factors).
    pub fn wire_bytes(&self) -> usize {
        self.data.len() + self.scale_factors.as_ref().map_or(0, |s| s.len() * 4)
    }
}

/// Layer range assigned to a compute node: `[start, end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerRange {
    pub start: u16,
    pub end: u16,
}

impl LayerRange {
    pub fn new(start: u16, end: u16) -> Result<Self> {
        if start >= end {
            return Err(ProtocolError::InvalidLayerRange { start, end });
        }
        Ok(LayerRange { start, end })
    }

    pub fn is_valid(&self) -> bool {
        self.start < self.end
    }

    pub fn contains(&self, layer: u16) -> bool {
        layer >= self.start && layer < self.end
    }

    pub fn layer_count(&self) -> u16 {
        self.end - self.start
    }
}

/// How a peer executes its layer range; decides which pipelines it may join.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExecutionMode {
    /// Executes a slice of layers on hidden-state tensors (`Fp32` / `Int8`).
    /// Slices chain into a pipeline covering `0..total_layers`.
    TensorSlice,
    /// Serves the *entire* model at the token level (`TokenIds`): an HTTP
    /// runtime or stock llama.cpp. Never part of a tensor chain.
    WholeModelToken,
}

/// Hardware compute class derived from a worker's advertised VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ComputeClass {
    /// Worker has non-zero GPU VRAM (`available_vram_mb > 0`).
    Gpu,
    /// Worker executes on CPU/system RAM only (`available_vram_mb == 0`).
    Cpu,
}

/// Policy governing whether CPU-only workers may participate in the active hot path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SpilloverPolicy {
    /// Prefer pure GPU pipelines when GPUs cover `[0, total_layers)`; spill over to CPU only on VRAM shortfall.
    #[default]
    GpuPreferred,
    /// Allow CPU-only workers in the active hot path alongside GPUs.
    AllowCpuHotPath,
    /// Strictly exclude CPU-only workers even when GPU VRAM is insufficient.
    GpuOnly,
}

impl SpilloverPolicy {
    /// Canonical kebab-case CLI / environment identifier.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::GpuPreferred => "gpu-preferred",
            Self::AllowCpuHotPath => "allow-cpu-hot-path",
            Self::GpuOnly => "gpu-only",
        }
    }
}

impl std::fmt::Display for SpilloverPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for SpilloverPolicy {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gpu-preferred" | "gpu_preferred" | "default" => Ok(Self::GpuPreferred),
            "allow-cpu" | "allow_cpu" | "allow-cpu-hot-path" | "allow_cpu_hot_path" | "all" => {
                Ok(Self::AllowCpuHotPath)
            }
            "gpu-only" | "gpu_only" => Ok(Self::GpuOnly),
            other => Err(format!(
                "invalid spillover policy '{other}'; expected gpu-preferred, allow-cpu-hot-path, or gpu-only"
            )),
        }
    }
}

/// Hardware-aware Prefill/Decode worker specialization.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ComputeSpecialization {
    #[default]
    Balanced,
    PrefillHeavy,
    DecodeHeavy,
}

/// Metadata describing a hot-swappable low-rank LoRA / DoRA Safetensors adapter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdapterDescriptor {
    pub adapter_id: String,
    pub base_model: String,
    pub rank: u16,
    pub alpha: f32,
    pub is_dora: bool,
    pub blake3_hex: String,
    pub byte_len: u64,
}

/// Peer capability record advertised on the control plane DHT.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeerCapability {
    /// Libp2p peer ID (opaque identifier)
    pub peer_id: String,

    /// Available RAM in megabytes
    pub available_ram_mb: u32,

    /// Available VRAM in megabytes
    pub available_vram_mb: u32,

    /// Compute score (higher = more powerful; e.g., TFLOPS or core count)
    pub compute_score: f32,

    /// RTT to this peer in milliseconds
    pub rtt_bucket_ms: u16,

    /// Layer range this peer holds
    pub layer_range: LayerRange,

    /// Whether this peer supports quantization
    pub quantization_capable: bool,

    /// Uptime percentage (0–100)
    pub uptime_pct: f32,

    /// Tensor-slice stage or whole-model token worker.
    pub execution_mode: ExecutionMode,

    /// QUIC address other peers can dial (`ip:port`). An unspecified IP
    /// (e.g. `0.0.0.0`) is replaced by the receiver with the address it
    /// observed.
    pub listen_addr: String,

    /// Fingerprint of the tokenizer vocabulary this node uses (see
    /// `SwarmTokenizer::vocab_fingerprint`). Peers with different vocabularies
    /// would silently corrupt each other's token ids, so registration is
    /// refused on mismatch. `0` is reserved for nodes that host no layers and
    /// exchange no token ids (text-only runtimes) and are exempt.
    pub vocab_fingerprint: u64,

    /// Whether this node answers self-contained `SubQueryRequest`s (RLM
    /// fan-out): whole-model token workers and text-only local runtimes.
    pub answers_subqueries: bool,

    /// Whether the stage starting at layer 0 on this node embeds token ids
    /// itself (a real model). Clients then send it `TokenIds` instead of
    /// synthetic hidden states.
    pub token_input: bool,

    /// Total transformer layers in the model this node serves.
    ///
    /// Clients infer the expected pipeline size from these registrations when
    /// they were not configured with `--total-layers`.
    pub total_layers: Option<u16>,

    /// Human-facing model names this peer can serve directly.
    ///
    /// Examples: a sliced tensor model name, `swarm-auto`, bridge runtime
    /// model ids, or `swarm-deep-research`.
    pub advertised_models: Vec<String>,

    /// Hardware-aware Prefill/Decode specialization advertised by this peer.
    #[serde(default)]
    pub specialization: ComputeSpecialization,

    /// Hot-swappable LoRA / DoRA Safetensors adapters hosted locally by this peer.
    #[serde(default)]
    pub advertised_adapters: Vec<AdapterDescriptor>,

    /// Inner binary activation frame version supported by this peer (`1` when upgraded).
    #[serde(default)]
    pub activation_wire_version: u8,

    /// Short Git SHA of the running binary (e.g. `"abc123def456"` or `"unknown"`).
    #[serde(default)]
    pub build_sha: Option<String>,

    /// Compiled compute backends advertised by this peer (e.g. `["cuda", "cpu"]`).
    #[serde(default)]
    pub compiled_backends: Vec<String>,
}

impl PeerCapability {
    /// Classify this peer as GPU-backed or CPU-only based on advertised VRAM.
    pub fn compute_class(&self) -> ComputeClass {
        if self.available_vram_mb > 0 {
            ComputeClass::Gpu
        } else {
            ComputeClass::Cpu
        }
    }
}

/// Worker's layer allocation mode requested at join time (`Auto` vs explicit `Manual`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AllocationRequest {
    #[default]
    Auto,
    Manual {
        start: u16,
        end: u16,
    },
}

/// Hardware and override telemetry advertised by a worker on join and heartbeat.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WorkerHardwareTelemetry {
    /// `"cuda"` or `"cpu"`.
    pub backend: String,
    pub gpu_name: Option<String>,
    pub gpu_ordinal: Option<u32>,
    pub gpu_count: u32,
    pub vram_total_mb: u32,
    pub vram_free_mb: u32,
    pub vram_usable_mb: u32,
    pub ram_total_mb: u32,
    pub ram_free_mb: u32,
    pub ram_usable_mb: u32,
    pub cpu_cores: u32,
    pub pcie_h2d_gbps: f32,
    pub spillover_override: Option<SpilloverPolicy>,
    pub ram_offload_override_mb: Option<u64>,
    /// Canonical NVIDIA GPU UUID (e.g. `GPU-...`) when known.
    #[serde(default)]
    pub gpu_uuid: Option<String>,
    /// Canonical PCI bus ID (e.g. `0000:02:00.0`) when known.
    #[serde(default)]
    pub pci_bus_id: Option<String>,
    /// Process-visible CUDA ordinal (`0..visible_count`) after `CUDA_VISIBLE_DEVICES` mapping.
    #[serde(default)]
    pub visible_cuda_ordinal: Option<u32>,
    /// Compute capability encoded as `major * 10 + minor` (e.g. `61` for `sm_61`, `75` for `sm_75`).
    #[serde(default)]
    pub sm_arch: Option<u32>,
    /// Calibrated GPU memory bandwidth in GB/s from startup micro-calibration.
    #[serde(default)]
    pub calibrated_mem_bw_gbps: Option<f32>,
    /// Calibrated GEMV throughput in GFLOP/s from startup micro-calibration.
    #[serde(default)]
    pub calibrated_gemv_gflops: Option<f32>,
    /// Calibrated or measured decode throughput in tokens/sec.
    #[serde(default)]
    pub calibrated_tok_s: Option<f32>,
    /// GPU power state tag at calibration/sample time (e.g. `"P0"`, `"P2"`, `"P8"`).
    #[serde(default)]
    pub p_state_tag: Option<String>,
}

/// Global coordinator planner state exposed on `/v1/swarm/status` and assignment replies.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlannerState {
    #[default]
    Debouncing,
    Converged,
    Degraded,
    Conflict,
}

impl PlannerState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Debouncing => "debouncing",
            Self::Converged => "converged",
            Self::Degraded => "degraded",
            Self::Conflict => "conflict",
        }
    }
}

/// Assignment mode decided by the coordinator for a peer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssignmentMode {
    #[default]
    Auto,
    Manual,
    Standby,
}

impl AssignmentMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Manual => "manual",
            Self::Standby => "standby",
        }
    }
}

/// Global optimization objective for heterogeneous cluster layer placement.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AllocationObjective {
    #[default]
    Latency,
    Throughput,
    Capacity,
}

impl AllocationObjective {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Latency => "latency",
            Self::Throughput => "throughput",
            Self::Capacity => "capacity",
        }
    }
}

impl std::fmt::Display for AllocationObjective {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for AllocationObjective {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "latency" => Ok(Self::Latency),
            "throughput" => Ok(Self::Throughput),
            "capacity" => Ok(Self::Capacity),
            other => Err(format!(
                "invalid planner objective '{other}'; expected latency, throughput, or capacity"
            )),
        }
    }
}

/// Structured reason why a worker was placed in [`AssignmentMode::Standby`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StandbyReason {
    HurtsSerialLatency,
    AllLayersCovered,
    ConvergedNoRebalance,
    OverlapConflict,
    ForcedGpuOnly,
    InsufficientMemory,
    InteriorPlacementUnavailable,
}

impl StandbyReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HurtsSerialLatency => "hurts_serial_latency",
            Self::AllLayersCovered => "all_layers_covered",
            Self::ConvergedNoRebalance => "converged_no_rebalance",
            Self::OverlapConflict => "overlap_conflict",
            Self::ForcedGpuOnly => "forced_gpu_only",
            Self::InsufficientMemory => "insufficient_memory",
            Self::InteriorPlacementUnavailable => "interior_placement_unavailable",
        }
    }
}

impl std::fmt::Display for StandbyReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Per-peer assignment produced by the coordinator's global cluster planner.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerLayerAssignment {
    pub peer_id: PeerId,
    pub mode: AssignmentMode,
    pub range: Option<LayerRange>,
    pub recommended_spillover: SpilloverPolicy,
    pub recommended_ram_offload_mb: u64,
    pub standby_reason: Option<String>,
    #[serde(default)]
    pub standby_reason_code: Option<StandbyReason>,
}

/// Contiguous layer span where two or more peers overlap.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerOverlap {
    pub start: u16,
    pub end: u16,
    pub peers: Vec<PeerId>,
    pub host_ips: Vec<String>,
}

/// Coordinator-published content pin for one `.safetensors` / `.gguf` weight shard.
///
/// [`ClusterModelSpec::expected_shard_roots`] is the authority a `--p2p-weights`
/// joiner verifies against: a shard is accepted only when its `shard_name` is pinned
/// *and* the donor's verified BLAKE3 root and byte length agree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardRootPin {
    pub shard_name: String,
    pub total_bytes: u64,
    pub root_blake3: [u8; 32],
}

/// Wire/planner-ready model memory specification (dense or MoE) without compute-plane deps.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterModelSpec {
    pub total_layers: u16,
    pub tie_word_embeddings: bool,
    pub embed_bytes: u64,
    pub head_bytes: u64,
    pub per_layer_pinned_bytes: Vec<u64>,
    pub per_layer_expert_bytes: Vec<u64>,
    pub kv_bytes_per_token_per_layer_fp16: u64,
    pub model_hash: String,
    /// Expected per-shard BLAKE3 roots.
    ///
    /// Empty means "unpinned" (local/dev swarms keep the architecture-anchor identity
    /// path); non-empty is a fail-closed allowlist: a P2P shard whose name is missing
    /// from the set, or whose verified root/length disagrees, is rejected — the
    /// joiner never falls back to an unpinned transfer.
    pub expected_shard_roots: Vec<ShardRootPin>,
}

/// FNV-1a, 64-bit. Stable across platforms and releases (unlike `DefaultHasher`),
/// so it is safe for fingerprints and persisted hashes.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Number of `u64` words in a `KVCompass` 1024-bit Bloom filter.
pub const KV_COMPASS_BLOOM_WORDS: usize = 16;

/// Advance a rolling FNV-1a PrefixKV block chain hash by one token block.
pub fn step_kv_chain_hash(parent_hash: u64, vocab_fingerprint: u64, tokens: &[u32]) -> u64 {
    let mut buf = Vec::with_capacity(16 + tokens.len() * 4);
    buf.extend_from_slice(&parent_hash.to_le_bytes());
    buf.extend_from_slice(&vocab_fingerprint.to_le_bytes());
    for &tok in tokens {
        buf.extend_from_slice(&tok.to_le_bytes());
    }
    fnv1a64(&buf)
}

/// Compute consecutive rolling chain hashes for complete `block_tokens`-sized blocks in `tokens`.
pub fn compute_kv_block_chain_hashes(
    vocab_fingerprint: u64,
    block_tokens: usize,
    tokens: &[u32],
) -> Vec<u64> {
    if block_tokens == 0 || tokens.len() < block_tokens {
        return Vec::new();
    }
    let num_blocks = tokens.len() / block_tokens;
    let mut hashes = Vec::with_capacity(num_blocks);
    let mut chain_hash = 0xcbf2_9ce4_8422_2325u64 ^ vocab_fingerprint;
    for b_idx in 0..num_blocks {
        let slice = &tokens[b_idx * block_tokens..(b_idx + 1) * block_tokens];
        chain_hash = step_kv_chain_hash(chain_hash, vocab_fingerprint, slice);
        hashes.push(chain_hash);
    }
    hashes
}

fn kv_bloom_bit_indices(chain_hash: u64) -> [usize; 3] {
    let total_bits = KV_COMPASS_BLOOM_WORDS * 64;
    let h1 = chain_hash;
    let h2 = chain_hash
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .rotate_left(21)
        ^ 0xa076_1d64_78bd_642f;
    let h3 = fnv1a64(&chain_hash.to_le_bytes()) ^ 0xe703_7ed1_a0b4_28db;
    [
        (h1 as usize) % total_bits,
        (h2 as usize) % total_bits,
        (h3 as usize) % total_bits,
    ]
}

/// Build a 1024-bit (`16 x u64`) `KVCompass` Bloom filter from PrefixKV block chain hashes.
pub fn kv_bloom_from_hashes(hashes: &[u64]) -> Vec<u64> {
    if hashes.is_empty() {
        return Vec::new();
    }
    let mut words = vec![0u64; KV_COMPASS_BLOOM_WORDS];
    for &h in hashes {
        for bit in kv_bloom_bit_indices(h) {
            words[bit / 64] |= 1u64 << (bit % 64);
        }
    }
    words
}

/// Test whether `chain_hash` may be present in a 1024-bit `KVCompass` Bloom filter.
pub fn kv_bloom_contains(bloom: &[u64], chain_hash: u64) -> bool {
    if bloom.len() != KV_COMPASS_BLOOM_WORDS {
        return false;
    }
    kv_bloom_bit_indices(chain_hash)
        .into_iter()
        .all(|bit| (bloom[bit / 64] & (1u64 << (bit % 64))) != 0)
}

/// Speculative batch of K candidate tokens for verification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeBatch {
    /// Candidate tokens [t1, t2, ..., tK]
    pub tokens: Vec<u32>,

    /// Session this batch belongs to
    pub session_id: SessionId,

    /// Sequence offset before drafting
    pub sequence_offset: u32,
}

/// Result of speculative verification: which tokens were accepted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerificationResult {
    /// Number of tokens accepted from the batch
    pub accepted_count: u32,

    /// Total tokens in the batch
    pub batch_size: u32,

    /// Target model's own token at the first rejected position (or the bonus
    /// token when the whole batch is accepted). Needed to make progress after
    /// a rejection.
    pub correction_token: Option<u32>,

    /// Logits of the first layer (for next token prediction)
    pub output_activations: Option<TensorPayload>,
}

/// Parameters for terminal-stage single-token sampling (avoids returning full-vocab `Fp32` logits).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TerminalSampleParams {
    /// Sampling temperature (`0.0` = greedy argmax; `> 0.0` = stochastic).
    pub temperature: f32,
    /// Nucleus sampling threshold in `(0.0, 1.0]` (`1.0` = disabled).
    pub top_p: f32,
    /// Top-k cutoff (`0` = disabled).
    pub top_k: u32,
    /// Deterministic PRNG seed for this sampling step.
    pub seed: u64,
    /// Optional number of top-k logprobs to return alongside the sampled token.
    #[serde(default)]
    pub top_logprobs: Option<u8>,
}

/// Compact `(token_id, logprob)` pair returned when `top_logprobs` is requested.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenLogprob {
    /// Vocabulary token ID.
    pub token_id: u32,
    /// Natural log-probability under the active sampling distribution.
    pub logprob: f32,
}

/// LSH centroid record published to DHT for federated retrieval.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LshCentroidRecord {
    /// LSH fingerprint (lossy hash of embedding cluster)
    pub centroid_hash: u64,

    /// Peer ID hosting these chunks
    pub peer_id: String,

    /// IPFS content hashes for encrypted chunks
    pub chunk_cids: Vec<String>,

    /// Embedding dimensionality
    pub embedding_dim: u16,

    /// Number of chunks in this record
    pub num_chunks: u32,
}

/// RAG query request with privacy-preserving LSH hash.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RagChunkQuery {
    /// LSH hash of query embedding (lossy; never raw embedding)
    pub query_lsh_hash: u64,

    /// Number of top-k results to retrieve
    pub top_k: u32,

    /// Session ID for correlation
    pub session_id: SessionId,
}

/// Signed per-round work accounting emitted by the gateway after successful
/// speculative verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkReceipt {
    pub peer_id: PeerId,
    pub session_id: SessionId,
    pub layer_range: LayerRange,
    pub verified_tokens: u32,
    pub timestamp_ms: u64,
    /// Raw Ed25519 signature bytes over [`Self::signing_payload`].
    pub signature: Vec<u8>,
}

impl WorkReceipt {
    pub fn unsigned(
        peer_id: PeerId,
        session_id: SessionId,
        layer_range: LayerRange,
        verified_tokens: u32,
        timestamp_ms: u64,
    ) -> Self {
        Self {
            peer_id,
            session_id,
            layer_range,
            verified_tokens,
            timestamp_ms,
            signature: Vec::new(),
        }
    }

    /// Canonical little-endian signing message verified by Rust, TypeScript, and Python SDKs.
    pub fn signing_payload(&self) -> Vec<u8> {
        // Length-prefix `peer_id` before fixed-width LE integers so field boundaries
        // are unambiguous without JSON/bincode overhead.
        let mut payload = Vec::with_capacity(self.peer_id.len() + 32);
        payload.extend_from_slice(&(self.peer_id.len() as u32).to_le_bytes());
        payload.extend_from_slice(self.peer_id.as_bytes());
        payload.extend_from_slice(&self.session_id.0.to_le_bytes());
        payload.extend_from_slice(&self.layer_range.start.to_le_bytes());
        payload.extend_from_slice(&self.layer_range.end.to_le_bytes());
        payload.extend_from_slice(&self.verified_tokens.to_le_bytes());
        payload.extend_from_slice(&self.timestamp_ms.to_le_bytes());
        payload
    }

    pub fn sign(&mut self, signing_key: &SigningKey) {
        let signature: Signature = signing_key.sign(&self.signing_payload());
        self.signature = signature.to_bytes().to_vec();
    }

    pub fn verify(&self, verifying_key: &VerifyingKey) -> bool {
        let Ok(bytes) = <[u8; 64]>::try_from(self.signature.as_slice()) else {
            return false;
        };
        let signature = Signature::from_bytes(&bytes);
        verifying_key
            .verify(&self.signing_payload(), &signature)
            .is_ok()
    }
}

/// Node role in the network.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NodeRole {
    ClientEdge,
    ComputeWorker,
    KnowledgeContributor,
    Hybrid,
}

#[cfg(test)]
#[path = "types_tests.rs"]
mod tests;
