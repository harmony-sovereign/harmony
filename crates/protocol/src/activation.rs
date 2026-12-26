//! Fixed-size 40-byte little-endian binary activation framing and pure-byte
//! tensor wire codecs (`F32`, `F16`, `Bf16`, `Int8PerToken`).

use crate::codec::{ActivationCodec, Fp16Codec, Int8PerTokenCodec};
use crate::serialization::MAX_FRAME_LEN;
use crate::wire_quant::ResolvedWirePrecision;
use crate::{DataType, ProtocolError, Result, SessionId, TensorPayload};
use bytes::{BufMut, Bytes, BytesMut};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};

/// Four-byte magic prefix identifying raw binary activation headers (`ASWT`).
pub const ACTIVATION_MAGIC: [u8; 4] = *b"ASWT";
/// Current inner binary activation header version.
pub const ACTIVATION_WIRE_VERSION: u8 = 1;
/// Exact encoded byte length of [`ActivationHeader`].
pub const ACTIVATION_HEADER_BYTES: usize = 40;
/// Maximum tensor rank (`shape.len()`) accepted for wire activations.
pub const MAX_ACTIVATION_RANK: usize = 4;
/// Default hard cap on sequence positions (`sequence_offset + seq_len`) accepted over the wire.
pub const MAX_WIRE_SEQ_LEN: u32 = 32_768;
/// Header flag bit (byte offset `7`) indicating interleaved per-token symmetric INT8 rows
/// (`[f32 scale LE][i8; hidden_dim]`).
pub const FLAG_QUANT_INT8: u8 = 0x02;
/// Bitmask of all recognized [`ActivationHeader::flags`] bits in `ASWT` v1.
pub const VALID_ACTIVATION_FLAGS: u8 = FLAG_QUANT_INT8;

/// Compute checked element count for a tensor `shape` with rank `<= MAX_ACTIVATION_RANK`.
pub fn checked_tensor_elements(shape: &[u32]) -> Result<usize> {
    if shape.len() > MAX_ACTIVATION_RANK {
        return Err(ProtocolError::InvalidActivation(format!(
            "activation ndim {} exceeds maximum {MAX_ACTIVATION_RANK}",
            shape.len()
        )));
    }
    if shape.is_empty() {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
        .ok_or_else(|| {
            ProtocolError::InvalidActivation("activation shape element count overflow".into())
        })
}

/// Wire tensor dtype tag encoded at byte offset `5` of [`ActivationHeader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum WireTensorDType {
    /// Unquantized little-endian IEEE-754 `f32`.
    F32 = 0,
    /// Little-endian IEEE-754 `f16` (finite values clamped to `±65504.0`).
    F16 = 1,
    /// Little-endian Brain Float16 (`bf16`).
    Bf16 = 2,
    /// Per-token symmetric INT8 (`[scales: T x f32 LE][quants: (T * H) x i8]`).
    Int8PerToken = 3,
    /// Little-endian `u32` token IDs.
    TokenIds = 4,
    /// Block-scaled symmetric INT8 (`DataType::Int8 { block_size }`).
    Int8Block = 5,
    /// Walsh-Hadamard rotated 4-bit block quantization (`DataType::HadamardInt4 { block_size }`).
    HadamardInt4 = 6,
    /// Block-scaled 4-bit quantization (`DataType::Int4 { block_size }`).
    Int4 = 7,
}

impl WireTensorDType {
    /// Decode a wire dtype byte tag, failing fast on unknown values.
    pub fn from_u8(tag: u8) -> Result<Self> {
        match tag {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Bf16),
            3 => Ok(Self::Int8PerToken),
            4 => Ok(Self::TokenIds),
            5 => Ok(Self::Int8Block),
            6 => Ok(Self::HadamardInt4),
            7 => Ok(Self::Int4),
            other => Err(ProtocolError::Frame(format!(
                "unknown activation wire dtype tag {other}"
            ))),
        }
    }

    /// Map a protocol [`DataType`] into its [`WireTensorDType`] and optional `block_size`.
    pub fn from_data_type(dtype: &DataType) -> (Self, Option<u16>) {
        match dtype {
            DataType::Fp32 => (Self::F32, None),
            DataType::Fp16 => (Self::F16, None),
            DataType::Bf16 => (Self::Bf16, None),
            DataType::Int8PerToken => (Self::Int8PerToken, None),
            DataType::TokenIds => (Self::TokenIds, None),
            DataType::Int8 { block_size } => (Self::Int8Block, Some(*block_size)),
            DataType::HadamardInt4 { block_size } => (Self::HadamardInt4, Some(*block_size)),
            DataType::Int4 { block_size } => (Self::Int4, Some(*block_size)),
        }
    }

    /// Reconstruct the protocol [`DataType`] from this wire tag and optional `block_size`.
    pub fn to_data_type(self, block_size: Option<u16>) -> Result<DataType> {
        match self {
            Self::F32 => Ok(DataType::Fp32),
            Self::F16 => Ok(DataType::Fp16),
            Self::Bf16 => Ok(DataType::Bf16),
            Self::Int8PerToken => Ok(DataType::Int8PerToken),
            Self::TokenIds => Ok(DataType::TokenIds),
            Self::Int8Block => Ok(DataType::Int8 {
                block_size: block_size.ok_or_else(|| {
                    ProtocolError::Frame("Int8Block activation frame missing block_size".into())
                })?,
            }),
            Self::HadamardInt4 => Ok(DataType::HadamardInt4 {
                block_size: block_size.ok_or_else(|| {
                    ProtocolError::Frame("HadamardInt4 activation frame missing block_size".into())
                })?,
            }),
            Self::Int4 => Ok(DataType::Int4 {
                block_size: block_size.ok_or_else(|| {
                    ProtocolError::Frame("Int4 activation frame missing block_size".into())
                })?,
            }),
        }
    }
}

/// Compute the expected raw byte length for `dtype` and `shape` before allocation.
pub fn expected_payload_len(dtype: WireTensorDType, shape: &[u32]) -> Result<usize> {
    if shape.len() > MAX_ACTIVATION_RANK {
        return Err(ProtocolError::Frame(format!(
            "activation ndim {} exceeds maximum {MAX_ACTIVATION_RANK}",
            shape.len()
        )));
    }
    let total_elems: usize = if shape.is_empty() {
        0
    } else {
        shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
            .ok_or_else(|| ProtocolError::Frame("activation shape element count overflow".into()))?
    };
    if total_elems == 0 {
        return Ok(0);
    }
    match dtype {
        WireTensorDType::F32 | WireTensorDType::TokenIds => total_elems
            .checked_mul(4)
            .ok_or_else(|| ProtocolError::Frame("activation byte size overflow".into())),
        WireTensorDType::F16 | WireTensorDType::Bf16 => total_elems
            .checked_mul(2)
            .ok_or_else(|| ProtocolError::Frame("activation byte size overflow".into())),
        WireTensorDType::Int8Block => Ok(total_elems),
        WireTensorDType::HadamardInt4 | WireTensorDType::Int4 => Ok(total_elems.div_ceil(2)),
        WireTensorDType::Int8PerToken => {
            let hidden_dim = shape.last().copied().unwrap_or(0) as usize;
            let rows = if shape.len() >= 2 && hidden_dim > 0 {
                total_elems / hidden_dim
            } else {
                1
            };
            rows.checked_mul(4)
                .and_then(|s| s.checked_add(total_elems))
                .ok_or_else(|| {
                    ProtocolError::Frame("Int8PerToken activation byte size overflow".into())
                })
        }
    }
}
/// Fixed-size 40-byte little-endian header describing a contiguous raw tensor payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActivationHeader {
    /// Four-byte magic (`*b"ASWT"`).
    pub magic: [u8; 4],
    /// Wire header version (`ACTIVATION_WIRE_VERSION = 1`).
    pub version: u8,
    /// Wire tensor dtype tag.
    pub dtype: WireTensorDType,
    /// Active rank in `0..=4`.
    pub ndim: u8,
    /// Reserved flags byte (must be `0` in v1).
    pub flags: u8,
    /// Inference session identifier.
    pub session_id: SessionId,
    /// Token position / sequence offset.
    pub seq_pos: u32,
    /// Fixed 4-element shape array; `shape[ndim..4]` must be `0`.
    pub shape: [u32; 4],
    /// Exact byte length of the raw payload immediately following this header.
    pub payload_len: u32,
}

impl ActivationHeader {
    /// Construct and validate an [`ActivationHeader`] with default (`0`) flags.
    pub fn new(
        dtype: WireTensorDType,
        session_id: SessionId,
        seq_pos: u32,
        shape_dims: &[u32],
        payload_len: usize,
    ) -> Result<Self> {
        Self::with_flags(dtype, 0, session_id, seq_pos, shape_dims, payload_len)
    }

    /// Construct and validate an [`ActivationHeader`] with explicit `flags`.
    pub fn with_flags(
        dtype: WireTensorDType,
        flags: u8,
        session_id: SessionId,
        seq_pos: u32,
        shape_dims: &[u32],
        payload_len: usize,
    ) -> Result<Self> {
        if flags & !VALID_ACTIVATION_FLAGS != 0 {
            return Err(ProtocolError::Frame(format!(
                "unsupported activation header flags {flags:#x}"
            )));
        }
        if (flags & FLAG_QUANT_INT8) != 0 && dtype != WireTensorDType::Int8PerToken {
            return Err(ProtocolError::Frame(format!(
                "FLAG_QUANT_INT8 is only valid for Int8PerToken dtype, got {dtype:?}"
            )));
        }
        if shape_dims.len() > 4 {
            return Err(ProtocolError::Frame(format!(
                "activation rank {} exceeds max 4",
                shape_dims.len()
            )));
        }
        let max_payload = MAX_FRAME_LEN.saturating_sub(ACTIVATION_HEADER_BYTES);
        if payload_len > max_payload {
            return Err(ProtocolError::Frame(format!(
                "activation payload {payload_len} exceeds max {max_payload}"
            )));
        }
        let expected = expected_payload_len(dtype, shape_dims)?;
        if expected != payload_len {
            return Err(ProtocolError::Frame(format!(
                "activation payload_len {payload_len} does not match expected {expected} for {dtype:?} shape {shape_dims:?}"
            )));
        }
        let mut shape = [0u32; 4];
        shape[..shape_dims.len()].copy_from_slice(shape_dims);
        Ok(Self {
            magic: ACTIVATION_MAGIC,
            version: ACTIVATION_WIRE_VERSION,
            dtype,
            ndim: shape_dims.len() as u8,
            flags,
            session_id,
            seq_pos,
            shape,
            payload_len: payload_len as u32,
        })
    }

    /// Build an [`ActivationHeader`] from a [`TensorPayload`] and [`SessionId`].
    pub fn from_payload(session_id: SessionId, payload: &TensorPayload) -> Result<Self> {
        let (wire_dtype, _) = WireTensorDType::from_data_type(&payload.dtype);
        let flags = if wire_dtype == WireTensorDType::Int8PerToken {
            FLAG_QUANT_INT8
        } else {
            0
        };
        Self::with_flags(
            wire_dtype,
            flags,
            session_id,
            payload.sequence_offset,
            &payload.shape,
            payload.data.len(),
        )
    }

    /// Encode this header into a fixed 40-byte little-endian array.
    pub fn encode_to_bytes(&self) -> [u8; ACTIVATION_HEADER_BYTES] {
        let mut out = [0u8; ACTIVATION_HEADER_BYTES];
        out[0..4].copy_from_slice(&self.magic);
        out[4] = self.version;
        out[5] = self.dtype as u8;
        out[6] = self.ndim;
        out[7] = self.flags;
        out[8..16].copy_from_slice(&self.session_id.0.to_le_bytes());
        out[16..20].copy_from_slice(&self.seq_pos.to_le_bytes());
        for (idx, dim) in self.shape.iter().enumerate() {
            let start = 20 + idx * 4;
            out[start..start + 4].copy_from_slice(&dim.to_le_bytes());
        }
        out[36..40].copy_from_slice(&self.payload_len.to_le_bytes());
        out
    }

    /// Append the 40-byte little-endian header into `dst`.
    pub fn encode_into(&self, dst: &mut BytesMut) {
        dst.put_slice(&self.encode_to_bytes());
    }

    /// Decode and validate a 40-byte header before any payload allocation.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < ACTIVATION_HEADER_BYTES {
            return Err(ProtocolError::Frame(format!(
                "truncated activation header: {} bytes (expected {ACTIVATION_HEADER_BYTES})",
                bytes.len()
            )));
        }
        let magic: [u8; 4] = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if magic != ACTIVATION_MAGIC {
            return Err(ProtocolError::Frame(format!(
                "invalid activation frame magic: expected ASWT, got {magic:02x?}"
            )));
        }
        let version = bytes[4];
        if version != ACTIVATION_WIRE_VERSION {
            return Err(ProtocolError::Frame(format!(
                "unsupported activation frame version {version} (expected {ACTIVATION_WIRE_VERSION})"
            )));
        }
        let dtype = WireTensorDType::from_u8(bytes[5])?;
        let ndim = bytes[6];
        if ndim > 4 {
            return Err(ProtocolError::Frame(format!(
                "invalid activation ndim {ndim} (expected <= 4)"
            )));
        }
        let flags = bytes[7];
        if flags & !VALID_ACTIVATION_FLAGS != 0 {
            return Err(ProtocolError::Frame(format!(
                "unsupported activation header flags {flags:#x}"
            )));
        }
        if (flags & FLAG_QUANT_INT8) != 0 && dtype != WireTensorDType::Int8PerToken {
            return Err(ProtocolError::Frame(format!(
                "FLAG_QUANT_INT8 is invalid for activation dtype {dtype:?}"
            )));
        }
        let session_id = SessionId(u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]));
        let seq_pos = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let mut shape = [0u32; 4];
        for (idx, slot) in shape.iter_mut().enumerate() {
            let start = 20 + idx * 4;
            *slot = u32::from_le_bytes([
                bytes[start],
                bytes[start + 1],
                bytes[start + 2],
                bytes[start + 3],
            ]);
        }
        if shape[ndim as usize..].iter().any(|&d| d != 0) {
            return Err(ProtocolError::Frame(format!(
                "non-zero trailing unused shape dimensions in {shape:?} for ndim={ndim}"
            )));
        }
        let payload_len = u32::from_le_bytes([bytes[36], bytes[37], bytes[38], bytes[39]]);
        let max_payload = MAX_FRAME_LEN.saturating_sub(ACTIVATION_HEADER_BYTES);
        if (payload_len as usize) > max_payload {
            return Err(ProtocolError::Frame(format!(
                "activation payload_len {payload_len} exceeds maximum {max_payload}"
            )));
        }
        let expected = expected_payload_len(dtype, &shape[..ndim as usize])?;
        if expected != payload_len as usize {
            return Err(ProtocolError::Frame(format!(
                "activation payload_len {payload_len} does not match expected {expected} for {dtype:?} shape {:?}",
                &shape[..ndim as usize]
            )));
        }
        Ok(Self {
            magic,
            version,
            dtype,
            ndim,
            flags,
            session_id,
            seq_pos,
            shape,
            payload_len,
        })
    }

    /// Return the active shape dimensions `shape[..ndim]`.
    pub fn shape_vec(&self) -> Vec<u32> {
        self.shape[..self.ndim as usize].to_vec()
    }
}

/// Encode `f32` values into little-endian raw bytes.
pub fn encode_f32_bytes(values: &[f32]) -> Result<Bytes> {
    #[cfg(target_endian = "little")]
    {
        Ok(Bytes::copy_from_slice(bytemuck::cast_slice(values)))
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut out = BytesMut::with_capacity(values.len() * 4);
        for v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        Ok(out.freeze())
    }
}

/// Decode little-endian `f32` raw bytes into `Vec<f32>`.
pub fn decode_f32_bytes(data: &[u8], expected_elems: usize) -> Result<Vec<f32>> {
    let expected_bytes = expected_elems
        .checked_mul(4)
        .ok_or_else(|| ProtocolError::TensorParse("f32 byte length overflow".into()))?;
    if data.len() != expected_bytes {
        return Err(ProtocolError::TensorParse(format!(
            "Fp32 payload length {} does not match expected {expected_bytes}",
            data.len()
        )));
    }
    Ok(data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

/// Encode finite `f32` values into little-endian IEEE-754 `f16` bytes (clamping `|v| > 65504.0`).
pub fn encode_f16_bytes(values: &[f32]) -> Result<Bytes> {
    let cap = values
        .len()
        .checked_mul(2)
        .ok_or_else(|| ProtocolError::TensorParse("f16 byte length overflow".into()))?;
    let mut out = BytesMut::with_capacity(cap);
    for &v in values {
        if !v.is_finite() {
            return Err(ProtocolError::TensorParse(
                "activations contain NaN/Inf".into(),
            ));
        }
        let clamped = v.clamp(-65504.0, 65504.0);
        out.extend_from_slice(&half::f16::from_f32(clamped).to_le_bytes());
    }
    Ok(out.freeze())
}

/// Decode little-endian IEEE-754 `f16` bytes into `Vec<f32>`.
pub fn decode_f16_bytes(data: &[u8], expected_elems: usize) -> Result<Vec<f32>> {
    let expected_bytes = expected_elems
        .checked_mul(2)
        .ok_or_else(|| ProtocolError::TensorParse("f16 byte length overflow".into()))?;
    if data.len() != expected_bytes {
        return Err(ProtocolError::TensorParse(format!(
            "Fp16 payload length {} does not match expected {expected_bytes}",
            data.len()
        )));
    }
    Ok(data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| half::f16::from_le_bytes(*c).to_f32())
        .collect())
}

/// Encode finite `f32` values into little-endian `bf16` bytes.
pub fn encode_bf16_bytes(values: &[f32]) -> Result<Bytes> {
    let cap = values
        .len()
        .checked_mul(2)
        .ok_or_else(|| ProtocolError::TensorParse("bf16 byte length overflow".into()))?;
    let mut out = BytesMut::with_capacity(cap);
    for &v in values {
        if !v.is_finite() {
            return Err(ProtocolError::TensorParse(
                "activations contain NaN/Inf".into(),
            ));
        }
        out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
    }
    Ok(out.freeze())
}

/// Decode little-endian `bf16` bytes into `Vec<f32>`.
pub fn decode_bf16_bytes(data: &[u8], expected_elems: usize) -> Result<Vec<f32>> {
    let expected_bytes = expected_elems
        .checked_mul(2)
        .ok_or_else(|| ProtocolError::TensorParse("bf16 byte length overflow".into()))?;
    if data.len() != expected_bytes {
        return Err(ProtocolError::TensorParse(format!(
            "Bf16 payload length {} does not match expected {expected_bytes}",
            data.len()
        )));
    }
    Ok(data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| half::bf16::from_le_bytes(*c).to_f32())
        .collect())
}

/// Encode `[rows, hidden_dim]` finite floats into interleaved per-token INT8 rows:
/// `[f32 scale LE (4 bytes)][i8; hidden_dim]` per row.
pub fn encode_int8_per_token_bytes(
    values: &[f32],
    rows: usize,
    hidden_dim: usize,
) -> Result<Bytes> {
    let total = rows
        .checked_mul(hidden_dim)
        .ok_or_else(|| ProtocolError::TensorParse("Int8PerToken element overflow".into()))?;
    if values.len() != total {
        return Err(ProtocolError::TensorParse(format!(
            "Int8PerToken value count {} != expected {total} ({rows}x{hidden_dim})",
            values.len()
        )));
    }
    if rows == 0 || hidden_dim == 0 {
        return Ok(Bytes::new());
    }
    let mut buf = Vec::new();
    Int8PerTokenCodec
        .encode(values, &[rows, hidden_dim], &mut buf)
        .map_err(|e| ProtocolError::TensorParse(e.to_string()))?;
    Ok(Bytes::from(buf))
}

/// Decode interleaved per-token INT8 rows (`[f32 scale LE (4 bytes)][i8; hidden_dim]` per row)
/// back into `Vec<f32>`.
pub fn decode_int8_per_token_bytes(
    data: &[u8],
    rows: usize,
    hidden_dim: usize,
) -> Result<Vec<f32>> {
    if rows == 0 || hidden_dim == 0 {
        if !data.is_empty() {
            return Err(ProtocolError::TensorParse(format!(
                "Int8PerToken payload length {} does not match expected 0",
                data.len()
            )));
        }
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    Int8PerTokenCodec
        .decode(data, &[rows, hidden_dim], &mut out)
        .map_err(|e| ProtocolError::TensorParse(e.to_string()))?;
    Ok(out)
}

/// Encode `[rows, hidden_dim]` finite floats in legacy v1 planar layout
/// (`[scales: rows x f32 LE][quants: (rows*hidden_dim) x i8]`, `flags == 0x00`).
pub fn encode_legacy_planar_int8_bytes(
    values: &[f32],
    rows: usize,
    hidden_dim: usize,
) -> Result<Bytes> {
    let total = rows
        .checked_mul(hidden_dim)
        .ok_or_else(|| ProtocolError::TensorParse("Int8PerToken element overflow".into()))?;
    if values.len() != total {
        return Err(ProtocolError::TensorParse(format!(
            "Int8PerToken value count {} != expected {total} ({rows}x{hidden_dim})",
            values.len()
        )));
    }
    if rows == 0 || hidden_dim == 0 {
        return Ok(Bytes::new());
    }
    let scale_bytes = rows
        .checked_mul(4)
        .ok_or_else(|| ProtocolError::TensorParse("Int8PerToken scale byte overflow".into()))?;
    let buf_len = scale_bytes
        .checked_add(total)
        .ok_or_else(|| ProtocolError::TensorParse("Int8PerToken byte overflow".into()))?;
    let mut buf = vec![0u8; buf_len];
    for r in 0..rows {
        let row = &values[r * hidden_dim..(r + 1) * hidden_dim];
        let mut max_abs = 0.0_f32;
        for &v in row {
            if !v.is_finite() {
                return Err(ProtocolError::TensorParse(
                    "activations contain NaN/Inf".into(),
                ));
            }
            max_abs = max_abs.max(v.abs());
        }
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
        let inv_scale = if max_abs > 0.0 { 127.0 / max_abs } else { 0.0 };
        buf[r * 4..(r + 1) * 4].copy_from_slice(&scale.to_le_bytes());
        let dst = &mut buf[scale_bytes + r * hidden_dim..scale_bytes + (r + 1) * hidden_dim];
        for (slot, &v) in dst.iter_mut().zip(row.iter()) {
            *slot = ((v * inv_scale).round().clamp(-127.0, 127.0) as i8) as u8;
        }
    }
    Ok(Bytes::from(buf))
}

/// Decode legacy v1 planar `[scales: rows x f32 LE][quants: (rows*hidden_dim) x i8]` back into `Vec<f32>`.
pub fn decode_legacy_planar_int8_bytes(
    data: &[u8],
    rows: usize,
    hidden_dim: usize,
) -> Result<Vec<f32>> {
    let total = rows
        .checked_mul(hidden_dim)
        .ok_or_else(|| ProtocolError::TensorParse("Int8PerToken element overflow".into()))?;
    let expected_bytes = rows
        .checked_mul(4)
        .and_then(|s| s.checked_add(total))
        .ok_or_else(|| ProtocolError::TensorParse("Int8PerToken byte overflow".into()))?;
    if data.len() != expected_bytes {
        return Err(ProtocolError::TensorParse(format!(
            "Int8PerToken payload length {} does not match expected {expected_bytes}",
            data.len()
        )));
    }
    if rows == 0 || hidden_dim == 0 {
        return Ok(Vec::new());
    }
    let scale_bytes = rows * 4;
    let mut out = Vec::with_capacity(total);
    for r in 0..rows {
        let s_off = r * 4;
        let scale = f32::from_le_bytes([
            data[s_off],
            data[s_off + 1],
            data[s_off + 2],
            data[s_off + 3],
        ]);
        if !scale.is_finite() {
            return Err(ProtocolError::TensorParse(
                "Int8PerToken row scale is NaN/Inf".into(),
            ));
        }
        let q_off = scale_bytes + r * hidden_dim;
        for &b in &data[q_off..q_off + hidden_dim] {
            out.push((b as i8) as f32 * scale);
        }
    }
    Ok(out)
}
/// Convert legacy v1 planar `[scales: rows x f32 LE][quants: (rows*hidden_dim) x i8]`
/// bytes into canonical interleaved `[f32 scale LE][i8; hidden_dim]` rows.
pub fn reinterleave_legacy_planar_int8(
    data: &[u8],
    rows: usize,
    hidden_dim: usize,
) -> Result<Bytes> {
    let total = rows
        .checked_mul(hidden_dim)
        .ok_or_else(|| ProtocolError::TensorParse("Int8PerToken element overflow".into()))?;
    let expected_bytes = rows
        .checked_mul(4)
        .and_then(|s| s.checked_add(total))
        .ok_or_else(|| ProtocolError::TensorParse("Int8PerToken byte overflow".into()))?;
    if data.len() != expected_bytes {
        return Err(ProtocolError::TensorParse(format!(
            "Int8PerToken payload length {} does not match expected {expected_bytes}",
            data.len()
        )));
    }
    if rows == 0 || hidden_dim == 0 {
        return Ok(Bytes::new());
    }
    let scale_bytes = rows * 4;
    let mut out = BytesMut::with_capacity(expected_bytes);
    for r in 0..rows {
        let s_off = r * 4;
        let scale = f32::from_le_bytes([
            data[s_off],
            data[s_off + 1],
            data[s_off + 2],
            data[s_off + 3],
        ]);
        if !scale.is_finite() {
            return Err(ProtocolError::TensorParse(
                "Int8PerToken row scale is NaN/Inf".into(),
            ));
        }
        out.extend_from_slice(&data[s_off..s_off + 4]);
        let q_off = scale_bytes + r * hidden_dim;
        out.extend_from_slice(&data[q_off..q_off + hidden_dim]);
    }
    Ok(out.freeze())
}

/// Encode `data` (`shape`) using `codec` into a complete `[40B ActivationHeader][payload]` frame.
pub fn encode_aswt_frame(
    session_id: SessionId,
    seq_pos: u32,
    data: &[f32],
    shape: &[usize],
    codec: &dyn ActivationCodec,
) -> Result<Vec<u8>> {
    if shape.len() > MAX_ACTIVATION_RANK {
        return Err(ProtocolError::Frame(format!(
            "activation rank {} exceeds max {MAX_ACTIVATION_RANK}",
            shape.len()
        )));
    }
    let mut shape_u32 = Vec::with_capacity(shape.len());
    for &dim in shape {
        let d = u32::try_from(dim)
            .map_err(|_| ProtocolError::Frame(format!("dimension {dim} exceeds u32")))?;
        shape_u32.push(d);
    }
    let mut payload = Vec::new();
    codec
        .encode(data, shape, &mut payload)
        .map_err(|e| ProtocolError::TensorParse(e.to_string()))?;
    let (dtype, flags) = match codec.precision() {
        ResolvedWirePrecision::Fp16 => (WireTensorDType::F16, 0u8),
        ResolvedWirePrecision::Int8 => (WireTensorDType::Int8PerToken, FLAG_QUANT_INT8),
    };
    let hdr =
        ActivationHeader::with_flags(dtype, flags, session_id, seq_pos, &shape_u32, payload.len())?;
    let mut out = Vec::with_capacity(ACTIVATION_HEADER_BYTES + payload.len());
    out.extend_from_slice(&hdr.encode_to_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}
/// Decode a complete `[40B ActivationHeader][payload]` frame into `(ActivationHeader, Vec<f32>)`,
/// dispatching on [`FLAG_QUANT_INT8`] and supporting legacy v1 `flags == 0x00` frames.
pub fn decode_aswt_frame(frame: &[u8]) -> Result<(ActivationHeader, Vec<f32>)> {
    let hdr = ActivationHeader::decode(frame)?;
    let payload_end = ACTIVATION_HEADER_BYTES
        .checked_add(hdr.payload_len as usize)
        .ok_or_else(|| ProtocolError::Frame("activation frame length overflow".into()))?;
    if frame.len() < payload_end {
        return Err(ProtocolError::Frame(format!(
            "truncated ASWT frame: {} bytes (expected {payload_end})",
            frame.len()
        )));
    }
    let payload = &frame[ACTIVATION_HEADER_BYTES..payload_end];
    let shape_u32 = hdr.shape_vec();
    let shape_usize: Vec<usize> = shape_u32.iter().map(|&d| d as usize).collect();
    let total = checked_tensor_elements(&shape_u32)?;
    let values = match hdr.dtype {
        WireTensorDType::F16 => {
            let mut out = Vec::new();
            Fp16Codec
                .decode(payload, &shape_usize, &mut out)
                .map_err(|e| ProtocolError::TensorParse(e.to_string()))?;
            out
        }
        WireTensorDType::Int8PerToken => {
            if (hdr.flags & FLAG_QUANT_INT8) != 0 {
                let mut out = Vec::new();
                Int8PerTokenCodec
                    .decode(payload, &shape_usize, &mut out)
                    .map_err(|e| ProtocolError::TensorParse(e.to_string()))?;
                out
            } else {
                let hidden_dim = shape_usize.last().copied().unwrap_or(0);
                let rows = if shape_usize.len() >= 2 && hidden_dim > 0 {
                    total / hidden_dim
                } else if hidden_dim > 0 {
                    1
                } else {
                    0
                };
                decode_legacy_planar_int8_bytes(payload, rows, hidden_dim)?
            }
        }
        WireTensorDType::F32 => decode_f32_bytes(payload, total)?,
        WireTensorDType::Bf16 => decode_bf16_bytes(payload, total)?,
        other => {
            return Err(ProtocolError::UnsupportedDtype(format!(
                "decode_aswt_frame does not support {other:?}"
            )));
        }
    };
    Ok((hdr, values))
}

/// Snapshot of lock-free outbound `ASWT` wire compression telemetry counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AswtWireSnapshot {
    /// FP16-equivalent uncompressed activation payload bytes (`num_elements * 2`).
    pub bytes_sent_raw: u64,
    /// Actual wire activation payload bytes sent after codec selection.
    pub bytes_sent_wire: u64,
    /// Outbound binary activation frames encoded with `Int8PerToken`.
    pub frames_int8: u64,
    /// Outbound binary activation frames encoded with `Fp16`.
    pub frames_fp16: u64,
    /// Automatic per-hop capability downgrades from `Int8PerToken` to `Fp16`.
    pub fp16_fallbacks: u64,
}

/// Lock-free atomic telemetry counters for outbound `ASWT` binary activation frames.
#[derive(Debug, Default)]
pub struct AswtWireTelemetry {
    bytes_sent_raw: AtomicU64,
    bytes_sent_wire: AtomicU64,
    frames_int8: AtomicU64,
    frames_fp16: AtomicU64,
    fp16_fallbacks: AtomicU64,
}

impl AswtWireTelemetry {
    /// Record an automatic per-hop fallback from `Int8PerToken` to `Fp16`
    /// because the downstream peer lacked ASWT v1 quantization support.
    pub fn record_fp16_fallback(&self) {
        self.fp16_fallbacks.fetch_add(1, Ordering::Relaxed);
    }

    /// Record an outbound activation tensor payload (`Fp16` or `Int8PerToken`).
    pub fn record_outbound(&self, payload: &TensorPayload) {
        if payload.data.is_empty() {
            return;
        }
        let Ok(elems) = checked_tensor_elements(&payload.shape) else {
            return;
        };
        let raw_fp16_bytes = (elems as u64).saturating_mul(2);
        let wire_bytes = payload.data.len() as u64;
        match payload.dtype {
            DataType::Fp16 => {
                self.frames_fp16.fetch_add(1, Ordering::Relaxed);
                self.bytes_sent_raw
                    .fetch_add(raw_fp16_bytes, Ordering::Relaxed);
                self.bytes_sent_wire
                    .fetch_add(wire_bytes, Ordering::Relaxed);
            }
            DataType::Int8PerToken => {
                self.frames_int8.fetch_add(1, Ordering::Relaxed);
                self.bytes_sent_raw
                    .fetch_add(raw_fp16_bytes, Ordering::Relaxed);
                self.bytes_sent_wire
                    .fetch_add(wire_bytes, Ordering::Relaxed);
            }
            _ => {}
        }
    }

    /// Capture a consistent point-in-time snapshot of the telemetry counters.
    pub fn snapshot(&self) -> AswtWireSnapshot {
        AswtWireSnapshot {
            bytes_sent_raw: self.bytes_sent_raw.load(Ordering::Relaxed),
            bytes_sent_wire: self.bytes_sent_wire.load(Ordering::Relaxed),
            frames_int8: self.frames_int8.load(Ordering::Relaxed),
            frames_fp16: self.frames_fp16.load(Ordering::Relaxed),
            fp16_fallbacks: self.fp16_fallbacks.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
#[path = "activation_tests.rs"]
mod tests;
