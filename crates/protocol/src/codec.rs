//! Modular activation wire codecs (`Fp16Codec`, `Int8PerTokenCodec`) behind
//! the [`ActivationCodec`] trait.

use crate::wire_quant::ResolvedWirePrecision;
use thiserror::Error;

/// Errors returned by [`ActivationCodec`] implementations on encode or decode.
#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum CodecError {
    /// Shape rank or trailing hidden dimension is invalid for the codec.
    #[error("invalid tensor shape {0:?}: expected non-zero dimensions")]
    InvalidShape(Vec<usize>),
    /// Input float slice length does not match `shape.iter().product()`.
    #[error("element count mismatch: shape {shape:?} expects {expected} elements, got {actual}")]
    ElementCountMismatch {
        /// Declared tensor shape.
        shape: Vec<usize>,
        /// Product of shape dimensions.
        expected: usize,
        /// Actual slice length provided.
        actual: usize,
    },
    /// Encoded payload byte length does not match the expected wire layout for `shape`.
    #[error("invalid encoded payload length {actual} bytes (expected {expected} bytes)")]
    InvalidLength {
        /// Expected byte count.
        expected: usize,
        /// Actual byte count.
        actual: usize,
    },
    /// Input tensor or quantized row scale contains `NaN` or `±Inf`.
    #[error("non-finite floating-point value encountered during wire codec operation")]
    NonFinite,
}

/// Pluggable byte-level codec for activation tensors carried over `ASWT` wire frames.
pub trait ActivationCodec: Send + Sync {
    /// Concrete wire precision implemented by this codec.
    fn precision(&self) -> ResolvedWirePrecision;

    /// Encode `f32` activation tensor values with `shape` into `out` (clearing `out` first).
    fn encode(
        &self,
        data: &[f32],
        shape: &[usize],
        out: &mut Vec<u8>,
    ) -> std::result::Result<(), CodecError>;

    /// Decode wire `payload` bytes for `shape` back into `f32` values in `out` (clearing `out` first).
    fn decode(
        &self,
        payload: &[u8],
        shape: &[usize],
        out: &mut Vec<f32>,
    ) -> std::result::Result<(), CodecError>;
}

fn checked_shape_elements(
    shape: &[usize],
    min_rank: usize,
) -> std::result::Result<(usize, usize), CodecError> {
    if shape.len() < min_rank {
        return Err(CodecError::InvalidShape(shape.to_vec()));
    }
    let hidden_dim = shape.last().copied().unwrap_or(0);
    if hidden_dim == 0 {
        return Err(CodecError::InvalidShape(shape.to_vec()));
    }
    let total = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| CodecError::InvalidShape(shape.to_vec()))?;
    Ok((total, hidden_dim))
}

/// IEEE-754 `f16` wire codec (`2 * num_elements` bytes, little-endian, clamped to `±65504.0`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Fp16Codec;

impl ActivationCodec for Fp16Codec {
    fn precision(&self) -> ResolvedWirePrecision {
        ResolvedWirePrecision::Fp16
    }

    fn encode(
        &self,
        data: &[f32],
        shape: &[usize],
        out: &mut Vec<u8>,
    ) -> std::result::Result<(), CodecError> {
        let (total, _) = checked_shape_elements(shape, 1)?;
        if data.len() != total {
            return Err(CodecError::ElementCountMismatch {
                shape: shape.to_vec(),
                expected: total,
                actual: data.len(),
            });
        }
        let expected_bytes = total
            .checked_mul(2)
            .ok_or_else(|| CodecError::InvalidShape(shape.to_vec()))?;
        out.clear();
        out.reserve(expected_bytes);
        for &v in data {
            if !v.is_finite() {
                out.clear();
                return Err(CodecError::NonFinite);
            }
            let clamped = v.clamp(-65504.0, 65504.0);
            out.extend_from_slice(&half::f16::from_f32(clamped).to_le_bytes());
        }
        Ok(())
    }

    fn decode(
        &self,
        payload: &[u8],
        shape: &[usize],
        out: &mut Vec<f32>,
    ) -> std::result::Result<(), CodecError> {
        let (total, _) = checked_shape_elements(shape, 1)?;
        let expected_bytes = total
            .checked_mul(2)
            .ok_or_else(|| CodecError::InvalidShape(shape.to_vec()))?;
        if payload.len() != expected_bytes {
            return Err(CodecError::InvalidLength {
                expected: expected_bytes,
                actual: payload.len(),
            });
        }
        out.clear();
        out.reserve(total);
        for pair in payload.as_chunks::<2>().0 {
            let val = half::f16::from_le_bytes(*pair).to_f32();
            if !val.is_finite() {
                out.clear();
                return Err(CodecError::NonFinite);
            }
            out.push(val);
        }
        Ok(())
    }
}
/// Per-token symmetric INT8 wire codec using interleaved rows:
/// `[f32 scale LE (4 bytes)][i8; hidden_dim]` per token row.
#[derive(Debug, Clone, Copy, Default)]
pub struct Int8PerTokenCodec;

impl ActivationCodec for Int8PerTokenCodec {
    fn precision(&self) -> ResolvedWirePrecision {
        ResolvedWirePrecision::Int8
    }

    fn encode(
        &self,
        data: &[f32],
        shape: &[usize],
        out: &mut Vec<u8>,
    ) -> std::result::Result<(), CodecError> {
        let (total, hidden_dim) = checked_shape_elements(shape, 2)?;
        if data.len() != total {
            return Err(CodecError::ElementCountMismatch {
                shape: shape.to_vec(),
                expected: total,
                actual: data.len(),
            });
        }
        let num_tokens = total / hidden_dim;
        let row_stride = 4usize
            .checked_add(hidden_dim)
            .ok_or_else(|| CodecError::InvalidShape(shape.to_vec()))?;
        let expected_bytes = num_tokens
            .checked_mul(row_stride)
            .ok_or_else(|| CodecError::InvalidShape(shape.to_vec()))?;
        out.clear();
        out.reserve(expected_bytes);

        for row in data.chunks_exact(hidden_dim) {
            let mut absmax = 0.0_f32;
            for &v in row {
                if !v.is_finite() {
                    out.clear();
                    return Err(CodecError::NonFinite);
                }
                absmax = absmax.max(v.abs());
            }
            let scale = if absmax == 0.0 {
                1.0_f32
            } else {
                absmax / 127.0_f32
            };
            out.extend_from_slice(&scale.to_le_bytes());
            if absmax == 0.0 {
                out.resize(out.len() + hidden_dim, 0);
            } else {
                for &v in row {
                    let q = (v / scale).round().clamp(-127.0, 127.0) as i8;
                    out.push(q as u8);
                }
            }
        }
        Ok(())
    }

    fn decode(
        &self,
        payload: &[u8],
        shape: &[usize],
        out: &mut Vec<f32>,
    ) -> std::result::Result<(), CodecError> {
        let (total, hidden_dim) = checked_shape_elements(shape, 2)?;
        let num_tokens = total / hidden_dim;
        let row_stride = 4usize
            .checked_add(hidden_dim)
            .ok_or_else(|| CodecError::InvalidShape(shape.to_vec()))?;
        let expected_bytes =
            num_tokens
                .checked_mul(row_stride)
                .ok_or(CodecError::InvalidLength {
                    expected: usize::MAX,
                    actual: payload.len(),
                })?;
        if payload.len() != expected_bytes {
            return Err(CodecError::InvalidLength {
                expected: expected_bytes,
                actual: payload.len(),
            });
        }
        out.clear();
        out.reserve(total);
        for row in payload.chunks_exact(row_stride) {
            let scale = f32::from_le_bytes([row[0], row[1], row[2], row[3]]);
            if !scale.is_finite() {
                out.clear();
                return Err(CodecError::NonFinite);
            }
            for &b in &row[4..] {
                out.push((b as i8) as f32 * scale);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "codec_tests.rs"]
mod tests;
