//! Block-quantized KV-cache codecs (`F16`, `Q8_0`, `Q4_0`) and KIVI extension seam.
//!
//! All hot-path functions operate on caller-provided pre-allocated `&[f32]` / `&mut [u8]`
//! slices with zero per-token heap allocations and full compatibility with CPU and
//! older GPUs (`sm_61` GTX 1070 / `sm_75` GTX 1660, no `bf16` kernels).

use crate::{ComputeError, Result};
use half::f16;
use protocol::{KvCacheDType, KV_Q4_0_BLOCK_BYTES, KV_Q8_0_BLOCK_BYTES, KV_QUANT_BLOCK_SIZE};
use zeroize::{Zeroize, ZeroizeOnDrop};

/// Strategy selector for KV-cache quantization layout.
///
/// Provides the extension seam for future KIVI asymmetric per-channel Key /
/// per-token Value layouts without coupling M2's block-wise codecs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvLayoutStrategy {
    /// Standard M2 per-token, per-head block-wise layout (`F16`, `Q8_0`, `Q4_0`).
    #[default]
    BlockWise,
    /// Extension seam for future KIVI per-channel Key / per-token Value quantization
    /// with an unquantized `residual_len` window (kernels deferred beyond M2).
    KiviPerChannelKeyPerTokenValue { residual_len: usize },
}

/// Trait describing a KV-cache layout strategy for pluggable quantization backends.
pub trait KvLayoutCodec: Send + Sync {
    /// Return the layout strategy implemented by this codec.
    fn strategy(&self) -> KvLayoutStrategy;

    /// Human-readable description for telemetry and diagnostics.
    fn describe(&self) -> &'static str;
}

/// Standard block-wise KV-cache layout codec (`F16` / `Q8_0` / `Q4_0`).
#[derive(Debug, Clone, Copy, Default)]
pub struct StandardBlockLayout;

impl KvLayoutCodec for StandardBlockLayout {
    fn strategy(&self) -> KvLayoutStrategy {
        KvLayoutStrategy::BlockWise
    }

    fn describe(&self) -> &'static str {
        "block-wise-32 (f16/q8_0/q4_0)"
    }
}

/// One `Q8_0` block: 32 symmetric 8-bit signed values + 1 `f16` scale (`34` bytes).
#[derive(Debug, Clone, PartialEq, Eq, Zeroize, ZeroizeOnDrop)]
pub struct KvBlockQ8_0 {
    /// Little-endian `f16` scale (`amax / 127.0`).
    pub scale_bits: u16,
    /// Quantized `i8` elements in `[-127, 127]`.
    pub qs: [i8; KV_QUANT_BLOCK_SIZE],
}

impl KvBlockQ8_0 {
    /// Quantize 32 `f32` values into a [`KvBlockQ8_0`].
    pub fn quantize(src: &[f32; KV_QUANT_BLOCK_SIZE]) -> Self {
        let mut amax = 0.0f32;
        for &v in src {
            let av = if v.is_finite() { v.abs() } else { 0.0 };
            if av > amax {
                amax = av;
            }
        }
        let d = f16::from_f32(amax / 127.0);
        let d_f32 = d.to_f32();
        let inv_d = if d_f32 == 0.0 { 0.0 } else { 1.0 / d_f32 };
        let mut qs = [0i8; KV_QUANT_BLOCK_SIZE];
        for (dst, &v) in qs.iter_mut().zip(src.iter()) {
            let clean = if v.is_finite() { v } else { 0.0 };
            *dst = (clean * inv_d).round().clamp(-127.0, 127.0) as i8;
        }
        Self {
            scale_bits: d.to_bits(),
            qs,
        }
    }

    /// Dequantize this block into 32 `f32` values.
    pub fn dequantize(&self, dst: &mut [f32; KV_QUANT_BLOCK_SIZE]) {
        let d = f16::from_bits(self.scale_bits).to_f32();
        for (out, &q) in dst.iter_mut().zip(self.qs.iter()) {
            *out = f32::from(q) * d;
        }
    }

    /// Serialize into a fixed `34`-byte array (`[scale_lo, scale_hi, qs...]`).
    pub fn to_bytes(&self) -> [u8; KV_Q8_0_BLOCK_BYTES] {
        let mut out = [0u8; KV_Q8_0_BLOCK_BYTES];
        let s = self.scale_bits.to_le_bytes();
        out[0] = s[0];
        out[1] = s[1];
        for (i, &q) in self.qs.iter().enumerate() {
            out[2 + i] = q as u8;
        }
        out
    }

    /// Deserialize from a `34`-byte slice.
    pub fn from_bytes(bytes: &[u8; KV_Q8_0_BLOCK_BYTES]) -> Self {
        let scale_bits = u16::from_le_bytes([bytes[0], bytes[1]]);
        let mut qs = [0i8; KV_QUANT_BLOCK_SIZE];
        for (i, &b) in bytes[2..].iter().enumerate() {
            qs[i] = b as i8;
        }
        Self { scale_bits, qs }
    }
}

/// One `Q4_0` block: 16 packed nibble bytes (32 4-bit values) + 1 `f16` scale (`18` bytes).
#[derive(Debug, Clone, PartialEq, Eq, Zeroize, ZeroizeOnDrop)]
pub struct KvBlockQ4_0 {
    /// Little-endian `f16` scale (`max_signed / -8.0`).
    pub scale_bits: u16,
    /// Packed 4-bit unsigned offsets (`0..=15`, representing `-8..=+7`).
    pub qs: [u8; KV_QUANT_BLOCK_SIZE / 2],
}

impl KvBlockQ4_0 {
    /// Quantize 32 `f32` values into a [`KvBlockQ4_0`].
    pub fn quantize(src: &[f32; KV_QUANT_BLOCK_SIZE]) -> Self {
        let mut amax = 0.0f32;
        let mut max_signed = 0.0f32;
        for &v in src {
            let clean = if v.is_finite() { v } else { 0.0 };
            let av = clean.abs();
            if av > amax {
                amax = av;
                max_signed = clean;
            }
        }
        let d = f16::from_f32(max_signed / -8.0);
        let d_f32 = d.to_f32();
        let inv_d = if d_f32 == 0.0 { 0.0 } else { 1.0 / d_f32 };
        let half = KV_QUANT_BLOCK_SIZE / 2;
        let mut qs = [0u8; KV_QUANT_BLOCK_SIZE / 2];
        for j in 0..half {
            let v0 = if src[j].is_finite() { src[j] } else { 0.0 };
            let v1 = if src[j + half].is_finite() {
                src[j + half]
            } else {
                0.0
            };
            let q0 = ((v0 * inv_d + 8.5) as i32).clamp(0, 15) as u8;
            let q1 = ((v1 * inv_d + 8.5) as i32).clamp(0, 15) as u8;
            qs[j] = q0 | (q1 << 4);
        }
        Self {
            scale_bits: d.to_bits(),
            qs,
        }
    }

    /// Dequantize this block into 32 `f32` values.
    pub fn dequantize(&self, dst: &mut [f32; KV_QUANT_BLOCK_SIZE]) {
        let d = f16::from_bits(self.scale_bits).to_f32();
        let half = KV_QUANT_BLOCK_SIZE / 2;
        for (j, &packed) in self.qs.iter().enumerate() {
            let q0 = i32::from(packed & 0x0F) - 8;
            let q1 = i32::from(packed >> 4) - 8;
            dst[j] = q0 as f32 * d;
            dst[j + half] = q1 as f32 * d;
        }
    }

    /// Serialize into a fixed `18`-byte array (`[scale_lo, scale_hi, qs...]`).
    pub fn to_bytes(&self) -> [u8; KV_Q4_0_BLOCK_BYTES] {
        let mut out = [0u8; KV_Q4_0_BLOCK_BYTES];
        let s = self.scale_bits.to_le_bytes();
        out[0] = s[0];
        out[1] = s[1];
        out[2..].copy_from_slice(&self.qs);
        out
    }

    /// Deserialize from an `18`-byte slice.
    pub fn from_bytes(bytes: &[u8; KV_Q4_0_BLOCK_BYTES]) -> Self {
        let scale_bits = u16::from_le_bytes([bytes[0], bytes[1]]);
        let mut qs = [0u8; KV_QUANT_BLOCK_SIZE / 2];
        qs.copy_from_slice(&bytes[2..]);
        Self { scale_bits, qs }
    }
}

/// Quantize `src` (`head_dim` `f32` elements) into pre-allocated `out` using `dtype`.
pub fn quantize_kv_row(dtype: KvCacheDType, src: &[f32], out: &mut [u8]) -> Result<()> {
    let expected_bytes = dtype
        .row_bytes(src.len())
        .map_err(|e| ComputeError::KvCacheError(e.to_string()))?;
    if out.len() != expected_bytes {
        return Err(ComputeError::KvCacheError(format!(
            "quantize_kv_row output buffer len {} != expected {expected_bytes}",
            out.len()
        )));
    }
    match dtype {
        KvCacheDType::F16 => {
            let (chunks, _) = out.as_chunks_mut::<2>();
            for (dst, &v) in chunks.iter_mut().zip(src.iter()) {
                *dst = f16::from_f32(v).to_le_bytes();
            }
        }
        KvCacheDType::Q8_0 => {
            let (src_blocks, _) = src.as_chunks::<KV_QUANT_BLOCK_SIZE>();
            let (dst_blocks, _) = out.as_chunks_mut::<KV_Q8_0_BLOCK_BYTES>();
            for (blk_src, blk_dst) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
                *blk_dst = KvBlockQ8_0::quantize(blk_src).to_bytes();
            }
        }
        KvCacheDType::Q4_0 => {
            let (src_blocks, _) = src.as_chunks::<KV_QUANT_BLOCK_SIZE>();
            let (dst_blocks, _) = out.as_chunks_mut::<KV_Q4_0_BLOCK_BYTES>();
            for (blk_src, blk_dst) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
                *blk_dst = KvBlockQ4_0::quantize(blk_src).to_bytes();
            }
        }
    }
    Ok(())
}

/// Dequantize `src` bytes into pre-allocated `out` (`head_dim` `f32` elements) using `dtype`.
pub fn dequantize_kv_row(dtype: KvCacheDType, src: &[u8], out: &mut [f32]) -> Result<()> {
    let expected_bytes = dtype
        .row_bytes(out.len())
        .map_err(|e| ComputeError::KvCacheError(e.to_string()))?;
    if src.len() != expected_bytes {
        return Err(ComputeError::KvCacheError(format!(
            "dequantize_kv_row input buffer len {} != expected {expected_bytes}",
            src.len()
        )));
    }
    match dtype {
        KvCacheDType::F16 => {
            let (chunks, _) = src.as_chunks::<2>();
            for (b, dst) in chunks.iter().zip(out.iter_mut()) {
                *dst = f16::from_le_bytes(*b).to_f32();
            }
        }
        KvCacheDType::Q8_0 => {
            let (src_blocks, _) = src.as_chunks::<KV_Q8_0_BLOCK_BYTES>();
            let (dst_blocks, _) = out.as_chunks_mut::<KV_QUANT_BLOCK_SIZE>();
            for (blk_src, blk_dst) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
                KvBlockQ8_0::from_bytes(blk_src).dequantize(blk_dst);
            }
        }
        KvCacheDType::Q4_0 => {
            let (src_blocks, _) = src.as_chunks::<KV_Q4_0_BLOCK_BYTES>();
            let (dst_blocks, _) = out.as_chunks_mut::<KV_QUANT_BLOCK_SIZE>();
            for (blk_src, blk_dst) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
                KvBlockQ4_0::from_bytes(blk_src).dequantize(blk_dst);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
