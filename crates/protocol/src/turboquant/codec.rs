//! TurboQuant vector encoding, decoding, batch containers, and unbiased asymmetric
//! inner-product scoring (`PolarQuant + 1-bit QJL`).

use super::codebook::{codebook_24, codebook_8, BitReader, BitWriter};
use super::math::{
    f16_bits_to_f32, f32_to_f16_bits, padded_hadamard_dim, walsh_hadamard_rotate,
    walsh_hadamard_unrotate,
};
use super::{TurboQuantPrecision, TURBOQUANT_POLAR_SEED, TURBOQUANT_QJL_SEED};
use crate::{ProtocolError, Result};
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use std::f32::consts::{FRAC_PI_2, PI};

/// Maximum supported unpadded vector dimensionality in a [`TurboQuantBatch`].
pub const MAX_TURBOQUANT_DIM: usize = 16_384;

/// Default upper bound on row count accepted in a single [`TurboQuantBatch`].
pub const MAX_TURBOQUANT_BATCH_ROWS: usize = 1_048_576;

/// Compact serialized representation of a single vector under TurboQuant.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurboQuantVector {
    /// Original unpadded dimensionality of the encoded vector.
    pub orig_dim: u16,
    /// PolarQuant precision preset used to pack `polar_packed`.
    pub precision: TurboQuantPrecision,
    /// Global L2 norm encoded as IEEE-754 `f16` bits.
    pub norm_f16: u16,
    /// Normalized unbiased QJL projection scale (`qjl_scale / (norm / sqrt(P))` in `[0, 1.5]` -> `u8`).
    pub qjl_scale_u8: u8,
    /// Bit-packed Stage-1 PolarQuant centroid indices.
    pub polar_packed: Vec<u8>,
    /// Bit-packed Stage-2 1-bit QJL residual sign projections.
    pub qjl_signs: Vec<u8>,
}

impl TurboQuantVector {
    /// Total serialized memory/wire footprint in bytes.
    pub fn wire_bytes(&self) -> usize {
        3 + self.polar_packed.len() + self.qjl_signs.len()
    }
}

/// Packed multi-vector TurboQuant buffer (used for KV caches and batch transfers).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurboQuantBatch {
    /// Number of vectors packed in this batch.
    pub count: u32,
    /// Original unpadded dimensionality per row.
    pub orig_dim: u16,
    /// PolarQuant precision preset shared by all rows.
    pub precision: TurboQuantPrecision,
    /// Global L2 norm (`f16`) per row.
    pub norms_f16: Vec<u16>,
    /// Unbiased QJL scale ratio (`u8`) per row.
    pub qjl_scales_u8: Vec<u8>,
    /// Contiguous packed PolarQuant codes (`polar_row_bytes * count`).
    pub polar_data: Bytes,
    /// Contiguous packed 1-bit QJL signs (`qjl_row_bytes * count`).
    pub qjl_data: Bytes,
    /// PolarQuant byte stride per row.
    pub polar_row_bytes: u16,
    /// 1-bit QJL byte stride per row.
    pub qjl_row_bytes: u16,
}

impl TurboQuantBatch {
    /// Total memory/wire footprint in bytes across norms, scales, and packed buffers.
    pub fn wire_bytes(&self) -> usize {
        self.norms_f16.len() * 2
            + self.qjl_scales_u8.len()
            + self.polar_data.len()
            + self.qjl_data.len()
    }

    /// Number of packed rows in this batch.
    pub fn len(&self) -> usize {
        self.count as usize
    }

    /// Whether the batch holds zero rows.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Validate all structural, dimension, stride, and buffer-length invariants
    /// before indexing or dispatching to parallel kernels.
    pub fn validate(&self, max_rows: usize, expected_dim: Option<usize>) -> Result<()> {
        let count = self.count as usize;
        if count > max_rows {
            return Err(ProtocolError::Serialization(format!(
                "TurboQuantBatch count {count} exceeds max_rows {max_rows}"
            )));
        }

        let orig_dim = self.orig_dim as usize;
        if orig_dim > MAX_TURBOQUANT_DIM {
            return Err(ProtocolError::Serialization(format!(
                "TurboQuantBatch orig_dim {orig_dim} exceeds max {MAX_TURBOQUANT_DIM}"
            )));
        }

        if count == 0 {
            if let Some(d) = expected_dim {
                if orig_dim != 0 && orig_dim != d {
                    return Err(ProtocolError::Serialization(format!(
                        "TurboQuantBatch orig_dim {orig_dim} does not match expected {d}"
                    )));
                }
            }
            if !self.norms_f16.is_empty()
                || !self.qjl_scales_u8.is_empty()
                || !self.polar_data.is_empty()
                || !self.qjl_data.is_empty()
            {
                return Err(ProtocolError::Serialization(
                    "empty TurboQuantBatch (count == 0) must not carry non-empty buffers".into(),
                ));
            }
            if orig_dim == 0 {
                if self.polar_row_bytes != 0 || self.qjl_row_bytes != 0 {
                    return Err(ProtocolError::Serialization(
                        "TurboQuantBatch with orig_dim == 0 must have zero row byte strides".into(),
                    ));
                }
            } else {
                let (expected_p, expected_q) =
                    TurboQuantCodec::new(self.precision).row_byte_sizes(orig_dim);
                let zero_strides = self.polar_row_bytes == 0 && self.qjl_row_bytes == 0;
                let matching_strides = usize::from(self.polar_row_bytes) == expected_p
                    && usize::from(self.qjl_row_bytes) == expected_q;
                if !zero_strides && !matching_strides {
                    return Err(ProtocolError::Serialization(format!(
                        "TurboQuantBatch row strides ({}, {}) invalid for orig_dim={orig_dim} (expected ({expected_p}, {expected_q}) or (0, 0))",
                        self.polar_row_bytes, self.qjl_row_bytes
                    )));
                }
            }
            return Ok(());
        }

        if orig_dim == 0 {
            return Err(ProtocolError::Serialization(
                "non-empty TurboQuantBatch must have orig_dim > 0".into(),
            ));
        }
        if let Some(d) = expected_dim {
            if orig_dim != d {
                return Err(ProtocolError::Serialization(format!(
                    "TurboQuantBatch orig_dim {orig_dim} does not match expected {d}"
                )));
            }
        }

        let (expected_p, expected_q) =
            TurboQuantCodec::new(self.precision).row_byte_sizes(orig_dim);
        if usize::from(self.polar_row_bytes) != expected_p
            || usize::from(self.qjl_row_bytes) != expected_q
        {
            return Err(ProtocolError::Serialization(format!(
                "TurboQuantBatch row strides ({}, {}) do not match expected ({expected_p}, {expected_q}) for orig_dim={orig_dim} precision={:?}",
                self.polar_row_bytes, self.qjl_row_bytes, self.precision
            )));
        }

        let total_p_bytes = count.checked_mul(expected_p).ok_or_else(|| {
            ProtocolError::Serialization("TurboQuantBatch polar byte size overflow".into())
        })?;
        let total_q_bytes = count.checked_mul(expected_q).ok_or_else(|| {
            ProtocolError::Serialization("TurboQuantBatch qjl byte size overflow".into())
        })?;

        if self.norms_f16.len() != count {
            return Err(ProtocolError::Serialization(format!(
                "TurboQuantBatch norms_f16 length {} does not match count {count}",
                self.norms_f16.len()
            )));
        }
        if self.qjl_scales_u8.len() != count {
            return Err(ProtocolError::Serialization(format!(
                "TurboQuantBatch qjl_scales_u8 length {} does not match count {count}",
                self.qjl_scales_u8.len()
            )));
        }
        if self.polar_data.len() != total_p_bytes {
            return Err(ProtocolError::Serialization(format!(
                "TurboQuantBatch polar_data length {} does not match expected {total_p_bytes}",
                self.polar_data.len()
            )));
        }
        if self.qjl_data.len() != total_q_bytes {
            return Err(ProtocolError::Serialization(format!(
                "TurboQuantBatch qjl_data length {} does not match expected {total_q_bytes}",
                self.qjl_data.len()
            )));
        }

        Ok(())
    }
}

/// Pre-rotated query state so one query can score thousands of TurboQuant keys
/// with zero per-key Walsh-Hadamard transforms.
#[derive(Debug, Clone)]
pub struct PreparedTurboQuery {
    /// Original unpadded query dimensionality.
    pub orig_dim: usize,
    /// Power-of-two padded Hadamard dimension `P`.
    pub padded_dim: usize,
    /// Query rotated under `polar_seed`.
    pub q_polar: Vec<f32>,
    /// `q_polar` rotated under `qjl_seed` for fast 1-bit QJL residual dot products.
    pub q_qjl: Vec<f32>,
}

/// Stateless, zero-calibration TurboQuant encoder/decoder.
#[derive(Debug, Clone, Copy)]
pub struct TurboQuantCodec {
    /// Selected bit-width preset (`Standard3p5Bit` or `Compact2p5Bit`).
    pub precision: TurboQuantPrecision,
    /// Walsh-Hadamard sign seed for Stage-1 PolarQuant.
    pub polar_seed: u64,
    /// Walsh-Hadamard sign seed for Stage-2 1-bit QJL residual projection.
    pub qjl_seed: u64,
}

impl Default for TurboQuantCodec {
    fn default() -> Self {
        Self {
            precision: TurboQuantPrecision::Standard3p5Bit,
            polar_seed: TURBOQUANT_POLAR_SEED,
            qjl_seed: TURBOQUANT_QJL_SEED,
        }
    }
}
impl TurboQuantCodec {
    /// Create a codec with `precision` and the canonical deterministic seeds.
    pub fn new(precision: TurboQuantPrecision) -> Self {
        Self {
            precision,
            ..Self::default()
        }
    }

    /// Compute `(polar_row_bytes, qjl_row_bytes)` for vectors of original dimension `orig_dim`.
    #[inline]
    pub fn row_byte_sizes(&self, orig_dim: usize) -> (usize, usize) {
        let p = padded_hadamard_dim(orig_dim);
        let pairs = p / 2;
        let polar_bits = match self.precision {
            TurboQuantPrecision::Standard3p5Bit => {
                let groups_of_5 = pairs / 5;
                let rem_pairs = pairs % 5;
                groups_of_5 * 23 + rem_pairs * 5
            }
            TurboQuantPrecision::Compact2p5Bit => pairs * 3,
        };
        (polar_bits.div_ceil(8), p.div_ceil(8))
    }

    /// Precompute $q_{\text{polar}} = Q_{\text{polar}}(q)$ and $q_{\text{qjl}} = S(q_{\text{polar}})$.
    pub fn prepare_query(&self, query: &[f32]) -> PreparedTurboQuery {
        let q_polar = walsh_hadamard_rotate(query, self.polar_seed);
        let q_qjl = walsh_hadamard_rotate(&q_polar, self.qjl_seed);
        PreparedTurboQuery {
            orig_dim: query.len(),
            padded_dim: q_polar.len(),
            q_polar,
            q_qjl,
        }
    }

    /// Quantize one vector into a [`TurboQuantVector`].
    pub fn quantize_one(&self, x: &[f32]) -> TurboQuantVector {
        let orig_dim = x.len();
        let p = padded_hadamard_dim(orig_dim);
        let (polar_bytes, qjl_bytes) = self.row_byte_sizes(orig_dim);

        let y = walsh_hadamard_rotate(x, self.polar_seed);
        let norm_sq: f32 = y.iter().map(|v| v * v).sum();
        let norm = norm_sq.sqrt();
        if !norm.is_finite() || norm < 1e-12 {
            return TurboQuantVector {
                orig_dim: orig_dim as u16,
                precision: self.precision,
                norm_f16: 0,
                qjl_scale_u8: 0,
                polar_packed: vec![0u8; polar_bytes],
                qjl_signs: vec![0u8; qjl_bytes],
            };
        }

        let sqrt_p = (p as f32).sqrt();
        let to_unit_var = sqrt_p / norm;
        let from_unit_var = norm / sqrt_p;
        let pairs = p / 2;
        let mut codes = Vec::with_capacity(pairs);
        let mut y_hat = vec![0.0f32; p];

        let book = match self.precision {
            TurboQuantPrecision::Standard3p5Bit => codebook_24(),
            TurboQuantPrecision::Compact2p5Bit => codebook_8(),
        };

        for pair in 0..pairs {
            let base = pair * 2;
            let c = book.nearest(y[base] * to_unit_var, y[base + 1] * to_unit_var);
            codes.push(c);
            let (x0, y0) = book.decode(c);
            y_hat[base] = x0 * from_unit_var;
            y_hat[base + 1] = y0 * from_unit_var;
        }

        let polar_packed = match self.precision {
            TurboQuantPrecision::Standard3p5Bit => {
                let mut writer = BitWriter::with_capacity_bits(polar_bytes * 8);
                let mut idx = 0usize;
                while idx + 5 <= pairs {
                    let mut combined = 0u32;
                    let mut mult = 1u32;
                    for k in 0..5 {
                        combined += (codes[idx + k] as u32) * mult;
                        mult *= 24;
                    }
                    writer.write_bits(combined, 23);
                    idx += 5;
                }
                while idx < pairs {
                    writer.write_bits(codes[idx] as u32, 5);
                    idx += 1;
                }
                writer.finish()
            }
            TurboQuantPrecision::Compact2p5Bit => {
                let mut writer = BitWriter::with_capacity_bits(pairs * 3);
                for &c in &codes {
                    writer.write_bits(c as u32, 3);
                }
                writer.finish()
            }
        };

        let mut residual = vec![0.0f32; p];
        let mut res_norm_sq = 0.0f32;
        for i in 0..p {
            let r = y[i] - y_hat[i];
            residual[i] = r;
            res_norm_sq += r * r;
        }
        let res_norm = res_norm_sq.sqrt();
        let qjl_proj = walsh_hadamard_rotate(&residual, self.qjl_seed);
        let mut qjl_signs = vec![0u8; qjl_bytes];
        for (i, &val) in qjl_proj.iter().enumerate() {
            if val >= 0.0 {
                qjl_signs[i >> 3] |= 1u8 << (i & 7);
            }
        }

        // Unbiased Bussgang QJL scale: c_qjl = sqrt(pi / (2 * P)) * ||r||_2.
        // Normalized by `from_unit_var = norm / sqrt(P)` => sqrt(pi / 2) * (||r||_2 / ||y||_2) in [0, 1.5].
        let c_qjl = (FRAC_PI_2 / (p as f32)).sqrt() * res_norm;
        let rel = (c_qjl / from_unit_var.max(1e-12)).clamp(0.0, 1.5);
        let qjl_scale_u8 = ((rel / 1.5) * 255.0).round() as u8;

        TurboQuantVector {
            orig_dim: orig_dim as u16,
            precision: self.precision,
            norm_f16: f32_to_f16_bits(norm),
            qjl_scale_u8,
            polar_packed,
            qjl_signs,
        }
    }

    /// Reconstruct an approximate `f32` vector from a [`TurboQuantVector`]
    /// combining PolarQuant Stage 1 + minimum-MSE QJL Stage 2 residual recovery.
    pub fn dequantize_one(&self, v: &TurboQuantVector) -> Vec<f32> {
        self.dequantize_raw(
            v.orig_dim as usize,
            v.precision,
            v.norm_f16,
            v.qjl_scale_u8,
            &v.polar_packed,
            &v.qjl_signs,
        )
    }

    /// Reconstruct an approximate `f32` vector from raw packed row slices (used by [`TurboQuantBatch`]).
    pub fn dequantize_raw(
        &self,
        orig_dim: usize,
        precision: TurboQuantPrecision,
        norm_f16: u16,
        qjl_scale_u8: u8,
        polar_packed: &[u8],
        qjl_signs: &[u8],
    ) -> Vec<f32> {
        if orig_dim == 0 {
            return Vec::new();
        }
        let norm = f16_bits_to_f32(norm_f16);
        if norm == 0.0 {
            return vec![0.0f32; orig_dim];
        }
        let p = padded_hadamard_dim(orig_dim);
        let from_unit_var = norm / (p as f32).sqrt();
        let mut y_hat = vec![0.0f32; p];

        match precision {
            TurboQuantPrecision::Standard3p5Bit => {
                let book = codebook_24();
                let pairs = p / 2;
                let mut reader = BitReader::new(polar_packed);
                let mut pair = 0usize;
                while pair + 5 <= pairs {
                    let mut combined = reader.read_bits(23);
                    for _ in 0..5 {
                        let c = (combined % 24) as u8;
                        combined /= 24;
                        let (x0, y0) = book.decode(c);
                        let base = pair * 2;
                        y_hat[base] = x0 * from_unit_var;
                        y_hat[base + 1] = y0 * from_unit_var;
                        pair += 1;
                    }
                }
                while pair < pairs {
                    let c = reader.read_bits(5) as u8;
                    let (x0, y0) = book.decode(c);
                    let base = pair * 2;
                    y_hat[base] = x0 * from_unit_var;
                    y_hat[base + 1] = y0 * from_unit_var;
                    pair += 1;
                }
            }
            TurboQuantPrecision::Compact2p5Bit => {
                let book = codebook_8();
                let mut reader = BitReader::new(polar_packed);
                for pair in 0..(p / 2) {
                    let c = reader.read_bits(3) as u8;
                    let (x0, y0) = book.decode(c);
                    let base = pair * 2;
                    y_hat[base] = x0 * from_unit_var;
                    y_hat[base + 1] = y0 * from_unit_var;
                }
            }
        }

        if qjl_scale_u8 > 0 {
            let c_qjl = ((qjl_scale_u8 as f32) / 255.0) * 1.5 * from_unit_var;
            // MMSE reconstruction scale is (2 / pi) * c_qjl.
            let mmse_scale = (2.0 / PI) * c_qjl;
            let mut z = vec![0.0f32; p];
            for (i, slot) in z.iter_mut().enumerate() {
                let byte = qjl_signs.get(i >> 3).copied().unwrap_or(0);
                *slot = if ((byte >> (i & 7)) & 1) != 0 {
                    mmse_scale
                } else {
                    -mmse_scale
                };
            }
            let r_hat = walsh_hadamard_unrotate(&z, p, self.qjl_seed);
            for i in 0..p {
                y_hat[i] += r_hat[i];
            }
        }

        let mut out = walsh_hadamard_unrotate(&y_hat, orig_dim, self.polar_seed);
        // Restore exact f16 L2 norm after adding the MMSE residual term so Value vectors
        // preserve their magnitude in attention weighted sums.
        let out_norm_sq: f32 = out.iter().map(|v| v * v).sum();
        let out_norm = out_norm_sq.sqrt();
        if out_norm > 1e-12 {
            let scale = norm / out_norm;
            for v in &mut out {
                *v *= scale;
            }
        }
        out
    }

    /// Unbiased asymmetric inner-product estimator $\langle q, k \rangle$ from raw packed row slices.
    #[inline]
    pub fn asymmetric_dot_raw(
        &self,
        prepared: &PreparedTurboQuery,
        precision: TurboQuantPrecision,
        norm_f16: u16,
        qjl_scale_u8: u8,
        polar_packed: &[u8],
        qjl_signs: &[u8],
    ) -> f32 {
        let norm = f16_bits_to_f32(norm_f16);
        if norm == 0.0 {
            return 0.0;
        }
        let p = prepared.padded_dim;
        let from_unit_var = norm / (p as f32).sqrt();

        let mut polar_dot = 0.0f32;
        match precision {
            TurboQuantPrecision::Standard3p5Bit => {
                let book = codebook_24();
                let pairs = p / 2;
                let mut reader = BitReader::new(polar_packed);
                let mut pair = 0usize;
                while pair + 5 <= pairs {
                    let mut combined = reader.read_bits(23);
                    for _ in 0..5 {
                        let c = (combined % 24) as u8;
                        combined /= 24;
                        let (x0, y0) = book.decode(c);
                        let base = pair * 2;
                        polar_dot += prepared.q_polar[base] * x0 + prepared.q_polar[base + 1] * y0;
                        pair += 1;
                    }
                }
                while pair < pairs {
                    let c = reader.read_bits(5) as u8;
                    let (x0, y0) = book.decode(c);
                    let base = pair * 2;
                    polar_dot += prepared.q_polar[base] * x0 + prepared.q_polar[base + 1] * y0;
                    pair += 1;
                }
            }
            TurboQuantPrecision::Compact2p5Bit => {
                let book = codebook_8();
                let mut reader = BitReader::new(polar_packed);
                for pair in 0..(p / 2) {
                    let c = reader.read_bits(3) as u8;
                    let (x0, y0) = book.decode(c);
                    let base = pair * 2;
                    polar_dot += prepared.q_polar[base] * x0 + prepared.q_polar[base + 1] * y0;
                }
            }
        }
        polar_dot *= from_unit_var;

        if qjl_scale_u8 == 0 {
            return polar_dot;
        }

        let mut qjl_dot = 0.0f32;
        for (byte_idx, &bits) in qjl_signs.iter().enumerate() {
            let base = byte_idx * 8;
            if base + 8 <= p {
                for bit in 0..8 {
                    let qv = prepared.q_qjl[base + bit];
                    qjl_dot += if ((bits >> bit) & 1) != 0 { qv } else { -qv };
                }
            } else {
                for bit in 0..(p.saturating_sub(base)) {
                    let qv = prepared.q_qjl[base + bit];
                    qjl_dot += if ((bits >> bit) & 1) != 0 { qv } else { -qv };
                }
            }
        }

        let c_qjl = ((qjl_scale_u8 as f32) / 255.0) * 1.5 * from_unit_var;
        polar_dot + c_qjl * qjl_dot
    }

    /// Unbiased asymmetric inner-product estimator $\langle q, k \rangle$ for a [`TurboQuantVector`].
    #[inline]
    pub fn asymmetric_dot(&self, prepared: &PreparedTurboQuery, sketch: &TurboQuantVector) -> f32 {
        self.asymmetric_dot_raw(
            prepared,
            sketch.precision,
            sketch.norm_f16,
            sketch.qjl_scale_u8,
            &sketch.polar_packed,
            &sketch.qjl_signs,
        )
    }
}
