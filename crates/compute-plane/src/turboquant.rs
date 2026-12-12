//! Compute-plane **TurboQuant** batch kernels (`rayon`-parallelized quantization,
//! dequantization, and unbiased QJL attention dot-products), re-exporting core
//! primitives from [`protocol::turboquant`].

use bytes::Bytes;
pub use protocol::turboquant::{
    f16_bits_to_f32, f32_to_f16_bits, hadamard_int4_dequantize, hadamard_int4_quantize,
    padded_hadamard_dim, walsh_hadamard_rotate, walsh_hadamard_unrotate, KvQuantMode,
    PreparedTurboQuery, TurboQuantBatch, TurboQuantCodec, TurboQuantPrecision, TurboQuantVector,
    HADAMARD_INT4_SEED, MAX_TURBOQUANT_BATCH_ROWS, MAX_TURBOQUANT_DIM, TURBOQUANT_POLAR_SEED,
    TURBOQUANT_QJL_SEED,
};
use rayon::prelude::*;

const PARALLEL_ROW_THRESHOLD: usize = 32;

/// Quantize a batch of equal-length vectors `[N, d]` into a contiguous [`TurboQuantBatch`].
pub fn quantize_batch(codec: &TurboQuantCodec, vectors: &[Vec<f32>]) -> TurboQuantBatch {
    let slices: Vec<&[f32]> = vectors.iter().map(Vec::as_slice).collect();
    quantize_flat_rows(codec, &slices)
}

/// Quantize a contiguous `[rows * dim]` flat buffer into a [`TurboQuantBatch`].
pub fn quantize_contiguous(codec: &TurboQuantCodec, flat: &[f32], dim: usize) -> TurboQuantBatch {
    if flat.is_empty() || dim == 0 {
        return TurboQuantBatch {
            count: 0,
            orig_dim: dim as u16,
            precision: codec.precision,
            norms_f16: Vec::new(),
            qjl_scales_u8: Vec::new(),
            polar_data: Bytes::new(),
            qjl_data: Bytes::new(),
            polar_row_bytes: 0,
            qjl_row_bytes: 0,
        };
    }
    let rows: Vec<&[f32]> = flat.chunks_exact(dim).collect();
    quantize_flat_rows(codec, &rows)
}

fn quantize_flat_rows(codec: &TurboQuantCodec, rows: &[&[f32]]) -> TurboQuantBatch {
    let Some(first) = rows.first() else {
        return TurboQuantBatch {
            count: 0,
            orig_dim: 0,
            precision: codec.precision,
            norms_f16: Vec::new(),
            qjl_scales_u8: Vec::new(),
            polar_data: Bytes::new(),
            qjl_data: Bytes::new(),
            polar_row_bytes: 0,
            qjl_row_bytes: 0,
        };
    };
    let orig_dim = first.len();
    let (polar_row_bytes, qjl_row_bytes) = codec.row_byte_sizes(orig_dim);

    let encoded: Vec<TurboQuantVector> = if rows.len() >= PARALLEL_ROW_THRESHOLD {
        rows.par_iter().map(|r| codec.quantize_one(r)).collect()
    } else {
        rows.iter().map(|r| codec.quantize_one(r)).collect()
    };

    let mut norms_f16 = Vec::with_capacity(encoded.len());
    let mut qjl_scales_u8 = Vec::with_capacity(encoded.len());
    let mut polar_buf = Vec::with_capacity(encoded.len() * polar_row_bytes);
    let mut qjl_buf = Vec::with_capacity(encoded.len() * qjl_row_bytes);

    for item in encoded {
        norms_f16.push(item.norm_f16);
        qjl_scales_u8.push(item.qjl_scale_u8);
        polar_buf.extend_from_slice(&item.polar_packed);
        qjl_buf.extend_from_slice(&item.qjl_signs);
    }

    TurboQuantBatch {
        count: rows.len() as u32,
        orig_dim: orig_dim as u16,
        precision: codec.precision,
        norms_f16,
        qjl_scales_u8,
        polar_data: Bytes::from(polar_buf),
        qjl_data: Bytes::from(qjl_buf),
        polar_row_bytes: polar_row_bytes as u16,
        qjl_row_bytes: qjl_row_bytes as u16,
    }
}

/// Dequantize a [`TurboQuantBatch`] back into `[N, d]` `f32` vectors.
pub fn dequantize_batch(
    codec: &TurboQuantCodec,
    batch: &TurboQuantBatch,
) -> candle_core::Result<Vec<Vec<f32>>> {
    batch
        .validate(MAX_TURBOQUANT_BATCH_ROWS, None)
        .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
    let count = batch.len();
    if count == 0 {
        return Ok(Vec::new());
    }
    let orig_dim = batch.orig_dim as usize;
    let p_bytes = batch.polar_row_bytes as usize;
    let q_bytes = batch.qjl_row_bytes as usize;

    let decode_row = |idx: usize| -> Vec<f32> {
        let norm_f16 = batch.norms_f16[idx];
        let qjl_scale_u8 = batch.qjl_scales_u8[idx];
        let p_slice = &batch.polar_data[idx * p_bytes..(idx + 1) * p_bytes];
        let q_slice = &batch.qjl_data[idx * q_bytes..(idx + 1) * q_bytes];
        codec.dequantize_raw(
            orig_dim,
            batch.precision,
            norm_f16,
            qjl_scale_u8,
            p_slice,
            q_slice,
        )
    };

    if count >= PARALLEL_ROW_THRESHOLD {
        Ok((0..count).into_par_iter().map(decode_row).collect())
    } else {
        Ok((0..count).map(decode_row).collect())
    }
}

/// Dequantize a [`TurboQuantBatch`] into one contiguous `Vec<f32>` of shape `[count * orig_dim]`.
pub fn dequantize_contiguous(
    codec: &TurboQuantCodec,
    batch: &TurboQuantBatch,
) -> candle_core::Result<Vec<f32>> {
    let rows = dequantize_batch(codec, batch)?;
    let cap = rows
        .len()
        .checked_mul(batch.orig_dim as usize)
        .ok_or_else(|| candle_core::Error::Msg("dequantize_contiguous capacity overflow".into()))?;
    let mut flat = Vec::with_capacity(cap);
    for r in rows {
        flat.extend_from_slice(&r);
    }
    Ok(flat)
}

/// Compute unbiased asymmetric inner product $\langle q, k \rangle$ for a single key sketch.
#[inline]
pub fn asymmetric_dot_product(
    codec: &TurboQuantCodec,
    query: &[f32],
    key_sketch: &TurboQuantVector,
) -> f32 {
    let prepared = codec.prepare_query(query);
    codec.asymmetric_dot(&prepared, key_sketch)
}

/// Compute scaled attention logits $s_j = \text{scale} \cdot \langle q, k_j \rangle$ across all
/// keys in `batch` using a single query Walsh-Hadamard pre-rotation.
pub fn asymmetric_attention_scores(
    codec: &TurboQuantCodec,
    query: &[f32],
    batch: &TurboQuantBatch,
    scale: f32,
) -> candle_core::Result<Vec<f32>> {
    batch
        .validate(MAX_TURBOQUANT_BATCH_ROWS, Some(query.len()))
        .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
    let count = batch.len();
    if count == 0 {
        return Ok(Vec::new());
    }
    let prepared = codec.prepare_query(query);
    let p_bytes = batch.polar_row_bytes as usize;
    let q_bytes = batch.qjl_row_bytes as usize;

    let score_row = |idx: usize| -> f32 {
        let norm_f16 = batch.norms_f16[idx];
        let qjl_scale_u8 = batch.qjl_scales_u8[idx];
        let p_slice = &batch.polar_data[idx * p_bytes..(idx + 1) * p_bytes];
        let q_slice = &batch.qjl_data[idx * q_bytes..(idx + 1) * q_bytes];
        codec.asymmetric_dot_raw(
            &prepared,
            batch.precision,
            norm_f16,
            qjl_scale_u8,
            p_slice,
            q_slice,
        ) * scale
    };

    if count >= PARALLEL_ROW_THRESHOLD {
        Ok((0..count).into_par_iter().map(score_row).collect())
    } else {
        Ok((0..count).map(score_row).collect())
    }
}

/// Append `extra` onto `base` along the row dimension without decompressing existing entries.
pub fn append_batch(base: &mut TurboQuantBatch, extra: &TurboQuantBatch) {
    if extra.is_empty() {
        return;
    }
    if base.is_empty() {
        *base = extra.clone();
        return;
    }
    base.norms_f16.extend_from_slice(&extra.norms_f16);
    base.qjl_scales_u8.extend_from_slice(&extra.qjl_scales_u8);
    let mut polar = Vec::with_capacity(base.polar_data.len() + extra.polar_data.len());
    polar.extend_from_slice(&base.polar_data);
    polar.extend_from_slice(&extra.polar_data);
    base.polar_data = Bytes::from(polar);

    let mut qjl = Vec::with_capacity(base.qjl_data.len() + extra.qjl_data.len());
    qjl.extend_from_slice(&base.qjl_data);
    qjl.extend_from_slice(&extra.qjl_data);
    base.qjl_data = Bytes::from(qjl);

    base.count += extra.count;
}

/// Truncate `batch` to the first `keep_rows` entries in-place (zero-copy `Bytes::slice`).
pub fn truncate_batch(batch: &mut TurboQuantBatch, keep_rows: usize) {
    let keep = keep_rows.min(batch.len());
    batch.count = keep as u32;
    batch.norms_f16.truncate(keep);
    batch.qjl_scales_u8.truncate(keep);
    let polar_end = keep
        .saturating_mul(batch.polar_row_bytes as usize)
        .min(batch.polar_data.len());
    let qjl_end = keep
        .saturating_mul(batch.qjl_row_bytes as usize)
        .min(batch.qjl_data.len());
    batch.polar_data = batch.polar_data.slice(0..polar_end);
    batch.qjl_data = batch.qjl_data.slice(0..qjl_end);
}

#[cfg(test)]
#[path = "turboquant_tests.rs"]
mod tests;
