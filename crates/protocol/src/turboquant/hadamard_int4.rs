//! Outlier-free WAN activation compression: per-row Walsh-Hadamard rotation
//! followed by symmetric 4-bit block quantization (`[-7, 7]` packed nibbles).

use super::math::{padded_hadamard_dim, walsh_hadamard_rotate, walsh_hadamard_unrotate};
use super::HADAMARD_INT4_SEED;

/// Outlier-free WAN activation quantization: Walsh-Hadamard rotation per row
/// followed by block-scaled symmetric INT4 (`[-7, 7]`) nibble packing.
///
/// Returns `(packed_nibbles, block_scales, padded_row_dim)`.
pub fn hadamard_int4_quantize(
    values: &[f32],
    row_dim: usize,
    block_size: usize,
) -> (Vec<u8>, Vec<f32>, usize) {
    if values.is_empty() || row_dim == 0 {
        return (Vec::new(), Vec::new(), 0);
    }
    let p = padded_hadamard_dim(row_dim);
    // Clamp `block_size` to at most `p` so a single scale factor never spans
    // multiple token rows (each row is rotated independently).
    let block_size = block_size.clamp(16.min(p), p);
    let rows = values.len() / row_dim;
    let mut rotated_all = Vec::with_capacity(rows * p);
    for r in 0..rows {
        let slice = &values[r * row_dim..(r + 1) * row_dim];
        rotated_all.extend_from_slice(&walsh_hadamard_rotate(slice, HADAMARD_INT4_SEED));
    }

    let mut packed = vec![0u8; rotated_all.len().div_ceil(2)];
    let mut scales = Vec::with_capacity(rotated_all.len().div_ceil(block_size));

    for (b_idx, chunk) in rotated_all.chunks(block_size).enumerate() {
        let max_abs = chunk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
        scales.push(scale);
        let base = b_idx * block_size;
        for (i, &val) in chunk.iter().enumerate() {
            let q = (val / scale).round().clamp(-7.0, 7.0) as i8;
            let nibble = ((q + 8) as u8) & 0x0f;
            let idx = base + i;
            if (idx & 1) == 0 {
                packed[idx >> 1] |= nibble;
            } else {
                packed[idx >> 1] |= nibble << 4;
            }
        }
    }
    (packed, scales, p)
}

/// Dequantize Hadamard-rotated INT4 packed bytes + scales back to `orig_row_dim` rows.
pub fn hadamard_int4_dequantize(
    packed: &[u8],
    scales: &[f32],
    rows: usize,
    orig_row_dim: usize,
    block_size: usize,
) -> Vec<f32> {
    if rows == 0 || orig_row_dim == 0 || scales.is_empty() {
        return Vec::new();
    }
    let p = padded_hadamard_dim(orig_row_dim);
    let block_size = block_size.clamp(16.min(p), p);
    let total_rot = rows * p;
    let mut rotated_all = vec![0.0f32; total_rot];

    for (b_idx, &scale) in scales.iter().enumerate() {
        let start = b_idx * block_size;
        let end = (start + block_size).min(total_rot);
        for (idx, dst) in rotated_all.iter_mut().enumerate().take(end).skip(start) {
            let byte = packed.get(idx >> 1).copied().unwrap_or(8 | (8 << 4));
            let nibble = if (idx & 1) == 0 {
                byte & 0x0f
            } else {
                (byte >> 4) & 0x0f
            };
            let q = (nibble as i8) - 8;
            *dst = (q as f32) * scale;
        }
    }

    let mut out = Vec::with_capacity(rows * orig_row_dim);
    for r in 0..rows {
        let row_rot = &rotated_all[r * p..(r + 1) * p];
        out.extend_from_slice(&walsh_hadamard_unrotate(
            row_rot,
            orig_row_dim,
            HADAMARD_INT4_SEED,
        ));
    }
    out
}
