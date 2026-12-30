//! Quantized `Q4_K`, `Q8_0`, and `Q4_0` CPU weight repacking, parallel SIMD GEMV, and
//! bounded startup micro-calibration for `--moe-cpu-repack`.
//!
//! Pre-unpacks `Q4_K` 6-bit sub-block `(scale, min)` pairs into 64-byte-aligned tiles so
//! inner GEMV loops avoid bit-twiddling scale extraction on every token and execute across
//! `rayon` worker threads when matrix dimensions exceed the parallel threshold.

use super::MoeError;
use candle_core::quantized::GgmlDType;
use half::f16;
use protocol::moe::CpuRepackMode;
use rayon::prelude::*;

/// Number of weights per `Q4_K` super-block.
pub const Q4K_BLOCK_ELEMS: usize = 256;
/// Encoded byte length of a single canonical `block_q4_K` super-block.
pub const Q4K_BLOCK_BYTES: usize = 144;
/// Number of weights per `Q8_0` / `Q4_0` block.
pub const Q_BLOCK_ELEMS: usize = 32;
/// Encoded byte length of a canonical `Q8_0` block.
pub const Q8_0_BLOCK_BYTES: usize = 34;
/// Encoded byte length of a canonical `Q4_0` block.
pub const Q4_0_BLOCK_BYTES: usize = 18;
/// Minimum `out_dim * in_dim` element count before `gemv_batch` fans out across `rayon`.
pub const PARALLEL_GEMV_MIN_ELEMENTS: usize = 65_536;
/// Required speedup factor (`repacked_ms < baseline_ms * AUTO_REPACK_SPEEDUP_THRESHOLD`) for `Auto`.
pub const AUTO_REPACK_SPEEDUP_THRESHOLD: f64 = 0.92;

/// Typed error for MoE repack geometry and dimension validation.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub enum MoePlanError {
    /// Invalid tensor dimensions, block alignment, byte length, or unsupported dtype.
    #[error("invalid MoE repack geometry: {0}")]
    InvalidGeometry(String),
}

impl From<MoePlanError> for MoeError {
    fn from(err: MoePlanError) -> Self {
        Self::Execution(err.to_string())
    }
}

/// 64-byte-aligned cache-friendly `Q4_K` super-block tile with pre-unpacked `(scale, min)` pairs.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub struct Q4KTile {
    /// Pre-multiplied `d * sc[j]` for the 8 sub-blocks of 32 weights.
    pub scales: [f32; 8],
    /// Pre-multiplied `dmin * m[j]` for the 8 sub-blocks of 32 weights.
    pub mins: [f32; 8],
    /// Packed 4-bit nibble pairs (`4` groups of `32` bytes = `128` bytes = `256` nibbles).
    pub qs: [u8; Q4K_BLOCK_ELEMS / 2],
}

/// Pre-decoded `Q8_0` block with `f32` scale.
#[derive(Debug, Clone, Copy)]
pub struct Q8_0Tile {
    /// Pre-converted `f32` block scale.
    pub scale: f32,
    /// Signed 8-bit quantized weights.
    pub qs: [i8; Q_BLOCK_ELEMS],
}

/// Pre-decoded `Q4_0` block with `f32` scale.
#[derive(Debug, Clone, Copy)]
pub struct Q4_0Tile {
    /// Pre-converted `f32` block scale.
    pub scale: f32,
    /// Packed 4-bit nibble pairs (`16` bytes = `32` weights).
    pub qs: [u8; Q_BLOCK_ELEMS / 2],
}

#[derive(Debug, Clone)]
enum RepackedStorage {
    Q4K(Vec<Q4KTile>),
    Q8_0(Vec<Q8_0Tile>),
    Q4_0(Vec<Q4_0Tile>),
}

/// Immutable, cache-line-aligned CPU-repacked quantized weight matrix.
#[derive(Debug, Clone)]
pub struct RepackedWeightMatrix {
    dtype: GgmlDType,
    out_dim: usize,
    in_dim: usize,
    blocks_per_row: usize,
    storage: RepackedStorage,
}

impl RepackedWeightMatrix {
    /// Repack raw canonical GGUF bytes for `dtype` (`Q4K`, `Q8_0`, or `Q4_0`) into cache-friendly tiles.
    pub fn from_raw_bytes(
        dtype: GgmlDType,
        raw_bytes: &[u8],
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, MoePlanError> {
        match dtype {
            GgmlDType::Q4K => Self::repack_q4k_raw_bytes(raw_bytes, out_dim, in_dim),
            GgmlDType::Q8_0 => Self::repack_q8_0_raw_bytes(raw_bytes, out_dim, in_dim),
            GgmlDType::Q4_0 => Self::repack_q4_0_raw_bytes(raw_bytes, out_dim, in_dim),
            other => Err(MoePlanError::InvalidGeometry(format!(
                "unsupported quantized dtype {other:?} for CPU repack"
            ))),
        }
    }

    /// Repack canonical `block_q4_K` bytes (`144` bytes per `256` weights) into [`Q4KTile`] storage.
    pub fn repack_q4k_raw_bytes(
        raw_bytes: &[u8],
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, MoePlanError> {
        let blocks_per_row =
            validate_matrix_bytes(raw_bytes, out_dim, in_dim, Q4K_BLOCK_ELEMS, Q4K_BLOCK_BYTES)?;
        let mut tiles = Vec::with_capacity(out_dim * blocks_per_row);

        for blk in raw_bytes.as_chunks::<Q4K_BLOCK_BYTES>().0 {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
            if !d.is_finite() || !dmin.is_finite() {
                return Err(MoePlanError::InvalidGeometry(
                    "non-finite Q4_K block scale or min".to_string(),
                ));
            }
            let sc_bytes = &blk[4..16];
            let mut scales = [0.0f32; 8];
            let mut mins = [0.0f32; 8];
            for j in 0..8 {
                let (sc, m) = extract_q4k_scale_min(j, sc_bytes);
                scales[j] = d * (sc as f32);
                mins[j] = dmin * (m as f32);
            }
            let mut qs = [0u8; Q4K_BLOCK_ELEMS / 2];
            qs.copy_from_slice(&blk[16..144]);
            tiles.push(Q4KTile { scales, mins, qs });
        }

        Ok(Self {
            dtype: GgmlDType::Q4K,
            out_dim,
            in_dim,
            blocks_per_row,
            storage: RepackedStorage::Q4K(tiles),
        })
    }

    /// Repack canonical `Q8_0` bytes (`34` bytes per `32` weights) into [`Q8_0Tile`] storage.
    pub fn repack_q8_0_raw_bytes(
        raw_bytes: &[u8],
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, MoePlanError> {
        let blocks_per_row =
            validate_matrix_bytes(raw_bytes, out_dim, in_dim, Q_BLOCK_ELEMS, Q8_0_BLOCK_BYTES)?;
        let mut tiles = Vec::with_capacity(out_dim * blocks_per_row);
        for blk in raw_bytes.as_chunks::<Q8_0_BLOCK_BYTES>().0 {
            let scale = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            if !scale.is_finite() {
                return Err(MoePlanError::InvalidGeometry(
                    "non-finite Q8_0 block scale".to_string(),
                ));
            }
            let mut qs = [0i8; Q_BLOCK_ELEMS];
            for (dst, &src) in qs.iter_mut().zip(blk[2..34].iter()) {
                *dst = src as i8;
            }
            tiles.push(Q8_0Tile { scale, qs });
        }
        Ok(Self {
            dtype: GgmlDType::Q8_0,
            out_dim,
            in_dim,
            blocks_per_row,
            storage: RepackedStorage::Q8_0(tiles),
        })
    }

    /// Repack canonical `Q4_0` bytes (`18` bytes per `32` weights) into [`Q4_0Tile`] storage.
    pub fn repack_q4_0_raw_bytes(
        raw_bytes: &[u8],
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, MoePlanError> {
        let blocks_per_row =
            validate_matrix_bytes(raw_bytes, out_dim, in_dim, Q_BLOCK_ELEMS, Q4_0_BLOCK_BYTES)?;
        let mut tiles = Vec::with_capacity(out_dim * blocks_per_row);
        for blk in raw_bytes.as_chunks::<Q4_0_BLOCK_BYTES>().0 {
            let scale = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            if !scale.is_finite() {
                return Err(MoePlanError::InvalidGeometry(
                    "non-finite Q4_0 block scale".to_string(),
                ));
            }
            let mut qs = [0u8; Q_BLOCK_ELEMS / 2];
            qs.copy_from_slice(&blk[2..18]);
            tiles.push(Q4_0Tile { scale, qs });
        }
        Ok(Self {
            dtype: GgmlDType::Q4_0,
            out_dim,
            in_dim,
            blocks_per_row,
            storage: RepackedStorage::Q4_0(tiles),
        })
    }

    /// Quantized weight format.
    pub fn dtype(&self) -> GgmlDType {
        self.dtype
    }

    /// Output row dimension.
    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    /// Input column dimension.
    pub fn in_dim(&self) -> usize {
        self.in_dim
    }

    /// Compute `outputs = inputs * W^T` for `batch` input rows (`inputs.len() == batch * in_dim`).
    pub fn gemv_batch(
        &self,
        inputs: &[f32],
        batch: usize,
        outputs: &mut [f32],
    ) -> Result<(), MoePlanError> {
        let expected_in = batch
            .checked_mul(self.in_dim)
            .ok_or_else(|| MoePlanError::InvalidGeometry("input size overflow".to_string()))?;
        let expected_out = batch
            .checked_mul(self.out_dim)
            .ok_or_else(|| MoePlanError::InvalidGeometry("output size overflow".to_string()))?;
        if inputs.len() != expected_in || outputs.len() != expected_out {
            return Err(MoePlanError::InvalidGeometry(format!(
                "gemv_batch shape mismatch: weight=({}x{}), batch={batch}, inputs={}, outputs={}",
                self.out_dim,
                self.in_dim,
                inputs.len(),
                outputs.len()
            )));
        }
        if batch == 0 {
            return Ok(());
        }

        let use_parallel = self.out_dim.saturating_mul(self.in_dim) >= PARALLEL_GEMV_MIN_ELEMENTS
            && rayon::current_num_threads() > 1;
        let blocks_per_row = self.blocks_per_row;

        for b in 0..batch {
            let x = &inputs[b * self.in_dim..(b + 1) * self.in_dim];
            let y = &mut outputs[b * self.out_dim..(b + 1) * self.out_dim];
            match &self.storage {
                RepackedStorage::Q4K(tiles) => {
                    gemv_rows(y, tiles, blocks_per_row, use_parallel, |row| {
                        dot_q4k_row(row, x)
                    });
                }
                RepackedStorage::Q8_0(tiles) => {
                    gemv_rows(y, tiles, blocks_per_row, use_parallel, |row| {
                        dot_q8_0_row(row, x)
                    });
                }
                RepackedStorage::Q4_0(tiles) => {
                    gemv_rows(y, tiles, blocks_per_row, use_parallel, |row| {
                        dot_q4_0_row(row, x)
                    });
                }
            }
        }
        Ok(())
    }
}

fn gemv_rows<T: Sync, F: Fn(&[T]) -> f32 + Sync>(
    y: &mut [f32],
    tiles: &[T],
    blocks_per_row: usize,
    use_parallel: bool,
    dot_fn: F,
) {
    if use_parallel {
        y.par_iter_mut()
            .zip(tiles.par_chunks_exact(blocks_per_row))
            .for_each(|(out_elem, row_tiles)| {
                *out_elem = dot_fn(row_tiles);
            });
    } else {
        for (out_elem, row_tiles) in y.iter_mut().zip(tiles.chunks_exact(blocks_per_row)) {
            *out_elem = dot_fn(row_tiles);
        }
    }
}

/// Probe interface for bounded startup micro-calibration of CPU weight repacking.
pub trait CpuRepackBenchmarkProbe: Send + Sync {
    /// Quantized weight format of the checkpoint's MoE experts.
    fn dtype(&self) -> GgmlDType;
    /// Baseline `QMatMul` latency in milliseconds on the synthetic expert shape.
    fn measure_baseline_ms(&self) -> f64;
    /// Repacked [`RepackedWeightMatrix::gemv_batch`] latency in milliseconds on the same shape.
    fn measure_repacked_ms(&self) -> f64;
}

/// Structured reason explaining why CPU weight repacking was enabled or disabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RepackDecisionReason {
    /// `Auto` mode enabled repacking after empirical probe showed `repacked < baseline * 0.92`.
    EnabledCalibratedFaster,
    /// `Auto` mode disabled repacking because baseline `QMatMul` was faster or within threshold.
    DisabledCalibratedSlower,
    /// Weight dtype is not supported by [`RepackedWeightMatrix`].
    UnsupportedDtype,
    /// `--moe-cpu-repack on|force` explicitly enabled repacking.
    ForcedOn,
    /// `--moe-cpu-repack off` explicitly disabled repacking.
    ForcedOff,
}

/// Result of [`calibrate_cpu_repack`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RepackDecision {
    /// Whether CPU weight repacking should be used.
    pub enabled: bool,
    /// Structured reason for telemetry and startup logs.
    pub reason: RepackDecisionReason,
    /// Measured baseline latency (ms) when `Auto` calibration ran.
    pub baseline_ms: Option<f64>,
    /// Measured repacked latency (ms) when `Auto` calibration ran.
    pub repacked_ms: Option<f64>,
}

/// Returns `true` when `dtype` is supported by [`RepackedWeightMatrix`].
pub fn is_repack_supported_dtype(dtype: GgmlDType) -> bool {
    matches!(dtype, GgmlDType::Q4K | GgmlDType::Q8_0 | GgmlDType::Q4_0)
}

/// Decide whether to enable CPU weight repacking for `mode` using `probe` under `Auto`.
pub fn calibrate_cpu_repack(
    probe: &dyn CpuRepackBenchmarkProbe,
    mode: CpuRepackMode,
) -> RepackDecision {
    match mode {
        CpuRepackMode::Off => RepackDecision {
            enabled: false,
            reason: RepackDecisionReason::ForcedOff,
            baseline_ms: None,
            repacked_ms: None,
        },
        CpuRepackMode::Force => {
            if is_repack_supported_dtype(probe.dtype()) {
                RepackDecision {
                    enabled: true,
                    reason: RepackDecisionReason::ForcedOn,
                    baseline_ms: None,
                    repacked_ms: None,
                }
            } else {
                RepackDecision {
                    enabled: false,
                    reason: RepackDecisionReason::UnsupportedDtype,
                    baseline_ms: None,
                    repacked_ms: None,
                }
            }
        }
        CpuRepackMode::Auto => {
            if !is_repack_supported_dtype(probe.dtype()) {
                return RepackDecision {
                    enabled: false,
                    reason: RepackDecisionReason::UnsupportedDtype,
                    baseline_ms: None,
                    repacked_ms: None,
                };
            }
            let baseline_ms = probe.measure_baseline_ms();
            let repacked_ms = probe.measure_repacked_ms();
            let faster = baseline_ms.is_finite()
                && repacked_ms.is_finite()
                && baseline_ms > 0.0
                && repacked_ms > 0.0
                && repacked_ms < baseline_ms * AUTO_REPACK_SPEEDUP_THRESHOLD;
            RepackDecision {
                enabled: faster,
                reason: if faster {
                    RepackDecisionReason::EnabledCalibratedFaster
                } else {
                    RepackDecisionReason::DisabledCalibratedSlower
                },
                baseline_ms: Some(baseline_ms),
                repacked_ms: Some(repacked_ms),
            }
        }
    }
}

fn validate_matrix_bytes(
    raw_bytes: &[u8],
    out_dim: usize,
    in_dim: usize,
    block_elems: usize,
    block_bytes: usize,
) -> Result<usize, MoePlanError> {
    if out_dim == 0 || in_dim == 0 {
        return Err(MoePlanError::InvalidGeometry(
            "out_dim and in_dim must be non-zero".to_string(),
        ));
    }
    if !in_dim.is_multiple_of(block_elems) {
        return Err(MoePlanError::InvalidGeometry(format!(
            "in_dim ({in_dim}) must be a multiple of block size ({block_elems})"
        )));
    }
    let blocks_per_row = in_dim / block_elems;
    let total_blocks = out_dim
        .checked_mul(blocks_per_row)
        .ok_or_else(|| MoePlanError::InvalidGeometry("block count overflow".to_string()))?;
    let expected_bytes = total_blocks
        .checked_mul(block_bytes)
        .ok_or_else(|| MoePlanError::InvalidGeometry("byte length overflow".to_string()))?;
    if raw_bytes.len() != expected_bytes {
        return Err(MoePlanError::InvalidGeometry(format!(
            "raw byte length {} does not match expected {expected_bytes} for ({out_dim}x{in_dim})",
            raw_bytes.len()
        )));
    }
    Ok(blocks_per_row)
}

#[inline]
fn extract_q4k_scale_min(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

#[inline]
fn dot_q4k_row(row_tiles: &[Q4KTile], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: CPU feature detection above guarantees AVX2 and FMA support.
            return unsafe { dot_q4k_row_avx2(row_tiles, x) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: CPU feature detection above guarantees NEON support.
            return unsafe { dot_q4k_row_neon(row_tiles, x) };
        }
    }
    dot_q4k_row_scalar(row_tiles, x)
}

/// Portable scalar `Q4_K` dot product over pre-unpacked [`Q4KTile`]s.
pub(crate) fn dot_q4k_row_scalar(row_tiles: &[Q4KTile], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (tile, x_blk) in row_tiles.iter().zip(x.as_chunks::<Q4K_BLOCK_ELEMS>().0) {
        for g in 0..4 {
            let qs_g = &tile.qs[g * 32..(g + 1) * 32];
            let x_lo = &x_blk[g * 64..g * 64 + 32];
            let x_hi = &x_blk[g * 64 + 32..(g + 1) * 64];

            let mut sum_q_lo = 0.0f32;
            let mut sum_x_lo = 0.0f32;
            let mut sum_q_hi = 0.0f32;
            let mut sum_x_hi = 0.0f32;

            for l in 0..32 {
                let b = qs_g[l];
                let q_lo = f32::from(b & 0x0F);
                let q_hi = f32::from(b >> 4);
                let xl = x_lo[l];
                let xh = x_hi[l];
                sum_q_lo += q_lo * xl;
                sum_x_lo += xl;
                sum_q_hi += q_hi * xh;
                sum_x_hi += xh;
            }

            let idx_lo = g * 2;
            let idx_hi = idx_lo + 1;
            sum += tile.scales[idx_lo] * sum_q_lo - tile.mins[idx_lo] * sum_x_lo;
            sum += tile.scales[idx_hi] * sum_q_hi - tile.mins[idx_hi] * sum_x_hi;
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4k_row_avx2(row_tiles: &[Q4KTile], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi32(0x0F);
    let mut total_acc = _mm256_setzero_ps();

    for (tile, x_blk) in row_tiles.iter().zip(x.as_chunks::<Q4K_BLOCK_ELEMS>().0) {
        for g in 0..4 {
            let qs_ptr = tile.qs.as_ptr().add(g * 32);
            let x_lo_ptr = x_blk.as_ptr().add(g * 64);
            let x_hi_ptr = x_lo_ptr.add(32);

            let mut acc_q_lo = _mm256_setzero_ps();
            let mut acc_x_lo = _mm256_setzero_ps();
            let mut acc_q_hi = _mm256_setzero_ps();
            let mut acc_x_hi = _mm256_setzero_ps();

            for chunk in 0..4 {
                let offset = chunk * 8;
                let bytes8 = _mm_loadl_epi64(qs_ptr.add(offset) as *const __m128i);
                let bytes_i32 = _mm256_cvtepu8_epi32(bytes8);
                let q_lo_i32 = _mm256_and_si256(bytes_i32, mask_lo);
                let q_hi_i32 = _mm256_srli_epi32::<4>(bytes_i32);

                let q_lo_f32 = _mm256_cvtepi32_ps(q_lo_i32);
                let q_hi_f32 = _mm256_cvtepi32_ps(q_hi_i32);

                let xv_lo = _mm256_loadu_ps(x_lo_ptr.add(offset));
                let xv_hi = _mm256_loadu_ps(x_hi_ptr.add(offset));

                acc_q_lo = _mm256_fmadd_ps(q_lo_f32, xv_lo, acc_q_lo);
                acc_x_lo = _mm256_add_ps(acc_x_lo, xv_lo);
                acc_q_hi = _mm256_fmadd_ps(q_hi_f32, xv_hi, acc_q_hi);
                acc_x_hi = _mm256_add_ps(acc_x_hi, xv_hi);
            }

            let idx_lo = g * 2;
            let idx_hi = idx_lo + 1;
            let sc_lo = _mm256_set1_ps(tile.scales[idx_lo]);
            let mn_lo = _mm256_set1_ps(tile.mins[idx_lo]);
            let sc_hi = _mm256_set1_ps(tile.scales[idx_hi]);
            let mn_hi = _mm256_set1_ps(tile.mins[idx_hi]);

            total_acc = _mm256_fmadd_ps(sc_lo, acc_q_lo, total_acc);
            total_acc = _mm256_fnmadd_ps(mn_lo, acc_x_lo, total_acc);
            total_acc = _mm256_fmadd_ps(sc_hi, acc_q_hi, total_acc);
            total_acc = _mm256_fnmadd_ps(mn_hi, acc_x_hi, total_acc);
        }
    }

    let hi128 = _mm256_extractf128_ps::<1>(total_acc);
    let lo128 = _mm256_castps256_ps128(total_acc);
    let sum128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_q4k_row_neon(row_tiles: &[Q4KTile], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;

    let mut total_acc = vdupq_n_f32(0.0);
    for (tile, x_blk) in row_tiles.iter().zip(x.chunks_exact(Q4K_BLOCK_ELEMS)) {
        for g in 0..4 {
            let qs_g = &tile.qs[g * 32..(g + 1) * 32];
            let x_lo = &x_blk[g * 64..g * 64 + 32];
            let x_hi = &x_blk[g * 64 + 32..(g + 1) * 64];

            let mut acc_q_lo = vdupq_n_f32(0.0);
            let mut acc_x_lo = vdupq_n_f32(0.0);
            let mut acc_q_hi = vdupq_n_f32(0.0);
            let mut acc_x_hi = vdupq_n_f32(0.0);

            for chunk in 0..8 {
                let off = chunk * 4;
                let q_lo = [
                    f32::from(qs_g[off] & 0x0F),
                    f32::from(qs_g[off + 1] & 0x0F),
                    f32::from(qs_g[off + 2] & 0x0F),
                    f32::from(qs_g[off + 3] & 0x0F),
                ];
                let q_hi = [
                    f32::from(qs_g[off] >> 4),
                    f32::from(qs_g[off + 1] >> 4),
                    f32::from(qs_g[off + 2] >> 4),
                    f32::from(qs_g[off + 3] >> 4),
                ];
                let vq_lo = vld1q_f32(q_lo.as_ptr());
                let vq_hi = vld1q_f32(q_hi.as_ptr());
                let vx_lo = vld1q_f32(x_lo.as_ptr().add(off));
                let vx_hi = vld1q_f32(x_hi.as_ptr().add(off));

                acc_q_lo = vfmaq_f32(acc_q_lo, vq_lo, vx_lo);
                acc_x_lo = vaddq_f32(acc_x_lo, vx_lo);
                acc_q_hi = vfmaq_f32(acc_q_hi, vq_hi, vx_hi);
                acc_x_hi = vaddq_f32(acc_x_hi, vx_hi);
            }

            let idx_lo = g * 2;
            let idx_hi = idx_lo + 1;
            total_acc = vfmaq_n_f32(total_acc, acc_q_lo, tile.scales[idx_lo]);
            total_acc = vfmsq_n_f32(total_acc, acc_x_lo, tile.mins[idx_lo]);
            total_acc = vfmaq_n_f32(total_acc, acc_q_hi, tile.scales[idx_hi]);
            total_acc = vfmsq_n_f32(total_acc, acc_x_hi, tile.mins[idx_hi]);
        }
    }
    vaddvq_f32(total_acc)
}

#[inline]
fn dot_q8_0_row(row_tiles: &[Q8_0Tile], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (tile, x_blk) in row_tiles.iter().zip(x.as_chunks::<Q_BLOCK_ELEMS>().0) {
        let mut blk_sum = 0.0f32;
        for (&q, &xv) in tile.qs.iter().zip(x_blk.iter()) {
            blk_sum += f32::from(q) * xv;
        }
        sum += blk_sum * tile.scale;
    }
    sum
}

#[inline]
fn dot_q4_0_row(row_tiles: &[Q4_0Tile], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    let half = Q_BLOCK_ELEMS / 2;
    for (tile, x_blk) in row_tiles.iter().zip(x.as_chunks::<Q_BLOCK_ELEMS>().0) {
        let mut blk_sum = 0.0f32;
        for (j, &packed) in tile.qs.iter().enumerate() {
            let q0 = i32::from(packed & 0x0f) - 8;
            let q1 = i32::from(packed >> 4) - 8;
            blk_sum += (q0 as f32) * x_blk[j] + (q1 as f32) * x_blk[j + half];
        }
        sum += blk_sum * tile.scale;
    }
    sum
}
