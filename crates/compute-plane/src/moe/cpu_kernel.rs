//! Quantized MoE CPU kernel and Dual-Layout Guard (`M7.5`).
//!
//! Provides a safe portable Rust reference kernel for `F32`, `F16`, `Q8_0`, and `Q4_0`
//! expert GEMV/dot products, runtime SIMD capability detection (`AVX2` / `AVX-512` / `NEON`
//! seam without unsafe inline assembly), and the [`DualLayoutPolicy`] guard preventing
//! canonical GGUF tensor mutation (`ik_llama.cpp` trap prevention).

use super::MoeError;
use crate::path_safety::GgufStorageMode;
use half::f16;
use protocol::moe::CpuRepackMode;
use protocol::{KV_Q4_0_BLOCK_BYTES, KV_Q8_0_BLOCK_BYTES, KV_QUANT_BLOCK_SIZE};
use rayon::prelude::*;
use zeroize::{Zeroize, Zeroizing};

/// Runtime-detected CPU SIMD capability seam for quantized MoE expert execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CpuSimdCapability {
    /// Portable scalar fallback.
    Scalar,
    /// x86/x86_64 AVX2 vector instructions detected at runtime.
    Avx2,
    /// x86/x86_64 AVX-512F vector instructions detected at runtime.
    Avx512,
    /// AArch64 NEON vector instructions detected at runtime.
    Neon,
}

impl CpuSimdCapability {
    /// Detect the highest supported SIMD tier on the current CPU using safe standard library probes.
    pub fn detect() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return Self::Avx512;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                return Self::Avx2;
            }
            Self::Scalar
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return Self::Neon;
            }
            Self::Scalar
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self::Scalar
        }
    }

    /// True when a hardware SIMD instruction set is available for cache-line repacking.
    pub fn has_simd(self) -> bool {
        !matches!(self, Self::Scalar)
    }

    /// Lowercase identifier for telemetry and diagnostics.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
            Self::Neon => "neon",
        }
    }
}

/// Supported quantized weight formats for CPU MoE expert execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum QuantWeightDType {
    /// IEEE 754 single-precision float (`4` bytes/element).
    F32,
    /// IEEE 754 half-precision float (`2` bytes/element).
    F16,
    /// GGUF `Q8_0`: 32 signed `i8` values + `f16` scale (`34` bytes/block).
    Q8_0,
    /// GGUF `Q4_0`: 32 packed 4-bit nibbles + `f16` scale (`18` bytes/block).
    Q4_0,
}

impl QuantWeightDType {
    /// Number of scalar elements per quantization block.
    pub fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 => 1,
            Self::Q8_0 | Self::Q4_0 => KV_QUANT_BLOCK_SIZE,
        }
    }

    /// Encoded byte length of a single quantization block.
    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Q8_0 => KV_Q8_0_BLOCK_BYTES,
            Self::Q4_0 => KV_Q4_0_BLOCK_BYTES,
        }
    }
}

/// Memory layout tag distinguishing canonical GGUF weights from separate CPU-repacked copies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum TensorLayout {
    /// Untouched canonical GGUF weight layout (safe for CUDA `PrefetchToGpuPinned` prefill).
    CanonicalGguf,
    /// Separate immutable CPU cache-line-aligned copy (never overwrites canonical GGUF bytes).
    CpuRepacked,
}

/// Borrowed descriptor of a canonical GGUF expert weight matrix.
#[derive(Debug, Clone, Copy)]
pub struct CanonicalExpertTensor<'a> {
    /// Immutable canonical GGUF bytes.
    pub bytes: &'a [u8],
    /// Weight quantization format.
    pub dtype: QuantWeightDType,
    /// Output rows.
    pub rows: usize,
    /// Input columns (must be a non-zero multiple of `dtype.block_elements()`).
    pub cols: usize,
    /// True when this tensor is eligible for CUDA `PrefetchToGpuPinned` prefill.
    pub is_cuda_prefill_eligible: bool,
    /// True when the model is an MoE model (`is_moe() == true`).
    pub is_moe: bool,
}

impl CanonicalExpertTensor<'_> {
    /// Validate shape and exact byte length, returning total byte count.
    pub fn validate(&self) -> Result<u64, MoeError> {
        if self.rows == 0 || self.cols == 0 {
            return Err(MoeError::Execution(
                "expert tensor dimensions must be non-zero".to_string(),
            ));
        }
        let blk_elems = self.dtype.block_elements();
        if !self.cols.is_multiple_of(blk_elems) {
            return Err(MoeError::Execution(format!(
                "expert tensor cols ({}) must be a multiple of block size ({blk_elems})",
                self.cols
            )));
        }
        let blocks_per_row = self.cols / blk_elems;
        let row_bytes = blocks_per_row
            .checked_mul(self.dtype.block_bytes())
            .ok_or_else(|| MoeError::Budget("expert tensor row_bytes overflow".to_string()))?;
        let expected_bytes = self
            .rows
            .checked_mul(row_bytes)
            .ok_or_else(|| MoeError::Budget("expert tensor total bytes overflow".to_string()))?;
        if self.bytes.len() != expected_bytes {
            return Err(MoeError::Execution(format!(
                "expert tensor byte length {} does not match expected {expected_bytes}",
                self.bytes.len()
            )));
        }
        u64::try_from(expected_bytes)
            .map_err(|_| MoeError::Budget("expert tensor bytes exceed u64".to_string()))
    }
}

/// Decision returned by [`DualLayoutPolicy::plan_repack`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuRepackDecision {
    /// Keep canonical GGUF tensor untouched with zero repack allocation.
    KeepCanonical,
    /// Allocate a separate immutable [`RepackedExpertWeight`] copy of `required_bytes`.
    RepackSeparateCopy { required_bytes: u64 },
}

/// Dual-layout guard preventing `ik_llama.cpp`-style in-place canonical weight mutation.
#[derive(Debug, Clone)]
pub struct DualLayoutPolicy {
    pub mode: CpuRepackMode,
    pub storage_mode: GgufStorageMode,
    pub host_ram_cap_bytes: u64,
    pub used_repack_bytes: u64,
}

impl DualLayoutPolicy {
    /// Construct a new [`DualLayoutPolicy`] with an explicit host-RAM repack cap.
    pub fn new(
        mode: CpuRepackMode,
        storage_mode: GgufStorageMode,
        host_ram_cap_bytes: u64,
    ) -> Self {
        Self {
            mode,
            storage_mode,
            host_ram_cap_bytes,
            used_repack_bytes: 0,
        }
    }

    /// Bytes currently allocated to separate CPU-repacked expert copies.
    pub fn used_repack_bytes(&self) -> u64 {
        self.used_repack_bytes
    }

    /// Decide whether to keep canonical GGUF untouched or allocate a separate `CpuRepacked` copy.
    pub fn plan_repack(
        &self,
        tensor: &CanonicalExpertTensor<'_>,
        simd: CpuSimdCapability,
    ) -> Result<CpuRepackDecision, MoeError> {
        let required_bytes = tensor.validate()?;
        if !tensor.is_moe || self.mode == CpuRepackMode::Off {
            return Ok(CpuRepackDecision::KeepCanonical);
        }

        let next_used = self.used_repack_bytes.checked_add(required_bytes);
        match self.mode {
            CpuRepackMode::Off => Ok(CpuRepackDecision::KeepCanonical),
            CpuRepackMode::Auto => {
                if tensor.is_cuda_prefill_eligible || !simd.has_simd() {
                    return Ok(CpuRepackDecision::KeepCanonical);
                }
                match next_used {
                    Some(total) if total <= self.host_ram_cap_bytes => {
                        Ok(CpuRepackDecision::RepackSeparateCopy { required_bytes })
                    }
                    _ => Ok(CpuRepackDecision::KeepCanonical),
                }
            }
            CpuRepackMode::Force => match next_used {
                Some(total) if total <= self.host_ram_cap_bytes => {
                    Ok(CpuRepackDecision::RepackSeparateCopy { required_bytes })
                }
                _ => Err(MoeError::Budget(format!(
                    "CPU repack budget exceeded (used={}, required={}, cap={})",
                    self.used_repack_bytes, required_bytes, self.host_ram_cap_bytes
                ))),
            },
        }
    }

    /// Allocate a separate immutable [`RepackedExpertWeight`] copy if permitted by policy.
    ///
    /// Never mutates or overwrites the canonical GGUF slice and honors [`GgufStorageMode::PureSafeReader`].
    pub fn repack_into_separate_copy(
        &mut self,
        tensor: &CanonicalExpertTensor<'_>,
        simd: CpuSimdCapability,
    ) -> Result<Option<RepackedExpertWeight>, MoeError> {
        match self.plan_repack(tensor, simd)? {
            CpuRepackDecision::KeepCanonical => Ok(None),
            CpuRepackDecision::RepackSeparateCopy { required_bytes } => {
                let next_used = self
                    .used_repack_bytes
                    .checked_add(required_bytes)
                    .ok_or_else(|| MoeError::Budget("repack byte counter overflow".to_string()))?;
                let copied = tensor.bytes.to_vec().into_boxed_slice();
                self.used_repack_bytes = next_used;
                Ok(Some(RepackedExpertWeight {
                    bytes: copied,
                    dtype: tensor.dtype,
                    rows: tensor.rows,
                    cols: tensor.cols,
                    layout: TensorLayout::CpuRepacked,
                    storage_mode: self.storage_mode,
                }))
            }
        }
    }
}

/// Separate immutable CPU-repacked expert weight matrix, zeroized on `Drop`.
#[derive(Debug)]
pub struct RepackedExpertWeight {
    bytes: Box<[u8]>,
    dtype: QuantWeightDType,
    rows: usize,
    cols: usize,
    layout: TensorLayout,
    storage_mode: GgufStorageMode,
}

impl RepackedExpertWeight {
    /// Immutable view of the repacked weight bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Weight quantization format.
    pub fn dtype(&self) -> QuantWeightDType {
        self.dtype
    }

    /// Output row count.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Input column count.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Layout tag (`TensorLayout::CpuRepacked`).
    pub fn layout(&self) -> TensorLayout {
        self.layout
    }

    /// Storage mode under which the source GGUF tensor was read.
    pub fn storage_mode(&self) -> GgufStorageMode {
        self.storage_mode
    }
}

impl Drop for RepackedExpertWeight {
    fn drop(&mut self) {
        self.bytes.zeroize();
    }
}

/// Safe portable quantized CPU kernel for MoE expert dot-product and GEMV execution.
#[derive(Debug, Clone, Copy)]
pub struct QuantizedMoeCpuKernel {
    simd: CpuSimdCapability,
}

impl Default for QuantizedMoeCpuKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl QuantizedMoeCpuKernel {
    /// Construct a kernel probing the host CPU's SIMD capability at runtime.
    pub fn new() -> Self {
        Self {
            simd: CpuSimdCapability::detect(),
        }
    }

    /// Construct a kernel with an explicit [`CpuSimdCapability`] (useful for deterministic tests).
    pub fn with_capability(simd: CpuSimdCapability) -> Self {
        Self { simd }
    }

    /// Return the active [`CpuSimdCapability`].
    pub fn simd_capability(&self) -> CpuSimdCapability {
        self.simd
    }

    /// Compute quantized-weight dot `input` with `f64` accumulation and full bounds/finite checks.
    pub fn dot_f32(
        &self,
        weight_bytes: &[u8],
        dtype: QuantWeightDType,
        input: &[f32],
    ) -> Result<f32, MoeError> {
        if input.is_empty() || weight_bytes.is_empty() {
            return Err(MoeError::Execution(
                "dot_f32 inputs and weights must be non-empty".to_string(),
            ));
        }
        for (idx, &v) in input.iter().enumerate() {
            if !v.is_finite() {
                return Err(MoeError::Execution(format!(
                    "non-finite input activation at index {idx}"
                )));
            }
        }
        let blk_elems = dtype.block_elements();
        if !input.len().is_multiple_of(blk_elems) {
            return Err(MoeError::Execution(format!(
                "input length {} is not divisible by block size {blk_elems}",
                input.len()
            )));
        }
        let n_blocks = input.len() / blk_elems;
        let expected_bytes = n_blocks
            .checked_mul(dtype.block_bytes())
            .ok_or_else(|| MoeError::Budget("dot_f32 weight byte size overflow".to_string()))?;
        if weight_bytes.len() != expected_bytes {
            return Err(MoeError::Execution(format!(
                "weight byte length {} does not match expected {expected_bytes}",
                weight_bytes.len()
            )));
        }

        let acc = match dtype {
            QuantWeightDType::F32 => dot_f32_raw(weight_bytes, input)?,
            QuantWeightDType::F16 => dot_f16_raw(weight_bytes, input)?,
            QuantWeightDType::Q8_0 => dot_q8_0_raw(weight_bytes, input)?,
            QuantWeightDType::Q4_0 => dot_q4_0_raw(weight_bytes, input)?,
        };
        Ok(acc as f32)
    }

    /// Execute `output = W * input` over a [`RepackedExpertWeight`].
    pub fn gemv_repacked(
        &self,
        weight: &RepackedExpertWeight,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), MoeError> {
        self.gemv_bytes(
            weight.bytes(),
            weight.dtype(),
            weight.rows(),
            weight.cols(),
            weight.layout(),
            input,
            output,
        )
    }

    /// Execute `output = W * input` over raw weight bytes, zeroizing ephemeral scratch storage.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_bytes(
        &self,
        weight_bytes: &[u8],
        dtype: QuantWeightDType,
        rows: usize,
        cols: usize,
        _layout: TensorLayout,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), MoeError> {
        if rows == 0 || cols == 0 {
            return Err(MoeError::Execution(
                "gemv_bytes rows and cols must be non-zero".to_string(),
            ));
        }
        if input.len() != cols || output.len() != rows {
            return Err(MoeError::Execution(format!(
                "gemv_bytes shape mismatch: weight=({rows}x{cols}), input={}, output={}",
                input.len(),
                output.len()
            )));
        }
        let blk_elems = dtype.block_elements();
        if !cols.is_multiple_of(blk_elems) {
            return Err(MoeError::Execution(format!(
                "gemv_bytes cols ({cols}) must be a multiple of block size ({blk_elems})"
            )));
        }
        let row_bytes = (cols / blk_elems)
            .checked_mul(dtype.block_bytes())
            .ok_or_else(|| MoeError::Budget("gemv_bytes row_bytes overflow".to_string()))?;
        let total_bytes = rows
            .checked_mul(row_bytes)
            .ok_or_else(|| MoeError::Budget("gemv_bytes total_bytes overflow".to_string()))?;
        if weight_bytes.len() != total_bytes {
            return Err(MoeError::Execution(format!(
                "gemv_bytes weight byte length {} does not match expected {total_bytes}",
                weight_bytes.len()
            )));
        }

        let mut scratch = Zeroizing::new(vec![0.0f32; rows]);
        if rows.saturating_mul(cols) >= 65_536 && rayon::current_num_threads() > 1 {
            scratch
                .par_iter_mut()
                .zip(weight_bytes.par_chunks_exact(row_bytes))
                .try_for_each(|(dst, row_slice)| -> Result<(), MoeError> {
                    *dst = self.dot_f32(row_slice, dtype, input)?;
                    Ok(())
                })?;
        } else {
            for (r, row_slice) in weight_bytes.chunks_exact(row_bytes).enumerate() {
                scratch[r] = self.dot_f32(row_slice, dtype, input)?;
            }
        }
        output.copy_from_slice(&scratch);
        Ok(())
    }
}

fn dot_f32_raw(weight_bytes: &[u8], input: &[f32]) -> Result<f64, MoeError> {
    let mut acc = 0.0f64;
    for (i, chunk) in weight_bytes.as_chunks::<4>().0.iter().enumerate() {
        let w = f32::from_le_bytes(*chunk);
        if !w.is_finite() {
            return Err(MoeError::Execution(format!(
                "non-finite F32 weight at index {i}"
            )));
        }
        acc += f64::from(w) * f64::from(input[i]);
    }
    Ok(acc)
}

fn dot_f16_raw(weight_bytes: &[u8], input: &[f32]) -> Result<f64, MoeError> {
    let mut acc = 0.0f64;
    for (i, chunk) in weight_bytes.as_chunks::<2>().0.iter().enumerate() {
        let w = f16::from_le_bytes(*chunk).to_f32();
        if !w.is_finite() {
            return Err(MoeError::Execution(format!(
                "non-finite F16 weight at index {i}"
            )));
        }
        acc += f64::from(w) * f64::from(input[i]);
    }
    Ok(acc)
}

fn dot_q8_0_raw(weight_bytes: &[u8], input: &[f32]) -> Result<f64, MoeError> {
    let mut acc = 0.0f64;
    for (b_idx, (blk, x_blk)) in weight_bytes
        .as_chunks::<KV_Q8_0_BLOCK_BYTES>()
        .0
        .iter()
        .zip(input.as_chunks::<KV_QUANT_BLOCK_SIZE>().0.iter())
        .enumerate()
    {
        let scale = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        if !scale.is_finite() {
            return Err(MoeError::Execution(format!(
                "non-finite Q8_0 scale at block {b_idx}"
            )));
        }
        let scale_f64 = f64::from(scale);
        let mut blk_sum = 0.0f64;
        for (&q_byte, &x) in blk[2..].iter().zip(x_blk.iter()) {
            let q = q_byte as i8;
            blk_sum += f64::from(q) * f64::from(x);
        }
        acc += blk_sum * scale_f64;
    }
    Ok(acc)
}

fn dot_q4_0_raw(weight_bytes: &[u8], input: &[f32]) -> Result<f64, MoeError> {
    let mut acc = 0.0f64;
    let half = KV_QUANT_BLOCK_SIZE / 2;
    for (b_idx, (blk, x_blk)) in weight_bytes
        .as_chunks::<KV_Q4_0_BLOCK_BYTES>()
        .0
        .iter()
        .zip(input.as_chunks::<KV_QUANT_BLOCK_SIZE>().0.iter())
        .enumerate()
    {
        let scale = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        if !scale.is_finite() {
            return Err(MoeError::Execution(format!(
                "non-finite Q4_0 scale at block {b_idx}"
            )));
        }
        let scale_f64 = f64::from(scale);
        let mut blk_sum = 0.0f64;
        for (j, &packed) in blk[2..].iter().enumerate() {
            let q0 = i32::from(packed & 0x0f) - 8;
            let q1 = i32::from((packed >> 4) & 0x0f) - 8;
            blk_sum += f64::from(q0) * f64::from(x_blk[j]);
            blk_sum += f64::from(q1) * f64::from(x_blk[j + half]);
        }
        acc += blk_sum * scale_f64;
    }
    Ok(acc)
}
