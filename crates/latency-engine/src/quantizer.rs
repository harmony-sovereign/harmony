//! Adaptive activation quantization for inter-stage pipeline hops:
//! `Fp16` for outlier-heavy LAN tensors (`<= 15 ms`), block-scaled `Int8`
//! for smooth LAN tensors, and `HadamardInt4` for high-RTT WAN links (`> 15 ms`).

use crate::{LatencyError, Result};
use protocol::{DataType, TensorPayload};

/// Block-scaled INT8/INT4 quantizer for WAN transmission compression.
pub struct ActivationQuantizer {
    block_size: usize,
}

fn has_sharp_channel_outliers(values: &[f32]) -> bool {
    if values.len() < 16 {
        return false;
    }
    let mut sum_sq = 0.0f64;
    let mut max_abs = 0.0f32;
    for &v in values {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
        sum_sq += (v as f64) * (v as f64);
    }
    let rms = (sum_sq / (values.len() as f64)).sqrt() as f32;
    // Transformer hidden states (e.g., Qwen2/Llama) often carry isolated 100x channel
    // spikes; a block-scaled Int8 max_abs/127 grid would quantize normal small channels
    // in the same block to zero whenever peak >= 4.0 * rms.
    rms > 1e-12 && max_abs >= 4.0 * rms
}

impl ActivationQuantizer {
    pub fn new(block_size: usize) -> Self {
        Self { block_size }
    }

    /// Quantize FP32 activations to INT8 with per-block scale factors.
    ///
    /// # Returns
    /// `(quantized_data, scale_factors)` where scale_factors have length
    /// `ceil(len / block_size)`.
    pub fn quantize_int8_block_scaled(&self, data: &[f32]) -> Result<(Vec<i8>, Vec<f32>)> {
        if data.is_empty() {
            return Ok((vec![], vec![]));
        }

        let mut quantized = vec![];
        let mut scales = vec![];

        for chunk in data.chunks(self.block_size) {
            // Find max absolute value in block
            let max_abs = chunk
                .iter()
                .map(|x| x.abs())
                .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .unwrap_or(0.0);

            let scale = if max_abs > 0.0 {
                max_abs / 127.0 // INT8 range is [-128, 127]
            } else {
                1.0
            };

            scales.push(scale);

            // Quantize block
            for &val in chunk {
                let q = (val / scale).round().clamp(-128.0, 127.0) as i8;
                quantized.push(q);
            }
        }

        Ok((quantized, scales))
    }

    /// Dequantize INT8 data back to FP32 using scale factors.
    pub fn dequantize_int8_block_scaled(
        &self,
        quantized: &[i8],
        scales: &[f32],
    ) -> Result<Vec<f32>> {
        if scales.is_empty() {
            return Ok(vec![]);
        }

        let mut dequantized = vec![];

        for (block_idx, scale) in scales.iter().enumerate() {
            let start = block_idx * self.block_size;
            let end = std::cmp::min(start + self.block_size, quantized.len());

            for &q in &quantized[start..end] {
                dequantized.push(q as f32 * scale);
            }
        }

        Ok(dequantized)
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Compress an `Fp32` payload into a block-scaled `Int8` payload.
    pub fn quantize_payload(&self, payload: &TensorPayload) -> Result<TensorPayload> {
        let values = payload
            .to_f32()
            .map_err(|e| LatencyError::QuantizationError(e.to_string()))?;
        let (quantized, scales) = self.quantize_int8_block_scaled(&values)?;
        let block_size = u16::try_from(self.block_size).map_err(|_| {
            LatencyError::QuantizationError(format!("block size {} exceeds u16", self.block_size))
        })?;

        let mut out = TensorPayload::new(
            payload.shape.clone(),
            DataType::Int8 { block_size },
            quantized.into_iter().map(|q| q as u8).collect::<Vec<_>>(),
        )
        .with_sequence_offset(payload.sequence_offset);
        out.scale_factors = Some(scales);
        Ok(out)
    }

    /// Compress an `Fp32` payload into `Fp16` for low-RTT LAN/loopback hops (`< 2 ms`).
    pub fn quantize_payload_fp16(&self, payload: &TensorPayload) -> Result<TensorPayload> {
        let values = payload
            .to_f32()
            .map_err(|e| LatencyError::QuantizationError(e.to_string()))?;
        Ok(TensorPayload::from_f16(payload.shape.clone(), &values)
            .with_sequence_offset(payload.sequence_offset))
    }

    /// Compress an `Fp32` payload using Walsh-Hadamard outlier-flattening rotation
    /// followed by symmetric 4-bit block quantization (`DataType::HadamardInt4`) for WAN links.
    pub fn quantize_payload_hadamard_int4(&self, payload: &TensorPayload) -> Result<TensorPayload> {
        let values = payload
            .to_f32()
            .map_err(|e| LatencyError::QuantizationError(e.to_string()))?;
        let row_dim = payload
            .shape
            .last()
            .copied()
            .unwrap_or(values.len() as u32)
            .max(1) as usize;
        let p = protocol::turboquant::padded_hadamard_dim(row_dim);
        let block_size = u16::try_from(self.block_size.clamp(16.min(p), p)).map_err(|_| {
            LatencyError::QuantizationError(format!("block size {} exceeds u16", self.block_size))
        })?;
        if !values.is_empty() && !values.len().is_multiple_of(row_dim) {
            return Err(LatencyError::QuantizationError(format!(
                "payload length {} is not divisible by row_dim {row_dim}",
                values.len()
            )));
        }
        let (packed, scales, _) =
            protocol::turboquant::hadamard_int4_quantize(&values, row_dim, block_size as usize);
        let mut out = TensorPayload::new(
            payload.shape.clone(),
            DataType::HadamardInt4 { block_size },
            packed,
        )
        .with_sequence_offset(payload.sequence_offset);
        out.scale_factors = Some(scales);
        Ok(out)
    }

    /// Adaptive activation compression based on live next-hop EWMA RTT and dynamic range:
    /// - `> 15.0 ms` (WAN / Tailscale): Walsh-Hadamard rotated `HadamardInt4`
    /// - `<= 15.0 ms` (LAN / loopback) with sharp channel outliers (`max_abs >= 4.0 * rms`): `Fp16`
    ///   so small activation channels are never zeroed out across stage boundaries
    /// - `<= 15.0 ms` smooth tensors (`max_abs < 4.0 * rms`): block-scaled `Int8`
    pub fn quantize_adaptive(
        &self,
        payload: &TensorPayload,
        next_hop_rtt_ms: f64,
    ) -> Result<TensorPayload> {
        if payload.dtype != DataType::Fp32 {
            return Ok(payload.clone());
        }
        if next_hop_rtt_ms > 15.0 {
            return self.quantize_payload_hadamard_int4(payload);
        }
        let values = payload
            .to_f32()
            .map_err(|e| LatencyError::QuantizationError(e.to_string()))?;
        if has_sharp_channel_outliers(&values) {
            Ok(TensorPayload::from_f16(payload.shape.clone(), &values)
                .with_sequence_offset(payload.sequence_offset))
        } else {
            let (quantized, scales) = self.quantize_int8_block_scaled(&values)?;
            let block_size = u16::try_from(self.block_size).map_err(|_| {
                LatencyError::QuantizationError(format!(
                    "block size {} exceeds u16",
                    self.block_size
                ))
            })?;
            let mut out = TensorPayload::new(
                payload.shape.clone(),
                DataType::Int8 { block_size },
                quantized.into_iter().map(|q| q as u8).collect::<Vec<_>>(),
            )
            .with_sequence_offset(payload.sequence_offset);
            out.scale_factors = Some(scales);
            Ok(out)
        }
    }

    /// Expand `Fp16`, `Int8`, or `HadamardInt4` payloads back to `Fp32`. `Fp32`
    /// payloads pass through unchanged.
    pub fn dequantize_payload(payload: &TensorPayload) -> Result<TensorPayload> {
        let checked_total_elements = |shape: &[u32]| -> Result<usize> {
            shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
                .ok_or_else(|| {
                    LatencyError::QuantizationError(format!(
                        "shape {shape:?} element count overflow"
                    ))
                })
        };
        let block_size = match payload.dtype {
            DataType::Fp32 => return Ok(payload.clone()),
            DataType::Fp16 => {
                let total = checked_total_elements(&payload.shape)?;
                let values = payload
                    .to_f16_as_f32()
                    .map_err(|e| LatencyError::QuantizationError(e.to_string()))?;
                if values.len() != total {
                    return Err(LatencyError::QuantizationError(format!(
                        "Fp16 shape {:?} does not match {} values",
                        payload.shape,
                        values.len()
                    )));
                }
                return Ok(TensorPayload::from_f32(payload.shape.clone(), &values)
                    .with_sequence_offset(payload.sequence_offset));
            }
            DataType::Bf16 => {
                let total = checked_total_elements(&payload.shape)?;
                let values = payload
                    .to_bf16_as_f32()
                    .map_err(|e| LatencyError::QuantizationError(e.to_string()))?;
                if values.len() != total {
                    return Err(LatencyError::QuantizationError(format!(
                        "Bf16 shape {:?} does not match {} values",
                        payload.shape,
                        values.len()
                    )));
                }
                return Ok(TensorPayload::from_f32(payload.shape.clone(), &values)
                    .with_sequence_offset(payload.sequence_offset));
            }
            DataType::Int8PerToken => {
                let total = checked_total_elements(&payload.shape)?;
                let values = payload
                    .to_int8_per_token_as_f32()
                    .map_err(|e| LatencyError::QuantizationError(e.to_string()))?;
                if values.len() != total {
                    return Err(LatencyError::QuantizationError(format!(
                        "Int8PerToken shape {:?} does not match {} values",
                        payload.shape,
                        values.len()
                    )));
                }
                return Ok(TensorPayload::from_f32(payload.shape.clone(), &values)
                    .with_sequence_offset(payload.sequence_offset));
            }
            DataType::HadamardInt4 { block_size } if block_size > 0 => {
                let scales = payload.scale_factors.as_deref().ok_or_else(|| {
                    LatencyError::QuantizationError("HadamardInt4 payload missing scales".into())
                })?;
                let total = checked_total_elements(&payload.shape)?;
                if total == 0 {
                    if !payload.data.is_empty() || !scales.is_empty() {
                        return Err(LatencyError::QuantizationError(format!(
                            "empty HadamardInt4 shape {:?} has non-empty data ({} bytes) or scales ({})",
                            payload.shape,
                            payload.data.len(),
                            scales.len()
                        )));
                    }
                    return Ok(TensorPayload::new(
                        payload.shape.clone(),
                        DataType::Fp32,
                        Vec::new(),
                    )
                    .with_sequence_offset(payload.sequence_offset));
                }
                let row_dim = payload.shape.last().copied().unwrap_or(1).max(1) as usize;
                if !total.is_multiple_of(row_dim) {
                    return Err(LatencyError::QuantizationError(format!(
                        "HadamardInt4 total elements {total} is not divisible by row_dim {row_dim}"
                    )));
                }
                let rows = total / row_dim;
                let p = row_dim.max(4).checked_next_power_of_two().ok_or_else(|| {
                    LatencyError::QuantizationError(format!(
                        "HadamardInt4 row_dim {row_dim} exceeds power-of-two range"
                    ))
                })?;
                let total_rot = rows.checked_mul(p).ok_or_else(|| {
                    LatencyError::QuantizationError(
                        "HadamardInt4 rotated element count overflow".into(),
                    )
                })?;
                let effective_block_size = (block_size as usize).clamp(16.min(p), p);
                let expected_packed_bytes = total_rot.div_ceil(2);
                let expected_scales = total_rot.div_ceil(effective_block_size);
                if payload.data.len() != expected_packed_bytes {
                    return Err(LatencyError::QuantizationError(format!(
                        "HadamardInt4 payload length {} does not match expected {expected_packed_bytes} for shape {:?}",
                        payload.data.len(),
                        payload.shape
                    )));
                }
                if scales.len() != expected_scales {
                    return Err(LatencyError::QuantizationError(format!(
                        "HadamardInt4 scale count {} does not match expected {expected_scales} for shape {:?} (block_size={effective_block_size})",
                        scales.len(),
                        payload.shape
                    )));
                }
                let values = protocol::turboquant::hadamard_int4_dequantize(
                    &payload.data,
                    scales,
                    rows,
                    row_dim,
                    block_size as usize,
                );
                return Ok(TensorPayload::from_f32(payload.shape.clone(), &values)
                    .with_sequence_offset(payload.sequence_offset));
            }
            DataType::Int8 { block_size } if block_size > 0 => block_size as usize,
            ref other => {
                return Err(LatencyError::QuantizationError(format!(
                    "cannot dequantize {other:?}"
                )))
            }
        };
        let scales = payload.scale_factors.as_deref().ok_or_else(|| {
            LatencyError::QuantizationError("Int8 payload has no scale factors".into())
        })?;
        if scales.len() != payload.data.len().div_ceil(block_size) {
            return Err(LatencyError::QuantizationError(format!(
                "{} scale factors for {} values in blocks of {block_size}",
                scales.len(),
                payload.data.len()
            )));
        }
        let total_elements = checked_total_elements(&payload.shape)?;
        if total_elements != payload.data.len() {
            return Err(LatencyError::QuantizationError(format!(
                "shape {:?} does not match {} values",
                payload.shape,
                payload.data.len()
            )));
        }

        let quantized: Vec<i8> = payload.data.iter().map(|&b| b as i8).collect();
        let values = ActivationQuantizer::new(block_size)
            .dequantize_int8_block_scaled(&quantized, scales)?;
        Ok(TensorPayload::from_f32(payload.shape.clone(), &values)
            .with_sequence_offset(payload.sequence_offset))
    }

    /// Measure quantization error (max absolute difference).
    pub fn measure_quantization_error(
        &self,
        original: &[f32],
        quantized: &[i8],
        scales: &[f32],
    ) -> Result<f32> {
        let dequantized = self.dequantize_int8_block_scaled(quantized, scales)?;

        let max_error = original
            .iter()
            .zip(dequantized.iter())
            .map(|(o, d)| (o - d).abs())
            .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or(0.0);

        Ok(max_error)
    }

    /// Measure relative quantization error (percentage).
    pub fn measure_relative_error(
        &self,
        original: &[f32],
        quantized: &[i8],
        scales: &[f32],
    ) -> Result<f32> {
        let dequantized = self.dequantize_int8_block_scaled(quantized, scales)?;

        let sum_abs_original: f32 = original.iter().map(|x| x.abs()).sum();
        if sum_abs_original < 1e-10 {
            return Ok(0.0);
        }

        let sum_error: f32 = original
            .iter()
            .zip(dequantized.iter())
            .map(|(o, d)| (o - d).abs())
            .sum();

        Ok((sum_error / sum_abs_original) * 100.0)
    }
}

#[cfg(test)]
#[path = "quantizer_tests.rs"]
mod tests;
