//! Direct zero-`Vec<f32>` tensor wire encoding/decoding for [`crate::CandleSliceBackend`].
//!
//! Uses `candle_core::Tensor::storage_and_layout()` + `bytemuck::cast_slice` on CPU
//! and `Tensor::from_raw_buffer` on decode so activation hops avoid redundant
//! `to_vec1::<f32>()` / `Tensor::from_vec` intermediate buffers.

use crate::candle_backend::{engine_err, CResult};
use bytes::Bytes;
use candle_core::{CpuStorage, DType, Device, Storage, Tensor};
use protocol::activation::{encode_bf16_bytes, encode_f16_bytes, encode_int8_per_token_bytes};
use protocol::{DataType, TensorPayload, WireDType};

fn borrow_contiguous_f32<'a>(
    x: &'a Tensor,
    storage: &'a Storage,
    offset: usize,
    len: usize,
) -> CResult<&'a [f32]> {
    match storage {
        Storage::Cpu(CpuStorage::F32(vec)) => vec
            .get(offset..offset + len)
            .ok_or_else(|| engine_err("contiguous f32 tensor slice out of bounds")),
        _ => Err(engine_err(format!(
            "expected contiguous CPU f32 tensor storage, got {:?}",
            x.device()
        ))),
    }
}

fn encode_cpu_f16(
    x: &Tensor,
    shape: Vec<u32>,
    elem_count: usize,
    seq_offset: u32,
) -> CResult<TensorPayload> {
    if !matches!(x.device(), Device::Cpu) {
        let cpu_f16 = x
            .clamp(-65504.0, 65504.0)?
            .to_dtype(DType::F16)?
            .to_device(&Device::Cpu)?
            .contiguous()?;
        let (storage, layout) = cpu_f16.storage_and_layout();
        if let Storage::Cpu(CpuStorage::F16(vec)) = &*storage {
            let slice = vec
                .get(layout.start_offset()..layout.start_offset() + elem_count)
                .ok_or_else(|| engine_err("f16 tensor slice out of bounds"))?;
            if slice.iter().any(|v| !v.is_finite()) {
                return Err(engine_err("activations contain NaN/Inf"));
            }
            #[cfg(target_endian = "little")]
            let data = Bytes::copy_from_slice(bytemuck::cast_slice(slice));
            #[cfg(not(target_endian = "little"))]
            let data = {
                let mut out = Vec::with_capacity(elem_count * 2);
                for v in slice {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Bytes::from(out)
            };
            return Ok(
                TensorPayload::new(shape, DataType::Fp16, data).with_sequence_offset(seq_offset)
            );
        }
    }
    let cpu = x
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .contiguous()?;
    let (storage, layout) = cpu.storage_and_layout();
    let slice = borrow_contiguous_f32(&cpu, &storage, layout.start_offset(), elem_count)?;
    let data = encode_f16_bytes(slice).map_err(|e| engine_err(e.to_string()))?;
    Ok(TensorPayload::new(shape, DataType::Fp16, data).with_sequence_offset(seq_offset))
}

fn encode_cpu_bf16(
    x: &Tensor,
    shape: Vec<u32>,
    elem_count: usize,
    seq_offset: u32,
) -> CResult<TensorPayload> {
    if !matches!(x.device(), Device::Cpu) {
        let cpu_bf16 = x
            .to_dtype(DType::BF16)?
            .to_device(&Device::Cpu)?
            .contiguous()?;
        let (storage, layout) = cpu_bf16.storage_and_layout();
        if let Storage::Cpu(CpuStorage::BF16(vec)) = &*storage {
            let slice = vec
                .get(layout.start_offset()..layout.start_offset() + elem_count)
                .ok_or_else(|| engine_err("bf16 tensor slice out of bounds"))?;
            if slice.iter().any(|v| !v.is_finite()) {
                return Err(engine_err("activations contain NaN/Inf"));
            }
            #[cfg(target_endian = "little")]
            let data = Bytes::copy_from_slice(bytemuck::cast_slice(slice));
            #[cfg(not(target_endian = "little"))]
            let data = {
                let mut out = Vec::with_capacity(elem_count * 2);
                for v in slice {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Bytes::from(out)
            };
            return Ok(
                TensorPayload::new(shape, DataType::Bf16, data).with_sequence_offset(seq_offset)
            );
        }
    }
    let cpu = x
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .contiguous()?;
    let (storage, layout) = cpu.storage_and_layout();
    let slice = borrow_contiguous_f32(&cpu, &storage, layout.start_offset(), elem_count)?;
    let data = encode_bf16_bytes(slice).map_err(|e| engine_err(e.to_string()))?;
    Ok(TensorPayload::new(shape, DataType::Bf16, data).with_sequence_offset(seq_offset))
}

/// Convert a 3D `[1, T, H]` `candle_core::Tensor` directly into a [`TensorPayload`]
/// using `wire_dtype`, without `to_vec1::<f32>()` heap allocations.
pub fn tensor_to_wire_payload(
    x: &Tensor,
    wire_dtype: WireDType,
    seq_offset: u32,
) -> CResult<TensorPayload> {
    let (b, t, h) = x.dims3()?;
    if b != 1 {
        return Err(engine_err(format!(
            "wire_codec requires batch=1, got shape [{b}, {t}, {h}]"
        )));
    }
    let elem_count = t
        .checked_mul(h)
        .ok_or_else(|| engine_err("tensor element count overflow"))?;
    let shape = vec![1, t as u32, h as u32];

    match wire_dtype {
        WireDType::F32 => {
            let cpu = x
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?
                .contiguous()?;
            let (storage, layout) = cpu.storage_and_layout();
            let slice = borrow_contiguous_f32(&cpu, &storage, layout.start_offset(), elem_count)?;
            Ok(TensorPayload::from_f32(shape, slice).with_sequence_offset(seq_offset))
        }
        WireDType::F16 => encode_cpu_f16(x, shape, elem_count, seq_offset),
        WireDType::Bf16 => encode_cpu_bf16(x, shape, elem_count, seq_offset),
        WireDType::Int8PerToken => {
            let cpu = x
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?
                .contiguous()?;
            let (storage, layout) = cpu.storage_and_layout();
            let slice = borrow_contiguous_f32(&cpu, &storage, layout.start_offset(), elem_count)?;
            let data =
                encode_int8_per_token_bytes(slice, t, h).map_err(|e| engine_err(e.to_string()))?;
            Ok(TensorPayload::new(shape, DataType::Int8PerToken, data)
                .with_sequence_offset(seq_offset))
        }
    }
}

/// Convert a [`TensorPayload`] (`Fp32`, `Fp16`, `Bf16`, or `Int8PerToken`) directly
/// into an `F32` `candle_core::Tensor` on `device`.
pub fn wire_payload_to_tensor(
    payload: &TensorPayload,
    device: &Device,
    expected_hidden_size: usize,
) -> CResult<Tensor> {
    if payload.shape.len() != 3 || payload.shape[0] != 1 {
        return Err(engine_err(format!(
            "hidden states must have shape [1, seq, {expected_hidden_size}], got {:?}",
            payload.shape
        )));
    }
    let t = payload.shape[1] as usize;
    let h = payload.shape[2] as usize;
    if h != expected_hidden_size {
        return Err(engine_err(format!(
            "hidden states must be [1, seq, {expected_hidden_size}], got {:?}",
            payload.shape
        )));
    }
    let elem_count = t
        .checked_mul(h)
        .ok_or_else(|| engine_err("hidden state element count overflow"))?;

    match payload.dtype {
        DataType::Fp32 => {
            let expected_bytes = elem_count * 4;
            if payload.data.len() != expected_bytes {
                return Err(engine_err(format!(
                    "Fp32 payload length {} != expected {expected_bytes}",
                    payload.data.len()
                )));
            }
            Ok(Tensor::from_raw_buffer(
                &payload.data,
                DType::F32,
                &[1, t, h],
                device,
            )?)
        }
        DataType::Fp16 => {
            let expected_bytes = elem_count * 2;
            if payload.data.len() != expected_bytes {
                return Err(engine_err(format!(
                    "Fp16 payload length {} != expected {expected_bytes}",
                    payload.data.len()
                )));
            }
            Ok(
                Tensor::from_raw_buffer(&payload.data, DType::F16, &[1, t, h], device)?
                    .to_dtype(DType::F32)?,
            )
        }
        DataType::Bf16 => {
            let expected_bytes = elem_count * 2;
            if payload.data.len() != expected_bytes {
                return Err(engine_err(format!(
                    "Bf16 payload length {} != expected {expected_bytes}",
                    payload.data.len()
                )));
            }
            Ok(
                Tensor::from_raw_buffer(&payload.data, DType::BF16, &[1, t, h], device)?
                    .to_dtype(DType::F32)?,
            )
        }
        DataType::Int8PerToken => {
            let values = payload
                .to_int8_per_token_as_f32()
                .map_err(|e| engine_err(e.to_string()))?;
            Ok(Tensor::from_vec(values, (1, t, h), device)?)
        }
        ref other => Err(engine_err(format!(
            "this stage takes Fp32/Fp16/Bf16/Int8PerToken hidden states, not {other:?}"
        ))),
    }
}

#[cfg(test)]
#[path = "wire_codec_tests.rs"]
mod tests;
