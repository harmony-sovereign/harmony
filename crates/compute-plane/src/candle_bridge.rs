//! Bridge between `candle_core::Tensor` (`F16`, `BF16`, `F32`) and modular
//! [`protocol::ActivationCodec`] implementations (`Fp16Codec`, `Int8PerTokenCodec`).

use crate::candle_backend::{engine_err, CResult};
use bytes::Bytes;
use candle_core::{CpuStorage, DType, Device, Storage, Tensor};
use protocol::{ActivationCodec, ResolvedWirePrecision};

/// Encode a `candle_core::Tensor` (`F32`, `F16`, or `BF16`) into raw wire bytes using `codec`.
pub fn encode_tensor_with_codec(tensor: &Tensor, codec: &dyn ActivationCodec) -> CResult<Bytes> {
    let dims = tensor.dims();
    let total = dims
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| engine_err("tensor element count overflow"))?;

    // Zero-Vec<f32> fast path when an F16 tensor is encoded with Fp16Codec.
    if codec.precision() == ResolvedWirePrecision::Fp16 && tensor.dtype() == DType::F16 {
        let cpu_f16 = tensor.to_device(&Device::Cpu)?.contiguous()?;
        let (storage, layout) = cpu_f16.storage_and_layout();
        if let Storage::Cpu(CpuStorage::F16(vec)) = &*storage {
            let slice = vec
                .get(layout.start_offset()..layout.start_offset() + total)
                .ok_or_else(|| engine_err("f16 tensor slice out of bounds"))?;
            if slice.iter().any(|v| !v.is_finite()) {
                return Err(engine_err("activations contain NaN/Inf"));
            }
            #[cfg(target_endian = "little")]
            {
                return Ok(Bytes::copy_from_slice(bytemuck::cast_slice(slice)));
            }
            #[cfg(not(target_endian = "little"))]
            {
                let mut out = Vec::with_capacity(total * 2);
                for v in slice {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                return Ok(Bytes::from(out));
            }
        }
    }

    let cpu_f32 = tensor
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .contiguous()?;
    let (storage, layout) = cpu_f32.storage_and_layout();
    let slice = match &*storage {
        Storage::Cpu(CpuStorage::F32(vec)) => vec
            .get(layout.start_offset()..layout.start_offset() + total)
            .ok_or_else(|| engine_err("contiguous f32 tensor slice out of bounds"))?,
        _ => {
            return Err(engine_err(format!(
                "expected contiguous CPU f32 tensor storage, got {:?}",
                cpu_f32.device()
            )));
        }
    };

    let mut out = Vec::new();
    codec
        .encode(slice, dims, &mut out)
        .map_err(|e| engine_err(e.to_string()))?;
    Ok(Bytes::from(out))
}

/// Decode wire `payload` bytes of `shape` via `codec` into a `candle_core::Tensor`
/// with `target_dtype` on `device`.
pub fn decode_tensor_with_codec(
    payload: &[u8],
    shape: &[usize],
    codec: &dyn ActivationCodec,
    target_dtype: DType,
    device: &Device,
) -> CResult<Tensor> {
    let mut values = Vec::new();
    codec
        .decode(payload, shape, &mut values)
        .map_err(|e| engine_err(e.to_string()))?;
    let tensor = Tensor::from_vec(values, shape, device)?;
    if target_dtype == DType::F32 {
        Ok(tensor)
    } else {
        Ok(tensor.to_dtype(target_dtype)?)
    }
}

#[cfg(test)]
#[path = "candle_bridge_tests.rs"]
mod tests;
