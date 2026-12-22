use super::*;
use candle_core::{DType, Device, Tensor};
use protocol::activation::ActivationHeader;
use protocol::{
    decode_aswt_frame, Fp16Codec, Int8PerTokenCodec, SessionId, ACTIVATION_HEADER_BYTES,
    FLAG_QUANT_INT8,
};

#[test]
fn test_aswt_roundtrip_fp16_and_int8() {
    let dev = Device::Cpu;
    let rows = 4usize;
    let hidden = 64usize;
    let vals: Vec<f32> = (0..(rows * hidden))
        .map(|i| ((i % 29) as f32 - 14.0) * 0.25)
        .collect();
    let base_f32 = Tensor::from_vec(vals.clone(), (1, rows, hidden), &dev).unwrap();

    for compute_dtype in [DType::F32, DType::F16, DType::BF16] {
        let tensor = base_f32.to_dtype(compute_dtype).unwrap();

        // 1. Fp16Codec -> ASWT flags=0x00
        let fp16_bytes = encode_tensor_with_codec(&tensor, &Fp16Codec).unwrap();
        assert_eq!(fp16_bytes.len(), rows * hidden * 2);
        let fp16_hdr = ActivationHeader::new(
            protocol::activation::WireTensorDType::F16,
            SessionId(5),
            3,
            &[1, rows as u32, hidden as u32],
            fp16_bytes.len(),
        )
        .unwrap();
        assert_eq!(fp16_hdr.flags, 0);
        let mut fp16_frame = Vec::with_capacity(ACTIVATION_HEADER_BYTES + fp16_bytes.len());
        fp16_frame.extend_from_slice(&fp16_hdr.encode_to_bytes());
        fp16_frame.extend_from_slice(&fp16_bytes);
        let (dec_hdr, _) = decode_aswt_frame(&fp16_frame).unwrap();
        assert_eq!(dec_hdr.flags, 0);

        let dec_fp16 = decode_tensor_with_codec(
            &fp16_bytes,
            &[1, rows, hidden],
            &Fp16Codec,
            compute_dtype,
            &dev,
        )
        .unwrap();
        assert_eq!(dec_fp16.dtype(), compute_dtype);
        assert_eq!(dec_fp16.dims3().unwrap(), (1, rows, hidden));

        // 2. Int8PerTokenCodec -> ASWT flags=FLAG_QUANT_INT8 (0x02)
        let int8_bytes = encode_tensor_with_codec(&tensor, &Int8PerTokenCodec).unwrap();
        assert_eq!(int8_bytes.len(), rows * (4 + hidden));
        let int8_hdr = ActivationHeader::with_flags(
            protocol::activation::WireTensorDType::Int8PerToken,
            FLAG_QUANT_INT8,
            SessionId(5),
            3,
            &[1, rows as u32, hidden as u32],
            int8_bytes.len(),
        )
        .unwrap();
        assert_eq!(int8_hdr.flags, FLAG_QUANT_INT8);
        let mut int8_frame = Vec::with_capacity(ACTIVATION_HEADER_BYTES + int8_bytes.len());
        int8_frame.extend_from_slice(&int8_hdr.encode_to_bytes());
        int8_frame.extend_from_slice(&int8_bytes);
        let (dec_i8_hdr, _) = decode_aswt_frame(&int8_frame).unwrap();
        assert_eq!(dec_i8_hdr.flags, FLAG_QUANT_INT8);

        let dec_int8 = decode_tensor_with_codec(
            &int8_bytes,
            &[1, rows, hidden],
            &Int8PerTokenCodec,
            compute_dtype,
            &dev,
        )
        .unwrap();
        assert_eq!(dec_int8.dtype(), compute_dtype);
        assert_eq!(dec_int8.dims3().unwrap(), (1, rows, hidden));
        let dec_vals = dec_int8
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        for (&orig, &got) in vals.iter().zip(dec_vals.iter()) {
            assert!((orig - got).abs() < 0.15, "orig={orig} got={got}");
        }
    }
}

#[test]
fn test_candle_bridge_rejects_non_finite_and_bad_shapes() {
    let dev = Device::Cpu;
    let nan_tensor = Tensor::from_vec(vec![f32::NAN, 1.0, 2.0, 3.0], (1, 1, 4), &dev).unwrap();
    assert!(encode_tensor_with_codec(&nan_tensor, &Fp16Codec).is_err());
    assert!(encode_tensor_with_codec(&nan_tensor, &Int8PerTokenCodec).is_err());

    let rank1 = Tensor::from_vec(vec![1.0_f32, 2.0], (2,), &dev).unwrap();
    assert!(encode_tensor_with_codec(&rank1, &Int8PerTokenCodec).is_err());

    assert!(
        decode_tensor_with_codec(&[0u8; 3], &[1, 1, 4], &Int8PerTokenCodec, DType::F32, &dev)
            .is_err()
    );
}
