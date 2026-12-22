use super::*;
use crate::{CandleConfig, CandleSliceBackend};
use candle_core::{Device, Tensor};
use protocol::{DataType, InferenceEngine, SessionId, TensorPayload, WireDType};

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    if na == 0.0 && nb == 0.0 {
        1.0
    } else if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        (dot / (na.sqrt() * nb.sqrt())) as f32
    }
}

#[test]
fn wire_codec_round_trips_all_four_wire_dtypes_and_rejects_non_finite() {
    let dev = Device::Cpu;
    let rows = 3usize;
    let hidden = 64usize;
    let mut vals = Vec::with_capacity(rows * hidden);
    for r in 0..rows {
        for c in 0..hidden {
            if r == 1 {
                vals.push(0.0); // all-zero row for Int8PerToken scale=0 test
            } else {
                vals.push(((r * 17 + c) as f32 - 32.0) * 0.125);
            }
        }
    }
    let tensor = Tensor::from_vec(vals.clone(), (1, rows, hidden), &dev).unwrap();

    for wire_dtype in [
        WireDType::F32,
        WireDType::F16,
        WireDType::Bf16,
        WireDType::Int8PerToken,
    ] {
        let payload = tensor_to_wire_payload(&tensor, wire_dtype, 5).unwrap();
        assert_eq!(payload.sequence_offset, 5);
        assert_eq!(payload.shape, vec![1, rows as u32, hidden as u32]);
        assert_eq!(payload.dtype, wire_dtype.to_data_type());
        let expected_bytes = match wire_dtype {
            WireDType::F32 => rows * hidden * 4,
            WireDType::F16 | WireDType::Bf16 => rows * hidden * 2,
            WireDType::Int8PerToken => rows * (4 + hidden),
        };
        assert_eq!(payload.data.len(), expected_bytes);
        if wire_dtype == WireDType::Int8PerToken {
            // Verify interleaved [f32 scale LE][i8; hidden] layout: row 1 is all-zero -> scale=1.0
            let row1_offset = 4 + hidden;
            let row1_scale = f32::from_le_bytes(
                payload.data[row1_offset..row1_offset + 4]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(row1_scale, 1.0);
        }

        let decoded = wire_payload_to_tensor(&payload, &dev, hidden).unwrap();
        assert_eq!(decoded.dims3().unwrap(), (1, rows, hidden));
        let dec_vals = decoded.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(dec_vals.len(), vals.len());
        assert!(
            cosine_sim(&vals, &dec_vals) >= 0.999,
            "cosine similarity too low for {wire_dtype:?}"
        );
    }

    // F16 finite overflow clamping (100_000.0 -> 65504.0)
    let big = Tensor::from_vec(vec![100_000.0f32, -100_000.0], (1, 1, 2), &dev).unwrap();
    let big_f16 = tensor_to_wire_payload(&big, WireDType::F16, 0).unwrap();
    let dec_big = wire_payload_to_tensor(&big_f16, &dev, 2)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert!(dec_big[0].is_finite() && (dec_big[0] - 65504.0).abs() < 1e-2);
    assert!(dec_big[1].is_finite() && (dec_big[1] + 65504.0).abs() < 1e-2);

    // Reject NaN/Inf cleanly across quantized wire dtypes
    let nan_t = Tensor::from_vec(vec![f32::NAN, 1.0], (1, 1, 2), &dev).unwrap();
    let inf_t = Tensor::from_vec(vec![f32::INFINITY, 1.0], (1, 1, 2), &dev).unwrap();
    for wd in [WireDType::F16, WireDType::Bf16, WireDType::Int8PerToken] {
        assert!(tensor_to_wire_payload(&nan_t, wd, 0).is_err());
        assert!(tensor_to_wire_payload(&inf_t, wd, 0).is_err());
    }
}

#[tokio::test]
async fn candle_slice_backend_natively_ingests_and_emits_all_wire_dtypes() {
    let mut cfg = CandleConfig::tiny();
    cfg.n_layers = 4;
    let prompt = TensorPayload::from_token_ids(&[1, 2, 3, 4]).with_sequence_offset(0);

    let mut whole = CandleSliceBackend::from_tiny_config(cfg.clone(), 11).unwrap();
    whole.load_layer_slice(0, 4).await.unwrap();
    let want_logits = whole
        .forward_activations(prompt.clone(), SessionId(1))
        .await
        .unwrap()
        .to_f32()
        .unwrap();

    for (idx, wire_dtype) in [
        WireDType::F32,
        WireDType::F16,
        WireDType::Bf16,
        WireDType::Int8PerToken,
    ]
    .into_iter()
    .enumerate()
    {
        let sid = SessionId(100 + idx as u64);
        let mut s0 = CandleSliceBackend::from_tiny_config(cfg.clone(), 11)
            .unwrap()
            .with_wire_dtype(wire_dtype);
        let mut s1 = CandleSliceBackend::from_tiny_config(cfg.clone(), 11)
            .unwrap()
            .with_wire_dtype(wire_dtype);
        assert!(s0.supports_native_wire_dtypes());
        s0.load_layer_slice(0, 2).await.unwrap();
        s1.load_layer_slice(2, 4).await.unwrap();

        let h = s0.forward_activations(prompt.clone(), sid).await.unwrap();
        assert_eq!(h.dtype, wire_dtype.to_data_type());
        let logits = s1.forward_activations(h, sid).await.unwrap();
        assert_eq!(logits.dtype, DataType::Fp32);
        let got = logits.to_f32().unwrap();
        let cos = cosine_sim(&want_logits, &got);
        assert!(
            cos >= 0.995,
            "2-stage candle pipeline failed for {wire_dtype:?}: cosine={cos}"
        );
    }
}
