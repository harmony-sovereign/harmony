use super::*;

struct Lcg(u64);

impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) / ((1u32 << 24) as f32)
    }

    /// Deterministic Box-Muller standard normal sample.
    fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-6);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

fn relative_l2_error(orig: &[f32], dec: &[f32]) -> f32 {
    let mut err_sq = 0.0f64;
    let mut norm_sq = 0.0f64;
    for (&a, &b) in orig.iter().zip(dec.iter()) {
        let d = f64::from(a - b);
        err_sq += d * d;
        norm_sq += f64::from(a) * f64::from(a);
    }
    if norm_sq == 0.0 {
        return err_sq.sqrt() as f32;
    }
    (err_sq.sqrt() / norm_sq.sqrt()) as f32
}

#[test]
fn test_int8_roundtrip_accuracy() {
    let codec = Int8PerTokenCodec;
    assert_eq!(codec.precision(), ResolvedWirePrecision::Int8);
    let mut rng = Lcg(0x5EED_1234_ABCD_EF01);

    for (shape, is_normal) in [
        (vec![1usize, 1, 5120], true),
        (vec![1usize, 1, 5120], false),
        (vec![2usize, 64, 4096], true),
        (vec![2usize, 512, 4096], false),
    ] {
        let total: usize = shape.iter().product();
        let hidden = *shape.last().unwrap();
        let data: Vec<f32> = (0..total)
            .map(|_| {
                if is_normal {
                    rng.next_normal() * 1.75
                } else {
                    (rng.next_f32() * 2.0 - 1.0) * 5.0
                }
            })
            .collect();

        let mut wire = Vec::new();
        codec.encode(&data, &shape, &mut wire).expect("encode int8");
        let mut decoded = Vec::new();
        codec
            .decode(&wire, &shape, &mut decoded)
            .expect("decode int8");
        assert_eq!(decoded.len(), data.len());

        let rel = relative_l2_error(&data, &decoded);
        assert!(
            rel < 0.015,
            "relative L2 error {rel} >= 0.015 for shape {shape:?} normal={is_normal}"
        );

        let num_rows = total / hidden;
        for r in 0..num_rows {
            let row_slice = &data[r * hidden..(r + 1) * hidden];
            let dec_slice = &decoded[r * hidden..(r + 1) * hidden];
            let absmax = row_slice.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let row_scale = if absmax == 0.0 { 1.0 } else { absmax / 127.0 };
            for (&orig, &dec) in row_slice.iter().zip(dec_slice.iter()) {
                assert!(
                    (orig - dec).abs() <= row_scale + 1e-5,
                    "element error {} exceeded row scale {row_scale}",
                    (orig - dec).abs()
                );
            }
        }
    }
}
#[test]
fn test_int8_edge_cases() {
    let codec = Int8PerTokenCodec;
    let mut wire = Vec::new();
    let mut decoded = Vec::new();

    // 1. All-zeros row decodes cleanly with finite scale=1.0 and zero NaN/Inf
    let zeros = vec![0.0f32; 16];
    codec.encode(&zeros, &[1, 2, 8], &mut wire).unwrap();
    assert_eq!(wire.len(), 2 * (4 + 8));
    let scale0 = f32::from_le_bytes(wire[0..4].try_into().unwrap());
    assert_eq!(scale0, 1.0);
    codec.decode(&wire, &[1, 2, 8], &mut decoded).unwrap();
    assert_eq!(decoded, zeros);

    // 2. Negative-only values
    let negs = vec![-10.0, -3.5, -0.25, -1.0];
    codec.encode(&negs, &[1, 1, 4], &mut wire).unwrap();
    codec.decode(&wire, &[1, 1, 4], &mut decoded).unwrap();
    for (&o, &d) in negs.iter().zip(decoded.iter()) {
        assert!((o - d).abs() <= (10.0 / 127.0) + 1e-5);
    }

    // 3. Single large outlier channel (1e4 vs 1e-2)
    let outlier = vec![1e4_f32, 0.01, -0.01, 5000.0];
    codec.encode(&outlier, &[1, 1, 4], &mut wire).unwrap();
    codec.decode(&wire, &[1, 1, 4], &mut decoded).unwrap();
    assert!((decoded[0] - 1e4).abs() < 100.0);
    assert!(decoded.iter().all(|v| v.is_finite()));

    // 4. hidden_dim = 1
    let dim1 = vec![-3.0, 0.0, 7.5];
    codec.encode(&dim1, &[1, 3, 1], &mut wire).unwrap();
    assert_eq!(wire.len(), 3 * (4 + 1));
    codec.decode(&wire, &[1, 3, 1], &mut decoded).unwrap();
    assert!((decoded[0] + 3.0).abs() < 1e-4);
    assert_eq!(decoded[1], 0.0);
    assert!((decoded[2] - 7.5).abs() < 1e-4);

    // 5. Reject rank < 2 and hidden_dim == 0
    assert!(matches!(
        codec.encode(&[1.0, 2.0], &[2], &mut wire),
        Err(CodecError::InvalidShape(_))
    ));
    assert!(matches!(
        codec.encode(&[], &[1, 0], &mut wire),
        Err(CodecError::InvalidShape(_))
    ));

    // 6. Reject element count mismatch
    assert!(matches!(
        codec.encode(&[1.0, 2.0], &[1, 2, 2], &mut wire),
        Err(CodecError::ElementCountMismatch {
            expected: 4,
            actual: 2,
            ..
        })
    ));

    // 7. Reject NaN / Inf
    assert!(matches!(
        codec.encode(&[f32::NAN, 1.0], &[1, 1, 2], &mut wire),
        Err(CodecError::NonFinite)
    ));
    assert!(matches!(
        codec.encode(&[f32::INFINITY, 1.0], &[1, 1, 2], &mut wire),
        Err(CodecError::NonFinite)
    ));

    // 8. Reject truncated payload and non-finite scale on decode
    codec
        .encode(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4], &mut wire)
        .unwrap();
    assert!(matches!(
        codec.decode(&wire[..wire.len() - 1], &[1, 1, 4], &mut decoded),
        Err(CodecError::InvalidLength { .. })
    ));
    wire[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(matches!(
        codec.decode(&wire, &[1, 1, 4], &mut decoded),
        Err(CodecError::NonFinite)
    ));
}

#[test]
fn test_int8_wire_size_reduction() {
    let fp16 = Fp16Codec;
    let int8 = Int8PerTokenCodec;
    let shape = [1usize, 512, 4096];
    let data = vec![0.25f32; 512 * 4096];

    let mut fp16_wire = Vec::new();
    let mut int8_wire = Vec::new();
    fp16.encode(&data, &shape, &mut fp16_wire).unwrap();
    int8.encode(&data, &shape, &mut int8_wire).unwrap();

    assert_eq!(fp16_wire.len(), 512 * 4096 * 2);
    assert_eq!(int8_wire.len(), 512 * (4 + 4096));
    let ratio = (int8_wire.len() as f64) / (fp16_wire.len() as f64);
    assert!(ratio < 0.501, "expected ~50% reduction, got ratio={ratio}");
}

#[test]
fn test_fp16_codec_roundtrip_and_errors() {
    let codec = Fp16Codec;
    assert_eq!(codec.precision(), ResolvedWirePrecision::Fp16);
    let data = vec![0.0, -1.5, 3.25, 100_000.0, -100_000.0, 0.0625];
    let mut wire = Vec::new();
    let mut decoded = Vec::new();

    codec.encode(&data, &[1, 2, 3], &mut wire).unwrap();
    assert_eq!(wire.len(), 12);
    codec.decode(&wire, &[1, 2, 3], &mut decoded).unwrap();
    assert!((decoded[1] + 1.5).abs() < 1e-3);
    assert!((decoded[3] - 65504.0).abs() < 1e-2);
    assert!((decoded[4] + 65504.0).abs() < 1e-2);

    assert!(matches!(
        codec.encode(&[f32::NAN, 1.0], &[1, 1, 2], &mut wire),
        Err(CodecError::NonFinite)
    ));
    assert!(matches!(
        codec.decode(&[0u8; 10], &[1, 2, 3], &mut decoded),
        Err(CodecError::InvalidLength {
            expected: 12,
            actual: 10
        })
    ));
}
