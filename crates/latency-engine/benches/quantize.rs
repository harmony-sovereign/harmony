//! Criterion micro-benchmarks for block-scaled INT8 activation quantization
//! and dequantization throughput.

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use latency_engine::ActivationQuantizer;

fn bench_int8_quantize(c: &mut Criterion) {
    c.bench_function("quantize_1m_floats_block128", |b| {
        b.iter(|| {
            let tensor = black_box(vec![0.5f32; 1_000_000]);
            let quantizer = ActivationQuantizer::new(128);
            quantizer.quantize_int8_block_scaled(&tensor)
        });
    });
}

fn bench_int8_dequantize(c: &mut Criterion) {
    let quantizer = ActivationQuantizer::new(128);
    let original = vec![0.5f32; 100_000];
    let (quantized, scales) = quantizer.quantize_int8_block_scaled(&original).unwrap();

    c.bench_function("dequantize_100k_int8", |b| {
        b.iter(|| {
            let _ =
                quantizer.dequantize_int8_block_scaled(black_box(&quantized), black_box(&scales));
        });
    });
}

criterion_group!(benches, bench_int8_quantize, bench_int8_dequantize);
criterion_main!(benches);
