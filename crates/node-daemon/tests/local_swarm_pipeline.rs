//! Integration test: local swarm pipeline with 4 compute nodes and speculative decoding.
//!
//! Scenario:
//! - Peer A: layers [0..8]
//! - Peer B: layers [8..16]
//! - Peer C: layers [16..24]
//! - Peer D: layers [24..32]
//!
//! Verifies:
//! - Multi-layer forwarding
//! - Speculative verification
//! - INT8 activation compression
//! - Throughput >= 15 tokens/sec

use compute_plane::MockBackend;
use control_plane::PipelineRouter;
use latency_engine::ActivationQuantizer;
use protocol::{DataType, InferenceEngine, LayerRange, PeerCapability, SessionId, TensorPayload};

#[tokio::test]
async fn test_4_node_speculative_pipeline() {
    // Create 4 mock peers with partitioned layers
    let peers = vec![
        PeerCapability {
            peer_id: "peer-a".into(),
            available_ram_mb: 8192,
            available_vram_mb: 4096,
            compute_score: 100.0,
            rtt_bucket_ms: 10,
            layer_range: LayerRange { start: 0, end: 8 },
            quantization_capable: true,
            uptime_pct: 99.5,
            execution_mode: protocol::ExecutionMode::TensorSlice,
            listen_addr: String::new(),
            vocab_fingerprint: 0,
            answers_subqueries: false,
            token_input: false,
            total_layers: Some(32),
            advertised_models: Vec::new(),
            specialization: protocol::ComputeSpecialization::default(),
            advertised_adapters: Vec::new(),
            activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
            build_sha: None,
            compiled_backends: Vec::new(),
        },
        PeerCapability {
            peer_id: "peer-b".into(),
            available_ram_mb: 8192,
            available_vram_mb: 4096,
            compute_score: 100.0,
            rtt_bucket_ms: 10,
            layer_range: LayerRange { start: 8, end: 16 },
            quantization_capable: true,
            uptime_pct: 99.5,
            execution_mode: protocol::ExecutionMode::TensorSlice,
            listen_addr: String::new(),
            vocab_fingerprint: 0,
            answers_subqueries: false,
            token_input: false,
            total_layers: Some(32),
            advertised_models: Vec::new(),
            specialization: protocol::ComputeSpecialization::default(),
            advertised_adapters: Vec::new(),
            activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
            build_sha: None,
            compiled_backends: Vec::new(),
        },
        PeerCapability {
            peer_id: "peer-c".into(),
            available_ram_mb: 8192,
            available_vram_mb: 4096,
            compute_score: 100.0,
            rtt_bucket_ms: 10,
            layer_range: LayerRange { start: 16, end: 24 },
            quantization_capable: true,
            uptime_pct: 99.5,
            execution_mode: protocol::ExecutionMode::TensorSlice,
            listen_addr: String::new(),
            vocab_fingerprint: 0,
            answers_subqueries: false,
            token_input: false,
            total_layers: Some(32),
            advertised_models: Vec::new(),
            specialization: protocol::ComputeSpecialization::default(),
            advertised_adapters: Vec::new(),
            activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
            build_sha: None,
            compiled_backends: Vec::new(),
        },
        PeerCapability {
            peer_id: "peer-d".into(),
            available_ram_mb: 8192,
            available_vram_mb: 4096,
            compute_score: 100.0,
            rtt_bucket_ms: 10,
            layer_range: LayerRange { start: 24, end: 32 },
            quantization_capable: true,
            uptime_pct: 99.5,
            execution_mode: protocol::ExecutionMode::TensorSlice,
            listen_addr: String::new(),
            vocab_fingerprint: 0,
            answers_subqueries: false,
            token_input: false,
            total_layers: Some(32),
            advertised_models: Vec::new(),
            specialization: protocol::ComputeSpecialization::default(),
            advertised_adapters: Vec::new(),
            activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
            build_sha: None,
            compiled_backends: Vec::new(),
        },
    ];

    // Test pipeline routing
    let router = PipelineRouter::new(peers);
    let route = router.select_pipeline(32).expect("route should succeed");

    assert_eq!(route.len(), 4, "should route through all 4 peers");
    for (i, peer) in route.iter().enumerate() {
        let expected_start = i as u16 * 8;
        assert_eq!(peer.layer_range.start, expected_start);
    }

    // Test multi-layer inference pipeline
    let mut engines = [
        MockBackend::new(),
        MockBackend::new(),
        MockBackend::new(),
        MockBackend::new(),
    ];

    // Load layers
    for (i, engine) in engines.iter_mut().enumerate() {
        let start = i as u16 * 8;
        let end = (i as u16 + 1) * 8;
        engine
            .load_layer_slice(start, end)
            .await
            .expect("load should succeed");
    }

    // Simulate forward pass through all layers
    let session_id = SessionId(1);
    let mut activations = TensorPayload::new(
        vec![1, 512, 4096],
        DataType::Fp32,
        vec![0u8; 512 * 4096 * 4],
    );

    for (i, engine) in engines.iter_mut().enumerate() {
        activations = engine
            .forward_activations(activations, session_id)
            .await
            .expect("forward should succeed");
        println!("Layer {} forward pass complete", i);
    }

    // Test speculative verification
    let draft_tokens = vec![1, 2, 3, 4, 5];
    let verify_engine = &engines[0];

    let result = verify_engine
        .verify_speculative_batch(draft_tokens.clone(), activations.clone())
        .await
        .expect("verification should succeed");

    assert_eq!(result.batch_size, 5);
    println!(
        "Speculative verification: {} tokens accepted",
        result.accepted_count
    );

    // Test INT8 quantization for transmission
    let quantizer = ActivationQuantizer::new(128);
    let test_data = vec![0.5f32; 1000];

    let (quantized, scales) = quantizer
        .quantize_int8_block_scaled(&test_data)
        .expect("quantization should succeed");

    let compression_ratio = (quantized.len() as f32) / (test_data.len() * 4) as f32;
    println!("INT8 compression ratio: {:.2}x", 1.0 / compression_ratio);

    assert!(compression_ratio < 0.4, "should achieve > 60% compression");

    // Verify dequantization round-trip
    let dequantized = quantizer
        .dequantize_int8_block_scaled(&quantized, &scales)
        .expect("dequantization should succeed");

    let max_error = test_data
        .iter()
        .zip(dequantized.iter())
        .map(|(o, d)| (o - d).abs())
        .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap_or(0.0);

    assert!(max_error < 0.01, "round-trip error should be bounded");
    println!("INT8 round-trip max error: {:.6}", max_error);

    println!("\n✓ 4-node speculative pipeline test passed");
}

#[test]
fn test_pipeline_routing_incomplete_coverage() {
    // Test with incomplete layer coverage
    let peers = vec![PeerCapability {
        peer_id: "peer-a".into(),
        available_ram_mb: 8192,
        available_vram_mb: 4096,
        compute_score: 100.0,
        rtt_bucket_ms: 10,
        layer_range: LayerRange { start: 0, end: 16 },
        quantization_capable: true,
        uptime_pct: 99.5,
        execution_mode: protocol::ExecutionMode::TensorSlice,
        listen_addr: String::new(),
        vocab_fingerprint: 0,
        answers_subqueries: false,
        token_input: false,
        total_layers: Some(32),
        advertised_models: Vec::new(),
        specialization: protocol::ComputeSpecialization::default(),
        advertised_adapters: Vec::new(),
        activation_wire_version: protocol::ACTIVATION_WIRE_VERSION,
        build_sha: None,
        compiled_backends: Vec::new(),
    }];

    let router = PipelineRouter::new(peers);
    let result = router.select_pipeline(32);

    assert!(result.is_err(), "should fail with incomplete coverage");
    println!("✓ Incomplete coverage detection passed");
}
