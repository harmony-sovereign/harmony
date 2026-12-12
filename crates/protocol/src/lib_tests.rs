use super::*;
use async_trait::async_trait;

#[test]
fn test_layer_range_validation() {
    let range = LayerRange { start: 0, end: 8 };
    assert!(range.is_valid());

    let invalid = LayerRange { start: 8, end: 8 };
    assert!(!invalid.is_valid());
}

#[test]
fn test_data_type_size_in_bytes() {
    assert_eq!(DataType::Fp32.size_in_bytes(1024), 4096);
    assert_eq!(DataType::Fp16.size_in_bytes(1024), 2048);
    assert_eq!(DataType::Int8 { block_size: 128 }.size_in_bytes(1024), 1024);
}

/// Mock inference engine for deterministic testing.
pub struct MockInferenceEngine;

#[async_trait]
impl InferenceEngine for MockInferenceEngine {
    async fn load_layer_slice(&mut self, _start: u16, _end: u16) -> Result<()> {
        Ok(())
    }

    async fn forward_activations(
        &mut self,
        activations: TensorPayload,
        _session_id: SessionId,
    ) -> Result<TensorPayload> {
        // Mock: return same shape, zeroed data
        Ok(TensorPayload::new(
            activations.shape.clone(),
            DataType::Fp32,
            vec![0u8; activations.data.len()],
        ))
    }

    async fn verify_speculative_batch(
        &self,
        draft_tokens: Vec<u32>,
        _activations: TensorPayload,
    ) -> Result<VerificationResult> {
        // Mock: accept all tokens
        Ok(VerificationResult {
            accepted_count: draft_tokens.len() as u32,
            batch_size: draft_tokens.len() as u32,
            correction_token: None,
            output_activations: None,
        })
    }

    async fn evict_kv_cache(&mut self, _session_id: SessionId, _before_offset: u32) -> Result<()> {
        Ok(())
    }
}

/// Mock vector store for testing.
pub struct MockVectorStore;

#[async_trait]
impl VectorStore for MockVectorStore {
    async fn store_chunk(&mut self, _cid: String, _embedding: Vec<f32>) -> Result<()> {
        Ok(())
    }

    async fn top_k(&self, _query_embedding: Vec<f32>, k: u32) -> Result<Vec<String>> {
        Ok((0..k).map(|i| format!("mock_cid_{}", i)).collect())
    }
}
