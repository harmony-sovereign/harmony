//! Local vector store trait abstraction and in-memory mock implementation.

use crate::Result;
use async_trait::async_trait;

/// Trait for local vector storage (using LanceDB or similar).
#[async_trait]
pub trait VectorStore: Send + Sync {
    /// Store a chunk with its embedding.
    async fn store_chunk(&mut self, cid: String, embedding: Vec<f32>) -> Result<()>;

    /// Retrieve top-k chunks by similarity to query embedding.
    async fn top_k(&self, query_embedding: Vec<f32>, k: u32) -> Result<Vec<String>>;
}

/// Mock vector store for testing.
#[derive(Default)]
pub struct MockVectorStore {
    chunks: std::collections::HashMap<String, Vec<f32>>,
}

impl MockVectorStore {
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl VectorStore for MockVectorStore {
    async fn store_chunk(&mut self, cid: String, embedding: Vec<f32>) -> Result<()> {
        self.chunks.insert(cid, embedding);
        Ok(())
    }

    async fn top_k(&self, _query_embedding: Vec<f32>, k: u32) -> Result<Vec<String>> {
        Ok(self.chunks.keys().take(k as usize).cloned().collect())
    }
}

#[cfg(test)]
#[path = "store_tests.rs"]
mod tests;
