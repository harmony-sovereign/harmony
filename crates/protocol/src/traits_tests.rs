use super::*;

#[test]
fn test_trait_object_creation() {
    // Verify trait objects can be created (compile-time check)
    let _engine: Box<dyn InferenceEngine> = Box::new(crate::tests::MockInferenceEngine);
    let _store: Box<dyn VectorStore> = Box::new(crate::tests::MockVectorStore);
}
