use super::*;

#[tokio::test]
async fn test_mock_vector_store() {
    let mut store = MockVectorStore::new();
    store
        .store_chunk("cid-1".to_string(), vec![0.1, 0.2, 0.3])
        .await
        .unwrap();

    let results = store.top_k(vec![0.1, 0.2, 0.3], 1).await.unwrap();
    assert_eq!(results.len(), 1);
}
