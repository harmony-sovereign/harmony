use super::*;

#[tokio::test]
async fn test_mock_discovery_bootstrap() {
    let mut discovery = MockNetworkDiscovery;
    assert!(discovery.bootstrap(vec![]).await.is_ok());
}
