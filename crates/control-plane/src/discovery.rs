//! Control-plane peer discovery trait (`NetworkDiscovery`), error types, and
//! an offline no-op mock implementation for hermetic tests.

use async_trait::async_trait;
use protocol::PeerCapability;
use thiserror::Error;

#[derive(Error, Debug)]
pub enum DiscoveryError {
    #[error("Bootstrap failed: {0}")]
    BootstrapFailed(String),
    #[error("DHT operation failed: {0}")]
    DhtError(String),
    #[error("Transport error: {0}")]
    Transport(String),
    #[error("Peer rejected request: {0}")]
    Rejected(String),
}

pub type Result<T> = std::result::Result<T, DiscoveryError>;

/// Trait for peer discovery and capability exchange.
#[async_trait]
pub trait NetworkDiscovery: Send + Sync {
    /// Bootstrap the network with initial peers.
    async fn bootstrap(&mut self, bootstrap_addrs: Vec<String>) -> Result<()>;

    /// Publish this peer's capabilities to the DHT.
    async fn publish_capability(&self, capability: PeerCapability) -> Result<()>;

    /// Look up peers by layer range.
    async fn find_peers_by_layer(&self, start: u16, end: u16) -> Result<Vec<PeerCapability>>;

    /// Get current peer health status.
    async fn health_check(&self) -> Result<()>;
}

/// Mock implementation for testing.
pub struct MockNetworkDiscovery;

#[async_trait]
impl NetworkDiscovery for MockNetworkDiscovery {
    async fn bootstrap(&mut self, _bootstrap_addrs: Vec<String>) -> Result<()> {
        Ok(())
    }

    async fn publish_capability(&self, _capability: PeerCapability) -> Result<()> {
        Ok(())
    }

    async fn find_peers_by_layer(&self, _start: u16, _end: u16) -> Result<Vec<PeerCapability>> {
        Ok(vec![])
    }

    async fn health_check(&self) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
#[path = "discovery_tests.rs"]
mod tests;
