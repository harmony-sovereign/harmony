//! Bridge between [`ControlPlaneNetwork`]'s persistent Ed25519 receipt signing key,
//! TLS [`PeerId`], and live [`PeerTlsAcl`] revocation state for `C-SIGN` / `H-03` / `H-02`.

use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, RwLock};

use ed25519_dalek::{SigningKey, VerifyingKey};
use protocol::signing::jws::{
    DetachedJws, Ed25519JwsSigner, JwsSigner, KeyResolver, ResolvedVerifyingKey,
};
use protocol::signing::SigningError;
use protocol::PeerId;

use super::ControlPlaneNetwork;

/// Prefix for Harmony Ed25519 JWS `kid` values (`harmony:ed25519:<peer_id>`).
pub const HARMONY_ED25519_KID_PREFIX: &str = "harmony:ed25519:";

/// Format the canonical `kid` for a Harmony node's TLS `PeerId`.
pub fn format_node_kid(peer_id: &str) -> String {
    format!("{HARMONY_ED25519_KID_PREFIX}{peer_id}")
}

/// Extract the `<peer_id>` from a `"harmony:ed25519:<peer_id>"` `kid`, if present.
pub fn parse_node_kid(kid: &str) -> Option<&str> {
    kid.strip_prefix(HARMONY_ED25519_KID_PREFIX)
        .filter(|rest| !rest.is_empty())
}

/// [`JwsSigner`] backed by a node's persistent `<identity_dir>/receipt-signing.key`.
#[derive(Clone)]
pub struct NodeEd25519Signer {
    kid: String,
    signing_key: SigningKey,
}

impl NodeEd25519Signer {
    /// Construct a signer for `peer_id` using `signing_key`.
    pub fn new(peer_id: &str, signing_key: SigningKey) -> Self {
        Self {
            kid: format_node_kid(peer_id),
            signing_key,
        }
    }
}

impl JwsSigner for NodeEd25519Signer {
    fn kid(&self) -> &str {
        &self.kid
    }

    fn verifying_key(&self) -> VerifyingKey {
        self.signing_key.verifying_key()
    }

    fn sign_jcs(&self, canonical_jcs: &[u8]) -> Result<DetachedJws, SigningError> {
        Ed25519JwsSigner::new(self.kid.clone(), self.signing_key.clone()).sign_jcs(canonical_jcs)
    }
}

/// [`KeyResolver`] backed by known node verifying keys and the live `PeerTlsAcl::revoked_peers` set.
#[derive(Clone)]
pub struct MeshKeyResolver {
    keys: BTreeMap<String, (Option<PeerId>, VerifyingKey)>,
    revoked_peers: Arc<RwLock<HashSet<PeerId>>>,
}

impl MeshKeyResolver {
    /// Create a resolver with the local node's key and a handle to `revoked_peers`.
    pub fn new(
        local_peer_id: PeerId,
        local_verifying_key: VerifyingKey,
        revoked_peers: Arc<RwLock<HashSet<PeerId>>>,
    ) -> Self {
        let mut keys = BTreeMap::new();
        keys.insert(
            format_node_kid(&local_peer_id),
            (Some(local_peer_id), local_verifying_key),
        );
        Self {
            keys,
            revoked_peers,
        }
    }

    /// Register an additional peer's Ed25519 verifying key under its `harmony:ed25519:<peer_id>` `kid`.
    pub fn register_peer_key(&mut self, peer_id: PeerId, verifying_key: VerifyingKey) {
        self.keys
            .insert(format_node_kid(&peer_id), (Some(peer_id), verifying_key));
    }
}

impl KeyResolver for MeshKeyResolver {
    fn resolve(&self, kid: &str) -> Result<ResolvedVerifyingKey, SigningError> {
        let (peer_id, verifying_key) = self
            .keys
            .get(kid)
            .ok_or_else(|| SigningError::UnknownKeyId(kid.to_string()))?;

        let revoked = match peer_id {
            Some(pid) => self
                .revoked_peers
                .read()
                .map_or(true, |set| set.contains(pid)),
            None => false,
        };

        Ok(ResolvedVerifyingKey {
            kid: kid.to_string(),
            verifying_key: *verifying_key,
            peer_id: peer_id.clone(),
            revoked,
            not_after_ms: None,
        })
    }
}

impl ControlPlaneNetwork {
    /// Return this node's canonical JWS `kid` (`"harmony:ed25519:<peer_id>"`).
    pub fn jws_kid(&self) -> String {
        format_node_kid(self.local_peer_id())
    }

    /// Return a [`NodeEd25519Signer`] using this node's persistent `receipt-signing.key`.
    pub fn jws_signer(&self) -> NodeEd25519Signer {
        NodeEd25519Signer::new(self.local_peer_id(), self.receipt_signing_key.clone())
    }

    /// Return a [`MeshKeyResolver`] consulting this node's key and live `PeerTlsAcl::revoked_peers`.
    pub fn key_resolver(&self) -> MeshKeyResolver {
        MeshKeyResolver::new(
            self.local_peer_id().clone(),
            self.receipt_verifying_key,
            self.registry.revoked_peers_handle(),
        )
    }
}

#[cfg(test)]
#[path = "jws_identity_tests.rs"]
mod tests;
