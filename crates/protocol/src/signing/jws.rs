//! RFC 7515 Detached EdDSA JWS (RFC 8037) signing and verification.

use std::collections::BTreeMap;

pub use ed25519_dalek::VerifyingKey;
use ed25519_dalek::{Signature, Signer, SigningKey};
use serde::{Deserialize, Serialize};

use crate::types::PeerId;

use super::{base64url_decode, base64url_encode, jcs, SigningError};

/// JWS Protected Header for Harmony detached EdDSA signatures.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JwsProtectedHeader {
    /// Must equal `"EdDSA"` (RFC 8037).
    pub alg: String,
    /// Key identifier, e.g. `"harmony:ed25519:<peer_id_or_vk16>"`.
    pub kid: String,
    /// Optional media type; emits `Some("JOSE")` on sign and accepts `None` or `Some("JOSE")` on verify.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub typ: Option<String>,
}

/// RFC 7515 detached JWS container (`protected` + `signature`, optional `header`, no `payload`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetachedJws {
    /// `BASE64URL_NOPAD(JCS(JwsProtectedHeader))`
    pub protected: String,
    /// `BASE64URL_NOPAD(Ed25519(ASCII(protected || "." || BASE64URL_NOPAD(JCS(payload)))))`
    pub signature: String,
    /// Optional unprotected header for A2A `AgentCardSignature` parity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header: Option<serde_json::Value>,
}

/// Abstraction for signing canonicalized JCS payloads with an Ed25519 key.
pub trait JwsSigner: Send + Sync {
    /// Key identifier placed in `JwsProtectedHeader.kid`.
    fn kid(&self) -> &str;
    /// Public Ed25519 verifying key corresponding to this signer.
    fn verifying_key(&self) -> VerifyingKey;
    /// Sign already-canonicalized JCS payload bytes into a [`DetachedJws`].
    fn sign_jcs(&self, canonical_jcs: &[u8]) -> Result<DetachedJws, SigningError>;
}

/// Resolved Ed25519 verifying key with optional peer binding, revocation, and expiry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedVerifyingKey {
    /// Key identifier.
    pub kid: String,
    /// Ed25519 verifying key.
    pub verifying_key: VerifyingKey,
    /// Optional Harmony TLS `PeerId` bound to this key.
    pub peer_id: Option<PeerId>,
    /// Whether this key has been revoked.
    pub revoked: bool,
    /// Optional expiration timestamp in Unix epoch milliseconds.
    pub not_after_ms: Option<u64>,
}

/// Abstraction for resolving a JWS `kid` into a [`ResolvedVerifyingKey`].
pub trait KeyResolver: Send + Sync {
    /// Resolve `kid` to its verifying key and revocation/expiry metadata.
    fn resolve(&self, kid: &str) -> Result<ResolvedVerifyingKey, SigningError>;
}

/// In-memory [`JwsSigner`] backed by an `ed25519_dalek::SigningKey`.
#[derive(Clone)]
pub struct Ed25519JwsSigner {
    kid: String,
    signing_key: SigningKey,
}

impl Ed25519JwsSigner {
    /// Construct a new signer with the given `kid` and Ed25519 signing key.
    pub fn new(kid: impl Into<String>, signing_key: SigningKey) -> Self {
        Self {
            kid: kid.into(),
            signing_key,
        }
    }
}

impl JwsSigner for Ed25519JwsSigner {
    fn kid(&self) -> &str {
        &self.kid
    }

    fn verifying_key(&self) -> VerifyingKey {
        self.signing_key.verifying_key()
    }

    fn sign_jcs(&self, canonical_jcs: &[u8]) -> Result<DetachedJws, SigningError> {
        let header = JwsProtectedHeader {
            alg: "EdDSA".to_string(),
            kid: self.kid.clone(),
            typ: Some("JOSE".to_string()),
        };
        let header_jcs = jcs::to_jcs_bytes(&header)?;
        let protected = base64url_encode(&header_jcs);
        let payload_b64 = base64url_encode(canonical_jcs);
        let signing_input = format!("{protected}.{payload_b64}");
        let sig = self.signing_key.sign(signing_input.as_bytes());
        Ok(DetachedJws {
            protected,
            signature: base64url_encode(&sig.to_bytes()),
            header: None,
        })
    }
}

/// In-memory [`KeyResolver`] backed by a `BTreeMap<String, ResolvedVerifyingKey>`.
#[derive(Debug, Clone, Default)]
pub struct StaticKeyResolver {
    keys: BTreeMap<String, ResolvedVerifyingKey>,
}

impl StaticKeyResolver {
    /// Create an empty `StaticKeyResolver`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or replace a resolved key entry.
    pub fn insert(&mut self, entry: ResolvedVerifyingKey) {
        self.keys.insert(entry.kid.clone(), entry);
    }
}

impl KeyResolver for StaticKeyResolver {
    fn resolve(&self, kid: &str) -> Result<ResolvedVerifyingKey, SigningError> {
        self.keys
            .get(kid)
            .cloned()
            .ok_or_else(|| SigningError::UnknownKeyId(kid.to_string()))
    }
}

/// Serialize `payload` to RFC 8785 JCS and sign it with `signer`.
pub fn sign_detached_jws<T: Serialize>(
    signer: &dyn JwsSigner,
    payload: &T,
) -> Result<DetachedJws, SigningError> {
    let canonical = jcs::to_jcs_bytes(payload)?;
    signer.sign_jcs(&canonical)
}

/// Verify a [`DetachedJws`] over canonical JCS `canonical_jcs` bytes.
pub fn verify_detached_jws(
    jws: &DetachedJws,
    canonical_jcs: &[u8],
    resolver: &dyn KeyResolver,
    now_ms: Option<u64>,
) -> Result<ResolvedVerifyingKey, SigningError> {
    let header_bytes = base64url_decode(&jws.protected)?;
    let header_val = jcs::parse_json_no_duplicates(&header_bytes)?;
    let header: JwsProtectedHeader = serde_json::from_value(header_val)
        .map_err(|e| SigningError::InvalidHeader(e.to_string()))?;

    if header.alg != "EdDSA" {
        return Err(SigningError::UnsupportedAlgorithm(header.alg));
    }
    if let Some(ref typ) = header.typ {
        if typ != "JOSE" {
            return Err(SigningError::UnsupportedAlgorithm(format!("typ={typ}")));
        }
    }
    if header.kid.is_empty() {
        return Err(SigningError::InvalidHeader("empty kid".to_string()));
    }

    let resolved = resolver.resolve(&header.kid)?;
    if resolved.revoked {
        return Err(SigningError::RevokedKey(header.kid));
    }
    if let (Some(now), Some(not_after)) = (now_ms, resolved.not_after_ms) {
        if now > not_after {
            return Err(SigningError::ExpiredKey(header.kid));
        }
    }

    let sig_bytes = base64url_decode(&jws.signature)?;
    let sig_arr: [u8; 64] = sig_bytes
        .as_slice()
        .try_into()
        .map_err(|_| SigningError::InvalidSignatureLength(sig_bytes.len()))?;
    let sig = Signature::from_bytes(&sig_arr);

    let payload_b64 = base64url_encode(canonical_jcs);
    let signing_input = format!("{}.{}", jws.protected, payload_b64);
    resolved
        .verifying_key
        .verify_strict(signing_input.as_bytes(), &sig)
        .map_err(|_| SigningError::SignatureVerificationFailed)?;

    Ok(resolved)
}

/// Canonicalize `payload` per RFC 8785 JCS and verify `jws`.
pub fn verify_detached_jws_value<T: Serialize>(
    jws: &DetachedJws,
    payload: &T,
    resolver: &dyn KeyResolver,
    now_ms: Option<u64>,
) -> Result<ResolvedVerifyingKey, SigningError> {
    let canonical = jcs::to_jcs_bytes(payload)?;
    verify_detached_jws(jws, &canonical, resolver, now_ms)
}

/// Parse raw JSON `raw_json` (rejecting duplicate keys), canonicalize per RFC 8785 JCS, and verify `jws`.
pub fn verify_detached_jws_raw_json(
    jws: &DetachedJws,
    raw_json: &[u8],
    resolver: &dyn KeyResolver,
    now_ms: Option<u64>,
) -> Result<ResolvedVerifyingKey, SigningError> {
    let canonical = jcs::canonicalize_jcs_raw(raw_json)?;
    verify_detached_jws(jws, &canonical, resolver, now_ms)
}

#[cfg(test)]
#[path = "jws_tests.rs"]
mod tests;
