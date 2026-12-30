//! Inference Receipt (`H-03`) schema, canonical signing, and offline verification.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use crate::types::{LayerRange, PeerId};

use super::jws::{
    sign_detached_jws, verify_detached_jws_value, DetachedJws, JwsSigner, KeyResolver,
    ResolvedVerifyingKey,
};
use super::SigningError;

/// Canonical schema version for Harmony `InferenceReceipt` v1.
pub const INFERENCE_RECEIPT_SCHEMA_V1: &str = "harmony.receipt.v1";

/// EU AI Act Article 50 provenance metadata attached when `--eu-ai-act-provenance` is enabled.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EuAiActProvenance {
    /// Regulatory article identifier, e.g. `"EU-AI-Act-Art-50"`.
    pub article: String,
    /// Whether the output is AI-generated (`true`).
    pub ai_generated: bool,
    /// Provider identifier, e.g. `"harmony-sovereign"`.
    pub provider: String,
    /// Disclosure format version, e.g. `"1.0"`.
    pub disclosure_version: String,
}

impl EuAiActProvenance {
    /// Default Harmony Sovereign EU AI Act Article 50 provenance block.
    pub fn harmony_default() -> Self {
        Self {
            article: "EU-AI-Act-Art-50".to_string(),
            ai_generated: true,
            provider: "harmony-sovereign".to_string(),
            disclosure_version: "1.0".to_string(),
        }
    }
}

/// Cryptographically verifiable inference provenance receipt (`harmony.receipt.v1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferenceReceipt {
    pub schema_version: String,
    pub model_ref: String,
    pub weight_manifest_hash: String,
    pub peer_ids: Vec<PeerId>,
    pub layer_ranges: Vec<LayerRange>,
    pub quant_mode: String,
    pub speculative: bool,
    pub rag_chunk_blake3: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caller_tenant: Option<String>,
    pub task_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_task_id: Option<String>,
    pub timestamp: u64,
    pub output_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eu_ai_act_art50: Option<EuAiActProvenance>,
}

/// An [`InferenceReceipt`] paired with its detached EdDSA JWS signature.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedInferenceReceipt {
    pub receipt: InferenceReceipt,
    pub jws: DetachedJws,
}

fn encode_lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn is_lower_hex_64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

fn decode_lower_hex_32(s: &str) -> Option<[u8; 32]> {
    let bytes = s.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    let (chunks, _) = bytes.as_chunks::<2>();
    for (i, chunk) in chunks.iter().enumerate() {
        let hi = decode_hex_nibble(chunk[0])?;
        let lo = decode_hex_nibble(chunk[1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

/// Compute lowercase 64-character hex SHA-256 over canonical `output_bytes`.
pub fn compute_output_sha256_hex(output_bytes: &[u8]) -> String {
    let digest: [u8; 32] = Sha256::digest(output_bytes).into();
    encode_lower_hex(&digest)
}

/// Compute lowercase 64-character hex BLAKE3 over a retrieved RAG chunk without retaining raw text.
pub fn hash_rag_chunk_blake3(chunk_bytes: &[u8]) -> String {
    let hash = blake3::hash(chunk_bytes);
    encode_lower_hex(hash.as_bytes())
}

/// Validate [`InferenceReceipt`] invariants (schema version, hex digests, no raw RAG text).
pub fn validate_inference_receipt(receipt: &InferenceReceipt) -> Result<(), SigningError> {
    if receipt.schema_version != INFERENCE_RECEIPT_SCHEMA_V1 {
        return Err(SigningError::InvalidSchemaVersion(
            receipt.schema_version.clone(),
        ));
    }
    if !is_lower_hex_64(&receipt.output_sha256) {
        return Err(SigningError::InvalidOutputSha256(
            receipt.output_sha256.clone(),
        ));
    }
    for digest in &receipt.rag_chunk_blake3 {
        if !is_lower_hex_64(digest) {
            return Err(SigningError::InvalidRagChunkDigest(digest.clone()));
        }
    }
    Ok(())
}

/// Validate and sign an [`InferenceReceipt`] into a [`SignedInferenceReceipt`].
pub fn sign_inference_receipt(
    signer: &dyn JwsSigner,
    receipt: &InferenceReceipt,
) -> Result<SignedInferenceReceipt, SigningError> {
    validate_inference_receipt(receipt)?;
    let jws = sign_detached_jws(signer, receipt)?;
    Ok(SignedInferenceReceipt {
        receipt: receipt.clone(),
        jws,
    })
}

/// Verify a [`SignedInferenceReceipt`] against `output_bytes` and a [`KeyResolver`].
pub fn verify_inference_receipt(
    signed: &SignedInferenceReceipt,
    output_bytes: &[u8],
    resolver: &dyn KeyResolver,
    now_ms: Option<u64>,
) -> Result<ResolvedVerifyingKey, SigningError> {
    validate_inference_receipt(&signed.receipt)?;

    let expected = decode_lower_hex_32(&signed.receipt.output_sha256)
        .ok_or_else(|| SigningError::InvalidOutputSha256(signed.receipt.output_sha256.clone()))?;
    let actual: [u8; 32] = Sha256::digest(output_bytes).into();
    if !bool::from(actual.ct_eq(&expected)) {
        return Err(SigningError::OutputHashMismatch);
    }

    verify_detached_jws_value(&signed.jws, &signed.receipt, resolver, now_ms)
}

#[cfg(test)]
#[path = "receipt_tests.rs"]
mod tests;
