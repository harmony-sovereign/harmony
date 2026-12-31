//! Cryptographic signing primitives (`C-SIGN`) for Harmony Sovereign.
//!
//! Provides RFC 8785 JSON Canonicalization Scheme (JCS), strict RFC 4648 §5
//! base64url encoding/decoding, and RFC 7515 / RFC 8037 detached EdDSA JWS.

pub mod agent_card;
pub mod jcs;
pub mod jws;
pub mod receipt;

use thiserror::Error;

/// Errors returned by JCS canonicalization, base64url, and detached EdDSA JWS operations.
#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum SigningError {
    /// RFC 8785 JCS forbids `NaN` and `Infinity` floating-point values.
    #[error("JCS does not allow non-finite numbers")]
    JcsNonFiniteNumber,

    /// Raw JSON input contains duplicate object keys, which is rejected before verification.
    #[error("duplicate JSON object key: {0}")]
    DuplicateJsonKey(String),

    /// Failed to serialize a value to JSON before canonicalization.
    #[error("JSON serialization error: {0}")]
    JsonSerialize(String),

    /// Input string is not valid unpadded RFC 4648 §5 base64url.
    #[error("invalid base64url encoding: {0}")]
    InvalidBase64Url(String),

    /// JWS protected header is malformed JSON or missing required fields.
    #[error("invalid JWS protected header: {0}")]
    InvalidHeader(String),

    /// JWS `alg` or `typ` is not supported (expected `alg: "EdDSA"`, `typ: "JOSE"`).
    #[error("unsupported JWS algorithm or type: {0}")]
    UnsupportedAlgorithm(String),

    /// Ed25519 signature bytes must be exactly 64 bytes.
    #[error("invalid Ed25519 signature length: {0}")]
    InvalidSignatureLength(usize),

    /// Ed25519 signature verification failed.
    #[error("Ed25519 signature verification failed")]
    SignatureVerificationFailed,

    /// No verifying key was found for the JWS `kid`.
    #[error("unknown JWS key id: {0}")]
    UnknownKeyId(String),

    /// The resolved verifying key has been revoked.
    #[error("key id is revoked: {0}")]
    RevokedKey(String),

    /// The resolved verifying key has expired (`now_ms > not_after_ms`).
    #[error("key id is expired: {0}")]
    ExpiredKey(String),

    /// Inference receipt `schema_version` is unsupported.
    #[error("unsupported receipt schema version: {0}")]
    InvalidSchemaVersion(String),

    /// Inference receipt `rag_chunk_blake3` contains an invalid (non-64-hex) digest.
    #[error("invalid BLAKE3 chunk digest in rag_chunk_blake3: {0}")]
    InvalidRagChunkDigest(String),

    /// Inference receipt `output_sha256` is not a valid 64-character lowercase hex digest.
    #[error("invalid output_sha256 digest: {0}")]
    InvalidOutputSha256(String),

    /// Inference receipt `output_sha256` does not match the provided `output_bytes`.
    #[error("output_sha256 mismatch")]
    OutputHashMismatch,
}

const B64URL_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

/// Encode bytes using unpadded RFC 4648 §5 base64url.
pub fn base64url_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity((input.len() * 4).div_ceil(3));
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;

        out.push(B64URL_ALPHABET[((triple >> 18) & 0x3f) as usize] as char);
        out.push(B64URL_ALPHABET[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64URL_ALPHABET[((triple >> 6) & 0x3f) as usize] as char);
        }
        if chunk.len() > 2 {
            out.push(B64URL_ALPHABET[(triple & 0x3f) as usize] as char);
        }
    }
    out
}

fn decode_b64url_char(byte: u8) -> Result<u8, SigningError> {
    match byte {
        b'A'..=b'Z' => Ok(byte - b'A'),
        b'a'..=b'z' => Ok(byte - b'a' + 26),
        b'0'..=b'9' => Ok(byte - b'0' + 52),
        b'-' => Ok(62),
        b'_' => Ok(63),
        b'=' => Err(SigningError::InvalidBase64Url(
            "padding '=' is not allowed".to_string(),
        )),
        other => Err(SigningError::InvalidBase64Url(format!(
            "unexpected byte 0x{other:02x}"
        ))),
    }
}

/// Decode unpadded RFC 4648 §5 base64url, rejecting padding and non-zero trailing bits.
pub fn base64url_decode(input: &str) -> Result<Vec<u8>, SigningError> {
    let bytes = input.as_bytes();
    let rem = bytes.len() % 4;
    if rem == 1 {
        return Err(SigningError::InvalidBase64Url(
            "invalid base64url length (mod 4 == 1)".to_string(),
        ));
    }

    let mut out = Vec::with_capacity((bytes.len() * 3) / 4);
    let mut i = 0;
    while i + 4 <= bytes.len() {
        let a = decode_b64url_char(bytes[i])? as u32;
        let b = decode_b64url_char(bytes[i + 1])? as u32;
        let c = decode_b64url_char(bytes[i + 2])? as u32;
        let d = decode_b64url_char(bytes[i + 3])? as u32;
        let triple = (a << 18) | (b << 12) | (c << 6) | d;
        out.push(((triple >> 16) & 0xff) as u8);
        out.push(((triple >> 8) & 0xff) as u8);
        out.push((triple & 0xff) as u8);
        i += 4;
    }

    if rem == 2 {
        let a = decode_b64url_char(bytes[i])? as u32;
        let b = decode_b64url_char(bytes[i + 1])? as u32;
        if (b & 0x0f) != 0 {
            return Err(SigningError::InvalidBase64Url(
                "non-zero trailing bits in 2-char quantum".to_string(),
            ));
        }
        out.push(((a << 2) | (b >> 4)) as u8);
    } else if rem == 3 {
        let a = decode_b64url_char(bytes[i])? as u32;
        let b = decode_b64url_char(bytes[i + 1])? as u32;
        let c = decode_b64url_char(bytes[i + 2])? as u32;
        if (c & 0x03) != 0 {
            return Err(SigningError::InvalidBase64Url(
                "non-zero trailing bits in 3-char quantum".to_string(),
            ));
        }
        out.push(((a << 2) | (b >> 4)) as u8);
        out.push((((b & 0x0f) << 4) | (c >> 2)) as u8);
    }

    Ok(out)
}
