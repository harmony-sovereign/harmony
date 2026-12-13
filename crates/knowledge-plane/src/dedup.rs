//! Normalized BLAKE3 content addressing, multi-party tenant/session tag
//! deduplication, and zstd chunk payload compression.

use crate::{KnowledgeError, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Default zstd compression level balancing ~3.5x text reduction and >400 MB/s speed.
pub const DEFAULT_ZSTD_LEVEL: i32 = 3;
/// Hard cap on decompressed chunk size (1 MiB) to prevent decompression bombs.
pub const MAX_DECOMPRESSED_CHUNK_BYTES: usize = 1024 * 1024;

/// Canonicalize UTF-8 document text (strip UTF-8 BOM, CRLF/CR -> LF, trim trailing line spaces & outer whitespace).
pub fn normalize_document_text(raw: &str) -> String {
    let trimmed = raw.trim();
    let no_bom = trimmed.strip_prefix('\u{FEFF}').unwrap_or(trimmed);
    let lf = no_bom.replace("\r\n", "\n").replace('\r', "\n");
    lf.lines()
        .map(|line| line.trim_end_matches([' ', '\t']))
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_string()
}

/// Compute `(document_id_16hex, blake3_64hex, digest_bytes)` over normalized document content.
pub fn compute_normalized_blake3(normalized_text: &str) -> (String, String, [u8; 32]) {
    let hash = blake3::hash(normalized_text.as_bytes());
    let digest = *hash.as_bytes();
    let blake3_hex = hash.to_hex().to_string();
    let document_id = blake3_hex[..16].to_string();
    (document_id, blake3_hex, digest)
}

/// Compress UTF-8 chunk text with zstd.
pub fn compress_chunk_zstd(text: &str) -> Result<(Vec<u8>, u32)> {
    if text.len() > MAX_DECOMPRESSED_CHUNK_BYTES {
        return Err(KnowledgeError::StoreError(format!(
            "chunk exceeds max size ({} > {MAX_DECOMPRESSED_CHUNK_BYTES})",
            text.len()
        )));
    }
    let uncompressed_len = u32::try_from(text.len())
        .map_err(|_| KnowledgeError::StoreError("chunk length exceeds u32".into()))?;
    let compressed = zstd::bulk::compress(text.as_bytes(), DEFAULT_ZSTD_LEVEL)
        .map_err(|e| KnowledgeError::StoreError(format!("zstd compress failed: {e}")))?;
    Ok((compressed, uncompressed_len))
}

/// Decompress zstd-compressed UTF-8 chunk text bounded by `uncompressed_len`.
pub fn decompress_chunk_zstd(compressed: &[u8], uncompressed_len: u32) -> Result<String> {
    let raw = decompress_payload_zstd(compressed, uncompressed_len, MAX_DECOMPRESSED_CHUNK_BYTES)?;
    String::from_utf8(raw)
        .map_err(|e| KnowledgeError::StoreError(format!("decompressed chunk is not UTF-8: {e}")))
}

/// Compress an arbitrary byte payload (up to 16 MiB) with zstd for QUIC document forwarding.
pub fn compress_payload_zstd(bytes: &[u8]) -> Result<(Vec<u8>, u32)> {
    const MAX_WIRE_DOC_BYTES: usize = 16 * 1024 * 1024;
    if bytes.len() > MAX_WIRE_DOC_BYTES {
        return Err(KnowledgeError::StoreError(format!(
            "payload exceeds max size ({} > {MAX_WIRE_DOC_BYTES})",
            bytes.len()
        )));
    }
    let uncompressed_len = u32::try_from(bytes.len())
        .map_err(|_| KnowledgeError::StoreError("payload length exceeds u32".into()))?;
    let compressed = zstd::bulk::compress(bytes, DEFAULT_ZSTD_LEVEL)
        .map_err(|e| KnowledgeError::StoreError(format!("zstd compress failed: {e}")))?;
    Ok((compressed, uncompressed_len))
}

/// Decompress a zstd-compressed byte payload bounded by `uncompressed_len` and `max_bytes`.
pub fn decompress_payload_zstd(
    compressed: &[u8],
    uncompressed_len: u32,
    max_bytes: usize,
) -> Result<Vec<u8>> {
    let expected = uncompressed_len as usize;
    if expected > max_bytes {
        return Err(KnowledgeError::StoreError(format!(
            "decompressed length {expected} exceeds {max_bytes}"
        )));
    }
    if expected == 0 {
        return Ok(Vec::new());
    }
    zstd::bulk::decompress(compressed, expected)
        .map_err(|e| KnowledgeError::StoreError(format!("zstd decompress failed: {e}")))
}

/// Stored metadata for one content-addressed document in [`crate::LocalVectorStore`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredDocumentRecord {
    pub document_id: String,
    pub blake3_hex: String,
    pub blake3_bytes: [u8; 32],
    pub filename: String,
    pub aliases: BTreeSet<String>,
    pub tags: BTreeSet<String>,
    pub chunk_cids: Vec<String>,
    pub compressed_bytes: usize,
    pub raw_bytes: usize,
    pub source_peer: String,
    pub timestamp_ms: u64,
    pub vectors_ready: bool,
}

#[cfg(test)]
#[path = "dedup_tests.rs"]
mod tests;
