//! Protocol-level error types shared across all Harmony Sovereign planes and wire codecs.

use thiserror::Error;

/// Unified error returned by protocol framing, payload parsing, and trait contracts.
#[derive(Error, Debug)]
pub enum ProtocolError {
    /// Failed to interpret raw bytes or shape metadata in a [`crate::TensorPayload`].
    #[error("Failed to parse tensor payload: {0}")]
    TensorParse(String),

    /// Encountered an unexpected or incompatible [`crate::DataType`] for the operation.
    #[error("Unsupported data type: {0}")]
    UnsupportedDtype(String),

    /// Constructed a [`crate::LayerRange`] where `start >= end`.
    #[error("Invalid layer range: start={start}, end={end}")]
    InvalidLayerRange {
        /// Inclusive start layer index.
        start: u16,
        /// Exclusive end layer index.
        end: u16,
    },

    /// Transport or peer-connection failure surfaced at the protocol boundary.
    #[error("Network error: {0}")]
    Network(String),

    /// Bincode serialization or deserialization failure on a wire message.
    #[error("Serialization error: {0}")]
    Serialization(String),

    /// Advertised peer capability violates swarm invariants (e.g. vocab or layer mismatch).
    #[error("Peer capability mismatch: {0}")]
    PeerCapabilityMismatch(String),

    /// Invalid KV-cache offset, eviction, or snapshot migration state.
    #[error("KV cache state error: {0}")]
    KvCacheError(String),

    /// Requested operation is unsupported by the target backend implementation.
    #[error("Unsupported by this backend: {0}")]
    Unsupported(String),

    /// Execution error raised inside a compute or knowledge backend.
    #[error("Backend error: {0}")]
    Backend(String),

    /// Malformed, truncated, oversized, or version-mismatched length-prefixed wire frame.
    #[error("Wire frame error: {0}")]
    Frame(String),

    /// Activation tensor payload violates rank, element-count, or context bounds.
    #[error("Invalid activation payload: {0}")]
    InvalidActivation(String),
}

/// Convenience result alias using [`ProtocolError`].
pub type Result<T> = std::result::Result<T, ProtocolError>;

/// Maximum length of a sanitized cross-peer error message.
pub const MAX_SANITIZED_PEER_ERROR_LEN: usize = 256;

/// Sanitize an internal or OS error string before sending it over the network in
/// `Message::Error` or HTTP responses.
///
/// Strips Unix/Windows filesystem paths, bearer tokens / key-value secrets,
/// Rust panic/backtrace trailers, and raw `(os error N)` suffixes, and bounds
/// the resulting message to [`MAX_SANITIZED_PEER_ERROR_LEN`] bytes.
pub fn sanitize_peer_error(code_label: &str, raw: &str) -> String {
    let mut cleaned = raw.trim().to_string();

    // Drop any Rust panic/backtrace trailer.
    for marker in [
        "stack backtrace:",
        "note: run with `RUST_BACKTRACE",
        "panicked at ",
    ] {
        if let Some(idx) = cleaned.find(marker) {
            cleaned.truncate(idx);
        }
    }

    // Strip `(os error <N>)` suffixes.
    while let Some(start) = cleaned.find("(os error ") {
        if let Some(rel_end) = cleaned[start..].find(')') {
            cleaned.replace_range(start..=start + rel_end, "");
        } else {
            break;
        }
    }

    // Redact Bearer tokens and secret/token/api_key/password key-value pairs.
    let mut redacted_tokens = Vec::new();
    let mut redact_next_bearer = false;
    for token in cleaned.split_whitespace() {
        if redact_next_bearer {
            redacted_tokens.push("[REDACTED]".to_string());
            redact_next_bearer = false;
            continue;
        }
        let lower = token.to_ascii_lowercase();
        if lower == "bearer" {
            redacted_tokens.push("Bearer".to_string());
            redact_next_bearer = true;
            continue;
        }
        if let Some(eq_idx) = token.find('=') {
            let key = token[..eq_idx].to_ascii_lowercase();
            if matches!(
                key.as_str(),
                "token" | "secret" | "api_key" | "apikey" | "password" | "cluster_secret"
            ) {
                redacted_tokens.push(format!("{}=[REDACTED]", &token[..eq_idx]));
                continue;
            }
        }
        if looks_like_fs_path(token) {
            redacted_tokens.push("[REDACTED_PATH]".to_string());
            continue;
        }
        redacted_tokens.push(token.to_string());
    }

    let mut out = redacted_tokens.join(" ");
    // Collapse any double spaces left by stripped `(os error N)` clauses.
    while out.contains("  ") {
        out = out.replace("  ", " ");
    }
    let out = out.trim();
    if out.is_empty() {
        return format!("{code_label}: internal error");
    }
    if out.len() <= MAX_SANITIZED_PEER_ERROR_LEN {
        return out.to_string();
    }
    let mut end = MAX_SANITIZED_PEER_ERROR_LEN.saturating_sub(3);
    while end > 0 && !out.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &out[..end])
}

fn looks_like_fs_path(token: &str) -> bool {
    let stripped = token.trim_matches(|c: char| matches!(c, '\'' | '"' | ',' | ';' | ':' | ')'));
    if stripped.len() >= 3 {
        let bytes = stripped.as_bytes();
        // Windows drive path e.g. C:\... or C:/...
        if bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && (bytes[2] == b'\\' || bytes[2] == b'/')
        {
            return true;
        }
        // UNC path \\server\share
        if stripped.starts_with(r"\\") {
            return true;
        }
    }
    // Unix absolute path with at least two segments, e.g. /home/user or /var/lib/harmony
    if let Some(rest) = stripped.strip_prefix('/') {
        if rest.contains('/')
            && !stripped.starts_with("//")
            && !stripped.contains("://")
            && rest
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '_' | '-'))
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
#[path = "error_tests.rs"]
mod tests;
