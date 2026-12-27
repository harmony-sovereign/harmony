//! Model artifact path containment, symlink validation, and `SHA256SUMS` manifest verification.
//!
//! Prevents path traversal (`../`, directory separators, drive prefixes) in untrusted
//! `model.safetensors.index.json` `weight_map` entries and guards local/cached model,
//! tokenizer, and LoRA files against symlink escapes outside the allowed root.

use crate::candle_backend::{CResult, CandleError};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Supported SHA-256 manifest filenames inside a model or adapter directory.
pub const SHA256SUMS_FILENAMES: &[&str] = &["SHA256SUMS", "SHA256SUMS.txt"];

/// Storage access mode for GGUF weight files.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GgufStorageMode {
    /// Header-validated read-only memory mapping (`memmap2::Mmap`).
    #[default]
    AuditedMmap,
    /// Pure safe Rust `std::fs::File` seek+read without `unsafe` `mmap` (`--no-mmap`).
    PureSafeReader,
}

/// Security policy governing local/cached model, tokenizer, and LoRA file opens.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelLoadSecurity {
    /// Allow symlinks whose canonical target resolves within `containment_root` (or `base_dir`).
    pub allow_symlinks: bool,
    /// Canonical directory root that any resolved model artifact (and permitted symlink) must stay inside.
    pub containment_root: Option<PathBuf>,
    /// Require a `SHA256SUMS` / `SHA256SUMS.txt` manifest and matching SHA-256 entry for every loaded file.
    pub require_checksums: bool,
    /// GGUF file backing mode (`AuditedMmap` vs `PureSafeReader`).
    pub gguf_storage_mode: GgufStorageMode,
}

impl ModelLoadSecurity {
    /// Set whether contained symlinks are permitted (`--allow-model-symlinks`).
    pub fn with_allow_symlinks(mut self, allow: bool) -> Self {
        self.allow_symlinks = allow;
        self
    }

    /// Set the canonical root directory that permitted symlinks must resolve inside.
    pub fn with_containment_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.containment_root = Some(root.into());
        self
    }

    /// Require `SHA256SUMS` checksum verification for all loaded artifacts (`--require-model-checksums`).
    pub fn with_require_checksums(mut self, require: bool) -> Self {
        self.require_checksums = require;
        self
    }

    /// Configure the GGUF storage access mode (`AuditedMmap` or `PureSafeReader`).
    pub fn with_gguf_storage_mode(mut self, mode: GgufStorageMode) -> Self {
        self.gguf_storage_mode = mode;
        self
    }
}

/// Ed25519 signature verifier for `SHA256SUMS` manifests (`SHA256SUMS.sig`).
#[derive(Debug, Clone)]
pub struct ManifestSignatureVerifier {
    verifying_key: ed25519_dalek::VerifyingKey,
}

impl ManifestSignatureVerifier {
    /// Construct a verifier from a trusted Ed25519 public verifying key.
    pub fn new(verifying_key: ed25519_dalek::VerifyingKey) -> Self {
        Self { verifying_key }
    }

    /// Construct a verifier from a raw 32-byte Ed25519 public key.
    pub fn from_bytes(bytes: &[u8; 32]) -> CResult<Self> {
        let verifying_key = ed25519_dalek::VerifyingKey::from_bytes(bytes).map_err(|e| {
            CandleError::Weights(format!("invalid Ed25519 manifest public key: {e}"))
        })?;
        Ok(Self { verifying_key })
    }

    /// Verify raw `manifest_bytes` against a 64-byte Ed25519 signature.
    pub fn verify_bytes(&self, manifest_bytes: &[u8], signature_bytes: &[u8]) -> CResult<()> {
        use ed25519_dalek::Verifier;
        let sig = ed25519_dalek::Signature::from_slice(signature_bytes).map_err(|e| {
            CandleError::Weights(format!("invalid Ed25519 manifest signature: {e}"))
        })?;
        self.verifying_key
            .verify(manifest_bytes, &sig)
            .map_err(|e| {
                CandleError::Weights(format!(
                    "SHA256SUMS Ed25519 signature verification failed: {e}"
                ))
            })
    }

    /// Verify a `SHA256SUMS` file on disk against its detached `SHA256SUMS.sig` signature file.
    pub fn verify_manifest_file(&self, manifest_path: &Path, sig_path: &Path) -> CResult<()> {
        let manifest_bytes = std::fs::read(manifest_path).map_err(|e| {
            CandleError::Weights(format!("reading manifest {}: {e}", manifest_path.display()))
        })?;
        let sig_bytes = std::fs::read(sig_path).map_err(|e| {
            CandleError::Weights(format!(
                "reading manifest signature {}: {e}",
                sig_path.display()
            ))
        })?;
        self.verify_bytes(&manifest_bytes, &sig_bytes)
    }
}

/// Validate a single-segment relative filename (`config.json`, `model.safetensors`, etc.),
/// rejecting path separators, `..`, drive prefixes (`:`), and NUL bytes.
pub fn validate_relative_filename(relative_name: &str) -> CResult<()> {
    if relative_name.is_empty()
        || relative_name == "."
        || relative_name == ".."
        || relative_name.contains("..")
        || relative_name.contains(['/', '\\', ':', '\0'])
    {
        return Err(CandleError::Weights(format!(
            "unsafe model artifact filename '{relative_name}'"
        )));
    }
    Ok(())
}

/// Return `true` when `relative_name` is a safe single-segment `.safetensors` filename.
pub fn is_valid_safetensors_filename(relative_name: &str) -> bool {
    validate_relative_filename(relative_name).is_ok()
        && relative_name.ends_with(".safetensors")
        && relative_name != ".safetensors"
        && !relative_name.starts_with('.')
}

/// Return `true` when `relative_name` is a safe single-segment `.gguf` filename.
pub fn is_valid_gguf_filename(relative_name: &str) -> bool {
    validate_relative_filename(relative_name).is_ok()
        && relative_name.ends_with(".gguf")
        && relative_name != ".gguf"
        && !relative_name.starts_with('.')
}

/// Validate `base_dir.join(relative_name)` under `security` (filename safety, symlink policy,
/// and canonical containment inside `security.containment_root` / `base_dir`).
pub fn validate_contained_file_with_security(
    base_dir: &Path,
    relative_name: &str,
    security: &ModelLoadSecurity,
) -> CResult<PathBuf> {
    validate_relative_filename(relative_name)?;

    let candidate = base_dir.join(relative_name);
    let sym_meta = std::fs::symlink_metadata(&candidate).map_err(|e| {
        CandleError::Weights(format!(
            "inspecting model artifact {}: {e}",
            candidate.display()
        ))
    })?;

    let canon_base = std::fs::canonicalize(base_dir).map_err(|e| {
        CandleError::Weights(format!(
            "canonicalizing model directory {}: {e}",
            base_dir.display()
        ))
    })?;
    let canon_root = match security.containment_root.as_deref() {
        Some(root) => std::fs::canonicalize(root).map_err(|e| {
            CandleError::Weights(format!(
                "canonicalizing containment root {}: {e}",
                root.display()
            ))
        })?,
        None => canon_base.clone(),
    };

    if sym_meta.file_type().is_symlink() {
        if !security.allow_symlinks {
            return Err(CandleError::Weights(format!(
                "refusing symlinked model artifact {} (pass --allow-model-symlinks to permit contained symlinks)",
                candidate.display()
            )));
        }
        let target_meta = std::fs::metadata(&candidate).map_err(|e| {
            CandleError::Weights(format!(
                "resolving symlinked model artifact {}: {e}",
                candidate.display()
            ))
        })?;
        if !target_meta.is_file() {
            return Err(CandleError::Weights(format!(
                "symlinked model artifact {} does not point to a regular file",
                candidate.display()
            )));
        }
        let canon_target = std::fs::canonicalize(&candidate).map_err(|e| {
            CandleError::Weights(format!(
                "canonicalizing symlinked model artifact {}: {e}",
                candidate.display()
            ))
        })?;
        if !canon_target.starts_with(&canon_root) {
            return Err(CandleError::Weights(format!(
                "refusing symlink {} resolving outside allowed root {}",
                candidate.display(),
                canon_root.display()
            )));
        }
        return Ok(canon_target);
    }

    if !sym_meta.file_type().is_file() {
        return Err(CandleError::Weights(format!(
            "model artifact {} must be a regular file",
            candidate.display()
        )));
    }

    let canon_candidate = std::fs::canonicalize(&candidate).map_err(|e| {
        CandleError::Weights(format!(
            "canonicalizing model artifact {}: {e}",
            candidate.display()
        ))
    })?;
    if !canon_candidate.starts_with(&canon_base) || !canon_candidate.starts_with(&canon_root) {
        return Err(CandleError::Weights(format!(
            "model artifact {} escapes allowed directory {}",
            candidate.display(),
            canon_root.display()
        )));
    }
    Ok(canon_candidate)
}
/// Validate that `base_dir.join(relative_name)` is a regular non-symlink file inside `base_dir`.
pub fn validate_contained_regular_file(base_dir: &Path, relative_name: &str) -> CResult<PathBuf> {
    validate_contained_file_with_security(base_dir, relative_name, &ModelLoadSecurity::default())
}

/// Validate a standalone file path (`model.safetensors`, `model.gguf`, `tokenizer.json`, `config.json`)
/// against symlinks and optional canonical `containment_root`.
pub fn validate_single_model_file(path: &Path, security: &ModelLoadSecurity) -> CResult<PathBuf> {
    let sym_meta = std::fs::symlink_metadata(path).map_err(|e| {
        CandleError::Weights(format!("inspecting model file {}: {e}", path.display()))
    })?;

    if sym_meta.file_type().is_symlink() {
        if !security.allow_symlinks {
            return Err(CandleError::Weights(format!(
                "refusing symlinked model file {} (pass --allow-model-symlinks to permit contained symlinks)",
                path.display()
            )));
        }
        let target_meta = std::fs::metadata(path).map_err(|e| {
            CandleError::Weights(format!(
                "resolving symlinked model file {}: {e}",
                path.display()
            ))
        })?;
        if !target_meta.is_file() {
            return Err(CandleError::Weights(format!(
                "symlinked model file {} does not point to a regular file",
                path.display()
            )));
        }
        let root_ref = security
            .containment_root
            .as_deref()
            .or_else(|| path.parent())
            .ok_or_else(|| {
                CandleError::Weights(format!(
                    "cannot determine containment root for symlink {}",
                    path.display()
                ))
            })?;
        let canon_root = std::fs::canonicalize(root_ref).map_err(|e| {
            CandleError::Weights(format!(
                "canonicalizing containment root {}: {e}",
                root_ref.display()
            ))
        })?;
        let canon_target = std::fs::canonicalize(path).map_err(|e| {
            CandleError::Weights(format!(
                "canonicalizing symlinked model file {}: {e}",
                path.display()
            ))
        })?;
        if !canon_target.starts_with(&canon_root) {
            return Err(CandleError::Weights(format!(
                "refusing symlink {} resolving outside allowed root {}",
                path.display(),
                canon_root.display()
            )));
        }
        return Ok(canon_target);
    }

    if !sym_meta.file_type().is_file() {
        return Err(CandleError::Weights(format!(
            "model path {} must be a regular file",
            path.display()
        )));
    }

    let canon_target = std::fs::canonicalize(path).map_err(|e| {
        CandleError::Weights(format!("canonicalizing model file {}: {e}", path.display()))
    })?;
    if let Some(root) = security.containment_root.as_deref() {
        let canon_root = std::fs::canonicalize(root).map_err(|e| {
            CandleError::Weights(format!(
                "canonicalizing containment root {}: {e}",
                root.display()
            ))
        })?;
        if !canon_target.starts_with(&canon_root) {
            return Err(CandleError::Weights(format!(
                "model file {} escapes allowed root {}",
                path.display(),
                canon_root.display()
            )));
        }
    }
    Ok(canon_target)
}

/// Return `true` when `s` is a valid 64-character hexadecimal SHA-256 digest.
pub fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Compute lowercase hexadecimal SHA-256 digest of an in-memory buffer.
pub fn sha256_bytes_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    encode_hex_lower(&digest)
}

/// Stream `path` in 64 KiB chunks and compute its lowercase hexadecimal SHA-256 digest.
pub fn sha256_file_hex(path: &Path) -> CResult<String> {
    let mut file = File::open(path).map_err(|e| {
        CandleError::Weights(format!(
            "opening {} for SHA-256 verification: {e}",
            path.display()
        ))
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|e| {
            CandleError::Weights(format!(
                "reading {} for SHA-256 verification: {e}",
                path.display()
            ))
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(encode_hex_lower(&hasher.finalize()))
}

/// Parse a `SHA256SUMS` manifest (`<64-hex>  <filename>` or `<64-hex> *<filename>`),
/// validating every filename as a single-segment relative filename.
pub fn parse_sha256sums_manifest(text: &str) -> CResult<HashMap<String, String>> {
    let mut out = HashMap::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((digest_raw, rest)) = line.split_once(char::is_whitespace) else {
            return Err(CandleError::Weights(format!(
                "invalid SHA256SUMS entry at line {}",
                idx + 1
            )));
        };
        let digest = digest_raw.trim();
        if !is_sha256_hex(digest) {
            return Err(CandleError::Weights(format!(
                "invalid SHA-256 digest '{digest}' at line {}",
                idx + 1
            )));
        }
        let filename_raw = rest.trim_start();
        let filename_no_star = filename_raw.strip_prefix('*').unwrap_or(filename_raw);
        let filename = filename_no_star
            .strip_prefix("./")
            .unwrap_or(filename_no_star);
        validate_relative_filename(filename)?;
        let normalized = digest.to_ascii_lowercase();
        if let Some(prev) = out.insert(filename.to_string(), normalized.clone()) {
            if prev != normalized {
                return Err(CandleError::Weights(format!(
                    "conflicting SHA256SUMS entries for '{filename}'"
                )));
            }
        }
    }
    Ok(out)
}

/// Load and parse `SHA256SUMS` or `SHA256SUMS.txt` from `dir`, validating containment.
pub fn load_sha256sums_from_dir(
    dir: &Path,
    security: &ModelLoadSecurity,
) -> CResult<Option<HashMap<String, String>>> {
    for candidate_name in SHA256SUMS_FILENAMES {
        let candidate = dir.join(candidate_name);
        match std::fs::symlink_metadata(&candidate) {
            Ok(_) => {
                let verified_path =
                    validate_contained_file_with_security(dir, candidate_name, security)?;
                let text = std::fs::read_to_string(&verified_path).map_err(|e| {
                    CandleError::Weights(format!("reading {}: {e}", verified_path.display()))
                })?;
                return Ok(Some(parse_sha256sums_manifest(&text)?));
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(err) => {
                return Err(CandleError::Weights(format!(
                    "inspecting {}: {err}",
                    candidate.display()
                )));
            }
        }
    }
    Ok(None)
}

/// Verify `file_path` (`relative_name`) against an optional parsed `SHA256SUMS` manifest.
pub fn verify_file_checksum_against_manifest(
    relative_name: &str,
    file_path: &Path,
    manifest: Option<&HashMap<String, String>>,
    require_checksums: bool,
    is_weight_or_index: bool,
) -> CResult<()> {
    match manifest.and_then(|m| m.get(relative_name)) {
        Some(expected_hex) => {
            let actual = sha256_file_hex(file_path)?;
            if actual != *expected_hex {
                return Err(CandleError::Weights(format!(
                    "SHA-256 mismatch for {}: expected {expected_hex}, got {actual}",
                    file_path.display()
                )));
            }
            Ok(())
        }
        None => {
            if require_checksums {
                Err(CandleError::Weights(format!(
                    "missing SHA-256 checksum entry for '{relative_name}' (--require-model-checksums is active)"
                )))
            } else if manifest.is_some() && is_weight_or_index {
                Err(CandleError::Weights(format!(
                    "missing SHA-256 checksum entry for '{relative_name}' in SHA256SUMS manifest"
                )))
            } else {
                Ok(())
            }
        }
    }
}

#[cfg(test)]
#[path = "path_safety_tests.rs"]
mod tests;
