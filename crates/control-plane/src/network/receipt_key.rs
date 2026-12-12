//! CSPRNG `WorkReceipt` Ed25519 signing-key loading and restricted-permission
//! atomic persistence (`<identity_dir>/receipt-signing.key`).
//!
//! Ephemeral in-memory nodes (without `identity_dir`) generate a fresh 32-byte
//! OS CSPRNG seed per startup. Persistent nodes store the 32-byte seed atomically
//! with `0o600` permissions on Unix and a protected owner/SYSTEM/Administrators
//! DACL on Windows, wrapping intermediate seed buffers in [`Zeroizing`].

use crate::discovery::{DiscoveryError, Result as DiscoveryResult};
use crate::secret_fs::write_secret_file_atomic;
use ed25519_dalek::SigningKey;
use std::io;
use std::path::Path;
use zeroize::Zeroizing;

/// Filename under `identity_dir` storing the 32-byte Ed25519 seed for `WorkReceipt`s.
pub(super) const RECEIPT_SIGNING_KEY_FILE: &str = "receipt-signing.key";
const RECEIPT_KEY_LEN: usize = 32;

/// Load the persistent `WorkReceipt` Ed25519 signing key from `<identity_dir>/receipt-signing.key`,
/// or generate and atomically persist a new 32-byte CSPRNG key when missing.
/// When `identity_dir` is `None`, generates an ephemeral CSPRNG key in memory.
pub(super) fn load_or_create_receipt_signing_key(
    identity_dir: Option<&Path>,
) -> DiscoveryResult<SigningKey> {
    let Some(dir) = identity_dir else {
        let seed = generate_csprng_seed()?;
        return Ok(SigningKey::from_bytes(&seed));
    };

    let key_path = dir.join(RECEIPT_SIGNING_KEY_FILE);
    match std::fs::symlink_metadata(&key_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                return Err(DiscoveryError::Transport(format!(
                    "receipt signing key path {} must be a regular file",
                    key_path.display()
                )));
            }
            let bytes = Zeroizing::new(std::fs::read(&key_path).map_err(|e| {
                DiscoveryError::Transport(format!(
                    "reading receipt signing key {}: {e}",
                    key_path.display()
                ))
            })?);
            if bytes.len() != RECEIPT_KEY_LEN {
                return Err(DiscoveryError::Transport(format!(
                    "invalid receipt signing key length in {}: expected {RECEIPT_KEY_LEN} bytes, got {}",
                    key_path.display(),
                    bytes.len()
                )));
            }
            let mut seed = Zeroizing::new([0u8; RECEIPT_KEY_LEN]);
            seed.copy_from_slice(&bytes);
            Ok(SigningKey::from_bytes(&seed))
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            let seed = generate_csprng_seed()?;
            write_secret_file_atomic(&key_path, &*seed).map_err(|e| {
                DiscoveryError::Transport(format!(
                    "writing receipt signing key {}: {e}",
                    key_path.display()
                ))
            })?;
            Ok(SigningKey::from_bytes(&seed))
        }
        Err(err) => Err(DiscoveryError::Transport(format!(
            "inspecting receipt signing key {}: {err}",
            key_path.display()
        ))),
    }
}

fn generate_csprng_seed() -> DiscoveryResult<Zeroizing<[u8; RECEIPT_KEY_LEN]>> {
    let mut seed = Zeroizing::new([0u8; RECEIPT_KEY_LEN]);
    getrandom::getrandom(&mut *seed).map_err(|e| {
        DiscoveryError::Transport(format!(
            "generating WorkReceipt signing key via CSPRNG: {e}"
        ))
    })?;
    Ok(seed)
}

#[cfg(test)]
#[path = "receipt_key_tests.rs"]
mod tests;
