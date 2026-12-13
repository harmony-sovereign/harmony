//! Hardened local filesystem traversal and bounded reading for `--knowledge-dir`
//! indexing, enforcing canonical root containment, symlink exclusion, secret
//! filename filtering, and per-file byte caps.

use crate::chunker::is_knowledge_file;
use crate::{KnowledgeError, Result};
use std::collections::BTreeSet;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Hard ceiling on any single file indexed from `--knowledge-dir` (64 MiB).
pub const MAX_INDEXABLE_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Default maximum directory recursion depth when walking `--knowledge-dir`.
pub const DEFAULT_MAX_WALK_DEPTH: usize = 8;

/// Default maximum number of indexable files collected from `--knowledge-dir`.
pub const DEFAULT_MAX_INDEXABLE_FILES: usize = 10_000;

/// Return `true` if `name` is a dotfile/dotdir or matches a sensitive secret
/// filename or extension (`.env`, `.key`, `.pem`, `id_rsa`, `id_ed25519`, etc.).
pub fn is_excluded_secret_or_hidden_name(name: &str) -> bool {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.starts_with('.') {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    const SECRET_STEMS: &[&str] = &["id_rsa", "id_ed25519", "id_ecdsa", "id_dsa"];
    if SECRET_STEMS.iter().any(|stem| {
        lower == *stem
            || lower
                .strip_prefix(stem)
                .is_some_and(|rest| rest.starts_with('.'))
    }) {
        return true;
    }
    const SECRET_EXTENSIONS: &[&str] = &[
        "env", "key", "pem", "p12", "pfx", "jks", "crt", "cer", "der", "kdbx",
    ];
    Path::new(&lower)
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| SECRET_EXTENSIONS.contains(&ext))
}

fn check_no_symlink(path: &Path) -> std::io::Result<std::fs::Metadata> {
    let meta = std::fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!("refusing to follow symlink {}", path.display()),
        ));
    }
    Ok(meta)
}

/// Walk `root` recursively and return `(relative_unix_path, canonical_path)` for
/// every non-symlink, canonically contained, non-secret knowledge file within
/// `max_depth`, `max_files`, and `max_file_bytes.min(MAX_INDEXABLE_FILE_BYTES)`.
pub fn collect_indexable_files(
    root: &Path,
    max_depth: usize,
    max_files: usize,
    max_file_bytes: u64,
) -> Result<Vec<(String, PathBuf)>> {
    let root_meta = std::fs::metadata(root).map_err(|e| {
        KnowledgeError::StoreError(format!(
            "knowledge directory {} unreadable: {e}",
            root.display()
        ))
    })?;
    if !root_meta.is_dir() {
        return Err(KnowledgeError::StoreError(format!(
            "{} is not a directory",
            root.display()
        )));
    }
    let canonical_root = std::fs::canonicalize(root).map_err(|e| {
        KnowledgeError::StoreError(format!(
            "failed to canonicalize knowledge directory {}: {e}",
            root.display()
        ))
    })?;
    let effective_max_bytes = max_file_bytes.min(MAX_INDEXABLE_FILE_BYTES);

    let mut found = Vec::new();
    let mut visited_dirs = BTreeSet::new();
    visited_dirs.insert(canonical_root.clone());
    let mut pending = vec![(canonical_root.clone(), 0usize)];

    while let Some((current, depth)) = pending.pop() {
        let entries = std::fs::read_dir(&current).map_err(|e| {
            KnowledgeError::StoreError(format!("reading directory {}: {e}", current.display()))
        })?;
        for entry_res in entries {
            let entry = entry_res.map_err(|e| {
                KnowledgeError::StoreError(format!(
                    "iterating directory {}: {e}",
                    current.display()
                ))
            })?;
            let name = entry.file_name();
            let name_lossy = name.to_string_lossy();
            if is_excluded_secret_or_hidden_name(&name_lossy) {
                continue;
            }
            let path = entry.path();
            let Ok(sym_meta) = check_no_symlink(&path) else {
                continue;
            };
            let Ok(canonical_entry) = std::fs::canonicalize(&path) else {
                continue;
            };
            if !canonical_entry.starts_with(&canonical_root) {
                continue;
            }

            if sym_meta.is_dir() {
                if depth < max_depth && visited_dirs.insert(canonical_entry.clone()) {
                    pending.push((canonical_entry, depth + 1));
                }
            } else if sym_meta.is_file() && is_knowledge_file(&canonical_entry) {
                if sym_meta.len() > effective_max_bytes {
                    continue;
                }
                if found.len() >= max_files {
                    found.sort();
                    return Ok(found);
                }
                let Ok(rel) = canonical_entry.strip_prefix(&canonical_root) else {
                    continue;
                };
                let rel_unix = rel.to_string_lossy().replace('\\', "/");
                if rel_unix.split('/').any(is_excluded_secret_or_hidden_name) {
                    continue;
                }
                found.push((rel_unix, canonical_entry));
            }
        }
    }

    found.sort();
    Ok(found)
}

/// Re-verify non-symlink status, canonical containment under `root`, and byte cap,
/// then read `file_path` using a bounded reader.
pub fn read_contained_knowledge_file(
    root: &Path,
    file_path: &Path,
    max_file_bytes: u64,
) -> Result<Vec<u8>> {
    let canonical_root = std::fs::canonicalize(root).map_err(|e| {
        KnowledgeError::StoreError(format!(
            "failed to canonicalize knowledge directory {}: {e}",
            root.display()
        ))
    })?;
    let sym_meta = check_no_symlink(file_path).map_err(|e| {
        KnowledgeError::StoreError(format!(
            "knowledge file {} rejected: {e}",
            file_path.display()
        ))
    })?;
    if !sym_meta.is_file() {
        return Err(KnowledgeError::StoreError(format!(
            "knowledge path {} is not a regular file",
            file_path.display()
        )));
    }
    let canonical_file = std::fs::canonicalize(file_path).map_err(|e| {
        KnowledgeError::StoreError(format!(
            "failed to canonicalize knowledge file {}: {e}",
            file_path.display()
        ))
    })?;
    if !canonical_file.starts_with(&canonical_root) {
        return Err(KnowledgeError::StoreError(format!(
            "knowledge file {} escapes root {}",
            file_path.display(),
            root.display()
        )));
    }
    let rel = canonical_file.strip_prefix(&canonical_root).map_err(|_| {
        KnowledgeError::StoreError(format!(
            "knowledge file {} escapes root {}",
            file_path.display(),
            root.display()
        ))
    })?;
    if rel
        .iter()
        .any(|comp| is_excluded_secret_or_hidden_name(&comp.to_string_lossy()))
    {
        return Err(KnowledgeError::StoreError(format!(
            "knowledge file {} matches excluded hidden or secret path",
            file_path.display()
        )));
    }

    let effective_max = max_file_bytes.min(MAX_INDEXABLE_FILE_BYTES);
    let file = File::open(&canonical_file).map_err(|e| {
        KnowledgeError::StoreError(format!("opening {}: {e}", canonical_file.display()))
    })?;
    let opened_meta = file.metadata().map_err(|e| {
        KnowledgeError::StoreError(format!("stat {}: {e}", canonical_file.display()))
    })?;
    if opened_meta.len() > effective_max {
        return Err(KnowledgeError::StoreError(format!(
            "knowledge file {} exceeds {effective_max} bytes",
            canonical_file.display()
        )));
    }

    let mut out = Vec::with_capacity(opened_meta.len() as usize);
    file.take(effective_max.saturating_add(1))
        .read_to_end(&mut out)
        .map_err(|e| {
            KnowledgeError::StoreError(format!("reading {}: {e}", canonical_file.display()))
        })?;
    if out.len() as u64 > effective_max {
        return Err(KnowledgeError::StoreError(format!(
            "knowledge file {} exceeds {effective_max} bytes",
            canonical_file.display()
        )));
    }
    Ok(out)
}
