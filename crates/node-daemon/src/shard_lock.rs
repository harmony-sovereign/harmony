//! Cross-platform OS-level exclusive artifact locking and PID/nonce-scoped
//! `.part` staging file guards for concurrent `hf_fetch` workers.

use anyhow::{bail, Context, Result};
use std::fs::{File, OpenOptions, TryLockError};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

static PART_NONCE: AtomicU64 = AtomicU64::new(1);

/// Exclusive OS-level advisory file lock bound to an open file descriptor/handle.
///
/// The underlying `.lock` inode is intentionally never unlinked on drop so
/// concurrent openers cannot split-brain across old and new inodes.
pub struct ExclusiveFileLock {
    file: File,
    path: PathBuf,
}

impl ExclusiveFileLock {
    /// Sanitize an artifact name into a Windows- and Unix-safe lockfile component.
    pub fn sanitize_name(name: &str) -> String {
        let mut out = String::with_capacity(name.len());
        for ch in name.chars() {
            if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
                out.push(ch);
            } else {
                out.push('_');
            }
        }
        if out.is_empty() || out == "." || out == ".." {
            "artifact".to_string()
        } else {
            out
        }
    }

    /// Return the canonical lockfile path for `artifact_name` inside `dir`.
    pub fn lock_path_for(dir: &Path, artifact_name: &str) -> PathBuf {
        let sanitized = Self::sanitize_name(artifact_name);
        dir.join(format!(".harmony-lock.{sanitized}.lock"))
    }

    fn open_lock_file(
        dir: &Path,
        artifact_name: &str,
        allow_symlinks: bool,
    ) -> Result<(File, PathBuf)> {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("creating lock directory {}", dir.display()))?;
        let lock_path = Self::lock_path_for(dir, artifact_name);
        match std::fs::symlink_metadata(&lock_path) {
            Ok(meta) => {
                if !allow_symlinks && meta.file_type().is_symlink() {
                    bail!(
                        "refusing symlinked artifact lockfile {}",
                        lock_path.display()
                    );
                }
            }
            Err(err) if err.kind() == ErrorKind::NotFound => {}
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("inspecting lockfile {}", lock_path.display()));
            }
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .with_context(|| format!("opening lockfile {}", lock_path.display()))?;
        Ok((file, lock_path))
    }

    /// Acquire an exclusive OS lock, blocking the current thread until available.
    pub fn lock_blocking(dir: &Path, artifact_name: &str, allow_symlinks: bool) -> Result<Self> {
        let (file, path) = Self::open_lock_file(dir, artifact_name, allow_symlinks)?;
        file.lock()
            .with_context(|| format!("acquiring exclusive lock on {}", path.display()))?;
        Ok(Self { file, path })
    }

    /// Attempt to acquire an exclusive OS lock without blocking.
    ///
    /// Returns `Ok(None)` when another handle currently holds the lock.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn try_lock(dir: &Path, artifact_name: &str, allow_symlinks: bool) -> Result<Option<Self>> {
        let (file, path) = Self::open_lock_file(dir, artifact_name, allow_symlinks)?;
        match file.try_lock() {
            Ok(()) => Ok(Some(Self { file, path })),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(err)) => {
                Err(err).with_context(|| format!("trying exclusive lock on {}", path.display()))
            }
        }
    }

    /// Path of the underlying lockfile.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ExclusiveFileLock {
    fn drop(&mut self) {
        let _ = self.file.unlock();
        // Intentionally do NOT unlink self.path: advisory locks bind to the open
        // inode/file, and unlinking while other workers open the path causes split-brain.
    }
}

/// Acquire an [`ExclusiveFileLock`] asynchronously without blocking Tokio runtime threads.
#[allow(dead_code)]
pub async fn acquire_artifact_lock_async(
    dir: &Path,
    artifact_name: &str,
    allow_symlinks: bool,
) -> Result<ExclusiveFileLock> {
    let dir = dir.to_path_buf();
    let name = artifact_name.to_string();
    tokio::task::spawn_blocking(move || {
        ExclusiveFileLock::lock_blocking(&dir, &name, allow_symlinks)
    })
    .await
    .context("artifact lock task panicked")?
}

/// RAII guard for a PID- and monotonic-nonce-scoped `.part` staging file.
///
/// Deletes the `.part` file on [`Drop`] unless [`PartFileGuard::commit_rename`]
/// or [`PartFileGuard::commit_rename_async`] succeeds.
pub struct PartFileGuard {
    part_path: PathBuf,
    committed: bool,
}

impl PartFileGuard {
    /// Allocate a unique sibling staging path `<target>.<pid>.<nonce>.part`.
    pub fn new(target: &Path) -> Self {
        let pid = std::process::id();
        let nonce = PART_NONCE.fetch_add(1, Ordering::Relaxed);
        let part_path = PathBuf::from(format!("{}.{pid}.{nonce}.part", target.display()));
        Self {
            part_path,
            committed: false,
        }
    }

    /// Path of the temporary `.part` file.
    pub fn path(&self) -> &Path {
        &self.part_path
    }

    /// Atomically rename the `.part` file to `target` and disarm drop cleanup.
    pub fn commit_rename(&mut self, target: &Path) -> std::io::Result<()> {
        std::fs::rename(&self.part_path, target)?;
        self.committed = true;
        Ok(())
    }

    /// Async variant of [`PartFileGuard::commit_rename`].
    #[allow(dead_code)]
    pub async fn commit_rename_async(&mut self, target: &Path) -> std::io::Result<()> {
        tokio::fs::rename(&self.part_path, target).await?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for PartFileGuard {
    fn drop(&mut self) {
        if !self.committed {
            let _ = std::fs::remove_file(&self.part_path);
        }
    }
}

/// Remove stale `<artifact_name>.*.part` and legacy `<artifact_name>.part` files
/// in `dir`. Must only be called while holding [`ExclusiveFileLock`] for `artifact_name`.
pub fn sweep_orphaned_parts(dir: &Path, artifact_name: &str, max_age: Duration) -> usize {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let legacy_name = format!("{artifact_name}.part");
    let scoped_prefix = format!("{artifact_name}.");
    let now = SystemTime::now();
    let mut removed = 0usize;

    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            continue;
        };
        let is_matching_part = name_str == legacy_name
            || (name_str.starts_with(&scoped_prefix) && name_str.ends_with(".part"));
        if !is_matching_part {
            continue;
        }
        if max_age > Duration::ZERO {
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            let Ok(modified) = meta.modified() else {
                continue;
            };
            let Ok(elapsed) = now.duration_since(modified) else {
                continue;
            };
            if elapsed < max_age {
                continue;
            }
        }
        if std::fs::remove_file(entry.path()).is_ok() {
            removed = removed.saturating_add(1);
        }
    }
    removed
}

#[cfg(test)]
#[path = "shard_lock_tests.rs"]
mod tests;
