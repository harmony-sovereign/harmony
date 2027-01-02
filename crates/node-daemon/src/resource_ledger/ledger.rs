//! Cross-process lock-protected resource ledger and page-cache-safe RAM
//! pledge calculator.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;

#[cfg(test)]
#[path = "ledger_tests.rs"]
mod tests;

/// Snapshot of host physical and available RAM in MiB.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostMemorySample {
    pub total_mb: u64,
    pub available_mb: u64,
}

/// Probe for sampling host RAM capacity and instantaneous availability.
pub trait HostMemoryProbe: Send + Sync {
    /// Return current host memory totals in MiB.
    fn sample_host_memory(&self) -> HostMemorySample;
}

/// Checker for determining whether a recorded OS process ID is still alive.
pub trait PidLivenessChecker: Send + Sync {
    /// Return the current process ID.
    fn current_pid(&self) -> u32;
    /// Return `true` if `pid` is currently alive on this host.
    fn is_alive(&self, pid: u32) -> bool;
}

/// Errors returned by [`ResourceLedger`] operations.
#[derive(Debug, Error)]
pub enum ResourceError {
    #[error("resource ledger I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("resource ledger path {0} must not be a symlink")]
    SymlinkRejected(PathBuf),
}

/// Configuration for [`ResourceLedger`].
#[derive(Debug, Clone)]
pub struct ResourceLedgerConfig {
    pub ledger_path: PathBuf,
    pub default_os_reserve_mb: u64,
}

impl Default for ResourceLedgerConfig {
    fn default() -> Self {
        Self {
            ledger_path: default_ledger_path(),
            default_os_reserve_mb: 2048,
        }
    }
}

/// Return the canonical host-wide resource ledger path.
pub fn default_ledger_path() -> PathBuf {
    resolve_ledger_path(std::env::var("HARMONY_HOST_LEDGER_PATH").ok().as_deref())
}

pub(crate) fn resolve_ledger_path(env_override: Option<&str>) -> PathBuf {
    if let Some(trimmed) = env_override.map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(trimmed);
    }
    std::env::temp_dir()
        .join(".harmony")
        .join("host-resource-ledger-v1.json")
}

/// Configuration for [`compute_ram_pledge`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RamPledgeConfig {
    pub no_mmap: bool,
    pub model_file_mb: u64,
    pub os_reserve_mb: u64,
    pub mmap_page_cache_reserve_mb_override: Option<u64>,
    pub requested_ram_mb: Option<u64>,
}

impl Default for RamPledgeConfig {
    fn default() -> Self {
        Self {
            no_mmap: false,
            model_file_mb: 0,
            os_reserve_mb: 2048,
            mmap_page_cache_reserve_mb_override: None,
            requested_ram_mb: None,
        }
    }
}

/// Computed RAM pledge and reserve breakdown for a worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RamPledgePlan {
    pub pledged_ram_mb: u64,
    pub host_pledgeable_pool_mb: u64,
    pub active_sibling_ram_mb: u64,
    pub remaining_pool_mb: u64,
    pub os_reserve_mb: u64,
    pub mmap_page_cache_reserve_mb: u64,
}

/// Compute a page-cache-safe RAM pledge given host memory, sibling pledges, and config.
pub fn compute_ram_pledge(
    host: HostMemorySample,
    active_sibling_ram_mb: u64,
    cfg: RamPledgeConfig,
) -> RamPledgePlan {
    let mmap_page_cache_reserve_mb = if cfg.no_mmap {
        0
    } else if let Some(override_mb) = cfg.mmap_page_cache_reserve_mb_override {
        override_mb
    } else {
        let max_quarter = (host.total_mb / 4).max(2048);
        (cfg.model_file_mb / 4).clamp(2048, max_quarter)
    };

    let total_capped = host.total_mb.saturating_sub(cfg.os_reserve_mb);
    let avail_capped = host
        .available_mb
        .saturating_sub(mmap_page_cache_reserve_mb / 2);
    let host_pledgeable_pool_mb = total_capped.min(avail_capped);
    let remaining_pool_mb = host_pledgeable_pool_mb.saturating_sub(active_sibling_ram_mb);

    let pledged_ram_mb = match cfg.requested_ram_mb {
        Some(req) => req.min(remaining_pool_mb),
        None => {
            if remaining_pool_mb <= 1 {
                remaining_pool_mb
            } else {
                remaining_pool_mb / 2
            }
        }
    };

    RamPledgePlan {
        pledged_ram_mb,
        host_pledgeable_pool_mb,
        active_sibling_ram_mb,
        remaining_pool_mb,
        os_reserve_mb: cfg.os_reserve_mb,
        mmap_page_cache_reserve_mb,
    }
}

/// Persisted lease entry in the host resource ledger.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceLease {
    pub lease_id: u64,
    pub pid: u32,
    pub ram_mb: u64,
    pub vram_mb: u64,
    pub gpu_id: Option<String>,
    pub acquired_at_unix_ms: u64,
}

/// RAII guard that releases a [`ResourceLease`] when dropped.
pub struct ResourceLeaseGuard<'a> {
    ledger: &'a ResourceLedger,
    lease: ResourceLease,
    released: bool,
}

impl<'a> ResourceLeaseGuard<'a> {
    /// Return the underlying [`ResourceLease`].
    pub fn lease(&self) -> &ResourceLease {
        &self.lease
    }

    /// Explicitly release the lease, returning any I/O error.
    pub fn release(mut self) -> Result<(), ResourceError> {
        self.released = true;
        self.ledger.release_lease(self.lease.lease_id)
    }
}

impl Drop for ResourceLeaseGuard<'_> {
    fn drop(&mut self) {
        if !self.released {
            let _ = self.ledger.release_lease(self.lease.lease_id);
            self.released = true;
        }
    }
}

/// Cross-process lock-protected host resource ledger.
pub struct ResourceLedger {
    config: ResourceLedgerConfig,
    liveness: Box<dyn PidLivenessChecker>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LedgerFileState {
    version: u32,
    next_lease_id: u64,
    leases: Vec<ResourceLease>,
}

impl Default for LedgerFileState {
    fn default() -> Self {
        Self {
            version: 1,
            next_lease_id: 1,
            leases: Vec::new(),
        }
    }
}

fn unix_ms_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

fn io_err(path: &Path, source: std::io::Error) -> ResourceError {
    ResourceError::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn reject_if_symlink(path: &Path) -> Result<(), ResourceError> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            Err(ResourceError::SymlinkRejected(path.to_path_buf()))
        }
        Ok(_) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(io_err(path, source)),
    }
}

impl ResourceLedger {
    /// Create a new [`ResourceLedger`] using `config` and `liveness`.
    pub fn new(config: ResourceLedgerConfig, liveness: Box<dyn PidLivenessChecker>) -> Self {
        Self { config, liveness }
    }

    /// Return the configured ledger file path.
    pub fn path(&self) -> &Path {
        &self.config.ledger_path
    }

    fn lock_path(&self) -> PathBuf {
        let name = self
            .config
            .ledger_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("host-resource-ledger-v1.json");
        self.config
            .ledger_path
            .with_file_name(format!("{name}.lock"))
    }

    fn part_path(&self) -> PathBuf {
        let name = self
            .config
            .ledger_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("host-resource-ledger-v1.json");
        self.config
            .ledger_path
            .with_file_name(format!("{name}.part"))
    }

    fn load_or_recover_state(&self) -> Result<(LedgerFileState, bool), ResourceError> {
        let path = &self.config.ledger_path;
        reject_if_symlink(path)?;
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok((LedgerFileState::default(), false));
            }
            Err(source) => return Err(io_err(path, source)),
        };

        if bytes.iter().all(|b| b.is_ascii_whitespace()) {
            tracing::warn!(path = %path.display(), "resource ledger file was empty; resetting");
            return Ok((LedgerFileState::default(), true));
        }

        match serde_json::from_slice::<LedgerFileState>(&bytes) {
            Ok(mut state) => {
                if state.next_lease_id == 0 {
                    state.next_lease_id = state
                        .leases
                        .iter()
                        .map(|l| l.lease_id)
                        .max()
                        .unwrap_or(0)
                        .saturating_add(1);
                }
                Ok((state, false))
            }
            Err(err) => {
                let ts = unix_ms_now();
                let name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("host-resource-ledger-v1.json");
                let backup = path.with_file_name(format!("{name}.corrupt-{ts}"));
                let _ = std::fs::rename(path, &backup);
                tracing::warn!(
                    path = %path.display(),
                    backup = %backup.display(),
                    error = %err,
                    "corrupt resource ledger JSON quarantined; resetting"
                );
                Ok((LedgerFileState::default(), true))
            }
        }
    }

    fn write_state_atomic(&self, state: &LedgerFileState) -> Result<(), ResourceError> {
        let path = &self.config.ledger_path;
        let part = self.part_path();
        reject_if_symlink(path)?;
        reject_if_symlink(&part)?;
        let bytes = serde_json::to_vec_pretty(state).map_err(|e| {
            io_err(
                path,
                std::io::Error::new(std::io::ErrorKind::InvalidData, e),
            )
        })?;
        std::fs::write(&part, &bytes).map_err(|e| io_err(&part, e))?;
        if let Err(source) = std::fs::rename(&part, path) {
            let _ = std::fs::remove_file(&part);
            return Err(io_err(path, source));
        }
        Ok(())
    }

    fn lock_and_load(&self) -> Result<(std::fs::File, LedgerFileState, bool), ResourceError> {
        if let Some(parent) = self
            .config
            .ledger_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent).map_err(|e| io_err(parent, e))?;
        }

        let lock_path = self.lock_path();
        reject_if_symlink(&lock_path)?;
        let lock_file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| io_err(&lock_path, e))?;
        lock_file.lock().map_err(|e| io_err(&lock_path, e))?;

        let (state, recovered) = self.load_or_recover_state()?;
        Ok((lock_file, state, recovered))
    }

    fn commit_and_unlock(
        &self,
        lock_file: std::fs::File,
        state: &LedgerFileState,
        dirty: bool,
    ) -> Result<(), ResourceError> {
        let res = if dirty {
            self.write_state_atomic(state)
        } else {
            Ok(())
        };
        let _ = lock_file.unlock();
        res
    }

    fn prune_stale_in_state(&self, state: &mut LedgerFileState) -> Vec<ResourceLease> {
        let mut reaped = Vec::new();
        let mut kept = Vec::with_capacity(state.leases.len());
        for lease in state.leases.drain(..) {
            if self.liveness.is_alive(lease.pid) {
                kept.push(lease);
            } else {
                reaped.push(lease);
            }
        }
        state.leases = kept;
        reaped
    }

    /// Acquire a lease for `(pid, ram_mb, vram_mb, gpu_id)`.
    pub fn acquire_lease(
        &self,
        pid: u32,
        ram_mb: u64,
        vram_mb: u64,
        gpu_id: Option<String>,
    ) -> Result<ResourceLease, ResourceError> {
        let (lock_file, mut state, _) = self.lock_and_load()?;
        let _ = self.prune_stale_in_state(&mut state);
        let lease_id = state.next_lease_id;
        state.next_lease_id = state.next_lease_id.saturating_add(1);
        let lease = ResourceLease {
            lease_id,
            pid,
            ram_mb,
            vram_mb,
            gpu_id,
            acquired_at_unix_ms: unix_ms_now(),
        };
        state.leases.push(lease.clone());
        self.commit_and_unlock(lock_file, &state, true)?;
        Ok(lease)
    }

    /// Acquire a lease wrapped in an RAII [`ResourceLeaseGuard`].
    pub fn acquire_guard(
        &self,
        pid: u32,
        ram_mb: u64,
        vram_mb: u64,
        gpu_id: Option<String>,
    ) -> Result<ResourceLeaseGuard<'_>, ResourceError> {
        let lease = self.acquire_lease(pid, ram_mb, vram_mb, gpu_id)?;
        Ok(ResourceLeaseGuard {
            ledger: self,
            lease,
            released: false,
        })
    }

    /// Release a previously acquired lease by `lease_id`.
    pub fn release_lease(&self, lease_id: u64) -> Result<(), ResourceError> {
        let (lock_file, mut state, recovered) = self.lock_and_load()?;
        let before = state.leases.len();
        state.leases.retain(|l| l.lease_id != lease_id);
        let dirty = recovered || state.leases.len() != before;
        self.commit_and_unlock(lock_file, &state, dirty)
    }

    /// Reap all leases whose owning PID is no longer alive, returning the reaped leases.
    pub fn reap_stale_pids(&self) -> Result<Vec<ResourceLease>, ResourceError> {
        let (lock_file, mut state, recovered) = self.lock_and_load()?;
        let reaped = self.prune_stale_in_state(&mut state);
        let dirty = recovered || !reaped.is_empty();
        self.commit_and_unlock(lock_file, &state, dirty)?;
        Ok(reaped)
    }

    /// Return all currently active leases (after reaping stale PIDs).
    pub fn active_leases(&self) -> Result<Vec<ResourceLease>, ResourceError> {
        let (lock_file, mut state, recovered) = self.lock_and_load()?;
        let reaped = self.prune_stale_in_state(&mut state);
        let dirty = recovered || !reaped.is_empty();
        self.commit_and_unlock(lock_file, &state, dirty)?;
        Ok(state.leases)
    }

    /// Compute and atomically acquire a RAM + VRAM lease using `probe` and `cfg`.
    pub fn acquire_pledged_ram_lease(
        &self,
        probe: &dyn HostMemoryProbe,
        cfg: RamPledgeConfig,
        vram_mb: u64,
        gpu_id: Option<String>,
    ) -> Result<(ResourceLease, RamPledgePlan), ResourceError> {
        let host = probe.sample_host_memory();
        let pid = self.liveness.current_pid();
        let (lock_file, mut state, _) = self.lock_and_load()?;
        let _ = self.prune_stale_in_state(&mut state);
        let active_sibling_ram_mb: u64 = state
            .leases
            .iter()
            .fold(0u64, |acc, l| acc.saturating_add(l.ram_mb));
        let plan = compute_ram_pledge(host, active_sibling_ram_mb, cfg);
        let lease_id = state.next_lease_id;
        state.next_lease_id = state.next_lease_id.saturating_add(1);
        let lease = ResourceLease {
            lease_id,
            pid,
            ram_mb: plan.pledged_ram_mb,
            vram_mb,
            gpu_id,
            acquired_at_unix_ms: unix_ms_now(),
        };
        state.leases.push(lease.clone());
        self.commit_and_unlock(lock_file, &state, true)?;
        Ok((lease, plan))
    }
}
