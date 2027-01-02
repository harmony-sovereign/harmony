//! Thin OS shim implementing [`HostMemoryProbe`] via `sysinfo` and
//! [`PidLivenessChecker`] via `libc::kill(pid, 0)` (Unix) or Win32
//! `OpenProcess` / `GetExitCodeProcess` (Windows).

use super::ledger::{HostMemoryProbe, HostMemorySample, PidLivenessChecker};
use sysinfo::{MemoryRefreshKind, RefreshKind, System};

const BYTES_PER_MIB: u64 = 1024 * 1024;

/// Host memory probe backed by `sysinfo::System`.
#[derive(Debug, Default, Clone, Copy)]
pub struct SysinfoHostMemoryProbe;

impl HostMemoryProbe for SysinfoHostMemoryProbe {
    fn sample_host_memory(&self) -> HostMemorySample {
        let sys = System::new_with_specifics(
            RefreshKind::nothing().with_memory(MemoryRefreshKind::everything()),
        );
        let total_mb = sys.total_memory() / BYTES_PER_MIB;
        let avail_bytes = sys.available_memory();
        let available_mb = if avail_bytes > 0 {
            avail_bytes / BYTES_PER_MIB
        } else {
            sys.free_memory() / BYTES_PER_MIB
        };
        HostMemorySample {
            total_mb,
            available_mb,
        }
    }
}

/// Process liveness checker backed by OS process-table syscalls.
#[derive(Debug, Default, Clone, Copy)]
pub struct OsPidLivenessChecker;

impl PidLivenessChecker for OsPidLivenessChecker {
    fn current_pid(&self) -> u32 {
        std::process::id()
    }

    fn is_alive(&self, pid: u32) -> bool {
        if pid == 0 {
            return false;
        }
        #[cfg(unix)]
        {
            let Ok(raw_pid) = libc::pid_t::try_from(pid) else {
                return false;
            };
            // SAFETY: `kill(pid, 0)` performs existence/permission check without sending a signal.
            let rc = unsafe { libc::kill(raw_pid, 0) };
            if rc == 0 {
                return true;
            }
            matches!(
                std::io::Error::last_os_error().raw_os_error(),
                Some(libc::EPERM)
            )
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::Foundation::{CloseHandle, STILL_ACTIVE};
            use windows_sys::Win32::System::Threading::{
                GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
            };
            // SAFETY: Win32 handle is checked for null and always closed before returning.
            let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
            if handle.is_null() {
                return false;
            }
            let mut exit_code: u32 = 0;
            let ok = unsafe { GetExitCodeProcess(handle, &mut exit_code) };
            unsafe {
                let _ = CloseHandle(handle);
            }
            ok != 0 && exit_code == STILL_ACTIVE as u32
        }
        #[cfg(not(any(unix, windows)))]
        {
            pid == std::process::id()
        }
    }
}
