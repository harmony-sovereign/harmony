//! Atomic restricted-permission secret file persistence and append-only log opening.
//!
//! Ensures secret artifacts (`identity.key`, `node-identity.key.der`,
//! `receipt-signing.key`, `cluster.secret`, `node-profile.json`, `config.toml`,
//! exported credential files, `revoked-peers.txt`, and JSONL audit logs) are
//! created without a world-readable `umask` window on Unix (`0o600` files,
//! `0o700` parent directories) and with a protected owner + `SYSTEM` +
//! `Administrators` DACL applied on the open file handle on Windows before
//! secret bytes are written.

use std::io::{self, Write};
use std::path::Path;

/// Ensure `parent` exists, creating missing directories with `0o700` permissions on Unix.
pub fn ensure_secret_parent_dir(parent: &Path) -> io::Result<()> {
    if parent.as_os_str().is_empty() || parent.exists() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(parent)
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(parent)
    }
}

fn reject_if_symlink(path: &Path, label: &str) -> io::Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{label} {} must not be a symlink", path.display()),
        )),
        Ok(_) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err),
    }
}

/// Write `bytes` atomically via a `.part` sibling file with restricted permissions
/// (`0o600` on Unix; protected owner + `SYSTEM` + `Administrators` DACL on Windows).
pub fn write_secret_file_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        ensure_secret_parent_dir(parent)?;
    }

    reject_if_symlink(path, "secret target path")?;

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("secret.tmp");
    let part_path = path.with_file_name(format!("{file_name}.part"));
    reject_if_symlink(&part_path, "secret staging path")?;

    let write_res = write_part_file(&part_path, bytes);
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&part_path);
        return Err(err);
    }

    if let Err(err) = std::fs::rename(&part_path, path) {
        let _ = std::fs::remove_file(&part_path);
        return Err(err);
    }
    Ok(())
}

/// Open or create an append-only restricted file (`0o600` on Unix; protected owner +
/// `SYSTEM` + `Administrators` DACL on Windows). Rejects symlinks and non-regular files.
pub fn open_secret_append_file(path: &Path) -> io::Result<std::fs::File> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        ensure_secret_parent_dir(parent)?;
    }
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() || !meta.file_type().is_file() => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "restricted append path {} must be a regular file",
                    path.display()
                ),
            ));
        }
        Ok(_) => {}
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(err),
    }

    open_append_restricted_impl(path)
}

#[cfg(unix)]
fn write_part_file(part_path: &Path, bytes: &[u8]) -> io::Result<()> {
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(part_path)?;
    file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

#[cfg(unix)]
fn open_append_restricted_impl(path: &Path) -> io::Result<std::fs::File> {
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(path)?;
    file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    Ok(file)
}

#[cfg(windows)]
fn write_part_file(part_path: &Path, bytes: &[u8]) -> io::Result<()> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{FILE_GENERIC_WRITE, WRITE_DAC};
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .access_mode(FILE_GENERIC_WRITE | WRITE_DAC)
        .open(part_path)?;
    // Apply the protected owner-only DACL on the open handle before writing secret bytes.
    win_acl::restrict_file_handle_to_owner(&file)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

#[cfg(windows)]
fn open_append_restricted_impl(path: &Path) -> io::Result<std::fs::File> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_APPEND_DATA, FILE_WRITE_ATTRIBUTES, READ_CONTROL, SYNCHRONIZE, WRITE_DAC,
    };
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .access_mode(
            FILE_APPEND_DATA | FILE_WRITE_ATTRIBUTES | SYNCHRONIZE | WRITE_DAC | READ_CONTROL,
        )
        .open(path)?;
    win_acl::restrict_file_handle_to_owner(&file)?;
    Ok(file)
}

#[cfg(not(any(unix, windows)))]
fn write_part_file(part_path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(part_path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn open_append_restricted_impl(path: &Path) -> io::Result<std::fs::File> {
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
}

#[cfg(windows)]
pub(crate) mod win_acl {
    use std::ffi::c_void;
    use std::io;
    use std::os::windows::io::AsRawHandle;
    use std::ptr::{null, null_mut};
    use windows_sys::Win32::Foundation::{
        CloseHandle, LocalFree, ERROR_INSUFFICIENT_BUFFER, ERROR_SUCCESS, HANDLE, HLOCAL,
    };
    use windows_sys::Win32::Security::Authorization::{
        SetEntriesInAclW, SetSecurityInfo, EXPLICIT_ACCESS_W, NO_MULTIPLE_TRUSTEE, SET_ACCESS,
        SE_FILE_OBJECT, TRUSTEE_IS_SID, TRUSTEE_IS_USER, TRUSTEE_IS_WELL_KNOWN_GROUP, TRUSTEE_TYPE,
        TRUSTEE_W,
    };
    use windows_sys::Win32::Security::{
        CreateWellKnownSid, EqualSid, GetTokenInformation, TokenUser, WinBuiltinAdministratorsSid,
        WinLocalSystemSid, ACL, DACL_SECURITY_INFORMATION, NO_INHERITANCE,
        PROTECTED_DACL_SECURITY_INFORMATION, PSID, SECURITY_MAX_SID_SIZE, TOKEN_QUERY, TOKEN_USER,
    };
    use windows_sys::Win32::Storage::FileSystem::FILE_ALL_ACCESS;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

    struct OwnedHandle(HANDLE);
    impl Drop for OwnedHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    CloseHandle(self.0);
                }
            }
        }
    }

    struct OwnedLocalAcl(*mut ACL);
    impl Drop for OwnedLocalAcl {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    LocalFree(self.0 as HLOCAL);
                }
            }
        }
    }

    pub(crate) fn current_process_owner_sid() -> io::Result<Vec<u8>> {
        let mut token_raw: HANDLE = null_mut();
        let opened = unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token_raw) };
        if opened == 0 {
            return Err(io::Error::last_os_error());
        }
        let token = OwnedHandle(token_raw);

        let mut needed: u32 = 0;
        unsafe {
            GetTokenInformation(token.0, TokenUser, null_mut(), 0, &mut needed);
        }
        let last_err = io::Error::last_os_error();
        if needed == 0 || last_err.raw_os_error() != Some(ERROR_INSUFFICIENT_BUFFER as i32) {
            return Err(last_err);
        }

        let mut token_buf = vec![0u8; needed as usize];
        let ok = unsafe {
            GetTokenInformation(
                token.0,
                TokenUser,
                token_buf.as_mut_ptr() as *mut c_void,
                needed,
                &mut needed,
            )
        };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(token_buf)
    }

    pub(crate) fn restrict_file_handle_to_owner(file: &std::fs::File) -> io::Result<()> {
        let handle = file.as_raw_handle() as HANDLE;
        let token_buf = current_process_owner_sid()?;
        // SAFETY: GetTokenInformation(TokenUser) populated a valid TOKEN_USER prefix in token_buf.
        let token_user = unsafe { &*(token_buf.as_ptr() as *const TOKEN_USER) };
        let owner_sid: PSID = token_user.User.Sid;

        let mut sys_sid = [0u8; SECURITY_MAX_SID_SIZE as usize];
        let mut sys_sid_len = SECURITY_MAX_SID_SIZE;
        let ok_sys = unsafe {
            CreateWellKnownSid(
                WinLocalSystemSid,
                null_mut(),
                sys_sid.as_mut_ptr() as PSID,
                &mut sys_sid_len,
            )
        };
        if ok_sys == 0 {
            return Err(io::Error::last_os_error());
        }
        let sys_sid_ptr = sys_sid.as_mut_ptr() as PSID;

        let mut admin_sid = [0u8; SECURITY_MAX_SID_SIZE as usize];
        let mut admin_sid_len = SECURITY_MAX_SID_SIZE;
        let ok_admin = unsafe {
            CreateWellKnownSid(
                WinBuiltinAdministratorsSid,
                null_mut(),
                admin_sid.as_mut_ptr() as PSID,
                &mut admin_sid_len,
            )
        };
        if ok_admin == 0 {
            return Err(io::Error::last_os_error());
        }
        let admin_sid_ptr = admin_sid.as_mut_ptr() as PSID;

        let mut entries = Vec::with_capacity(3);
        entries.push(explicit_access_for_sid(owner_sid, TRUSTEE_IS_USER));
        if unsafe { EqualSid(owner_sid, sys_sid_ptr) } == 0 {
            entries.push(explicit_access_for_sid(
                sys_sid_ptr,
                TRUSTEE_IS_WELL_KNOWN_GROUP,
            ));
        }
        if unsafe { EqualSid(owner_sid, admin_sid_ptr) } == 0 {
            entries.push(explicit_access_for_sid(
                admin_sid_ptr,
                TRUSTEE_IS_WELL_KNOWN_GROUP,
            ));
        }

        let mut new_acl: *mut ACL = null_mut();
        let acl_status = unsafe {
            SetEntriesInAclW(entries.len() as u32, entries.as_ptr(), null(), &mut new_acl)
        };
        if acl_status != ERROR_SUCCESS {
            return Err(io::Error::from_raw_os_error(acl_status as i32));
        }
        let _acl_guard = OwnedLocalAcl(new_acl);

        let sec_status = unsafe {
            SetSecurityInfo(
                handle,
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                null_mut(),
                null_mut(),
                new_acl,
                null_mut(),
            )
        };
        if sec_status != ERROR_SUCCESS {
            return Err(io::Error::from_raw_os_error(sec_status as i32));
        }
        Ok(())
    }

    fn explicit_access_for_sid(sid: PSID, trustee_type: TRUSTEE_TYPE) -> EXPLICIT_ACCESS_W {
        EXPLICIT_ACCESS_W {
            grfAccessPermissions: FILE_ALL_ACCESS,
            grfAccessMode: SET_ACCESS,
            grfInheritance: NO_INHERITANCE,
            Trustee: TRUSTEE_W {
                pMultipleTrustee: null_mut(),
                MultipleTrusteeOperation: NO_MULTIPLE_TRUSTEE,
                TrusteeForm: TRUSTEE_IS_SID,
                TrusteeType: trustee_type,
                ptstrName: sid as windows_sys::core::PWSTR,
            },
        }
    }
}

#[cfg(test)]
#[path = "secret_fs_tests.rs"]
pub(crate) mod tests;
