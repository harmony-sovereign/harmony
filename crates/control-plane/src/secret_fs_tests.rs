use super::*;
use std::io::Write;
use std::path::PathBuf;

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!("harmony-{label}-{}-{nanos}", std::process::id()))
}

#[test]
fn write_secret_file_atomic_creates_restricted_file_and_cleans_part() {
    let dir = unique_temp_dir("secret-fs-atomic");
    let _ = std::fs::remove_dir_all(&dir);
    let nested = dir.join("nested").join("cluster.secret");

    write_secret_file_atomic(&nested, b"super-secret-value\n").expect("atomic secret write");
    assert_eq!(
        std::fs::read(&nested).expect("read secret"),
        b"super-secret-value\n"
    );
    assert!(
        !dir.join("nested").join("cluster.secret.part").exists(),
        ".part file must not remain after atomic rename"
    );
    assert_restricted_file_permissions(&nested);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let dir_mode = std::fs::metadata(dir.join("nested"))
            .expect("dir metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(dir_mode, 0o700, "secret parent dir must be 0700");

        let part = dir.join("nested").join("cluster.secret.part");
        std::fs::write(&part, b"stale").expect("write stale part");
        std::fs::set_permissions(&part, std::fs::Permissions::from_mode(0o644))
            .expect("set permissive mode");
        write_secret_file_atomic(&nested, b"rotated-secret\n").expect("overwrite atomic");
        assert_restricted_file_permissions(&nested);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn open_secret_append_file_creates_restricted_append_log_and_preserves_lines() {
    let dir = unique_temp_dir("secret-fs-append");
    let _ = std::fs::remove_dir_all(&dir);
    let log_path = dir.join("audit").join("receipts.jsonl");

    {
        let mut f1 = open_secret_append_file(&log_path).expect("open append 1");
        f1.write_all(b"{\"line\":1}\n").expect("write line 1");
        f1.flush().expect("flush line 1");
    }
    assert_restricted_file_permissions(&log_path);

    {
        let mut f2 = open_secret_append_file(&log_path).expect("open append 2");
        f2.write_all(b"{\"line\":2}\n").expect("write line 2");
        f2.flush().expect("flush line 2");
    }
    assert_restricted_file_permissions(&log_path);

    let text = std::fs::read_to_string(&log_path).expect("read audit log");
    assert_eq!(text, "{\"line\":1}\n{\"line\":2}\n");

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn secret_fs_rejects_symlinks() {
    let dir = unique_temp_dir("secret-fs-symlink");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let target = dir.join("outside.txt");
    std::fs::write(&target, b"original").expect("write target");
    let link = dir.join("link.secret");
    std::os::unix::fs::symlink(&target, &link).expect("create symlink");

    let write_err =
        write_secret_file_atomic(&link, b"overwrite").expect_err("reject symlink write");
    assert_eq!(write_err.kind(), std::io::ErrorKind::InvalidInput);
    let append_err = open_secret_append_file(&link).expect_err("reject symlink append");
    assert_eq!(append_err.kind(), std::io::ErrorKind::InvalidInput);
    assert_eq!(std::fs::read(&target).unwrap(), b"original");

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
pub(crate) fn assert_restricted_file_permissions(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let mode = std::fs::metadata(path)
        .expect("unix metadata")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(
        mode,
        0o600,
        "{} must have 0600 permissions, got {mode:o}",
        path.display()
    );
}

#[cfg(windows)]
pub(crate) fn assert_restricted_file_permissions(path: &Path) {
    use std::os::windows::ffi::OsStrExt;
    use std::ptr::null_mut;
    use windows_sys::Win32::Foundation::{LocalFree, ERROR_SUCCESS, HLOCAL};
    use windows_sys::Win32::Security::Authorization::{
        GetExplicitEntriesFromAclW, GetNamedSecurityInfoW, EXPLICIT_ACCESS_W, SE_FILE_OBJECT,
    };
    use windows_sys::Win32::Security::{
        CreateWellKnownSid, EqualSid, GetSecurityDescriptorControl, WinBuiltinAdministratorsSid,
        WinLocalSystemSid, ACL, DACL_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, PSID,
        SECURITY_MAX_SID_SIZE, SE_DACL_PROTECTED, TOKEN_USER,
    };

    let wide: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut dacl: *mut ACL = null_mut();
    let mut sd: PSECURITY_DESCRIPTOR = null_mut();
    let status = unsafe {
        GetNamedSecurityInfoW(
            wide.as_ptr(),
            SE_FILE_OBJECT,
            DACL_SECURITY_INFORMATION,
            null_mut(),
            null_mut(),
            &mut dacl,
            null_mut(),
            &mut sd,
        )
    };
    assert_eq!(status, ERROR_SUCCESS, "GetNamedSecurityInfoW failed");
    assert!(!sd.is_null());
    assert!(!dacl.is_null());

    let mut control: u16 = 0;
    let mut revision: u32 = 0;
    let ok_ctrl = unsafe { GetSecurityDescriptorControl(sd, &mut control, &mut revision) };
    assert_ne!(ok_ctrl, 0, "GetSecurityDescriptorControl failed");
    assert_ne!(
        control & SE_DACL_PROTECTED,
        0,
        "{} DACL must disable inherited permissions (SE_DACL_PROTECTED)",
        path.display()
    );

    let mut count: u32 = 0;
    let mut entries: *mut EXPLICIT_ACCESS_W = null_mut();
    let entries_status = unsafe { GetExplicitEntriesFromAclW(dacl, &mut count, &mut entries) };
    assert_eq!(
        entries_status, ERROR_SUCCESS,
        "GetExplicitEntriesFromAclW failed"
    );

    let token_buf = win_acl::current_process_owner_sid().expect("current process owner SID");
    let owner_sid = unsafe { (*(token_buf.as_ptr() as *const TOKEN_USER)).User.Sid };

    let mut sys_sid = [0u8; SECURITY_MAX_SID_SIZE as usize];
    let mut sys_len = SECURITY_MAX_SID_SIZE;
    assert_ne!(
        unsafe {
            CreateWellKnownSid(
                WinLocalSystemSid,
                null_mut(),
                sys_sid.as_mut_ptr() as PSID,
                &mut sys_len,
            )
        },
        0
    );
    let mut admin_sid = [0u8; SECURITY_MAX_SID_SIZE as usize];
    let mut admin_len = SECURITY_MAX_SID_SIZE;
    assert_ne!(
        unsafe {
            CreateWellKnownSid(
                WinBuiltinAdministratorsSid,
                null_mut(),
                admin_sid.as_mut_ptr() as PSID,
                &mut admin_len,
            )
        },
        0
    );

    let slice = unsafe { std::slice::from_raw_parts(entries, count as usize) };
    assert!(!slice.is_empty(), "DACL must contain explicit owner ACE");
    for ea in slice {
        let sid = ea.Trustee.ptstrName as PSID;
        let allowed = unsafe {
            EqualSid(sid, owner_sid) != 0
                || EqualSid(sid, sys_sid.as_mut_ptr() as PSID) != 0
                || EqualSid(sid, admin_sid.as_mut_ptr() as PSID) != 0
        };
        assert!(
            allowed,
            "unexpected trustee SID present in {} DACL",
            path.display()
        );
    }

    unsafe {
        if !entries.is_null() {
            LocalFree(entries as HLOCAL);
        }
        LocalFree(sd as HLOCAL);
    }
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn assert_restricted_file_permissions(_path: &Path) {}
