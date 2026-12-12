//! Unit tests for `--lora-dir` path containment, symlink rejection, and `SHA256SUMS` verification.

use super::*;
use std::path::PathBuf;

fn temp_dir(name: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "harmony-lorasync-{name}-{}-{nanos}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn load_adapters_from_dir_enforces_symlinks_and_sha256sums() {
    let root = temp_dir("sec");
    let lora_dir = root.join("loras");
    let outside_dir = root.join("outside");
    std::fs::create_dir_all(&lora_dir).unwrap();
    std::fs::create_dir_all(&outside_dir).unwrap();

    let flat = lora_dir.join("alpha.safetensors");
    std::fs::write(&flat, b"lora-bytes").unwrap();
    let loaded = load_adapters_from_dir(&lora_dir).unwrap();
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].0.adapter_id, "alpha");

    // SHA256SUMS verification when --require-model-checksums is active
    let strict = ModelLoadSecurity::default().with_require_checksums(true);
    assert!(
        load_adapters_from_dir_with_security(&lora_dir, &strict).is_err(),
        "missing SHA256SUMS must fail when require_checksums is true"
    );

    let digest = compute_plane::sha256_bytes_hex(b"lora-bytes");
    std::fs::write(
        lora_dir.join("SHA256SUMS"),
        format!("{digest}  alpha.safetensors\n"),
    )
    .unwrap();
    assert_eq!(
        load_adapters_from_dir_with_security(&lora_dir, &strict)
            .unwrap()
            .len(),
        1
    );

    // Symlink inside lora_dir pointing outside must be rejected
    let outside_file = outside_dir.join("secret.safetensors");
    std::fs::write(&outside_file, b"secret").unwrap();
    let linked = lora_dir.join("evil.safetensors");
    #[cfg(unix)]
    let sym_ok = std::os::unix::fs::symlink(&outside_file, &linked).is_ok();
    #[cfg(windows)]
    let sym_ok = std::os::windows::fs::symlink_file(&outside_file, &linked).is_ok();
    if sym_ok {
        assert!(load_adapters_from_dir(&lora_dir).is_err());
        let allow_sym = ModelLoadSecurity::default().with_allow_symlinks(true);
        assert!(load_adapters_from_dir_with_security(&lora_dir, &allow_sym).is_err());
    }

    let _ = std::fs::remove_dir_all(&root);
}
