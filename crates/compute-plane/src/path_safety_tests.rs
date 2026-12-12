//! Unit tests for model path containment, symlink validation, and `SHA256SUMS` verification.

use super::*;

fn temp_dir(name: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "harmony-path-sec-{name}-{}-{nanos}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[cfg(unix)]
fn try_symlink_file(target: &Path, link: &Path) -> bool {
    std::os::unix::fs::symlink(target, link).is_ok()
}

#[cfg(windows)]
fn try_symlink_file(target: &Path, link: &Path) -> bool {
    std::os::windows::fs::symlink_file(target, link).is_ok()
}

#[test]
fn rejects_unsafe_relative_filenames_and_non_safetensors_names() {
    for bad in [
        "",
        ".",
        "..",
        "../escape.safetensors",
        "..\\escape.safetensors",
        "sub/model.safetensors",
        "sub\\model.safetensors",
        "/etc/passwd",
        "C:model.safetensors",
        "bad\0name.safetensors",
    ] {
        assert!(
            validate_relative_filename(bad).is_err(),
            "expected validate_relative_filename to reject '{bad}'"
        );
        assert!(
            !is_valid_safetensors_filename(bad),
            "expected is_valid_safetensors_filename to reject '{bad}'"
        );
    }
    assert!(!is_valid_safetensors_filename("config.json"));
    assert!(!is_valid_safetensors_filename(".safetensors"));
    assert!(!is_valid_safetensors_filename(".hidden.safetensors"));
    assert!(is_valid_safetensors_filename(
        "model-00001-of-00003.safetensors"
    ));
}

#[test]
fn symlink_containment_blocks_symlinks_by_default_and_allows_contained_when_opted_in() {
    let root = temp_dir("symlink");
    let model_dir = root.join("model");
    let outside_dir = root.join("outside");
    std::fs::create_dir_all(&model_dir).unwrap();
    std::fs::create_dir_all(&outside_dir).unwrap();

    let regular = model_dir.join("model.safetensors");
    std::fs::write(&regular, b"ok").unwrap();
    assert!(validate_contained_regular_file(&model_dir, "model.safetensors").is_ok());

    let internal_target = model_dir.join("blob.safetensors");
    std::fs::write(&internal_target, b"blob").unwrap();
    let internal_link = model_dir.join("linked_internal.safetensors");

    let outside_target = outside_dir.join("secret.safetensors");
    std::fs::write(&outside_target, b"secret").unwrap();
    let outside_link = model_dir.join("linked_outside.safetensors");

    if try_symlink_file(&internal_target, &internal_link)
        && try_symlink_file(&outside_target, &outside_link)
    {
        assert!(
            validate_contained_regular_file(&model_dir, "linked_internal.safetensors").is_err()
        );
        assert!(validate_contained_regular_file(&model_dir, "linked_outside.safetensors").is_err());

        let allow_sec = ModelLoadSecurity::default()
            .with_allow_symlinks(true)
            .with_containment_root(&model_dir);
        assert!(validate_contained_file_with_security(
            &model_dir,
            "linked_internal.safetensors",
            &allow_sec
        )
        .is_ok());
        let err = validate_contained_file_with_security(
            &model_dir,
            "linked_outside.safetensors",
            &allow_sec,
        )
        .expect_err("external symlink must be rejected even when allow_symlinks is true");
        assert!(err.to_string().contains("outside allowed root"), "{err}");
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn sha256sums_manifest_parses_and_verifies_files() {
    let dir = temp_dir("sha256");
    let data = b"tensor-bytes";
    let digest = sha256_bytes_hex(data);
    let file_path = dir.join("model.safetensors");
    std::fs::write(&file_path, data).unwrap();
    std::fs::write(
        dir.join("SHA256SUMS"),
        format!("# comment\n{digest}  ./model.safetensors\n"),
    )
    .unwrap();

    let sec = ModelLoadSecurity::default().with_require_checksums(true);
    let manifest = load_sha256sums_from_dir(&dir, &sec)
        .unwrap()
        .expect("manifest loaded");
    assert!(verify_file_checksum_against_manifest(
        "model.safetensors",
        &file_path,
        Some(&manifest),
        true,
        true
    )
    .is_ok());

    std::fs::write(&file_path, b"tampered").unwrap();
    let err = verify_file_checksum_against_manifest(
        "model.safetensors",
        &file_path,
        Some(&manifest),
        true,
        true,
    )
    .expect_err("tampered file must fail SHA-256 verification");
    assert!(err.to_string().contains("SHA-256 mismatch"), "{err}");

    assert!(parse_sha256sums_manifest(&format!("{digest}  ../escape.safetensors\n")).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}
