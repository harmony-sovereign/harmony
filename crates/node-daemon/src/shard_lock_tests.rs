use super::*;
use std::sync::Arc;
use std::thread;

fn temp_dir(name: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("harmony-{name}-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn test_try_lock_exclusive_blocks_second_handle() {
    let dir = temp_dir("lock-try");
    let first = ExclusiveFileLock::try_lock(&dir, "model.safetensors", false)
        .unwrap()
        .expect("first lock should succeed");
    assert!(first.path().exists(), "lockfile should exist on disk");

    let second = ExclusiveFileLock::try_lock(&dir, "model.safetensors", false).unwrap();
    assert!(
        second.is_none(),
        "second non-blocking lock on same artifact must return WouldBlock / None"
    );

    drop(first);
    assert!(
        ExclusiveFileLock::lock_path_for(&dir, "model.safetensors").exists(),
        "lockfile inode must not be unlinked on drop"
    );

    let third = ExclusiveFileLock::try_lock(&dir, "model.safetensors", false).unwrap();
    assert!(
        third.is_some(),
        "lock must be acquirable immediately after first guard drops"
    );
    drop(third);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn test_blocking_lock_serializes_concurrent_threads() {
    let dir = Arc::new(temp_dir("lock-threads"));
    let counter_path = Arc::new(dir.join("counter.txt"));
    std::fs::write(&*counter_path, "0").unwrap();

    let mut handles = Vec::new();
    for _ in 0..8 {
        let d = Arc::clone(&dir);
        let cp = Arc::clone(&counter_path);
        handles.push(thread::spawn(move || {
            for _ in 0..10 {
                let _guard = ExclusiveFileLock::lock_blocking(&d, "counter.bin", false).unwrap();
                let cur: u64 = std::fs::read_to_string(&*cp)
                    .unwrap()
                    .trim()
                    .parse()
                    .unwrap();
                std::fs::write(&*cp, (cur + 1).to_string()).unwrap();
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let final_val: u64 = std::fs::read_to_string(&*counter_path)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert_eq!(final_val, 80);
    let _ = std::fs::remove_dir_all(&*dir);
}

#[test]
fn test_part_file_guard_cleans_up_on_drop_and_error() {
    let dir = temp_dir("part-drop");
    let target = dir.join("model.safetensors");
    let other_part = dir.join("model.safetensors.99999.99.part");
    std::fs::write(&other_part, b"other-caller").unwrap();

    let part_path = {
        let guard = PartFileGuard::new(&target);
        let p = guard.path().to_path_buf();
        assert_ne!(p, target);
        assert!(
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|s| s.starts_with("model.safetensors.") && s.ends_with(".part")),
            "part path should be scoped: {}",
            p.display()
        );
        std::fs::write(&p, b"partial-bytes").unwrap();
        assert!(p.exists());
        p
    };

    assert!(
        !part_path.exists(),
        "uncommitted PartFileGuard must delete its own .part on drop"
    );
    assert!(
        other_part.exists(),
        "dropping one PartFileGuard must never delete another caller's .part"
    );
    assert!(!target.exists());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn test_part_file_guard_commit_renames_atomically_and_leaves_no_part() {
    let dir = temp_dir("part-commit");
    let target = dir.join("model.safetensors");

    let part_path = {
        let mut guard = PartFileGuard::new(&target);
        let p = guard.path().to_path_buf();
        std::fs::write(&p, b"complete-weights").unwrap();
        guard.commit_rename(&target).unwrap();
        p
    };

    assert!(!part_path.exists());
    assert_eq!(std::fs::read(&target).unwrap(), b"complete-weights");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn test_sweep_orphaned_parts_removes_legacy_and_stale_scoped_parts_only_for_target_artifact() {
    let dir = temp_dir("part-sweep");
    let legacy = dir.join("model.safetensors.part");
    let stale_scoped = dir.join("model.safetensors.9999.0.part");
    let other_artifact = dir.join("tokenizer.json.1234.0.part");
    let target_file = dir.join("model.safetensors");
    let lock_file = ExclusiveFileLock::lock_path_for(&dir, "model.safetensors");

    std::fs::write(&legacy, b"old").unwrap();
    std::fs::write(&stale_scoped, b"old2").unwrap();
    std::fs::write(&other_artifact, b"keep-me").unwrap();
    std::fs::write(&target_file, b"keep-target").unwrap();
    std::fs::write(&lock_file, b"").unwrap();

    let removed = sweep_orphaned_parts(&dir, "model.safetensors", Duration::ZERO);
    assert_eq!(removed, 2);
    assert!(!legacy.exists());
    assert!(!stale_scoped.exists());
    assert!(
        other_artifact.exists(),
        "must not touch other artifact .part"
    );
    assert!(target_file.exists(), "must not touch final target file");
    assert!(lock_file.exists(), "must not touch lockfile");

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn test_sanitize_lock_name_windows_safe_paths() {
    let sanitized = ExclusiveFileLock::sanitize_name("sub/dir\\model:v1?.safetensors");
    assert!(!sanitized.contains('/'));
    assert!(!sanitized.contains('\\'));
    assert!(!sanitized.contains(':'));
    assert!(!sanitized.contains('?'));
    assert!(!sanitized.is_empty());

    let p = ExclusiveFileLock::lock_path_for(Path::new("/tmp/cache"), "model.safetensors");
    assert_eq!(
        p.file_name().and_then(|n| n.to_str()),
        Some(".harmony-lock.model.safetensors.lock")
    );
}
