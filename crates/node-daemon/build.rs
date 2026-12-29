//! Build script embedding Git SHA, compiled compute backends, target triple,
//! and build profile into `node-daemon` / `harmony` at compile time.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn non_empty_env(key: &str) -> Option<String> {
    env::var(key)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn git_output(repo_root: Option<&Path>, args: &[&str]) -> Option<String> {
    let mut cmd = Command::new("git");
    if let Some(root) = repo_root {
        cmd.current_dir(root);
    }
    let out = cmd.args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

fn find_git_dir(start: &Path) -> Option<(PathBuf, PathBuf)> {
    let mut cur = Some(start);
    while let Some(dir) = cur {
        let dot_git = dir.join(".git");
        if dot_git.is_dir() {
            return Some((dir.to_path_buf(), dot_git));
        }
        if dot_git.is_file() {
            if let Ok(contents) = std::fs::read_to_string(&dot_git) {
                if let Some(rel) = contents.trim().strip_prefix("gitdir:") {
                    let rel_path = Path::new(rel.trim());
                    let resolved = if rel_path.is_absolute() {
                        rel_path.to_path_buf()
                    } else {
                        dir.join(rel_path)
                    };
                    if resolved.is_dir() {
                        return Some((dir.to_path_buf(), resolved));
                    }
                }
            }
        }
        cur = dir.parent();
    }
    None
}

fn emit_git_rerun_hints(git_dir: &Path) {
    let head = git_dir.join("HEAD");
    if head.is_file() {
        println!("cargo::rerun-if-changed={}", head.display());
        if let Ok(contents) = std::fs::read_to_string(&head) {
            if let Some(ref_rel) = contents.trim().strip_prefix("ref:") {
                let ref_path = git_dir.join(ref_rel.trim());
                if ref_path.exists() {
                    println!("cargo::rerun-if-changed={}", ref_path.display());
                }
            }
        }
    }
    let packed = git_dir.join("packed-refs");
    if packed.is_file() {
        println!("cargo::rerun-if-changed={}", packed.display());
    }
}

fn compiled_backends() -> String {
    let mut backends = Vec::new();
    if env::var_os("CARGO_FEATURE_CUDA").is_some() {
        backends.push("cuda");
    }
    if env::var_os("CARGO_FEATURE_METAL").is_some() {
        backends.push("metal");
    }
    if env::var_os("CARGO_FEATURE_LLAMA_CPP").is_some() {
        backends.push("llama-cpp");
    }
    if env::var_os("CARGO_FEATURE_MKL").is_some() {
        backends.push("mkl");
    }
    if env::var_os("CARGO_FEATURE_ACCELERATE").is_some() {
        backends.push("accelerate");
    }
    backends.push("cpu");
    backends.join(",")
}

fn main() {
    println!("cargo::rerun-if-env-changed=HARMONY_GIT_SHA");
    println!("cargo::rerun-if-env-changed=HARMONY_GIT_SHA_FULL");

    let manifest_dir = env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let git_info = find_git_dir(&manifest_dir);
    let repo_root = git_info.as_ref().map(|(root, _)| root.as_path());
    if let Some((_, ref git_dir)) = git_info {
        emit_git_rerun_hints(git_dir);
    }

    let git_sha = non_empty_env("HARMONY_GIT_SHA").unwrap_or_else(|| {
        match git_output(repo_root, &["rev-parse", "--short=12", "HEAD"]) {
            Some(mut sha) => {
                let is_dirty = git_output(repo_root, &["status", "--porcelain"]).is_some();
                if is_dirty {
                    sha.push_str("-dirty");
                }
                sha
            }
            None => "unknown".to_string(),
        }
    });

    let git_sha_full = non_empty_env("HARMONY_GIT_SHA_FULL")
        .or_else(|| git_output(repo_root, &["rev-parse", "HEAD"]))
        .unwrap_or_else(|| "unknown".to_string());

    let backends = compiled_backends();
    let profile = non_empty_env("PROFILE").unwrap_or_else(|| "unknown".to_string());
    let target = non_empty_env("TARGET").unwrap_or_else(|| "unknown".to_string());

    println!("cargo::rustc-env=HARMONY_GIT_SHA={git_sha}");
    println!("cargo::rustc-env=HARMONY_GIT_SHA_FULL={git_sha_full}");
    println!("cargo::rustc-env=HARMONY_BACKENDS={backends}");
    println!("cargo::rustc-env=HARMONY_BUILD_PROFILE={profile}");
    println!("cargo::rustc-env=HARMONY_TARGET={target}");
}
