//! Phase 5 drop-in examples and CI/Release GitHub Actions workflow verification.

use std::fs;
use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn must_read(path: &Path) -> String {
    assert!(
        path.is_file(),
        "expected Phase 5 deliverable to exist: {}",
        path.display()
    );
    fs::read_to_string(path).unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()))
}

#[test]
fn test_examples_and_github_workflows_exist_and_align() {
    let root = workspace_root();

    let py_example = must_read(&root.join("examples/openai-python/main.py"));
    assert!(
        py_example.contains("http://localhost:8000/v1")
            && py_example.contains("stream=True")
            && py_example.contains("HarmonySovereignClient"),
        "examples/openai-python/main.py must demonstrate streaming OpenAI chat + harmony RAG"
    );

    let ts_example = must_read(&root.join("examples/openai-typescript/index.ts"));
    assert!(
        ts_example.contains("http://localhost:8000/v1")
            && ts_example.contains("HarmonySovereignClient")
            && ts_example.contains("verifyLine"),
        "examples/openai-typescript/index.ts must demonstrate OpenAI chat + @harmony-sovereign/sdk receipt verification"
    );

    let open_webui = must_read(&root.join("examples/open-webui/docker-compose.override.yml"));
    assert!(
        open_webui.contains("open-webui")
            && open_webui.contains("OPENAI_API_BASE_URL=http://gateway:8000/v1"),
        "examples/open-webui/docker-compose.override.yml must configure OPENAI_API_BASE_URL=http://gateway:8000/v1"
    );

    let litellm = must_read(&root.join("examples/litellm/config.yaml"));
    assert!(
        litellm.contains("harmony/")
            && litellm.contains("http://gateway:8000/v1")
            && litellm.contains("fallbacks"),
        "examples/litellm/config.yaml must route harmony/* to http://gateway:8000/v1 with fallbacks"
    );

    let ci = must_read(&root.join(".github/workflows/ci.yml"));
    for required in [
        "pull_request",
        "cargo test --workspace",
        "cargo clippy --workspace",
        "pnpm --dir sdks/typescript test",
        "pnpm --dir sdks/mcp-server test",
        "pytest",
        "mypy --strict",
        "docker compose config --quiet",
    ] {
        assert!(
            ci.contains(required),
            ".github/workflows/ci.yml missing `{required}`"
        );
    }

    let release = must_read(&root.join(".github/workflows/release.yml"));
    for required in [
        "v*",
        "linux-x86_64",
        "linux-arm64",
        "windows-x86_64",
        "macos-arm64",
        "cuda",
        "SHA256SUMS.txt",
        "ghcr.io/harmony-sovereign/harmony",
        "@harmony-sovereign/sdk",
        "@harmony-sovereign/mcp-server",
        "harmony-node",
    ] {
        assert!(
            release.contains(required),
            ".github/workflows/release.yml missing `{required}`"
        );
    }
}
