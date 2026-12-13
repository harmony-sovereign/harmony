//! Workspace governance and open-core licensing verification suite.

use std::fs;
use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn read_non_empty(path: &Path) -> String {
    assert!(
        path.is_file(),
        "expected governance file to exist: {}",
        path.display()
    );
    let content = fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
    assert!(
        !content.trim().is_empty(),
        "governance file must not be empty: {}",
        path.display()
    );
    content
}

#[test]
fn test_open_core_license_and_governance_files_exist() {
    let root = workspace_root();

    let license = read_non_empty(&root.join("LICENSE"));
    assert!(
        license.contains("AGPL-3.0-only")
            && license.contains("LICENSE-AGPL")
            && license.contains("COMMERCIAL.md")
            && license.contains("CLA.md"),
        "LICENSE must document the AGPL-3.0-only + Commercial dual license, LICENSE-AGPL, COMMERCIAL.md, and CLA.md"
    );

    let agpl = read_non_empty(&root.join("LICENSE-AGPL"));
    assert!(
        agpl.contains("GNU AFFERO GENERAL PUBLIC LICENSE") && agpl.contains("Version 3"),
        "LICENSE-AGPL must contain GNU AGPLv3 header"
    );

    let cla = read_non_empty(&root.join("CLA.md"));
    assert!(
        cla.contains("Contributor License Agreement")
            && cla.contains("Individual")
            && cla.contains("Corporate"),
        "CLA.md must cover Individual and Corporate Contributor License Agreement terms"
    );

    let commercial = read_non_empty(&root.join("COMMERCIAL.md"));
    assert!(
        commercial.contains("Commercial")
            && commercial.to_ascii_lowercase().contains("sla")
            && commercial.to_ascii_lowercase().contains("air-gapped"),
        "COMMERCIAL.md must document enterprise commercial licensing, SLA/support, and air-gapped bundles"
    );
}

#[test]
fn test_sdk_packages_declare_apache_2_0_matching_license_apache() {
    let root = workspace_root();
    let _ = read_non_empty(&root.join("sdks/LICENSE-APACHE"));

    let pyproject = read_non_empty(&root.join("sdks/python/pyproject.toml"));
    assert!(
        pyproject.contains("license = { text = \"Apache-2.0\" }"),
        "sdks/python/pyproject.toml must declare Apache-2.0"
    );
    assert!(
        !pyproject.contains("AGPL-3.0"),
        "sdks/python/pyproject.toml must not declare AGPL-3.0"
    );

    let ts_pkg = read_non_empty(&root.join("sdks/typescript/package.json"));
    assert!(
        ts_pkg.contains("\"license\": \"Apache-2.0\""),
        "sdks/typescript/package.json must declare Apache-2.0"
    );

    let mcp_pkg = read_non_empty(&root.join("sdks/mcp-server/package.json"));
    assert!(
        mcp_pkg.contains("\"license\": \"Apache-2.0\""),
        "sdks/mcp-server/package.json must declare Apache-2.0"
    );
}

#[test]
fn test_launch_docs_and_issue_templates_exist_and_are_non_empty() {
    let root = workspace_root();
    let _ = read_non_empty(&root.join("README.md"));
    let _ = read_non_empty(&root.join("SECURITY.md"));
    let _ = read_non_empty(&root.join("CONTRIBUTING.md"));
    let _ = read_non_empty(&root.join("docs/CLI.md"));
    let _ = read_non_empty(&root.join("docs/ARCHITECTURE.md"));
    for template in [
        "config.yml",
        "bug_report.yml",
        "hardware_report.yml",
        "feature_request.yml",
    ] {
        let _ = read_non_empty(&root.join(".github/ISSUE_TEMPLATE").join(template));
    }
}
