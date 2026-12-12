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
