use super::*;

#[test]
fn test_catalog_coding_surfaces_qwen_coder_zero_auth_apache_first() {
    let catalog = builtin_model_catalog();
    let registry = ProviderRegistry::default();
    let ranked =
        rank_blueprints_for_cluster(&catalog, &registry, WorkloadKind::Coding, 8.0, 8.0, 1);
    assert!(!ranked.is_empty());
    let (top, fit, _) = &ranked[0];
    assert!(fit.fits_cluster);
    assert!(top.repo_id.starts_with("Qwen/Qwen2.5-Coder-"));
    assert_eq!(top.spdx_license, "Apache-2.0");
    assert!(!top.requires_hf_token);
    assert!(
        ranked
            .iter()
            .all(|(bp, _, _)| bp.provider_id == "huggingface")
    );
}

#[test]
fn test_catalog_security_surfaces_foundation_sec_8b_first_when_fitting() {
    let catalog = builtin_model_catalog();
    let registry = ProviderRegistry::default();

    let ranked_16gb =
        rank_blueprints_for_cluster(&catalog, &registry, WorkloadKind::Security, 8.0, 16.0, 2);
    assert_eq!(
        ranked_16gb[0].0.repo_id,
        "fdtn-ai/Foundation-Sec-8B-Instruct"
    );
    assert_eq!(ranked_16gb[0].0.spdx_license, "Apache-2.0");
    assert_eq!(ranked_16gb[0].0.architecture, ModelArchitecture::Llama);
    assert_eq!(ranked_16gb[0].0.total_layers, 32);

    let foundation_idx = ranked_16gb
        .iter()
        .position(|(bp, _, _)| bp.id == "foundation-sec-8b")
        .expect("foundation-sec-8b present");
    let llama70b_idx = ranked_16gb
        .iter()
        .position(|(bp, _, _)| bp.id == "llama-3.3-70b")
        .expect("llama-3.3-70b present");
    assert!(foundation_idx < llama70b_idx);

    let ranked_small =
        rank_blueprints_for_cluster(&catalog, &registry, WorkloadKind::Security, 4.0, 4.0, 1);
    assert_eq!(ranked_small[0].0.repo_id, "Qwen/Qwen2.5-3B-Instruct");
    assert!(ranked_small[0].1.fits_cluster);
}
