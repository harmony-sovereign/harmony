use super::*;

struct MockCustomProvider {
    id: &'static str,
}

impl ModelSourceProvider for MockCustomProvider {
    fn id(&self) -> &'static str {
        self.id
    }

    fn display_name(&self) -> &'static str {
        "Acme Mirror"
    }

    fn base_url(&self) -> &str {
        "https://models.acme.internal"
    }

    fn trust_tier(&self) -> TrustTier {
        TrustTier::LocalFilesystem
    }

    fn build_repo_url(&self, repo_id: &str) -> String {
        format!("{}/{}", self.base_url(), repo_id)
    }

    fn cli_source_args(&self, repo_id: &str) -> Vec<String> {
        vec!["--candle-model".into(), format!("./models/{repo_id}")]
    }
}

#[test]
fn test_provider_registry_enables_only_huggingface_by_default() {
    let registry = ProviderRegistry::default();
    assert_eq!(registry.enabled_ids(), vec!["huggingface".to_string()]);
    assert!(registry.is_enabled("huggingface"));
    assert!(!registry.is_enabled("ollama"));
    assert!(!registry.is_enabled("local-mirror"));
    assert!(!registry.is_enabled("nvidia-ngc"));

    let hf = registry
        .get_enabled("huggingface")
        .expect("huggingface must be enabled by default");
    assert_eq!(hf.trust_tier(), TrustTier::VerifiedOfficial);
    assert_eq!(hf.trust_tier().badge_label(), "Verified Official");
    assert_eq!(
        hf.build_repo_url("Qwen/Qwen2.5-Coder-7B-Instruct"),
        "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct"
    );
    assert_eq!(
        hf.cli_source_args("Qwen/Qwen2.5-Coder-7B-Instruct"),
        vec![
            "--hf-model".to_string(),
            "Qwen/Qwen2.5-Coder-7B-Instruct".to_string()
        ]
    );
}

#[test]
fn test_provider_registry_opt_in_and_custom_provider_allowlist() {
    let mut registry = ProviderRegistry::default();
    registry.register_provider(Arc::new(MockCustomProvider { id: "acme-mirror" }), false);
    assert!(!registry.is_enabled("acme-mirror"));

    registry.register_provider(Arc::new(MockCustomProvider { id: "acme-mirror" }), true);
    assert!(registry.is_enabled("acme-mirror"));

    let opted_in = ProviderRegistry::with_trusted_providers(["huggingface", "ollama"])
        .expect("known providers should succeed");
    assert_eq!(
        opted_in.enabled_ids(),
        vec!["huggingface".to_string(), "ollama".to_string()]
    );
    assert!(opted_in.is_enabled("ollama"));
    assert!(!opted_in.is_enabled("nvidia-ngc"));

    let err = match ProviderRegistry::with_trusted_providers(["huggingface", "untrusted-hub"]) {
        Ok(_) => panic!("unknown provider should be rejected"),
        Err(err) => err,
    };
    assert!(err.to_string().contains("untrusted-hub"));

    let empty = ProviderRegistry::with_trusted_providers::<[&str; 0], &str>([])
        .expect("empty provider list should succeed");
    assert!(empty.enabled_ids().is_empty());
    assert!(!empty.is_enabled("huggingface"));
}
