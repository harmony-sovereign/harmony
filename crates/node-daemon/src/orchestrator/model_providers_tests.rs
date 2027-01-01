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

#[test]
fn test_provider_url_security_and_ssrf_protections() {
    // Empty/missing host/control chars
    assert!(validate_provider_url("", false).is_err());
    assert!(validate_provider_url("https://", false).is_err());
    assert!(validate_provider_url("https://huggingface.co", false).is_ok());
    assert!(validate_provider_url("https://catalog.ngc.nvidia.com/v1", false).is_ok());

    // Remote providers must enforce HTTPS (no HTTP downgrade, no file://, no javascript:).
    assert!(validate_provider_url("http://huggingface.co", false).is_err());
    assert!(validate_provider_url("file:///etc/passwd", false).is_err());
    assert!(validate_provider_url("javascript:alert(1)", false).is_err());
    assert!(validate_provider_url("ftp://example.com/model", false).is_err());

    // Embedded credentials and control chars / CRLF must always be rejected.
    assert!(validate_provider_url("https://user:pass@huggingface.co", false).is_err());
    assert!(validate_provider_url("https://huggingface.co\r\nX-Inject: 1", false).is_err());
    assert!(validate_provider_url("http://127.0.0.1:11434\n", true).is_err());

    // SSRF blocklist: cloud metadata, unspecified, multicast must be rejected even for local mirrors.
    assert!(validate_provider_url("http://169.254.169.254/latest/meta-data", true).is_err());
    assert!(validate_provider_url("https://169.254.169.254/latest/meta-data", false).is_err());
    assert!(
        validate_provider_url("http://metadata.google.internal/computeMetadata", true).is_err()
    );
    assert!(validate_provider_url("http://0.0.0.0:8080", true).is_err());
    assert!(validate_provider_url("http://[::]:8080", true).is_err());
    assert!(validate_provider_url("http://[fe80::1]:8080", true).is_err());
    assert!(validate_provider_url("http://[ff02::1]:8080", true).is_err());
    assert!(validate_provider_url("http://[::ffff:169.254.169.254]:8080", true).is_err());
    assert!(validate_provider_url("http://224.0.0.1:8080", true).is_err());

    // Loopback / RFC1918 allowed ONLY when allow_private_network is true.
    assert!(validate_provider_url("https://127.0.0.1:8443", false).is_err());
    assert!(validate_provider_url("https://[::1]:8443", false).is_err());
    assert!(validate_provider_url("https://[fc00::1]:8443", false).is_err());
    assert!(validate_provider_url("https://localhost:8443", false).is_err());
    assert!(validate_provider_url("https://10.0.0.5:8443", false).is_err());
    assert!(validate_provider_url("https://192.168.1.50:8443", false).is_err());
    assert!(validate_provider_url("http://127.0.0.1:11434", true).is_ok());
    assert!(validate_provider_url("http://[::1]:11434", true).is_ok());
    assert!(validate_provider_url("http://localhost:11434", true).is_ok());
    assert!(validate_provider_url("http://192.168.1.50:8080", true).is_ok());
    assert!(validate_provider_url("http://10.0.0.5:8080", true).is_ok());
}

#[test]
fn test_local_mirror_path_traversal_and_symlink_rejection() {
    assert!(validate_local_mirror_path(std::path::Path::new("")).is_err());
    assert!(validate_local_mirror_path(std::path::Path::new("./models")).is_ok());
    assert!(validate_local_mirror_path(std::path::Path::new("../escape/models")).is_err());
    assert!(validate_local_mirror_path(std::path::Path::new("models/../../etc/passwd")).is_err());
    assert!(validate_local_mirror_path(std::path::Path::new("models\0evil")).is_err());

    #[cfg(unix)]
    {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("harmony-prov-sym-{nanos}"));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let target = dir.join("real-models");
        std::fs::create_dir_all(&target).expect("create target");
        let link = dir.join("symlink-models");
        std::os::unix::fs::symlink(&target, &link).expect("create symlink");
        assert!(validate_local_mirror_path(&link).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn test_builtin_providers_and_empty_registry_methods() {
    let empty = ProviderRegistry::empty();
    assert!(empty.enabled_ids().is_empty());
    assert!(empty.get_enabled("huggingface").is_none());

    let reg = ProviderRegistry::with_trusted_providers([
        "huggingface",
        "local-mirror",
        "ollama",
        "nvidia-ngc",
    ])
    .expect("all builtin providers valid");

    let hf = reg.get_enabled("huggingface").expect("huggingface");
    assert_eq!(hf.base_url(), "https://huggingface.co");
    assert_eq!(hf.display_name(), "Hugging Face");

    let local = reg.get_enabled("local-mirror").expect("local-mirror");
    assert_eq!(local.display_name(), "Local / Air-Gapped Mirror");
    assert_eq!(local.trust_tier(), TrustTier::LocalFilesystem);
    assert_eq!(local.trust_tier().badge_label(), "Local Mirror");
    assert!(local.build_repo_url("qwen-7b").ends_with("/qwen-7b"));
    assert_eq!(local.cli_source_args("qwen-7b")[0], "--candle-model");

    let lm = LocalMirrorProvider::default();
    assert!(lm.is_local_filesystem());
    assert_eq!(lm.base_url(), "./models");

    let ollama = reg.get_enabled("ollama").expect("ollama");
    assert_eq!(ollama.display_name(), "Ollama");
    assert_eq!(ollama.base_url(), "http://127.0.0.1:11434");
    assert_eq!(ollama.trust_tier(), TrustTier::CommunityRuntime);
    assert_eq!(ollama.trust_tier().badge_label(), "Local Runtime");
    assert_eq!(
        ollama.build_repo_url("qwen2.5-coder:7b"),
        "https://ollama.com/library/qwen2.5-coder:7b"
    );
    assert_eq!(
        ollama.cli_source_args("qwen2.5-coder:7b"),
        vec![
            "--local-runtime-url".to_string(),
            "http://127.0.0.1:11434".to_string(),
            "--draft-model".to_string(),
            "qwen2.5-coder:7b".to_string()
        ]
    );

    let ngc = reg.get_enabled("nvidia-ngc").expect("nvidia-ngc");
    assert_eq!(ngc.display_name(), "NVIDIA NGC");
    assert_eq!(ngc.base_url(), "https://catalog.ngc.nvidia.com");
    assert_eq!(ngc.trust_tier(), TrustTier::EnterpriseCurated);
    assert_eq!(ngc.trust_tier().badge_label(), "Enterprise Curated");
    assert_eq!(
        ngc.build_repo_url("llama3-8b"),
        "https://catalog.ngc.nvidia.com/orgs/nvidia/models/llama3-8b"
    );
    assert_eq!(
        ngc.cli_source_args("llama3-8b"),
        vec!["--candle-model".to_string(), "llama3-8b".to_string()]
    );
}
