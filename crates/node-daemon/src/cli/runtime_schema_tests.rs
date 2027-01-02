use super::*;

#[test]
fn precedence_matrix_cli_beats_env_beats_toml_beats_auto() {
    let toml_raw = r#"
vram_budget_mb = 4096
moe_cpu_repack = "off"
moe_vram_policy = "legacy"
prefill_chunk_size = 32
gpu_keepalive = "auto"
calibrate_startup = false
ram_page_cache_reserve_mb = 2048
"#;
    let toml_val: toml::Value = toml::from_str(toml_raw).expect("parse toml");
    let table = toml_val.as_table().expect("table");

    // 1. Auto defaults when nothing is set.
    let (auto_cfg, auto_src) = RuntimeTuningSchema::resolve(
        &RuntimeTuningOverrides::default(),
        &MapEnvLookup::new(),
        None,
        &ValidationContext::default(),
    )
    .expect("auto resolve");
    assert_eq!(auto_cfg, RuntimeTuningSchema::default());
    assert_eq!(auto_src.vram_budget_mb, ValueSource::Auto);
    assert_eq!(auto_src.moe_cpu_repack, ValueSource::Auto);
    assert_eq!(auto_src.moe_vram_policy, ValueSource::Auto);
    assert_eq!(auto_src.prefill_chunk_size, ValueSource::Auto);
    assert_eq!(auto_src.gpu_keepalive, ValueSource::Auto);
    assert_eq!(auto_src.calibrate_startup, ValueSource::Auto);
    assert_eq!(auto_src.ram_page_cache_reserve_mb, ValueSource::Auto);

    // 2. worker.toml beats auto.
    let (toml_cfg, toml_src) = RuntimeTuningSchema::resolve(
        &RuntimeTuningOverrides::default(),
        &MapEnvLookup::new(),
        Some(table),
        &ValidationContext::default(),
    )
    .expect("toml resolve");
    assert_eq!(toml_cfg.vram_budget_mb, Some(4096));
    assert_eq!(toml_cfg.moe_cpu_repack, CpuRepackMode::Off);
    assert_eq!(toml_cfg.moe_vram_policy, MoeVramPolicyKind::Legacy);
    assert_eq!(toml_cfg.prefill_chunk_size, Some(32));
    assert_eq!(toml_cfg.gpu_keepalive, GpuKeepaliveMode::Auto);
    assert!(!toml_cfg.calibrate_startup);
    assert_eq!(toml_cfg.ram_page_cache_reserve_mb, Some(2048));
    assert_eq!(toml_src.vram_budget_mb, ValueSource::WorkerToml);
    assert_eq!(toml_src.gpu_keepalive, ValueSource::WorkerToml);

    // 3. Env beats worker.toml.
    let env = MapEnvLookup::new()
        .with("HARMONY_VRAM_BUDGET_MB", "4600")
        .with("HARMONY_MOE_CPU_REPACK", "on")
        .with("HARMONY_MOE_VRAM_POLICY", "adaptive")
        .with("HARMONY_PREFILL_CHUNK_SIZE", "64")
        .with("HARMONY_GPU_KEEPALIVE", "on")
        .with("HARMONY_CALIBRATE_STARTUP", "true")
        .with("HARMONY_RAM_PAGE_CACHE_RESERVE_MB", "3072");
    let (env_cfg, env_src) = RuntimeTuningSchema::resolve(
        &RuntimeTuningOverrides::default(),
        &env,
        Some(table),
        &ValidationContext::default(),
    )
    .expect("env resolve");
    assert_eq!(env_cfg.vram_budget_mb, Some(4600));
    assert_eq!(env_cfg.moe_cpu_repack, CpuRepackMode::Force);
    assert_eq!(env_cfg.moe_vram_policy, MoeVramPolicyKind::Adaptive);
    assert_eq!(env_cfg.prefill_chunk_size, Some(64));
    assert_eq!(env_cfg.gpu_keepalive, GpuKeepaliveMode::On);
    assert!(env_cfg.calibrate_startup);
    assert_eq!(env_cfg.ram_page_cache_reserve_mb, Some(3072));
    assert_eq!(env_src.vram_budget_mb, ValueSource::Env);
    assert_eq!(env_src.moe_cpu_repack, ValueSource::Env);
    assert_eq!(env_src.calibrate_startup, ValueSource::Env);

    // 4. CLI beats env and worker.toml.
    let cli = RuntimeTuningOverrides {
        vram_budget_mb: Some(5000),
        moe_cpu_repack: Some(CpuRepackMode::Auto),
        moe_vram_policy: Some(MoeVramPolicyKind::Legacy),
        prefill_chunk_size: Some(128),
        gpu_keepalive: Some(GpuKeepaliveMode::Off),
        calibrate_startup: Some(false),
        ram_page_cache_reserve_mb: Some(4096),
    };
    let (cli_cfg, cli_src) =
        RuntimeTuningSchema::resolve(&cli, &env, Some(table), &ValidationContext::default())
            .expect("cli resolve");
    assert_eq!(cli_cfg.vram_budget_mb, Some(5000));
    assert_eq!(cli_cfg.moe_cpu_repack, CpuRepackMode::Auto);
    assert_eq!(cli_cfg.moe_vram_policy, MoeVramPolicyKind::Legacy);
    assert_eq!(cli_cfg.prefill_chunk_size, Some(128));
    assert_eq!(cli_cfg.gpu_keepalive, GpuKeepaliveMode::Off);
    assert!(!cli_cfg.calibrate_startup);
    assert_eq!(cli_cfg.ram_page_cache_reserve_mb, Some(4096));
    assert_eq!(cli_src.vram_budget_mb, ValueSource::Cli);
    assert_eq!(cli_src.moe_cpu_repack, ValueSource::Cli);
    assert_eq!(cli_src.moe_vram_policy, ValueSource::Cli);
    assert_eq!(cli_src.prefill_chunk_size, ValueSource::Cli);
    assert_eq!(cli_src.gpu_keepalive, ValueSource::Cli);
    assert_eq!(cli_src.calibrate_startup, ValueSource::Cli);
    assert_eq!(cli_src.ram_page_cache_reserve_mb, ValueSource::Cli);
}

#[test]
fn validation_rejects_zero_chunk_size_negative_reserves_and_contradictory_bounds() {
    let err_chunk = RuntimeTuningSchema {
        prefill_chunk_size: Some(0),
        ..Default::default()
    }
    .validate(&ValidationContext::default())
    .unwrap_err();
    assert_eq!(err_chunk, RuntimeSchemaError::ZeroPrefillChunkSize);

    let err_vram = RuntimeTuningSchema {
        vram_budget_mb: Some(0),
        ..Default::default()
    }
    .validate(&ValidationContext::default())
    .unwrap_err();
    assert_eq!(err_vram, RuntimeSchemaError::ZeroVramBudgetMb);

    let err_headroom = RuntimeTuningSchema {
        vram_budget_mb: Some(512),
        ..Default::default()
    }
    .validate(&ValidationContext {
        vram_headroom_mb: Some(512),
        ..Default::default()
    })
    .unwrap_err();
    assert!(matches!(
        err_headroom,
        RuntimeSchemaError::ContradictoryBounds { .. }
    ));

    let err_no_mmap = RuntimeTuningSchema {
        ram_page_cache_reserve_mb: Some(2048),
        ..Default::default()
    }
    .validate(&ValidationContext {
        no_mmap: true,
        ..Default::default()
    })
    .unwrap_err();
    assert!(matches!(
        err_no_mmap,
        RuntimeSchemaError::ContradictoryBounds { .. }
    ));

    let err_ram_exceeds = RuntimeTuningSchema {
        ram_page_cache_reserve_mb: Some(8192),
        ..Default::default()
    }
    .validate(&ValidationContext {
        contribute_ram_gb: Some(4.0),
        ..Default::default()
    })
    .unwrap_err();
    assert!(matches!(
        err_ram_exceeds,
        RuntimeSchemaError::ContradictoryBounds { .. }
    ));

    // Negative reserve via env or worker.toml
    let neg_env = MapEnvLookup::new().with("HARMONY_RAM_PAGE_CACHE_RESERVE_MB", "-512");
    let err_neg_env = RuntimeTuningSchema::resolve(
        &RuntimeTuningOverrides::default(),
        &neg_env,
        None,
        &ValidationContext::default(),
    )
    .unwrap_err();
    assert!(matches!(
        err_neg_env,
        RuntimeSchemaError::NegativeReserve { .. }
    ));

    let neg_toml: toml::Value =
        toml::from_str("ram_page_cache_reserve_mb = -1024\n").expect("toml");
    let err_neg_toml = RuntimeTuningSchema::resolve(
        &RuntimeTuningOverrides::default(),
        &MapEnvLookup::new(),
        Some(neg_toml.as_table().unwrap()),
        &ValidationContext::default(),
    )
    .unwrap_err();
    assert!(matches!(
        err_neg_toml,
        RuntimeSchemaError::NegativeReserve { .. }
    ));
}

#[test]
fn invalid_env_and_toml_values_return_structured_errors() {
    let bad_env = MapEnvLookup::new().with("HARMONY_GPU_KEEPALIVE", "turbo");
    let err_env = RuntimeTuningSchema::resolve(
        &RuntimeTuningOverrides::default(),
        &bad_env,
        None,
        &ValidationContext::default(),
    )
    .unwrap_err();
    assert!(matches!(
        err_env,
        RuntimeSchemaError::InvalidEnvValue { ref var, .. } if var == "HARMONY_GPU_KEEPALIVE"
    ));

    let bad_toml: toml::Value = toml::from_str("moe_vram_policy = \"bogus\"\n").expect("toml");
    let err_toml = RuntimeTuningSchema::resolve(
        &RuntimeTuningOverrides::default(),
        &MapEnvLookup::new(),
        Some(bad_toml.as_table().unwrap()),
        &ValidationContext::default(),
    )
    .unwrap_err();
    assert!(matches!(
        err_toml,
        RuntimeSchemaError::InvalidTomlValue { ref key, .. } if key == "moe_vram_policy"
    ));
}

#[test]
fn parsers_handle_valid_and_invalid_inputs() {
    assert_eq!(
        parse_moe_vram_policy("adaptive").unwrap(),
        MoeVramPolicyKind::Adaptive
    );
    assert_eq!(
        parse_moe_vram_policy("legacy").unwrap(),
        MoeVramPolicyKind::Legacy
    );
    assert!(parse_moe_vram_policy("invalid").is_err());

    assert_eq!(parse_gpu_keepalive("off").unwrap(), GpuKeepaliveMode::Off);
    assert_eq!(parse_gpu_keepalive("auto").unwrap(), GpuKeepaliveMode::Auto);
    assert_eq!(parse_gpu_keepalive("on").unwrap(), GpuKeepaliveMode::On);
    assert!(parse_gpu_keepalive("high").is_err());

    assert_eq!(parse_prefill_chunk_size("64").unwrap(), 64);
    assert!(parse_prefill_chunk_size("0").is_err());
    assert!(parse_prefill_chunk_size("-1").is_err());

    assert!(parse_bool_flag("true").unwrap());
    assert!(parse_bool_flag("1").unwrap());
    assert!(!parse_bool_flag("false").unwrap());
    assert!(!parse_bool_flag("0").unwrap());
    assert!(parse_bool_flag("maybe").is_err());
}

#[test]
fn env_and_toml_type_and_range_errors_are_structured() {
    let bad_num_env = MapEnvLookup::new().with("HARMONY_VRAM_BUDGET_MB", "not_a_number");
    assert!(matches!(
        RuntimeTuningSchema::resolve(
            &RuntimeTuningOverrides::default(),
            &bad_num_env,
            None,
            &ValidationContext::default(),
        )
        .unwrap_err(),
        RuntimeSchemaError::InvalidEnvValue { ref var, .. } if var == "HARMONY_VRAM_BUDGET_MB"
    ));

    for (raw_toml, expected_key) in [
        ("vram_budget_mb = \"4096\"\n", "vram_budget_mb"),
        ("vram_budget_mb = 9999999999999\n", "vram_budget_mb"),
        ("gpu_keepalive = 123\n", "gpu_keepalive"),
        ("calibrate_startup = \"yes\"\n", "calibrate_startup"),
    ] {
        let parsed: toml::Value = toml::from_str(raw_toml).expect("toml");
        let err = RuntimeTuningSchema::resolve(
            &RuntimeTuningOverrides::default(),
            &MapEnvLookup::new(),
            Some(parsed.as_table().unwrap()),
            &ValidationContext::default(),
        )
        .unwrap_err();
        assert!(
            matches!(err, RuntimeSchemaError::InvalidTomlValue { ref key, .. } if key == expected_key),
            "unexpected error for {raw_toml}: {err:?}"
        );
    }
}
