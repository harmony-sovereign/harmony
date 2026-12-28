//! Unit tests for MoE CLI/env flag parsing and validation (`M7.5`).

use super::*;
use crate::cli::tests::EnvGuard;
use crate::cli::{CliArgs, Config};
use clap::Parser;

fn parse(args: &[&str]) -> Result<CliArgs, clap::Error> {
    let mut full = vec!["harmony"];
    full.extend_from_slice(args);
    CliArgs::try_parse_from(full)
}

#[test]
fn moe_parsers_validate_bounds_and_reject_invalid_values() {
    assert_eq!(parse_moe_split_mode("auto").unwrap(), MoeSplitMode::Auto);
    assert_eq!(parse_moe_split_mode("layer").unwrap(), MoeSplitMode::Layer);
    assert_eq!(
        parse_moe_split_mode("role-aware").unwrap(),
        MoeSplitMode::RoleAware
    );
    assert!(parse_moe_split_mode("invalid").is_err());

    assert_eq!(parse_moe_cpu_repack("off").unwrap(), CpuRepackMode::Off);
    assert_eq!(parse_moe_cpu_repack("auto").unwrap(), CpuRepackMode::Auto);
    assert_eq!(parse_moe_cpu_repack("force").unwrap(), CpuRepackMode::Force);
    assert!(parse_moe_cpu_repack("bogus").is_err());

    assert_eq!(parse_moe_expert_replicas("1").unwrap(), 1);
    assert_eq!(parse_moe_expert_replicas("16").unwrap(), 16);
    assert!(parse_moe_expert_replicas("0").is_err());
    assert!(parse_moe_expert_replicas("17").is_err());
    assert!(parse_moe_expert_replicas("abc").is_err());

    assert!((parse_moe_activation_decay("0.25").unwrap() - 0.25).abs() < 1e-12);
    assert!((parse_moe_activation_decay("1.0").unwrap() - 1.0).abs() < 1e-12);
    assert!(parse_moe_activation_decay("0.0").is_err());
    assert!(parse_moe_activation_decay("-0.1").is_err());
    assert!(parse_moe_activation_decay("1.1").is_err());
    assert!(parse_moe_activation_decay("NaN").is_err());
    assert!(parse_moe_activation_decay("inf").is_err());

    assert_eq!(parse_moe_max_migration_mb("1").unwrap(), 1);
    assert_eq!(parse_moe_max_migration_mb("512").unwrap(), 512);
    assert!(parse_moe_max_migration_mb("0").is_err());
    assert!(parse_moe_max_migration_mb(&u64::MAX.to_string()).is_err());
    assert!(parse_moe_max_migration_mb("nope").is_err());
}

#[test]
fn moe_cli_and_env_precedence_and_secret_redaction_work() {
    let _env = EnvGuard::acquire();
    for var in [
        "HARMONY_MOE_SPLIT_MODE",
        "HARMONY_MOE_CPU_REPACK",
        "HARMONY_MOE_EXPERT_REPLICAS",
        "HARMONY_MOE_ACTIVATION_DECAY",
        "HARMONY_MOE_MAX_MIGRATION_MB",
    ] {
        std::env::remove_var(var);
    }

    let def_cfg: Config = parse(&["contribute"]).unwrap().into();
    assert_eq!(def_cfg.moe, MoeCliConfig::default());
    assert_eq!(def_cfg.moe.to_placement_policy().max_replicas, 2);
    assert_eq!(
        def_cfg
            .moe
            .to_migration_config()
            .unwrap()
            .max_migration_bytes_per_window,
        512 * 1024 * 1024
    );

    std::env::set_var("HARMONY_MOE_SPLIT_MODE", "layer");
    std::env::set_var("HARMONY_MOE_CPU_REPACK", "off");
    std::env::set_var("HARMONY_MOE_EXPERT_REPLICAS", "4");
    std::env::set_var("HARMONY_MOE_ACTIVATION_DECAY", "0.5");
    std::env::set_var("HARMONY_MOE_MAX_MIGRATION_MB", "256");

    let env_cfg: Config = parse(&["contribute"]).unwrap().into();
    assert_eq!(env_cfg.moe.split_mode, MoeSplitMode::Layer);
    assert_eq!(env_cfg.moe.cpu_repack, CpuRepackMode::Off);
    assert_eq!(env_cfg.moe.expert_replicas, 4);
    assert!((env_cfg.moe.activation_decay - 0.5).abs() < 1e-12);
    assert_eq!(env_cfg.moe.max_migration_mb, 256);

    // CLI overrides env
    let cli_cfg: Config = parse(&[
        "--moe-split-mode",
        "role-aware",
        "--moe-cpu-repack",
        "force",
        "--moe-expert-replicas",
        "3",
        "--moe-activation-decay",
        "0.75",
        "--moe-max-migration-mb",
        "1024",
        "--api-key",
        "super-secret-api-key",
        "contribute",
    ])
    .unwrap()
    .into();
    assert_eq!(cli_cfg.moe.split_mode, MoeSplitMode::RoleAware);
    assert_eq!(cli_cfg.moe.cpu_repack, CpuRepackMode::Force);
    assert_eq!(cli_cfg.moe.expert_replicas, 3);
    assert!((cli_cfg.moe.activation_decay - 0.75).abs() < 1e-12);
    assert_eq!(cli_cfg.moe.max_migration_mb, 1024);

    let dbg = format!("{cli_cfg:?}");
    assert!(!dbg.contains("super-secret-api-key"));
    assert!(dbg.contains("[REDACTED]"));

    // Invalid env falls back to defaults cleanly
    std::env::set_var("HARMONY_MOE_SPLIT_MODE", "bad");
    std::env::set_var("HARMONY_MOE_EXPERT_REPLICAS", "0");
    std::env::set_var("HARMONY_MOE_ACTIVATION_DECAY", "");
    let fallback_cfg: Config = parse(&["contribute"]).unwrap().into();
    assert_eq!(fallback_cfg.moe.split_mode, MoeSplitMode::Auto);
    assert_eq!(fallback_cfg.moe.expert_replicas, 2);
    assert!((fallback_cfg.moe.activation_decay - DEFAULT_ACTIVATION_DECAY).abs() < 1e-12);

    for var in [
        "HARMONY_MOE_SPLIT_MODE",
        "HARMONY_MOE_CPU_REPACK",
        "HARMONY_MOE_EXPERT_REPLICAS",
        "HARMONY_MOE_ACTIVATION_DECAY",
        "HARMONY_MOE_MAX_MIGRATION_MB",
    ] {
        std::env::remove_var(var);
    }

    // Invalid CLI flags rejected
    assert!(parse(&["--moe-expert-replicas", "0", "contribute"]).is_err());
    assert!(parse(&["--moe-expert-replicas", "17", "contribute"]).is_err());
    assert!(parse(&["--moe-activation-decay", "0.0", "contribute"]).is_err());
    assert!(parse(&["--moe-max-migration-mb", "0", "contribute"]).is_err());

    // Overflow in max_migration_bytes
    let overflow_cfg = MoeCliConfig {
        max_migration_mb: u64::MAX,
        ..MoeCliConfig::default()
    };
    assert!(overflow_cfg.to_migration_config().is_err());
}
