use super::*;
use crate::cli::print_config::format_effective_config;
use clap::Parser;
use std::sync::Mutex;

static ENV_LOCK: Mutex<()> = Mutex::new(());

fn write_temp_toml(name: &str, body: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("harmony_worker_toml_tests");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(name);
    std::fs::write(&path, body).expect("write temp toml");
    path
}

#[test]
fn worker_toml_precedence_cli_over_env_over_toml_over_defaults() {
    let _guard = ENV_LOCK.lock().unwrap();
    let path = write_temp_toml(
        "precedence.toml",
        r#"
hf_model = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
layers = "0-13"
contribute_vram_gb = 4.0
expected_peers = 3
plan_debounce_ms = 2500
rebalance_on_join = true
"#,
    );

    // 1. TOML overrides defaults when CLI & env are absent.
    std::env::remove_var("HARMONY_HF_MODEL");
    std::env::remove_var("HARMONY_LAYERS");
    std::env::remove_var("HARMONY_CONTRIBUTE_VRAM_GB");
    let args =
        CliArgs::try_parse_from(["harmony", "--config", path.to_str().unwrap(), "contribute"])
            .unwrap();
    let cfg = Config::from_cli_with_worker_toml(args).unwrap();
    assert_eq!(
        cfg.hf_model.as_deref(),
        Some("Qwen/Qwen2.5-Coder-1.5B-Instruct")
    );
    assert_eq!(cfg.layers, Some((0, 13)));
    assert_eq!(cfg.contribute_vram_gb, Some(4.0));
    assert_eq!(cfg.expected_peers, Some(3));
    assert_eq!(cfg.plan_debounce_ms, 2500);
    assert!(cfg.rebalance_on_join);

    // 2. Env overrides TOML.
    std::env::set_var("HARMONY_HF_MODEL", "Qwen/EnvModel");
    std::env::set_var("HARMONY_CONTRIBUTE_VRAM_GB", "6.0");
    let args_env =
        CliArgs::try_parse_from(["harmony", "--config", path.to_str().unwrap(), "contribute"])
            .unwrap();
    let cfg_env = Config::from_cli_with_worker_toml(args_env).unwrap();
    assert_eq!(cfg_env.hf_model.as_deref(), Some("Qwen/EnvModel"));
    assert_eq!(cfg_env.contribute_vram_gb, Some(6.0));
    assert_eq!(cfg_env.layers, Some((0, 13)));

    // 3. CLI overrides both Env and TOML.
    let args_cli = CliArgs::try_parse_from([
        "harmony",
        "--config",
        path.to_str().unwrap(),
        "--hf-model",
        "Qwen/CliModel",
        "--layers",
        "auto",
        "--contribute-vram-gb",
        "8",
        "contribute",
    ])
    .unwrap();
    let cfg_cli = Config::from_cli_with_worker_toml(args_cli).unwrap();
    std::env::remove_var("HARMONY_HF_MODEL");
    std::env::remove_var("HARMONY_CONTRIBUTE_VRAM_GB");
    assert_eq!(cfg_cli.hf_model.as_deref(), Some("Qwen/CliModel"));
    assert_eq!(cfg_cli.layers, None);
    assert!(cfg_cli.auto_assign_layers);
    assert_eq!(cfg_cli.contribute_vram_gb, Some(8.0));
}

#[test]
fn worker_toml_rejects_unknown_keys_and_plaintext_secrets_and_redacts_print_config() {
    let bad_key = write_temp_toml("bad_key.toml", "bogus_typo_key = 123\n");
    let err = parse_worker_toml("bogus_typo_key = 123\n", &bad_key).unwrap_err();
    assert!(err.to_string().contains("bogus_typo_key"));

    let bad_secret = write_temp_toml("bad_secret.toml", "cluster_secret = \"hunter2\"\n");
    let err_sec = parse_worker_toml("cluster_secret = \"hunter2\"\n", &bad_secret).unwrap_err();
    assert!(err_sec.to_string().contains("cluster_secret_file"));

    let valid = write_temp_toml(
        "valid_print.toml",
        "hf_model = \"Qwen/Qwen2.5-Coder-1.5B-Instruct\"\nlayers = \"auto\"\n",
    );
    let args = CliArgs::try_parse_from([
        "harmony",
        "--config",
        valid.to_str().unwrap(),
        "--join",
        "swarm://peer1@192.168.0.10:7777?token=supersecretvalue9999",
        "contribute",
    ])
    .unwrap();
    let cfg = Config::from_cli_with_worker_toml(args).unwrap();
    let printed = format_effective_config(&cfg);
    assert!(printed.contains("config_file:"));
    assert!(printed.contains("valid_print.toml"));
    assert!(!printed.contains("supersecretvalue9999"));
}

#[test]
fn worker_toml_planner_objective_precedence() {
    let _guard = ENV_LOCK.lock().unwrap();
    let path = write_temp_toml("objective.toml", "planner_objective = \"capacity\"\n");
    std::env::remove_var("HARMONY_PLANNER_OBJECTIVE");
    let args =
        CliArgs::try_parse_from(["harmony", "--config", path.to_str().unwrap(), "serve"]).unwrap();
    let cfg = Config::from_cli_with_worker_toml(args).unwrap();
    assert_eq!(
        cfg.planner_objective,
        protocol::AllocationObjective::Capacity
    );

    std::env::set_var("HARMONY_PLANNER_OBJECTIVE", "throughput");
    let args_env =
        CliArgs::try_parse_from(["harmony", "--config", path.to_str().unwrap(), "serve"]).unwrap();
    let cfg_env = Config::from_cli_with_worker_toml(args_env).unwrap();
    assert_eq!(
        cfg_env.planner_objective,
        protocol::AllocationObjective::Throughput
    );

    let args_cli = CliArgs::try_parse_from([
        "harmony",
        "--config",
        path.to_str().unwrap(),
        "--planner-objective",
        "latency",
        "serve",
    ])
    .unwrap();
    let cfg_cli = Config::from_cli_with_worker_toml(args_cli).unwrap();
    std::env::remove_var("HARMONY_PLANNER_OBJECTIVE");
    assert_eq!(
        cfg_cli.planner_objective,
        protocol::AllocationObjective::Latency
    );
}
