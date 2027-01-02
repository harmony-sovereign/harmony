//! Unit tests for build metadata formatting, `--print-config`, and fail-closed redaction.

use super::*;
use crate::cli::{CliArgs, HARMONY_BACKENDS, HARMONY_GIT_SHA, HARMONY_VERSION_BANNER};
use clap::{CommandFactory, Parser};

#[test]
fn version_banner_contains_pkg_version_sha_and_cpu_backend() {
    assert!(HARMONY_VERSION_BANNER.contains(env!("CARGO_PKG_VERSION")));
    assert!(!HARMONY_GIT_SHA.trim().is_empty());
    assert!(HARMONY_VERSION_BANNER.contains(HARMONY_GIT_SHA));
    assert!(HARMONY_BACKENDS.contains("cpu"));
    assert!(HARMONY_VERSION_BANNER.contains("backends:"));

    let rendered = CliArgs::command().render_version().to_string();
    assert!(rendered.contains("harmony"));
    assert!(rendered.contains(env!("CARGO_PKG_VERSION")));
    assert!(rendered.contains(HARMONY_GIT_SHA));
    assert!(rendered.contains("cpu"));
}

#[test]
fn print_config_redacts_all_secrets_and_join_token_and_formats_layers_and_revision() {
    let join_uri = format!(
        "swarm://{}@192.168.0.10:7777?token=supersecretclustervalue1234",
        "a".repeat(64)
    );
    let args = CliArgs::try_parse_from([
        "harmony",
        "--join",
        &join_uri,
        "--api-key",
        "supersecretapikey9876",
        "--hf-model",
        "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "--layers",
        "0-13",
        "--print-config",
        "contribute",
    ])
    .expect("parse cli args");
    assert!(args.print_config);
    assert!(!args.is_bare_invocation());

    let cfg = Config::from(args);
    let out = format_effective_config(&cfg);

    // Zero plaintext secret substrings may appear anywhere.
    assert!(!out.contains("supersecretclustervalue1234"));
    assert!(!out.contains("supersecretapikey9876"));
    assert!(out.contains("?token=••••••••1234"));
    assert!(out.contains("api_key:               ••••••••9876"));
    assert!(out.contains("cluster_secret:        ••••••••1234"));

    // Unpinned revision & dual layer representation.
    assert!(out.contains("<none> (UNPINNED)"));
    assert!(out.contains("0-13 (layers 0..=12)"));
    assert!(out.contains("role:                  contribute"));
    assert!(out.contains("planner_objective:     latency"));
    assert!(out.contains("backends:"));
}

#[test]
fn redact_swarm_uri_handles_short_and_malformed_tokens_fail_closed() {
    assert_eq!(redact_secret_value(Some("abcd")), "<redacted>");
    assert_eq!(redact_secret_value(Some("abc")), "<redacted>");
    assert_eq!(redact_secret_value(None), "<none>");
    assert_eq!(
        redact_swarm_uri("swarm://p@10.0.0.1:7777?token=tiny"),
        "swarm://p@10.0.0.1:7777?token=<redacted>"
    );
    assert_eq!(
        redact_swarm_uri("swarm://p@10.0.0.1:7777?token=abcdef123456&sig=sigsecret9999"),
        "swarm://p@10.0.0.1:7777?token=••••••••3456&sig=••••••••9999"
    );
    assert_eq!(
        redact_swarm_uri("swarm://p@10.0.0.1:7777?malformed"),
        "swarm://p@10.0.0.1:7777?token=<redacted>"
    );
}

#[test]
fn pinned_hf_revision_requires_40_lowercase_hex_chars() {
    assert!(is_pinned_hf_revision(Some(
        "0123456789abcdef0123456789abcdef01234567"
    )));
    assert!(!is_pinned_hf_revision(Some("main")));
    assert!(!is_pinned_hf_revision(Some(
        "0123456789ABCDEF0123456789abcdef01234567"
    )));
    assert!(!is_pinned_hf_revision(None));
}

#[test]
fn print_config_includes_runtime_tuning_fields_and_redacts_secrets() {
    let args = CliArgs::try_parse_from([
        "harmony",
        "--api-key",
        "supersecretapikey9876",
        "--vram-budget-mb",
        "4674",
        "--moe-cpu-repack",
        "on",
        "--moe-vram-policy",
        "legacy",
        "--prefill-chunk-size",
        "64",
        "--gpu-keepalive",
        "auto",
        "--calibrate-startup",
        "false",
        "--ram-page-cache-reserve-mb",
        "3072",
        "--print-config",
        "contribute",
    ])
    .expect("parse cli args");

    let cfg = Config::from_cli_with_worker_toml(args).expect("resolve config");
    let out = format_effective_config(&cfg);

    assert!(!out.contains("supersecretapikey9876"));
    assert!(out.contains("api_key:               ••••••••9876"));
    assert!(out.contains("vram_budget_mb:        4674 MB"));
    assert!(out.contains("ram_page_cache_reserve_mb: 3072 MB"));
    assert!(out.contains("moe_cpu_repack:        Force"));
    assert!(out.contains("moe_vram_policy:       legacy"));
    assert!(out.contains("prefill_chunk_size:    64"));
    assert!(out.contains("gpu_keepalive:         auto"));
    assert!(out.contains("calibrate_startup:     false"));
}
