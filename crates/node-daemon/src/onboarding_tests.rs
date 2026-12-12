//! Tests for Phase 2 CLI onboarding (`scan`, `setup`) and profile inheritance.

use super::*;
use crate::cli::{CliArgs, Config};
use crate::orchestrator::default_gpu_vram_pledge_gb;
use crate::orchestrator::model_catalog::WorkloadKind;
use crate::orchestrator::scanner::{
    load_node_profile, save_node_profile, NodeProfile, ResourcePreset, SetupRecommendation,
};
use crate::profiler::{GpuInfo, GpuVendor, HardwareProfile};
use clap::Parser;
use std::io::Cursor;
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn temp_test_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "harmony_onboarding_{tag}_{}_{}",
        std::process::id(),
        nanos
    ));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn parse_cli(args: &[&str]) -> CliArgs {
    CliArgs::try_parse_from(std::iter::once("harmony").chain(args.iter().copied())).unwrap()
}

#[tokio::test]
async fn test_scan_json_and_apply_persists_node_profile() {
    let dir = temp_test_dir("scan_apply");
    let dir_str = dir.to_string_lossy().to_string();
    let args = parse_cli(&[
        "--data-dir",
        &dir_str,
        "--no-lan-discovery",
        "scan",
        "--workload",
        "security",
        "--json",
        "--apply",
    ]);
    let opts = ScanCommandOpts {
        workload: WorkloadKind::Security,
        preset: ResourcePreset::Balanced,
        json: true,
        apply: true,
        probe_hardware: false,
        lan_discovery_timeout: Duration::ZERO,
    };
    let mut out = Vec::new();
    let rec = run_scan_command(&args, opts, &mut out).await.unwrap();
    let parsed: SetupRecommendation = serde_json::from_slice(&out).unwrap();
    assert!(parsed.is_configured);
    assert_eq!(parsed.workload, WorkloadKind::Security);
    assert_eq!(rec.workload, WorkloadKind::Security);

    let saved = load_node_profile(&dir)
        .unwrap()
        .expect("node-profile.json should exist");
    assert_eq!(saved.workload, WorkloadKind::Security);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_setup_wizard_simple_mode_two_prompts_saves_profile() {
    let dir = temp_test_dir("setup_simple");
    let dir_str = dir.to_string_lossy().to_string();
    let args = parse_cli(&["--data-dir", &dir_str, "--no-lan-discovery", "setup"]);

    let mut input = Cursor::new(b"1\n\n".to_vec());
    let mut output = Vec::new();
    let (saved_opt, rec) =
        run_setup_wizard_with_probe(&args, false, false, &mut input, &mut output)
            .await
            .unwrap();

    let saved = saved_opt.expect("profile should be saved");
    assert_eq!(saved.workload, WorkloadKind::Coding);
    assert!(
        saved.repo_id.starts_with("Qwen/Qwen2.5-Coder-"),
        "expected Qwen2.5-Coder repo, got {}",
        saved.repo_id
    );
    assert!(rec.is_configured);

    let reloaded = load_node_profile(&dir).unwrap().expect("saved file");
    assert_eq!(reloaded.repo_id, saved.repo_id);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_setup_wizard_pressing_d_transitions_to_detailed_mode() {
    let dir = temp_test_dir("setup_detailed");
    let dir_str = dir.to_string_lossy().to_string();
    let args = parse_cli(&["--data-dir", &dir_str, "--no-lan-discovery", "setup"]);

    let transcript = b"2\nd\n3\nhuggingface\n12.0\n6.0\n4\n0-16\n2048\n1\n";
    let mut input = Cursor::new(transcript.to_vec());
    let mut output = Vec::new();
    let (saved_opt, _rec) =
        run_setup_wizard_with_probe(&args, false, false, &mut input, &mut output)
            .await
            .unwrap();

    let saved = saved_opt.expect("profile should be saved");
    assert_eq!(saved.workload, WorkloadKind::Security);
    assert_eq!(saved.preset, ResourcePreset::Dedicated);
    assert_eq!(saved.trusted_providers, vec!["huggingface".to_string()]);
    assert!((saved.contribute_ram_gb - 12.0).abs() < 1e-6);
    assert!((saved.contribute_vram_gb - 6.0).abs() < 1e-6);
    assert_eq!(saved.rayon_num_threads, 4);
    assert_eq!(saved.layers.as_deref(), Some("0-16"));
    assert_eq!(saved.rag_max_context_tokens, 2048);

    let reloaded = load_node_profile(&dir).unwrap().expect("saved file");
    assert_eq!(reloaded, saved);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_profile_inheritance_and_explicit_cli_flag_precedence() {
    let _env = crate::cli::tests::EnvGuard::acquire();
    let dir = temp_test_dir("profile_inherit");
    let dir_str = dir.to_string_lossy().to_string();
    let profile = NodeProfile {
        schema_version: 1,
        updated_at_unix_ms: 1_700_000_000_000,
        workload: WorkloadKind::Security,
        preset: ResourcePreset::Balanced,
        selected_model_id: "foundation-sec-8b".to_string(),
        provider_id: "huggingface".to_string(),
        repo_id: "fdtn-ai/Foundation-Sec-8B-Instruct".to_string(),
        contribute_ram_gb: 10.0,
        contribute_vram_gb: 4.0,
        rayon_num_threads: 4,
        layers: Some("auto".to_string()),
        rag_max_context_tokens: 3072,
        max_knowledge_gb: 5.0,
        trusted_providers: vec!["huggingface".to_string()],
        api_token: None,
        cluster_secret: None,
        credentials_revealed: None,
    };
    save_node_profile(&dir, &profile).unwrap();

    for subcmd in ["contribute", "serve"] {
        let mut cfg: Config = parse_cli(&["--data-dir", &dir_str, subcmd]).into();
        inherit_saved_profile(&mut cfg).unwrap();
        assert_eq!(cfg.contribute_ram_gb, Some(10.0));
        assert_eq!(cfg.contribute_vram_gb, Some(4.0));
        assert_eq!(cfg.rag_max_context_tokens, 3072);
    }

    let mut overridden: Config = parse_cli(&[
        "--data-dir",
        &dir_str,
        "--contribute-ram-gb",
        "6.0",
        "--rag-max-context-tokens",
        "1200",
        "serve",
    ])
    .into();
    inherit_saved_profile(&mut overridden).unwrap();
    assert_eq!(overridden.contribute_ram_gb, Some(6.0));
    assert_eq!(overridden.contribute_vram_gb, Some(4.0));
    assert_eq!(overridden.rag_max_context_tokens, 1200);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_default_gpu_vram_pledge_gb_reserves_350mb_when_cuda_or_metal_compiled() {
    let hw_8gb = HardwareProfile {
        total_ram_mb: 32_768,
        available_ram_mb: 16_384,
        cpu_cores: 8,
        gpus: vec![GpuInfo {
            vendor: GpuVendor::Nvidia,
            name: "RTX 4070".to_string(),
            vram_total_mb: 8192,
            vram_free_mb: 8192,
            unified_memory: false,
        }],
        runtimes: Vec::new(),
    };
    assert_eq!(default_gpu_vram_pledge_gb(&hw_8gb, true), Some(7.0));
    assert_eq!(default_gpu_vram_pledge_gb(&hw_8gb, false), None);

    let hw_small = HardwareProfile {
        gpus: vec![GpuInfo {
            vendor: GpuVendor::Nvidia,
            name: "Tiny GPU".to_string(),
            vram_total_mb: 2048,
            vram_free_mb: 1200,
            unified_memory: false,
        }],
        ..hw_8gb
    };
    assert_eq!(default_gpu_vram_pledge_gb(&hw_small, true), None);
}
