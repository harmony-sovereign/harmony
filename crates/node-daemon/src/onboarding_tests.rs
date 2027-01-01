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
        advanced_tuning: None,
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

#[tokio::test]
async fn test_setup_wizard_cancel_eof_and_validation_errors() {
    let dir = temp_test_dir("setup_errors");
    let dir_str = dir.to_string_lossy().to_string();
    let args = parse_cli(&["--data-dir", &dir_str, "--no-lan-discovery", "setup"]);

    let mut cancel_in = Cursor::new(b"3\nn\n".to_vec());
    let mut cancel_out = Vec::new();
    let (saved, _) =
        run_setup_wizard_with_probe(&args, false, false, &mut cancel_in, &mut cancel_out)
            .await
            .unwrap();
    assert!(saved.is_none());
    assert!(load_node_profile(&dir).unwrap().is_none());

    let mut eof_in = Cursor::new(Vec::<u8>::new());
    assert!(
        run_setup_wizard_with_probe(&args, false, false, &mut eof_in, &mut Vec::new())
            .await
            .is_err()
    );
    assert!(load_node_profile(&dir).unwrap().is_none());

    let mut bad_w = Cursor::new(b"invalid\n".to_vec());
    assert!(
        run_setup_wizard_with_probe(&args, false, false, &mut bad_w, &mut Vec::new())
            .await
            .is_err()
    );
    let mut bad_confirm = Cursor::new(b"4\nmaybe\n".to_vec());
    assert!(
        run_setup_wizard_with_probe(&args, false, false, &mut bad_confirm, &mut Vec::new())
            .await
            .is_err()
    );

    let bad_cases: &[&[u8]] = &[
        b"1\n9\n",
        b"1\n1\n\n-1\n",
        b"1\n1\n\n\n-1\n",
        b"1\n1\n\n\n\n0\n",
        b"1\n1\n\n\n\n\nauto\n0\n",
        b"1\n1\n\n\n\n\nauto\n1024\n999\n",
    ];
    for case in bad_cases {
        let mut inp = Cursor::new(case.to_vec());
        assert!(
            run_setup_wizard_with_probe(&args, true, false, &mut inp, &mut Vec::new())
                .await
                .is_err()
        );
    }

    let mut default_in = Cursor::new(b"\n\n\n\n\n\n\n\n\n".to_vec());
    let (saved_det, _) = run_setup_wizard(&args, true, &mut default_in, &mut Vec::new())
        .await
        .unwrap();
    assert!(saved_det.is_some());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_apply_saved_profile_to_config_layers_and_providers() {
    let dir = temp_test_dir("apply_cfg");
    let dir_str = dir.to_string_lossy().to_string();

    let mut bare_cfg: Config = parse_cli(&["--data-dir", &dir_str, "serve"]).into();
    assert!(inherit_saved_profile(&mut bare_cfg).unwrap().is_none());

    let mut profile = NodeProfile {
        schema_version: 1,
        updated_at_unix_ms: 1_700_000_000_000,
        workload: WorkloadKind::Coding,
        preset: ResourcePreset::Balanced,
        selected_model_id: "qwen2.5-coder-7b".into(),
        provider_id: "ollama".into(),
        repo_id: "qwen2.5-coder:7b".into(),
        contribute_ram_gb: 6.0,
        contribute_vram_gb: 2.0,
        rayon_num_threads: 4,
        layers: Some("auto".into()),
        rag_max_context_tokens: 2560,
        max_knowledge_gb: 5.0,
        trusted_providers: vec!["ollama".into()],
        advanced_tuning: None,
        api_token: None,
        cluster_secret: None,
        credentials_revealed: None,
    };

    let mut cfg1: Config = parse_cli(&["--data-dir", &dir_str, "contribute"]).into();
    apply_saved_profile_to_config(&mut cfg1, &profile);
    assert!(cfg1.auto_assign_layers);
    assert_eq!(
        cfg1.local_runtime_url.as_deref(),
        Some("http://127.0.0.1:11434")
    );
    assert_eq!(cfg1.draft_model.as_deref(), Some("qwen2.5-coder:7b"));

    profile.provider_id = "huggingface".into();
    profile.repo_id = "Qwen/Qwen2.5-Coder-7B-Instruct".into();
    profile.layers = Some("0-14".into());
    let mut cfg2: Config = parse_cli(&["--data-dir", &dir_str, "contribute"]).into();
    apply_saved_profile_to_config(&mut cfg2, &profile);
    assert_eq!(cfg2.layers, Some((0, 14)));
    assert_eq!(
        cfg2.hf_model.as_deref(),
        Some("Qwen/Qwen2.5-Coder-7B-Instruct")
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_scan_table_report_air_gap_and_defaults() {
    let dir = temp_test_dir("scan_table");
    let dir_str = dir.to_string_lossy().to_string();
    let defaults = ScanCommandOpts::default();
    assert!(!defaults.json);
    assert!(!defaults.apply);

    // Table output with Serve command + air-gapped sanitization
    let args = parse_cli(&[
        "--data-dir",
        &dir_str,
        "--air-gapped",
        "--trusted-providers",
        "huggingface,local-mirror",
        "serve",
        "--http-listen-addr",
        "127.0.0.1:9090",
    ]);
    let opts = ScanCommandOpts {
        workload: WorkloadKind::General,
        preset: ResourcePreset::Light,
        json: false,
        apply: false,
        probe_hardware: false,
        lan_discovery_timeout: Duration::ZERO,
    };
    let mut out = Vec::new();
    let mut rec = run_scan_command(&args, opts, &mut out).await.unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(text.contains("Detected Hardware & LAN Mesh"));
    assert!(text.contains("Recommended Node Profile"));

    rec.scan
        .local_host
        .gpus
        .push(crate::orchestrator::scanner::ScannedGpu {
            vendor: "NVIDIA".into(),
            name: "RTX 4090".into(),
            vram_total_mb: 24576,
            vram_free_mb: 24000,
            usable_vram_mb: 23650,
            display_reserve_mb: 350,
            unified_memory: false,
        });
    rec.scan
        .mesh
        .uncovered_gaps
        .push(protocol::LayerRange { start: 0, end: 14 });
    let mut catalog = crate::orchestrator::model_catalog::builtin_model_catalog();
    let mut gated_rec = rec.clone();
    if let Some(m) = gated_rec.recommended_models.first_mut() {
        m.requires_hf_token = true;
    } else {
        let bp = catalog.remove(0);
        gated_rec
            .recommended_models
            .push(crate::orchestrator::scanner::ModelRecommendation {
                model_id: bp.id,
                display_name: bp.display_name,
                provider_id: bp.provider_id,
                provider_badge: "Hugging Face".into(),
                trust_tier: crate::orchestrator::model_providers::TrustTier::VerifiedOfficial,
                repo_id: bp.repo_id,
                repo_url: "https://huggingface.co/test".into(),
                spdx_license: bp.spdx_license,
                architecture: bp.architecture,
                execution_mode: bp.execution_mode,
                total_layers: bp.total_layers,
                weight_gb: bp.weight_gb,
                requires_hf_token: true,
                fits_cluster: true,
                nodes_per_replica: 1,
                available_replicas: 1,
                replica_tier_label: "1 Replica".into(),
                estimated_tok_per_sec_band: "30-70 tok/s".into(),
                summary: "test".into(),
                strengths: vec![],
                node_commands: vec![],
                replica_node_commands: vec![],
            });
    }
    let mut table_out = Vec::new();
    format_scan_report(
        &gated_rec,
        Some(&dir.join("node-profile.json")),
        &mut table_out,
    )
    .unwrap();
    let table_str = String::from_utf8(table_out).unwrap();
    assert!(table_str.contains("RTX 4090"));
    assert!(table_str.contains("0-14"));
    assert!(table_str.contains("HF_TOKEN Required"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_onboarding_air_gapped_and_parse_errors() {
    let dir = temp_test_dir("airgap_parse");
    let dir_str = dir.to_string_lossy().to_string();

    // Air-gapped scan --apply with no local models fails pick_model_index
    let air_args = parse_cli(&["--data-dir", &dir_str, "--air-gapped", "scan"]);
    let err = run_scan_command(
        &air_args,
        ScanCommandOpts {
            apply: true,
            probe_hardware: false,
            lan_discovery_timeout: Duration::ZERO,
            ..Default::default()
        },
        &mut Vec::new(),
    )
    .await;
    assert!(err.is_err());

    // Detailed mode non-numeric parse errors & air-gapped simple mode
    let mut air_simple_in = Cursor::new(b"1\nn\n".to_vec());
    let (saved, _) =
        run_setup_wizard_with_probe(&air_args, false, false, &mut air_simple_in, &mut Vec::new())
            .await
            .unwrap();
    assert!(saved.is_none());

    let args = parse_cli(&["--data-dir", &dir_str, "--no-lan-discovery", "setup"]);
    let non_numeric_cases: &[&[u8]] = &[
        b"1\n1\n\nabc\n",
        b"1\n1\n\n\nabc\n",
        b"1\n1\n\n\n\nabc\n",
        b"1\n1\n\n\n\n\nauto\nabc\n",
        b"1\n1\n\n\n\n\nauto\n1024\nabc\n",
    ];
    for case in non_numeric_cases {
        let mut inp = Cursor::new(case.to_vec());
        assert!(
            run_setup_wizard_with_probe(&args, true, false, &mut inp, &mut Vec::new())
                .await
                .is_err()
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
