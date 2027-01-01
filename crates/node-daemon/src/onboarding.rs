//! CLI onboarding workflows (`scan`, `setup`) and `node-profile.json` inheritance.

use crate::cli::{parse_layer_spec, CliArgs, CliCommand, Config, LayerSpec};
use crate::orchestrator::model_catalog::WorkloadKind;
use crate::orchestrator::model_providers::ProviderRegistry;
use crate::orchestrator::scanner::{
    load_node_profile, propose_setup, resolve_data_dir, save_node_profile, EnvironmentScan,
    NodeProfile, ResourcePreset, ScanOptions, SetupRecommendation, SwarmScanner,
    NODE_PROFILE_FILENAME,
};
use anyhow::{bail, Context, Result};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Options controlling non-interactive `harmony scan` execution.
#[derive(Debug, Clone, Copy)]
pub struct ScanCommandOpts {
    pub workload: WorkloadKind,
    pub preset: ResourcePreset,
    pub json: bool,
    pub apply: bool,
    pub probe_hardware: bool,
    pub lan_discovery_timeout: Duration,
}

impl Default for ScanCommandOpts {
    fn default() -> Self {
        Self {
            workload: WorkloadKind::AllRounder,
            preset: ResourcePreset::Balanced,
            json: false,
            apply: false,
            probe_hardware: true,
            lan_discovery_timeout: Duration::from_millis(800),
        }
    }
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

fn build_scan_options(args: &CliArgs, probe_hardware: bool, lan_timeout: Duration) -> ScanOptions {
    let http_listen_addr = match &args.command {
        Some(CliCommand::Serve { http_listen_addr }) => http_listen_addr.clone(),
        _ => "127.0.0.1:8787".to_string(),
    };
    let cluster_secret = args
        .cluster_secret
        .clone()
        .or_else(|| std::env::var("HARMONY_CLUSTER_SECRET").ok())
        .filter(|s| !s.trim().is_empty());
    ScanOptions {
        data_dir: resolve_data_dir(args.data_dir.as_deref()),
        lan_discovery_timeout: if args.no_lan_discovery || args.effective_air_gapped() {
            Duration::ZERO
        } else {
            lan_timeout
        },
        lan_discovery_port: 7778,
        bootstrap_peers: args.bootstrap_peers.clone(),
        cluster_secret,
        http_listen_addr,
        quic_listen_addr: args.listen_addr.clone(),
        probe_hardware,
    }
}

fn pick_model_index(rec: &SetupRecommendation, requested_idx: Option<usize>) -> Result<usize> {
    if rec.recommended_models.is_empty() {
        bail!("no verified models matched the enabled trusted providers");
    }
    if let Some(idx) = requested_idx {
        if idx < rec.recommended_models.len() {
            return Ok(idx);
        }
        bail!(
            "model selection {} is out of range (1..={})",
            idx + 1,
            rec.recommended_models.len()
        );
    }
    Ok(rec
        .recommended_models
        .iter()
        .position(|m| m.fits_cluster)
        .unwrap_or(0))
}

fn build_profile_from_rec(
    rec: &SetupRecommendation,
    model_idx: usize,
    trusted_providers: Vec<String>,
    layers_override: Option<Option<String>>,
) -> Result<NodeProfile> {
    let model = rec
        .recommended_models
        .get(model_idx)
        .context("selected model index out of bounds")?;
    let layers = match layers_override {
        Some(explicit) => explicit,
        None => (rec.suggested_layers != "none").then(|| rec.suggested_layers.clone()),
    };
    Ok(NodeProfile {
        schema_version: 1,
        updated_at_unix_ms: now_unix_ms(),
        workload: rec.workload,
        preset: rec.preset,
        selected_model_id: model.model_id.clone(),
        provider_id: model.provider_id.clone(),
        repo_id: model.repo_id.clone(),
        contribute_ram_gb: rec.contribute_ram_gb,
        contribute_vram_gb: rec.contribute_vram_gb,
        rayon_num_threads: rec.rayon_num_threads,
        layers,
        rag_max_context_tokens: rec.rag_max_context_tokens,
        max_knowledge_gb: rec.max_knowledge_gb,
        trusted_providers,
        advanced_tuning: None,
        api_token: None,
        cluster_secret: None,
        credentials_revealed: None,
    })
}

/// Run `harmony scan` and emit either JSON or a formatted 4-section hardware/model report.
pub async fn run_scan_command(
    args: &CliArgs,
    opts: ScanCommandOpts,
    out: &mut dyn Write,
) -> Result<SetupRecommendation> {
    let trusted_providers = if args.effective_air_gapped() {
        crate::cli::config::sanitize_air_gapped_providers(&args.trusted_providers)
    } else {
        args.trusted_providers.clone()
    };
    let registry = ProviderRegistry::with_trusted_providers(&trusted_providers)?;
    let scan_opts = build_scan_options(args, opts.probe_hardware, opts.lan_discovery_timeout);
    let active_profile = load_node_profile(&scan_opts.data_dir)?;
    let scan = SwarmScanner::scan_environment(&scan_opts).await;
    let mut rec = propose_setup(
        &scan,
        &registry,
        opts.workload,
        opts.preset,
        active_profile,
        &scan_opts.http_listen_addr,
    );

    let mut saved_path: Option<PathBuf> = None;
    if opts.apply {
        let idx = pick_model_index(&rec, None)?;
        let profile = build_profile_from_rec(&rec, idx, registry.enabled_ids(), None)?;
        let path = save_node_profile(&scan_opts.data_dir, &profile)?;
        rec.is_configured = true;
        rec.active_profile = Some(profile);
        saved_path = Some(path);
    }

    if opts.json {
        writeln!(out, "{}", serde_json::to_string_pretty(&rec)?)?;
    } else {
        format_scan_report(&rec, saved_path.as_deref(), out)?;
    }
    Ok(rec)
}

/// Render the 4-section human-readable hardware, profile, model, and command report.
pub fn format_scan_report(
    rec: &SetupRecommendation,
    saved_path: Option<&Path>,
    out: &mut dyn Write,
) -> Result<()> {
    writeln!(out, "=== 1. Detected Hardware & LAN Mesh ===")?;
    writeln!(
        out,
        "CPU: {} physical / {} logical cores | RAM: {} MB free of {} MB | Disk ({}): {:.1} GB free | Co-located workers: {}",
        rec.scan.local_host.physical_cores,
        rec.scan.local_host.logical_cores,
        rec.scan.local_host.available_ram_mb,
        rec.scan.local_host.total_ram_mb,
        rec.scan.local_host.data_dir.display(),
        rec.scan.local_host.free_disk_gb,
        rec.scan.local_host.colocated_swarm_processes,
    )?;
    if rec.scan.local_host.gpus.is_empty() {
        writeln!(out, "GPUs: none detected (CPU / TurboQuant mode)")?;
    } else {
        for g in &rec.scan.local_host.gpus {
            writeln!(
                out,
                "GPU: {} {} ({} MB free / {} MB total, usable {} MB after {} MB display reserve)",
                g.vendor,
                g.name,
                g.vram_free_mb,
                g.vram_total_mb,
                g.usable_vram_mb,
                g.display_reserve_mb
            )?;
        }
    }
    writeln!(
        out,
        "Mesh Peers: {} discovered | Active Replicas: {} | Uncovered Layer Gaps: {}",
        rec.scan.mesh.peers.len(),
        rec.scan.mesh.active_replicas,
        if rec.scan.mesh.uncovered_gaps.is_empty() {
            "none".to_string()
        } else {
            rec.scan
                .mesh
                .uncovered_gaps
                .iter()
                .map(|r| format!("{}-{}", r.start, r.end))
                .collect::<Vec<_>>()
                .join(", ")
        }
    )?;

    writeln!(out, "\n=== 2. Recommended Node Profile ===")?;
    writeln!(
        out,
        "Workload: {} | Preset: {:?} | Role: {} | Layers: {}",
        rec.workload.label(),
        rec.preset,
        rec.recommended_role,
        rec.suggested_layers
    )?;
    writeln!(
        out,
        "Pledge: {:.1} GB RAM, {:.1} GB VRAM | RAYON_NUM_THREADS={} | RAG Max Context Tokens: {} | Knowledge Cap: {:.1} GB",
        rec.contribute_ram_gb,
        rec.contribute_vram_gb,
        rec.rayon_num_threads,
        rec.rag_max_context_tokens,
        rec.max_knowledge_gb
    )?;
    writeln!(
        out,
        "Endpoints: Chat={} | RAG={} | Research={} | Dashboard={}",
        rec.endpoints.chat_completions_url,
        rec.endpoints.rag_query_url,
        rec.endpoints.deep_research_url,
        rec.endpoints.dashboard_url
    )?;

    writeln!(out, "\n=== 3. Top 3 Verified Models ===")?;
    for (idx, m) in rec.recommended_models.iter().take(3).enumerate() {
        let auth_note = if m.requires_hf_token {
            " | HF_TOKEN Required"
        } else {
            ""
        };
        writeln!(
            out,
            "#{} {} ({}) [{}] [{} | {}{}] — {} | {} | {}",
            idx + 1,
            m.display_name,
            m.repo_id,
            m.replica_tier_label,
            m.spdx_license,
            m.provider_badge,
            auth_note,
            m.estimated_tok_per_sec_band,
            m.repo_url,
            m.summary
        )?;
    }

    writeln!(out, "\n=== 4. Ready-to-Run Launch Commands ===")?;
    if let Some(top) = rec.recommended_models.first() {
        for cmd in &top.node_commands {
            writeln!(out, "  {}: {}", cmd.label, cmd.command)?;
        }
    }
    if let Some(path) = saved_path {
        writeln!(out, "\nSaved active node profile to {}", path.display())?;
    }
    Ok(())
}

fn prompt_line<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
    prompt: &str,
) -> Result<String> {
    write!(writer, "{prompt}")?;
    writer.flush()?;
    let mut line = String::new();
    let n = reader.read_line(&mut line)?;
    if n == 0 {
        bail!("unexpected end of input while waiting for setup response");
    }
    Ok(line.trim().to_string())
}

fn parse_workload_choice(raw: &str) -> Result<WorkloadKind> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "4" => Ok(WorkloadKind::AllRounder),
        "1" => Ok(WorkloadKind::Coding),
        "2" => Ok(WorkloadKind::Security),
        "3" => Ok(WorkloadKind::General),
        other => WorkloadKind::parse_str(other)
            .with_context(|| format!("invalid workload choice '{raw}' (expected 1..=4)")),
    }
}

fn parse_preset_choice(raw: &str) -> Result<ResourcePreset> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "2" | "balanced" => Ok(ResourcePreset::Balanced),
        "1" | "light" => Ok(ResourcePreset::Light),
        "3" | "dedicated" => Ok(ResourcePreset::Dedicated),
        other => bail!("invalid preset choice '{other}' (expected 1..=3)"),
    }
}

/// Run the interactive `harmony setup` onboarding wizard (Simple 2-step or `--detailed`).
pub async fn run_setup_wizard<R: BufRead, W: Write>(
    args: &CliArgs,
    detailed: bool,
    reader: &mut R,
    writer: &mut W,
) -> Result<(Option<NodeProfile>, SetupRecommendation)> {
    run_setup_wizard_with_probe(args, detailed, true, reader, writer).await
}

/// Interactive onboarding wizard with configurable hardware probing (hermetic in tests).
pub async fn run_setup_wizard_with_probe<R: BufRead, W: Write>(
    args: &CliArgs,
    detailed: bool,
    probe_hardware: bool,
    reader: &mut R,
    writer: &mut W,
) -> Result<(Option<NodeProfile>, SetupRecommendation)> {
    let lan_timeout = if args.no_lan_discovery || args.effective_air_gapped() || !probe_hardware {
        Duration::ZERO
    } else {
        Duration::from_millis(800)
    };
    let scan_opts = build_scan_options(args, probe_hardware, lan_timeout);
    let active_profile = load_node_profile(&scan_opts.data_dir)?;
    let scan = SwarmScanner::scan_environment(&scan_opts).await;

    let workload_raw = prompt_line(
        reader,
        writer,
        "Select primary workload: [1] Coding  [2] Cyber Security  [3] General  [4] All-Rounder (default: 4) > ",
    )?;
    let workload = parse_workload_choice(&workload_raw)?;

    if !detailed {
        let trusted_providers = if args.effective_air_gapped() {
            crate::cli::config::sanitize_air_gapped_providers(&args.trusted_providers)
        } else {
            args.trusted_providers.clone()
        };
        let registry = ProviderRegistry::with_trusted_providers(&trusted_providers)?;
        let mut rec = propose_setup(
            &scan,
            &registry,
            workload,
            ResourcePreset::Balanced,
            active_profile.clone(),
            &scan_opts.http_listen_addr,
        );
        writeln!(writer, "\n{}", rec.plain_english_summary)?;
        if let Some(top) = rec.recommended_models.first() {
            writeln!(
                writer,
                "Recommended: {} [{} | {}] — {}",
                top.repo_id, top.spdx_license, top.provider_badge, top.replica_tier_label
            )?;
        }
        let confirm = prompt_line(
            reader,
            writer,
            "Apply this setup and save node-profile.json? [Y/n/d for detailed customization] (default: Y) > ",
        )?;
        match confirm.to_ascii_lowercase().as_str() {
            "" | "y" | "yes" => {
                let idx = pick_model_index(&rec, None)?;
                let profile = build_profile_from_rec(&rec, idx, registry.enabled_ids(), None)?;
                let saved_path = save_node_profile(&scan_opts.data_dir, &profile)?;
                rec.is_configured = true;
                rec.active_profile = Some(profile.clone());
                format_scan_report(&rec, Some(&saved_path), writer)?;
                return Ok((Some(profile), rec));
            }
            "n" | "no" => {
                writeln!(
                    writer,
                    "Setup cancelled; node-profile.json was not written."
                )?;
                return Ok((None, rec));
            }
            "d" | "detailed" => {}
            other => bail!("unexpected confirmation response '{other}' (expected Y, n, or d)"),
        }
    }

    run_detailed_wizard(
        args,
        &scan_opts,
        &scan,
        active_profile,
        workload,
        reader,
        writer,
    )
}

fn run_detailed_wizard<R: BufRead, W: Write>(
    args: &CliArgs,
    scan_opts: &ScanOptions,
    scan: &EnvironmentScan,
    active_profile: Option<NodeProfile>,
    workload: WorkloadKind,
    reader: &mut R,
    writer: &mut W,
) -> Result<(Option<NodeProfile>, SetupRecommendation)> {
    let preset_raw = prompt_line(
        reader,
        writer,
        "Resource preset: [1] Light  [2] Balanced  [3] Dedicated (default: 2) > ",
    )?;
    let preset = parse_preset_choice(&preset_raw)?;

    let default_providers = args.trusted_providers.join(",");
    let providers_raw = prompt_line(
        reader,
        writer,
        &format!("Trusted providers comma list [{default_providers}] > "),
    )?;
    let provider_list: Vec<String> = if providers_raw.is_empty() {
        args.trusted_providers.clone()
    } else {
        providers_raw
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    };
    let provider_list = if args.effective_air_gapped() {
        crate::cli::config::sanitize_air_gapped_providers(&provider_list)
    } else {
        provider_list
    };
    let registry = ProviderRegistry::with_trusted_providers(&provider_list)?;

    let mut rec = propose_setup(
        scan,
        &registry,
        workload,
        preset,
        active_profile,
        &scan_opts.http_listen_addr,
    );

    let ram_raw = prompt_line(
        reader,
        writer,
        &format!("Exact RAM cap in GB [{:.1}] > ", rec.contribute_ram_gb),
    )?;
    let ram_gb = if ram_raw.is_empty() {
        rec.contribute_ram_gb
    } else {
        let v: f64 = ram_raw
            .parse()
            .with_context(|| format!("invalid RAM cap '{ram_raw}'"))?;
        if !v.is_finite() || v < 0.0 {
            bail!("RAM cap must be non-negative, got {ram_raw}");
        }
        v
    };

    let vram_raw = prompt_line(
        reader,
        writer,
        &format!(
            "Exact VRAM cap in GB (350 MB display reserve applied) [{:.1}] > ",
            rec.contribute_vram_gb
        ),
    )?;
    let vram_gb = if vram_raw.is_empty() {
        rec.contribute_vram_gb
    } else {
        let v: f64 = vram_raw
            .parse()
            .with_context(|| format!("invalid VRAM cap '{vram_raw}'"))?;
        if !v.is_finite() || v < 0.0 {
            bail!("VRAM cap must be non-negative, got {vram_raw}");
        }
        v
    };

    let threads_raw = prompt_line(
        reader,
        writer,
        &format!("RAYON_NUM_THREADS [{}] > ", rec.rayon_num_threads),
    )?;
    let rayon_num_threads = if threads_raw.is_empty() {
        rec.rayon_num_threads
    } else {
        let t: u32 = threads_raw
            .parse()
            .with_context(|| format!("invalid thread count '{threads_raw}'"))?;
        if t == 0 {
            bail!("RAYON_NUM_THREADS must be >= 1");
        }
        t
    };

    let default_layers = if rec.suggested_layers == "none" {
        "auto".to_string()
    } else {
        rec.suggested_layers.clone()
    };
    let layers_raw = prompt_line(
        reader,
        writer,
        &format!("Layer slice (auto or START-END) [{default_layers}] > "),
    )?;
    let layer_str = if layers_raw.is_empty() {
        default_layers
    } else {
        layers_raw
    };
    let layers_val = match parse_layer_spec(&layer_str).map_err(anyhow::Error::msg)? {
        LayerSpec::Auto => "auto".to_string(),
        LayerSpec::Range(s, e) => format!("{s}-{e}"),
    };

    let rag_raw = prompt_line(
        reader,
        writer,
        &format!(
            "RAG max context token budget [{}] > ",
            rec.rag_max_context_tokens
        ),
    )?;
    let rag_tokens = if rag_raw.is_empty() {
        rec.rag_max_context_tokens
    } else {
        let t: usize = rag_raw
            .parse()
            .with_context(|| format!("invalid RAG token budget '{rag_raw}'"))?;
        if t == 0 {
            bail!("RAG max context token budget must be >= 1");
        }
        t
    };
    rec.contribute_ram_gb = ram_gb;
    rec.contribute_vram_gb = vram_gb;
    rec.rayon_num_threads = rayon_num_threads;
    rec.suggested_layers = layers_val.clone();
    rec.rag_max_context_tokens = rag_tokens;

    writeln!(writer, "\nRanked Models:")?;
    for (idx, m) in rec.recommended_models.iter().enumerate() {
        writeln!(
            writer,
            "  [{}] {} ({}) — {} [{} | {}]",
            idx + 1,
            m.display_name,
            m.repo_id,
            m.replica_tier_label,
            m.spdx_license,
            m.provider_badge
        )?;
    }
    let model_raw = prompt_line(reader, writer, "Select model [1..N] (default: 1) > ")?;
    let requested_idx = if model_raw.is_empty() {
        0
    } else {
        let choice: usize = model_raw
            .parse()
            .with_context(|| format!("invalid model number '{model_raw}'"))?;
        choice
            .checked_sub(1)
            .context("model selection must be >= 1")?
    };
    let model_idx = pick_model_index(&rec, Some(requested_idx))?;

    let profile = build_profile_from_rec(
        &rec,
        model_idx,
        registry.enabled_ids(),
        Some(Some(layers_val)),
    )?;
    let saved_path = save_node_profile(&scan_opts.data_dir, &profile)?;
    rec.is_configured = true;
    rec.active_profile = Some(profile.clone());
    format_scan_report(&rec, Some(&saved_path), writer)?;
    Ok((Some(profile), rec))
}

/// Inherit resource defaults from `<data_dir>/node-profile.json` into `config`
/// whenever the corresponding CLI flag was omitted.
pub fn inherit_saved_profile(config: &mut Config) -> Result<Option<PathBuf>> {
    let data_dir = resolve_data_dir(config.data_dir.as_deref());
    let Some(profile) = load_node_profile(&data_dir)? else {
        return Ok(None);
    };
    if config.contribute_ram_gb.is_none() {
        config.contribute_ram_gb = Some(profile.contribute_ram_gb);
    }
    if config.contribute_vram_gb.is_none() {
        config.contribute_vram_gb = Some(profile.contribute_vram_gb);
    }
    if !config.rag_max_context_tokens_explicit {
        config.rag_max_context_tokens = profile.rag_max_context_tokens;
    }
    Ok(Some(data_dir.join(NODE_PROFILE_FILENAME)))
}

/// Apply all saved onboarding preferences (`ram`, `vram`, `rag`, `layers`, and model repo)
/// onto `config` for `harmony setup --start`, preserving explicit CLI flags.
pub fn apply_saved_profile_to_config(config: &mut Config, profile: &NodeProfile) {
    if config.contribute_ram_gb.is_none() {
        config.contribute_ram_gb = Some(profile.contribute_ram_gb);
    }
    if config.contribute_vram_gb.is_none() {
        config.contribute_vram_gb = Some(profile.contribute_vram_gb);
    }
    if !config.rag_max_context_tokens_explicit {
        config.rag_max_context_tokens = profile.rag_max_context_tokens;
    }
    if config.layers.is_none() && !config.auto_assign_layers {
        if let Some(layer_spec) = &profile.layers {
            if let Ok(parsed) = parse_layer_spec(layer_spec) {
                match parsed {
                    LayerSpec::Auto => config.auto_assign_layers = true,
                    LayerSpec::Range(s, e) => config.layers = Some((s, e)),
                }
            }
        }
    }
    if config.hf_model.is_none()
        && config.candle_model.is_none()
        && config.model_path.is_none()
        && config.local_runtime_url.is_none()
    {
        match profile.provider_id.as_str() {
            "ollama" => {
                config.local_runtime_url = Some("http://127.0.0.1:11434".to_string());
                config.draft_model = Some(profile.repo_id.clone());
            }
            _ => {
                config.hf_model = Some(profile.repo_id.clone());
            }
        }
    }
}

#[cfg(test)]
#[path = "onboarding_tests.rs"]
mod tests;
