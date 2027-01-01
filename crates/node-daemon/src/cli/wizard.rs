//! Interactive 4-step unified CLI wizard over generic `BufRead` + `Write` streams.
//!
//! Guides users through:
//! 1. Hardware scan summary & saved `~/.harmony/config.toml` reload/reconfigure
//! 2. Swarm role (`Gateway + Worker` vs. `Worker only` joining via `swarm://...`)
//! 3. Model weights & layer slice (`--candle-model` + auto-resolved `--tokenizer-path`, or `--hf-model`)
//! 4. Hardware-aware RAM/VRAM contribution presets (`Balanced`, `Maximum`, `Custom`)

use super::launch::{detect_active_local_swarm_seed, isolated_worker_data_dir};
use super::swarm_config::{
    build_runtime_config, detect_primary_lan_ip, ensure_cluster_secret, load_swarm_config,
    now_unix_ms, parse_swarm_uri, probe_available_udp_port, resolve_identity_for_port,
    save_swarm_config, sync_node_profile_from_saved, write_cluster_secret, ModelSourceConfig,
    SavedSwarmConfig, SwarmJoinUri, SwarmRole, WizardResourcePreset,
};
use super::{parse_layer_range, CliArgs, Config};
use crate::orchestrator::scanner::{resolve_data_dir, GPU_DISPLAY_RESERVE_MB};
use crate::profiler::{self, HardwareProfile, ProbeOptions};
use anyhow::{bail, Context, Result};
use std::io::{BufRead, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::time::Duration;

const DEFAULT_HF_MODELS: [&str; 2] = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct"];

/// Summarized host hardware metrics displayed at the start of the wizard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WizardHardwareSummary {
    pub physical_cores: u32,
    pub available_ram_mb: u32,
    pub total_ram_mb: u32,
    pub gpu_names: Vec<String>,
    pub usable_vram_mb: u32,
    pub gpu_backend_compiled: bool,
    pub nvidia_gpu_detected: bool,
}

impl WizardHardwareSummary {
    /// Build a wizard hardware summary from a probed [`HardwareProfile`],
    /// reserving [`GPU_DISPLAY_RESERVE_MB`] (`350 MB`) per discrete GPU when a
    /// GPU backend (`cuda` or `metal`) is compiled into this binary.
    pub fn from_hardware_profile(hw: &HardwareProfile) -> Self {
        Self::from_hardware_profile_with_backend(hw, cfg!(any(feature = "cuda", feature = "metal")))
    }

    /// Testable constructor accepting `gpu_backend_compiled` explicitly.
    pub fn from_hardware_profile_with_backend(
        hw: &HardwareProfile,
        gpu_backend_compiled: bool,
    ) -> Self {
        let mut usable_vram_mb = 0u32;
        let mut gpu_names = Vec::new();
        let mut nvidia_gpu_detected = false;
        for g in &hw.gpus {
            if g.vendor == profiler::GpuVendor::Nvidia {
                nvidia_gpu_detected = true;
            }
            if g.unified_memory {
                gpu_names.push(format!("{} (unified memory)", g.name));
            } else if gpu_backend_compiled {
                let usable = g.vram_free_mb.saturating_sub(GPU_DISPLAY_RESERVE_MB);
                usable_vram_mb = usable_vram_mb.saturating_add(usable);
                gpu_names.push(format!(
                    "{} ({} MB usable / {} MB total)",
                    g.name, usable, g.vram_total_mb
                ));
            } else {
                gpu_names.push(format!(
                    "{} ({} MB total — CPU-only build, GPU disabled)",
                    g.name, g.vram_total_mb
                ));
            }
        }
        Self {
            physical_cores: hw.cpu_cores.max(1),
            available_ram_mb: hw.available_ram_mb,
            total_ram_mb: hw.total_ram_mb,
            gpu_names,
            usable_vram_mb,
            gpu_backend_compiled,
            nvidia_gpu_detected,
        }
    }
}

/// Probe host CPU, RAM, and GPUs for the interactive wizard.
pub async fn detect_wizard_hardware(probe_gpus: bool) -> WizardHardwareSummary {
    let hw = profiler::detect(ProbeOptions {
        gpus: probe_gpus,
        runtimes: false,
        runtime_timeout: Duration::from_millis(250),
    })
    .await;
    WizardHardwareSummary::from_hardware_profile(&hw)
}

/// Configuration inputs for running the interactive wizard.
#[derive(Debug, Clone)]
pub struct WizardRunOpts {
    pub data_dir: PathBuf,
    pub base_port: u16,
    pub http_listen_addr: String,
    pub lan_ip: IpAddr,
    pub hardware: WizardHardwareSummary,
}

impl WizardRunOpts {
    /// Construct wizard options from CLI args and detected hardware.
    pub fn from_args(args: &CliArgs, hardware: WizardHardwareSummary) -> Self {
        let data_dir = resolve_data_dir(args.data_dir.as_deref());
        let base_port = args
            .listen_addr
            .parse::<SocketAddr>()
            .map(|s| s.port())
            .unwrap_or(7777)
            .max(1);
        Self {
            data_dir,
            base_port,
            http_listen_addr: "127.0.0.1:8787".to_string(),
            lan_ip: detect_primary_lan_ip(),
            hardware,
        }
    }
}

/// Result returned after completing or reloading the interactive wizard.
#[derive(Debug, Clone)]
pub struct WizardResult {
    pub saved: SavedSwarmConfig,
    pub runtime: Config,
    pub newly_configured: bool,
    pub join_uri: Option<String>,
}

fn round_1dp(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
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
        bail!("unexpected end of input while waiting for wizard response");
    }
    Ok(line.trim().to_string())
}

fn validate_local_model_path(raw: &str) -> Result<(PathBuf, PathBuf)> {
    let cleaned = raw.trim().trim_matches('"').trim_matches('\'');
    if cleaned.is_empty() {
        bail!("model path must not be empty");
    }
    let path = PathBuf::from(cleaned);
    if !path.exists() {
        bail!("path '{}' was not found", path.display());
    }
    if path.is_dir() {
        let mut has_safetensors = false;
        let mut has_gguf = false;
        for entry in std::fs::read_dir(&path)
            .with_context(|| format!("reading model directory {}", path.display()))?
        {
            let entry = entry?;
            let p = entry.path();
            if p.is_file() {
                match p.extension().and_then(|e| e.to_str()) {
                    Some("safetensors") => has_safetensors = true,
                    Some("gguf") => has_gguf = true,
                    _ => {}
                }
            }
        }
        if !has_safetensors && !has_gguf {
            bail!(
                "invalid model directory '{}': expected at least one .safetensors or .gguf file",
                path.display()
            );
        }
        if has_safetensors && !path.join("config.json").is_file() {
            bail!(
                "invalid safetensors model directory '{}': missing config.json",
                path.display()
            );
        }
        let tok = path.join("tokenizer.json");
        if !tok.is_file() {
            bail!(
                "invalid model directory '{}': missing tokenizer.json",
                path.display()
            );
        }
        return Ok((path, tok));
    }

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    if !matches!(ext.as_deref(), Some("safetensors" | "gguf")) {
        bail!(
            "invalid model file '{}': expected .safetensors or .gguf",
            path.display()
        );
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let tok = parent.join("tokenizer.json");
    if !tok.is_file() {
        bail!(
            "invalid model path '{}': sibling tokenizer.json not found in {}",
            path.display(),
            parent.display()
        );
    }
    Ok((path, tok))
}

fn compute_join_uri_from_saved(saved: &SavedSwarmConfig, lan_ip: IpAddr) -> Option<String> {
    if saved.role == SwarmRole::WorkerOnly {
        return None;
    }
    let port = saved
        .listen_addr
        .parse::<SocketAddr>()
        .map(|s| s.port())
        .unwrap_or(7777);
    let peer_id = control_plane::load_or_create_identity_file(&saved.identity_file).ok()?;
    let token = std::fs::read_to_string(&saved.cluster_secret_file)
        .ok()?
        .trim()
        .to_string();
    if token.is_empty() {
        return None;
    }
    Some(
        SwarmJoinUri {
            peer_id,
            host: lan_ip.to_string(),
            port,
            token,
            exp: None,
            sig: None,
        }
        .format_swarm_uri(),
    )
}

fn print_hardware_summary<W: Write>(writer: &mut W, hw: &WizardHardwareSummary) -> Result<()> {
    writeln!(writer, "\n=== Detected Hardware ===")?;
    writeln!(
        writer,
        "CPU: {} cores | RAM: {} MB free / {} MB total",
        hw.physical_cores, hw.available_ram_mb, hw.total_ram_mb
    )?;
    if hw.gpu_names.is_empty() {
        writeln!(writer, "GPUs: none detected (CPU TurboQuant mode)")?;
    } else {
        writeln!(writer, "GPUs: {}", hw.gpu_names.join(", "))?;
        if !hw.gpu_backend_compiled && hw.nvidia_gpu_detected {
            writeln!(
                writer,
                "Hint: NVIDIA GPU detected on a CPU-only build. Download the '-cuda' release binary (or rebuild with --features cuda) to enable GPU VRAM offloading."
            )?;
        }
    }
    Ok(())
}

fn print_saved_summary<W: Write>(writer: &mut W, saved: &SavedSwarmConfig) -> Result<()> {
    writeln!(writer, "\n=== Saved Configuration Found ===")?;
    let model_desc = match &saved.model_source {
        ModelSourceConfig::Local { candle_model, .. } => {
            format!("local ({})", candle_model.display())
        }
        ModelSourceConfig::HuggingFace { repo_id } => format!("hf ({repo_id})"),
    };
    writeln!(
        writer,
        "Role: {:?} | Model: {} | Layers: {} | RAM: {:.1} GB | VRAM: {:.1} GB | Listen: {}",
        saved.role,
        model_desc,
        saved.layers,
        saved.contribute_ram_gb,
        saved.contribute_vram_gb,
        saved.listen_addr
    )?;
    Ok(())
}

fn prompt_role_and_cluster<R: BufRead, W: Write>(
    data_dir: &Path,
    reader: &mut R,
    writer: &mut W,
) -> Result<(SwarmRole, Vec<String>, PathBuf, String)> {
    writeln!(writer, "\n[Step 1/3] Swarm Role")?;
    writeln!(
        writer,
        "  [1] Create a new Swarm (Gateway + Worker)  [default]"
    )?;
    writeln!(writer, "  [2] Join an existing Swarm (Worker only)")?;
    loop {
        let choice = prompt_line(reader, writer, "Select role [1/2] (default: 1) > ")?;
        match choice.as_str() {
            "" | "1" => {
                let (secret_path, secret) = ensure_cluster_secret(data_dir)?;
                return Ok((SwarmRole::GatewayWorker, Vec::new(), secret_path, secret));
            }
            "2" => loop {
                let raw = prompt_line(
                    reader,
                    writer,
                    "Paste swarm://<PEER_ID>@<HOST>:<PORT>?token=<SECRET> (or PEER_ID@HOST:PORT) > ",
                )?;
                if raw.starts_with("swarm://") {
                    match parse_swarm_uri(&raw) {
                        Ok(parsed) => {
                            if parsed.token.is_empty() {
                                writeln!(
                                    writer,
                                    "Expiring invite URIs (?exp=&sig=) must be passed via `harmony --join <URI> contribute` rather than persisted as a permanent cluster.secret."
                                )?;
                                continue;
                            }
                            let secret_path = write_cluster_secret(data_dir, &parsed.token)?;
                            return Ok((
                                SwarmRole::WorkerOnly,
                                vec![parsed.to_bootstrap_peer()],
                                secret_path,
                                parsed.token,
                            ));
                        }
                        Err(err) => {
                            writeln!(writer, "Invalid swarm URI: {err}. Please try again.")?;
                        }
                    }
                } else if let Some((peer_id, addr)) = raw.split_once('@') {
                    let peer_id = peer_id.trim().to_ascii_lowercase();
                    if peer_id.len() == 64
                        && peer_id.bytes().all(|b| b.is_ascii_hexdigit())
                        && addr.trim().parse::<SocketAddr>().is_ok()
                    {
                        let token = prompt_line(reader, writer, "Enter cluster secret token > ")?;
                        match write_cluster_secret(data_dir, &token) {
                            Ok(secret_path) => {
                                return Ok((
                                    SwarmRole::WorkerOnly,
                                    vec![format!("{peer_id}@{}", addr.trim())],
                                    secret_path,
                                    token.trim().to_string(),
                                ));
                            }
                            Err(err) => writeln!(writer, "Invalid token: {err}")?,
                        }
                    } else {
                        writeln!(
                            writer,
                            "Expected 64-char hex PEER_ID@HOST:PORT or swarm:// URI."
                        )?;
                    }
                } else {
                    writeln!(
                        writer,
                        "Expected a swarm://... URI or PEER_ID@HOST:PORT. Please try again."
                    )?;
                }
            },
            _ => writeln!(writer, "Please enter 1 or 2.")?,
        }
    }
}

fn prompt_model_and_layers<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
) -> Result<(ModelSourceConfig, String)> {
    writeln!(writer, "\n[Step 2/3] Model Weights & Layer Slice")?;
    writeln!(
        writer,
        "  [1] Local model directory or file (Safetensors / GGUF)"
    )?;
    writeln!(writer, "  [2] Download from Hugging Face  [default]")?;

    let model_source = 'source: loop {
        let choice = prompt_line(reader, writer, "Select model source [1/2] (default: 2) > ")?;
        match choice.as_str() {
            "1" => loop {
                let raw = prompt_line(
                    reader,
                    writer,
                    "Path to local model directory or .safetensors/.gguf file > ",
                )?;
                match validate_local_model_path(&raw) {
                    Ok((candle_model, tokenizer_path)) => {
                        break 'source ModelSourceConfig::Local {
                            candle_model,
                            tokenizer_path,
                        };
                    }
                    Err(err) => {
                        writeln!(writer, "Model path error: {err}. Please try again.")?;
                    }
                }
            },
            "" | "2" => {
                writeln!(writer, "  Select Hugging Face model:")?;
                writeln!(writer, "    [1] {}  [default]", DEFAULT_HF_MODELS[0])?;
                writeln!(writer, "    [2] {}", DEFAULT_HF_MODELS[1])?;
                writeln!(writer, "    [3] Enter custom Hugging Face repo ID")?;
                let repo_id = loop {
                    let hf_choice =
                        prompt_line(reader, writer, "Select model [1-3] (default: 1) > ")?;
                    match hf_choice.as_str() {
                        "" | "1" => break DEFAULT_HF_MODELS[0].to_string(),
                        "2" => break DEFAULT_HF_MODELS[1].to_string(),
                        "3" => {
                            let custom = prompt_line(
                                reader,
                                writer,
                                "Enter Hugging Face repo ID (e.g. Qwen/Qwen2.5-3B-Instruct) > ",
                            )?;
                            if !custom.is_empty() {
                                break custom;
                            }
                            writeln!(writer, "Repo ID must not be empty.")?;
                        }
                        _ => writeln!(writer, "Please enter 1, 2, or 3.")?,
                    }
                };
                break ModelSourceConfig::HuggingFace { repo_id };
            }
            _ => {
                writeln!(writer, "Please enter 1 or 2.")?;
                continue;
            }
        }
    };

    writeln!(writer, "  Layer Slice Assignment:")?;
    writeln!(
        writer,
        "    [1] auto (auto-assign & live-split across nodes)  [default]"
    )?;
    writeln!(writer, "    [2] Custom layer range (e.g. 0-14 or 14-28)")?;
    let layers = 'layers: loop {
        let layer_choice = prompt_line(reader, writer, "Select layers [1/2] (default: 1) > ")?;
        match layer_choice.as_str() {
            "" | "1" => break "auto".to_string(),
            "2" => loop {
                let range_raw =
                    prompt_line(reader, writer, "Enter layer range START-END (e.g. 0-14) > ")?;
                match parse_layer_range(&range_raw) {
                    Ok((s, e)) => break 'layers format!("{s}-{e}"),
                    Err(err) => writeln!(writer, "Invalid range: {err}")?,
                }
            },
            _ => writeln!(writer, "Please enter 1 or 2.")?,
        }
    };

    Ok((model_source, layers))
}

fn prompt_resources<R: BufRead, W: Write>(
    hw: &WizardHardwareSummary,
    reader: &mut R,
    writer: &mut W,
) -> Result<(WizardResourcePreset, f64, f64)> {
    let bal_ram = round_1dp(f64::from(hw.available_ram_mb) * 0.50 / 1024.0).max(0.5);
    let max_ram = round_1dp(f64::from(hw.available_ram_mb) * 0.75 / 1024.0).max(0.5);
    let (bal_vram, max_vram) = if hw.gpu_backend_compiled {
        (
            round_1dp(f64::from(hw.usable_vram_mb) * 0.80 / 1024.0),
            round_1dp(f64::from(hw.usable_vram_mb) * 0.90 / 1024.0),
        )
    } else {
        (0.0, 0.0)
    };

    writeln!(writer, "\n[Step 3/3] Resource Allocation")?;
    if hw.gpu_backend_compiled {
        writeln!(
            writer,
            "  [1] Balanced ({bal_ram:.1} GB RAM, {bal_vram:.1} GB VRAM)  [default]"
        )?;
        writeln!(
            writer,
            "  [2] Maximum  ({max_ram:.1} GB RAM, {max_vram:.1} GB VRAM)"
        )?;
    } else {
        writeln!(
            writer,
            "  [1] Balanced ({bal_ram:.1} GB RAM, CPU-only)  [default]"
        )?;
        writeln!(writer, "  [2] Maximum  ({max_ram:.1} GB RAM, CPU-only)")?;
    }
    writeln!(writer, "  [3] Custom GB limits")?;

    loop {
        let choice = prompt_line(reader, writer, "Select allocation [1-3] (default: 1) > ")?;
        match choice.as_str() {
            "" | "1" => return Ok((WizardResourcePreset::Balanced, bal_ram, bal_vram)),
            "2" => return Ok((WizardResourcePreset::Maximum, max_ram, max_vram)),
            "3" => {
                let ram = loop {
                    let raw = prompt_line(
                        reader,
                        writer,
                        &format!("RAM to donate in GB (default: {bal_ram:.1}) > "),
                    )?;
                    if raw.is_empty() {
                        break bal_ram;
                    }
                    match raw.parse::<f64>() {
                        Ok(v) if v.is_finite() && v >= 0.0 => break round_1dp(v),
                        _ => writeln!(writer, "Please enter a non-negative number.")?,
                    }
                };
                let vram = if hw.gpu_backend_compiled {
                    loop {
                        let raw = prompt_line(
                            reader,
                            writer,
                            &format!("VRAM to donate in GB (default: {bal_vram:.1}) > "),
                        )?;
                        if raw.is_empty() {
                            break bal_vram;
                        }
                        match raw.parse::<f64>() {
                            Ok(v) if v.is_finite() && v >= 0.0 => break round_1dp(v),
                            _ => writeln!(writer, "Please enter a non-negative number.")?,
                        }
                    }
                } else {
                    0.0
                };
                return Ok((WizardResourcePreset::Custom, ram, vram));
            }
            _ => writeln!(writer, "Please enter 1, 2, or 3.")?,
        }
    }
}

fn prompt_optional_line<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
    prompt: &str,
) -> Result<Option<String>> {
    write!(writer, "{prompt}")?;
    writer.flush()?;
    let mut line = String::new();
    let n = reader.read_line(&mut line)?;
    if n == 0 {
        return Ok(None);
    }
    Ok(Some(line.trim().to_string()))
}

#[derive(Debug, Clone, Default)]
struct AdvancedPerfChoices {
    kv_quant: Option<protocol::KvQuantMode>,
    wire_quant: Option<protocol::WireQuantMode>,
    spillover_policy: Option<protocol::SpilloverPolicy>,
    vram_budget_mb: Option<u32>,
    moe_cpu_repack: Option<protocol::moe::CpuRepackMode>,
    gpu_keepalive: Option<crate::gpu_power::GpuKeepaliveMode>,
}

fn prompt_advanced_performance<R: BufRead, W: Write>(
    base_args: &CliArgs,
    reader: &mut R,
    writer: &mut W,
) -> Result<AdvancedPerfChoices> {
    let mut choices = AdvancedPerfChoices {
        wire_quant: base_args.wire_quant,
        spillover_policy: base_args.spillover_policy,
        vram_budget_mb: base_args.vram_budget_mb,
        moe_cpu_repack: base_args.moe_cpu_repack,
        gpu_keepalive: base_args.gpu_keepalive,
        ..Default::default()
    };

    let Some(ans) = prompt_optional_line(
        reader,
        writer,
        "\nCustomize advanced performance settings? [y/N] > ",
    )?
    else {
        return Ok(choices);
    };
    if !matches!(ans.to_ascii_lowercase().as_str(), "y" | "yes") {
        return Ok(choices);
    }

    writeln!(
        writer,
        "\n[Advanced Performance Settings] (press Enter to keep default)"
    )?;
    choices.kv_quant = loop {
        let raw = prompt_line(
            reader,
            writer,
            "  kv_quant [auto/turboquant/int8/fp16/off] (default: auto) > ",
        )?;
        if raw.is_empty() {
            break None;
        }
        match raw.parse::<protocol::KvQuantMode>() {
            Ok(v) => break Some(v),
            Err(err) => writeln!(writer, "  Invalid kv_quant: {err}")?,
        }
    };
    choices.wire_quant = loop {
        let raw = prompt_line(
            reader,
            writer,
            "  wire_quant [fp16/aswt-int8/auto] (default: fp16) > ",
        )?;
        if raw.is_empty() {
            break choices.wire_quant;
        }
        match raw.parse::<protocol::WireQuantMode>() {
            Ok(v) => break Some(v),
            Err(err) => writeln!(writer, "  Invalid wire_quant: {err}")?,
        }
    };
    choices.spillover_policy = loop {
        let raw = prompt_line(
            reader,
            writer,
            "  spillover_policy [gpu-preferred/gpu-only/allow-cpu-hot-path] (default: gpu-preferred) > ",
        )?;
        if raw.is_empty() {
            break choices.spillover_policy;
        }
        match raw.parse::<protocol::SpilloverPolicy>() {
            Ok(v) => break Some(v),
            Err(err) => writeln!(writer, "  Invalid spillover_policy: {err}")?,
        }
    };
    choices.vram_budget_mb = loop {
        let raw = prompt_line(
            reader,
            writer,
            "  vram_budget_mb (positive MiB, default: auto) > ",
        )?;
        if raw.is_empty() {
            break choices.vram_budget_mb;
        }
        match raw.parse::<u32>() {
            Ok(v) if v >= 1 => break Some(v),
            _ => writeln!(writer, "  Please enter a positive integer >= 1.")?,
        }
    };
    choices.moe_cpu_repack = loop {
        let raw = prompt_line(
            reader,
            writer,
            "  moe_cpu_repack [auto/force/off] (default: auto) > ",
        )?;
        if raw.is_empty() {
            break choices.moe_cpu_repack;
        }
        match super::moe_args::parse_moe_cpu_repack(&raw) {
            Ok(v) => break Some(v),
            Err(err) => writeln!(writer, "  Invalid moe_cpu_repack: {err}")?,
        }
    };
    choices.gpu_keepalive = loop {
        let raw = prompt_line(
            reader,
            writer,
            "  gpu_keepalive [off/auto/on] (default: off) > ",
        )?;
        if raw.is_empty() {
            break choices.gpu_keepalive;
        }
        match raw.parse::<crate::gpu_power::GpuKeepaliveMode>() {
            Ok(v) => break Some(v),
            Err(err) => writeln!(writer, "  Invalid gpu_keepalive: {err}")?,
        }
    };
    Ok(choices)
}

/// Run the interactive saved-config / 4-step wizard flow over generic `BufRead` + `Write` streams.
pub fn run_wizard_with_opts<R: BufRead, W: Write>(
    base_args: &CliArgs,
    opts: WizardRunOpts,
    reader: &mut R,
    writer: &mut W,
) -> Result<WizardResult> {
    if let Some(existing) = load_swarm_config(&opts.data_dir)? {
        if let Some(active) = detect_active_local_swarm_seed(&existing)? {
            writeln!(
                writer,
                "\nDetected an active swarm node already listening on port {}.",
                active.occupied_port
            )?;
            loop {
                let reply = prompt_line(
                    reader,
                    writer,
                    "[1] Join the local swarm as an additional worker (isolated data dir)  |  [2] Re-configure (default: 1) > ",
                )?;
                match reply.to_ascii_lowercase().as_str() {
                    "" | "1" | "j" | "join" => {
                        let isolated_dir =
                            isolated_worker_data_dir(&opts.data_dir, active.next_port);
                        let (identity_file, _) =
                            resolve_identity_for_port(&isolated_dir, active.next_port)?;
                        let secondary_saved = SavedSwarmConfig {
                            schema_version: 1,
                            role: SwarmRole::WorkerOnly,
                            listen_addr: format!("0.0.0.0:{}", active.next_port),
                            http_listen_addr: existing.http_listen_addr.clone(),
                            identity_file,
                            cluster_secret_file: active.cluster_secret_file.clone(),
                            bootstrap_peers: vec![active.bootstrap_peer],
                            model_source: existing.model_source.clone(),
                            layers: "auto".to_string(),
                            resource_preset: existing.resource_preset,
                            contribute_ram_gb: existing.contribute_ram_gb,
                            contribute_vram_gb: existing.contribute_vram_gb,
                            air_gapped: existing.air_gapped || base_args.effective_air_gapped(),
                            wire_quant: base_args.wire_quant.or(existing.wire_quant),
                            mtu_upper_bound: base_args.mtu_upper_bound.or(existing.mtu_upper_bound),
                            spillover_policy: base_args
                                .spillover_policy
                                .or(existing.spillover_policy),
                            kv_quant: None,
                            vram_budget_mb: None,
                            moe_cpu_repack: None,
                            gpu_keepalive: None,
                            updated_at_unix_ms: now_unix_ms(),
                        };
                        save_swarm_config(&isolated_dir, &secondary_saved)?;
                        sync_node_profile_from_saved(
                            &isolated_dir,
                            &secondary_saved,
                            opts.hardware.physical_cores,
                        )?;
                        let mut runtime = build_runtime_config(&secondary_saved, base_args)?;
                        runtime.data_dir = Some(isolated_dir);
                        return Ok(WizardResult {
                            saved: secondary_saved,
                            runtime,
                            newly_configured: false,
                            join_uri: None,
                        });
                    }
                    "2" | "r" | "reconfigure" | "re-configure" => break,
                    _ => writeln!(writer, "Please enter 1 to join or 2 to re-configure.")?,
                }
            }
        } else {
            print_saved_summary(writer, &existing)?;
            loop {
                let reply = prompt_line(
                    reader,
                    writer,
                    "[Enter] Launch saved configuration | [r] Re-configure > ",
                )?;
                match reply.to_ascii_lowercase().as_str() {
                    "" | "l" | "launch" => {
                        let runtime = build_runtime_config(&existing, base_args)?;
                        let join_uri = compute_join_uri_from_saved(&existing, opts.lan_ip);
                        return Ok(WizardResult {
                            saved: existing,
                            runtime,
                            newly_configured: false,
                            join_uri,
                        });
                    }
                    "r" | "reconfigure" | "re-configure" => break,
                    _ => writeln!(writer, "Press Enter to launch or 'r' to re-configure.")?,
                }
            }
        }
    }

    print_hardware_summary(writer, &opts.hardware)?;
    let (role, bootstrap_peers, cluster_secret_file, secret) =
        prompt_role_and_cluster(&opts.data_dir, reader, writer)?;
    let (model_source, layers) = prompt_model_and_layers(reader, writer)?;
    let (resource_preset, contribute_ram_gb, contribute_vram_gb) =
        prompt_resources(&opts.hardware, reader, writer)?;
    let adv = prompt_advanced_performance(base_args, reader, writer)?;

    let port = probe_available_udp_port(IpAddr::V4(Ipv4Addr::UNSPECIFIED), opts.base_port, 32)?;
    let (identity_file, peer_id) = resolve_identity_for_port(&opts.data_dir, port)?;
    let listen_addr = format!("0.0.0.0:{port}");

    let saved = SavedSwarmConfig {
        schema_version: 1,
        role,
        listen_addr,
        http_listen_addr: opts.http_listen_addr.clone(),
        identity_file,
        cluster_secret_file,
        bootstrap_peers,
        model_source,
        layers,
        resource_preset,
        contribute_ram_gb,
        contribute_vram_gb,
        air_gapped: base_args.effective_air_gapped(),
        wire_quant: adv.wire_quant,
        mtu_upper_bound: base_args.mtu_upper_bound,
        spillover_policy: adv.spillover_policy,
        kv_quant: adv.kv_quant,
        vram_budget_mb: adv.vram_budget_mb,
        moe_cpu_repack: adv.moe_cpu_repack,
        gpu_keepalive: adv.gpu_keepalive,
        updated_at_unix_ms: now_unix_ms(),
    };
    save_swarm_config(&opts.data_dir, &saved)?;
    sync_node_profile_from_saved(&opts.data_dir, &saved, opts.hardware.physical_cores)?;
    let runtime = build_runtime_config(&saved, base_args)?;
    let join_uri = (role == SwarmRole::GatewayWorker).then(|| {
        SwarmJoinUri {
            peer_id,
            host: opts.lan_ip.to_string(),
            port,
            token: secret,
            exp: None,
            sig: None,
        }
        .format_swarm_uri()
    });

    Ok(WizardResult {
        saved,
        runtime,
        newly_configured: true,
        join_uri,
    })
}

#[cfg(test)]
#[path = "wizard_tests.rs"]
mod tests;
