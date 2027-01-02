//! Hardware, local runtime, LAN/bootstrap mesh capacity scanner (`1` / `2` / `3+` replicas),
//! workload-aware setup recommender, and atomic `node-profile.json` persistence.

use super::advisor_commands::{build_advisor_command_plan, AdvisorCommandPlan};
use super::model_catalog::{
    builtin_model_catalog, rank_blueprints_for_cluster, BlueprintExecutionMode, ModelArchitecture,
    ModelBlueprint, WorkloadKind,
};
use super::model_providers::{ProviderRegistry, TrustTier};
use crate::profiler::{detect as detect_hardware, GpuVendor, ProbeOptions};
use anyhow::{anyhow, bail, Context, Result};
use clap::ValueEnum;
use compute_plane::RuntimeKind;
use control_plane::network::{sweep_lan_beacons, AdmissionConfig};
use control_plane::ControlPlaneNetwork;
use protocol::LayerRange;
use serde::{Deserialize, Serialize};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::Duration;
use sysinfo::{Disks, ProcessesToUpdate, System};

/// Reserved display/compositor VRAM headroom on a host's primary discrete GPU.
pub const GPU_DISPLAY_RESERVE_MB: u32 = 350;
/// Minimum OS RAM kept untouched by `Light`, `Balanced`, and `Dedicated` presets.
pub const OS_RAM_RESERVE_MB: u32 = 2048;
/// Default filename persisted inside `<data_dir>/node-profile.json`.
pub const NODE_PROFILE_FILENAME: &str = "node-profile.json";

/// Resource donation aggressiveness preset.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum ResourcePreset {
    Light,
    #[default]
    Balanced,
    Dedicated,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanOptions {
    pub data_dir: PathBuf,
    pub lan_discovery_timeout: Duration,
    pub lan_discovery_port: u16,
    pub bootstrap_peers: Vec<String>,
    pub cluster_secret: Option<String>,
    pub http_listen_addr: String,
    pub quic_listen_addr: String,
    pub probe_hardware: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScannedGpu {
    pub vendor: String,
    pub name: String,
    pub vram_total_mb: u32,
    pub vram_free_mb: u32,
    pub usable_vram_mb: u32,
    pub display_reserve_mb: u32,
    pub unified_memory: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScannedRuntime {
    pub kind: String,
    pub base_url: String,
    pub models: Vec<String>,
    pub supports_token_ids: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalHostScan {
    pub physical_cores: u32,
    pub logical_cores: u32,
    pub total_ram_mb: u32,
    pub available_ram_mb: u32,
    pub free_disk_gb: f64,
    pub data_dir: PathBuf,
    pub gpus: Vec<ScannedGpu>,
    pub local_runtimes: Vec<ScannedRuntime>,
    /// Count of *other* `harmony` processes already running on this host.
    pub colocated_swarm_processes: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScannedPeer {
    pub peer_id: String,
    pub listen_addr: String,
    pub host_ip: String,
    pub available_ram_mb: u32,
    pub available_vram_mb: u32,
    pub rtt_ms: Option<f64>,
    pub layer_range: LayerRange,
    pub total_layers: Option<u16>,
    pub advertised_models: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MeshScan {
    pub peers: Vec<ScannedPeer>,
    pub active_total_layers: Option<u16>,
    pub active_layer_mem_mb: Option<u32>,
    pub uncovered_gaps: Vec<LayerRange>,
    pub active_replicas: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnvironmentScan {
    pub local_host: LocalHostScan,
    pub mesh: MeshScan,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeCommandSpec {
    pub label: String,
    pub role: String,
    pub command: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EndpointDirectory {
    pub http_base_url: String,
    pub chat_completions_url: String,
    pub models_url: String,
    pub rag_documents_url: String,
    pub rag_query_url: String,
    pub deep_research_url: String,
    pub a2a_tasks_url: String,
    pub a2a_agent_card_url: String,
    pub dashboard_url: String,
    pub mcp_stdio_command: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelRecommendation {
    pub model_id: String,
    pub display_name: String,
    pub provider_id: String,
    pub provider_badge: String,
    pub trust_tier: TrustTier,
    pub repo_id: String,
    pub repo_url: String,
    pub spdx_license: String,
    pub architecture: ModelArchitecture,
    pub execution_mode: BlueprintExecutionMode,
    pub total_layers: u16,
    pub weight_gb: f64,
    pub requires_hf_token: bool,
    pub fits_cluster: bool,
    pub nodes_per_replica: u32,
    pub available_replicas: u32,
    pub replica_tier_label: String,
    pub estimated_tok_per_sec_band: String,
    pub summary: String,
    pub strengths: Vec<String>,
    pub node_commands: Vec<NodeCommandSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub replica_node_commands: Vec<NodeCommandSpec>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SetupRecommendation {
    pub is_configured: bool,
    pub active_profile: Option<NodeProfile>,
    pub workload: WorkloadKind,
    pub preset: ResourcePreset,
    pub scan: EnvironmentScan,
    pub contribute_ram_gb: f64,
    pub contribute_vram_gb: f64,
    pub rayon_num_threads: u32,
    pub recommended_role: String,
    pub suggested_layers: String,
    pub rag_max_context_tokens: usize,
    pub max_knowledge_gb: f64,
    pub plain_english_summary: String,
    pub recommended_models: Vec<ModelRecommendation>,
    pub endpoints: EndpointDirectory,
}

/// Optional, extensible advanced engine tuning persisted in `node-profile.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdvancedTuning {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_quant: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub performance_policy: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeProfile {
    pub schema_version: u32,
    pub updated_at_unix_ms: u64,
    pub workload: WorkloadKind,
    pub preset: ResourcePreset,
    pub selected_model_id: String,
    pub provider_id: String,
    pub repo_id: String,
    pub contribute_ram_gb: f64,
    pub contribute_vram_gb: f64,
    pub rayon_num_threads: u32,
    pub layers: Option<String>,
    pub rag_max_context_tokens: usize,
    pub max_knowledge_gb: f64,
    pub trusted_providers: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub advanced_tuning: Option<AdvancedTuning>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_secret: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub credentials_revealed: Option<bool>,
}

impl NodeProfile {
    /// Validate core invariants before persisting or applying a `NodeProfile`.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version == 0 {
            bail!("node profile schema_version must be >= 1");
        }
        if self.selected_model_id.trim().is_empty() {
            bail!("node profile selected_model_id must not be empty");
        }
        if self.provider_id.trim().is_empty() {
            bail!("node profile provider_id must not be empty");
        }
        if !self.contribute_ram_gb.is_finite() || self.contribute_ram_gb < 0.5 {
            bail!("node profile contribute_ram_gb must be a finite number >= 0.5");
        }
        if !self.contribute_vram_gb.is_finite() || self.contribute_vram_gb < 0.0 {
            bail!("node profile contribute_vram_gb must be a finite number >= 0.0");
        }
        if self.rayon_num_threads == 0 {
            bail!("node profile rayon_num_threads must be >= 1");
        }
        if let Some(layers) = self
            .layers
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            crate::cli::parse_layer_spec(layers).map_err(anyhow::Error::msg)?;
        }
        Ok(())
    }
}

/// Hardware + network capacity scanner for onboarding and live gateway advice.
pub struct SwarmScanner;

impl SwarmScanner {
    /// Probe local hardware, runtimes, and LAN beacons without blocking indefinitely.
    pub async fn scan_environment(opts: &ScanOptions) -> EnvironmentScan {
        let local_host = scan_local_host(&opts.data_dir, opts.probe_hardware).await;
        let admission_key = opts
            .cluster_secret
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|secret| AdmissionConfig::from_secret(secret).secret_key);
        let beacons = sweep_lan_beacons(
            opts.lan_discovery_port,
            opts.lan_discovery_timeout,
            admission_key.as_ref(),
        )
        .await;
        let peers = beacons
            .into_iter()
            .map(|b| ScannedPeer {
                peer_id: b.peer_id,
                listen_addr: b.addr.to_string(),
                host_ip: b.addr.ip().to_string(),
                available_ram_mb: 0,
                available_vram_mb: 0,
                rtt_ms: None,
                layer_range: LayerRange { start: 0, end: 0 },
                total_layers: None,
                advertised_models: Vec::new(),
            })
            .collect();
        EnvironmentScan {
            local_host,
            mesh: MeshScan {
                peers,
                ..MeshScan::default()
            },
        }
    }

    /// Build an environment scan using live [`ControlPlaneNetwork`] state.
    pub async fn scan_with_live_network(
        net: &ControlPlaneNetwork,
        data_dir: &Path,
    ) -> EnvironmentScan {
        let local_host = scan_local_host(data_dir, true).await;
        let local_peer = net.local_peer_id();
        let mut peers: Vec<ScannedPeer> = net
            .registry()
            .infos()
            .into_iter()
            .filter(|info| !info.provisional && &info.capability.peer_id != local_peer)
            .map(|info| {
                let host_ip = info
                    .capability
                    .listen_addr
                    .parse::<std::net::SocketAddr>()
                    .map(|a| a.ip().to_string())
                    .unwrap_or_else(|_| {
                        info.capability
                            .listen_addr
                            .split(':')
                            .next()
                            .unwrap_or("")
                            .to_string()
                    });
                ScannedPeer {
                    peer_id: info.capability.peer_id,
                    listen_addr: info.capability.listen_addr,
                    host_ip,
                    available_ram_mb: info.capability.available_ram_mb,
                    available_vram_mb: info.capability.available_vram_mb,
                    rtt_ms: info.rtt_ms,
                    layer_range: info.capability.layer_range,
                    total_layers: info.capability.total_layers,
                    advertised_models: info.capability.advertised_models,
                }
            })
            .collect();
        peers.sort_by(|a, b| a.peer_id.cmp(&b.peer_id));

        let plan = net.registry().plan();
        let active_total_layers = (plan.total_layers > 0).then_some(plan.total_layers);
        let active_layer_mem_mb = (plan.layer_mem_mb > 0).then_some(plan.layer_mem_mb);
        let uncovered_gaps = if plan.total_layers > 0 {
            net.registry().uncovered_layer_ranges(plan.total_layers)
        } else {
            Vec::new()
        };
        let active_replicas = if plan.total_layers > 0 {
            net.healthy_pipeline_replicas(plan.total_layers) as u32
        } else {
            0
        };

        EnvironmentScan {
            local_host,
            mesh: MeshScan {
                peers,
                active_total_layers,
                active_layer_mem_mb,
                uncovered_gaps,
                active_replicas,
            },
        }
    }
}

fn round_1dp(val: f64) -> f64 {
    (val * 10.0).round() / 10.0
}

fn gpu_vendor_name(vendor: GpuVendor) -> &'static str {
    match vendor {
        GpuVendor::Nvidia => "NVIDIA",
        GpuVendor::Amd => "AMD",
        GpuVendor::Apple => "Apple",
    }
}

fn free_disk_gb_for_path(disks: &Disks, target: &Path) -> f64 {
    let mut probe = target.to_path_buf();
    while !probe.exists() {
        let Some(parent) = probe.parent() else {
            break;
        };
        probe = parent.to_path_buf();
    }
    let resolved = std::fs::canonicalize(&probe).unwrap_or(probe);
    let mut best: Option<(usize, u64)> = None;
    let mut max_space = 0u64;
    for disk in disks.list() {
        let avail = disk.available_space();
        max_space = max_space.max(avail);
        let mount = disk.mount_point();
        if resolved.starts_with(mount) {
            let depth = mount.as_os_str().len();
            if best.is_none_or(|(best_depth, _)| depth >= best_depth) {
                best = Some((depth, avail));
            }
        }
    }
    let bytes = best.map_or(max_space, |(_, b)| b);
    round_1dp(bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

/// Parse a cgroup v2 `cpu.max` line (`"<quota> <period>"` or `"max <period>"`)
/// and cap `host_cores` to `ceil(quota / period)`.
pub fn parse_cgroup_v2_cpu_max(raw: &str, host_cores: usize) -> usize {
    let host = host_cores.max(1);
    let mut parts = raw.split_whitespace();
    let Some(quota_str) = parts.next() else {
        return host;
    };
    let Some(period_str) = parts.next() else {
        return host;
    };
    if quota_str.eq_ignore_ascii_case("max") {
        return host;
    }
    let Ok(quota) = quota_str.parse::<u64>() else {
        return host;
    };
    let Ok(period) = period_str.parse::<u64>() else {
        return host;
    };
    if quota == 0 || period == 0 {
        return host;
    }
    let cgroup_cores = ((quota as f64 / period as f64).ceil() as usize).max(1);
    host.min(cgroup_cores)
}

/// Parse cgroup v1 `cpu.cfs_quota_us` and `cpu.cfs_period_us` strings and cap `host_cores`.
pub fn parse_cgroup_v1_cpu_quota(quota_raw: &str, period_raw: &str, host_cores: usize) -> usize {
    let host = host_cores.max(1);
    let Ok(quota) = quota_raw.trim().parse::<i64>() else {
        return host;
    };
    let Ok(period) = period_raw.trim().parse::<i64>() else {
        return host;
    };
    if quota <= 0 || period <= 0 {
        return host;
    }
    let cgroup_cores = ((quota as f64 / period as f64).ceil() as usize).max(1);
    host.min(cgroup_cores)
}

/// Resolve physical core count from optional OS detection and effective logical cores,
/// falling back to half of `logical_cores` (min `1`) when physical detection is absent
/// and clamping `detected_physical` to `<= logical_cores`.
pub fn resolve_physical_cores(detected_physical: Option<u32>, logical_cores: u32) -> u32 {
    let logical = logical_cores.max(1);
    match detected_physical {
        Some(p) if p > 0 => p.min(logical).max(1),
        _ => {
            if logical > 1 {
                (logical / 2).max(1)
            } else {
                1
            }
        }
    }
}

/// Detect effective CPU core count respecting Linux cgroup v2 (`cpu.max`) and
/// cgroup v1 (`cpu.cfs_quota_us` / `cpu.cfs_period_us`) container limits.
pub fn detect_effective_cpu_cores(host_cores: usize) -> usize {
    let host = host_cores.max(1);
    #[cfg(target_os = "linux")]
    {
        if let Ok(raw) = std::fs::read_to_string("/sys/fs/cgroup/cpu.max") {
            let capped = parse_cgroup_v2_cpu_max(&raw, host);
            if capped < host || !raw.trim().is_empty() {
                return capped;
            }
        }
        if let (Ok(quota), Ok(period)) = (
            std::fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
            std::fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
        ) {
            return parse_cgroup_v1_cpu_quota(&quota, &period, host);
        }
    }
    host
}

async fn scan_local_host(data_dir: &Path, probe_hardware: bool) -> LocalHostScan {
    if !probe_hardware {
        return LocalHostScan {
            physical_cores: 1,
            logical_cores: 1,
            total_ram_mb: 4096,
            available_ram_mb: 4096,
            free_disk_gb: 20.0,
            data_dir: data_dir.to_path_buf(),
            gpus: Vec::new(),
            local_runtimes: Vec::new(),
            colocated_swarm_processes: 0,
        };
    }

    let data_dir_owned = data_dir.to_path_buf();
    let sys_fut = tokio::task::spawn_blocking(move || {
        let mut sys = System::new();
        sys.refresh_memory();
        sys.refresh_processes(ProcessesToUpdate::All, true);
        let disks = Disks::new_with_refreshed_list();

        let raw_logical = std::thread::available_parallelism()
            .map(|n| u32::try_from(n.get()).unwrap_or(u32::MAX))
            .unwrap_or(1)
            .max(1);
        let logical_cores = u32::try_from(detect_effective_cpu_cores(raw_logical as usize))
            .unwrap_or(raw_logical)
            .max(1);
        let detected_physical = sys
            .physical_core_count()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0)
            .map(|p| {
                u32::try_from(detect_effective_cpu_cores(p as usize))
                    .unwrap_or(p)
                    .max(1)
            });
        let physical_cores = resolve_physical_cores(detected_physical, logical_cores);
        let self_pid = sysinfo::get_current_pid().ok();
        let colocated_swarm_processes = sys
            .processes()
            .iter()
            .filter(|(pid, proc_info)| {
                if Some(**pid) == self_pid {
                    return false;
                }
                let name = proc_info.name().to_string_lossy().to_ascii_lowercase();
                if !name.contains("harmony") {
                    return false;
                }
                let cmd_joined = proc_info
                    .cmd()
                    .iter()
                    .map(|s| s.to_string_lossy().to_ascii_lowercase())
                    .collect::<Vec<_>>()
                    .join(" ");
                !(!cmd_joined.is_empty()
                    && cmd_joined.contains(" serve")
                    && !cmd_joined.contains("contribute")
                    && !cmd_joined.contains("--layers")
                    && !cmd_joined.contains("--auto-layers")
                    && !cmd_joined.contains("--auto-assign-layers"))
            })
            .count() as u32;

        LocalHostScan {
            physical_cores,
            logical_cores,
            total_ram_mb: u32::try_from(sys.total_memory() / (1024 * 1024)).unwrap_or(u32::MAX),
            available_ram_mb: u32::try_from(sys.available_memory() / (1024 * 1024))
                .unwrap_or(u32::MAX),
            free_disk_gb: free_disk_gb_for_path(&disks, &data_dir_owned),
            data_dir: data_dir_owned,
            gpus: Vec::new(),
            local_runtimes: Vec::new(),
            colocated_swarm_processes,
        }
    });

    let hw_fut = detect_hardware(ProbeOptions {
        gpus: true,
        runtimes: true,
        runtime_timeout: Duration::from_millis(400),
    });

    let (sys_res, hw) = tokio::join!(sys_fut, hw_fut);
    let mut scan = sys_res.unwrap_or_else(|_| LocalHostScan {
        physical_cores: 1,
        logical_cores: 1,
        total_ram_mb: 4096,
        available_ram_mb: 4096,
        free_disk_gb: 20.0,
        data_dir: data_dir.to_path_buf(),
        gpus: Vec::new(),
        local_runtimes: Vec::new(),
        colocated_swarm_processes: 0,
    });

    let mut saw_primary_discrete = false;
    scan.gpus = hw
        .gpus
        .into_iter()
        .map(|g| {
            let is_primary = !g.unified_memory && !saw_primary_discrete;
            if is_primary {
                saw_primary_discrete = true;
            }
            build_scanned_gpu(
                gpu_vendor_name(g.vendor),
                &g.name,
                g.vram_total_mb,
                g.vram_free_mb,
                g.unified_memory,
                is_primary,
            )
        })
        .collect();

    scan.local_runtimes = hw
        .runtimes
        .into_iter()
        .map(|r| ScannedRuntime {
            kind: r.kind.name().to_string(),
            base_url: r.base_url,
            models: r.models,
            supports_token_ids: matches!(r.kind, RuntimeKind::LlamaServer),
        })
        .collect();

    scan
}

/// Construct a [`ScannedGpu`] applying `350 MB` display reserve when `is_primary_discrete`.
pub fn build_scanned_gpu(
    vendor: &str,
    name: &str,
    vram_total_mb: u32,
    vram_free_mb: u32,
    unified_memory: bool,
    is_primary_discrete: bool,
) -> ScannedGpu {
    let display_reserve_mb = if !unified_memory && is_primary_discrete {
        GPU_DISPLAY_RESERVE_MB
    } else {
        0
    };
    let usable_vram_mb = vram_free_mb.saturating_sub(display_reserve_mb);
    ScannedGpu {
        vendor: vendor.to_string(),
        name: name.to_string(),
        vram_total_mb,
        vram_free_mb,
        usable_vram_mb,
        display_reserve_mb,
        unified_memory,
    }
}

fn replica_tier_label(available_replicas: u32) -> String {
    match available_replicas {
        0 => "0 Replicas (Insufficient Cluster Memory)".to_string(),
        1 => "1 Replica (Single Pipeline)".to_string(),
        2 => "2 Replicas (HA + 2x Concurrency)".to_string(),
        n => format!("{n} Replicas (High Throughput + Dedicated RAG)"),
    }
}

fn normalize_http_base_url(http_listen_addr: &str) -> String {
    let trimmed = http_listen_addr.trim();
    if trimmed.is_empty() || trimmed.starts_with("0.0.0.0:") {
        let port = trimmed.rsplit(':').next().unwrap_or("8787");
        format!("http://127.0.0.1:{port}")
    } else if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.trim_end_matches('/').to_string()
    } else {
        format!("http://{trimmed}")
    }
}

fn build_endpoint_directory(http_listen_addr: &str) -> EndpointDirectory {
    let base = normalize_http_base_url(http_listen_addr);
    EndpointDirectory {
        chat_completions_url: format!("{base}/v1/chat/completions"),
        models_url: format!("{base}/v1/models"),
        rag_documents_url: format!("{base}/v1/rag/documents"),
        rag_query_url: format!("{base}/v1/rag/query"),
        deep_research_url: format!("{base}/v1/research/deep"),
        a2a_tasks_url: format!("{base}/v1/a2a/tasks"),
        a2a_agent_card_url: format!("{base}/.well-known/agent-card.json"),
        dashboard_url: format!("{base}/dashboard"),
        http_base_url: base,
        mcp_stdio_command: "npx -y @harmony-sovereign/mcp-server".to_string(),
    }
}

struct CommandContext<'a> {
    registry: &'a ProviderRegistry,
    contribute_ram_gb: f64,
    contribute_vram_gb: f64,
    rayon_num_threads: u32,
    rag_max_context_tokens: usize,
    suggested_layers: &'a str,
    scan: &'a EnvironmentScan,
    http_listen_addr: &'a str,
}

/// Build platform-appropriate `harmony` launch commands for a model blueprint
/// with all global flags placed before the `contribute` / `serve` subcommand.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_node_commands_for_target(
    registry: &ProviderRegistry,
    provider_id: &str,
    repo_id: &str,
    contribute_ram_gb: f64,
    contribute_vram_gb: f64,
    rayon_num_threads: u32,
    rag_max_context_tokens: usize,
    suggested_layers: &str,
    scan: &EnvironmentScan,
    http_listen_addr: &str,
    windows: bool,
) -> Vec<NodeCommandSpec> {
    build_advisor_command_plan(
        registry,
        provider_id,
        repo_id,
        contribute_ram_gb,
        contribute_vram_gb,
        rayon_num_threads,
        rayon_num_threads,
        rag_max_context_tokens,
        suggested_layers,
        28,
        5.2,
        scan,
        http_listen_addr,
        windows,
    )
    .node_commands
}

fn build_node_commands(bp: &ModelBlueprint, ctx: &CommandContext<'_>) -> AdvisorCommandPlan {
    let split_threads = (ctx.rayon_num_threads / 2).max(1);
    build_advisor_command_plan(
        ctx.registry,
        &bp.provider_id,
        &bp.repo_id,
        ctx.contribute_ram_gb,
        ctx.contribute_vram_gb,
        ctx.rayon_num_threads,
        split_threads,
        ctx.rag_max_context_tokens,
        ctx.suggested_layers,
        bp.total_layers,
        bp.weight_gb,
        ctx.scan,
        ctx.http_listen_addr,
        cfg!(windows),
    )
}

fn build_model_recommendations(
    catalog: &[ModelBlueprint],
    workload: WorkloadKind,
    max_node_budget_gb: f64,
    cluster_pool_gb: f64,
    total_nodes: u32,
    ctx: &CommandContext<'_>,
) -> Vec<ModelRecommendation> {
    rank_blueprints_for_cluster(
        catalog,
        ctx.registry,
        workload,
        max_node_budget_gb,
        cluster_pool_gb,
        total_nodes,
    )
    .into_iter()
    .map(|(bp, fit, _)| {
        let provider = ctx.registry.get_enabled(&bp.provider_id);
        let provider_badge = provider
            .map(|p| format!("{} ({})", p.display_name(), p.trust_tier().badge_label()))
            .unwrap_or_else(|| bp.provider_id.clone());
        let trust_tier = provider
            .map(|p| p.trust_tier())
            .unwrap_or(TrustTier::VerifiedOfficial);
        let repo_url = provider
            .map(|p| p.build_repo_url(&bp.repo_id))
            .unwrap_or_else(|| format!("https://huggingface.co/{}", bp.repo_id));
        let estimated_tok_per_sec_band = if !fit.fits_cluster {
            "N/A (Needs more memory)".to_string()
        } else if ctx.contribute_vram_gb >= bp.weight_gb {
            "30-70 tok/s (GPU)".to_string()
        } else if fit.available_replicas >= 2 {
            "12-30 tok/s (Multi-Replica CPU)".to_string()
        } else {
            "5-15 tok/s (CPU)".to_string()
        };
        let command_plan = build_node_commands(bp, ctx);
        ModelRecommendation {
            model_id: bp.id.clone(),
            display_name: bp.display_name.clone(),
            provider_id: bp.provider_id.clone(),
            provider_badge,
            trust_tier,
            repo_id: bp.repo_id.clone(),
            repo_url,
            spdx_license: bp.spdx_license.clone(),
            architecture: bp.architecture,
            execution_mode: bp.execution_mode,
            total_layers: bp.total_layers,
            weight_gb: bp.weight_gb,
            requires_hf_token: bp.requires_hf_token,
            fits_cluster: fit.fits_cluster,
            nodes_per_replica: fit.nodes_per_replica,
            available_replicas: fit.available_replicas,
            replica_tier_label: replica_tier_label(fit.available_replicas),
            estimated_tok_per_sec_band,
            summary: bp.summary.clone(),
            strengths: bp.strengths.clone(),
            node_commands: command_plan.node_commands,
            replica_node_commands: command_plan.replica_node_commands,
        }
    })
    .collect()
}

/// Compute workload-aware setup, replica tiers, and launch commands from a scan.
pub fn propose_setup(
    scan: &EnvironmentScan,
    registry: &ProviderRegistry,
    workload: WorkloadKind,
    preset: ResourcePreset,
    active_profile: Option<NodeProfile>,
    http_listen_addr: &str,
) -> SetupRecommendation {
    let avail_ram = scan.local_host.available_ram_mb;
    let safe_cap_mb = if avail_ram > OS_RAM_RESERVE_MB + 1024 {
        avail_ram.saturating_sub(OS_RAM_RESERVE_MB)
    } else {
        avail_ram / 2
    };
    let ram_frac = match preset {
        ResourcePreset::Light => 0.25,
        ResourcePreset::Balanced => 0.50,
        ResourcePreset::Dedicated => 0.80,
    };
    let pledged_ram_mb = (f64::from(avail_ram) * ram_frac).min(f64::from(safe_cap_mb));
    let contribute_ram_gb = round_1dp(pledged_ram_mb / 1024.0);

    let usable_vram_mb: u32 = scan
        .local_host
        .gpus
        .iter()
        .filter(|g| !g.unified_memory)
        .map(|g| g.usable_vram_mb)
        .sum();
    let vram_frac = match preset {
        ResourcePreset::Light => 0.50,
        ResourcePreset::Balanced => 0.85,
        ResourcePreset::Dedicated => 1.00,
    };
    let contribute_vram_gb = round_1dp((f64::from(usable_vram_mb) / 1024.0) * vram_frac);

    let worker_slots = scan
        .local_host
        .colocated_swarm_processes
        .saturating_add(1)
        .max(1);
    let host_thread_target = match preset {
        ResourcePreset::Light => (scan.local_host.physical_cores / 2).max(1),
        ResourcePreset::Balanced | ResourcePreset::Dedicated => {
            scan.local_host.physical_cores.max(1)
        }
    };
    let rayon_num_threads = (host_thread_target / worker_slots).max(1);

    let local_budget_gb = contribute_ram_gb + contribute_vram_gb;
    let peer_budgets_gb: Vec<f64> = scan
        .mesh
        .peers
        .iter()
        .map(|p| f64::from(p.available_ram_mb.saturating_add(p.available_vram_mb)) / 1024.0)
        .collect();
    let cluster_pool_gb = local_budget_gb + peer_budgets_gb.iter().sum::<f64>();
    let max_node_budget_gb = peer_budgets_gb
        .iter()
        .copied()
        .fold(local_budget_gb, f64::max);
    let total_nodes = 1 + scan.mesh.peers.len() as u32;

    let (recommended_role, suggested_layers) = if local_budget_gb < 1.5 {
        ("rag-contributor".to_string(), "none".to_string())
    } else if scan.mesh.peers.is_empty() {
        ("seed-and-gateway".to_string(), "auto".to_string())
    } else if let Some(first_gap) = scan.mesh.uncovered_gaps.first() {
        (
            "gap-worker".to_string(),
            format!("{}-{}", first_gap.start, first_gap.end),
        )
    } else {
        ("replica-worker".to_string(), "auto".to_string())
    };

    let rag_max_context_tokens = workload.recommended_rag_context_tokens();
    let max_knowledge_gb = round_1dp((scan.local_host.free_disk_gb * 0.25).clamp(1.0, 20.0));
    let catalog = builtin_model_catalog();
    let cmd_ctx = CommandContext {
        registry,
        contribute_ram_gb,
        contribute_vram_gb,
        rayon_num_threads,
        rag_max_context_tokens,
        suggested_layers: &suggested_layers,
        scan,
        http_listen_addr,
    };
    let recommended_models = build_model_recommendations(
        &catalog,
        workload,
        max_node_budget_gb,
        cluster_pool_gb,
        total_nodes,
        &cmd_ctx,
    );

    let plain_english_summary = if let Some(top) = recommended_models.first() {
        if top.fits_cluster {
            format!(
                "Your {} cluster ({:.1} GB pledged pool) can run {} of {} [{} | {}] for {} workloads.",
                if total_nodes == 1 {
                    "1-node".to_string()
                } else {
                    format!("{total_nodes}-node")
                },
                cluster_pool_gb,
                top.replica_tier_label,
                top.repo_id,
                top.spdx_license,
                top.provider_badge,
                workload.label()
            )
        } else {
            format!(
                "Cluster pool ({:.1} GB) is below the smallest model pipeline; recommended role is {} (add memory or nodes to host inference slices).",
                cluster_pool_gb, recommended_role
            )
        }
    } else {
        "No models matched the enabled trusted providers.".to_string()
    };

    SetupRecommendation {
        is_configured: active_profile.is_some(),
        active_profile,
        workload,
        preset,
        scan: scan.clone(),
        contribute_ram_gb,
        contribute_vram_gb,
        rayon_num_threads,
        recommended_role,
        suggested_layers,
        rag_max_context_tokens,
        max_knowledge_gb,
        plain_english_summary,
        recommended_models,
        endpoints: build_endpoint_directory(http_listen_addr),
    }
}

/// Resolve persistent data directory (`explicit` -> `HARMONY_DATA_DIR` -> `~/.harmony`).
pub fn resolve_data_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(dir) = explicit {
        return dir.to_path_buf();
    }
    if let Ok(env_dir) = std::env::var("HARMONY_DATA_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        if !home.is_empty() {
            return PathBuf::from(home).join(".harmony");
        }
    }
    PathBuf::from(".harmony")
}

fn hex_encode_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Return `true` when `raw` matches a known public default cluster secret from docs/compose.
pub fn is_public_default_cluster_secret(raw: &str) -> bool {
    let lower = raw.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "harmony-dev-cluster-secret" | "dev-swarm-cluster-secret"
    )
}

/// Return `true` when `raw` is empty/whitespace or a known placeholder string.
pub fn is_placeholder_secret(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "your_api_key_here"
            | "your-api-key-here"
            | "replace_me"
            | "replace-me"
            | "placeholder"
            | "todo"
    ) || lower.starts_with("change-me")
        || lower.starts_with("changeme")
}

/// Trim an optional secret and reject empty/placeholder strings (`(sanitized, was_placeholder)`).
pub fn sanitize_secret_option(raw: Option<String>) -> (Option<String>, bool) {
    let Some(value) = raw else {
        return (None, false);
    };
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return (None, false);
    }
    if is_placeholder_secret(trimmed) {
        return (None, true);
    }
    (Some(trimmed.to_string()), false)
}

/// Format a secret as `••••••••<last4>` along with its last 4 characters.
pub fn mask_secret_last4(secret: &str) -> (String, String) {
    let trimmed = secret.trim();
    let len = trimmed.chars().count();
    let last4: String = if len <= 4 {
        trimmed.to_string()
    } else {
        trimmed.chars().skip(len - 4).collect()
    };
    (format!("••••••••{last4}"), last4)
}

/// Generate a fresh 256-bit (32-byte, 64-char hex) bearer token via the OS CSPRNG.
pub fn generate_api_token() -> Result<String> {
    let mut raw = zeroize::Zeroizing::new([0u8; 32]);
    getrandom::getrandom(&mut *raw)
        .map_err(|e| anyhow!("generating 256-bit API token via OS CSPRNG: {e}"))?;
    Ok(hex_encode_lower(&*raw))
}

/// Generate a fresh 256-bit (32-byte, 64-char hex) cluster admission secret via the OS CSPRNG.
pub fn generate_cluster_secret() -> Result<String> {
    let mut raw = zeroize::Zeroizing::new([0u8; 32]);
    getrandom::getrandom(&mut *raw)
        .map_err(|e| anyhow!("generating 256-bit cluster secret via OS CSPRNG: {e}"))?;
    Ok(hex_encode_lower(&*raw))
}

/// Compare two secret strings in constant time using `subtle::ConstantTimeEq` over SHA-256 digests.
pub fn constant_time_secret_eq(provided: &str, expected: &str) -> bool {
    use sha2::{Digest, Sha256};
    use subtle::ConstantTimeEq;

    let a = Sha256::digest(provided.trim().as_bytes());
    let b = Sha256::digest(expected.trim().as_bytes());
    bool::from(a.ct_eq(&b))
}

/// Atomically write `content` to `final_path` with `0o600` permissions on Unix
/// and a protected owner + `SYSTEM` + `Administrators` DACL on Windows.
pub fn write_profile_bytes_restricted(final_path: &Path, content: &[u8]) -> Result<()> {
    control_plane::write_secret_file_atomic(final_path, content)
        .with_context(|| format!("writing restricted secret file {}", final_path.display()))
}

/// State returned by [`load_or_create_api_token_state`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistedTokenState {
    pub path: PathBuf,
    pub token: String,
    pub created: bool,
    pub credentials_revealed: bool,
}

fn read_profile_json_object(path: &Path) -> Result<serde_json::Value> {
    match std::fs::read(path) {
        Ok(bytes) => {
            let parsed = serde_json::from_slice::<serde_json::Value>(&bytes)
                .with_context(|| format!("parsing node profile {}", path.display()))?;
            if parsed.is_object() {
                Ok(parsed)
            } else {
                Ok(serde_json::json!({ "schema_version": 1 }))
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {
            Ok(serde_json::json!({ "schema_version": 1 }))
        }
        Err(err) => Err(err).with_context(|| format!("reading node profile {}", path.display())),
    }
}

/// Read the persisted `api_token` field from `<data_dir>/node-profile.json` if present.
pub fn load_api_token_from_profile(data_dir: &Path) -> Result<Option<String>> {
    let path = data_dir.join(NODE_PROFILE_FILENAME);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| format!("reading node profile {}", path.display()));
        }
    };
    let value: serde_json::Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("parsing node profile {}", path.display()))?;
    Ok(value
        .get("api_token")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !is_placeholder_secret(s))
        .map(ToOwned::to_owned))
}

/// Read `credentials_revealed` from `<data_dir>/node-profile.json` (`false` when absent).
pub fn load_credentials_revealed(data_dir: &Path) -> Result<bool> {
    let path = data_dir.join(NODE_PROFILE_FILENAME);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
        Err(err) => {
            return Err(err).with_context(|| format!("reading node profile {}", path.display()));
        }
    };
    let value: serde_json::Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("parsing node profile {}", path.display()))?;
    Ok(value
        .get("credentials_revealed")
        .and_then(|v| v.as_bool())
        .unwrap_or(false))
}

/// Update `credentials_revealed` in `<data_dir>/node-profile.json` (`0o600` on Unix).
pub fn set_credentials_revealed(data_dir: &Path, revealed: bool) -> Result<PathBuf> {
    let path = data_dir.join(NODE_PROFILE_FILENAME);
    let mut doc = read_profile_json_object(&path)?;
    if let Some(obj) = doc.as_object_mut() {
        obj.insert(
            "credentials_revealed".to_string(),
            serde_json::Value::Bool(revealed),
        );
    }
    let payload = serde_json::to_vec_pretty(&doc).context("serializing node profile")?;
    write_profile_bytes_restricted(&path, &payload)?;
    Ok(path)
}

/// Mark `credentials_revealed = true` in `<data_dir>/node-profile.json`.
pub fn mark_credentials_revealed(data_dir: &Path) -> Result<PathBuf> {
    set_credentials_revealed(data_dir, true)
}

/// Persist `token` and `credentials_revealed` into `<data_dir>/node-profile.json` (`0600` on Unix).
pub fn save_api_token_to_profile_with_reveal(
    data_dir: &Path,
    token: &str,
    credentials_revealed: bool,
) -> Result<PathBuf> {
    let trimmed = token.trim();
    if is_placeholder_secret(trimmed) {
        bail!("api_token must not be empty or a placeholder");
    }
    let path = data_dir.join(NODE_PROFILE_FILENAME);
    let mut doc = read_profile_json_object(&path)?;
    if let Some(obj) = doc.as_object_mut() {
        obj.insert(
            "api_token".to_string(),
            serde_json::Value::String(trimmed.to_string()),
        );
        obj.insert(
            "credentials_revealed".to_string(),
            serde_json::Value::Bool(credentials_revealed),
        );
    }
    let payload = zeroize::Zeroizing::new(
        serde_json::to_vec_pretty(&doc).context("serializing node profile token")?,
    );
    write_profile_bytes_restricted(&path, &payload)?;
    Ok(path)
}

/// Persist `token` into `<data_dir>/node-profile.json` (`0600` on Unix), preserving existing reveal flag.
pub fn save_api_token_to_profile(data_dir: &Path, token: &str) -> Result<PathBuf> {
    let revealed = load_credentials_revealed(data_dir)?;
    save_api_token_to_profile_with_reveal(data_dir, token, revealed)
}

/// Load `<data_dir>/node-profile.json`'s `api_token` + reveal state, or generate a fresh
/// 256-bit OS CSPRNG bearer token with `credentials_revealed = false`.
pub fn load_or_create_api_token_state(data_dir: &Path) -> Result<PersistedTokenState> {
    let path = data_dir.join(NODE_PROFILE_FILENAME);
    if let Some(existing) = load_api_token_from_profile(data_dir)? {
        let credentials_revealed = load_credentials_revealed(data_dir)?;
        return Ok(PersistedTokenState {
            path,
            token: existing,
            created: false,
            credentials_revealed,
        });
    }
    let token = generate_api_token()?;
    save_api_token_to_profile_with_reveal(data_dir, &token, false)?;
    Ok(PersistedTokenState {
        path,
        token,
        created: true,
        credentials_revealed: false,
    })
}

/// Load `<data_dir>/node-profile.json`'s `api_token` or generate and persist a fresh
/// 256-bit OS CSPRNG bearer token (`(path, token, created)`).
pub fn load_or_create_api_token(data_dir: &Path) -> Result<(PathBuf, String, bool)> {
    let state = load_or_create_api_token_state(data_dir)?;
    Ok((state.path, state.token, state.created))
}

/// Generate and persist a brand-new 256-bit OS CSPRNG bearer token in `<data_dir>/node-profile.json`
/// and reset `credentials_revealed = false` for the new rotation's one-time reveal window.
pub fn rotate_api_token(data_dir: &Path) -> Result<(PathBuf, String)> {
    let token = generate_api_token()?;
    let path = save_api_token_to_profile_with_reveal(data_dir, &token, false)?;
    Ok((path, token))
}

/// Read the persisted `cluster_secret` field from `<data_dir>/node-profile.json` if present,
/// falling back to legacy `<data_dir>/cluster.secret`.
pub fn load_cluster_secret_from_profile(data_dir: &Path) -> Result<Option<String>> {
    let path = data_dir.join(NODE_PROFILE_FILENAME);
    match std::fs::read(&path) {
        Ok(bytes) => {
            let value: serde_json::Value = serde_json::from_slice(&bytes)
                .with_context(|| format!("parsing node profile {}", path.display()))?;
            if let Some(secret) = value
                .get("cluster_secret")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !is_placeholder_secret(s))
            {
                return Ok(Some(secret.to_string()));
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        Err(err) => {
            return Err(err).with_context(|| format!("reading node profile {}", path.display()));
        }
    }

    let legacy_path = data_dir.join(crate::cli::swarm_config::CLUSTER_SECRET_FILENAME);
    if legacy_path.is_file() {
        let raw = std::fs::read_to_string(&legacy_path)
            .with_context(|| format!("reading {}", legacy_path.display()))?;
        let trimmed = raw.trim();
        if !is_placeholder_secret(trimmed) {
            return Ok(Some(trimmed.to_string()));
        }
    }
    Ok(None)
}

/// Persist `cluster_secret` and `credentials_revealed` into `<data_dir>/node-profile.json`
/// (`0o600` on Unix) while keeping `<data_dir>/cluster.secret` synchronized.
pub fn save_cluster_secret_to_profile_with_reveal(
    data_dir: &Path,
    secret: &str,
    credentials_revealed: bool,
) -> Result<PathBuf> {
    let trimmed = secret.trim();
    if is_placeholder_secret(trimmed) {
        bail!("cluster_secret must not be empty or a placeholder");
    }
    let path = data_dir.join(NODE_PROFILE_FILENAME);
    let mut doc = read_profile_json_object(&path)?;
    if let Some(obj) = doc.as_object_mut() {
        obj.insert(
            "cluster_secret".to_string(),
            serde_json::Value::String(trimmed.to_string()),
        );
        obj.insert(
            "credentials_revealed".to_string(),
            serde_json::Value::Bool(credentials_revealed),
        );
    }
    let payload = zeroize::Zeroizing::new(
        serde_json::to_vec_pretty(&doc).context("serializing node profile secret")?,
    );
    write_profile_bytes_restricted(&path, &payload)?;
    let legacy_path = data_dir.join(crate::cli::swarm_config::CLUSTER_SECRET_FILENAME);
    let legacy_bytes = zeroize::Zeroizing::new(format!("{trimmed}\n").into_bytes());
    write_profile_bytes_restricted(&legacy_path, &legacy_bytes)?;
    Ok(path)
}

/// Persist `cluster_secret` into `<data_dir>/node-profile.json` (`0o600` on Unix),
/// preserving any existing reveal flag.
pub fn save_cluster_secret_to_profile(data_dir: &Path, secret: &str) -> Result<PathBuf> {
    let revealed = load_credentials_revealed(data_dir)?;
    save_cluster_secret_to_profile_with_reveal(data_dir, secret, revealed)
}

/// Load `<data_dir>/node-profile.json`'s `cluster_secret` + reveal state, or generate a fresh
/// 256-bit OS CSPRNG cluster secret with `credentials_revealed = false`.
pub fn load_or_create_cluster_secret_state(data_dir: &Path) -> Result<PersistedTokenState> {
    let path = data_dir.join(NODE_PROFILE_FILENAME);
    if let Some(existing) = load_cluster_secret_from_profile(data_dir)? {
        let credentials_revealed = load_credentials_revealed(data_dir)?;
        // Migrate legacy cluster.secret into node-profile.json when needed.
        save_cluster_secret_to_profile_with_reveal(data_dir, &existing, credentials_revealed)?;
        return Ok(PersistedTokenState {
            path,
            token: existing,
            created: false,
            credentials_revealed,
        });
    }
    let secret = generate_cluster_secret()?;
    save_cluster_secret_to_profile_with_reveal(data_dir, &secret, false)?;
    Ok(PersistedTokenState {
        path,
        token: secret,
        created: true,
        credentials_revealed: false,
    })
}

/// Generate and persist a brand-new 256-bit OS CSPRNG cluster secret in `<data_dir>/node-profile.json`
/// and reset `credentials_revealed = false` for the new rotation's one-time reveal window.
pub fn rotate_cluster_secret_in_profile(data_dir: &Path) -> Result<(PathBuf, String)> {
    let secret = generate_cluster_secret()?;
    let path = save_cluster_secret_to_profile_with_reveal(data_dir, &secret, false)?;
    Ok((path, secret))
}

/// Atomically write `<data_dir>/node-profile.json` (`0600` on Unix), preserving any
/// persisted `api_token`, `cluster_secret`, and `credentials_revealed` state when unset in `profile`.
pub fn save_node_profile(data_dir: &Path, profile: &NodeProfile) -> Result<PathBuf> {
    profile.validate()?;
    let mut to_save = profile.clone();
    if to_save.api_token.is_none() {
        to_save.api_token = load_api_token_from_profile(data_dir)?;
    }
    if to_save.cluster_secret.is_none() {
        to_save.cluster_secret = load_cluster_secret_from_profile(data_dir)?;
    }
    if to_save.credentials_revealed.is_none()
        && (to_save.api_token.is_some() || to_save.cluster_secret.is_some())
    {
        to_save.credentials_revealed = Some(load_credentials_revealed(data_dir)?);
    }
    let final_path = data_dir.join(NODE_PROFILE_FILENAME);
    let payload = zeroize::Zeroizing::new(
        serde_json::to_vec_pretty(&to_save).context("serializing node profile")?,
    );
    write_profile_bytes_restricted(&final_path, &payload)?;
    Ok(final_path)
}

/// Load `<data_dir>/node-profile.json` if a configured workload profile exists (`Ok(None)` when missing or token-only).
pub fn load_node_profile(data_dir: &Path) -> Result<Option<NodeProfile>> {
    let path = data_dir.join(NODE_PROFILE_FILENAME);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| format!("reading node profile {}", path.display()));
        }
    };
    let raw: serde_json::Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("parsing node profile {}", path.display()))?;
    if raw
        .as_object()
        .is_some_and(|obj| !obj.contains_key("selected_model_id"))
    {
        return Ok(None);
    }
    let profile = serde_json::from_value::<NodeProfile>(raw)
        .with_context(|| format!("parsing node profile {}", path.display()))?;
    profile.validate()?;
    Ok(Some(profile))
}

#[cfg(test)]
#[path = "scanner_tests.rs"]
mod tests;
