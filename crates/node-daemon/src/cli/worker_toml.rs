//! Strict flat-TOML `--config worker.toml` loader with
//! `CLI flags > environment variables > worker.toml > defaults` precedence.

use super::config::env_flag_is_true;
use super::{CliArgs, Config, LayerSpec};
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

const PLAINTEXT_SECRET_KEYS: &[&str] = &["cluster_secret", "api_key", "join_token", "token"];

const ALLOWED_KEYS: &[&str] = &[
    "listen_addr",
    "join",
    "dns_seed",
    "hf_model",
    "hf_revision",
    "hf_gguf_file",
    "hf_cache_dir",
    "layers",
    "gpu_index",
    "contribute_vram_gb",
    "contribute_ram_gb",
    "spillover_policy",
    "ram_offload_mb",
    "wire_quant",
    "kv_quant",
    "offload_mode",
    "moe_split_mode",
    "moe_cpu_repack",
    "moe_expert_replicas",
    "moe_vram_policy",
    "vram_budget_mb",
    "prefill_chunk_size",
    "gpu_keepalive",
    "calibrate_startup",
    "ram_page_cache_reserve_mb",
    "no_lan_discovery",
    "no_mmap",
    "require_model_checksums",
    "cluster_secret_file",
    "allowed_peers_file",
    "api_key_file",
    "expected_peers",
    "plan_debounce_ms",
    "rebalance_on_join",
    "plan_wait_timeout_secs",
    "allow_layer_overlap",
    "planner_objective",
    "serve_http",
    "http_listen_addr",
    "data_dir",
    "p2p_weights",
    "air_gapped",
    "inference_receipts",
    "eu_ai_act_provenance",
    "a2a_grpc_url",
    "a2a_compat_v03",
    "a2a_webhooks",
];

fn as_str(v: &toml::Value, key: &str) -> Result<String> {
    v.as_str()
        .map(|s| s.trim().to_string())
        .ok_or_else(|| anyhow::anyhow!("worker.toml key '{key}' must be a string"))
}

fn as_bool(v: &toml::Value, key: &str) -> Result<bool> {
    v.as_bool()
        .ok_or_else(|| anyhow::anyhow!("worker.toml key '{key}' must be a boolean"))
}

fn as_u64(v: &toml::Value, key: &str) -> Result<u64> {
    v.as_integer()
        .and_then(|n| u64::try_from(n).ok())
        .ok_or_else(|| anyhow::anyhow!("worker.toml key '{key}' must be a non-negative integer"))
}

fn as_f64(v: &toml::Value, key: &str) -> Result<f64> {
    if let Some(f) = v.as_float() {
        return Ok(f);
    }
    if let Some(i) = v.as_integer() {
        return Ok(i as f64);
    }
    bail!("worker.toml key '{key}' must be a number");
}

fn as_string_list(v: &toml::Value, key: &str) -> Result<Vec<String>> {
    if let Some(s) = v.as_str() {
        return Ok(s
            .split(',')
            .map(str::trim)
            .filter(|x| !x.is_empty())
            .map(ToOwned::to_owned)
            .collect());
    }
    if let Some(arr) = v.as_array() {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let s = item.as_str().ok_or_else(|| {
                anyhow::anyhow!("worker.toml array key '{key}' must contain strings")
            })?;
            if !s.trim().is_empty() {
                out.push(s.trim().to_string());
            }
        }
        return Ok(out);
    }
    bail!("worker.toml key '{key}' must be a string or array of strings");
}

fn as_usize_list(v: &toml::Value, key: &str) -> Result<Vec<usize>> {
    if let Some(i) = v.as_integer() {
        let u = usize::try_from(i)
            .with_context(|| format!("worker.toml key '{key}' must be non-negative"))?;
        return Ok(vec![u]);
    }
    if let Some(arr) = v.as_array() {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let i = item.as_integer().ok_or_else(|| {
                anyhow::anyhow!("worker.toml array key '{key}' must contain integers")
            })?;
            let u = usize::try_from(i)
                .with_context(|| format!("worker.toml key '{key}' must be non-negative"))?;
            out.push(u);
        }
        return Ok(out);
    }
    bail!("worker.toml key '{key}' must be an integer or array of integers");
}

/// Parse and validate `worker.toml` against strict key & secret rules.
pub fn parse_worker_toml(raw: &str, path: &Path) -> Result<toml::map::Map<String, toml::Value>> {
    let parsed: toml::Value =
        toml::from_str(raw).with_context(|| format!("parsing {}", path.display()))?;
    let table = parsed
        .as_table()
        .ok_or_else(|| anyhow::anyhow!("{} must be a flat TOML table", path.display()))?
        .clone();

    for key in table.keys() {
        if PLAINTEXT_SECRET_KEYS.contains(&key.as_str()) {
            bail!(
                "plaintext secret key '{key}' is not allowed in {}; use '{key}_file' instead",
                path.display()
            );
        }
        if !ALLOWED_KEYS.contains(&key.as_str()) {
            bail!("unknown key '{key}' in {}", path.display());
        }
    }
    Ok(table)
}

fn env_set(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .is_some_and(|v| !v.trim().is_empty())
}

/// Apply validated `worker.toml` settings to `cfg` strictly at lowest precedence
/// (`CLI flags > environment variables > worker.toml > defaults`).
pub fn apply_worker_toml_table(
    cfg: &mut Config,
    args: &CliArgs,
    table: &toml::map::Map<String, toml::Value>,
) -> Result<()> {
    if let Some(v) = table.get("listen_addr") {
        if args.listen_addr == "0.0.0.0:7777" && !env_set("HARMONY_LISTEN_ADDR") {
            cfg.listen_addr = as_str(v, "listen_addr")?;
        }
    }
    if let Some(v) = table.get("join") {
        if args.join.is_none() && !env_set("HARMONY_JOIN") && cfg.bootstrap_peers.is_empty() {
            let join_str = as_str(v, "join")?;
            let parsed = super::swarm_config::parse_swarm_uri(&join_str)
                .map_err(|e| anyhow::anyhow!("invalid 'join' in worker.toml: {e}"))?;
            cfg.bootstrap_peers = vec![parsed.to_bootstrap_peer()];
            if cfg.cluster_secret.is_none() && !parsed.token.is_empty() {
                cfg.cluster_secret = Some(parsed.token.clone().into());
            }
            cfg.join_uri_redacted = Some(super::print_config::redact_swarm_uri(&join_str));
        }
    }
    if let Some(v) = table.get("dns_seed") {
        if args.dns_seed.is_empty() && !env_set("HARMONY_DNS_SEEDS") {
            cfg.dns_seed = as_string_list(v, "dns_seed")?;
        }
    }
    if let Some(v) = table.get("hf_model") {
        if args.hf_model.is_none() && !env_set("HARMONY_HF_MODEL") {
            cfg.hf_model = Some(as_str(v, "hf_model")?);
        }
    }
    if let Some(v) = table.get("hf_revision") {
        if args.hf_revision.is_none() && !env_set("HARMONY_HF_REVISION") {
            cfg.hf_revision = Some(as_str(v, "hf_revision")?);
        }
    }
    if let Some(v) = table.get("hf_gguf_file") {
        if args.hf_gguf_file.is_none() && !env_set("HARMONY_HF_GGUF_FILE") {
            cfg.hf_gguf_file = Some(as_str(v, "hf_gguf_file")?);
        }
    }
    if let Some(v) = table.get("hf_cache_dir") {
        if args.hf_cache_dir.is_none() && !env_set("HARMONY_HF_CACHE_DIR") {
            cfg.hf_cache_dir = Some(PathBuf::from(as_str(v, "hf_cache_dir")?));
        }
    }
    if let Some(v) = table.get("layers") {
        if args.layers.is_none() && !env_set("HARMONY_LAYERS") {
            let s = as_str(v, "layers")?;
            let spec: LayerSpec = super::parse_layer_spec(&s)
                .map_err(|e| anyhow::anyhow!("invalid 'layers' in worker.toml: {e}"))?;
            match spec {
                LayerSpec::Auto => {
                    cfg.layers = None;
                    cfg.auto_assign_layers = true;
                }
                LayerSpec::Range(a, b) => {
                    cfg.layers = Some((a, b));
                    cfg.auto_assign_layers = false;
                }
            }
        }
    }
    if let Some(v) = table.get("gpu_index") {
        if args.gpu_index.is_empty() && !env_set("HARMONY_GPU_INDEX") {
            cfg.gpu_index = Some(as_usize_list(v, "gpu_index")?);
        }
    }
    if let Some(v) = table.get("contribute_vram_gb") {
        if args.contribute_vram_gb.is_none() && !env_set("HARMONY_CONTRIBUTE_VRAM_GB") {
            cfg.contribute_vram_gb = Some(as_f64(v, "contribute_vram_gb")?);
        }
    }
    if let Some(v) = table.get("contribute_ram_gb") {
        if args.contribute_ram_gb.is_none() && !env_set("HARMONY_CONTRIBUTE_RAM_GB") {
            cfg.contribute_ram_gb = Some(as_f64(v, "contribute_ram_gb")?);
        }
    }
    if let Some(v) = table.get("spillover_policy") {
        if args.spillover_policy.is_none() && !env_set("HARMONY_SPILLOVER_POLICY") {
            let s = as_str(v, "spillover_policy")?;
            cfg.spillover_policy = s
                .parse()
                .map_err(|e| anyhow::anyhow!("invalid 'spillover_policy' in worker.toml: {e}"))?;
            cfg.spillover_policy_explicit = true;
        }
    }
    if let Some(v) = table.get("ram_offload_mb") {
        if args.ram_offload_mb.is_none() && !env_set("HARMONY_RAM_OFFLOAD_MB") {
            cfg.ram_offload_mb = u32::try_from(as_u64(v, "ram_offload_mb")?)
                .context("ram_offload_mb in worker.toml exceeds u32")?;
        }
    }
    if let Some(v) = table.get("wire_quant") {
        if args.wire_quant.is_none() && !env_set("HARMONY_WIRE_QUANT") {
            let s = as_str(v, "wire_quant")?;
            cfg.wire_quant_mode = s
                .parse()
                .map_err(|e| anyhow::anyhow!("invalid 'wire_quant' in worker.toml: {e}"))?;
            cfg.wire_quant_explicit = true;
        }
    }
    if let Some(v) = table.get("kv_quant") {
        if args.kv_quant == protocol::KvQuantMode::Auto && !env_set("HARMONY_KV_QUANT") {
            let s = as_str(v, "kv_quant")?;
            cfg.kv_quant = s
                .parse()
                .map_err(|e| anyhow::anyhow!("invalid 'kv_quant' in worker.toml: {e}"))?;
        }
    }
    if let Some(v) = table.get("offload_mode") {
        if args.offload_mode.is_none() && !env_set("HARMONY_OFFLOAD_MODE") {
            let s = as_str(v, "offload_mode")?;
            cfg.offload_mode = s
                .parse()
                .map_err(|e| anyhow::anyhow!("invalid 'offload_mode' in worker.toml: {e}"))?;
        }
    }
    if let Some(v) = table.get("moe_split_mode") {
        if args.moe_split_mode.is_none() && !env_set("HARMONY_MOE_SPLIT_MODE") {
            cfg.moe.split_mode = as_str(v, "moe_split_mode")?
                .parse()
                .map_err(|e| anyhow::anyhow!("invalid 'moe_split_mode' in worker.toml: {e}"))?;
        }
    }
    if let Some(v) = table.get("moe_cpu_repack") {
        if args.moe_cpu_repack.is_none() && !env_set("HARMONY_MOE_CPU_REPACK") {
            cfg.moe.cpu_repack = as_str(v, "moe_cpu_repack")?
                .parse()
                .map_err(|e| anyhow::anyhow!("invalid 'moe_cpu_repack' in worker.toml: {e}"))?;
        }
    }
    if let Some(v) = table.get("moe_expert_replicas") {
        if args.moe_expert_replicas.is_none() && !env_set("HARMONY_MOE_EXPERT_REPLICAS") {
            cfg.moe.expert_replicas = u16::try_from(as_u64(v, "moe_expert_replicas")?)
                .context("moe_expert_replicas exceeds u16")?;
        }
    }
    if let Some(v) = table.get("moe_vram_policy") {
        if args.moe_vram_policy.is_none() && !env_set("HARMONY_MOE_VRAM_POLICY") {
            cfg.moe_vram_policy =
                super::runtime_schema::parse_moe_vram_policy(&as_str(v, "moe_vram_policy")?)
                    .map_err(|e| {
                        anyhow::anyhow!("invalid 'moe_vram_policy' in worker.toml: {e}")
                    })?;
        }
    }
    if let Some(v) = table.get("vram_budget_mb") {
        if args.vram_budget_mb.is_none() && !env_set("HARMONY_VRAM_BUDGET_MB") {
            cfg.vram_budget_mb = Some(
                u32::try_from(as_u64(v, "vram_budget_mb")?)
                    .context("vram_budget_mb in worker.toml exceeds u32")?,
            );
        }
    }
    if let Some(v) = table.get("prefill_chunk_size") {
        if args.prefill_chunk_size.is_none() && !env_set("HARMONY_PREFILL_CHUNK_SIZE") {
            let chunk = usize::try_from(as_u64(v, "prefill_chunk_size")?)
                .context("prefill_chunk_size in worker.toml exceeds usize")?;
            if chunk == 0 {
                bail!("invalid 'prefill_chunk_size' in worker.toml: must be >= 1");
            }
            cfg.prefill_chunk_size = Some(chunk);
        }
    }
    if let Some(v) = table.get("gpu_keepalive") {
        if args.gpu_keepalive.is_none() && !env_set("HARMONY_GPU_KEEPALIVE") {
            cfg.gpu_keepalive =
                super::runtime_schema::parse_gpu_keepalive(&as_str(v, "gpu_keepalive")?)
                    .map_err(|e| anyhow::anyhow!("invalid 'gpu_keepalive' in worker.toml: {e}"))?;
        }
    }
    if let Some(v) = table.get("calibrate_startup") {
        if args.calibrate_startup.is_none() && !env_set("HARMONY_CALIBRATE_STARTUP") {
            cfg.calibrate_startup = as_bool(v, "calibrate_startup")?;
        }
    }
    if let Some(v) = table.get("ram_page_cache_reserve_mb") {
        if args.ram_page_cache_reserve_mb.is_none() && !env_set("HARMONY_RAM_PAGE_CACHE_RESERVE_MB")
        {
            cfg.ram_page_cache_reserve_mb = Some(as_u64(v, "ram_page_cache_reserve_mb")?);
        }
    }
    if let Some(v) = table.get("no_lan_discovery") {
        if !args.no_lan_discovery && !args.lan_discovery && !env_set("HARMONY_NO_LAN_DISCOVERY") {
            cfg.lan_discovery = !as_bool(v, "no_lan_discovery")?;
        }
    }
    if let Some(v) = table.get("no_mmap") {
        if !args.no_mmap && !env_set("HARMONY_NO_MMAP") {
            cfg.no_mmap = as_bool(v, "no_mmap")?;
        }
    }
    if let Some(v) = table.get("require_model_checksums") {
        if !args.require_model_checksums && !env_set("HARMONY_REQUIRE_MODEL_CHECKSUMS") {
            cfg.require_model_checksums = as_bool(v, "require_model_checksums")?;
        }
    }
    if let Some(v) = table.get("cluster_secret_file") {
        if args.cluster_secret_file.is_none() && !env_set("HARMONY_CLUSTER_SECRET_FILE") {
            cfg.cluster_secret_file = Some(PathBuf::from(as_str(v, "cluster_secret_file")?));
        }
    }
    if let Some(v) = table.get("allowed_peers_file") {
        if args.allowed_peers_file.is_none() && !env_set("HARMONY_ALLOWED_PEERS_FILE") {
            cfg.allowed_peers_file = Some(PathBuf::from(as_str(v, "allowed_peers_file")?));
        }
    }
    if let Some(v) = table.get("api_key_file") {
        if args.api_key_file.is_none() && !env_set("HARMONY_API_KEY_FILE") {
            cfg.api_key_file = Some(PathBuf::from(as_str(v, "api_key_file")?));
        }
    }
    if let Some(v) = table.get("expected_peers") {
        if args.expected_peers.is_none() && !env_set("HARMONY_EXPECTED_PEERS") {
            cfg.expected_peers = Some(usize::try_from(as_u64(v, "expected_peers")?)?);
        }
    }
    if let Some(v) = table.get("plan_debounce_ms") {
        if args.plan_debounce_ms.is_none() && !env_set("HARMONY_PLAN_DEBOUNCE_MS") {
            cfg.plan_debounce_ms = as_u64(v, "plan_debounce_ms")?;
        }
    }
    if let Some(v) = table.get("rebalance_on_join") {
        if !args.rebalance_on_join && !env_set("HARMONY_REBALANCE_ON_JOIN") {
            cfg.rebalance_on_join = as_bool(v, "rebalance_on_join")?;
        }
    }
    if let Some(v) = table.get("plan_wait_timeout_secs") {
        if args.plan_wait_timeout_secs.is_none() && !env_set("HARMONY_PLAN_WAIT_TIMEOUT_SECS") {
            cfg.plan_wait_timeout_secs = as_u64(v, "plan_wait_timeout_secs")?;
        }
    }
    if let Some(v) = table.get("allow_layer_overlap") {
        if !args.allow_layer_overlap && !env_flag_is_true("HARMONY_ALLOW_LAYER_OVERLAP") {
            cfg.allow_layer_overlap = as_bool(v, "allow_layer_overlap")?;
        }
    }
    if let Some(v) = table.get("planner_objective") {
        if args.planner_objective.is_none() && !env_set("HARMONY_PLANNER_OBJECTIVE") {
            let s = as_str(v, "planner_objective")?;
            cfg.planner_objective = s
                .parse()
                .map_err(|e| anyhow::anyhow!("invalid 'planner_objective' in worker.toml: {e}"))?;
        }
    }
    if let Some(v) = table.get("serve_http") {
        if as_bool(v, "serve_http")? {
            cfg.serve_http = true;
        }
    }
    if let Some(v) = table.get("http_listen_addr") {
        if !env_set("HARMONY_HTTP_LISTEN_ADDR") {
            cfg.http_listen_addr = as_str(v, "http_listen_addr")?;
        }
    }
    if let Some(v) = table.get("data_dir") {
        if args.data_dir.is_none() && !env_set("HARMONY_DATA_DIR") {
            cfg.data_dir = Some(PathBuf::from(as_str(v, "data_dir")?));
        }
    }
    if let Some(v) = table.get("p2p_weights") {
        if !args.p2p_weights {
            cfg.p2p_weights = as_bool(v, "p2p_weights")?;
        }
    }
    if let Some(v) = table.get("air_gapped") {
        if !args.air_gapped && !env_flag_is_true("HARMONY_AIR_GAPPED") {
            cfg.air_gapped = as_bool(v, "air_gapped")?;
        }
    }
    if let Some(v) = table.get("inference_receipts") {
        if !args.inference_receipts && !env_set("HARMONY_INFERENCE_RECEIPTS") {
            cfg.inference_receipts = as_bool(v, "inference_receipts")?;
        }
    }
    if let Some(v) = table.get("eu_ai_act_provenance") {
        if !args.eu_ai_act_provenance && !env_set("HARMONY_EU_AI_ACT_PROVENANCE") {
            cfg.eu_ai_act_provenance = as_bool(v, "eu_ai_act_provenance")?;
        }
    }
    if let Some(v) = table.get("a2a_grpc_url") {
        if args.a2a_grpc_url.is_none() && !env_set("HARMONY_A2A_GRPC_URL") {
            let s = as_str(v, "a2a_grpc_url")?;
            if !s.is_empty() {
                cfg.a2a_grpc_url = Some(s);
            }
        }
    }
    if let Some(v) = table.get("a2a_compat_v03") {
        if !args.a2a_compat_v03 && !env_flag_is_true("HARMONY_A2A_COMPAT_V03") {
            cfg.a2a_compat_v03 = as_bool(v, "a2a_compat_v03")?;
        }
    }
    if let Some(v) = table.get("a2a_webhooks") {
        if !args.a2a_webhooks && !env_flag_is_true("HARMONY_A2A_WEBHOOKS") {
            cfg.a2a_webhooks = as_bool(v, "a2a_webhooks")?;
        }
    }
    Ok(())
}

/// Load `path` and apply it into `cfg` respecting `CLI > env > worker.toml > defaults`.
pub fn load_worker_toml_into_config(
    cfg: &mut Config,
    args: &CliArgs,
    path: &Path,
) -> Result<toml::map::Map<String, toml::Value>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading config file {}", path.display()))?;
    let table = parse_worker_toml(&raw, path)?;
    apply_worker_toml_table(cfg, args, &table)?;
    cfg.config_file = Some(path.to_path_buf());
    Ok(table)
}

#[cfg(test)]
#[path = "worker_toml_tests.rs"]
mod tests;
