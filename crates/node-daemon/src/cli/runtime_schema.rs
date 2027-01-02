//! Unified typed runtime configuration schema, precedence resolution
//! (`CLI > HARMONY_* env > worker.toml > auto`), and validation for C1–C7 tuning flags.

use crate::gpu_power::GpuKeepaliveMode;
use compute_plane::moe::placement_policy::MoeVramPolicyKind;
use protocol::moe::CpuRepackMode;
use std::collections::HashMap;
use thiserror::Error;

/// Source from which a resolved configuration field obtained its effective value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueSource {
    Cli,
    Env,
    WorkerToml,
    ConfigToml,
    Auto,
}

/// Environment lookup abstraction for hermetic unit testing without mutating process env.
pub trait EnvLookup {
    fn get_var(&self, key: &str) -> Option<String>;
}

/// Real process environment lookup backed by `std::env::var`.
#[derive(Debug, Default, Clone, Copy)]
pub struct ProcessEnvLookup;

impl EnvLookup for ProcessEnvLookup {
    fn get_var(&self, key: &str) -> Option<String> {
        std::env::var(key).ok()
    }
}

/// In-memory environment lookup for deterministic tests.
#[derive(Debug, Default, Clone)]
pub struct MapEnvLookup {
    vars: HashMap<String, String>,
}

impl MapEnvLookup {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with(mut self, key: impl Into<String>, val: impl Into<String>) -> Self {
        self.vars.insert(key.into(), val.into());
        self
    }
}

impl EnvLookup for MapEnvLookup {
    fn get_var(&self, key: &str) -> Option<String> {
        self.vars.get(key).cloned()
    }
}

/// Structured validation and parsing errors for [`RuntimeTuningSchema`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RuntimeSchemaError {
    #[error("prefill_chunk_size must be >= 1 token (got 0)")]
    ZeroPrefillChunkSize,
    #[error("vram_budget_mb must be >= 1 MiB when specified (got 0)")]
    ZeroVramBudgetMb,
    #[error("negative reserve/bound is not allowed for '{field}': {value}")]
    NegativeReserve { field: String, value: i64 },
    #[error("contradictory resource bounds: {detail}")]
    ContradictoryBounds { detail: String },
    #[error("invalid environment variable '{var}'='{value}': {reason}")]
    InvalidEnvValue {
        var: String,
        value: String,
        reason: String,
    },
    #[error("invalid worker.toml key '{key}': {reason}")]
    InvalidTomlValue { key: String, reason: String },
}

/// Optional CLI overrides for the unified runtime tuning schema.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RuntimeTuningOverrides {
    pub vram_budget_mb: Option<u32>,
    pub moe_cpu_repack: Option<CpuRepackMode>,
    pub moe_vram_policy: Option<MoeVramPolicyKind>,
    pub prefill_chunk_size: Option<usize>,
    pub gpu_keepalive: Option<GpuKeepaliveMode>,
    pub calibrate_startup: Option<bool>,
    pub ram_page_cache_reserve_mb: Option<u64>,
}

/// Surrounding node configuration context used for cross-field validation.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ValidationContext {
    pub vram_headroom_mb: Option<u32>,
    pub contribute_ram_gb: Option<f64>,
    pub no_mmap: bool,
}

/// Resolved source metadata for each field in [`RuntimeTuningSchema`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeTuningSources {
    pub vram_budget_mb: ValueSource,
    pub moe_cpu_repack: ValueSource,
    pub moe_vram_policy: ValueSource,
    pub prefill_chunk_size: ValueSource,
    pub gpu_keepalive: ValueSource,
    pub calibrate_startup: ValueSource,
    pub ram_page_cache_reserve_mb: ValueSource,
}

/// Validated runtime tuning configuration resolved with `CLI > env > worker.toml > auto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeTuningSchema {
    pub vram_budget_mb: Option<u32>,
    pub moe_cpu_repack: CpuRepackMode,
    pub moe_vram_policy: MoeVramPolicyKind,
    pub prefill_chunk_size: Option<usize>,
    pub gpu_keepalive: GpuKeepaliveMode,
    pub calibrate_startup: bool,
    pub ram_page_cache_reserve_mb: Option<u64>,
}

impl Default for RuntimeTuningSchema {
    fn default() -> Self {
        Self {
            vram_budget_mb: None,
            moe_cpu_repack: CpuRepackMode::Auto,
            moe_vram_policy: MoeVramPolicyKind::Adaptive,
            prefill_chunk_size: None,
            gpu_keepalive: GpuKeepaliveMode::Off,
            calibrate_startup: true,
            ram_page_cache_reserve_mb: None,
        }
    }
}

/// Parse `--moe-vram-policy` (`adaptive` or `legacy`).
pub fn parse_moe_vram_policy(s: &str) -> Result<MoeVramPolicyKind, String> {
    s.parse::<MoeVramPolicyKind>()
}

/// Parse `--gpu-keepalive` (`off`, `auto`, `on`).
pub fn parse_gpu_keepalive(s: &str) -> Result<GpuKeepaliveMode, String> {
    s.parse::<GpuKeepaliveMode>()
}

/// Parse `--prefill-chunk-size` (`>= 1`).
pub fn parse_prefill_chunk_size(s: &str) -> Result<usize, String> {
    let trimmed = s.trim();
    let v: usize = trimmed
        .parse()
        .map_err(|_| format!("'{s}' is not a valid positive integer"))?;
    if v == 0 {
        return Err("--prefill-chunk-size must be >= 1".to_string());
    }
    Ok(v)
}

/// Parse boolean flag (`true`/`false`/`1`/`0`/`yes`/`no`/`on`/`off`).
pub fn parse_bool_flag(s: &str) -> Result<bool, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => Err(format!(
            "invalid boolean value '{other}'; expected true/false/1/0/yes/no/on/off"
        )),
    }
}

fn non_empty_env(env: &dyn EnvLookup, var: &str) -> Option<String> {
    env.get_var(var)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn parse_env_unsigned<T>(
    env: &dyn EnvLookup,
    var: &str,
    field: &str,
) -> Result<Option<T>, RuntimeSchemaError>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    let Some(raw) = non_empty_env(env, var) else {
        return Ok(None);
    };
    if let Ok(signed) = raw.parse::<i64>() {
        if signed < 0 {
            return Err(RuntimeSchemaError::NegativeReserve {
                field: field.to_string(),
                value: signed,
            });
        }
    }
    raw.parse::<T>()
        .map(Some)
        .map_err(|e| RuntimeSchemaError::InvalidEnvValue {
            var: var.to_string(),
            value: raw,
            reason: e.to_string(),
        })
}

fn parse_env_with<T>(
    env: &dyn EnvLookup,
    var: &str,
    parser: fn(&str) -> Result<T, String>,
) -> Result<Option<T>, RuntimeSchemaError> {
    let Some(raw) = non_empty_env(env, var) else {
        return Ok(None);
    };
    parser(&raw)
        .map(Some)
        .map_err(|reason| RuntimeSchemaError::InvalidEnvValue {
            var: var.to_string(),
            value: raw,
            reason,
        })
}
fn parse_toml_non_neg_i64(
    table: Option<&toml::map::Map<String, toml::Value>>,
    key: &str,
) -> Result<Option<u64>, RuntimeSchemaError> {
    let Some(v) = table.and_then(|t| t.get(key)) else {
        return Ok(None);
    };
    let Some(i) = v.as_integer() else {
        return Err(RuntimeSchemaError::InvalidTomlValue {
            key: key.to_string(),
            reason: "must be an integer".to_string(),
        });
    };
    if i < 0 {
        return Err(RuntimeSchemaError::NegativeReserve {
            field: key.to_string(),
            value: i,
        });
    }
    Ok(Some(i as u64))
}

fn parse_toml_str_with<T>(
    table: Option<&toml::map::Map<String, toml::Value>>,
    key: &str,
    parser: fn(&str) -> Result<T, String>,
) -> Result<Option<T>, RuntimeSchemaError> {
    let Some(v) = table.and_then(|t| t.get(key)) else {
        return Ok(None);
    };
    let Some(s) = v.as_str() else {
        return Err(RuntimeSchemaError::InvalidTomlValue {
            key: key.to_string(),
            reason: "must be a string".to_string(),
        });
    };
    parser(s)
        .map(Some)
        .map_err(|reason| RuntimeSchemaError::InvalidTomlValue {
            key: key.to_string(),
            reason,
        })
}

fn parse_toml_bool(
    table: Option<&toml::map::Map<String, toml::Value>>,
    key: &str,
) -> Result<Option<bool>, RuntimeSchemaError> {
    let Some(v) = table.and_then(|t| t.get(key)) else {
        return Ok(None);
    };
    v.as_bool()
        .map(Some)
        .ok_or_else(|| RuntimeSchemaError::InvalidTomlValue {
            key: key.to_string(),
            reason: "must be a boolean".to_string(),
        })
}

fn resolve_precedence_with_fallback<T>(
    cli: Option<T>,
    env: Option<T>,
    worker_toml: Option<T>,
    config_toml: Option<T>,
    default: T,
) -> (T, ValueSource) {
    if let Some(v) = cli {
        (v, ValueSource::Cli)
    } else if let Some(v) = env {
        (v, ValueSource::Env)
    } else if let Some(v) = worker_toml {
        (v, ValueSource::WorkerToml)
    } else if let Some(v) = config_toml {
        (v, ValueSource::ConfigToml)
    } else {
        (default, ValueSource::Auto)
    }
}

fn resolve_opt_precedence_with_fallback<T>(
    cli: Option<T>,
    env: Option<T>,
    worker_toml: Option<T>,
    config_toml: Option<T>,
) -> (Option<T>, ValueSource) {
    if let Some(v) = cli {
        (Some(v), ValueSource::Cli)
    } else if let Some(v) = env {
        (Some(v), ValueSource::Env)
    } else if let Some(v) = worker_toml {
        (Some(v), ValueSource::WorkerToml)
    } else if let Some(v) = config_toml {
        (Some(v), ValueSource::ConfigToml)
    } else {
        (None, ValueSource::Auto)
    }
}

impl RuntimeTuningSchema {
    /// Resolve all tuning fields enforcing `CLI > env > worker.toml > auto` and validate.
    pub fn resolve(
        cli: &RuntimeTuningOverrides,
        env: &dyn EnvLookup,
        toml: Option<&toml::map::Map<String, toml::Value>>,
        ctx: &ValidationContext,
    ) -> Result<(Self, RuntimeTuningSources), RuntimeSchemaError> {
        Self::resolve_with_config_toml(cli, env, toml, None, ctx)
    }

    /// Resolve all tuning fields enforcing `CLI > env > worker.toml > config.toml > auto` and validate.
    pub fn resolve_with_config_toml(
        cli: &RuntimeTuningOverrides,
        env: &dyn EnvLookup,
        toml: Option<&toml::map::Map<String, toml::Value>>,
        config_toml: Option<&RuntimeTuningOverrides>,
        ctx: &ValidationContext,
    ) -> Result<(Self, RuntimeTuningSources), RuntimeSchemaError> {
        let fallback = config_toml.cloned().unwrap_or_default();
        let env_vram_budget =
            parse_env_unsigned::<u32>(env, "HARMONY_VRAM_BUDGET_MB", "vram_budget_mb")?;
        let toml_vram_budget = match parse_toml_non_neg_i64(toml, "vram_budget_mb")? {
            Some(v) => {
                Some(
                    u32::try_from(v).map_err(|_| RuntimeSchemaError::InvalidTomlValue {
                        key: "vram_budget_mb".to_string(),
                        reason: "exceeds u32 range".to_string(),
                    })?,
                )
            }
            None => None,
        };
        let (vram_budget_mb, src_vram_budget) = resolve_opt_precedence_with_fallback(
            cli.vram_budget_mb,
            env_vram_budget,
            toml_vram_budget,
            fallback.vram_budget_mb,
        );

        let env_cpu_repack = parse_env_with(
            env,
            "HARMONY_MOE_CPU_REPACK",
            super::moe_args::parse_moe_cpu_repack,
        )?;
        let toml_cpu_repack = parse_toml_str_with(
            toml,
            "moe_cpu_repack",
            super::moe_args::parse_moe_cpu_repack,
        )?;
        let (moe_cpu_repack, src_cpu_repack) = resolve_precedence_with_fallback(
            cli.moe_cpu_repack,
            env_cpu_repack,
            toml_cpu_repack,
            fallback.moe_cpu_repack,
            CpuRepackMode::Auto,
        );

        let env_vram_policy =
            parse_env_with(env, "HARMONY_MOE_VRAM_POLICY", parse_moe_vram_policy)?;
        let toml_vram_policy = parse_toml_str_with(toml, "moe_vram_policy", parse_moe_vram_policy)?;
        let (moe_vram_policy, src_vram_policy) = resolve_precedence_with_fallback(
            cli.moe_vram_policy,
            env_vram_policy,
            toml_vram_policy,
            fallback.moe_vram_policy,
            MoeVramPolicyKind::Adaptive,
        );

        let env_prefill_chunk =
            parse_env_unsigned::<usize>(env, "HARMONY_PREFILL_CHUNK_SIZE", "prefill_chunk_size")?;
        let toml_prefill_chunk = match parse_toml_non_neg_i64(toml, "prefill_chunk_size")? {
            Some(v) => {
                Some(
                    usize::try_from(v).map_err(|_| RuntimeSchemaError::InvalidTomlValue {
                        key: "prefill_chunk_size".to_string(),
                        reason: "exceeds usize range".to_string(),
                    })?,
                )
            }
            None => None,
        };
        let (prefill_chunk_size, src_prefill_chunk) = resolve_opt_precedence_with_fallback(
            cli.prefill_chunk_size,
            env_prefill_chunk,
            toml_prefill_chunk,
            fallback.prefill_chunk_size,
        );

        let env_keepalive = parse_env_with(env, "HARMONY_GPU_KEEPALIVE", parse_gpu_keepalive)?;
        let toml_keepalive = parse_toml_str_with(toml, "gpu_keepalive", parse_gpu_keepalive)?;
        let (gpu_keepalive, src_keepalive) = resolve_precedence_with_fallback(
            cli.gpu_keepalive,
            env_keepalive,
            toml_keepalive,
            fallback.gpu_keepalive,
            GpuKeepaliveMode::Off,
        );

        let env_calibrate = parse_env_with(env, "HARMONY_CALIBRATE_STARTUP", parse_bool_flag)?;
        let toml_calibrate = parse_toml_bool(toml, "calibrate_startup")?;
        let (calibrate_startup, src_calibrate) = resolve_precedence_with_fallback(
            cli.calibrate_startup,
            env_calibrate,
            toml_calibrate,
            fallback.calibrate_startup,
            true,
        );

        let env_page_cache = parse_env_unsigned::<u64>(
            env,
            "HARMONY_RAM_PAGE_CACHE_RESERVE_MB",
            "ram_page_cache_reserve_mb",
        )?;
        let toml_page_cache = parse_toml_non_neg_i64(toml, "ram_page_cache_reserve_mb")?;
        let (ram_page_cache_reserve_mb, src_page_cache) = resolve_opt_precedence_with_fallback(
            cli.ram_page_cache_reserve_mb,
            env_page_cache,
            toml_page_cache,
            fallback.ram_page_cache_reserve_mb,
        );

        let schema = Self {
            vram_budget_mb,
            moe_cpu_repack,
            moe_vram_policy,
            prefill_chunk_size,
            gpu_keepalive,
            calibrate_startup,
            ram_page_cache_reserve_mb,
        };
        schema.validate(ctx)?;

        let sources = RuntimeTuningSources {
            vram_budget_mb: src_vram_budget,
            moe_cpu_repack: src_cpu_repack,
            moe_vram_policy: src_vram_policy,
            prefill_chunk_size: src_prefill_chunk,
            gpu_keepalive: src_keepalive,
            calibrate_startup: src_calibrate,
            ram_page_cache_reserve_mb: src_page_cache,
        };
        Ok((schema, sources))
    }

    /// Validate cross-field invariants and bounds on an already-constructed schema.
    pub fn validate(&self, ctx: &ValidationContext) -> Result<(), RuntimeSchemaError> {
        if self.prefill_chunk_size == Some(0) {
            return Err(RuntimeSchemaError::ZeroPrefillChunkSize);
        }
        if self.vram_budget_mb == Some(0) {
            return Err(RuntimeSchemaError::ZeroVramBudgetMb);
        }
        if let (Some(budget), Some(headroom)) = (self.vram_budget_mb, ctx.vram_headroom_mb) {
            if budget <= headroom {
                return Err(RuntimeSchemaError::ContradictoryBounds {
                    detail: format!(
                        "vram_budget_mb ({budget} MiB) must be greater than vram_headroom_mb ({headroom} MiB)"
                    ),
                });
            }
        }
        if let Some(reserve_mb) = self.ram_page_cache_reserve_mb {
            if ctx.no_mmap && reserve_mb > 0 {
                return Err(RuntimeSchemaError::ContradictoryBounds {
                    detail: format!(
                        "ram_page_cache_reserve_mb ({reserve_mb} MiB) cannot be > 0 when no_mmap is enabled"
                    ),
                });
            }
            if let Some(ram_gb) = ctx.contribute_ram_gb {
                if ram_gb.is_finite() && ram_gb > 0.0 && (reserve_mb as f64) >= ram_gb * 1024.0 {
                    return Err(RuntimeSchemaError::ContradictoryBounds {
                        detail: format!(
                            "ram_page_cache_reserve_mb ({reserve_mb} MiB) must be less than contribute_ram_gb ({ram_gb:.2} GiB)"
                        ),
                    });
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "runtime_schema_tests.rs"]
mod tests;
