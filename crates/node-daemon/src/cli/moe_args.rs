//! MoE CLI/environment flag parsers, validation, and [`MoeCliConfig`] (`M7.5`).

use crate::moe_migration::ExpertMigrationConfig;
use compute_plane::moe::DEFAULT_ACTIVATION_DECAY;
use latency_engine::moe_placement::{ExpertPlacementPolicy, MAX_EXPERT_REPLICA_SLOTS};
use protocol::moe::{CpuRepackMode, MoeSplitMode};
use tracing::warn;

/// Default maximum MoE expert migration bytes per window in MiB (`512 MiB`).
pub const DEFAULT_MOE_MAX_MIGRATION_MB: u64 = 512;
/// Default hot-expert replica cap (`2`).
pub const DEFAULT_MOE_EXPERT_REPLICAS: u16 = 2;

/// Validated MoE runtime configuration resolved from CLI flags and `HARMONY_MOE_*` env vars.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeCliConfig {
    /// MoE tensor partitioning mode (`auto`, `layer`, `role-aware`).
    pub split_mode: MoeSplitMode,
    /// CPU cache-line repacking policy (`off`, `auto`, `force`).
    pub cpu_repack: CpuRepackMode,
    /// Maximum replica slots per hot expert (`1..=MAX_EXPERT_REPLICA_SLOTS`).
    pub expert_replicas: u16,
    /// EWMA decay factor in `(0.0, 1.0]` for [`compute_plane::moe::ExpertActivationMap`].
    pub activation_decay: f64,
    /// Maximum expert migration budget per window in MiB (`>= 1`).
    pub max_migration_mb: u64,
    /// Optional host-RAM budget in MiB for the CPU MoE expert LRU cache (`None` = auto-budget from available RAM).
    pub cpu_cache_mb: Option<u64>,
}

impl Default for MoeCliConfig {
    fn default() -> Self {
        Self {
            split_mode: MoeSplitMode::Auto,
            cpu_repack: CpuRepackMode::Auto,
            expert_replicas: DEFAULT_MOE_EXPERT_REPLICAS,
            activation_decay: DEFAULT_ACTIVATION_DECAY,
            max_migration_mb: DEFAULT_MOE_MAX_MIGRATION_MB,
            cpu_cache_mb: None,
        }
    }
}

impl MoeCliConfig {
    /// Checked byte conversion (`max_migration_mb * 1024 * 1024`).
    pub fn max_migration_bytes(&self) -> Result<u64, String> {
        self.max_migration_mb
            .checked_mul(1024 * 1024)
            .ok_or_else(|| {
                format!(
                    "max_migration_mb {} overflows u64 bytes",
                    self.max_migration_mb
                )
            })
    }

    /// Build an [`ExpertPlacementPolicy`] honoring `self.expert_replicas`.
    pub fn to_placement_policy(&self) -> ExpertPlacementPolicy {
        ExpertPlacementPolicy {
            max_replicas: self.expert_replicas,
            ..ExpertPlacementPolicy::default()
        }
    }

    /// Build an [`ExpertMigrationConfig`] honoring `self.max_migration_mb` via checked arithmetic.
    pub fn to_migration_config(&self) -> Result<ExpertMigrationConfig, String> {
        let bytes = self.max_migration_bytes()?;
        Ok(ExpertMigrationConfig {
            max_migration_bytes_per_window: bytes,
            ..ExpertMigrationConfig::default()
        })
    }
}

/// Parse `--moe-split-mode` (`layer`, `role-aware`, `auto`).
pub fn parse_moe_split_mode(s: &str) -> Result<MoeSplitMode, String> {
    s.parse::<MoeSplitMode>().map_err(|e| e.to_string())
}

/// Parse `--moe-cpu-repack` (`off`, `auto`, `force`).
pub fn parse_moe_cpu_repack(s: &str) -> Result<CpuRepackMode, String> {
    s.parse::<CpuRepackMode>().map_err(|e| e.to_string())
}

/// Parse `--moe-expert-replicas` (`1..=MAX_EXPERT_REPLICA_SLOTS`).
pub fn parse_moe_expert_replicas(s: &str) -> Result<u16, String> {
    let v: u16 = s
        .trim()
        .parse()
        .map_err(|_| format!("'{s}' is not a valid u16"))?;
    if v == 0 || v > MAX_EXPERT_REPLICA_SLOTS {
        return Err(format!(
            "--moe-expert-replicas must be in 1..={MAX_EXPERT_REPLICA_SLOTS}, got {v}"
        ));
    }
    Ok(v)
}

/// Parse `--moe-activation-decay` (finite in `(0.0, 1.0]`).
pub fn parse_moe_activation_decay(s: &str) -> Result<f64, String> {
    let v: f64 = s
        .trim()
        .parse()
        .map_err(|_| format!("'{s}' is not a valid f64"))?;
    if !v.is_finite() || v <= 0.0 || v > 1.0 {
        return Err(format!(
            "--moe-activation-decay must be finite in (0.0, 1.0], got '{s}'"
        ));
    }
    Ok(v)
}

/// Parse `--moe-max-migration-mb` (`>= 1` with checked byte conversion).
pub fn parse_moe_max_migration_mb(s: &str) -> Result<u64, String> {
    let v: u64 = s
        .trim()
        .parse()
        .map_err(|_| format!("'{s}' is not a valid u64"))?;
    if v == 0 || v.checked_mul(1024 * 1024).is_none() {
        return Err(format!(
            "--moe-max-migration-mb must be >= 1 and fit in u64 bytes, got {v}"
        ));
    }
    Ok(v)
}

/// Resolve [`MoeCliConfig`] with CLI-over-env precedence and safe fallback on invalid env values.
pub fn resolve_moe_config(
    cli_split_mode: Option<MoeSplitMode>,
    cli_cpu_repack: Option<CpuRepackMode>,
    cli_expert_replicas: Option<u16>,
    cli_activation_decay: Option<f64>,
    cli_max_migration_mb: Option<u64>,
) -> MoeCliConfig {
    let split_mode = cli_split_mode
        .or_else(|| resolve_env("HARMONY_MOE_SPLIT_MODE", parse_moe_split_mode))
        .unwrap_or(MoeSplitMode::Auto);
    let cpu_repack = cli_cpu_repack
        .or_else(|| resolve_env("HARMONY_MOE_CPU_REPACK", parse_moe_cpu_repack))
        .unwrap_or(CpuRepackMode::Auto);
    let expert_replicas = cli_expert_replicas
        .or_else(|| resolve_env("HARMONY_MOE_EXPERT_REPLICAS", parse_moe_expert_replicas))
        .unwrap_or(DEFAULT_MOE_EXPERT_REPLICAS);
    let activation_decay = cli_activation_decay
        .or_else(|| resolve_env("HARMONY_MOE_ACTIVATION_DECAY", parse_moe_activation_decay))
        .unwrap_or(DEFAULT_ACTIVATION_DECAY);
    let max_migration_mb = cli_max_migration_mb
        .or_else(|| resolve_env("HARMONY_MOE_MAX_MIGRATION_MB", parse_moe_max_migration_mb))
        .unwrap_or(DEFAULT_MOE_MAX_MIGRATION_MB);

    MoeCliConfig {
        split_mode,
        cpu_repack,
        expert_replicas,
        activation_decay,
        max_migration_mb,
        cpu_cache_mb: resolve_env("HARMONY_MOE_CPU_CACHE_MB", parse_moe_max_migration_mb),
    }
}

fn resolve_env<T>(name: &str, parser: fn(&str) -> Result<T, String>) -> Option<T> {
    let raw = std::env::var(name).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match parser(trimmed) {
        Ok(val) => Some(val),
        Err(err) => {
            warn!(env = name, error = %err, "ignoring invalid MoE env var; using default");
            None
        }
    }
}

#[cfg(test)]
#[path = "moe_args_tests.rs"]
mod tests;
