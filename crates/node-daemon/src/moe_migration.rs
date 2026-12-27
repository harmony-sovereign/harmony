//! Rate-limited lazy MoE expert migration planner & air-gapped shard gate (`M7.4`).
//!
//! Enforces `max_migration_bytes_per_window` (checked arithmetic), `min_dwell_steps`,
//! and hysteresis cooldown windows; blocks migration onto degraded/relayed links when
//! a healthy replica already covers the expert; gates every cross-host shard activation
//! through `M1`'s `ManifestSignatureVerifier` + `SHA256SUMS` (`PureSafeReader`); and
//! sanitizes all cross-peer error payloads through `M3`'s `sanitize_peer_error`.

use compute_plane::path_safety::{
    parse_sha256sums_manifest, validate_contained_file_with_security, validate_relative_filename,
    verify_file_checksum_against_manifest, GgufStorageMode, ManifestSignatureVerifier,
    ModelLoadSecurity, SHA256SUMS_FILENAMES,
};
use latency_engine::{DeviceProfile, LinkQualityEstimator, LinkStabilityState};
use protocol::error::sanitize_peer_error;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Default maximum bytes migrated per hysteresis window (`512 MiB`).
pub const DEFAULT_MAX_MIGRATION_BYTES_PER_WINDOW: u64 = 512 * 1024 * 1024;
/// Default minimum dwell steps before an expert may migrate again.
pub const DEFAULT_MIN_DWELL_STEPS: u64 = 16;
/// Default cooldown windows after an expert migration.
pub const DEFAULT_COOLDOWN_WINDOWS: u64 = 2;

/// Typed errors returned by [`ExpertMigrationController`] and shard verification.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum MoeMigrationError {
    /// Invalid migration configuration.
    #[error("invalid MoE migration config: {0}")]
    InvalidConfig(String),
    /// Checked byte budget arithmetic overflowed.
    #[error("checked arithmetic overflow in MoE migration budget")]
    ArithmeticOverflow,
    /// Air-gapped signature verification is required but no verifier or `.sig` file was provided.
    #[error("Ed25519 manifest signature required for cross-host expert shard activation")]
    SignatureRequired,
    /// Shard checksum, path containment, or Ed25519 signature verification failed.
    #[error("expert shard verification failed: {0}")]
    VerificationFailed(String),
    /// Sanitized cross-peer migration transport error.
    #[error("{0}")]
    PeerTransport(String),
}

/// Configuration for rate-limited lazy expert migration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertMigrationConfig {
    /// Hard cap on bytes migrated within a single window.
    pub max_migration_bytes_per_window: u64,
    /// Minimum inference steps before the same `(layer_idx, expert_idx)` can migrate again.
    pub min_dwell_steps: u64,
    /// Cooldown windows enforced after a migration completes.
    pub cooldown_windows: u64,
    /// Require Ed25519 `SHA256SUMS.sig` verification before activating migrated shards.
    pub require_manifest_signature: bool,
}

impl Default for ExpertMigrationConfig {
    fn default() -> Self {
        Self {
            max_migration_bytes_per_window: DEFAULT_MAX_MIGRATION_BYTES_PER_WINDOW,
            min_dwell_steps: DEFAULT_MIN_DWELL_STEPS,
            cooldown_windows: DEFAULT_COOLDOWN_WINDOWS,
            require_manifest_signature: true,
        }
    }
}

impl ExpertMigrationConfig {
    /// Validate migration rate-limit configuration.
    pub fn validate(&self) -> Result<(), MoeMigrationError> {
        if self.max_migration_bytes_per_window == 0 {
            return Err(MoeMigrationError::InvalidConfig(
                "max_migration_bytes_per_window must be >= 1".to_string(),
            ));
        }
        Ok(())
    }
}

/// Candidate cross-host expert migration request.
#[derive(Debug, Clone, PartialEq)]
pub struct MigrationCandidate {
    pub layer_idx: u16,
    pub expert_idx: u16,
    pub source_peer_id: String,
    pub target_peer_id: String,
    pub shard_bytes: u64,
    pub priority_score: f64,
    pub already_covered_by_healthy_replica: bool,
}

/// Approved migration item inside an [`ExpertMigrationPlan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedExpertMigration {
    pub layer_idx: u16,
    pub expert_idx: u16,
    pub source_peer_id: String,
    pub target_peer_id: String,
    pub shard_bytes: u64,
}

/// Rate-limited migration plan for a single window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertMigrationPlan {
    pub window_idx: u64,
    pub planned: Vec<PlannedExpertMigration>,
    pub total_bytes: u64,
    pub skipped_dwell_or_cooldown: usize,
    pub skipped_rate_limit: usize,
    pub skipped_degraded_link: usize,
}

/// Rate-limited lazy expert migration controller with hysteresis and air-gapped security gates.
#[derive(Debug, Clone)]
pub struct ExpertMigrationController {
    config: ExpertMigrationConfig,
    last_migration_step: HashMap<(u16, u16), u64>,
    cooldown_until_window: HashMap<(u16, u16), u64>,
}

impl ExpertMigrationController {
    /// Construct a validated [`ExpertMigrationController`].
    pub fn new(config: ExpertMigrationConfig) -> Result<Self, MoeMigrationError> {
        config.validate()?;
        Ok(Self {
            config,
            last_migration_step: HashMap::new(),
            cooldown_until_window: HashMap::new(),
        })
    }

    /// Return the active migration configuration.
    pub fn config(&self) -> &ExpertMigrationConfig {
        &self.config
    }

    /// Plan rate-limited, hysteresis-guarded expert migrations for `current_window`.
    pub fn plan_migrations(
        &mut self,
        current_step: u64,
        current_window: u64,
        is_moe_model: bool,
        candidates: &[MigrationCandidate],
        link_estimator: Option<&LinkQualityEstimator>,
        target_profiles: &[DeviceProfile],
    ) -> Result<ExpertMigrationPlan, MoeMigrationError> {
        if !is_moe_model {
            return Ok(ExpertMigrationPlan {
                window_idx: current_window,
                planned: Vec::new(),
                total_bytes: 0,
                skipped_dwell_or_cooldown: 0,
                skipped_rate_limit: 0,
                skipped_degraded_link: 0,
            });
        }

        let mut sorted: Vec<&MigrationCandidate> = candidates.iter().collect();
        sorted.sort_by(|a, b| {
            let sa = if a.priority_score.is_finite() {
                a.priority_score
            } else {
                0.0
            };
            let sb = if b.priority_score.is_finite() {
                b.priority_score
            } else {
                0.0
            };
            sb.total_cmp(&sa)
                .then_with(|| a.layer_idx.cmp(&b.layer_idx))
                .then_with(|| a.expert_idx.cmp(&b.expert_idx))
                .then_with(|| a.target_peer_id.cmp(&b.target_peer_id))
        });

        let mut planned = Vec::new();
        let mut total_bytes = 0_u64;
        let mut skipped_dwell_or_cooldown = 0_usize;
        let mut skipped_rate_limit = 0_usize;
        let mut skipped_degraded_link = 0_usize;

        for cand in sorted {
            let key = (cand.layer_idx, cand.expert_idx);
            if let Some(&last_step) = self.last_migration_step.get(&key) {
                if current_step.saturating_sub(last_step) < self.config.min_dwell_steps {
                    skipped_dwell_or_cooldown += 1;
                    continue;
                }
            }
            if let Some(&cooldown_until) = self.cooldown_until_window.get(&key) {
                if current_window < cooldown_until {
                    skipped_dwell_or_cooldown += 1;
                    continue;
                }
            }

            if is_link_unsuitable(cand, link_estimator, target_profiles) {
                skipped_degraded_link += 1;
                continue;
            }

            let next_total = total_bytes
                .checked_add(cand.shard_bytes)
                .ok_or(MoeMigrationError::ArithmeticOverflow)?;
            if next_total > self.config.max_migration_bytes_per_window {
                skipped_rate_limit += 1;
                continue;
            }

            total_bytes = next_total;
            self.last_migration_step.insert(key, current_step);
            self.cooldown_until_window.insert(
                key,
                current_window.saturating_add(self.config.cooldown_windows),
            );
            planned.push(PlannedExpertMigration {
                layer_idx: cand.layer_idx,
                expert_idx: cand.expert_idx,
                source_peer_id: cand.source_peer_id.clone(),
                target_peer_id: cand.target_peer_id.clone(),
                shard_bytes: cand.shard_bytes,
            });
        }

        Ok(ExpertMigrationPlan {
            window_idx: current_window,
            planned,
            total_bytes,
            skipped_dwell_or_cooldown,
            skipped_rate_limit,
            skipped_degraded_link,
        })
    }

    /// Gate a cross-host expert shard through `M1`'s `SHA256SUMS` + Ed25519
    /// [`ManifestSignatureVerifier`] using [`GgufStorageMode::PureSafeReader`] (`--no-mmap`)
    /// before marking the migrated replica active.
    pub fn verify_and_activate_expert_shard(
        &self,
        shard_dir: &Path,
        shard_filename: &str,
        verifier: Option<&ManifestSignatureVerifier>,
    ) -> Result<PathBuf, MoeMigrationError> {
        validate_relative_filename(shard_filename).map_err(|e| {
            MoeMigrationError::VerificationFailed(sanitize_migration_peer_error(&e.to_string()))
        })?;

        let security = ModelLoadSecurity::default()
            .with_containment_root(shard_dir)
            .with_require_checksums(true)
            .with_gguf_storage_mode(GgufStorageMode::PureSafeReader);

        let manifest_name = SHA256SUMS_FILENAMES
            .iter()
            .find(|name| shard_dir.join(name).exists())
            .copied()
            .ok_or_else(|| {
                MoeMigrationError::VerificationFailed(
                    "missing SHA256SUMS manifest in expert shard directory".to_string(),
                )
            })?;

        let manifest_path = validate_contained_file_with_security(
            shard_dir,
            manifest_name,
            &security,
        )
        .map_err(|e| {
            MoeMigrationError::VerificationFailed(sanitize_migration_peer_error(&e.to_string()))
        })?;

        if self.config.require_manifest_signature {
            let verifier = verifier.ok_or(MoeMigrationError::SignatureRequired)?;
            let sig_name = format!("{manifest_name}.sig");
            let sig_path = validate_contained_file_with_security(shard_dir, &sig_name, &security)
                .map_err(|_| MoeMigrationError::SignatureRequired)?;
            verifier
                .verify_manifest_file(&manifest_path, &sig_path)
                .map_err(|e| {
                    MoeMigrationError::VerificationFailed(sanitize_migration_peer_error(
                        &e.to_string(),
                    ))
                })?;
        }

        let manifest_text = std::fs::read_to_string(&manifest_path).map_err(|e| {
            MoeMigrationError::VerificationFailed(sanitize_migration_peer_error(&e.to_string()))
        })?;
        let manifest = parse_sha256sums_manifest(&manifest_text).map_err(|e| {
            MoeMigrationError::VerificationFailed(sanitize_migration_peer_error(&e.to_string()))
        })?;

        let shard_path = validate_contained_file_with_security(
            shard_dir,
            shard_filename,
            &security,
        )
        .map_err(|e| {
            MoeMigrationError::VerificationFailed(sanitize_migration_peer_error(&e.to_string()))
        })?;
        verify_file_checksum_against_manifest(
            shard_filename,
            &shard_path,
            Some(&manifest),
            true,
            true,
        )
        .map_err(|e| {
            MoeMigrationError::VerificationFailed(sanitize_migration_peer_error(&e.to_string()))
        })?;

        Ok(shard_path)
    }
}

fn is_link_unsuitable(
    cand: &MigrationCandidate,
    link_estimator: Option<&LinkQualityEstimator>,
    target_profiles: &[DeviceProfile],
) -> bool {
    let target_sanitized = target_profiles
        .iter()
        .find(|p| p.peer_id == cand.target_peer_id)
        .and_then(DeviceProfile::sanitize);

    let Some(prof) = target_sanitized else {
        return true;
    };

    let degraded = link_estimator
        .and_then(|est| est.snapshot(&cand.target_peer_id))
        .is_some_and(|snap| snap.stability == LinkStabilityState::Degraded)
        || prof.relayed_hops > 0
        || prof.link_loss_rate > 0.01;

    degraded && cand.already_covered_by_healthy_replica
}

/// Sanitize a raw internal or transport error string for cross-peer MoE migration messages.
pub fn sanitize_migration_peer_error(raw: &str) -> String {
    sanitize_peer_error("moe_migration", raw)
}

/// Wrap a raw cross-peer migration/RPC failure into a sanitized [`MoeMigrationError::PeerTransport`].
pub fn format_peer_migration_error(raw: &str) -> MoeMigrationError {
    MoeMigrationError::PeerTransport(sanitize_migration_peer_error(raw))
}

#[cfg(test)]
#[path = "moe_migration_tests.rs"]
mod tests;
