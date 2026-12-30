//! Startup hardware micro-calibration cache keyed by GPU UUID, SM architecture,
//! driver version, CPU ISA, and power state (`P0`/`P2`/`P8`).

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;
use tracing::warn;

/// Current on-disk schema version for `calibration-v1.json`.
pub const CALIBRATION_CACHE_SCHEMA_VERSION: u32 = 1;

/// Default cache TTL (7 days).
pub const DEFAULT_CALIBRATION_TTL_SECS: u64 = 7 * 24 * 3600;

/// Bounded micro-calibration metrics collected once per hardware/driver/P-state fingerprint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationMetrics {
    pub gemv_gflops: f32,
    pub mem_bw_gbps: f32,
    pub router_ms: f32,
    pub best_cpu_repack: bool,
    pub p_state_tag: String,
}

impl CalibrationMetrics {
    /// Conservative uncalibrated fallback metrics when calibration is disabled or fails.
    pub fn uncalibrated_default(p_state_tag: &str) -> Self {
        Self {
            gemv_gflops: 100.0,
            mem_bw_gbps: 100.0,
            router_ms: 0.5,
            best_cpu_repack: false,
            p_state_tag: p_state_tag.to_string(),
        }
    }
}

/// Composite cache key uniquely identifying a hardware/driver/P-state configuration.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CalibrationKey {
    pub gpu_uuid: String,
    pub sm_arch: u32,
    pub driver_version: String,
    pub cpu_isa: String,
    pub p_state_tag: String,
}

/// Errors returned by a [`CalibrationProbe`] implementation.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CalibrationError {
    #[error("calibration probe failed: {0}")]
    ProbeFailed(String),
}

/// Bounded startup micro-calibration probe interface.
pub trait CalibrationProbe: Send + Sync {
    fn probe(&self, key: &CalibrationKey) -> Result<CalibrationMetrics, CalibrationError>;
}

/// Source of the returned calibration metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalibrationSource {
    CacheHit,
    ProbedAndCached,
    ProbedUncachedOnWriteError,
    DisabledDefault,
    ProbeFailedDefault,
}

/// Result of [`CalibrationCache::load_or_probe`].
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationOutcome {
    pub metrics: CalibrationMetrics,
    pub source: CalibrationSource,
}

/// Configuration for [`CalibrationCache`].
#[derive(Debug, Clone)]
pub struct CalibrationCacheConfig {
    pub cache_path: PathBuf,
    pub ttl_secs: u64,
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CalibrationCacheEntry {
    key: CalibrationKey,
    metrics: CalibrationMetrics,
    recorded_at_unix_secs: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CalibrationCacheFile {
    schema_version: u32,
    entries: Vec<CalibrationCacheEntry>,
}

impl Default for CalibrationCacheFile {
    fn default() -> Self {
        Self {
            schema_version: CALIBRATION_CACHE_SCHEMA_VERSION,
            entries: Vec::new(),
        }
    }
}

/// On-disk persistent calibration cache.
pub struct CalibrationCache {
    config: CalibrationCacheConfig,
}

impl CalibrationCache {
    /// Construct a new [`CalibrationCache`] with the provided configuration.
    pub fn new(config: CalibrationCacheConfig) -> Self {
        Self { config }
    }

    /// Look up cached calibration metrics for `key`, or run `probe` and persist the result.
    ///
    /// Corrupt/stale cache files fall back cleanly without panicking; probe failures
    /// degrade to [`CalibrationMetrics::uncalibrated_default`].
    pub fn load_or_probe(
        &self,
        key: &CalibrationKey,
        probe: &dyn CalibrationProbe,
        now_unix_secs: u64,
    ) -> CalibrationOutcome {
        if !self.config.enabled {
            return CalibrationOutcome {
                metrics: CalibrationMetrics::uncalibrated_default(&key.p_state_tag),
                source: CalibrationSource::DisabledDefault,
            };
        }

        let mut cache_file = load_cache_file(&self.config.cache_path);
        if let Some(entry) = cache_file.entries.iter().find(|e| {
            e.key == *key
                && now_unix_secs.saturating_sub(e.recorded_at_unix_secs) < self.config.ttl_secs
        }) {
            return CalibrationOutcome {
                metrics: entry.metrics.clone(),
                source: CalibrationSource::CacheHit,
            };
        }

        let metrics = match probe.probe(key) {
            Ok(m) => m,
            Err(err) => {
                warn!(
                    gpu_uuid = %key.gpu_uuid,
                    error = %err,
                    "startup calibration probe failed; using uncalibrated defaults"
                );
                return CalibrationOutcome {
                    metrics: CalibrationMetrics::uncalibrated_default(&key.p_state_tag),
                    source: CalibrationSource::ProbeFailedDefault,
                };
            }
        };

        cache_file.entries.retain(|e| e.key != *key);
        cache_file.entries.push(CalibrationCacheEntry {
            key: key.clone(),
            metrics: metrics.clone(),
            recorded_at_unix_secs: now_unix_secs,
        });

        let source = match write_cache_file_atomic(&self.config.cache_path, &cache_file) {
            Ok(()) => CalibrationSource::ProbedAndCached,
            Err(err) => {
                warn!(
                    path = %self.config.cache_path.display(),
                    error = %err,
                    "failed to persist calibration cache; continuing with probed metrics"
                );
                CalibrationSource::ProbedUncachedOnWriteError
            }
        };

        CalibrationOutcome { metrics, source }
    }
}

fn load_cache_file(path: &Path) -> CalibrationCacheFile {
    let raw = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(_) => return CalibrationCacheFile::default(),
    };
    match serde_json::from_str::<CalibrationCacheFile>(&raw) {
        Ok(file) if file.schema_version == CALIBRATION_CACHE_SCHEMA_VERSION => file,
        Ok(file) => {
            warn!(
                path = %path.display(),
                found_version = file.schema_version,
                expected_version = CALIBRATION_CACHE_SCHEMA_VERSION,
                "calibration cache schema version mismatch; resetting cache"
            );
            CalibrationCacheFile::default()
        }
        Err(err) => {
            warn!(
                path = %path.display(),
                error = %err,
                "corrupt calibration cache file; ignoring and re-probing"
            );
            CalibrationCacheFile::default()
        }
    }
}

fn write_cache_file_atomic(path: &Path, cache: &CalibrationCacheFile) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp_path = path.with_extension("json.part");
    let json = serde_json::to_string_pretty(cache)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    std::fs::write(&tmp_path, json)?;
    std::fs::rename(&tmp_path, path)?;
    Ok(())
}

#[cfg(test)]
#[path = "calibration_cache_tests.rs"]
mod tests;
