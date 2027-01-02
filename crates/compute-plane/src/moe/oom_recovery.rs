//! On-OOM LRU eviction, bounded GPU retry, and CPU fallback for MoE execution (`C2`).
//!
//! Detects CUDA/Metal out-of-memory errors, evicts LRU experts from
//! [`BoundedGpuExpertPool`] without panicking, retries once on GPU, and falls
//! back to CPU expert execution on persistent OOM.

use crate::moe::vram_cache::{BoundedGpuExpertPool, EvictionReport, ExpertCacheStore};
use std::sync::{Mutex, PoisonError};
use tracing::warn;

const MIN_OOM_EVICT_BYTES: u64 = 128 * 1024 * 1024;

/// Summary of an OOM recovery sequence for telemetry and logging.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OomRecoveryReport {
    /// Number of OOM recovery events triggered (`0` if attempt 1 succeeded).
    pub oom_recoveries: u64,
    /// Total GPU expert entries evicted across recovery passes.
    pub evicted_experts: usize,
    /// Total VRAM bytes reclaimed from [`BoundedGpuExpertPool`].
    pub reclaimed_bytes: u64,
    /// `true` if GPU retry still OOM'd (or nothing could be evicted) and CPU fallback ran.
    pub fell_back_to_cpu: bool,
}

/// Returns `true` when `err` represents a CUDA or Metal device out-of-memory failure.
pub fn is_device_oom_error(err: &candle_core::Error) -> bool {
    let lower = err.to_string().to_ascii_lowercase();
    lower.contains("cuda_error_out_of_memory")
        || lower.contains("out of memory")
        || (lower.contains("metal")
            && (lower.contains("insufficient memory") || lower.contains("allocation failed")))
}

/// Compute the minimum bytes to evict on a MoE OOM event: `max(4 * single_expert_bytes, 128 MiB)`.
pub fn recompute_evict_target(single_expert_bytes: u64) -> u64 {
    single_expert_bytes
        .saturating_mul(4)
        .max(MIN_OOM_EVICT_BYTES)
}

/// Execute `gpu_op` with bounded on-OOM LRU eviction, one GPU retry, and CPU fallback.
///
/// Non-OOM errors fail fast on the first attempt without evicting or invoking `cpu_fallback`.
pub fn execute_with_oom_recovery<W, T, FGpu, FCpu>(
    pool: &Mutex<BoundedGpuExpertPool<W>>,
    min_evict_bytes: u64,
    layer_idx: u16,
    op_name: &str,
    mut gpu_op: FGpu,
    mut cpu_fallback: FCpu,
) -> Result<(T, OomRecoveryReport), candle_core::Error>
where
    W: Send + Sync,
    FGpu: FnMut() -> Result<T, candle_core::Error>,
    FCpu: FnMut() -> Result<T, candle_core::Error>,
{
    execute_with_oom_recovery_inner(
        &|bytes| {
            let mut guard = pool.lock().unwrap_or_else(PoisonError::into_inner);
            let report = guard.clear_layer_or_all_on_oom(bytes);
            guard.record_oom_recovery();
            report
        },
        &|bytes| {
            let mut guard = pool.lock().unwrap_or_else(PoisonError::into_inner);
            guard.clear_layer_or_all_on_oom(bytes)
        },
        min_evict_bytes,
        layer_idx,
        op_name,
        &mut gpu_op,
        &mut cpu_fallback,
    )
}

fn execute_with_oom_recovery_inner<T>(
    evict_and_record: &dyn Fn(u64) -> EvictionReport,
    evict_all: &dyn Fn(u64) -> EvictionReport,
    min_evict_bytes: u64,
    layer_idx: u16,
    op_name: &str,
    gpu_op: &mut dyn FnMut() -> Result<T, candle_core::Error>,
    cpu_fallback: &mut dyn FnMut() -> Result<T, candle_core::Error>,
) -> Result<(T, OomRecoveryReport), candle_core::Error> {
    match gpu_op() {
        Ok(val) => Ok((val, OomRecoveryReport::default())),
        Err(err) if !is_device_oom_error(&err) => Err(err),
        Err(_oom_err) => {
            let first_evict = evict_and_record(min_evict_bytes);
            warn!(
                layer = layer_idx,
                op = op_name,
                evicted_experts = first_evict.evicted_count,
                reclaimed_mb = first_evict.evicted_bytes as f64 / (1024.0 * 1024.0),
                "device OOM during MoE execution; evicted LRU GPU experts"
            );

            let mut total_evicted = first_evict.evicted_count;
            let mut total_reclaimed = first_evict.evicted_bytes;

            if first_evict.evicted_count > 0 {
                match gpu_op() {
                    Ok(val) => {
                        return Ok((
                            val,
                            OomRecoveryReport {
                                oom_recoveries: 1,
                                evicted_experts: total_evicted,
                                reclaimed_bytes: total_reclaimed,
                                fell_back_to_cpu: false,
                            },
                        ));
                    }
                    Err(err2) if !is_device_oom_error(&err2) => return Err(err2),
                    Err(_oom_err2) => {}
                }
            }

            let extra_evict = evict_all(u64::MAX);
            total_evicted = total_evicted.saturating_add(extra_evict.evicted_count);
            total_reclaimed = total_reclaimed.saturating_add(extra_evict.evicted_bytes);
            warn!(
                layer = layer_idx,
                op = op_name,
                extra_evicted = extra_evict.evicted_count,
                total_reclaimed_mb = total_reclaimed as f64 / (1024.0 * 1024.0),
                "persistent device OOM; falling back to CPU expert execution"
            );

            let fallback_val = cpu_fallback()?;
            Ok((
                fallback_val,
                OomRecoveryReport {
                    oom_recoveries: 1,
                    evicted_experts: total_evicted,
                    reclaimed_bytes: total_reclaimed,
                    fell_back_to_cpu: true,
                },
            ))
        }
    }
}
