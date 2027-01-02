//! Exact MiB VRAM budget clamping and structured clamp diagnostics.

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[cfg(test)]
#[path = "vram_budget_tests.rs"]
mod tests;

/// Reason explaining how [`clamp_vram_budget`] arrived at the final MiB budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClampReason {
    /// No explicit budget was requested; auto-sized to `physical_free_mb - reserve_mb`.
    AutoAvailable,
    /// Explicit budget fit within `physical_free_mb - reserve_mb`.
    WithinBudget,
    /// Explicit budget exceeded `physical_free_mb - reserve_mb` and was clamped down.
    ClampedToAvailable,
}

/// Result of clamping a requested or automatic VRAM budget against physical free VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClampedVramBudget {
    pub requested_mb: Option<u64>,
    pub physical_free_mb: u64,
    pub reserve_mb: u64,
    pub clamped_mb: u64,
    pub reason: ClampReason,
}

/// Error returned when available VRAM cannot satisfy the mandatory reserve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum VramBudgetError {
    #[error(
        "insufficient free VRAM: physical_free_mb={physical_free_mb} <= reserve_mb={reserve_mb}"
    )]
    InsufficientFreeVram {
        physical_free_mb: u64,
        reserve_mb: u64,
    },
    #[error("requested VRAM budget must be > 0 MiB when explicitly specified")]
    ZeroRequestedBudget,
}

/// Clamp `requested_mb` against `physical_free_mb.saturating_sub(reserve_mb)`.
pub fn clamp_vram_budget(
    requested_mb: Option<u64>,
    physical_free_mb: u64,
    reserve_mb: u64,
) -> Result<ClampedVramBudget, VramBudgetError> {
    if physical_free_mb <= reserve_mb {
        return Err(VramBudgetError::InsufficientFreeVram {
            physical_free_mb,
            reserve_mb,
        });
    }
    let max_usable = physical_free_mb - reserve_mb;
    let (clamped_mb, reason) = match requested_mb {
        None => (max_usable, ClampReason::AutoAvailable),
        Some(0) => return Err(VramBudgetError::ZeroRequestedBudget),
        Some(req) if req <= max_usable => (req, ClampReason::WithinBudget),
        Some(_) => (max_usable, ClampReason::ClampedToAvailable),
    };
    Ok(ClampedVramBudget {
        requested_mb,
        physical_free_mb,
        reserve_mb,
        clamped_mb,
        reason,
    })
}
