//! Same-host cross-process resource ledger, page-cache-safe RAM budgeting,
//! and exact MiB VRAM clamping for co-located Harmony workers.

pub mod ledger;
pub mod os_shim;
pub mod vram_budget;

pub use ledger::{
    compute_ram_pledge, default_ledger_path, HostMemoryProbe, HostMemorySample, PidLivenessChecker,
    RamPledgeConfig, RamPledgePlan, ResourceError, ResourceLease, ResourceLeaseGuard,
    ResourceLedger, ResourceLedgerConfig,
};
pub use os_shim::{OsPidLivenessChecker, SysinfoHostMemoryProbe};
pub use vram_budget::{clamp_vram_budget, ClampReason, ClampedVramBudget, VramBudgetError};
