//! Harmony Sovereign node daemon: CLI, contributor profiling, and orchestration of
//! the control, compute and latency planes.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod audit;
pub mod audit_log;
pub mod cli;
pub mod client;
pub mod disco_settlement;
pub mod early_exit_handler;
pub mod gpu_power;
pub mod gpu_topology;
pub mod handler;
pub mod hf_fetch;
pub mod http_api;
pub mod lora_sync;
pub mod moe_migration;
pub mod onboarding;
pub mod orchestrator;
pub mod profiler;
pub mod rag;
pub mod rebalance_handler;
pub mod resource_ledger;
pub mod rlm_dispatch;
pub mod rlm_planner;
pub mod stage_chain;
pub mod supervisor;

pub use cli::{Config, NodeMode};
pub use orchestrator::{discover_local_runtimes, Orchestrator};
