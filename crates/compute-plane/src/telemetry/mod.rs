//! Phase-level timing and telemetry accounting for distributed inference steps.

pub mod phase_timer;

pub use phase_timer::{Clock, DecodePhaseMetrics, MockClock, MonotonicClock, StageTimer};
