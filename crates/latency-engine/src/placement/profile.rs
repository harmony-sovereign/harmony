//! Sanitized device hardware profiles and byte-accurate model layer footprints.

use super::planner::PlacementError;

/// Minimum clamped memory bandwidth (GB/s) to prevent divide-by-zero or `Inf` latency poisoning.
pub const MIN_MEMORY_BW_GBPS: f64 = 0.5;
/// Maximum clamped memory bandwidth (GB/s).
pub const MAX_MEMORY_BW_GBPS: f64 = 10_000.0;
/// Minimum clamped compute throughput (TFLOPS).
pub const MIN_COMPUTE_TFLOPS: f64 = 0.01;
/// Maximum clamped compute throughput (TFLOPS).
pub const MAX_COMPUTE_TFLOPS: f64 = 10_000.0;
/// Maximum clamped RTT (ms) for rogue-metric defense.
pub const MAX_LINK_RTT_MS: f64 = 10_000.0;
/// Maximum clamped jitter (ms) for rogue-metric defense.
pub const MAX_LINK_JITTER_MS: f64 = 5_000.0;
/// Maximum clamped memory capacity (16 TiB) to guard against `u64::MAX` overflow attempts.
pub const MAX_DEVICE_MEMORY_BYTES: u64 = 16 * 1024 * 1024 * 1024 * 1024;

/// Hardware execution tier of a cluster device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DeviceTier {
    /// Dedicated GPU VRAM (fastest tier, prioritized before any spillover).
    GpuVram,
    /// Unified memory or host RAM spillover tier.
    UnifiedOrHostRam,
    /// CPU-only worker tier (slowest tier, pruned unless needed for capacity).
    CpuOnly,
}

/// Raw advertised hardware and link profile for a single device/peer (`N >= 1`).
///
/// All peer-advertised numeric fields are treated as untrusted input and must be
/// validated via [`DeviceProfile::sanitize`] before planning.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceProfile {
    pub peer_id: String,
    pub host_id: String,
    pub tier: DeviceTier,
    pub free_vram_bytes: u64,
    pub kv_headroom_bytes: u64,
    pub free_ram_bytes: u64,
    pub allow_ram_spillover: bool,
    /// Optional identifier for a shared physical memory pool (e.g. unified APU/SoC RAM)
    /// so capacity is counted at most once across devices sharing the pool.
    pub shared_memory_pool_id: Option<String>,
    pub memory_bw_gbps: f64,
    pub compute_tflops: f64,
    pub link_rtt_ms: f64,
    pub link_jitter_ms: f64,
    pub link_loss_rate: f32,
    pub retransmit_rate: f32,
    pub direct_hops: u32,
    pub relayed_hops: u32,
    pub is_local_loopback: bool,
    pub authenticated: bool,
    pub healthy: bool,
    pub max_layers_cap: Option<u16>,
}

impl Default for DeviceProfile {
    fn default() -> Self {
        Self {
            peer_id: String::new(),
            host_id: String::new(),
            tier: DeviceTier::GpuVram,
            free_vram_bytes: 0,
            kv_headroom_bytes: 0,
            free_ram_bytes: 0,
            allow_ram_spillover: false,
            shared_memory_pool_id: None,
            memory_bw_gbps: 200.0,
            compute_tflops: 10.0,
            link_rtt_ms: 0.5,
            link_jitter_ms: 0.1,
            link_loss_rate: 0.0,
            retransmit_rate: 0.0,
            direct_hops: 1,
            relayed_hops: 0,
            is_local_loopback: false,
            authenticated: true,
            healthy: true,
            max_layers_cap: None,
        }
    }
}

/// Validated, bounded, and overflow-safe device profile ready for placement scoring.
#[derive(Debug, Clone, PartialEq)]
pub struct SanitizedDeviceProfile {
    pub peer_id: String,
    pub host_id: String,
    pub tier: DeviceTier,
    pub usable_vram_bytes: u64,
    pub usable_ram_bytes: u64,
    pub shared_memory_pool_id: Option<String>,
    pub memory_bw_gbps: f64,
    pub compute_tflops: f64,
    pub link_rtt_ms: f64,
    pub link_jitter_ms: f64,
    pub link_loss_rate: f32,
    pub retransmit_rate: f32,
    pub direct_hops: u32,
    pub relayed_hops: u32,
    pub is_local_loopback: bool,
    pub max_layers_cap: Option<u16>,
}

impl SanitizedDeviceProfile {
    /// Total usable memory bytes for this device's tier.
    pub fn usable_bytes(&self) -> u64 {
        match self.tier {
            DeviceTier::GpuVram => self.usable_vram_bytes,
            DeviceTier::UnifiedOrHostRam | DeviceTier::CpuOnly => self.usable_ram_bytes,
        }
    }
}

fn clamp_finite_f64(val: f64, min: f64, max: f64, fallback: f64) -> f64 {
    if val.is_finite() {
        val.clamp(min, max)
    } else {
        fallback
    }
}

impl DeviceProfile {
    /// Validate authentication/health and clamp all untrusted numeric metrics.
    ///
    /// Returns `None` when the device is unauthenticated, unhealthy, has an empty
    /// `peer_id`, or has zero usable memory for its tier.
    pub fn sanitize(&self) -> Option<SanitizedDeviceProfile> {
        if self.peer_id.trim().is_empty() || !self.authenticated || !self.healthy {
            return None;
        }

        let capped_vram = self.free_vram_bytes.min(MAX_DEVICE_MEMORY_BYTES);
        let usable_vram_bytes = capped_vram.saturating_sub(self.kv_headroom_bytes);

        let capped_ram = self.free_ram_bytes.min(MAX_DEVICE_MEMORY_BYTES);
        let usable_ram_bytes = if self.allow_ram_spillover || self.tier != DeviceTier::GpuVram {
            capped_ram
        } else {
            0
        };

        let effective_usable = match self.tier {
            DeviceTier::GpuVram => usable_vram_bytes,
            DeviceTier::UnifiedOrHostRam | DeviceTier::CpuOnly => usable_ram_bytes,
        };
        if effective_usable == 0 {
            return None;
        }

        let host_id = if self.host_id.trim().is_empty() {
            self.peer_id.clone()
        } else {
            self.host_id.clone()
        };

        let (default_bw, default_tflops) = match self.tier {
            DeviceTier::GpuVram => (100.0, 5.0),
            DeviceTier::UnifiedOrHostRam => (40.0, 1.0),
            DeviceTier::CpuOnly => (25.0, 0.5),
        };

        let memory_bw_gbps = clamp_finite_f64(
            self.memory_bw_gbps,
            MIN_MEMORY_BW_GBPS,
            MAX_MEMORY_BW_GBPS,
            default_bw,
        );
        let compute_tflops = clamp_finite_f64(
            self.compute_tflops,
            MIN_COMPUTE_TFLOPS,
            MAX_COMPUTE_TFLOPS,
            default_tflops,
        );
        let link_rtt_ms = if self.is_local_loopback {
            0.05
        } else {
            clamp_finite_f64(self.link_rtt_ms, 0.0, MAX_LINK_RTT_MS, MAX_LINK_RTT_MS)
        };
        let link_jitter_ms = if self.is_local_loopback {
            0.0
        } else {
            clamp_finite_f64(
                self.link_jitter_ms,
                0.0,
                MAX_LINK_JITTER_MS,
                MAX_LINK_JITTER_MS,
            )
        };
        let link_loss_rate = if self.is_local_loopback {
            0.0
        } else {
            clamp_rate_f32(self.link_loss_rate)
        };
        let retransmit_rate = if self.is_local_loopback {
            0.0
        } else {
            clamp_rate_f32(self.retransmit_rate)
        };

        Some(SanitizedDeviceProfile {
            peer_id: self.peer_id.clone(),
            host_id,
            tier: self.tier,
            usable_vram_bytes,
            usable_ram_bytes,
            shared_memory_pool_id: self.shared_memory_pool_id.clone(),
            memory_bw_gbps,
            compute_tflops,
            link_rtt_ms,
            link_jitter_ms,
            link_loss_rate,
            retransmit_rate,
            direct_hops: self.direct_hops,
            relayed_hops: self.relayed_hops,
            is_local_loopback: self.is_local_loopback,
            max_layers_cap: self.max_layers_cap.filter(|&c| c > 0),
        })
    }
}

fn clamp_rate_f32(val: f32) -> f32 {
    if val.is_finite() {
        val.clamp(0.0, 1.0)
    } else {
        1.0
    }
}

/// Byte-accurate per-layer model and KV-cache footprint used by [`super::HaldaPlacementPlanner`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelLayerFootprint {
    pub total_layers: u16,
    /// Exact per-layer weight bytes (from `M1` `ModelMemoryProfile::per_layer_weight_bytes_exact`).
    pub per_layer_weight_bytes: Vec<u64>,
    /// Fallback uniform per-layer weight bytes when `per_layer_weight_bytes` is empty or shorter.
    pub default_layer_weight_bytes: u64,
    /// Per-token per-layer KV cache bytes (from `M2` `KvCacheConfig`).
    pub kv_bytes_per_token_per_layer: u64,
    /// Target KV sequence length per active session used for capacity budgeting.
    pub target_kv_tokens: u32,
    /// Extra Stage-0 embedding bytes (deducted when a slice starts at layer `0`).
    pub stage0_overhead_bytes: u64,
    /// Extra tail `lm_head` / norm bytes (deducted when a slice ends at `total_layers`).
    pub tail_overhead_bytes: u64,
}

impl ModelLayerFootprint {
    /// Total bytes (weights + KV budget) required by layer `layer_idx`.
    pub fn layer_total_bytes(&self, layer_idx: u16) -> Result<u64, PlacementError> {
        let weight = self
            .per_layer_weight_bytes
            .get(usize::from(layer_idx))
            .copied()
            .unwrap_or(self.default_layer_weight_bytes);
        let kv = self
            .kv_bytes_per_token_per_layer
            .checked_mul(u64::from(self.target_kv_tokens))
            .ok_or(PlacementError::ArithmeticOverflow)?;
        weight
            .checked_add(kv)
            .ok_or(PlacementError::ArithmeticOverflow)
    }

    /// Total bytes required by contiguous half-open slice `[start, end)`.
    pub fn slice_total_bytes(&self, start: u16, end: u16) -> Result<u64, PlacementError> {
        if start >= end || end > self.total_layers {
            return Err(PlacementError::PlanInvariantViolation(format!(
                "invalid slice [{start}, {end}) for total_layers {}",
                self.total_layers
            )));
        }
        let mut total = 0u64;
        for idx in start..end {
            total = total
                .checked_add(self.layer_total_bytes(idx)?)
                .ok_or(PlacementError::ArithmeticOverflow)?;
        }
        if start == 0 {
            total = total
                .checked_add(self.stage0_overhead_bytes)
                .ok_or(PlacementError::ArithmeticOverflow)?;
        }
        if end == self.total_layers {
            total = total
                .checked_add(self.tail_overhead_bytes)
                .ok_or(PlacementError::ArithmeticOverflow)?;
        }
        Ok(total)
    }

    /// Average bytes per layer across `[0, total_layers)` for latency scoring.
    pub fn average_layer_bytes(&self) -> Result<u64, PlacementError> {
        if self.total_layers == 0 {
            return Err(PlacementError::ZeroLayers);
        }
        let mut sum = 0u64;
        for idx in 0..self.total_layers {
            sum = sum
                .checked_add(self.layer_total_bytes(idx)?)
                .ok_or(PlacementError::ArithmeticOverflow)?;
        }
        Ok((sum / u64::from(self.total_layers)).max(1))
    }
}
