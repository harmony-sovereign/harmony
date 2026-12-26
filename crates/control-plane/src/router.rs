//! Geo- and latency-aware pipeline routing over registered [`PeerCapability`]
//! records: DP minimum-latency contiguous routing with `/24` subnet co-location
//! bonuses, greedy overlap fallback, and gap-filling layer allocation.

use crate::discovery::Result;
use protocol::{ComputeClass, ExecutionMode, LayerRange, PeerCapability, SpilloverPolicy};

/// One pipeline stage: the preferred peer plus warm standbys hosting exactly
/// the same layer range, best (lowest RTT) first.
#[derive(Debug, Clone)]
pub struct StageAssignment {
    pub primary: PeerCapability,
    pub backups: Vec<PeerCapability>,
}

/// Geo-aware pipeline router: selects ordered peer chain covering all layers.
///
/// Tensor-slice peers chain into a pipeline; whole-model token peers are
/// kept strictly apart and chosen with [`PipelineRouter::select_whole_model_peer`].
pub struct PipelineRouter {
    peers: Vec<PeerCapability>,
}

fn subnet_hop_bonus_ms(prev_addr: &str, next_addr: &str) -> f64 {
    let Ok(a) = prev_addr.parse::<std::net::SocketAddr>() else {
        return 0.0;
    };
    let Ok(b) = next_addr.parse::<std::net::SocketAddr>() else {
        return 0.0;
    };
    match (a.ip(), b.ip()) {
        (std::net::IpAddr::V4(va), std::net::IpAddr::V4(vb)) => {
            if va == vb {
                // Co-located loopback/host stages avoid NIC serialization.
                0.2
            } else if va.octets()[..3] == vb.octets()[..3] {
                // Same /24 IPv4 LAN subnet: 0.8 ms switch + 6.0 ms cross-host penalty
                // so co-located multi-GPU stages stay pinned together across ping jitter.
                6.8
            } else {
                26.0
            }
        }
        (std::net::IpAddr::V6(va), std::net::IpAddr::V6(vb)) if va == vb => 0.2,
        _ => 26.0,
    }
}

impl PipelineRouter {
    pub fn new(peers: Vec<PeerCapability>) -> Self {
        Self { peers }
    }

    /// Minimum-latency DP routing over `TensorSlice` peers covering `[0..total_layers)`
    /// using [`SpilloverPolicy::GpuPreferred`] by default.
    pub fn select_pipeline(&self, total_layers: u16) -> Result<Vec<PeerCapability>> {
        self.select_pipeline_with_policy(total_layers, SpilloverPolicy::GpuPreferred)
    }

    /// Minimum-latency DP routing over `TensorSlice` peers covering `[0..total_layers)`
    /// under an explicit [`SpilloverPolicy`].
    pub fn select_pipeline_with_policy(
        &self,
        total_layers: u16,
        policy: SpilloverPolicy,
    ) -> Result<Vec<PeerCapability>> {
        match policy {
            SpilloverPolicy::GpuPreferred => {
                if let Ok(gpu_route) = self.select_pipeline_filtered(total_layers, true) {
                    return Ok(gpu_route);
                }
                self.select_pipeline_filtered(total_layers, false)
            }
            SpilloverPolicy::GpuOnly => {
                self.select_pipeline_filtered(total_layers, true)
                    .map_err(|err| {
                        crate::discovery::DiscoveryError::DhtError(format!(
                            "GpuOnly policy rejected CPU spillover: {err}"
                        ))
                    })
            }
            SpilloverPolicy::AllowCpuHotPath => self.select_pipeline_filtered(total_layers, false),
        }
    }

    fn select_pipeline_filtered(
        &self,
        total_layers: u16,
        gpu_only: bool,
    ) -> Result<Vec<PeerCapability>> {
        if total_layers == 0 {
            return Err(crate::discovery::DiscoveryError::DhtError(
                "total_layers must be greater than 0".into(),
            ));
        }
        if let Some(dp_route) = self.select_contiguous_dp(total_layers, gpu_only) {
            return Ok(dp_route);
        }

        let mut route = vec![];
        let mut covered_until = 0u16;

        while covered_until < total_layers {
            let best = self
                .peers
                .iter()
                .filter(|p| p.execution_mode == ExecutionMode::TensorSlice)
                .filter(|p| !gpu_only || p.compute_class() == ComputeClass::Gpu)
                .filter(|p| {
                    p.layer_range.start <= covered_until && p.layer_range.end > covered_until
                })
                .min_by_key(|p| {
                    let class_rank = u8::from(p.compute_class() != ComputeClass::Gpu);
                    (class_rank, p.rtt_bucket_ms)
                });

            match best {
                Some(peer) => {
                    route.push(peer.clone());
                    covered_until = peer.layer_range.end;
                }
                None => {
                    return Err(crate::discovery::DiscoveryError::DhtError(format!(
                        "No peer covering layers [{}..{})",
                        covered_until, total_layers
                    )));
                }
            }
        }

        Ok(route)
    }

    fn select_contiguous_dp(
        &self,
        total_layers: u16,
        gpu_only: bool,
    ) -> Option<Vec<PeerCapability>> {
        if total_layers == 0 {
            return None;
        }
        let slices: Vec<&PeerCapability> = self
            .peers
            .iter()
            .filter(|p| {
                p.execution_mode == ExecutionMode::TensorSlice
                    && (!gpu_only || p.compute_class() == ComputeClass::Gpu)
                    && p.layer_range.is_valid()
                    && p.layer_range.start < total_layers
            })
            .collect();
        if slices.is_empty() {
            return None;
        }
        let n = slices.len();
        let max_l = total_layers as usize;
        type DpCell = Option<(f64, Option<(usize, usize)>)>;
        let mut dp: Vec<Vec<DpCell>> = vec![vec![None; n]; max_l + 1];

        let peer_compute_penalty = |p: &PeerCapability| -> f64 {
            if p.compute_class() == ComputeClass::Cpu {
                8.5 * f64::from(p.layer_range.layer_count().max(1))
            } else {
                0.6 * f64::from(p.layer_range.layer_count().max(1))
            }
        };

        for (idx, p) in slices.iter().enumerate() {
            if p.layer_range.start == 0 {
                let end = p.layer_range.end.min(total_layers) as usize;
                let cost =
                    f64::from(p.rtt_bucket_ms) + peer_compute_penalty(p) + (idx as f64) * 1e-4;
                dp[end][idx] = Some((cost, None));
            }
        }

        for cur in 1..max_l {
            for prev_i in 0..n {
                let Some((prev_cost, _)) = dp[cur][prev_i] else {
                    continue;
                };
                let prev_p = slices[prev_i];
                for (next_i, next_p) in slices.iter().enumerate() {
                    if next_p.layer_range.start != cur as u16 {
                        continue;
                    }
                    let next_end = next_p.layer_range.end.min(total_layers) as usize;
                    if next_end <= cur {
                        continue;
                    }
                    let hop = subnet_hop_bonus_ms(&prev_p.listen_addr, &next_p.listen_addr);
                    let total = prev_cost
                        + hop
                        + f64::from(next_p.rtt_bucket_ms)
                        + peer_compute_penalty(next_p)
                        + (next_i as f64) * 1e-4;
                    if dp[next_end][next_i].is_none_or(|(c, _)| total < c) {
                        dp[next_end][next_i] = Some((total, Some((cur, prev_i))));
                    }
                }
            }
        }

        let (_, mut best_i) = (0..n)
            .filter_map(|i| dp[max_l][i].map(|(c, _)| (c, i)))
            .min_by(|a, b| a.0.total_cmp(&b.0))?;

        let mut cur_l = max_l;
        let mut rev = Vec::new();
        while let Some((_, prev)) = dp[cur_l][best_i] {
            rev.push(slices[best_i].clone());
            if let Some((pl, pi)) = prev {
                cur_l = pl;
                best_i = pi;
            } else {
                break;
            }
        }
        rev.reverse();
        Some(rev)
    }

    /// Like [`select_pipeline`](Self::select_pipeline) but also lists, for each
    /// stage, the other `TensorSlice` peers serving the identical layer range.
    pub fn select_pipeline_with_backups(&self, total_layers: u16) -> Result<Vec<StageAssignment>> {
        self.select_pipeline_with_backups_and_policy(total_layers, SpilloverPolicy::GpuPreferred)
    }

    /// Like [`select_pipeline_with_backups`](Self::select_pipeline_with_backups)
    /// under an explicit [`SpilloverPolicy`].
    pub fn select_pipeline_with_backups_and_policy(
        &self,
        total_layers: u16,
        policy: SpilloverPolicy,
    ) -> Result<Vec<StageAssignment>> {
        Ok(self
            .select_pipeline_with_policy(total_layers, policy)?
            .into_iter()
            .map(|primary| {
                let mut backups: Vec<PeerCapability> = self
                    .peers
                    .iter()
                    .filter(|p| {
                        p.execution_mode == ExecutionMode::TensorSlice
                            && p.layer_range == primary.layer_range
                            && p.peer_id != primary.peer_id
                            && (policy != SpilloverPolicy::GpuOnly
                                || p.compute_class() == ComputeClass::Gpu)
                    })
                    .cloned()
                    .collect();
                backups.sort_by(|a, b| {
                    let a_rank = u8::from(a.compute_class() != ComputeClass::Gpu);
                    let b_rank = u8::from(b.compute_class() != ComputeClass::Gpu);
                    (a_rank, a.rtt_bucket_ms, &a.peer_id).cmp(&(
                        b_rank,
                        b.rtt_bucket_ms,
                        &b.peer_id,
                    ))
                });
                StageAssignment { primary, backups }
            })
            .collect())
    }

    /// Best `TensorSlice` peer serving exactly `range`, skipping `exclude`.
    pub fn replacement_for(&self, range: LayerRange, exclude: &[&str]) -> Option<PeerCapability> {
        self.peers
            .iter()
            .filter(|p| {
                p.execution_mode == ExecutionMode::TensorSlice
                    && p.layer_range == range
                    && !exclude.contains(&p.peer_id.as_str())
            })
            .min_by(|a, b| (a.rtt_bucket_ms, &a.peer_id).cmp(&(b.rtt_bucket_ms, &b.peer_id)))
            .cloned()
    }

    /// Add a warm-standby peer for failover (copy of a critical layer).
    pub fn add_standby_for_layer(&self, layer: u16) -> Option<PeerCapability> {
        self.peers
            .iter()
            .filter(|p| p.execution_mode == ExecutionMode::TensorSlice)
            .filter(|p| p.layer_range.contains(layer))
            .min_by_key(|p| p.rtt_bucket_ms)
            .cloned()
    }

    /// Lowest-RTT whole-model token peer (ties broken by peer id). Only peers
    /// serving exactly `0..total_layers` qualify.
    pub fn select_whole_model_peer(&self, total_layers: u16) -> Result<PeerCapability> {
        self.peers
            .iter()
            .filter(|p| {
                p.execution_mode == ExecutionMode::WholeModelToken
                    && p.layer_range.start == 0
                    && p.layer_range.end == total_layers
            })
            .min_by(|a, b| (a.rtt_bucket_ms, &a.peer_id).cmp(&(b.rtt_bucket_ms, &b.peer_id)))
            .cloned()
            .ok_or_else(|| {
                crate::discovery::DiscoveryError::DhtError(
                    "no whole-model token peer available".to_string(),
                )
            })
    }

    /// Highest-priority uncovered slice that fits `budget_mb`.
    ///
    /// Priority is pipeline order: the lowest uncovered layer wins. The slice
    /// is capped by the size of that gap, by `max_slice_layers`, and by how
    /// many layers of `layer_mem_mb` fit in the budget. Returns `None` when
    /// every layer is covered or not even one layer fits.
    pub fn next_uncovered_range(
        &self,
        total_layers: u16,
        budget_mb: u32,
        layer_mem_mb: u32,
        max_slice_layers: u16,
    ) -> Option<LayerRange> {
        let layer_mem_mb = layer_mem_mb.max(1);
        let affordable = (budget_mb / layer_mem_mb).min(u16::MAX as u32) as u16;
        let width_cap = affordable.min(max_slice_layers);
        if width_cap == 0 {
            return None;
        }

        let mut covered = vec![false; total_layers as usize];
        for p in self
            .peers
            .iter()
            .filter(|p| p.execution_mode == ExecutionMode::TensorSlice && p.layer_range.is_valid())
        {
            let end = p.layer_range.end.min(total_layers);
            for layer in p.layer_range.start..end {
                covered[layer as usize] = true;
            }
        }

        let start = covered.iter().position(|c| !c)? as u16;
        let gap = covered[start as usize..]
            .iter()
            .take_while(|c| !**c)
            .count() as u16;
        let end = start + gap.min(width_cap);
        LayerRange::new(start, end).ok()
    }
}

#[cfg(test)]
#[path = "router_tests.rs"]
mod tests;
