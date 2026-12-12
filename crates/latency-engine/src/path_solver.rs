//! Topology- and jitter-aware minimum-latency pipeline path solver.

use crate::{LatencyError, Result};
use protocol::LayerRange;
use std::net::SocketAddr;

/// RFC-6298-style EWMA RTT and smoothed mean deviation (jitter) tracker.
#[derive(Debug, Clone, Copy, Default)]
pub struct JitterEstimator {
    ewma_ms: f64,
    jitter_ms: f64,
    samples: u64,
}

impl JitterEstimator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn observe(&mut self, rtt_ms: f64) {
        if !rtt_ms.is_finite() || rtt_ms < 0.0 {
            return;
        }
        if self.samples == 0 {
            self.ewma_ms = rtt_ms;
            self.jitter_ms = 0.0;
        } else {
            let err = (rtt_ms - self.ewma_ms).abs();
            self.jitter_ms = 0.75 * self.jitter_ms + 0.25 * err;
            self.ewma_ms = 0.80 * self.ewma_ms + 0.20 * rtt_ms;
        }
        self.samples += 1;
    }

    pub fn ewma_rtt_ms(&self) -> f64 {
        self.ewma_ms
    }

    pub fn jitter_ms(&self) -> f64 {
        self.jitter_ms
    }

    /// Jitter-penalized effective RTT so high-variance WAN links yield to stable replicas.
    pub fn effective_rtt_ms(&self) -> f64 {
        self.ewma_ms + 1.5 * self.jitter_ms
    }
}

/// Default fallback per-token service time (ms) when a worker has not yet reported `rolling_tok_per_sec`.
pub const DEFAULT_MS_PER_TOKEN: f64 = 25.0;

/// Compute queue-aware replica score: `ewma_rtt_ms + (queue_depth as f64 * ms_per_token)`,
/// where `ms_per_token = (1000.0 / rolling_tok_per_sec)` when `rolling_tok_per_sec > 0.1`
/// and `default_ms_per_token` otherwise.
pub fn queue_aware_replica_score_ms(
    ewma_rtt_ms: f64,
    queue_depth: u32,
    rolling_tok_per_sec: f32,
    default_ms_per_token: f64,
) -> f64 {
    let ms_per_token = if rolling_tok_per_sec > 0.1 && rolling_tok_per_sec.is_finite() {
        1000.0 / f64::from(rolling_tok_per_sec)
    } else {
        default_ms_per_token
    };
    ewma_rtt_ms + f64::from(queue_depth) * ms_per_token
}

/// Candidate stage node telemetry passed into [`solve_min_latency_pipeline`].
#[derive(Debug, Clone)]
pub struct CandidateStageNode {
    pub peer_id: String,
    pub layer_range: LayerRange,
    pub ewma_rtt_ms: f64,
    pub jitter_ms: f64,
    pub bandwidth_mbps: f64,
    pub active_sessions: u32,
    pub listen_addr: String,
    /// Live in-flight + queued forward/verify RPC depth (`heartbeat.queue_depth.max(gateway_inflight)`).
    pub queue_depth: u32,
    /// EWMA-smoothed throughput (`tok/s`) reported by this node.
    pub rolling_tok_per_sec: f32,
}

/// Globally optimal contiguous stage route solved across `0..total_layers`.
#[derive(Debug, Clone)]
pub struct SolvedRoute {
    pub peer_ids: Vec<String>,
    pub stages: Vec<CandidateStageNode>,
    pub estimated_latency_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LocalityKey {
    Host([u8; 4]),
    Ipv6([u8; 16]),
    Unknown,
}

fn parse_locality(listen_addr: &str) -> LocalityKey {
    if let Ok(sock) = listen_addr.parse::<SocketAddr>() {
        match sock.ip() {
            std::net::IpAddr::V4(v4) => LocalityKey::Host(v4.octets()),
            std::net::IpAddr::V6(v6) => LocalityKey::Ipv6(v6.octets()),
        }
    } else {
        LocalityKey::Unknown
    }
}

fn inter_stage_hop_cost_ms(prev: &CandidateStageNode, next: &CandidateStageNode) -> f64 {
    if prev.peer_id == next.peer_id {
        return 0.0;
    }
    match (
        parse_locality(&prev.listen_addr),
        parse_locality(&next.listen_addr),
    ) {
        (LocalityKey::Host(a), LocalityKey::Host(b)) if a == b => 0.2,
        // Same /24 IPv4 LAN subnet: fast local switch hop (~0.8 ms)
        (LocalityKey::Host(a), LocalityKey::Host(b)) if a[..3] == b[..3] => 0.8,
        (LocalityKey::Ipv6(a), LocalityKey::Ipv6(b)) if a == b => 0.2,
        (LocalityKey::Ipv6(a), LocalityKey::Ipv6(b)) if a[..8] == b[..8] => 1.0,
        // Cross-subnet / WAN crossing incurs inter-office transit + bandwidth serialization penalty
        _ => 12.0 + 0.5 * (prev.ewma_rtt_ms + next.ewma_rtt_ms),
    }
}

fn stage_node_cost_ms(node: &CandidateStageNode, is_first: bool, is_last: bool) -> f64 {
    let client_leg = if is_first && is_last {
        node.ewma_rtt_ms
    } else if is_first || is_last {
        0.5 * node.ewma_rtt_ms
    } else {
        0.0
    };
    let queue_and_leg = queue_aware_replica_score_ms(
        client_leg,
        node.queue_depth,
        node.rolling_tok_per_sec,
        DEFAULT_MS_PER_TOKEN,
    );
    let jitter_penalty = 1.5 * node.jitter_ms.max(0.0);
    let load_penalty = 2.5 * f64::from(node.active_sessions);
    // Approximate serialization time for a compressed activation frame (~64 KB)
    let bw_mbps = if node.bandwidth_mbps > 0.0 {
        node.bandwidth_mbps
    } else {
        100.0
    };
    let tx_ms = (0.512 / bw_mbps) * 1000.0 * 0.05;
    queue_and_leg + jitter_penalty + load_penalty + tx_ms
}

/// Solve the globally minimum-latency contiguous pipeline covering `[0, total_layers)`
/// using dynamic programming over `(layer_boundary, last_candidate_index)`.
pub fn solve_min_latency_pipeline(
    candidates: &[CandidateStageNode],
    total_layers: u16,
) -> Result<SolvedRoute> {
    if total_layers == 0 {
        return Err(LatencyError::SpeculativeError(
            "total_layers must be greater than 0".into(),
        ));
    }

    let valid: Vec<&CandidateStageNode> = candidates
        .iter()
        .filter(|c| c.layer_range.is_valid() && c.layer_range.start < total_layers)
        .collect();
    if valid.is_empty() {
        return Err(LatencyError::SpeculativeError(
            "no valid stage candidates available".into(),
        ));
    }

    let n = valid.len();
    let max_l = total_layers as usize;
    // dp[end_layer][last_idx] = (best_cost, prev_state: Option<(prev_end_layer, prev_idx)>)
    type DpCell = Option<(f64, Option<(usize, usize)>)>;
    let mut dp: Vec<Vec<DpCell>> = vec![vec![None; n]; max_l + 1];

    // Base transitions starting at layer 0
    for (idx, cand) in valid.iter().enumerate() {
        if cand.layer_range.start == 0 {
            let end = (cand.layer_range.end.min(total_layers)) as usize;
            let cost = stage_node_cost_ms(cand, true, end == max_l);
            dp[end][idx] = Some((cost, None));
        }
    }

    for cur_layer in 1..max_l {
        for prev_idx in 0..n {
            let Some((prev_cost, _)) = dp[cur_layer][prev_idx] else {
                continue;
            };
            let prev_cand = valid[prev_idx];
            for (next_idx, next_cand) in valid.iter().enumerate() {
                if next_cand.layer_range.start != cur_layer as u16 {
                    continue;
                }
                let next_end = (next_cand.layer_range.end.min(total_layers)) as usize;
                if next_end <= cur_layer {
                    continue;
                }
                let hop_cost = inter_stage_hop_cost_ms(prev_cand, next_cand);
                let node_cost = stage_node_cost_ms(next_cand, false, next_end == max_l);
                let total = prev_cost + hop_cost + node_cost;

                let better = match dp[next_end][next_idx] {
                    None => true,
                    Some((existing, _)) => total < existing - 1e-9,
                };
                if better {
                    dp[next_end][next_idx] = Some((total, Some((cur_layer, prev_idx))));
                }
            }
        }
    }

    let mut best_final: Option<(f64, usize)> = None;
    for idx in 0..n {
        if let Some((cost, _)) = dp[max_l][idx] {
            let replace = match best_final {
                None => true,
                Some((best_c, best_i)) => {
                    cost < best_c - 1e-9
                        || ((cost - best_c).abs() <= 1e-9
                            && valid[idx].peer_id < valid[best_i].peer_id)
                }
            };
            if replace {
                best_final = Some((cost, idx));
            }
        }
    }

    let Some((best_cost, mut cur_idx)) = best_final else {
        return Err(LatencyError::SpeculativeError(format!(
            "no contiguous pipeline covers [0..{total_layers})"
        )));
    };

    let mut cur_layer = max_l;
    let mut rev_stages = Vec::new();
    while let Some((_, prev)) = dp[cur_layer][cur_idx] {
        rev_stages.push(valid[cur_idx].clone());
        if let Some((p_layer, p_idx)) = prev {
            cur_layer = p_layer;
            cur_idx = p_idx;
        } else {
            break;
        }
    }
    rev_stages.reverse();

    let peer_ids = rev_stages.iter().map(|s| s.peer_id.clone()).collect();
    Ok(SolvedRoute {
        peer_ids,
        stages: rev_stages,
        estimated_latency_ms: best_cost,
    })
}

#[cfg(test)]
#[path = "path_solver_tests.rs"]
mod tests;
