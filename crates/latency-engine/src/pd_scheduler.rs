//! Asymmetric Prefill / Decode (P/D) disaggregation planner.
//!
//! Routes short prompts (`prompt_tokens < prefill_disagg_threshold`) onto a
//! single unified pipeline to avoid KV transfer overhead, and disaggregates long
//! prompts (`prompt_tokens >= prefill_disagg_threshold`) across
//! [`ComputeSpecialization::PrefillHeavy`] stages for compute-bound prompt
//! ingestion and [`ComputeSpecialization::DecodeHeavy`] stages for memory-bound
//! speculative decoding.

use protocol::{ComputeSpecialization, LayerRange};

/// Candidate tensor-slice worker considered by [`plan_pd_disaggregation`].
#[derive(Debug, Clone)]
pub struct PdCandidatePeer {
    pub peer_id: String,
    pub layer_range: LayerRange,
    pub specialization: ComputeSpecialization,
    pub compute_score: f32,
    pub ewma_rtt_ms: f64,
    pub active_sessions: u32,
}

/// Output of [`plan_pd_disaggregation`]: ordered peer chains for prefill and decode.
#[derive(Debug, Clone, PartialEq)]
pub struct PdDisaggPlan {
    pub prefill_peer_ids: Vec<String>,
    pub decode_peer_ids: Vec<String>,
    pub disaggregated: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PhasePreference {
    Unified,
    Prefill,
    Decode,
}

fn candidate_cost(c: &PdCandidatePeer, phase: PhasePreference, order_idx: usize) -> f64 {
    let rtt = if c.ewma_rtt_ms.is_finite() && c.ewma_rtt_ms >= 0.0 {
        c.ewma_rtt_ms
    } else {
        1_000.0
    };
    let load_penalty = f64::from(c.active_sessions) * 5.0;
    let score = if c.compute_score.is_finite() && c.compute_score > 0.0 {
        f64::from(c.compute_score)
    } else {
        0.0
    };
    let role_cost = match (phase, c.specialization) {
        (PhasePreference::Prefill, ComputeSpecialization::PrefillHeavy) => -10_000.0 - score * 0.5,
        (PhasePreference::Prefill, ComputeSpecialization::Balanced) => -1_000.0 - score * 0.25,
        (PhasePreference::Prefill, ComputeSpecialization::DecodeHeavy) => 0.0,
        (PhasePreference::Decode, ComputeSpecialization::DecodeHeavy) => -10_000.0,
        (PhasePreference::Decode, ComputeSpecialization::Balanced) => -1_000.0,
        (PhasePreference::Decode, ComputeSpecialization::PrefillHeavy) => 0.0,
        (PhasePreference::Unified, ComputeSpecialization::Balanced) => -100.0,
        (PhasePreference::Unified, ComputeSpecialization::DecodeHeavy) => -50.0,
        (PhasePreference::Unified, ComputeSpecialization::PrefillHeavy) => 0.0,
    };
    role_cost + rtt + load_penalty + (order_idx as f64) * 1e-4
}

fn select_phase_route(
    candidates: &[&PdCandidatePeer],
    total_layers: u16,
    phase: PhasePreference,
) -> Option<Vec<String>> {
    if total_layers == 0 || candidates.is_empty() {
        return None;
    }
    let slices: Vec<&PdCandidatePeer> = candidates
        .iter()
        .copied()
        .filter(|c| c.layer_range.is_valid() && c.layer_range.start < total_layers)
        .collect();
    if slices.is_empty() {
        return None;
    }

    let n = slices.len();
    let max_l = total_layers as usize;
    type DpCell = Option<(f64, Option<(usize, usize)>)>;
    let mut dp: Vec<Vec<DpCell>> = vec![vec![None; n]; max_l + 1];

    for (idx, c) in slices.iter().enumerate() {
        if c.layer_range.start == 0 {
            let end = c.layer_range.end.min(total_layers) as usize;
            let cost = candidate_cost(c, phase, idx);
            dp[end][idx] = Some((cost, None));
        }
    }

    for cur in 1..max_l {
        for prev_i in 0..n {
            let Some((prev_cost, _)) = dp[cur][prev_i] else {
                continue;
            };
            for (next_i, next_c) in slices.iter().enumerate() {
                if next_c.layer_range.start != cur as u16 {
                    continue;
                }
                let next_end = next_c.layer_range.end.min(total_layers) as usize;
                if next_end <= cur {
                    continue;
                }
                let total = prev_cost + candidate_cost(next_c, phase, next_i);
                if dp[next_end][next_i].is_none_or(|(best, _)| total < best) {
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
        rev.push(slices[best_i].peer_id.clone());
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

/// Plan asymmetric Prefill / Decode routing over healthy candidate peers.
///
/// Returns `None` when no contiguous pipeline covering `[0..total_layers)` can
/// be formed. When `prefill_disagg_threshold == 0` or
/// `prompt_tokens < prefill_disagg_threshold`, returns a unified route with
/// `disaggregated == false`.
pub fn plan_pd_disaggregation(
    candidates: &[PdCandidatePeer],
    total_layers: u16,
    prompt_tokens: usize,
    prefill_disagg_threshold: usize,
) -> Option<PdDisaggPlan> {
    if total_layers == 0 || candidates.is_empty() {
        return None;
    }
    let mut sorted: Vec<&PdCandidatePeer> = candidates.iter().collect();
    sorted.sort_by(|a, b| a.peer_id.cmp(&b.peer_id));

    if prefill_disagg_threshold == 0 || prompt_tokens < prefill_disagg_threshold {
        let unified = select_phase_route(&sorted, total_layers, PhasePreference::Unified)?;
        return Some(PdDisaggPlan {
            prefill_peer_ids: unified.clone(),
            decode_peer_ids: unified,
            disaggregated: false,
        });
    }

    let prefill_peer_ids = select_phase_route(&sorted, total_layers, PhasePreference::Prefill)?;
    let decode_peer_ids = select_phase_route(&sorted, total_layers, PhasePreference::Decode)?;
    let disaggregated = prefill_peer_ids != decode_peer_ids;
    Some(PdDisaggPlan {
        prefill_peer_ids,
        decode_peer_ids,
        disaggregated,
    })
}

#[cfg(test)]
#[path = "pd_scheduler_tests.rs"]
mod tests;
