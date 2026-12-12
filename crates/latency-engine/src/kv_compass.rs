//! `KVCompass` distributed Stage-0 prefix KV cache affinity router.

use protocol::{compute_kv_block_chain_hashes, kv_bloom_contains, KV_COMPASS_BLOOM_WORDS};

/// Stage-0 replica candidate with live RTT and advertised `PrefixKvCache` Bloom filter.
#[derive(Debug, Clone)]
pub struct StageZeroReplica {
    pub peer_id: String,
    pub ewma_rtt_ms: f64,
    pub compute_score: f32,
    pub active_sessions: u32,
    pub kv_prefix_bloom: Vec<u64>,
    pub kv_block_tokens: u16,
}

/// Selection outcome produced by [`select_stage_zero_replica`].
#[derive(Debug, Clone, PartialEq)]
pub struct KvCompassSelection {
    pub peer_id: String,
    pub matched_tokens: usize,
    pub saved_prefill_compute_ms: f64,
    pub rtt_delta_ms: f64,
    pub cache_affinity_used: bool,
}

fn matched_prefix_tokens(
    replica: &StageZeroReplica,
    vocab_fingerprint: u64,
    prompt_tokens: &[u32],
) -> usize {
    let block_tokens = replica.kv_block_tokens as usize;
    if block_tokens == 0
        || replica.kv_prefix_bloom.len() != KV_COMPASS_BLOOM_WORDS
        || prompt_tokens.len() < block_tokens
    {
        return 0;
    }
    let hashes = compute_kv_block_chain_hashes(vocab_fingerprint, block_tokens, prompt_tokens);
    let matched_blocks = hashes
        .into_iter()
        .take_while(|&h| kv_bloom_contains(&replica.kv_prefix_bloom, h))
        .count();
    matched_blocks * block_tokens
}

/// Route to a cached Stage-0 replica iff `saved_prefill_compute_ms > (peer_rtt_ms - fastest_peer_rtt_ms)`.
pub fn select_stage_zero_replica(
    replicas: &[StageZeroReplica],
    vocab_fingerprint: u64,
    prompt_tokens: &[u32],
    ms_per_prefill_token: f64,
) -> Option<KvCompassSelection> {
    if replicas.is_empty() {
        return None;
    }
    let ms_per_tok = if ms_per_prefill_token.is_finite() && ms_per_prefill_token > 0.0 {
        ms_per_prefill_token
    } else {
        0.0
    };
    let fastest_rtt_ms = replicas
        .iter()
        .map(|r| {
            if r.ewma_rtt_ms.is_finite() && r.ewma_rtt_ms >= 0.0 {
                r.ewma_rtt_ms
            } else {
                f64::INFINITY
            }
        })
        .fold(f64::INFINITY, f64::min);

    let mut best: Option<(f64, u32, f64, f32, KvCompassSelection)> = None;
    for replica in replicas {
        let rtt_ms = if replica.ewma_rtt_ms.is_finite() && replica.ewma_rtt_ms >= 0.0 {
            replica.ewma_rtt_ms
        } else {
            f64::INFINITY
        };
        let rtt_delta_ms = if fastest_rtt_ms.is_finite() && rtt_ms.is_finite() {
            (rtt_ms - fastest_rtt_ms).max(0.0)
        } else {
            0.0
        };
        let matched_tokens = matched_prefix_tokens(replica, vocab_fingerprint, prompt_tokens);
        let saved_prefill_compute_ms = (matched_tokens as f64) * ms_per_tok;
        let cache_affinity_used = matched_tokens > 0 && saved_prefill_compute_ms > rtt_delta_ms;
        // Effective latency relative to fastest uncached replica: only beat fastest_rtt_ms
        // when compute savings strictly exceed the RTT penalty.
        let effective_cost_ms = if cache_affinity_used {
            rtt_ms - saved_prefill_compute_ms
        } else {
            rtt_ms
        };
        let candidate = KvCompassSelection {
            peer_id: replica.peer_id.clone(),
            matched_tokens,
            saved_prefill_compute_ms,
            rtt_delta_ms,
            cache_affinity_used,
        };
        let better = match &best {
            None => true,
            Some((best_cost, best_sess, best_rtt, best_score, best_sel)) => {
                match effective_cost_ms.total_cmp(best_cost) {
                    std::cmp::Ordering::Less => true,
                    std::cmp::Ordering::Greater => false,
                    std::cmp::Ordering::Equal => {
                        (
                            replica.active_sessions,
                            rtt_ms,
                            -replica.compute_score,
                            &replica.peer_id,
                        )
                            .partial_cmp(&(
                                *best_sess,
                                *best_rtt,
                                -*best_score,
                                &best_sel.peer_id,
                            ))
                            == Some(std::cmp::Ordering::Less)
                    }
                }
            }
        };
        if better {
            best = Some((
                effective_cost_ms,
                replica.active_sessions,
                rtt_ms,
                replica.compute_score,
                candidate,
            ));
        }
    }
    best.map(|(_, _, _, _, sel)| sel)
}

#[cfg(test)]
#[path = "kv_compass_tests.rs"]
mod tests;
