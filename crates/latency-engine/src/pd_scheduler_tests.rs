//! Unit tests for asymmetric Prefill / Decode (P/D) disaggregation scheduling.

use super::*;
use protocol::{ComputeSpecialization, LayerRange};

fn candidate(
    peer_id: &str,
    start: u16,
    end: u16,
    specialization: ComputeSpecialization,
    compute_score: f32,
    ewma_rtt_ms: f64,
    active_sessions: u32,
) -> PdCandidatePeer {
    PdCandidatePeer {
        peer_id: peer_id.to_string(),
        layer_range: LayerRange { start, end },
        specialization,
        compute_score,
        ewma_rtt_ms,
        active_sessions,
    }
}

#[test]
fn test_pd_disaggregation_triggers_only_above_threshold_with_prefill_and_decode_workers() {
    let candidates = vec![
        candidate(
            "prefill-0",
            0,
            16,
            ComputeSpecialization::PrefillHeavy,
            96.0,
            8.0,
            0,
        ),
        candidate(
            "prefill-1",
            16,
            32,
            ComputeSpecialization::PrefillHeavy,
            96.0,
            8.0,
            0,
        ),
        candidate(
            "decode-0",
            0,
            16,
            ComputeSpecialization::DecodeHeavy,
            16.0,
            2.0,
            0,
        ),
        candidate(
            "decode-1",
            16,
            32,
            ComputeSpecialization::DecodeHeavy,
            16.0,
            2.0,
            0,
        ),
    ];

    // Below threshold (< 256 tokens): stays unified (no KV migration).
    let short_plan = plan_pd_disaggregation(&candidates, 32, 128, 256)
        .expect("short prompt should produce a valid unified plan");
    assert!(!short_plan.disaggregated);
    assert_eq!(short_plan.prefill_peer_ids, short_plan.decode_peer_ids);

    // At/above threshold (>= 256 tokens): selects PrefillHeavy for prefill and DecodeHeavy for decode.
    let long_plan = plan_pd_disaggregation(&candidates, 32, 256, 256)
        .expect("long prompt should produce a disaggregated plan");
    assert!(long_plan.disaggregated);
    assert_eq!(
        long_plan.prefill_peer_ids,
        vec!["prefill-0".to_string(), "prefill-1".to_string()]
    );
    assert_eq!(
        long_plan.decode_peer_ids,
        vec!["decode-0".to_string(), "decode-1".to_string()]
    );

    // Threshold 0 disables disaggregation even for long prompts.
    let disabled_plan = plan_pd_disaggregation(&candidates, 32, 1024, 0)
        .expect("disabled disaggregation should return unified plan");
    assert!(!disabled_plan.disaggregated);
    assert_eq!(
        disabled_plan.prefill_peer_ids,
        disabled_plan.decode_peer_ids
    );
}
