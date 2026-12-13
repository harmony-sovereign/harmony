use super::*;
use protocol::DraftCandidateBatch;

#[test]
fn test_progressive_speculation_starts_at_gamma_2_and_scales_to_8_on_high_rtt() {
    let mut policy = ProgressiveSpeculationPolicy::new(8, 0.25, 0.10);

    // Round 0 always starts at gamma = 2 for minimal TTFT.
    assert_eq!(
        policy.recommend_lookahead(SpeculationContext {
            round_index: 0,
            ewma_rtt_ms: 65.0,
            rolling_acceptance: policy.rolling_acceptance(),
            max_gamma: 8,
        }),
        2
    );

    // High acceptance (0.90) on high-RTT WAN (65ms) ramps 2 -> 4 -> 6 -> 8.
    policy.observe_round(10, 9, &[0.95; 10]);
    assert_eq!(
        policy.recommend_lookahead(SpeculationContext {
            round_index: 1,
            ewma_rtt_ms: 65.0,
            rolling_acceptance: policy.rolling_acceptance(),
            max_gamma: 8,
        }),
        4
    );

    policy.observe_round(10, 9, &[0.95; 10]);
    assert_eq!(
        policy.recommend_lookahead(SpeculationContext {
            round_index: 2,
            ewma_rtt_ms: 65.0,
            rolling_acceptance: policy.rolling_acceptance(),
            max_gamma: 8,
        }),
        6
    );

    policy.observe_round(10, 9, &[0.95; 10]);
    assert_eq!(
        policy.recommend_lookahead(SpeculationContext {
            round_index: 3,
            ewma_rtt_ms: 65.0,
            rolling_acceptance: policy.rolling_acceptance(),
            max_gamma: 8,
        }),
        8
    );

    // Collapse to 0.20 acceptance drops lookahead back to 2.
    policy.observe_round(10, 2, &[0.30; 10]);
    assert_eq!(
        policy.recommend_lookahead(SpeculationContext {
            round_index: 4,
            ewma_rtt_ms: 65.0,
            rolling_acceptance: policy.rolling_acceptance(),
            max_gamma: 8,
        }),
        2
    );
}

#[test]
fn test_should_continue_drafting_halts_on_low_confidence() {
    let policy = ProgressiveSpeculationPolicy::new(8, 0.25, 0.10);

    // Step 0 is always allowed regardless of probability.
    assert!(policy.should_continue_drafting(0, 0.01, 0.01));

    // Step >= 1 continues when both token_prob >= 0.25 and cumulative_prob >= 0.10.
    assert!(policy.should_continue_drafting(1, 0.50, 0.50));
    assert!(policy.should_continue_drafting(2, 0.25, 0.10));

    // Step >= 1 halts when token_prob < 0.25.
    assert!(!policy.should_continue_drafting(1, 0.24, 0.50));

    // Step >= 1 halts when cumulative_prob < 0.10.
    assert!(!policy.should_continue_drafting(2, 0.40, 0.09));
}

#[test]
fn test_verify_disco_candidates_accepts_prefix_and_emits_correction() {
    let draft = DraftCandidateBatch {
        tokens: vec![11, 22, 33, 44],
        probs: vec![0.9, 0.8, 0.7, 0.6],
    };
    let target_tokens = vec![11, 22, 99, 44, 55];
    let target_probs = vec![0.95, 0.85, 0.60, 0.50, 0.70];

    let verdict = verify_disco_candidates(&draft, &target_tokens, &target_probs);
    assert_eq!(verdict.accepted_count, 2);
    assert_eq!(verdict.batch_size, 4);
    assert_eq!(verdict.correction_token, Some(99));

    let all_match = verify_disco_candidates(&draft, &[11, 22, 33, 44, 77], &target_probs);
    assert_eq!(all_match.accepted_count, 4);
    assert_eq!(all_match.correction_token, Some(77));
}
