//! Unit and statistical equivalence tests for [`SpeculativeVerifier`] and [`AutoThrottleController`].

use super::{
    sample_terminal_row, AutoThrottleController, DeterministicRng, SamplingParams,
    SpeculativeVerifier,
};

#[test]
fn sampling_params_validation_rejects_invalid_bounds() {
    assert!(SamplingParams::default().validate().is_ok());

    for bad in [
        SamplingParams {
            temperature: -0.1,
            ..SamplingParams::default()
        },
        SamplingParams {
            temperature: f32::NAN,
            ..SamplingParams::default()
        },
        SamplingParams {
            top_p: 0.0,
            ..SamplingParams::default()
        },
        SamplingParams {
            top_p: 1.2,
            ..SamplingParams::default()
        },
        SamplingParams {
            top_p: f32::INFINITY,
            ..SamplingParams::default()
        },
        SamplingParams {
            repetition_penalty: 0.0,
            ..SamplingParams::default()
        },
        SamplingParams {
            repetition_penalty: f32::NAN,
            ..SamplingParams::default()
        },
    ] {
        assert!(bad.validate().is_err());
    }
    assert!(SpeculativeVerifier::new(
        SamplingParams {
            temperature: -1.0,
            ..SamplingParams::default()
        },
        1
    )
    .is_err());
}

#[test]
fn greedy_verification_accepts_prefix_and_handles_all_accepted_and_stop_tokens() {
    let mut verifier = SpeculativeVerifier::new(
        SamplingParams {
            temperature: 0.0,
            stop_tokens: vec![3],
            repetition_penalty: 1.2,
            ..SamplingParams::default()
        },
        42,
    )
    .unwrap();
    assert_eq!(verifier.params().temperature, 0.0);

    // Vocab size = 4. Draft = [1, 2].
    // Row 0 argmax = 1 (matches draft[0]=1)
    // Row 1 argmax = 0 (rejects draft[1]=2, emits correction 0)
    let logits = vec![
        0.1, 5.0, 0.2, 0.0, // row 0 -> 1
        4.0, 0.1, 0.2, 0.0, // row 1 -> 0
        0.1, 0.2, 0.3, 9.0, // row 2 -> 3
    ];
    let out = verifier.verify(&[1, 2], &logits, 4, &[0]).unwrap();
    assert_eq!(out.accepted_count, 1);
    assert_eq!(out.emitted_tokens, vec![1, 0]);
    assert!(!out.hit_stop);

    // All accepted + bonus token hits stop token 3.
    let logits_all = vec![
        0.1, 5.0, 0.2, 0.0, // row 0 -> 1
        0.1, 0.2, 6.0, 0.0, // row 1 -> 2
        0.1, 0.2, 0.3, 9.0, // row 2 -> 3 (stop)
    ];
    let out_all = verifier.verify(&[1, 2], &logits_all, 4, &[]).unwrap();
    assert_eq!(out_all.accepted_count, 2);
    assert_eq!(out_all.emitted_tokens, vec![1, 2, 3]);
    assert!(out_all.hit_stop);

    // Stop token mid-draft truncates immediately.
    let logits_mid_stop = vec![
        0.1, 0.2, 0.3, 9.0, // row 0 -> 3 (matches draft[0]=3, stop!)
        0.1, 5.0, 0.2, 0.0, // row 1
        0.1, 5.0, 0.2, 0.0, // row 2
    ];
    let out_mid = verifier.verify(&[3, 1], &logits_mid_stop, 4, &[]).unwrap();
    assert_eq!(out_mid.accepted_count, 1);
    assert_eq!(out_mid.emitted_tokens, vec![3]);
    assert!(out_mid.hit_stop);

    // Empty draft (1-token fallback) with stop token on emission.
    let out_single = verifier.verify(&[], &[0.0, 0.0, 0.0, 8.0], 4, &[]).unwrap();
    assert_eq!(out_single.accepted_count, 0);
    assert_eq!(out_single.emitted_tokens, vec![3]);
    assert!(out_single.hit_stop);
}

#[test]
fn stochastic_residual_rejection_sampling_preserves_exact_target_distribution() {
    // Target logits for 3 tokens: [0.0, 1.0, 2.0] at temperature 1.0
    let row = [0.0_f32, 1.0, 2.0];
    let exps: Vec<f64> = row.iter().map(|&x| f64::from(x).exp()).collect();
    let sum: f64 = exps.iter().sum();
    let expected_probs: Vec<f64> = exps.iter().map(|e| e / sum).collect();

    // Draft token is always 0 (which has low probability p(0) ~ 0.09).
    // Over 20,000 trials, the emitted first token must match `expected_probs`!
    let mut verifier = SpeculativeVerifier::new(
        SamplingParams {
            temperature: 1.0,
            top_p: 0.999999,
            top_k: 3,
            repetition_penalty: 1.0,
            stop_tokens: Vec::new(),
        },
        12345,
    )
    .unwrap();

    let logits = [
        0.0_f32, 1.0, 2.0, // row 0
        0.0_f32, 1.0, 2.0, // row 1 (bonus)
    ];
    let trials = 20_000usize;
    let mut counts = [0usize; 3];
    for _ in 0..trials {
        let out = verifier.verify(&[0], &logits, 3, &[]).unwrap();
        let first = out.emitted_tokens[0];
        if out.accepted_count == 0 {
            // Draft token 0 MUST NEVER be emitted on rejection!
            assert_ne!(first, 0);
        }
        counts[first as usize] += 1;
    }

    for i in 0..3 {
        let empirical = counts[i] as f64 / trials as f64;
        assert!(
            (empirical - expected_probs[i]).abs() < 0.015,
            "token {i}: empirical {empirical:.4} vs expected {:.4}",
            expected_probs[i]
        );
    }
}

#[test]
fn stochastic_degenerate_p_one_and_stop_token_never_divide_by_zero() {
    let mut verifier = SpeculativeVerifier::new(
        SamplingParams {
            temperature: 0.5,
            top_p: 0.9,
            top_k: 2,
            stop_tokens: vec![0],
            ..SamplingParams::default()
        },
        0, // exercises seed == 0 branch
    )
    .unwrap();

    // Token 0 has overwhelming logit -> p(0) ~= 1.0, 1 - p(0) <= 1e-7.
    let logits = [
        100.0_f32, -100.0, -100.0, // row 0
        100.0_f32, -100.0, -100.0, // row 1
    ];
    let out = verifier.verify(&[0], &logits, 3, &[]).unwrap();
    assert_eq!(out.accepted_count, 1);
    assert_eq!(out.emitted_tokens, vec![0]);
    assert!(out.hit_stop);

    // Bonus token sampling with temperature > 0.
    let mut verifier2 = SpeculativeVerifier::new(
        SamplingParams {
            temperature: 0.8,
            ..SamplingParams::default()
        },
        7,
    )
    .unwrap();
    let out_bonus = verifier2
        .verify(&[1], &[-100.0, 100.0, -100.0, 1.0, 2.0, 3.0], 3, &[])
        .unwrap();
    assert_eq!(out_bonus.accepted_count, 1);
    assert_eq!(out_bonus.emitted_tokens.len(), 2);
}

#[test]
fn adversarial_logits_and_bounds_are_rejected_cleanly() {
    let mut verifier = SpeculativeVerifier::new(SamplingParams::default(), 1).unwrap();

    assert!(verifier.verify(&[], &[], 0, &[]).is_err());
    assert!(verifier.verify(&[0], &[1.0, 2.0], 2, &[]).is_err());
    assert!(verifier
        .verify(&[5], &[1.0, 2.0, 3.0, 4.0], 2, &[])
        .is_err());
    assert!(verifier.verify(&[], &[f32::NAN, 1.0], 2, &[]).is_err());
    assert!(verifier.verify(&[], &[f32::INFINITY, 1.0], 2, &[]).is_err());
}

#[test]
fn auto_throttle_controller_bypasses_and_reprobes_with_hysteresis() {
    let mut ctrl = AutoThrottleController::new(0.3, 4, 3, 2);
    assert!((ctrl.rolling_acceptance() - 1.0).abs() < 1e-12);

    ctrl.observe(0, 0);
    assert!(!ctrl.is_throttled());

    for _ in 0..3 {
        assert!(ctrl.should_draft());
        ctrl.observe(4, 0);
    }
    assert!(ctrl.is_throttled());

    assert!(!ctrl.should_draft());
    assert!(!ctrl.should_draft());
    assert!(ctrl.should_draft());

    ctrl.observe(4, 0);
    assert!(ctrl.is_throttled());
    assert!(!ctrl.should_draft());
    assert!(!ctrl.should_draft());
    assert!(ctrl.should_draft());

    ctrl.observe(4, 2);
    assert!(!ctrl.is_throttled());
    assert!(ctrl.should_draft());

    let mut rng = DeterministicRng::new(99);
    let u = rng.next_f64();
    assert!((0.0..1.0).contains(&u));
    let default_ctrl = AutoThrottleController::for_pld(f64::NAN);
    assert!(!default_ctrl.is_throttled());
}

#[test]
fn residual_and_bonus_zero_prob_branches_and_finite_throttle() {
    // top_k=1 forces zero probabilities for non-top tokens in bonus_probs and residual_sum=0.
    let mut verifier = SpeculativeVerifier::new(
        SamplingParams {
            temperature: 0.7,
            top_p: 0.5,
            top_k: 1,
            repetition_penalty: 1.0,
            stop_tokens: Vec::new(),
        },
        17,
    )
    .unwrap();
    let logits = [
        -10.0_f32, 10.0, -10.0, // row 0: token 1 has prob 1.0
        -10.0_f32, -10.0, 10.0, // row 1: token 2 has prob 1.0
    ];
    let out = verifier.verify(&[1], &logits, 3, &[]).unwrap();
    assert_eq!(out.accepted_count, 1);
    assert_eq!(out.emitted_tokens, vec![1, 2]);

    // Finite AutoThrottleController::for_pld
    let ctrl = AutoThrottleController::for_pld(0.25);
    assert!(!ctrl.is_throttled());
}

#[test]
fn terminal_sample_with_top_logprobs_matches_verify_and_returns_sorted_logprobs() {
    let params = SamplingParams {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 40,
        repetition_penalty: 1.1,
        stop_tokens: Vec::new(),
    };
    let logits = [0.2_f32, 3.1, -0.5, 1.8, 2.4, -1.2];
    let penalty_tokens = [1_u32, 4];
    let seed = 0x1234_5678_9ABC_DEF0;

    let mut verifier = SpeculativeVerifier::new(params.clone(), seed).unwrap();
    let expected = verifier.verify(&[], &logits, 6, &penalty_tokens).unwrap();

    let (sampled, top_lps) =
        sample_terminal_row(&logits, &params, seed, &penalty_tokens, Some(3)).unwrap();
    assert_eq!(sampled, expected.emitted_tokens[0]);
    assert_eq!(top_lps.len(), 3);
    assert!(top_lps[0].logprob >= top_lps[1].logprob);
    assert!(top_lps[1].logprob >= top_lps[2].logprob);
    assert!(top_lps
        .iter()
        .all(|lp| lp.logprob <= 0.0 && lp.logprob.is_finite()));
}
