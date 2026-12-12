use super::*;

#[test]
fn test_speculative_coordinator_basic() {
    let mut coordinator = SpeculativeCoordinator::new(SessionId(1));
    assert_eq!(coordinator.session_id(), SessionId(1));

    coordinator.submit_draft(vec![10, 11, 12, 13, 14]).unwrap();
    let verified = coordinator.commit_verified_tokens(3).unwrap();
    assert_eq!(verified, vec![10, 11, 12]);
    assert_eq!(coordinator.total_verified(), 3);
}

#[test]
fn test_speculative_rollback() {
    let mut coordinator = SpeculativeCoordinator::new(SessionId(1));

    coordinator.submit_draft(vec![1, 2, 3, 4, 5]).unwrap();
    coordinator.rollback_to_token(2).unwrap();

    assert_eq!(coordinator.draft_tokens.len(), 2);
    assert!(coordinator.rollback_to_token(9).is_err());
}

#[test]
fn test_speculative_over_acceptance() {
    let mut coordinator = SpeculativeCoordinator::new(SessionId(1));

    coordinator.submit_draft(vec![1, 2, 3, 4, 5]).unwrap();
    let result = coordinator.commit_verified_tokens(10);

    assert!(result.is_err(), "should reject over-acceptance");
}

#[test]
fn empty_drafts_are_rejected() {
    let mut coordinator = SpeculativeCoordinator::new(SessionId(1));
    assert!(coordinator.submit_draft(vec![]).is_err());
}

#[test]
fn complete_round_commits_prefix_plus_correction_and_reports_rejections() {
    let mut coordinator = SpeculativeCoordinator::new(SessionId(1));

    coordinator.submit_draft(vec![7, 8, 9, 10]).unwrap();
    let outcome = coordinator.complete_round(2, 99).unwrap();
    assert_eq!(outcome.committed, vec![7, 8, 99]);
    assert_eq!(outcome.rejected, 2);

    // A fully accepted batch yields the bonus token and no rollback.
    coordinator.submit_draft(vec![1, 2]).unwrap();
    let outcome = coordinator.complete_round(2, 50).unwrap();
    assert_eq!(outcome.committed, vec![1, 2, 50]);
    assert_eq!(outcome.rejected, 0);

    assert_eq!(coordinator.verified_tokens(), [7, 8, 99, 1, 2, 50]);
    // Over-acceptance leaves state untouched.
    coordinator.submit_draft(vec![5]).unwrap();
    assert!(coordinator.complete_round(2, 1).is_err());
    assert_eq!(coordinator.verified_tokens().len(), 6);
}

#[test]
fn test_rtt_adaptive_speculative_gamma_scales_with_wan_rtt_and_acceptance() {
    let mut ctrl = AdaptiveDraftController::new(8);
    // Fast LAN (< 5 ms): shallow draft depth gamma = 2..=3
    let lan_gamma = ctrl.recommend_gamma(1.2);
    assert!(
        (2..=3).contains(&lan_gamma),
        "expected shallow LAN gamma, got {lan_gamma}"
    );

    // Feed high acceptance rounds (> 65%)
    ctrl.observe_round(5, 5);
    ctrl.observe_round(5, 4);
    assert!(ctrl.rolling_acceptance_rate() > 0.65);

    // High WAN RTT (> 25 ms) + high acceptance scales up to 6..=8
    let wan_gamma = ctrl.recommend_gamma(45.0);
    assert!(
        (6..=8).contains(&wan_gamma),
        "expected deep WAN gamma 6..=8, got {wan_gamma}"
    );

    // Low acceptance throttles gamma back down
    for _ in 0..6 {
        ctrl.observe_round(6, 0);
    }
    assert!(ctrl.recommend_gamma(45.0) <= 3);
}
