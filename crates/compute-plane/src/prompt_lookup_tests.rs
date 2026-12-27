//! Unit tests for Prompt Lookup Decoding ([`NgramDraftProposer`]).

use super::{
    NgramDraftProposer, PromptLookupConfig, DEFAULT_MAX_LOOKUP_WINDOW, MAX_PLD_DRAFT_TOKENS,
    MAX_PLD_NGRAM,
};

fn enabled_proposer(max_ngram: usize, min_ngram: usize, max_draft: usize) -> NgramDraftProposer {
    NgramDraftProposer::new(PromptLookupConfig {
        enabled: true,
        min_ngram,
        max_ngram,
        max_draft_tokens: max_draft,
        max_lookup_window: DEFAULT_MAX_LOOKUP_WINDOW,
        min_accept_rate: 0.25,
    })
}

#[test]
fn disabled_proposer_returns_empty() {
    let proposer = NgramDraftProposer::new(PromptLookupConfig::default());
    assert!(!proposer.config().enabled);
    assert_eq!(proposer.config().max_ngram, 3);
    assert_eq!(proposer.config().min_ngram, 1);
    assert_eq!(proposer.config().max_draft_tokens, 6);
    assert_eq!(
        proposer.config().max_lookup_window,
        DEFAULT_MAX_LOOKUP_WINDOW
    );
    assert!(proposer.propose(&[1, 2, 3, 1, 2], 10, 64).is_empty());
}

#[test]
fn config_validation_and_sanitization() {
    let sanitized = NgramDraftProposer::new(PromptLookupConfig {
        enabled: true,
        min_ngram: 5,
        max_ngram: 0,
        max_draft_tokens: 0,
        max_lookup_window: 0,
        min_accept_rate: f64::NAN,
    });
    assert_eq!(sanitized.config().max_ngram, 1);
    assert_eq!(sanitized.config().min_ngram, 1);
    assert_eq!(sanitized.config().max_draft_tokens, 1);
    assert_eq!(sanitized.config().max_lookup_window, 1);
    assert!((sanitized.config().min_accept_rate - 0.25).abs() < 1e-12);

    assert!(NgramDraftProposer::try_new(PromptLookupConfig {
        enabled: true,
        min_ngram: 0,
        ..PromptLookupConfig::default()
    })
    .is_err());

    assert!(NgramDraftProposer::try_new(PromptLookupConfig {
        enabled: true,
        min_ngram: 4,
        max_ngram: 2,
        ..PromptLookupConfig::default()
    })
    .is_err());

    assert!(NgramDraftProposer::try_new(PromptLookupConfig {
        enabled: true,
        max_ngram: MAX_PLD_NGRAM + 1,
        ..PromptLookupConfig::default()
    })
    .is_err());

    assert!(NgramDraftProposer::try_new(PromptLookupConfig {
        enabled: true,
        max_draft_tokens: MAX_PLD_DRAFT_TOKENS + 1,
        ..PromptLookupConfig::default()
    })
    .is_err());

    assert!(NgramDraftProposer::try_new(PromptLookupConfig {
        enabled: true,
        max_lookup_window: 0,
        ..PromptLookupConfig::default()
    })
    .is_err());

    assert!(NgramDraftProposer::try_new(PromptLookupConfig {
        enabled: true,
        min_accept_rate: 1.5,
        ..PromptLookupConfig::default()
    })
    .is_err());

    assert!(NgramDraftProposer::try_new(PromptLookupConfig {
        enabled: true,
        min_accept_rate: f64::NAN,
        ..PromptLookupConfig::default()
    })
    .is_err());

    assert!(NgramDraftProposer::try_new(PromptLookupConfig {
        enabled: true,
        ..PromptLookupConfig::default()
    })
    .is_ok());
}

#[test]
fn exact_ngram_match_from_prompt_proposes_subsequent_tokens() {
    let proposer = enabled_proposer(3, 1, 6);
    // Prompt has [10, 20, 30, 40, 50, 60, 70], current suffix is [10, 20, 30].
    let history = [10, 20, 30, 40, 50, 60, 70, 10, 20, 30];
    let draft = proposer.propose(&history, 10, 64);
    assert_eq!(draft, vec![40, 50, 60, 70, 10, 20]);
}

#[test]
fn prefers_longest_matching_ngram_and_most_recent_occurrence() {
    let proposer = enabled_proposer(3, 1, 4);
    // Earliest 3-gram [1, 2, 3] is followed by [99, 98];
    // More recent 3-gram [1, 2, 3] is followed by [4, 5, 6].
    let history = [1, 2, 3, 99, 98, 1, 2, 3, 4, 5, 6, 1, 2, 3];
    let draft = proposer.propose(&history, 10, 64);
    assert_eq!(draft, vec![4, 5, 6, 1]);
}

#[test]
fn falls_back_to_shorter_ngram_when_max_ngram_misses() {
    let proposer = enabled_proposer(3, 1, 4);
    // 3-gram [8, 2, 3] does not occur earlier, 2-gram [2, 3] does!
    let history = [1, 2, 3, 4, 5, 8, 2, 3];
    let draft = proposer.propose(&history, 10, 64);
    assert_eq!(draft, vec![4, 5, 8, 2]);
}

#[test]
fn boundary_cases_empty_short_zero_budget_and_overlapping_patterns() {
    let proposer = enabled_proposer(3, 1, 6);
    assert!(proposer.propose(&[], 10, 64).is_empty());
    assert!(proposer.propose(&[42], 10, 64).is_empty());
    assert!(proposer.propose(&[1, 2, 3, 1, 2], 0, 64).is_empty());
    assert!(proposer.propose(&[1, 2, 3, 1, 2], 10, 0).is_empty());

    // Remaining tokens smaller than max_draft_tokens.
    let history = [10, 20, 30, 40, 50, 10, 20, 30];
    assert_eq!(proposer.propose(&history, 2, 64), vec![40, 50]);

    // Verify batch limit smaller than max_draft_tokens.
    assert_eq!(proposer.propose(&history, 10, 1), vec![40]);

    // Repeated overlapping pattern [7, 7, 7, 7].
    let overlap = [7, 7, 7, 7];
    assert_eq!(proposer.propose(&overlap, 10, 64), vec![7]);

    // min_match_ngram_size > history.len() - 1 returns empty.
    let min3 = enabled_proposer(4, 3, 6);
    assert!(min3.propose(&[1, 2, 1], 10, 64).is_empty());
}

#[test]
fn zero_match_returns_empty_for_autoregressive_fallback() {
    let proposer = enabled_proposer(3, 1, 6);
    let history = [1, 2, 3, 4, 5, 6];
    assert!(proposer.propose(&history, 10, 64).is_empty());
}

#[test]
fn max_lookup_window_caps_search_and_prevents_stalls() {
    let proposer = NgramDraftProposer::try_new(PromptLookupConfig {
        enabled: true,
        min_ngram: 2,
        max_ngram: 4,
        max_draft_tokens: 4,
        max_lookup_window: 16,
        min_accept_rate: 0.25,
    })
    .expect("valid config");

    // Match exists only before the 16-token lookup window -> must NOT match.
    let mut history: Vec<u32> = vec![100, 101, 200, 201];
    history.extend(1000..1030);
    history.extend([100, 101]);
    assert!(proposer.propose(&history, 10, 64).is_empty());

    // Large adversarial prompt (50k tokens) with small window completes instantaneously.
    let mut huge: Vec<u32> = (0..50_000).collect();
    huge.extend([49_990, 49_991]);
    let start = std::time::Instant::now();
    let draft = proposer.propose(&huge, 10, 64);
    assert_eq!(draft, vec![49_992, 49_993, 49_994, 49_995]);
    assert!(start.elapsed().as_millis() < 50);

    // Context limit tail clamping.
    let ctx_history = [10, 20, 30, 40, 50, 10, 20, 30];
    assert_eq!(
        proposer.propose_with_context_limit(&ctx_history, 10, 64, 10),
        vec![40, 50]
    );
    assert!(proposer
        .propose_with_context_limit(&ctx_history, 10, 64, 8)
        .is_empty());
}

#[test]
fn validation_zero_max_ngram_zero_draft_tokens_and_narrow_window_skip() {
    assert!(NgramDraftProposer::try_new(PromptLookupConfig {
        enabled: true,
        min_ngram: 1,
        max_ngram: 0,
        ..PromptLookupConfig::default()
    })
    .is_err());

    assert!(NgramDraftProposer::try_new(PromptLookupConfig {
        enabled: true,
        max_draft_tokens: 0,
        ..PromptLookupConfig::default()
    })
    .is_err());

    // max_lookup_window=2 with max_ngram=3 and history.len()=5 ->
    // 3-gram has last_candidate_idx=1 < window_start=3 (skipped), falls back to 1-gram!
    let proposer = NgramDraftProposer::try_new(PromptLookupConfig {
        enabled: true,
        min_ngram: 1,
        max_ngram: 3,
        max_draft_tokens: 2,
        max_lookup_window: 2,
        min_accept_rate: 0.25,
    })
    .unwrap();
    assert_eq!(proposer.propose(&[1, 2, 3, 9, 9], 4, 16), vec![9]);
}
