//! Argmax, Keskar et al. repetition-penalty logit adjustment, and greedy
//! speculative batch verification.

use super::{engine_err, CResult};
use crate::grammar::{JsonGrammarMasker, VocabMaskTable};
use protocol::VerificationResult;

/// Lowest index of the largest value (so ties resolve identically everywhere).
pub(super) fn argmax(row: &[f32]) -> CResult<u32> {
    let mut best: Option<(usize, f32)> = None;
    for (i, &v) in row.iter().enumerate() {
        if v.is_nan() {
            return Err(engine_err("logits contain NaN"));
        }
        if best.is_none_or(|(_, b)| v > b) {
            best = Some((i, v));
        }
    }
    best.map(|(i, _)| i as u32)
        .ok_or_else(|| engine_err("empty logits row"))
}

/// Apply standard Keskar et al. / HuggingFace repetition penalty (`> 0.0`, `1.0` = no-op)
/// in-place to a single vocabulary logit row over `seen_tokens`.
pub fn apply_repetition_penalty(row: &mut [f32], seen_tokens: &[u32], penalty: f32) {
    if !penalty.is_finite()
        || penalty <= 0.0
        || (penalty - 1.0).abs() <= 1e-6
        || seen_tokens.is_empty()
    {
        return;
    }
    let mut unique: Vec<u32> = seen_tokens
        .iter()
        .copied()
        .filter(|&id| (id as usize) < row.len())
        .collect();
    unique.sort_unstable();
    unique.dedup();
    for id in unique {
        let slot = &mut row[id as usize];
        if *slot > 0.0 {
            *slot /= penalty;
        } else {
            *slot *= penalty;
        }
    }
}

/// Greedy verification with optional incremental grammar logit masking.
pub(super) fn verify_greedy_constrained(
    draft: &[u32],
    logits: &[f32],
    rows: usize,
    vocab: usize,
    repetition_penalty: f32,
    penalty_tokens: &[u32],
    grammar: Option<(&JsonGrammarMasker, &VocabMaskTable, &[u32])>,
) -> CResult<VerificationResult> {
    if rows != draft.len() + 1 || logits.len() != rows * vocab {
        return Err(engine_err(format!(
            "verification needs {} logit rows of {vocab}, got {rows}",
            draft.len() + 1
        )));
    }
    let use_penalty = repetition_penalty.is_finite()
        && repetition_penalty > 0.0
        && (repetition_penalty - 1.0).abs() > 1e-6;
    let predicted = |row_idx: usize| -> CResult<u32> {
        let slice = &logits[row_idx * vocab..(row_idx + 1) * vocab];
        let needs_penalty = use_penalty && !(penalty_tokens.is_empty() && row_idx == 0);
        if !needs_penalty && grammar.is_none() {
            return argmax(slice);
        }
        let mut adjusted = slice.to_vec();
        if needs_penalty {
            let mut seen = Vec::with_capacity(penalty_tokens.len() + row_idx);
            seen.extend_from_slice(penalty_tokens);
            seen.extend_from_slice(&draft[..row_idx]);
            apply_repetition_penalty(&mut adjusted, &seen, repetition_penalty);
        }
        if let Some((masker, table, gen_prefix)) = grammar {
            let mut tok_seq = Vec::with_capacity(gen_prefix.len() + row_idx);
            tok_seq.extend_from_slice(gen_prefix);
            tok_seq.extend_from_slice(&draft[..row_idx]);
            let gen_str = table.decode_tokens(&tok_seq);
            masker.mask_logits(table, &gen_str, &mut adjusted);
        }
        argmax(&adjusted)
    };
    let mut accepted = 0usize;
    while accepted < draft.len() && predicted(accepted)? == draft[accepted] {
        accepted += 1;
    }
    Ok(VerificationResult {
        accepted_count: accepted as u32,
        batch_size: draft.len() as u32,
        correction_token: Some(predicted(accepted)?),
        output_activations: None,
    })
}
