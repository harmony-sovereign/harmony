//! Pure overlap and gap detection plus fail-closed disjointness validation.

use super::types::{AllocationError, OverlapReport, OverlapSpan};
use protocol::{LayerRange, PeerId};

/// Stateless analyzer for detecting overlapping layer assignments and uncovered gaps.
pub struct OverlapDetector;

impl OverlapDetector {
    /// Analyze all `slices` across `0..total_layers`, returning coalesced overlap spans,
    /// the exact `overlapping_layer_count`, and uncovered `gaps`.
    pub fn analyze(total_layers: u16, slices: &[(PeerId, LayerRange)]) -> OverlapReport {
        let n = usize::from(total_layers);
        if n == 0 {
            return OverlapReport::default();
        }

        let mut holders: Vec<Vec<PeerId>> = vec![Vec::new(); n];
        for (peer_id, range) in slices {
            let end = range.end.min(total_layers);
            if range.start >= end {
                continue;
            }
            for layer in range.start..end {
                let slot = &mut holders[usize::from(layer)];
                if !slot.iter().any(|existing| existing == peer_id) {
                    slot.push(peer_id.clone());
                }
            }
        }

        for slot in &mut holders {
            slot.sort();
        }

        let mut spans = Vec::new();
        let mut overlapping_layer_count = 0u16;
        let mut gaps = Vec::new();

        let mut i = 0usize;
        while i < n {
            if holders[i].len() > 1 {
                let key = &holders[i];
                let mut j = i + 1;
                while j < n && holders[j] == *key {
                    j += 1;
                }
                let span_len = u16::try_from(j - i).unwrap_or(u16::MAX);
                overlapping_layer_count = overlapping_layer_count.saturating_add(span_len);
                spans.push(OverlapSpan {
                    start: i as u16,
                    end: j as u16,
                    peer_ids: key.clone(),
                });
                i = j;
            } else {
                i += 1;
            }
        }

        let mut g = 0usize;
        while g < n {
            if holders[g].is_empty() {
                let mut j = g + 1;
                while j < n && holders[j].is_empty() {
                    j += 1;
                }
                gaps.push(LayerRange {
                    start: g as u16,
                    end: j as u16,
                });
                g = j;
            } else {
                g += 1;
            }
        }

        OverlapReport {
            spans,
            overlapping_layer_count,
            gaps,
        }
    }
}

/// Fail-closed validator ensuring combined `manual + auto` slices are strictly disjoint.
pub struct DisjointValidator;

impl DisjointValidator {
    pub fn assert_disjoint(
        total_layers: u16,
        slices: &[(PeerId, LayerRange)],
    ) -> Result<(), AllocationError> {
        let report = OverlapDetector::analyze(total_layers, slices);
        if report.overlapping_layer_count > 0 {
            return Err(AllocationError::OverlapDetected(report));
        }
        Ok(())
    }
}
