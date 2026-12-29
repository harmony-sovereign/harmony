use super::overlap::{DisjointValidator, OverlapDetector};
use super::types::AllocationError;
use protocol::LayerRange;

#[test]
fn overlap_detector_reports_28_layers_for_duplicate_0_28() {
    let slices = vec![
        ("9b9b336f".to_string(), LayerRange { start: 0, end: 28 }),
        ("7e2501be".to_string(), LayerRange { start: 0, end: 28 }),
    ];
    let report = OverlapDetector::analyze(48, &slices);
    assert_eq!(report.spans.len(), 1);
    assert_eq!(report.spans[0].start, 0);
    assert_eq!(report.spans[0].end, 28);
    assert_eq!(report.spans[0].peer_ids, vec!["7e2501be", "9b9b336f"]);
    assert_eq!(report.overlapping_layer_count, 28);
    assert_eq!(report.gaps, vec![LayerRange { start: 28, end: 48 }]);

    let err = DisjointValidator::assert_disjoint(48, &slices).unwrap_err();
    assert!(matches!(err, AllocationError::OverlapDetected(_)));
}

#[test]
fn overlap_detector_handles_disjoint_gaps_and_empty() {
    let empty = OverlapDetector::analyze(0, &[]);
    assert_eq!(empty.overlapping_layer_count, 0);
    assert!(empty.spans.is_empty());
    assert!(empty.gaps.is_empty());

    let slices = vec![
        ("p1".to_string(), LayerRange { start: 0, end: 10 }),
        ("p2".to_string(), LayerRange { start: 20, end: 30 }),
        // Inverted range ignored
        ("p3".to_string(), LayerRange { start: 15, end: 10 }),
    ];
    let report = OverlapDetector::analyze(40, &slices);
    assert_eq!(report.overlapping_layer_count, 0);
    assert!(report.spans.is_empty());
    assert_eq!(
        report.gaps,
        vec![
            LayerRange { start: 10, end: 20 },
            LayerRange { start: 30, end: 40 },
        ]
    );
    assert!(DisjointValidator::assert_disjoint(40, &slices).is_ok());
}

#[test]
fn overlap_detector_splits_spans_when_holder_set_changes() {
    let slices = vec![
        ("a".to_string(), LayerRange { start: 0, end: 10 }),
        ("b".to_string(), LayerRange { start: 5, end: 15 }),
        ("c".to_string(), LayerRange { start: 8, end: 12 }),
    ];
    let report = OverlapDetector::analyze(16, &slices);
    assert_eq!(report.overlapping_layer_count, 7); // 5..12
    assert_eq!(report.spans.len(), 3);
    assert_eq!(report.spans[0].start, 5);
    assert_eq!(report.spans[0].end, 8);
    assert_eq!(report.spans[1].start, 8);
    assert_eq!(report.spans[1].end, 10);
    assert_eq!(report.spans[2].start, 10);
    assert_eq!(report.spans[2].end, 12);
}
