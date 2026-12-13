use super::*;

#[test]
fn test_prefill_chunking() {
    let scheduler = AsyncPrefillScheduler::new(512);
    let chunks = scheduler.plan_prefill_chunks(2048);

    assert_eq!(chunks.len(), 4);
    assert_eq!(chunks[0], (0, 512));
    assert_eq!(chunks[1], (512, 1024));
    assert_eq!(chunks[2], (1024, 1536));
    assert_eq!(chunks[3], (1536, 2048));
}

#[test]
fn test_prefill_chunking_uneven() {
    let scheduler = AsyncPrefillScheduler::new(512);
    let chunks = scheduler.plan_prefill_chunks(1500);

    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[2], (1024, 1500));
}

#[test]
fn test_prefill_speedup_estimation() {
    let scheduler = AsyncPrefillScheduler::new(512);
    let speedup = scheduler.estimate_speedup(2048, 4);

    // 4 chunks over 4 workers: should approach 4x (actual will be < 4x due to overhead)
    assert!(speedup > 1.0);
    assert!(speedup <= 4.0);
}

#[test]
fn test_prefill_wavefront_overlaps_stages_and_preserves_order() {
    let scheduler = AsyncPrefillScheduler::new(128);
    // 4 chunks across 3 stages -> 4 + 3 - 1 = 6 wavefront steps (vs 12 sequential hops)
    let steps = scheduler.plan_wavefront_steps(512, 3);
    assert_eq!(steps.len(), 6);

    // Step 2 overlaps (chunk 2, stage 0), (chunk 1, stage 1), and (chunk 0, stage 2)
    assert_eq!(steps[2].len(), 3);
    assert_eq!((steps[2][0].chunk_idx, steps[2][0].stage_idx), (2, 0));
    assert_eq!((steps[2][1].chunk_idx, steps[2][1].stage_idx), (1, 1));
    assert_eq!((steps[2][2].chunk_idx, steps[2][2].stage_idx), (0, 2));

    // Each stage sees chunk_idx strictly in 0..4 order
    for s in 0..3 {
        let seen: Vec<usize> = steps
            .iter()
            .flat_map(|w| w.iter())
            .filter(|op| op.stage_idx == s)
            .map(|op| op.chunk_idx)
            .collect();
        assert_eq!(seen, vec![0, 1, 2, 3]);
    }
}
