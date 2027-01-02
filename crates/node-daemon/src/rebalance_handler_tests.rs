use super::*;
use crate::handler::SharedEngine;
use compute_plane::MockBackend;
use latency_engine::ActivationQuantizer;
use std::sync::{Arc, RwLock};
use tokio::sync::Mutex;

fn donor_handoff(now: Instant) -> PendingSplitHandoff {
    PendingSplitHandoff {
        new_peer_id: "joiner-peer".into(),
        delegated_range: LayerRange { start: 4, end: 8 },
        retained_range: LayerRange { start: 0, end: 4 },
        deadline: now + SPLIT_HANDOFF_TTL,
    }
}

#[test]
fn split_handoff_rolls_back_when_the_joiner_never_registers() {
    let t0 = Instant::now();
    let mut book = SplitHandoffBook::default();
    assert_eq!(
        book.sweep(t0, |_| false),
        SplitHandoffOutcome::Idle,
        "sweeping an empty book is a no-op"
    );

    book.record(donor_handoff(t0));
    assert_eq!(
        book.pending().map(PendingSplitHandoff::full_range),
        Some(LayerRange { start: 0, end: 8 })
    );

    // Inside the TTL with no registration yet: keep reserving `[4..8)`.
    assert_eq!(
        book.sweep(t0 + SPLIT_HANDOFF_TTL - Duration::from_millis(1), |_| false),
        SplitHandoffOutcome::Idle
    );
    assert!(book.pending().is_some());

    // The joiner dropped out: at the deadline the donor must re-widen to `[0..8)`.
    let outcome = book.sweep(t0 + SPLIT_HANDOFF_TTL, |_| false);
    let SplitHandoffOutcome::Rollback(expired) = outcome else {
        panic!("expected rollback after joiner dropout, got {outcome:?}");
    };
    assert_eq!(
        expired.full_range(),
        LayerRange { start: 0, end: 8 },
        "rollback must restore the donor's whole pre-split range so [mid..end) is owned again"
    );
    assert!(
        book.pending().is_none(),
        "a resolved handoff must not be rolled back twice"
    );
    assert_eq!(
        book.sweep(t0 + SPLIT_HANDOFF_TTL * 2, |_| false),
        SplitHandoffOutcome::Idle
    );
}

#[test]
fn split_handoff_confirms_only_for_the_delegated_joiner() {
    let t0 = Instant::now();
    let mut book = SplitHandoffBook::default();
    book.record(donor_handoff(t0));

    // Some other peer registering must not confirm the handoff.
    assert_eq!(
        book.sweep(t0 + Duration::from_millis(5), |peer| peer == "someone-else"),
        SplitHandoffOutcome::Idle
    );
    assert!(book.pending().is_some());

    let outcome = book.sweep(t0 + Duration::from_millis(10), |peer| peer == "joiner-peer");
    let SplitHandoffOutcome::Confirmed(done) = outcome else {
        panic!("expected confirmation once the joiner registers, got {outcome:?}");
    };
    assert_eq!(done.delegated_range, LayerRange { start: 4, end: 8 });
    assert!(book.pending().is_none());
}

#[tokio::test]
async fn rollback_reloads_the_full_donor_slice_and_restores_the_assigned_range() {
    let retained = LayerRange { start: 0, end: 4 };
    let engine = MockBackend::new();
    let engine: SharedEngine = Arc::new(Mutex::new(Box::new(engine)));
    engine.lock().await.load_layer_slice(0, 8).await.unwrap();
    // Donor narrowed to its retained half by `handle_split_slice_request`.
    engine.lock().await.narrow_layer_slice(0, 4).await.unwrap();

    let handler = NodeHandler::new(
        engine.clone(),
        Arc::new(RwLock::new(Some(retained))),
        Arc::new(ActivationQuantizer::new(128)),
        false,
    );

    let pending = donor_handoff(Instant::now());
    apply_donor_restore(&handler, pending.full_range())
        .await
        .expect("rollback reloads the pre-split slice");

    assert_eq!(
        handler.assigned_range(),
        Some(LayerRange { start: 0, end: 8 }),
        "[4..8) must be owned by the donor again after the joiner dropped out"
    );
}
