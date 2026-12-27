//! Unit tests for fixed-capacity [`ExpertActivationMap`] (`M7.4`).

use crate::moe::{
    ExpertActivationMap, MoeError, DEFAULT_ACTIVATION_DECAY, MAX_ACTIVATION_MAP_CELLS,
};
use protocol::moe::MAX_EXPERTS_PER_LAYER;

#[test]
fn rejects_invalid_construction_params() {
    assert!(matches!(
        ExpertActivationMap::new(0, 8, DEFAULT_ACTIVATION_DECAY),
        Err(MoeError::Budget(_))
    ));
    assert!(matches!(
        ExpertActivationMap::new(2, 0, DEFAULT_ACTIVATION_DECAY),
        Err(MoeError::Config(_))
    ));
    assert!(matches!(
        ExpertActivationMap::new(2, MAX_EXPERTS_PER_LAYER + 1, DEFAULT_ACTIVATION_DECAY),
        Err(MoeError::Config(_))
    ));
    for bad_decay in [0.0, -0.1, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            matches!(
                ExpertActivationMap::new(2, 8, bad_decay),
                Err(MoeError::Budget(_))
            ),
            "expected decay {bad_decay} to be rejected"
        );
    }
    let over_layers = (MAX_ACTIVATION_MAP_CELLS / (MAX_EXPERTS_PER_LAYER as usize)) as u16 + 1;
    assert!(matches!(
        ExpertActivationMap::new(over_layers, MAX_EXPERTS_PER_LAYER, 0.5),
        Err(MoeError::Budget(_))
    ));
}

#[test]
fn ewma_decay_and_pointer_stability() {
    let mut map = ExpertActivationMap::new(2, 4, 0.5).expect("valid map");
    assert_eq!(map.num_layers(), 2);
    assert_eq!(map.experts_per_layer(), 4);
    assert_eq!(map.decay(), 0.5);
    assert_eq!(map.capacity_cells(), 8);

    let initial_ptr = map.layer_scores(0).unwrap().as_ptr();
    map.record_step(0, &[(1, 2.0), (3, 4.0)]).unwrap();
    assert_eq!(map.layer_steps(0).unwrap(), 1);
    assert_eq!(map.layer_scores(0).unwrap(), &[0.0, 1.0, 0.0, 2.0]);

    map.record_step(0, &[(1, 2.0)]).unwrap();
    assert_eq!(map.layer_steps(0).unwrap(), 2);
    assert_eq!(map.layer_scores(0).unwrap(), &[0.0, 1.5, 0.0, 1.0]);

    map.record_hit(1, 2, 1.0).unwrap();
    assert_eq!(map.layer_steps(1).unwrap(), 1);
    assert_eq!(map.layer_scores(1).unwrap(), &[0.0, 0.0, 0.5, 0.0]);

    // Fixed-capacity guarantee: backing buffer pointer never changes.
    assert_eq!(map.layer_scores(0).unwrap().as_ptr(), initial_ptr);
}

#[test]
fn entropy_bounds_uniform_vs_skewed_and_single_hot() {
    let mut map = ExpertActivationMap::new(3, 4, 1.0).unwrap();
    // Layer 0: empty -> 0.0
    assert_eq!(map.layer_entropy(0).unwrap(), 0.0);
    assert_eq!(map.layer_normalized_entropy(0).unwrap(), 0.0);

    // Layer 0: single-hot -> 0.0
    map.record_step(0, &[(2, 10.0)]).unwrap();
    assert!(map.layer_entropy(0).unwrap().abs() < 1e-12);
    assert!(map.layer_normalized_entropy(0).unwrap().abs() < 1e-12);

    // Layer 1: uniform -> ln(4), normalized = 1.0
    map.record_step(1, &[(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0)])
        .unwrap();
    assert!((map.layer_entropy(1).unwrap() - 4.0_f64.ln()).abs() < 1e-12);
    assert!((map.layer_normalized_entropy(1).unwrap() - 1.0).abs() < 1e-12);

    // Layer 2: skewed -> strictly between 0 and 1
    map.record_step(2, &[(0, 9.0), (1, 1.0)]).unwrap();
    let h_norm = map.layer_normalized_entropy(2).unwrap();
    assert!(h_norm > 0.0 && h_norm < 1.0);

    // Single-expert edge case -> normalized entropy = 0.0
    let mut single = ExpertActivationMap::new(1, 1, 0.5).unwrap();
    single.record_step(0, &[(0, 1.0)]).unwrap();
    assert_eq!(single.layer_normalized_entropy(0).unwrap(), 0.0);
}

#[test]
fn deterministic_top_hot_tie_breaking_and_validation() {
    let mut map = ExpertActivationMap::new(1, 5, 1.0).unwrap();
    map.record_step(0, &[(3, 2.0), (1, 2.0), (4, 5.0), (0, 1.0)])
        .unwrap();
    assert_eq!(map.top_hot_experts(0, 0).unwrap(), vec![]);
    assert_eq!(
        map.top_hot_experts(0, 3).unwrap(),
        vec![(4, 5.0), (1, 2.0), (3, 2.0)]
    );

    // Out-of-range layer / expert and invalid weights must fail without mutating state.
    assert!(matches!(
        map.record_hit(1, 0, 1.0),
        Err(MoeError::InvalidRouting { .. })
    ));
    assert!(matches!(
        map.record_hit(0, 5, 1.0),
        Err(MoeError::Config(_))
    ));
    for bad_w in [-0.5, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            map.record_hit(0, 0, bad_w),
            Err(MoeError::InvalidRouting { .. })
        ));
        assert!(matches!(
            map.record_step(0, &[(0, 1.0), (1, bad_w)]),
            Err(MoeError::InvalidRouting { .. })
        ));
    }
    assert!(matches!(
        map.record_step(0, &[(0, 1.0), (5, 1.0)]),
        Err(MoeError::Config(_))
    ));
    // State remained untouched by failed record_step.
    assert_eq!(map.layer_steps(0).unwrap(), 1);
    assert_eq!(map.layer_scores(0).unwrap()[0], 1.0);
}

#[test]
fn reset_and_drop_zeroize_state() {
    let mut map = ExpertActivationMap::new(2, 4, 0.5).unwrap();
    map.record_step(0, &[(0, 3.0), (2, 1.0)]).unwrap();
    map.record_hit(1, 3, 2.0).unwrap();

    map.reset();
    assert_eq!(map.layer_steps(0).unwrap(), 0);
    assert_eq!(map.layer_steps(1).unwrap(), 0);
    assert!(map.layer_scores(0).unwrap().iter().all(|&v| v == 0.0));
    assert!(map.layer_scores(1).unwrap().iter().all(|&v| v == 0.0));

    // Exercise Drop zeroization cleanly.
    map.record_hit(0, 1, 4.0).unwrap();
    drop(map);
}
