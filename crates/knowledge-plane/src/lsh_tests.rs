use super::*;

/// Deterministic pseudo-random vector in [-1, 1].
fn vector(seed: u64, dim: usize) -> Vec<f32> {
    (0..dim)
        .map(|i| (splitmix64(seed * 1_000_003 + i as u64) % 2001) as f32 / 1000.0 - 1.0)
        .collect()
}

#[test]
fn test_lsh_hash_is_deterministic_and_sensitive_to_input() {
    let h = LshHasher::new(64);
    let a = vector(1, 128);
    assert_eq!(h.hash(&a), h.hash(&a));
    assert_eq!(h.hash(&a), swarm_hasher().hash(&a), "all nodes agree");
    assert_ne!(h.hash(&a), h.hash(&vector(2, 128)));
    assert_eq!(
        h.hash(&[0.0; 16]),
        0,
        "zero vector has no positive projections"
    );
}

#[test]
fn similar_vectors_are_closer_than_unrelated_ones() {
    let h = LshHasher::new(64);
    let base = vector(7, 256);
    let near: Vec<f32> = base
        .iter()
        .zip(vector(8, 256))
        .map(|(b, n)| b + 0.15 * n)
        .collect();
    let far = vector(99, 256);

    let d_near = LshHasher::hamming(h.hash(&base), h.hash(&near));
    let d_far = LshHasher::hamming(h.hash(&base), h.hash(&far));
    assert!(d_near < d_far, "near {d_near} should beat far {d_far}");
    assert!(d_near <= 12, "near {d_near}");
    assert!(
        d_far >= 16,
        "unrelated vectors differ in ~half the bits, got {d_far}"
    );
}

#[test]
fn bit_count_is_clamped() {
    let v = vector(3, 32);
    assert_eq!(LshHasher::new(8).hash(&v) >> 8, 0);
    assert_eq!(LshHasher::new(0).hash(&v) >> 1, 0);
    let _ = LshHasher::new(1000).hash(&v);
}

#[test]
fn test_lsh_find_neighbors() {
    let hasher = LshHasher::new(8);
    let candidates = vec![
        (0b10101010u64, "cid-1".to_string()),
        (0b10101010u64, "cid-2".to_string()),
        (0b01010101u64, "cid-3".to_string()),
    ];

    let neighbors = hasher.find_neighbors(0b10101010u64, &candidates);
    assert_eq!(neighbors.len(), 2);
    assert!(neighbors.contains(&"cid-1".to_string()));
}

#[test]
fn centroids_absorb_near_duplicates_and_respect_the_cap() {
    let sigs = [0u64, 0b11, u64::MAX, u64::MAX ^ 1, 0xFFFF_0000_0000_0000];
    let c = LshHasher::cluster_centroids(&sigs, 4, 10);
    assert_eq!(c, vec![0, 0xFFFF_0000_0000_0000, u64::MAX]);
    assert_eq!(LshHasher::cluster_centroids(&sigs, 0, 2).len(), 2);
    assert!(LshHasher::cluster_centroids(&[], 4, 10).is_empty());
}
