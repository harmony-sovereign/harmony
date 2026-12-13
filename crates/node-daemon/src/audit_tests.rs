use super::*;

fn id(s: &str) -> PeerId {
    s.to_string()
}

#[test]
fn sampler_respects_rate_bounds_and_is_deterministic() {
    let mut never = AuditSampler::new(SessionId(1), 0.0);
    let mut always = AuditSampler::new(SessionId(1), 1.0);
    assert!((0..100).all(|_| !never.sample() && always.sample()));

    let draw = |rate| {
        let mut s = AuditSampler::new(SessionId(42), rate);
        (0..2000).filter(|_| s.sample()).count()
    };
    assert_eq!(draw(0.1), draw(0.1));
    let hits = draw(0.1);
    assert!((120..=280).contains(&hits), "{hits} of 2000 at rate 0.1");
    assert!(!AuditSampler::new(SessionId(1), f64::NAN).sample());
}

#[test]
fn judge_blames_the_primary_only_when_it_stands_alone() {
    let primary = id("p");
    assert!(judge(&primary, &[]).is_empty());
    assert!(judge(&primary, &[(id("a"), Some(true)), (id("b"), None)]).is_empty());
    // Every answering shadow disagrees (including a lone one): blame the primary.
    assert_eq!(judge(&primary, &[(id("a"), Some(false))]), [id("p")]);
    assert_eq!(
        judge(&primary, &[(id("a"), Some(false)), (id("b"), Some(false))]),
        [id("p")]
    );
    // One agrees, one dissents: the dissenter is the odd one out.
    assert_eq!(
        judge(&primary, &[(id("a"), Some(true)), (id("b"), Some(false))]),
        [id("b")]
    );
    // Unreachable shadows do not count either way.
    assert_eq!(
        judge(&primary, &[(id("a"), Some(false)), (id("b"), None)]),
        [id("p")]
    );
}

#[test]
fn verify_disagreement_counts_against_the_last_stage() {
    let range = LayerRange { start: 16, end: 32 };
    let audit = StageAudit {
        primary: id("p"),
        range,
        verdicts: vec![(id("s"), Some(true))],
    };
    assert!(faults_from(std::slice::from_ref(&audit), None).is_empty());
    assert!(faults_from(std::slice::from_ref(&audit), Some(&[(id("s"), Some(true))])).is_empty());
    let faults = faults_from(&[audit], Some(&[(id("s"), Some(false))]));
    assert_eq!(faults.len(), 1);
    assert_eq!((faults[0].peer.as_str(), faults[0].layers), ("p", range));
}

#[test]
fn a_peer_is_reported_once_across_stages() {
    let mk = |start, end| StageAudit {
        primary: id("same"),
        range: LayerRange { start, end },
        verdicts: vec![(id("s"), Some(false))],
    };
    assert_eq!(faults_from(&[mk(0, 8), mk(8, 16)], None).len(), 1);
}

#[test]
fn trim_snapshot_accepts_seq_len_ge_p_and_truncates_rows() {
    use compute_plane::turboquant::TurboQuantCodec;
    use protocol::KvSessionSnapshot;

    let codec = TurboQuantCodec::default();
    let n_kv_heads = 2usize;
    let head_dim = 16usize;
    let full_seq = 5usize;
    let rows: Vec<Vec<f32>> = (0..full_seq * n_kv_heads)
        .map(|r| vec![(r + 1) as f32; head_dim])
        .collect();
    let k_batch = compute_plane::turboquant::quantize_batch(&codec, &rows);
    let v_batch = compute_plane::turboquant::quantize_batch(&codec, &rows);

    let snapshot = KvSessionSnapshot {
        layer_range: LayerRange { start: 0, end: 2 },
        seq_len: full_seq as u32,
        n_kv_heads: n_kv_heads as u16,
        head_dim: head_dim as u16,
        layers: vec![(k_batch, v_batch)],
    };

    assert!(trim_snapshot_to_prefix(snapshot.clone(), 6).is_none());

    let exact = trim_snapshot_to_prefix(snapshot.clone(), 5).expect("exact match");
    assert_eq!(exact.seq_len, 5);
    assert_eq!(exact.layers[0].0.len(), 5 * n_kv_heads);

    let trimmed = trim_snapshot_to_prefix(snapshot, 3).expect("truncated");
    assert_eq!(trimmed.seq_len, 3);
    assert_eq!(trimmed.layers[0].0.len(), 3 * n_kv_heads);
    assert_eq!(trimmed.layers[0].1.len(), 3 * n_kv_heads);
}

#[test]
fn test_audit_sampler_sample_with_rate_respects_bounds_and_dynamic_rate() {
    let mut disabled = AuditSampler::new(SessionId(9), 0.0);
    assert!((0..100).all(|_| !disabled.sample_with_rate(1.0)));

    let mut always = AuditSampler::new(SessionId(9), 1.0);
    assert!((0..100).all(|_| always.sample_with_rate(0.0)));

    let mut adaptive = AuditSampler::new(SessionId(42), 0.05);
    assert!((0..100).all(|_| adaptive.sample_with_rate(1.0)));

    let mut low = AuditSampler::new(SessionId(42), 0.5);
    let hits = (0..2000).filter(|_| low.sample_with_rate(0.05)).count();
    assert!(
        (60..=150).contains(&hits),
        "{hits} of 2000 at dynamic rate 0.05"
    );
}
