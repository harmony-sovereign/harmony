use super::*;
use std::collections::HashMap;

#[test]
fn test_hrw_select_owners_deterministic_and_minimal_disruption() {
    let peers: Vec<String> = (0..10).map(|i| format!("peer-{i:02}")).collect();
    let reduced_peers: Vec<String> = peers
        .iter()
        .filter(|p| p.as_str() != "peer-05")
        .cloned()
        .collect();

    let mut original_owners = Vec::with_capacity(200);
    let mut counts: HashMap<String, usize> = HashMap::new();
    for i in 0..200u32 {
        let mut doc_key = [0u8; 32];
        doc_key[..4].copy_from_slice(&i.to_le_bytes());
        doc_key[4..8].copy_from_slice(&(i.wrapping_mul(2_654_435_761)).to_le_bytes());
        let selected_a = hrw_select_owners(&doc_key, &peers, 1);
        let mut reversed = peers.clone();
        reversed.reverse();
        let selected_b = hrw_select_owners(&doc_key, &reversed, 1);
        assert_eq!(selected_a.len(), 1);
        assert_eq!(selected_a, selected_b, "HRW must be order-independent");
        *counts.entry(selected_a[0].clone()).or_default() += 1;
        original_owners.push((doc_key, selected_a[0].clone()));
    }
    assert!(
        counts.len() >= 8,
        "expected wide distribution across 10 peers, got {:?}",
        counts
    );

    let mut reassigned = 0usize;
    let mut unchanged = 0usize;
    for (doc_key, orig) in &original_owners {
        let after = hrw_select_owners(doc_key, &reduced_peers, 1);
        assert_eq!(after.len(), 1);
        if &after[0] == orig {
            unchanged += 1;
        } else {
            reassigned += 1;
        }
    }
    assert!(
        reassigned <= 30,
        "removing 1/10 peer reassigned too many keys: {reassigned}"
    );
    assert!(
        unchanged >= 170,
        "expected >= 170 unchanged owners, got {unchanged}"
    );
}
