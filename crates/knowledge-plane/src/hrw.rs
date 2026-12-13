//! Rendezvous (Highest Random Weight / HRW) shard ownership over BLAKE3 digests.

/// Compute deterministic 64-bit HRW score `BLAKE3_u64(peer_id || 0x00 || doc_blake3)`.
pub fn hrw_weight(peer_id: &str, doc_blake3: &[u8; 32]) -> u64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(peer_id.as_bytes());
    hasher.update(&[0x00]);
    hasher.update(doc_blake3);
    let digest = hasher.finalize();
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&digest.as_bytes()[..8]);
    u64::from_le_bytes(bytes)
}

/// Rank `candidate_peers` by descending HRW weight (tie-broken lexicographically by `peer_id`)
/// and return up to `replication_factor` shard owners for `doc_blake3`.
pub fn hrw_select_owners(
    doc_blake3: &[u8; 32],
    candidate_peers: &[String],
    replication_factor: usize,
) -> Vec<String> {
    if replication_factor == 0 || candidate_peers.is_empty() {
        return Vec::new();
    }
    let mut unique: Vec<String> = candidate_peers
        .iter()
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .map(ToOwned::to_owned)
        .collect();
    unique.sort();
    unique.dedup();

    let mut ranked: Vec<(u64, String)> = unique
        .into_iter()
        .map(|peer| (hrw_weight(&peer, doc_blake3), peer))
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked
        .into_iter()
        .take(replication_factor)
        .map(|(_, peer)| peer)
        .collect()
}

#[cfg(test)]
#[path = "hrw_tests.rs"]
mod tests;
