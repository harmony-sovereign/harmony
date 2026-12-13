//! Federated retrieval trait, two-stage LSH + TurboQuant centroid peer
//! ranking, and deterministic global top-k chunk merging.

use crate::lsh::LshHasher;
use crate::Result;
use async_trait::async_trait;
use protocol::PublishCentroids;

/// One chunk returned by a peer.
#[derive(Debug, Clone, PartialEq)]
pub struct RetrievedChunk {
    pub peer_id: String,
    pub source_id: String,
    pub text: String,
    /// Cosine similarity reported by the owning peer.
    pub score: f32,
}

/// Federated peer-to-peer retriever. `node-daemon` implements it over QUIC;
/// this crate only defines the contract and the pure ranking helpers.
#[async_trait]
pub trait FederatedRetriever: Send + Sync {
    /// Query the peers most likely to hold relevant chunks and return the
    /// merged global top-`top_k`, best first.
    async fn retrieve(&self, query_embedding: Vec<f32>, top_k: u32) -> Result<Vec<RetrievedChunk>>;
}

/// Pick which peers to query: rank by the smallest Hamming distance between
/// the query signature and any of the peer's published centroids, keep those
/// within `max_hamming`, and take the closest `fanout`. Ties break by peer id.
pub fn rank_peers(
    query_signature: u64,
    ads: &[(String, PublishCentroids)],
    fanout: usize,
    max_hamming: u32,
) -> Vec<String> {
    let mut ranked: Vec<(u32, &String)> = ads
        .iter()
        .filter_map(|(peer, ad)| {
            let nearest = ad
                .bucket_keys
                .iter()
                .map(|&key| LshHasher::hamming(key, query_signature))
                .min()?;
            (nearest <= max_hamming).then_some((nearest, peer))
        })
        .collect();
    ranked.sort();
    ranked
        .into_iter()
        .take(fanout)
        .map(|(_, p)| p.clone())
        .collect()
}

/// Hybrid peer ranking: filter candidate shards via fast 64-bit LSH Hamming
/// distance (`<= max_hamming`) and rerank using TurboQuant's unbiased QJL
/// inner-product estimator against `centroid_sketches` when present.
pub fn rank_peers_with_sketches(
    query_embedding: &[f32],
    query_signature: u64,
    ads: &[(String, PublishCentroids)],
    fanout: usize,
    max_hamming: u32,
) -> Vec<String> {
    if fanout == 0 || ads.is_empty() {
        return Vec::new();
    }
    let codec = protocol::TurboQuantCodec::default();
    let norm = query_embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
    let unit_query: Vec<f32> = if norm > 0.0 {
        query_embedding.iter().map(|x| x / norm).collect()
    } else {
        query_embedding.to_vec()
    };
    let prepared = (!unit_query.is_empty()).then(|| codec.prepare_query(&unit_query));

    let mut ranked: Vec<(f32, u32, &String)> = ads
        .iter()
        .filter_map(|(peer, ad)| {
            // Stage 1: prune distant shards via coarse 64-bit LSH Hamming radius.
            let nearest = ad
                .bucket_keys
                .iter()
                .map(|&key| LshHasher::hamming(key, query_signature))
                .min()?;
            if nearest > max_hamming {
                return None;
            }
            // Stage 2: rerank surviving candidates with unbiased TurboQuant QJL
            // centroid inner products, falling back to normalized Hamming proximity
            // for legacy peers that only publish LSH bucket keys.
            let sketch_score = match prepared.as_ref() {
                Some(prep) if !ad.centroid_sketches.is_empty() => ad
                    .centroid_sketches
                    .iter()
                    .filter(|sk| sk.orig_dim as usize == prep.orig_dim)
                    .map(|sk| codec.asymmetric_dot(prep, sk))
                    .fold(f32::NEG_INFINITY, f32::max),
                _ => f32::NEG_INFINITY,
            };
            let effective_score = if sketch_score.is_finite() {
                sketch_score
            } else {
                1.0 - (nearest as f32) / 32.0
            };
            Some((effective_score, nearest, peer))
        })
        .collect();

    ranked.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(b.2))
    });
    ranked
        .into_iter()
        .take(fanout)
        .map(|(_, _, p)| p.clone())
        .collect()
}

/// Merge per-peer results into one global top-`k`: best score first, one
/// entry per distinct text (the first, i.e. best-scoring, wins).
pub fn merge_top_k(mut chunks: Vec<RetrievedChunk>, k: usize) -> Vec<RetrievedChunk> {
    chunks.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| (&a.peer_id, &a.source_id).cmp(&(&b.peer_id, &b.source_id)))
    });
    let mut seen = std::collections::HashSet::new();
    chunks.retain(|c| seen.insert(c.text.clone()));
    chunks.truncate(k);
    chunks
}

/// Mock federated retriever for testing.
pub struct MockFederatedRetriever;

#[async_trait]
impl FederatedRetriever for MockFederatedRetriever {
    async fn retrieve(
        &self,
        _query_embedding: Vec<f32>,
        top_k: u32,
    ) -> Result<Vec<RetrievedChunk>> {
        Ok((0..top_k)
            .map(|i| RetrievedChunk {
                peer_id: "mock-peer".into(),
                source_id: format!("mock_cid_{i}"),
                text: format!("mock text {i}"),
                score: 1.0 - i as f32 / 100.0,
            })
            .collect())
    }
}

#[cfg(test)]
#[path = "retriever_tests.rs"]
mod tests;
