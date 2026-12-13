//! `RAGRoute` privacy-preserving silo router combining LSH Hamming gates,
//! TurboQuant centroid QJL inner products, and 2048-bit lexical token Bloom filters.

use crate::embedding::fnv1a64;
use crate::lsh::LshHasher;
use protocol::{PublishCentroids, TurboQuantCodec};

/// Number of `u64` words in a 2048-bit lexical Bloom filter.
pub const BLOOM_WORDS_U64: usize = 32;
/// Number of independent FNV-1a hash probes per inserted token.
pub const BLOOM_NUM_HASHES: u32 = 3;
const BLOOM_BITS: usize = BLOOM_WORDS_U64 * 64;

/// 2048-bit lexical token Bloom filter advertised inside [`PublishCentroids`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenBloomFilter {
    words: [u64; BLOOM_WORDS_U64],
}

impl Default for TokenBloomFilter {
    fn default() -> Self {
        Self::new()
    }
}

fn tokenize_normalized(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

fn bloom_bit_positions(token: &str) -> [usize; BLOOM_NUM_HASHES as usize] {
    let base = fnv1a64(token.as_bytes());
    let mut salted = Vec::with_capacity(token.len() + 2);
    salted.extend_from_slice(token.as_bytes());
    salted.extend_from_slice(b"#2");
    let step = fnv1a64(&salted) | 1;
    let mut positions = [0usize; BLOOM_NUM_HASHES as usize];
    for (i, pos) in positions.iter_mut().enumerate() {
        let h = base.wrapping_add((i as u64).wrapping_mul(step));
        *pos = (h % (BLOOM_BITS as u64)) as usize;
    }
    positions
}

impl TokenBloomFilter {
    /// Create an empty 2048-bit Bloom filter.
    pub fn new() -> Self {
        Self {
            words: [0u64; BLOOM_WORDS_U64],
        }
    }

    /// Reconstruct a Bloom filter from up to 32 `u64` words.
    pub fn from_words(words: &[u64]) -> Self {
        let mut arr = [0u64; BLOOM_WORDS_U64];
        let count = words.len().min(BLOOM_WORDS_U64);
        arr[..count].copy_from_slice(&words[..count]);
        Self { words: arr }
    }

    /// Export the 32 `u64` words for wire advertisement.
    pub fn to_words(&self) -> Vec<u64> {
        self.words.to_vec()
    }

    fn insert_normalized_token(&mut self, token: &str) {
        for bit_idx in bloom_bit_positions(token) {
            let word = bit_idx / 64;
            let bit = bit_idx % 64;
            self.words[word] |= 1u64 << bit;
        }
    }

    fn contains_normalized_token(&self, token: &str) -> bool {
        bloom_bit_positions(token).into_iter().all(|bit_idx| {
            let word = bit_idx / 64;
            let bit = bit_idx % 64;
            (self.words[word] & (1u64 << bit)) != 0
        })
    }

    /// Tokenize `text` and insert every normalized alphanumeric token.
    pub fn insert_text(&mut self, text: &str) {
        for tok in tokenize_normalized(text) {
            self.insert_normalized_token(&tok);
        }
    }

    /// Return `true` if `token` (normalized into alphanumeric sub-tokens) may be present.
    pub fn contains_token(&self, token: &str) -> bool {
        let subtokens = tokenize_normalized(token);
        if subtokens.is_empty() {
            return false;
        }
        subtokens
            .iter()
            .all(|sub| self.contains_normalized_token(sub))
    }

    /// Fraction of query tokens present in this Bloom filter (`0.0..=1.0`).
    pub fn query_overlap_ratio(&self, query_text: &str) -> f32 {
        let tokens = tokenize_normalized(query_text);
        if tokens.is_empty() {
            return 0.0;
        }
        let hits = tokens
            .iter()
            .filter(|tok| self.contains_normalized_token(tok))
            .count();
        hits as f32 / tokens.len() as f32
    }
}

/// Ranked candidate silo returned by [`route_rag_silos`].
#[derive(Debug, Clone, PartialEq)]
pub struct RagRoutePeer {
    /// Target peer identifier.
    pub peer_id: String,
    /// Combined `RAGRoute` ranking score (higher is better).
    pub score: f32,
    /// Semantic TurboQuant QJL centroid score (or Hamming proximity fallback).
    pub centroid_score: f32,
    /// Lexical Bloom filter token overlap ratio (`0.0..=1.0`).
    pub bloom_overlap: f32,
    /// Nearest 64-bit LSH Hamming distance across the peer's centroids.
    pub nearest_hamming: u32,
}

/// Select the top `top_peers` silos using LSH Hamming gating, TurboQuant centroid
/// QJL inner products, and lexical Bloom filter overlap.
pub fn route_rag_silos(
    query_embedding: &[f32],
    query_text: Option<&str>,
    query_signature: u64,
    ads: &[(String, PublishCentroids)],
    top_peers: usize,
    max_hamming: u32,
) -> Vec<RagRoutePeer> {
    if top_peers == 0 || ads.is_empty() {
        return Vec::new();
    }
    let codec = TurboQuantCodec::default();
    let norm = query_embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
    let unit_query: Vec<f32> = if norm > 0.0 {
        query_embedding.iter().map(|x| x / norm).collect()
    } else {
        query_embedding.to_vec()
    };
    let prepared = (!unit_query.is_empty()).then(|| codec.prepare_query(&unit_query));
    let query_str = query_text.map(str::trim).filter(|s| !s.is_empty());

    let mut ranked: Vec<RagRoutePeer> = ads
        .iter()
        .filter_map(|(peer_id, ad)| {
            let (nearest_hamming, centroid_score) = if ad.bucket_keys.is_empty() {
                if ad.num_chunks > 0 && !ad.token_bloom_filter.is_empty() && query_str.is_some() {
                    (0, 0.0)
                } else {
                    return None;
                }
            } else {
                let nearest = ad
                    .bucket_keys
                    .iter()
                    .map(|&key| LshHasher::hamming(key, query_signature))
                    .min()?;
                if nearest > max_hamming {
                    return None;
                }
                let sketch_score = match prepared.as_ref() {
                    Some(prep) if !ad.centroid_sketches.is_empty() => ad
                        .centroid_sketches
                        .iter()
                        .filter(|sk| sk.orig_dim as usize == prep.orig_dim)
                        .map(|sk| codec.asymmetric_dot(prep, sk))
                        .fold(f32::NEG_INFINITY, f32::max),
                    _ => f32::NEG_INFINITY,
                };
                let cscore = if sketch_score.is_finite() {
                    sketch_score
                } else {
                    1.0 - (nearest as f32) / 32.0
                };
                (nearest, cscore)
            };
            let bloom_overlap = match query_str {
                Some(qt) if !ad.token_bloom_filter.is_empty() => {
                    TokenBloomFilter::from_words(&ad.token_bloom_filter).query_overlap_ratio(qt)
                }
                _ => 0.0,
            };
            let score = centroid_score + 0.35 * bloom_overlap;
            Some(RagRoutePeer {
                peer_id: peer_id.clone(),
                score,
                centroid_score,
                bloom_overlap,
                nearest_hamming,
            })
        })
        .collect();

    ranked.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.nearest_hamming.cmp(&b.nearest_hamming))
            .then_with(|| a.peer_id.cmp(&b.peer_id))
    });
    ranked.truncate(top_peers);
    ranked
}

#[cfg(test)]
#[path = "rag_route_tests.rs"]
mod tests;
