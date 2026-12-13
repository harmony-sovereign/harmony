//! LSH (Locality-Sensitive Hashing) for semantic routing.
//!
//! Random-hyperplane LSH: each of the 64 bits is the sign of the embedding's
//! projection onto a pseudo-random ±1 vector, so vectors at a small angle
//! share most bits. The hyperplanes are derived from a fixed seed with no
//! stored state, which means every node computes identical signatures.
//!
//! The signature is lossy by design: peers publish and match on coarse
//! centroids, never on the embeddings themselves.

/// Seed shared by every node in the swarm; changing it forks the keyspace.
pub const SWARM_SEED: u64 = 0xA15C_0DE5_5EED_0001;

pub struct LshHasher {
    num_bits: usize,
    seed: u64,
}

/// The hasher every node uses for routing keys (64 bits, swarm seed).
pub fn swarm_hasher() -> LshHasher {
    LshHasher::new(64)
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

impl LshHasher {
    /// `num_bits` is clamped to `1..=64`.
    pub fn new(num_bits: usize) -> Self {
        Self::with_seed(num_bits, SWARM_SEED)
    }

    pub fn with_seed(num_bits: usize, seed: u64) -> Self {
        Self {
            num_bits: num_bits.clamp(1, 64),
            seed,
        }
    }

    fn sign(&self, bit: usize, dim: usize) -> f32 {
        let h = splitmix64(self.seed ^ ((bit as u64) << 32) ^ dim as u64);
        if h & 1 == 1 {
            1.0
        } else {
            -1.0
        }
    }

    /// Hash an embedding into an LSH fingerprint.
    pub fn hash(&self, embedding: &[f32]) -> u64 {
        let mut fingerprint = 0u64;
        for bit in 0..self.num_bits {
            let projection: f32 = embedding
                .iter()
                .enumerate()
                .map(|(i, &x)| x * self.sign(bit, i))
                .sum();
            if projection > 0.0 {
                fingerprint |= 1 << bit;
            }
        }
        fingerprint
    }

    /// Number of differing bits; roughly proportional to the angle between
    /// the embeddings the signatures came from.
    pub fn hamming(a: u64, b: u64) -> u32 {
        (a ^ b).count_ones()
    }

    /// Find similar embeddings (same hash).
    pub fn find_neighbors(&self, query_hash: u64, all_hashes: &[(u64, String)]) -> Vec<String> {
        all_hashes
            .iter()
            .filter(|(h, _)| h == &query_hash)
            .map(|(_, cid)| cid.clone())
            .collect()
    }

    /// Greedily reduce signatures to at most `max_centroids` representatives:
    /// a signature within `radius` bits of an existing centroid is absorbed.
    /// Deterministic for a given input order; the result is sorted.
    pub fn cluster_centroids(signatures: &[u64], radius: u32, max_centroids: usize) -> Vec<u64> {
        let mut centroids: Vec<u64> = Vec::new();
        for &sig in signatures {
            if centroids.iter().any(|&c| Self::hamming(c, sig) <= radius) {
                continue;
            }
            if centroids.len() < max_centroids {
                centroids.push(sig);
            }
        }
        centroids.sort_unstable();
        centroids
    }
}

#[cfg(test)]
#[path = "lsh_tests.rs"]
mod tests;
