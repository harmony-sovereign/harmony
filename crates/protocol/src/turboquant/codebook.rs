//! 2D polar Lloyd-Max shell codebooks and compact bitstream packers for PolarQuant.

use std::f32::consts::PI;
use std::sync::OnceLock;

/// Lookup table of MSE-optimal 2D polar quantization centroids in normalized $\mathcal{N}(0, I_2)$ space.
#[derive(Debug, Clone)]
pub(crate) struct PolarCodebook {
    points: Vec<(f32, f32)>,
}

impl PolarCodebook {
    /// Return the nearest centroid index in squared Euclidean distance.
    #[inline]
    pub(crate) fn nearest(&self, a: f32, b: f32) -> u8 {
        let mut best_idx = 0u8;
        let mut best_dist = f32::INFINITY;
        for (idx, &(cx, cy)) in self.points.iter().enumerate() {
            let dx = a - cx;
            let dy = b - cy;
            let d2 = dx * dx + dy * dy;
            if d2 < best_dist {
                best_dist = d2;
                best_idx = idx as u8;
            }
        }
        best_idx
    }

    /// Decode centroid index `idx` back to its `(x, y)` coordinates.
    #[inline]
    pub(crate) fn decode(&self, idx: u8) -> (f32, f32) {
        self.points.get(idx as usize).copied().unwrap_or((0.0, 0.0))
    }
}

/// Initialize concentric `(radius, count, phase)` shells and refine via 25 iterations of
/// deterministic 2D Gaussian Lloyd-Max quadrature over Rayleigh radial density $r e^{-r^2/2}$.
fn build_optimal_polar_codebook(shells: &[(f32, usize, f32)]) -> PolarCodebook {
    let mut points = Vec::new();
    for &(radius, count, phase) in shells {
        if count == 1 && radius == 0.0 {
            points.push((0.0, 0.0));
            continue;
        }
        for k in 0..count {
            let theta = phase + (2.0 * PI * (k as f32)) / (count as f32);
            points.push((radius * theta.cos(), radius * theta.sin()));
        }
    }

    let nr = 100usize;
    let nt = 96usize;
    let dr = 5.0f32 / (nr as f32);
    let dtheta = (2.0 * PI) / (nt as f32);

    for _iter in 0..25 {
        let mut sum_x = vec![0.0f64; points.len()];
        let mut sum_y = vec![0.0f64; points.len()];
        let mut sum_w = vec![0.0f64; points.len()];

        for ir in 0..nr {
            let r = (ir as f32 + 0.5) * dr;
            let radial_weight = (r as f64) * (-0.5 * (r as f64) * (r as f64)).exp() * (dr as f64);
            for it in 0..nt {
                let theta = (it as f32 + 0.5) * dtheta;
                let x = r * theta.cos();
                let y = r * theta.sin();
                let w = radial_weight * (dtheta as f64) / (2.0 * std::f64::consts::PI);

                let mut best = 0usize;
                let mut best_d = f32::INFINITY;
                for (idx, &(cx, cy)) in points.iter().enumerate() {
                    let d = (x - cx) * (x - cx) + (y - cy) * (y - cy);
                    if d < best_d {
                        best_d = d;
                        best = idx;
                    }
                }
                sum_x[best] += (x as f64) * w;
                sum_y[best] += (y as f64) * w;
                sum_w[best] += w;
            }
        }

        for i in 0..points.len() {
            if sum_w[i] > 1e-9 {
                points[i] = ((sum_x[i] / sum_w[i]) as f32, (sum_y[i] / sum_w[i]) as f32);
            }
        }
    }

    PolarCodebook { points }
}

/// Cached 24-centroid Rayleigh-optimal codebook (`24^5 = 7,962,624 < 2^23` packs 5 pairs into 23 bits).
pub(crate) fn codebook_24() -> &'static PolarCodebook {
    static BOOK: OnceLock<PolarCodebook> = OnceLock::new();
    BOOK.get_or_init(|| {
        build_optimal_polar_codebook(&[
            (0.42, 4, 0.0),
            (1.08, 7, PI / 14.0),
            (1.78, 8, PI / 16.0),
            (2.68, 5, PI / 10.0),
        ])
    })
}

/// Cached 8-centroid compact polar codebook (3 bits per pair = 1.5 bits/channel).
pub(crate) fn codebook_8() -> &'static PolarCodebook {
    static BOOK: OnceLock<PolarCodebook> = OnceLock::new();
    BOOK.get_or_init(|| build_optimal_polar_codebook(&[(0.0, 1, 0.0), (1.28, 7, 0.0)]))
}

/// Little-endian bit-level writer for variable-width polar code packing.
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
}

impl BitWriter {
    pub(crate) fn with_capacity_bits(bits: usize) -> Self {
        Self {
            bytes: vec![0u8; bits.div_ceil(8)],
            bit_pos: 0,
        }
    }

    #[inline]
    pub(crate) fn write_bits(&mut self, value: u32, width: usize) {
        for b in 0..width {
            if ((value >> b) & 1) != 0 {
                let pos = self.bit_pos + b;
                self.bytes[pos >> 3] |= 1u8 << (pos & 7);
            }
        }
        self.bit_pos += width;
    }

    pub(crate) fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

/// Little-endian bit-level reader paired with [`BitWriter`].
pub(crate) struct BitReader<'a> {
    bytes: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit_pos: 0 }
    }

    #[inline]
    pub(crate) fn read_bits(&mut self, width: usize) -> u32 {
        let mut out = 0u32;
        for b in 0..width {
            let pos = self.bit_pos + b;
            let byte = self.bytes.get(pos >> 3).copied().unwrap_or(0);
            if ((byte >> (pos & 7)) & 1) != 0 {
                out |= 1u32 << b;
            }
        }
        self.bit_pos += width;
        out
    }
}
