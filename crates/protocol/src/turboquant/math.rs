//! Orthogonal Fast Walsh-Hadamard Transform (FWHT), deterministic Rademacher
//! sign flipping, and IEEE-754 `f32 <-> f16` bit-level conversions.

/// Deterministic 64-bit SplitMix64 mixing function for reproducible sign masks.
#[inline]
pub(crate) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic `±1.0` Rademacher sign for coordinate `idx` under `seed`.
#[inline]
fn rademacher_sign(seed: u64, idx: usize) -> f32 {
    if (splitmix64(seed ^ (idx as u64)) & 1) == 1 {
        1.0
    } else {
        -1.0
    }
}

/// Convert IEEE-754 `f32` to IEEE-754 `f16` bit pattern (`u16`).
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    // Preserve Inf / quiet NaN with original sign bit.
    if exp == 255 {
        if mant != 0 {
            return sign | 0x7e00;
        }
        return sign | 0x7c00;
    }
    let new_exp = exp - 127 + 15;
    // Clamp finite overflow to max finite f16 (`65504.0` = `0x7bff`) rather than Inf
    // so downstream norm scaling stays finite.
    if new_exp >= 31 {
        return sign | 0x7bff;
    }
    // Underflow to f16 subnormal or signed zero.
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        return sign | ((m + 0x0000_1000) >> 13) as u16;
    }
    // Round-to-nearest-up on bit 12 (`0x1000`), bumping exponent on mantissa carry.
    let rounded = mant + 0x0000_1000;
    if (rounded & 0x0080_0000) != 0 {
        let bumped_exp = new_exp + 1;
        if bumped_exp >= 31 {
            return sign | 0x7bff;
        }
        return sign | ((bumped_exp as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

/// Convert IEEE-754 `f16` bit pattern (`u16`) back to `f32`.
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Normalize f16 subnormal into an explicit leading-1 f32 mantissa.
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    let f32_exp = (exp + 127 - 15) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

/// Power-of-two padded dimension `P >= max(dim, 4)` required by FWHT.
#[inline]
pub fn padded_hadamard_dim(dim: usize) -> usize {
    dim.max(4).next_power_of_two()
}

/// Orthonormal Fast Walsh-Hadamard transform in-place (`H_P / sqrt(P)` satisfies `H_P^T H_P = I`).
fn fwht_in_place(buf: &mut [f32]) {
    let n = buf.len();
    let mut h = 1usize;
    while h < n {
        let step = h * 2;
        let mut i = 0usize;
        while i < n {
            for j in i..(i + h) {
                let u = buf[j];
                let v = buf[j + h];
                buf[j] = u + v;
                buf[j + h] = u - v;
            }
            i += step;
        }
        h = step;
    }
    let inv_sqrt = 1.0 / (n as f32).sqrt();
    for x in buf.iter_mut() {
        *x *= inv_sqrt;
    }
}

/// Apply a seeded orthogonal Walsh-Hadamard transform $y = \frac{1}{\sqrt{P}} H_P (s \odot x)$
/// where $P = \text{next\_power\_of\_two}(\max(d, 4))$.
pub fn walsh_hadamard_rotate(x: &[f32], seed: u64) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let p = padded_hadamard_dim(x.len());
    let mut buf = vec![0.0f32; p];
    for (i, &val) in x.iter().enumerate() {
        buf[i] = val * rademacher_sign(seed, i);
    }
    fwht_in_place(&mut buf);
    buf
}

/// Exact orthogonal inverse $x = s \odot (\frac{1}{\sqrt{P}} H_P y)$ truncated to `orig_dim`.
pub fn walsh_hadamard_unrotate(rotated: &[f32], orig_dim: usize, seed: u64) -> Vec<f32> {
    if orig_dim == 0 || rotated.is_empty() {
        return Vec::new();
    }
    let p = rotated.len().next_power_of_two();
    let mut buf = vec![0.0f32; p];
    buf[..rotated.len()].copy_from_slice(rotated);
    fwht_in_place(&mut buf);
    buf.truncate(orig_dim);
    for (i, val) in buf.iter_mut().enumerate() {
        *val *= rademacher_sign(seed, i);
    }
    buf
}
