//! Deterministic RNG and multi-scale procedural noise for bit-identical strokes.
//!
//! Uses SplitMix64 (Steele et al. 2014, public domain) and the MurmurHash3 64-bit
//! finalizer `fmix64` (aappleby/smhasher, public domain).

/// Deterministic 64-bit pseudo-random number generator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// Creates a new deterministic generator from `seed`.
    pub fn new(seed: u64) -> Self {
        Self {
            state: mix64(seed ^ 0x9E37_79B9_7F4A_7C15),
        }
    }

    /// Derives an independent child stream from this seed and a salt.
    pub fn fork(seed: u64, salt: u64) -> Self {
        Self::new(mix64(seed) ^ mix64(salt.wrapping_mul(0xBF58_476D_1CE4_E5B9)))
    }

    /// Next 64-bit value (SplitMix64).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix64(self.state)
    }

    /// Uniform `f32` in `[0, 1)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as u32) as f32 * (1.0 / (1u32 << 24) as f32)
    }

    /// Uniform `f32` in `[lo, hi)`.
    #[inline]
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }

    /// Signed uniform `f32` in `[-1, 1)`.
    #[inline]
    pub fn signed(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }

    /// Approximate standard normal via Irwin-Hall (sum of 4 uniforms - 2), bounded in `[-2, 2]`.
    #[inline]
    pub fn normal_approx(&mut self) -> f32 {
        (self.next_f32() + self.next_f32() + self.next_f32() + self.next_f32() - 2.0) * 0.866_025_4
    }

    /// Uniform index in `0..len` (returns 0 if `len == 0`).
    #[inline]
    pub fn index(&mut self, len: usize) -> usize {
        if len == 0 {
            0
        } else {
            (self.next_u64() % len as u64) as usize
        }
    }

    /// Boolean with probability `p`.
    #[inline]
    pub fn chance(&mut self, p: f32) -> bool {
        self.next_f32() < p
    }
}

/// MurmurHash3 64-bit finalizer (`aappleby/smhasher`, public domain).
#[inline]
pub fn mix64(mut k: u64) -> u64 {
    k ^= k >> 33;
    k = k.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    k ^= k >> 33;
    k = k.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    k ^= k >> 33;
    k
}

/// Deterministic 2D integer hash returning `[0, 1)`.
#[inline]
pub fn hash2(x: i32, y: i32, seed: u64) -> f32 {
    let h = mix64(
        seed ^ (x as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (y as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9),
    );
    ((h >> 40) as u32) as f32 * (1.0 / (1u32 << 24) as f32)
}

/// Smooth quintic interpolation.
#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// 2D smooth value noise in `[0, 1]`.
pub fn value_noise_2d(x: f32, y: f32, seed: u64) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = fade(x - ix as f32);
    let fy = fade(y - iy as f32);
    let a = hash2(ix, iy, seed);
    let b = hash2(ix + 1, iy, seed);
    let c = hash2(ix, iy + 1, seed);
    let d = hash2(ix + 1, iy + 1, seed);
    let top = a + (b - a) * fx;
    let bot = c + (d - c) * fx;
    top + (bot - top) * fy
}

/// Multi-octave fractional Brownian motion in `[0, 1]`.
pub fn fbm_2d(mut x: f32, mut y: f32, octaves: u32, seed: u64) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut norm = 0.0;
    for oct in 0..octaves {
        sum += amp * value_noise_2d(x, y, seed.wrapping_add(oct as u64 * 0x517C_C1B7));
        norm += amp;
        // Slight rotation between octaves avoids axis-aligned grid artifacts.
        let nx = 1.6 * x - 1.2 * y + 17.3;
        let ny = 1.2 * x + 1.6 * y - 9.7;
        x = nx;
        y = ny;
        amp *= 0.5;
    }
    if norm > 0.0 { sum / norm } else { 0.5 }
}

/// 2D Worley (cellular) noise returning `(f1, f2 - f1)` where `f1` is distance to nearest cell centre.
pub fn worley_2d(x: f32, y: f32, seed: u64) -> (f32, f32) {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let mut f1 = 10.0f32;
    let mut f2 = 10.0f32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let cx = ix + dx;
            let cy = iy + dy;
            let jx = cx as f32 + hash2(cx, cy, seed);
            let jy = cy as f32 + hash2(cx, cy, seed ^ 0xA5A5_5A5A_1357_2468);
            let dist = ((jx - x).powi(2) + (jy - y).powi(2)).sqrt();
            if dist < f1 {
                f2 = f1;
                f1 = dist;
            } else if dist < f2 {
                f2 = dist;
            }
        }
    }
    (f1.min(1.5), (f2 - f1).clamp(0.0, 1.5))
}

/// Anisotropic cotton/cellulose fibre noise along a given angle.
pub fn fibre_noise_2d(x: f32, y: f32, angle: f32, stretch: f32, seed: u64) -> f32 {
    let (s, c) = angle.sin_cos();
    let rx = (c * x + s * y) / stretch;
    let ry = -s * x + c * y;
    let n = value_noise_2d(rx, ry, seed);
    // Sharpen ridges to resemble fine laid paper fibres.
    let ridge = 1.0 - (n * 2.0 - 1.0).abs();
    ridge * ridge
}
