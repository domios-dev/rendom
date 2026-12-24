//! Every random number of a film. No state: the same question always has the same answer.
//!
//! `slang/random.slang` holds the same functions for shaders.
//!
//! The mixing step is the 32 bit finalizer of MurmurHash3, written from its formula.
//! Source: aappleby/smhasher, src/MurmurHash3.cpp, commit
//! 92cf3702fcfaadc84eb7bef59825a23e0cd84f56, public domain.

/// The dimension that moves a ray inside its pixel; it uses two numbers, this and the next.
pub const PIXEL: u32 = 0;
/// The place on the lens; two numbers.
pub const LENS: u32 = 2;
/// The first dimension the look crate may share out.
pub const LOOK: u32 = 4;

fn finish(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^ (h >> 16)
}

fn mix(words: &[u32]) -> u32 {
    words
        .iter()
        .fold(0, |h, word| finish(h.wrapping_add(0x9e37_79b9) ^ word))
}

/// The random number of a sample in a picture: from film seed, frame, pixel, sample, dimension.
pub fn of_sample(film_seed: u64, frame: u32, pixel: [u32; 2], sample: u32, dimension: u32) -> u32 {
    let [low, high] = [film_seed as u32, (film_seed >> 32) as u32];
    mix(&[low, high, frame, pixel[0], pixel[1], sample, dimension])
}

/// The random number of a piece or point: the same in every frame, pixel and sample.
/// `seed` is the attribute `seed` of the element.
pub fn of_element(seed: u32, dimension: u32) -> u32 {
    mix(&[seed, dimension])
}

/// A number from 0 up to, not including, 1.
pub fn unit(random: u32) -> f32 {
    (random >> 8) as f32 / 16_777_216.0
}
