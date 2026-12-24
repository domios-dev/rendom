//! Fast IEEE CRC32 checksums and 128-bit digest helpers.

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Compute standard IEEE CRC32 over `bytes`.
pub(crate) fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
    }
    !crc
}

/// Deterministic 64-bit hash (FNV-1a mixed with SplitMix64 finalizer).
pub(crate) fn hash64(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    splitmix64(h)
}

/// Incremental 128-bit deterministic hasher for job spec fingerprints.
pub(crate) struct Hasher128 {
    lo: u64,
    hi: u64,
}

impl Hasher128 {
    pub(crate) fn new() -> Self {
        Self {
            lo: 0xCBF2_9CE4_8422_2325,
            hi: 0xAF63_DC4C_8601_EC8C,
        }
    }

    pub(crate) fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_u64(bytes.len() as u64);
        for &b in bytes {
            self.lo ^= b as u64;
            self.lo = self.lo.wrapping_mul(0x0000_0100_0000_01B3);
            self.hi = self.hi.rotate_left(7) ^ (b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            self.hi = self.hi.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        }
    }

    pub(crate) fn write_u8(&mut self, v: u8) {
        self.write_u64(v as u64);
    }

    pub(crate) fn write_u32(&mut self, v: u32) {
        self.write_u64(v as u64);
    }

    pub(crate) fn write_u64(&mut self, v: u64) {
        self.lo ^= v;
        self.lo = self.lo.wrapping_mul(0x0000_0100_0000_01B3);
        self.hi ^= v.rotate_left(29);
        self.hi = self.hi.wrapping_mul(0x94D0_49BB_1331_11EB);
    }

    pub(crate) fn finish(self) -> (u64, u64) {
        (
            splitmix64(self.lo ^ self.hi.rotate_left(17)),
            splitmix64(self.hi ^ self.lo.rotate_left(31)),
        )
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}
