//! Python's `random` module for the two calls the networks make: `random.seed(n)` with an
//! integer and `random.uniform(a, b)`. It is the Mersenne Twister (MT19937) seeded the
//! way `CPython` seeds it, so the same seed gives the same weights, bit for bit.

const N: usize = 624;
const M: usize = 397;

/// A Mersenne Twister in the state `random.seed(n)` leaves Python's generator in.
#[derive(Clone)]
pub struct PyRandom {
    mt: [u32; N],
    mti: usize,
}

impl PyRandom {
    /// `random.seed(seed)` for a non-negative integer that fits in 64 bits.
    #[must_use]
    pub fn new(seed: u64) -> PyRandom {
        let lo = seed as u32;
        let hi = (seed >> 32) as u32;
        if hi == 0 {
            PyRandom::from_key(&[lo])
        } else {
            PyRandom::from_key(&[lo, hi])
        }
    }

    /// `random.seed(n)` where `abs(n)` is given as its 32-bit words, least significant
    /// first, without high zero words (`CPython`'s key; zero is `[0]`).
    #[must_use]
    pub fn from_key(key: &[u32]) -> PyRandom {
        let key: &[u32] = if key.is_empty() { &[0] } else { key };
        let mut r = PyRandom { mt: [0; N], mti: N };
        r.init_genrand(19_650_218);
        let (mut i, mut j) = (1usize, 0usize);
        let mut k = N.max(key.len());
        while k > 0 {
            let prev = r.mt[i - 1];
            r.mt[i] = (r.mt[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1_664_525))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                r.mt[0] = r.mt[N - 1];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
            k -= 1;
        }
        k = N - 1;
        while k > 0 {
            let prev = r.mt[i - 1];
            r.mt[i] = (r.mt[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1_566_083_941))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                r.mt[0] = r.mt[N - 1];
                i = 1;
            }
            k -= 1;
        }
        r.mt[0] = 0x8000_0000;
        r
    }

    /// `random.seed(n)` for an integer given as decimal digits, with an optional sign.
    /// Returns `None` when the text is not an integer.
    #[must_use]
    pub fn from_decimal(text: &str) -> Option<PyRandom> {
        let digits = text.strip_prefix('-').unwrap_or(text);
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        // Repeated division by 2**32 of the decimal digits gives the words.
        let mut dec: Vec<u32> = digits.bytes().map(|b| u32::from(b - b'0')).collect();
        let mut words = Vec::new();
        while dec.iter().any(|&d| d != 0) {
            let mut rem: u64 = 0;
            let mut quot = Vec::with_capacity(dec.len());
            for &d in &dec {
                let cur = rem * 10 + u64::from(d);
                quot.push((cur >> 32) as u32);
                rem = cur & 0xFFFF_FFFF;
            }
            words.push(rem as u32);
            let first = quot.iter().position(|&q| q != 0).unwrap_or(quot.len());
            dec = quot[first..].to_vec();
        }
        Some(PyRandom::from_key(&words))
    }

    fn init_genrand(&mut self, s: u32) {
        self.mt[0] = s;
        for i in 1..N {
            let prev = self.mt[i - 1];
            self.mt[i] = 1_812_433_253u32.wrapping_mul(prev ^ (prev >> 30)).wrapping_add(i as u32);
        }
        self.mti = N;
    }

    /// The next 32 random bits (`getrandbits(32)`).
    pub fn next_u32(&mut self) -> u32 {
        const UPPER: u32 = 0x8000_0000;
        const LOWER: u32 = 0x7fff_ffff;
        const MATRIX_A: u32 = 0x9908_b0df;
        if self.mti >= N {
            for kk in 0..N {
                let y = (self.mt[kk] & UPPER) | (self.mt[(kk + 1) % N] & LOWER);
                let mag = if y & 1 == 1 { MATRIX_A } else { 0 };
                self.mt[kk] = self.mt[(kk + M) % N] ^ (y >> 1) ^ mag;
            }
            self.mti = 0;
        }
        let mut y = self.mt[self.mti];
        self.mti += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// `random.random()`: 53 random bits as a float in [0, 1).
    pub fn random(&mut self) -> f64 {
        let a = self.next_u32() >> 5;
        let b = self.next_u32() >> 6;
        (f64::from(a) * 67_108_864.0 + f64::from(b)) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// `random.uniform(a, b)`: `a + (b - a) * random()`.
    pub fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.random()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_python_seed_42() {
        // python3 -c "import random; random.seed(42); print(random.random())"
        let mut r = PyRandom::new(42);
        assert_eq!(r.random(), 0.639_426_798_457_883_7);
        // random.seed(0); random.random()
        let mut r = PyRandom::new(0);
        assert_eq!(r.random(), 0.844_421_851_525_048_1);
    }

    #[test]
    fn decimal_seed_words() {
        let mut a = PyRandom::from_decimal("18446744073709551621").unwrap(); // 2**64 + 5
        let mut b = PyRandom::from_key(&[5, 0, 1]);
        assert_eq!(a.next_u32(), b.next_u32());
        assert!(PyRandom::from_decimal("x1").is_none());
    }
}
