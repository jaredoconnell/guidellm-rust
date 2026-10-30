//! Python 3 `random.Random` for integer seeds.
//!
//! `Faker.seed_instance` seeds this generator. `StdRng` does not reproduce
//! that sequence, so lorem text would not match GuideLLM.

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7fff_ffff;

/// Mersenne Twister matching CPython's `_random` for a non-negative `seed`.
#[derive(Clone)]
pub struct PyRandom {
    mt: [u32; N],
    index: usize,
}

impl PyRandom {
    pub fn seed(seed: u64) -> Self {
        let mut rng = Self {
            mt: [0; N],
            index: N,
        };
        if seed == 0 {
            rng.init_genrand(0);
        } else {
            let mut key = Vec::new();
            let mut value = seed;
            while value > 0 {
                key.push(value as u32);
                value >>= 32;
            }
            rng.init_by_array(&key);
        }
        rng
    }

    pub fn randint(&mut self, low: i64, high: i64) -> i64 {
        let width = (high - low + 1) as u64;
        low + self.randbelow(width) as i64
    }

    /// CPython `_random.Random.random`: two tempered draws packed into a 53-bit float.
    pub fn random(&mut self) -> f64 {
        let a = f64::from(self.genrand() >> 5);
        let b = f64::from(self.genrand() >> 6);
        (a * 67_108_864.0 + b) * (1.0 / 9_007_199_254_740_992.0)
    }

    pub fn randbelow(&mut self, n: u64) -> u64 {
        let bits = 64 - n.leading_zeros();
        loop {
            let draw = self.getrandbits(bits);
            if draw < n {
                return draw;
            }
        }
    }

    fn getrandbits(&mut self, k: u32) -> u64 {
        if k <= 32 {
            return u64::from(self.genrand() >> (32 - k));
        }
        let words = ((k - 1) / 32 + 1) as usize;
        let mut out = 0u64;
        for i in 0..words - 1 {
            out |= u64::from(self.genrand()) << (32 * i);
        }
        let mut last = self.genrand();
        let remain = k % 32;
        if remain != 0 {
            last >>= 32 - remain;
        }
        out | (u64::from(last) << (32 * (words - 1)))
    }

    fn init_genrand(&mut self, seed: u32) {
        self.mt[0] = seed;
        for i in 1..N {
            let prev = self.mt[i - 1];
            self.mt[i] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        self.index = N;
    }

    fn init_by_array(&mut self, key: &[u32]) {
        self.init_genrand(19_650_218);
        let mut i = 1usize;
        let mut j = 0usize;
        let rounds = N.max(key.len());
        for _ in 0..rounds {
            let prev = self.mt[i - 1];
            self.mt[i] = (self.mt[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1_664_525))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                self.mt[0] = self.mt[N - 1];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
        }
        for _ in 0..N - 1 {
            let prev = self.mt[i - 1];
            self.mt[i] = (self.mt[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1_566_083_941))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                self.mt[0] = self.mt[N - 1];
                i = 1;
            }
        }
        self.mt[0] = UPPER_MASK;
    }

    fn genrand(&mut self) -> u32 {
        if self.index >= N {
            self.twist();
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    fn twist(&mut self) {
        for i in 0..N {
            let x = (self.mt[i] & UPPER_MASK) | (self.mt[(i + 1) % N] & LOWER_MASK);
            let mut xa = x >> 1;
            if !x.is_multiple_of(2) {
                xa ^= MATRIX_A;
            }
            self.mt[i] = self.mt[(i + M) % N] ^ xa;
        }
        self.index = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// First draws from `random.Random(42)`.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn matches_python_random_42() {
        let mut rng = PyRandom::seed(42);
        let draws: Vec<_> = (0..8).map(|_| rng.randint(1, 10)).collect();
        assert_eq!(draws, vec![2, 1, 5, 4, 4, 3, 2, 9]);

        let mut rng = PyRandom::seed(42);
        assert_eq!(rng.randint(60, 140), 74);
        let mut rng = PyRandom::seed(42);
        let first = rng.random();
        assert!((first - 0.6394267984578837).abs() < 1e-15, "{first}");
    }
}
