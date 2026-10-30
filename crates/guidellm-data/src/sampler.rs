use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, Normal};

/// Integer token-count sampler matching Python `_integer_range_sampler`.
pub struct IntegerRangeSampler {
    average: f64,
    stdev: Option<f64>,
    min: Option<u64>,
    max: Option<u64>,
    rng: StdRng,
}

impl IntegerRangeSampler {
    /// `average` is used directly when `stdev` is `None` or zero; otherwise
    /// values are drawn from `Normal(average, stdev)`, rounded, and clamped
    /// to `[min, max]` (and always `>= 1`).
    pub fn new(
        average: u64,
        stdev: Option<u64>,
        min: Option<u64>,
        max: Option<u64>,
        seed: u64,
    ) -> Self {
        Self {
            average: average as f64,
            stdev: stdev.map(|s| s as f64),
            min,
            max,
            rng: StdRng::seed_from_u64(seed),
        }
    }

    /// Draw the next sample (see constructor docs for distribution/clamping).
    pub fn sample(&mut self) -> u64 {
        let mut value = if let Some(stdev) = self.stdev {
            if stdev > 0.0 {
                // `average`/`stdev` are user-controlled; fall back to the mean
                // rather than panicking if they produce an invalid distribution.
                match Normal::new(self.average, stdev) {
                    Ok(normal) => normal.sample(&mut self.rng),
                    Err(_) => self.average,
                }
            } else {
                self.average
            }
        } else {
            self.average
        };
        value = value.round().max(1.0);
        let mut v = value as u64;
        if let Some(min) = self.min {
            v = v.max(min);
        }
        if let Some(max) = self.max {
            v = v.min(max);
        }
        v.max(1)
    }
}

pub struct FloatRangeSampler {
    average: f64,
    stdev: Option<f64>,
    min: Option<f64>,
    max: Option<f64>,
    rng: StdRng,
}

impl FloatRangeSampler {
    pub fn new(
        average: f64,
        stdev: Option<f64>,
        min: Option<f64>,
        max: Option<f64>,
        seed: u64,
    ) -> Self {
        Self {
            average,
            stdev,
            min,
            max,
            rng: StdRng::seed_from_u64(seed),
        }
    }

    /// Draw the next sample, same distribution/clamp rules as [`IntegerRangeSampler::sample`].
    pub fn sample(&mut self) -> f64 {
        let mut value = if let Some(stdev) = self.stdev {
            if stdev > 0.0 {
                // `average`/`stdev` are user-controlled; fall back to the mean
                // rather than panicking if they produce an invalid distribution.
                match Normal::new(self.average, stdev) {
                    Ok(normal) => normal.sample(&mut self.rng),
                    Err(_) => self.average,
                }
            } else {
                self.average
            }
        } else {
            self.average
        };
        if let Some(min) = self.min {
            value = value.max(min);
        }
        if let Some(max) = self.max {
            value = value.min(max);
        }
        value.max(0.0)
    }

    /// Occasionally used when delay is fixed.
    pub fn constant(value: f64) -> Self {
        Self {
            average: value,
            stdev: None,
            min: None,
            max: None,
            rng: StdRng::seed_from_u64(0),
        }
    }
}

/// Sample an inter-request delay, or `None` if `delay` itself is `None`
/// (delay is an opt-in synthetic-data feature).
pub fn sample_optional_delay(
    delay: Option<f64>,
    stdev: Option<f64>,
    min: Option<f64>,
    max: Option<f64>,
    seed: u64,
) -> Option<f64> {
    delay.map(|avg| FloatRangeSampler::new(avg, stdev, min, max, seed).sample())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Same seed repeats; zero stdev is constant; clamps apply.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn sampler_seed_constant_and_clamp() {
        let mut a = IntegerRangeSampler::new(8, Some(0), None, None, 7);
        let mut b = IntegerRangeSampler::new(8, Some(0), None, None, 7);
        let seq_a: Vec<_> = (0..4).map(|_| a.sample()).collect();
        let seq_b: Vec<_> = (0..4).map(|_| b.sample()).collect();
        assert_eq!(seq_a, seq_b);
        assert!(seq_a.iter().all(|v| *v == 8));

        let mut clamped = IntegerRangeSampler::new(100, Some(0), Some(3), Some(5), 1);
        assert_eq!(clamped.sample(), 5);
    }
}
