use rand::rngs::StdRng;
use rand::Rng;
use rand::SeedableRng;
use rand_distr::{Distribution, Normal};

/// Integer token-count sampler matching Python `_integer_range_sampler`.
#[derive(Debug)]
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

/// Float sampler matching Python `FloatRangeSampler` semantics.
///
/// Missing bounds default to `average +/- 5 * stdev` (and a floor of `0` for
/// the minimum). When the resolved bounds are equal the average is returned
/// constantly; when `stdev` is absent or zero the sampler draws uniformly
/// between the bounds; otherwise it draws from `Normal(average, stdev)`
/// clamped to the bounds.
#[derive(Debug)]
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

    /// Draw the next sample (see type docs for distribution/clamping rules).
    pub fn sample(&mut self) -> f64 {
        let stdev = self.stdev.filter(|s| *s > 0.0);
        let calc_min = self.min.unwrap_or_else(|| match stdev {
            Some(s) => (self.average - 5.0 * s).max(0.0),
            None => self.average,
        });
        let calc_max = self.max.unwrap_or(match stdev {
            Some(s) => self.average + 5.0 * s,
            None => self.average,
        });
        if calc_min == calc_max {
            return calc_min;
        }
        if let Some(s) = stdev {
            // `average`/`stdev` are user-controlled; fall back to the mean
            // rather than panicking if they produce an invalid distribution.
            let value = match Normal::new(self.average, s) {
                Ok(normal) => normal.sample(&mut self.rng),
                Err(_) => self.average,
            };
            // Same composition as Python `max(min, max(calc_max, value))`;
            // never panics even if the bounds are inverted.
            value.min(calc_max).max(calc_min)
        } else {
            // Python `uniform(a, b)` accepts either bound order.
            let (lo, hi) = if calc_min < calc_max {
                (calc_min, calc_max)
            } else {
                (calc_max, calc_min)
            };
            self.rng.gen_range(lo..hi)
        }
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
    fn integer_sampler_seed_constant_and_clamp() {
        let mut a = IntegerRangeSampler::new(8, Some(0), None, None, 7);
        let mut b = IntegerRangeSampler::new(8, Some(0), None, None, 7);
        let seq_a: Vec<_> = (0..4).map(|_| a.sample()).collect();
        let seq_b: Vec<_> = (0..4).map(|_| b.sample()).collect();
        assert_eq!(seq_a, seq_b);
        assert!(seq_a.iter().all(|v| *v == 8));

        let mut clamped = IntegerRangeSampler::new(100, Some(0), Some(3), Some(5), 1);
        assert_eq!(clamped.sample(), 5);
    }

    /// Same seed repeats; without stdev or bounds the average is returned
    /// constantly; explicit bounds clamp normal draws.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn float_sampler_seed_constant_and_clamp() {
        let mut a = FloatRangeSampler::new(2.5, None, None, None, 7);
        let mut b = FloatRangeSampler::new(2.5, None, None, None, 7);
        let seq_a: Vec<_> = (0..4).map(|_| a.sample()).collect();
        let seq_b: Vec<_> = (0..4).map(|_| b.sample()).collect();
        assert_eq!(seq_a, seq_b);
        assert!(seq_a.iter().all(|v| *v == 2.5));

        let mut clamped = FloatRangeSampler::new(2.5, Some(50.0), Some(3.0), Some(4.0), 1);
        for _ in 0..16 {
            let v = clamped.sample();
            assert!((3.0..=4.0).contains(&v));
        }
    }

    /// Bounds without stdev sample uniformly between them (Python parity).
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn float_sampler_uniform_when_bounds_without_stdev() {
        let mut sampler = FloatRangeSampler::new(5.0, None, Some(1.0), Some(3.0), 11);
        for _ in 0..32 {
            let v = sampler.sample();
            assert!((1.0..3.0).contains(&v), "sample {v} outside (1, 3)");
        }
    }

    /// Missing bounds default to average +/- 5 * stdev (min floored at 0).
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn float_sampler_defaults_bounds_to_five_sigma() {
        let mut sampler = FloatRangeSampler::new(10.0, Some(2.0), None, None, 13);
        for _ in 0..64 {
            let v = sampler.sample();
            assert!((0.0..=20.0).contains(&v), "sample {v} outside [0, 20]");
        }
    }
}
