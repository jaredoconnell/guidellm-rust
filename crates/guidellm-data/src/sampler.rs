use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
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

/// Word pool for synthetic prompt filler (Faker-like; no extra dependency).
const FILLER_WORDS: &[&str] = &[
    "about",
    "after",
    "again",
    "almost",
    "always",
    "another",
    "around",
    "because",
    "before",
    "between",
    "beyond",
    "bright",
    "cause",
    "change",
    "clear",
    "close",
    "common",
    "could",
    "culture",
    "current",
    "during",
    "early",
    "earth",
    "every",
    "example",
    "family",
    "finish",
    "follow",
    "force",
    "found",
    "future",
    "general",
    "great",
    "group",
    "happen",
    "health",
    "history",
    "human",
    "idea",
    "important",
    "include",
    "increase",
    "interest",
    "issue",
    "keep",
    "kind",
    "knowledge",
    "large",
    "later",
    "learn",
    "leave",
    "level",
    "life",
    "light",
    "likely",
    "little",
    "local",
    "long",
    "look",
    "major",
    "make",
    "matter",
    "maybe",
    "mean",
    "medical",
    "member",
    "might",
    "mind",
    "moment",
    "money",
    "month",
    "more",
    "morning",
    "most",
    "mother",
    "move",
    "much",
    "music",
    "must",
    "name",
    "nation",
    "nature",
    "near",
    "need",
    "never",
    "night",
    "north",
    "nothing",
    "notice",
    "number",
    "often",
    "once",
    "only",
    "open",
    "order",
    "other",
    "over",
    "own",
    "part",
    "people",
    "perhaps",
    "person",
    "place",
    "plan",
    "play",
    "point",
    "power",
    "present",
    "press",
    "problem",
    "program",
    "public",
    "quality",
    "question",
    "quite",
    "rather",
    "reach",
    "read",
    "real",
    "reason",
    "recent",
    "remain",
    "report",
    "result",
    "return",
    "reveal",
    "right",
    "room",
    "same",
    "school",
    "second",
    "seem",
    "sense",
    "service",
    "several",
    "shall",
    "should",
    "show",
    "side",
    "since",
    "small",
    "social",
    "some",
    "something",
    "song",
    "soon",
    "sound",
    "south",
    "speak",
    "start",
    "state",
    "still",
    "story",
    "study",
    "such",
    "system",
    "take",
    "tell",
    "than",
    "that",
    "their",
    "them",
    "then",
    "there",
    "these",
    "thing",
    "think",
    "this",
    "those",
    "though",
    "three",
    "through",
    "time",
    "today",
    "together",
    "toward",
    "town",
    "under",
    "until",
    "upon",
    "value",
    "very",
    "view",
    "want",
    "water",
    "week",
    "well",
    "west",
    "what",
    "when",
    "where",
    "which",
    "while",
    "white",
    "whole",
    "whose",
    "will",
    "with",
    "within",
    "without",
    "word",
    "work",
    "world",
    "would",
    "write",
    "year",
    "young",
];

/// Generate `n` random words joined by spaces (deterministic given `rng` state).
pub fn lorem_words(n: usize, rng: &mut StdRng) -> String {
    let mut out = String::new();
    for i in 0..n {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(FILLER_WORDS[rng.gen_range(0..FILLER_WORDS.len())]);
    }
    out
}

/// Faker-like sentence filler roughly `max_nb_chars` characters (Python `faker.text`).
pub fn faker_like_text(max_nb_chars: usize, rng: &mut StdRng) -> String {
    let max_nb_chars = max_nb_chars.max(5);
    let mut out = String::new();
    while out.len() < max_nb_chars {
        let words_in_sentence = rng.gen_range(4..12);
        let words = lorem_words(words_in_sentence, rng);
        let mut chars = words.chars();
        let sentence = match chars.next() {
            Some(first) => format!("{}{}.", first.to_ascii_uppercase(), chars.as_str()),
            None => ".".into(),
        };
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&sentence);
    }
    if out.len() > max_nb_chars {
        out.truncate(max_nb_chars);
    }
    out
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
