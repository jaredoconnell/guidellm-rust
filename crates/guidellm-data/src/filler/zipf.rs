//! Zipf-sampled English words, encoded in chunks.

use std::sync::OnceLock;

use guidellm_tokenizer::Tokenizer;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::buffer::{prefix_then_fill, TokenBuffer};
use super::Filler;
use crate::DataError;

pub struct ZipfFiller {
    rng: StdRng,
    buffer: TokenBuffer,
}

impl ZipfFiller {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
            buffer: TokenBuffer::new(),
        }
    }
}

fn sample_word(rng: &mut StdRng) -> &'static str {
    let words = english_words();
    let cdf = zipf_cdf();
    let draw: f64 = rng.gen();
    let index = match cdf.binary_search_by(|value| {
        value
            .partial_cmp(&draw)
            .unwrap_or(std::cmp::Ordering::Equal)
    }) {
        Ok(index) | Err(index) => index.min(words.len() - 1),
    };
    words[index]
}

impl Filler for ZipfFiller {
    fn token_ids(
        &mut self,
        tokenizer: &dyn Tokenizer,
        count: usize,
        unique: &str,
    ) -> Result<Vec<u32>, DataError> {
        let ZipfFiller { rng, buffer } = self;
        prefix_then_fill(tokenizer, count, unique, |tokenizer, need| {
            buffer.take(tokenizer, need, |chunk| {
                (0..chunk).map(|_| sample_word(rng).to_string()).collect()
            })
        })
    }

    fn reseed(&mut self, seed: u64) {
        self.rng = StdRng::seed_from_u64(seed);
        self.buffer.reset();
    }
}

fn english_words() -> &'static [&'static str] {
    static WORDS: OnceLock<Vec<&'static str>> = OnceLock::new();
    WORDS
        .get_or_init(|| {
            include_str!("english_words.txt")
                .lines()
                .map(str::trim)
                .filter(|word| {
                    !word.is_empty()
                        && !word.starts_with('#')
                        && word.chars().all(|ch| ch.is_ascii_lowercase())
                })
                .collect()
        })
        .as_slice()
}

fn zipf_cdf() -> &'static [f64] {
    static CDF: OnceLock<Vec<f64>> = OnceLock::new();
    CDF.get_or_init(|| {
        let count = english_words().len();
        let mut weights = Vec::with_capacity(count);
        let mut total = 0.0;
        for rank in 1..=count {
            let weight = 1.0 / rank as f64;
            total += weight;
            weights.push(weight);
        }
        let mut running = 0.0;
        weights
            .into_iter()
            .map(|weight| {
                running += weight / total;
                running
            })
            .collect()
    })
    .as_slice()
}
