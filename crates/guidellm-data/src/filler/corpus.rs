//! Walk a text file in word order, wrapping when the file ends.

use std::fs;
use std::path::Path;

use guidellm_tokenizer::Tokenizer;

use super::buffer::{prefix_then_fill, TokenBuffer, CHUNK_WORDS};
use super::Filler;
use crate::DataError;

pub struct CorpusFiller {
    words: Vec<String>,
    index: usize,
    buffer: TokenBuffer,
}

impl CorpusFiller {
    pub fn open(path: &Path, seed: u64) -> Result<Self, DataError> {
        let text = fs::read_to_string(path).map_err(|err| {
            DataError::Message(format!(
                "failed to read filler corpus {}: {err}",
                path.display()
            ))
        })?;
        let words: Vec<String> = text.split_whitespace().map(str::to_string).collect();
        if words.is_empty() {
            return Err(DataError::Message(format!(
                "filler corpus {} has no words",
                path.display()
            )));
        }
        let mut filler = Self {
            words,
            index: 0,
            buffer: TokenBuffer::new(),
        };
        filler.reseed(seed);
        Ok(filler)
    }
}

impl Filler for CorpusFiller {
    fn token_ids(
        &mut self,
        tokenizer: &dyn Tokenizer,
        count: usize,
        unique: &str,
    ) -> Result<Vec<u32>, DataError> {
        let CorpusFiller {
            words,
            index,
            buffer,
        } = self;
        prefix_then_fill(tokenizer, count, unique, |tokenizer, need| {
            buffer.take(tokenizer, need, |n| {
                let n = if n == 0 { CHUNK_WORDS } else { n };
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    out.push(words[*index].clone());
                    *index = (*index + 1) % words.len();
                }
                out
            })
        })
    }

    fn reseed(&mut self, seed: u64) {
        // Graph seeds are consecutive (`seed + iteration`). `seed % len` then
        // starts every prompt a word or two apart, so they all slide across
        // the same passage (often the Gutenberg header). Mix the seed so
        // nearby iterations land far apart in the file.
        self.index = mix_seed(seed) % self.words.len();
        self.buffer.reset();
    }
}

/// SplitMix64. Consecutive inputs map to distant outputs.
fn mix_seed(seed: u64) -> usize {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)) as usize
}
