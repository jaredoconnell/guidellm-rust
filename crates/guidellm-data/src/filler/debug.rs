//! Repeated pad token. Fast, and not realistic prompt text.

use guidellm_tokenizer::Tokenizer;

use super::Filler;
use crate::DataError;

pub struct DebugFiller {
    salt: u64,
    counter: u64,
}

impl DebugFiller {
    pub fn new(seed: u64) -> Self {
        Self {
            salt: seed,
            counter: 0,
        }
    }
}

impl Filler for DebugFiller {
    fn token_ids(
        &mut self,
        tokenizer: &dyn Tokenizer,
        count: usize,
        unique: &str,
    ) -> Result<Vec<u32>, DataError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let owned;
        let prefix = if unique.is_empty() {
            self.counter += 1;
            owned = format!("h{}-{}", self.salt, self.counter);
            owned.as_str()
        } else {
            unique
        };
        let mut ids = tokenizer.encode_ids(prefix)?;
        let pad = tokenizer
            .encode_ids(" tok")?
            .first()
            .copied()
            .or_else(|| ids.last().copied())
            .unwrap_or(0);
        if ids.len() >= count {
            ids.truncate(count);
            return Ok(ids);
        }
        ids.resize(count, pad);
        Ok(ids)
    }

    fn reseed(&mut self, seed: u64) {
        self.salt = seed;
        self.counter = 0;
    }
}
