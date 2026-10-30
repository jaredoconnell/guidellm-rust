//! Chunked token buffer shared by zipf and corpus fillers.
//!
//! Words are encoded in batches so a long trace does not encode once per block.

use guidellm_tokenizer::Tokenizer;

use crate::DataError;

pub const CHUNK_WORDS: usize = 512;

pub struct TokenBuffer {
    ids: Vec<u32>,
    cursor: usize,
}

impl TokenBuffer {
    pub fn new() -> Self {
        Self {
            ids: Vec::new(),
            cursor: 0,
        }
    }

    pub fn reset(&mut self) {
        self.ids.clear();
        self.cursor = 0;
    }

    /// Next `count` ids, extending `ids` by encoding `words` when the cursor runs out.
    pub fn take(
        &mut self,
        tokenizer: &dyn Tokenizer,
        count: usize,
        mut next_words: impl FnMut(usize) -> Vec<String>,
    ) -> Result<Vec<u32>, DataError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        while self.cursor + count > self.ids.len() {
            let words = next_words(CHUNK_WORDS);
            if words.is_empty() {
                return Err(DataError::Message("filler has no words to encode".into()));
            }
            let text = words.join(" ");
            let encoded = tokenizer.encode_ids(&text)?;
            if encoded.is_empty() {
                return Err(DataError::Message(
                    "tokenizer encoded filler text to zero tokens".into(),
                ));
            }
            self.ids.extend(encoded);
        }
        let start = self.cursor;
        self.cursor += count;
        Ok(self.ids[start..self.cursor].to_vec())
    }
}

/// Encode `unique` first, then take the remaining ids from `fill`.
pub fn prefix_then_fill(
    tokenizer: &dyn Tokenizer,
    count: usize,
    unique: &str,
    mut fill: impl FnMut(&dyn Tokenizer, usize) -> Result<Vec<u32>, DataError>,
) -> Result<Vec<u32>, DataError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut ids = if unique.is_empty() {
        Vec::new()
    } else {
        tokenizer.encode_ids(unique)?
    };
    if ids.len() >= count {
        ids.truncate(count);
        return Ok(ids);
    }
    ids.extend(fill(tokenizer, count - ids.len())?);
    if ids.len() > count {
        ids.truncate(count);
    }
    Ok(ids)
}
