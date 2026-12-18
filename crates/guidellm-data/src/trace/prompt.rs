//! Hash-id token blocks shared by Mooncake and WEKA.
//!
//! The same hash id reuses one block. A new id must not match a sibling that
//! shares the previous id. Each `copies` pass starts from an empty table.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use guidellm_tokenizer::Tokenizer;

use crate::filler::Filler;
use crate::DataError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockTail {
    /// Last block may be shorter than `block_size` (Mooncake).
    Remainder,
    /// Full blocks only; drop a partial trailing id, then append leftover tokens (WEKA).
    DropPartial,
}

struct BlockEntry {
    /// Immutable token ids shared between the block cache and sibling checks.
    ids: Arc<[u32]>,
    text: Arc<str>,
}

pub struct HashPromptBuilder {
    block_size: u64,
    tail: BlockTail,
    /// previous hash -> blocks already issued to siblings
    siblings: HashMap<Option<i64>, Vec<Arc<[u32]>>>,
    /// `(hash id, block size)` -> token block and its decoded text.
    ///
    /// Size is part of the key because the same hash id can appear as a full
    /// block in one prompt and as a short trailing block in another.
    blocks: HashMap<(i64, u64), BlockEntry>,
    salt: u64,
    attempts_used: u64,
    /// Shared so a per-conversation hash table can keep drawing from the copy's filler.
    filler: Arc<Mutex<Box<dyn Filler>>>,
}

impl HashPromptBuilder {
    /// `salt` seeds generated filler text so different trace copies produce
    /// distinct (but reproducible) token blocks for the same hash id.
    pub fn new(block_size: u64, tail: BlockTail, salt: u64, filler: Box<dyn Filler>) -> Self {
        Self {
            block_size: block_size.max(1),
            tail,
            siblings: HashMap::new(),
            blocks: HashMap::new(),
            salt,
            attempts_used: 0,
            filler: Arc::new(Mutex::new(filler)),
        }
    }

    /// Empty hash tables that keep drawing from this builder's filler.
    pub fn duplicate_tables(&self) -> Self {
        Self {
            block_size: self.block_size,
            tail: self.tail,
            siblings: HashMap::new(),
            blocks: HashMap::new(),
            salt: self.salt,
            attempts_used: 0,
            filler: Arc::clone(&self.filler),
        }
    }

    /// Draw `count` tokens from the shared filler and decode them.
    pub fn fill_text(&self, tokenizer: &dyn Tokenizer, count: usize) -> Result<String, DataError> {
        self.filler
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .text(tokenizer, count, "")
    }

    /// Clear per-copy block/sibling state and reseed, for a fresh trace copy
    /// pass (hash-id block reuse must not leak across copies).
    pub fn reset(&mut self, salt: u64) {
        self.siblings.clear();
        self.blocks.clear();
        self.salt = salt;
        self.attempts_used = 0;
        self.filler
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .reseed(salt);
    }

    /// Build prompt text for `input_tokens` covering `hash_ids` in order.
    ///
    /// Block tail policy:
    /// - `Remainder`: the final hash block is shortened to the leftover token
    ///   count so the ids sum to exactly `input_tokens`.
    /// - `DropPartial`: full blocks only; a partial trailing hash id is dropped
    ///   and the leftover tokens are generated as a fresh block.
    ///
    /// A malformed trace whose hash-id list is shorter than the token count is
    /// padded with a fresh block, and extra ids are truncated, so the decoded
    /// prompt always matches the recorded `input_tokens`.
    pub fn prompt(
        &mut self,
        tokenizer: &dyn Tokenizer,
        hash_ids: &[i64],
        input_tokens: u64,
    ) -> Result<String, DataError> {
        if hash_ids.is_empty() || input_tokens == 0 {
            let ids = self
                .filler
                .lock()
                .unwrap_or_else(|err| err.into_inner())
                .token_ids(tokenizer, input_tokens as usize, "")?;
            return tokenizer.decode(&ids).map_err(DataError::from);
        }
        let mut ids = Vec::new();
        let mut pieces: Vec<Arc<str>> = Vec::new();
        let piecewise = tokenizer.decode_joins_across_boundaries();
        let mut prev: Option<i64> = None;
        let full = input_tokens / self.block_size;
        let rem = input_tokens % self.block_size;
        // Borrow the required prefix of the hash-id slice instead of copying it.
        let mut limit = hash_ids.len();
        if self.tail == BlockTail::DropPartial {
            let expected = (full + u64::from(rem > 0)) as usize;
            limit = limit.min(expected);
            if limit == expected && rem > 0 {
                limit = limit.saturating_sub(1);
            }
        }
        for (index, hash_id) in hash_ids[..limit].iter().copied().enumerate() {
            let is_last = index + 1 == limit;
            let size = if self.tail == BlockTail::Remainder && is_last && rem > 0 {
                rem
            } else {
                self.block_size
            };
            let entry = self.block_for(tokenizer, hash_id, prev, size)?;
            ids.extend_from_slice(&entry.ids);
            if piecewise {
                pieces.push(Arc::clone(&entry.text));
            }
            prev = Some(hash_id);
        }
        if self.tail == BlockTail::DropPartial && rem > 0 {
            let extra = self.fresh_block(tokenizer, rem, prev)?;
            ids.extend_from_slice(&extra.ids);
            if piecewise {
                pieces.push(Arc::clone(&extra.text));
            }
        }
        // Preserve the accounting invariant for malformed traces: a short
        // hash-id list must still emit `input_tokens` ids.
        if ids.len() < input_tokens as usize {
            let missing = input_tokens as usize - ids.len();
            let extra = self.fresh_block(tokenizer, missing as u64, prev)?;
            ids.extend_from_slice(&extra.ids);
            if piecewise {
                pieces.push(Arc::clone(&extra.text));
            }
        }
        let truncated = ids.len() > input_tokens as usize;
        if truncated {
            ids.truncate(input_tokens as usize);
        }
        if piecewise && !truncated {
            return Ok(join_pieces(&pieces));
        }
        tokenizer.decode(&ids).map_err(DataError::from)
    }

    /// Return the cached block for `hash_id`, or generate and cache a fresh
    /// one (recording it among `prev`'s sibling blocks to avoid duplicates).
    fn block_for(
        &mut self,
        tokenizer: &dyn Tokenizer,
        hash_id: i64,
        prev: Option<i64>,
        size: u64,
    ) -> Result<BlockEntry, DataError> {
        if let Some(existing) = self.blocks.get(&(hash_id, size)) {
            return Ok(BlockEntry {
                ids: Arc::clone(&existing.ids),
                text: Arc::clone(&existing.text),
            });
        }
        let fresh = self.fresh_block(tokenizer, size, prev)?;
        self.siblings
            .entry(prev)
            .or_default()
            .push(Arc::clone(&fresh.ids));
        self.blocks.insert(
            (hash_id, size),
            BlockEntry {
                ids: Arc::clone(&fresh.ids),
                text: Arc::clone(&fresh.text),
            },
        );
        Ok(fresh)
    }

    /// Generate a token block of exactly `size` tokens that doesn't duplicate
    /// a sibling block already issued after the same `prev` hash id, retrying
    /// with different filler text up to 20 times before giving up.
    fn fresh_block(
        &mut self,
        tokenizer: &dyn Tokenizer,
        size: u64,
        prev: Option<i64>,
    ) -> Result<BlockEntry, DataError> {
        for _attempt in 0..20 {
            self.attempts_used += 1;
            let block = self
                .filler
                .lock()
                .unwrap_or_else(|err| err.into_inner())
                .token_ids(tokenizer, size as usize, "")?;
            if block.len() as u64 != size {
                continue;
            }
            let is_duplicate = self
                .siblings
                .get(&prev)
                .into_iter()
                .flatten()
                .any(|s| s.as_ref() == block.as_slice());
            if is_duplicate {
                continue;
            }
            let text: String = tokenizer.decode(&block).map_err(DataError::from)?;
            return Ok(BlockEntry {
                ids: Arc::from(block),
                text: Arc::from(text),
            });
        }
        Err(DataError::Message(
            "failed to allocate a distinct hash-id token block".into(),
        ))
    }
}

fn join_pieces(pieces: &[Arc<str>]) -> String {
    let cap = pieces.iter().map(|p| p.len()).sum();
    let mut out = String::with_capacity(cap);
    for piece in pieces {
        out.push_str(piece);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filler::{open_filler, FakerBudget};
    use guidellm_config::FillerKind;
    use guidellm_tokenizer::TokenizerError;

    /// One id per whitespace-separated word, with a stable hash to distinguish
    /// words. This keeps `encode_len` equal to the number of decoded ids.
    struct WordTokenizer;

    impl Tokenizer for WordTokenizer {
        fn model(&self) -> &str {
            "word"
        }

        fn encode_len(&self, text: &str) -> Result<usize, TokenizerError> {
            Ok(text.split_whitespace().count())
        }

        fn encode_ids(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
            Ok(text
                .split_whitespace()
                .map(|word| {
                    let mut hash = 2_166_136_261u32;
                    for byte in word.bytes() {
                        hash = hash.wrapping_mul(16_777_619) ^ byte as u32;
                    }
                    hash
                })
                .collect())
        }

        fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
            Ok(ids
                .iter()
                .map(|id| format!("t{id}"))
                .collect::<Vec<_>>()
                .join(" "))
        }

        fn trim_to_token_count(
            &self,
            text: &str,
            target_tokens: usize,
        ) -> Result<String, TokenizerError> {
            let ids = self.encode_ids(text)?;
            self.decode(&ids[..target_tokens.min(ids.len())])
        }

        fn make_text_with_token_count(
            &self,
            target_tokens: usize,
            unique: &str,
            fill: &str,
        ) -> Result<String, TokenizerError> {
            let mut text = format!("{unique} {fill}");
            while self.encode_len(&text)? < target_tokens {
                text.push(' ');
                text.push_str(fill);
            }
            self.trim_to_token_count(&text, target_tokens)
        }
    }

    fn builder(tail: BlockTail, block_size: u64) -> HashPromptBuilder {
        HashPromptBuilder::new(
            block_size,
            tail,
            1,
            open_filler(FillerKind::Debug, None, 1, FakerBudget::Trace).expect("filler"),
        )
    }

    /// The block cache is keyed by size: a short trailing block must not be
    /// reused for a later full-size occurrence of the same hash id.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn hash_block_cache_is_keyed_by_size() {
        let tokenizer = WordTokenizer;
        let mut builder = builder(BlockTail::Remainder, 4);
        let first = builder.prompt(&tokenizer, &[1, 2], 6).expect("first");
        assert_eq!(tokenizer.encode_len(&first).unwrap(), 6);
        assert!(builder.blocks.contains_key(&(2, 2)));

        let second = builder.prompt(&tokenizer, &[1, 2, 3], 12).expect("second");
        assert_eq!(tokenizer.encode_len(&second).unwrap(), 12);
        assert!(builder.blocks.contains_key(&(2, 4)));
    }

    /// A short hash-id list is padded to the recorded token count.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn short_hash_list_is_padded_to_token_count() {
        let tokenizer = WordTokenizer;
        let mut builder = builder(BlockTail::Remainder, 4);
        let text = builder.prompt(&tokenizer, &[7], 8).expect("prompt");
        assert_eq!(tokenizer.encode_len(&text).unwrap(), 8);
    }

    /// Extra hash ids are truncated before expansion for `DropPartial`.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn drop_partial_truncates_extra_hash_ids() {
        let tokenizer = WordTokenizer;
        let mut builder = builder(BlockTail::DropPartial, 4);
        let text = builder
            .prompt(&tokenizer, &[1, 2, 3, 4, 5], 8)
            .expect("prompt");
        assert_eq!(tokenizer.encode_len(&text).unwrap(), 8);
    }
}
