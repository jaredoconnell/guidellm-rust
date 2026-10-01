//! Hash-id token blocks shared by Mooncake and WEKA.
//!
//! The same hash id reuses one block. A new id must not match a sibling that
//! shares the previous id. Each `copies` pass starts from an empty table.

use std::collections::HashMap;

use guidellm_tokenizer::Tokenizer;

use crate::DataError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockTail {
    /// Last block may be shorter than `block_size` (Mooncake).
    Remainder,
    /// Full blocks only; drop a partial trailing id, then append leftover tokens (WEKA).
    DropPartial,
}

pub struct HashPromptBuilder {
    block_size: u64,
    tail: BlockTail,
    /// previous hash -> blocks already issued to siblings
    siblings: HashMap<Option<i64>, Vec<Vec<u32>>>,
    /// hash id -> token block
    blocks: HashMap<i64, Vec<u32>>,
    salt: u64,
    attempts_used: u64,
}

impl HashPromptBuilder {
    /// `salt` seeds generated filler text so different trace copies produce
    /// distinct (but reproducible) token blocks for the same hash id.
    pub fn new(block_size: u64, tail: BlockTail, salt: u64) -> Self {
        Self {
            block_size: block_size.max(1),
            tail,
            siblings: HashMap::new(),
            blocks: HashMap::new(),
            salt,
            attempts_used: 0,
        }
    }

    /// Clear per-copy block/sibling state and reseed, for a fresh trace copy
    /// pass (hash-id block reuse must not leak across copies).
    pub fn reset(&mut self, salt: u64) {
        self.siblings.clear();
        self.blocks.clear();
        self.salt = salt;
        self.attempts_used = 0;
    }

    /// Build prompt text for `input_tokens` covering `hash_ids` in order.
    pub fn prompt(
        &mut self,
        tokenizer: &dyn Tokenizer,
        hash_ids: &[i64],
        input_tokens: u64,
    ) -> Result<String, DataError> {
        if hash_ids.is_empty() || input_tokens == 0 {
            return tokenizer
                .make_text_with_token_count(input_tokens as usize, "", &format!("s{}", self.salt))
                .map_err(Into::into);
        }
        let mut ids = Vec::new();
        let mut prev: Option<i64> = None;
        let full = input_tokens / self.block_size;
        let rem = input_tokens % self.block_size;
        let mut used = hash_ids.to_vec();
        if self.tail == BlockTail::DropPartial {
            let expected = full + u64::from(rem > 0);
            if used.len() as u64 == expected && rem > 0 {
                used.pop();
            }
        }
        for (index, hash_id) in used.iter().copied().enumerate() {
            let is_last = index + 1 == used.len();
            let size = if self.tail == BlockTail::Remainder && is_last && rem > 0 {
                rem
            } else {
                self.block_size
            };
            let block = self.block_for(tokenizer, hash_id, prev, size)?;
            ids.extend(block);
            prev = Some(hash_id);
        }
        if self.tail == BlockTail::DropPartial && rem > 0 {
            let extra = self.fresh_block(tokenizer, rem, prev)?;
            ids.extend(extra);
        }
        if ids.len() > input_tokens as usize {
            ids.truncate(input_tokens as usize);
        }
        tokenizer.decode(&ids).map_err(Into::into)
    }

    /// Return the cached block for `hash_id`, or generate and cache a fresh
    /// one (recording it among `prev`'s sibling blocks to avoid duplicates).
    fn block_for(
        &mut self,
        tokenizer: &dyn Tokenizer,
        hash_id: i64,
        prev: Option<i64>,
        size: u64,
    ) -> Result<Vec<u32>, DataError> {
        if let Some(existing) = self.blocks.get(&hash_id) {
            return Ok(existing.clone());
        }
        let block = self.fresh_block(tokenizer, size, prev)?;
        self.siblings.entry(prev).or_default().push(block.clone());
        self.blocks.insert(hash_id, block.clone());
        Ok(block)
    }

    /// Generate a token block of exactly `size` tokens that doesn't duplicate
    /// a sibling block already issued after the same `prev` hash id, retrying
    /// with different filler text up to 20 times before giving up.
    fn fresh_block(
        &mut self,
        tokenizer: &dyn Tokenizer,
        size: u64,
        prev: Option<i64>,
    ) -> Result<Vec<u32>, DataError> {
        for attempt in 0..20 {
            self.attempts_used += 1;
            let unique = format!(
                "h{}-{}-{}-{}",
                self.salt,
                self.attempts_used,
                attempt,
                prev.unwrap_or(-1)
            );
            let text = tokenizer.make_text_with_token_count(size as usize, &unique, " tok")?;
            let ids = tokenizer.encode_ids(&text)?;
            let block = if ids.len() >= size as usize {
                ids[..size as usize].to_vec()
            } else {
                ids
            };
            if block.len() as u64 != size {
                continue;
            }
            // Borrow the sibling list fresh each attempt instead of cloning it
            // once up front, regardless of how many attempts are needed.
            let is_duplicate = self
                .siblings
                .get(&prev)
                .into_iter()
                .flatten()
                .any(|s| s == &block);
            if is_duplicate {
                continue;
            }
            return Ok(block);
        }
        Err(DataError::Message(
            "failed to allocate a distinct hash-id token block".into(),
        ))
    }
}
