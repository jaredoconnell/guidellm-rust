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
    ids: Vec<u32>,
    text: Arc<str>,
}

pub struct HashPromptBuilder {
    block_size: u64,
    tail: BlockTail,
    /// previous hash -> blocks already issued to siblings
    siblings: HashMap<Option<i64>, Vec<Vec<u32>>>,
    /// hash id -> token block and its decoded text
    blocks: HashMap<i64, BlockEntry>,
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
        if let Some(existing) = self.blocks.get(&hash_id) {
            return Ok(BlockEntry {
                ids: existing.ids.clone(),
                text: Arc::clone(&existing.text),
            });
        }
        let fresh = self.fresh_block(tokenizer, size, prev)?;
        self.siblings
            .entry(prev)
            .or_default()
            .push(fresh.ids.clone());
        self.blocks.insert(
            hash_id,
            BlockEntry {
                ids: fresh.ids.clone(),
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
                .any(|s| s == &block);
            if is_duplicate {
                continue;
            }
            let text: String = tokenizer.decode(&block).map_err(DataError::from)?;
            return Ok(BlockEntry {
                ids: block,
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
