//! Hugging Face `huggingface_auto` tokenizer via `hf-hub` + `tokenizers`.

mod hub;

use std::path::Path;
use std::sync::Arc;

use hf_hub::api::tokio::ApiBuilder;
use hf_hub::Cache;

pub use hub::{fetch_hub_file, should_log_download_progress, TracingDownloadProgress};
use thiserror::Error;
use tokenizers::Tokenizer as HfModel;
use tracing::info;

/// Encode/decode surface used by synthetic data and benchmarks.
///
/// Production uses [`HfTokenizer`]. Tests can supply any implementor.
pub trait Tokenizer: Send + Sync {
    fn model(&self) -> &str;
    fn encode_len(&self, text: &str) -> Result<usize, TokenizerError>;
    fn encode_ids(&self, text: &str) -> Result<Vec<u32>, TokenizerError>;
    fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError>;
    fn trim_to_token_count(
        &self,
        text: &str,
        target_tokens: usize,
    ) -> Result<String, TokenizerError>;
    fn make_text_with_token_count(
        &self,
        target_tokens: usize,
        unique: &str,
        fill: &str,
    ) -> Result<String, TokenizerError>;

    /// Token ids for hash-id blocks and other fixed-width synthetic spans.
    ///
    /// Default uses [`make_text_with_token_count`] then encodes; [`HfTokenizer`]
    /// overrides with a fast path (one prefix encode + pad token repeat).
    fn make_ids_with_token_count(
        &self,
        target_tokens: usize,
        unique: &str,
        fill: &str,
    ) -> Result<Vec<u32>, TokenizerError> {
        let text = self.make_text_with_token_count(target_tokens, unique, fill)?;
        self.encode_ids(&text)
    }

    /// When true, concatenating `decode` output per contiguous id span matches
    /// `decode` on the concatenated ids (used by hash-id prompt assembly).
    fn decode_joins_across_boundaries(&self) -> bool {
        false
    }
}

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("huggingface hub error: {0}")]
    Hub(String),
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    #[error("model id required for huggingface_auto tokenizer")]
    MissingModel,
}

#[derive(Clone)]
pub struct HfTokenizer {
    inner: Arc<HfModel>,
    model: String,
    /// Whether hash-id prompts can be built by joining per-block decodes.
    piecewise_decode: bool,
}

impl HfTokenizer {
    /// Download `tokenizer.json` for `model` from the Hugging Face Hub (via
    /// `hf-hub`) and load it.
    pub async fn from_pretrained(model: &str) -> Result<Self, TokenizerError> {
        if model.is_empty() {
            return Err(TokenizerError::MissingModel);
        }
        info!(model, "loading huggingface tokenizer");
        let api = ApiBuilder::new()
            .with_progress(false)
            .build()
            .map_err(|e| TokenizerError::Hub(e.to_string()))?;
        let cache = Cache::default();
        let cache_repo = cache.model(model.to_string());
        let api_repo = api.model(model.to_string());
        let progress = TracingDownloadProgress::new(
            "huggingface tokenizer",
            model,
            "tokenizer.json",
            None,
            None,
        );
        let path = fetch_hub_file(&api_repo, &cache_repo, "tokenizer.json", progress)
            .await
            .map_err(|e| TokenizerError::Hub(e.to_string()))?;
        let tokenizer =
            HfModel::from_file(&path).map_err(|e| TokenizerError::Tokenizer(e.to_string()))?;
        let inner = Arc::new(tokenizer);
        let piecewise_decode = detect_piecewise_decode(&inner)?;
        Ok(Self {
            inner,
            model: model.to_string(),
            piecewise_decode,
        })
    }

    /// Load a local `tokenizer.json` without contacting the Hugging Face hub.
    pub fn from_file(path: impl AsRef<Path>, model: &str) -> Result<Self, TokenizerError> {
        let tokenizer = HfModel::from_file(path.as_ref())
            .map_err(|e| TokenizerError::Tokenizer(e.to_string()))?;
        let inner = Arc::new(tokenizer);
        let piecewise_decode = detect_piecewise_decode(&inner)?;
        Ok(Self {
            inner,
            model: model.to_string(),
            piecewise_decode,
        })
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn encode_len(&self, text: &str) -> Result<usize, TokenizerError> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|e| TokenizerError::Tokenizer(e.to_string()))?;
        Ok(encoding.get_ids().len())
    }

    pub fn encode_ids(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        encode_ids_inner(&self.inner, text)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        self.inner
            .decode(ids, true)
            .map_err(|e| TokenizerError::Tokenizer(e.to_string()))
    }

    /// Trim (or leave) `text` so its encoding is exactly `target_tokens` tokens.
    pub fn trim_to_token_count(
        &self,
        text: &str,
        target_tokens: usize,
    ) -> Result<String, TokenizerError> {
        if target_tokens == 0 {
            return Ok(String::new());
        }
        let ids = self.encode_ids(text)?;
        if ids.len() >= target_tokens {
            return self.decode(&ids[..target_tokens]);
        }
        Err(TokenizerError::Tokenizer(format!(
            "text encodes to {} tokens, need at least {target_tokens}",
            ids.len()
        )))
    }

    /// Build text that encodes to exactly `target_tokens` tokens.
    ///
    /// `unique` is prepended (matching Python `_create_prompt`), and `fill` is
    /// appended until the encoded length is sufficient, then truncated.
    /// Callers must supply different `fill` (or grow it) across turns — a shared
    /// constant pad makes multiturn prompts look identical after truncation.
    ///
    /// The appended block doubles each iteration so the string is rebuilt
    /// O(log target) times instead of O(target) times. The character guard
    /// (`target * 64 + 2048`) stops the loop when the tokenizer refuses to grow
    /// proportionally (e.g. whitespace-only fill), avoiding an unbounded loop.
    pub fn make_text_with_token_count(
        &self,
        target_tokens: usize,
        unique: &str,
        fill: &str,
    ) -> Result<String, TokenizerError> {
        if target_tokens == 0 {
            return Ok(String::new());
        }
        let text = grow_text_to_target(target_tokens, unique, fill, |text| self.encode_len(text))?;
        self.trim_to_token_count(&text, target_tokens)
    }

    /// Build exactly `target_tokens` ids with one prefix encode and pad repeats.
    ///
    /// This is much cheaper than building text and re-encoding it: the unique
    /// prefix is encoded once, then padded with the fill's first token id. If the
    /// prefix already exceeds the target it is truncated.
    pub fn make_ids_with_token_count(
        &self,
        target_tokens: usize,
        unique: &str,
        fill: &str,
    ) -> Result<Vec<u32>, TokenizerError> {
        make_ids_with_token_count_inner(&self.inner, target_tokens, unique, fill)
    }
}

impl Tokenizer for HfTokenizer {
    fn model(&self) -> &str {
        HfTokenizer::model(self)
    }

    fn encode_len(&self, text: &str) -> Result<usize, TokenizerError> {
        HfTokenizer::encode_len(self, text)
    }

    fn encode_ids(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        HfTokenizer::encode_ids(self, text)
    }

    fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        HfTokenizer::decode(self, ids)
    }

    fn trim_to_token_count(
        &self,
        text: &str,
        target_tokens: usize,
    ) -> Result<String, TokenizerError> {
        HfTokenizer::trim_to_token_count(self, text, target_tokens)
    }

    fn make_text_with_token_count(
        &self,
        target_tokens: usize,
        unique: &str,
        fill: &str,
    ) -> Result<String, TokenizerError> {
        HfTokenizer::make_text_with_token_count(self, target_tokens, unique, fill)
    }

    fn make_ids_with_token_count(
        &self,
        target_tokens: usize,
        unique: &str,
        fill: &str,
    ) -> Result<Vec<u32>, TokenizerError> {
        HfTokenizer::make_ids_with_token_count(self, target_tokens, unique, fill)
    }

    fn decode_joins_across_boundaries(&self) -> bool {
        self.piecewise_decode
    }
}

/// Grow `unique` + `fill` by appending a block that doubles each iteration
/// until `encode_len` reports the target, or the character guard trips.
///
/// Split out from [`HfTokenizer::make_text_with_token_count`] so the growth
/// shape can be regression-tested with a counting `encode_len` closure.
fn grow_text_to_target(
    target_tokens: usize,
    unique: &str,
    fill: &str,
    mut encode_len: impl FnMut(&str) -> Result<usize, TokenizerError>,
) -> Result<String, TokenizerError> {
    let guard = target_tokens.saturating_mul(64).saturating_add(2048);
    let mut text = format!("{unique}{fill}");
    // `block` is the chunk appended next; it doubles every iteration so the
    // total text grows geometrically (fill, 2 fills, 4 fills, ...).
    let mut block = fill.to_string();
    while encode_len(&text)? < target_tokens {
        if text.len() > guard {
            break;
        }
        text.push(' ');
        text.push_str(&block);
        block = format!("{block} {block}");
    }
    Ok(text)
}

/// Probe whether concatenating per-span decodes matches one-shot decode for
/// synthetic hash-id blocks (`make_ids_with_token_count` pad pattern).
///
/// Some tokenizers add boundary markers or merge tokens across spans. When the
/// joined decodes differ, hash prompts must be assembled as ids and decoded in
/// one call instead of concatenating per-block text.
fn detect_piecewise_decode(inner: &HfModel) -> Result<bool, TokenizerError> {
    let a = make_ids_with_token_count_inner(inner, 4, "probe-piece-a", " tok")?;
    let b = make_ids_with_token_count_inner(inner, 4, "probe-piece-b", " tok")?;
    let mut both = a.clone();
    both.extend(&b);
    let joined = format!("{}{}", decode_inner(inner, &a)?, decode_inner(inner, &b)?);
    Ok(decode_inner(inner, &both)? == joined)
}

fn decode_inner(inner: &HfModel, ids: &[u32]) -> Result<String, TokenizerError> {
    inner
        .decode(ids, true)
        .map_err(|e| TokenizerError::Tokenizer(e.to_string()))
}

fn encode_ids_inner(inner: &HfModel, text: &str) -> Result<Vec<u32>, TokenizerError> {
    let encoding = inner
        .encode(text, false)
        .map_err(|e| TokenizerError::Tokenizer(e.to_string()))?;
    Ok(encoding.get_ids().to_vec())
}

fn make_ids_with_token_count_inner(
    inner: &HfModel,
    target_tokens: usize,
    unique: &str,
    fill: &str,
) -> Result<Vec<u32>, TokenizerError> {
    if target_tokens == 0 {
        return Ok(Vec::new());
    }
    let mut ids = if unique.is_empty() {
        Vec::new()
    } else {
        encode_ids_inner(inner, unique)?
    };
    // A failed fill encode is a real error, not a reason to pad with id 0.
    let pad_id = encode_ids_inner(inner, fill)?
        .first()
        .copied()
        .or_else(|| ids.last().copied())
        .unwrap_or(0);
    if ids.len() > target_tokens {
        ids.truncate(target_tokens);
        return Ok(ids);
    }
    ids.resize(target_tokens, pad_id);
    Ok(ids)
}

#[cfg(test)]
mod growth_tests {
    use super::*;

    /// Re-encode count grows logarithmically, not linearly, with the target.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn growth_reencodes_logarithmically() {
        fn grow(target_tokens: usize) -> (usize, usize) {
            let mut calls = 0usize;
            // One character is one token, so the target is a text length.
            let text = grow_text_to_target(target_tokens, "", "a", |text| {
                calls += 1;
                Ok(text.len())
            })
            .expect("growth never fails with an infallible length probe");
            (calls, text.len())
        }

        let (calls_quarter, len_quarter) = grow(250_000);
        let (calls_full, len_full) = grow(1_000_000);

        assert!(
            len_quarter >= 250_000,
            "the grown text must reach the target, got {len_quarter}"
        );
        assert!(
            len_full >= 1_000_000,
            "the grown text must reach the target, got {len_full}"
        );
        // Doubling lands near log2(target) re-encodes; a one-fill-per-iteration
        // regression would need ~1M calls.
        assert!(
            calls_full <= 32,
            "1M-token growth used {calls_full} re-encodes; expected logarithmic growth"
        );
        assert!(
            calls_full <= calls_quarter + 3,
            "4x target added {} re-encodes ({calls_quarter} -> {calls_full})",
            calls_full.saturating_sub(calls_quarter)
        );
    }
}
