//! Pluggable prompt text for synthetic datasets and trace replay.
//!
//! Callers hold a [`Filler`] and never branch on [`guidellm_config::FillerKind`].

mod buffer;
mod corpus;
mod debug;
mod faker;
mod pyrandom;
mod zipf;

use std::path::Path;

use guidellm_config::FillerKind;
use guidellm_tokenizer::Tokenizer;

use corpus::CorpusFiller;
use debug::DebugFiller;
use faker::FakerFiller;
use zipf::ZipfFiller;

pub use faker::FakerBudget;

use crate::DataError;

/// Exact-length token ids for one prompt or hash-id block.
pub trait Filler: Send {
    fn token_ids(
        &mut self,
        tokenizer: &dyn Tokenizer,
        count: usize,
        unique: &str,
    ) -> Result<Vec<u32>, DataError>;

    fn text(
        &mut self,
        tokenizer: &dyn Tokenizer,
        count: usize,
        unique: &str,
    ) -> Result<String, DataError> {
        let ids = self.token_ids(tokenizer, count, unique)?;
        tokenizer.decode(&ids).map_err(Into::into)
    }

    /// Start a new reproducible sequence. Trace copies pass the copy salt.
    fn reseed(&mut self, seed: u64);
}

/// Build the filler selected on `--data`.
pub fn open_filler(
    kind: FillerKind,
    path: Option<&str>,
    seed: u64,
    budget: FakerBudget,
) -> Result<Box<dyn Filler>, DataError> {
    match kind {
        FillerKind::Zipf => Ok(Box::new(ZipfFiller::new(seed))),
        FillerKind::Debug => Ok(Box::new(DebugFiller::new(seed))),
        FillerKind::Faker => Ok(Box::new(FakerFiller::new(seed, budget))),
        FillerKind::Corpus => {
            let path = path
                .ok_or_else(|| DataError::Message("filler=corpus requires filler_path".into()))?;
            Ok(Box::new(CorpusFiller::open(Path::new(path), seed)?))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use guidellm_tokenizer::{Tokenizer, TokenizerError};

    struct WordTokenizer;

    impl Tokenizer for WordTokenizer {
        fn model(&self) -> &str {
            "word"
        }
        fn encode_len(&self, text: &str) -> Result<usize, TokenizerError> {
            Ok(self.encode_ids(text)?.len())
        }
        fn encode_ids(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
            Ok(text
                .split_whitespace()
                .map(|word| {
                    word.bytes().fold(0u32, |acc, b| {
                        acc.wrapping_mul(31).wrapping_add(u32::from(b))
                    })
                })
                .collect())
        }
        fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
            Ok(ids
                .iter()
                .map(|id| id.to_string())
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
            if target_tokens == 0 {
                return Ok(String::new());
            }
            let mut words = vec![unique.to_string()];
            while words.len() < target_tokens {
                words.push(format!("{fill}-{}", words.len()));
            }
            Ok(words[..target_tokens].join(" "))
        }
    }

    fn distinct(ids: &[u32]) -> usize {
        let mut copy = ids.to_vec();
        copy.sort_unstable();
        copy.dedup();
        copy.len()
    }

    /// Zipf, faker, and corpus return the requested id count.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn fillers_return_exact_mixed_ids() {
        let tok = WordTokenizer;
        let mut zipf = open_filler(FillerKind::Zipf, None, 4, FakerBudget::Trace).unwrap();
        let zipf_ids = zipf.token_ids(&tok, 24, "").unwrap();
        assert_eq!(zipf_ids.len(), 24);
        assert!(distinct(&zipf_ids) > 1);

        let mut faker = open_filler(FillerKind::Faker, None, 4, FakerBudget::Trace).unwrap();
        let faker_ids = faker.token_ids(&tok, 12, "").unwrap();
        assert_eq!(faker_ids.len(), 12);
        assert!(distinct(&faker_ids) > 1);

        let path = std::env::temp_dir().join("guidellm-filler-corpus.txt");
        std::fs::write(
            &path,
            "alpha beta gamma delta epsilon zeta eta theta iota kappa\n",
        )
        .unwrap();
        let mut corpus = open_filler(
            FillerKind::Corpus,
            Some(path.to_str().unwrap()),
            2,
            FakerBudget::Trace,
        )
        .unwrap();
        let corpus_ids = corpus.token_ids(&tok, 16, "pre ").unwrap();
        assert_eq!(corpus_ids.len(), 16);
        assert!(distinct(&corpus_ids) > 1);
    }

    /// Debug prompts are a prefix id followed by one repeated pad id.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn debug_is_prefix_plus_pad() {
        let tok = WordTokenizer;
        let mut debug = open_filler(FillerKind::Debug, None, 9, FakerBudget::Trace).unwrap();
        let ids = debug.token_ids(&tok, 6, "hello").unwrap();
        assert_eq!(ids.len(), 6);
        assert_eq!(ids[1], ids[2]);
        assert!(ids[1..].iter().all(|id| *id == ids[1]));
        assert_ne!(ids[0], ids[1]);
    }

    /// The same seed repeats; reseeding changes the sequence.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn zipf_and_corpus_honor_seed() {
        let tok = WordTokenizer;
        let mut a = open_filler(FillerKind::Zipf, None, 11, FakerBudget::Trace).unwrap();
        let mut b = open_filler(FillerKind::Zipf, None, 11, FakerBudget::Trace).unwrap();
        let first = a.token_ids(&tok, 20, "").unwrap();
        assert_eq!(first, b.token_ids(&tok, 20, "").unwrap());
        b.reseed(12);
        assert_ne!(first, b.token_ids(&tok, 20, "").unwrap());

        let path = std::env::temp_dir().join("guidellm-filler-corpus-seed.txt");
        std::fs::write(&path, "one two three four five six seven eight\n").unwrap();
        let path = path.to_str().unwrap();
        let mut c = open_filler(FillerKind::Corpus, Some(path), 3, FakerBudget::Trace).unwrap();
        let mut d = open_filler(FillerKind::Corpus, Some(path), 3, FakerBudget::Trace).unwrap();
        let corpus = c.token_ids(&tok, 10, "").unwrap();
        assert_eq!(corpus, d.token_ids(&tok, 10, "").unwrap());
        d.reseed(4);
        assert_ne!(corpus, d.token_ids(&tok, 10, "").unwrap());
    }

    /// Consecutive seeds start far apart, so prompts do not slide across one passage.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn corpus_consecutive_seeds_do_not_overlap() {
        let tok = WordTokenizer;
        let path = std::env::temp_dir().join("guidellm-filler-corpus-spread.txt");
        let words: Vec<String> = (0..10_000).map(|i| format!("w{i}")).collect();
        std::fs::write(&path, words.join(" ")).unwrap();
        let path = path.to_str().unwrap();
        let mut a = open_filler(FillerKind::Corpus, Some(path), 0, FakerBudget::Synthetic).unwrap();
        let mut b = open_filler(FillerKind::Corpus, Some(path), 1, FakerBudget::Synthetic).unwrap();
        let left = a.token_ids(&tok, 100, "").unwrap();
        let right = b.token_ids(&tok, 100, "").unwrap();
        assert_ne!(left, right);
        assert!(left.iter().all(|id| !right.contains(id)));
    }
}
