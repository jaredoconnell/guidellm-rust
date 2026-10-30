//! Lorem text matching Python `Faker.text()` for the `en_US` provider.
//!
//! Character budgets match GuideLLM: synthetic `_create_prompt` and trace
//! `generate_token_ids`.

use std::sync::OnceLock;

use guidellm_tokenizer::Tokenizer;

use super::pyrandom::PyRandom;
use super::Filler;
use crate::DataError;

/// Which GuideLLM call site's character formula to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FakerBudget {
    /// `int(count * 5 * 1.5 * attempt)`, then `unique + text`.
    Synthetic,
    /// `max(count * 8 * attempt, 5)` and an empty unique prefix.
    Trace,
}

pub struct FakerFiller {
    rng: PyRandom,
    budget: FakerBudget,
}

impl FakerFiller {
    pub fn new(seed: u64, budget: FakerBudget) -> Self {
        Self {
            rng: PyRandom::seed(seed),
            budget,
        }
    }

    /// `Faker.text(max_nb_chars)` on a seeded generator.
    pub fn lorem(&mut self, max_nb_chars: usize) -> Result<String, DataError> {
        if max_nb_chars < 5 {
            return Err(DataError::Message(
                "text() can only generate text of at least 5 characters".into(),
            ));
        }
        let words = lorem_words();
        loop {
            let text = if max_nb_chars < 25 {
                self.text_words(max_nb_chars, words)?
            } else if max_nb_chars < 100 {
                self.text_sentences(max_nb_chars, words)?
            } else {
                self.text_paragraphs(max_nb_chars, words)?
            };
            if !text.is_empty() {
                return Ok(text);
            }
        }
    }

    fn text_words(&mut self, max_nb_chars: usize, words: &[&str]) -> Result<String, DataError> {
        let mut parts = Vec::new();
        let mut size = 0usize;
        while size < max_nb_chars {
            let word = self.word(words);
            let piece = if size == 0 { word } else { format!(" {word}") };
            size += piece.len();
            parts.push(piece);
        }
        parts.pop();
        if parts.is_empty() {
            return Ok(String::new());
        }
        let first = parts[0].clone();
        let mut chars = first.chars();
        let lead = chars.next().unwrap_or_default().to_uppercase().to_string() + chars.as_str();
        parts[0] = lead;
        let last = parts.len() - 1;
        parts[last].push('.');
        Ok(parts.concat())
    }

    fn text_sentences(&mut self, max_nb_chars: usize, words: &[&str]) -> Result<String, DataError> {
        let mut parts = Vec::new();
        let mut size = 0usize;
        while size < max_nb_chars {
            let sentence = self.sentence(words);
            let piece = if size == 0 {
                sentence
            } else {
                format!(" {sentence}")
            };
            size += piece.len();
            parts.push(piece);
        }
        parts.pop();
        Ok(parts.concat())
    }

    fn text_paragraphs(
        &mut self,
        max_nb_chars: usize,
        words: &[&str],
    ) -> Result<String, DataError> {
        let mut parts = Vec::new();
        let mut size = 0usize;
        while size < max_nb_chars {
            let paragraph = self.paragraph(words);
            let piece = if size == 0 {
                paragraph
            } else {
                format!("\n{paragraph}")
            };
            size += piece.len();
            parts.push(piece);
        }
        parts.pop();
        Ok(parts.concat())
    }

    fn paragraph(&mut self, words: &[&str]) -> String {
        let n = self.randomize_nb(3, 1);
        let sentences: Vec<String> = (0..n).map(|_| self.sentence(words)).collect();
        sentences.join(" ")
    }

    fn sentence(&mut self, words: &[&str]) -> String {
        let n = self.randomize_nb(6, 1);
        if n <= 0 {
            return String::new();
        }
        let mut picked = self.words(n as usize, words);
        if picked.is_empty() {
            return String::new();
        }
        picked[0] = title_word(&picked[0]);
        let mut sentence = picked.join(" ");
        sentence.push('.');
        sentence
    }

    fn word(&mut self, words: &[&str]) -> String {
        let index = self.rng.randbelow(words.len() as u64) as usize;
        words[index].to_string()
    }

    /// `random.choices` for `nb > 1`. A single word uses `random.choice`.
    fn words(&mut self, n: usize, words: &[&str]) -> Vec<String> {
        if n == 1 {
            return vec![self.word(words)];
        }
        (0..n)
            .map(|_| {
                let index = (self.rng.random() * words.len() as f64) as usize;
                words[index.min(words.len() - 1)].to_string()
            })
            .collect()
    }

    /// `randomize_nb_elements(number, min=min)`: `int(number * randint(60, 140) / 100)`.
    fn randomize_nb(&mut self, number: i64, min: i64) -> i64 {
        let mut nb = number * self.rng.randint(60, 140) / 100;
        if nb < min {
            nb = min;
        }
        nb
    }
}

impl Filler for FakerFiller {
    fn token_ids(
        &mut self,
        tokenizer: &dyn Tokenizer,
        count: usize,
        unique: &str,
    ) -> Result<Vec<u32>, DataError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        for attempt in 1..=32 {
            let num_chars = self.budget.chars(count, attempt);
            let body = self.lorem(num_chars)?;
            let text = if unique.is_empty() {
                body
            } else {
                format!("{unique}{body}")
            };
            let ids = tokenizer.encode_ids(&text)?;
            if ids.len() >= count {
                return Ok(ids[..count].to_vec());
            }
        }
        Err(DataError::Message(format!(
            "failed to generate {count}-token faker prompt after 32 attempts"
        )))
    }

    fn reseed(&mut self, seed: u64) {
        self.rng = PyRandom::seed(seed);
    }
}

impl FakerBudget {
    fn chars(self, count: usize, attempt: usize) -> usize {
        match self {
            Self::Synthetic => (count as f64 * 5.0 * 1.5 * attempt as f64) as usize,
            Self::Trace => (count.saturating_mul(8).saturating_mul(attempt)).max(5),
        }
    }
}

fn title_word(word: &str) -> String {
    let mut chars = word.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().to_string() + &chars.as_str().to_lowercase(),
        None => String::new(),
    }
}

fn lorem_words() -> &'static [&'static str] {
    static WORDS: OnceLock<Vec<&'static str>> = OnceLock::new();
    WORDS
        .get_or_init(|| {
            include_str!("lorem_en_us.txt")
                .lines()
                .map(str::trim)
                .filter(|word| !word.is_empty() && !word.starts_with('#'))
                .collect()
        })
        .as_slice()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Faker().seed_instance(42).text(n)` for the three `text()` branches.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn lorem_matches_python_faker_seed_42() {
        let mut faker = FakerFiller::new(42, FakerBudget::Synthetic);
        assert_eq!(faker.lorem(20).unwrap(), "Purpose brother ago.");
        let mut faker = FakerFiller::new(42, FakerBudget::Synthetic);
        assert_eq!(faker.lorem(80).unwrap(), "Agent every development say.");
        let mut faker = FakerFiller::new(42, FakerBudget::Synthetic);
        assert_eq!(
            faker.lorem(200).unwrap(),
            "Score each cause. Quality throughout beautiful instead.\nDespite measure ago current."
        );
    }

    /// One generator advances the same way as repeated `text()` calls.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn lorem_sequence_matches_python() {
        let mut faker = FakerFiller::new(42, FakerBudget::Trace);
        assert_eq!(faker.lorem(20).unwrap(), "Purpose brother ago.");
        assert_eq!(
            faker.lorem(80).unwrap(),
            "Each cause bill scientist nation."
        );
        assert_eq!(
            faker.lorem(200).unwrap(),
            "Operation speak according south recently future choice. Bill here grow gas enough analysis.\nBy two bad fall pick those gun. Relate animal direction eye bag. Term herself law street class."
        );
    }

    /// Synthetic and trace character budgets prepend the way GuideLLM does.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn budgets_match_guidellm_formulas() {
        let mut synthetic = FakerFiller::new(42, FakerBudget::Synthetic);
        let chars = FakerBudget::Synthetic.chars(8, 1);
        assert_eq!(chars, 60);
        let body = synthetic.lorem(chars).unwrap();
        assert_eq!(
            format!("1 1 m0 {body}"),
            "1 1 m0 Agent every development say."
        );

        let mut trace = FakerFiller::new(7, FakerBudget::Trace);
        let chars = FakerBudget::Trace.chars(4, 1);
        assert_eq!(chars, 32);
        assert_eq!(trace.lorem(chars).unwrap(), "Piece on artist one anyone.");
    }
}
