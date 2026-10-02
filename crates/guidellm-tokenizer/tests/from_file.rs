//! Offline tokenizer.json loading.

use guidellm_tokenizer::{HfTokenizer, Tokenizer};

/// A vendored WordLevel tokenizer loads without the Hugging Face hub.
///
/// ## WRITTEN BY AI ##
#[test]
fn from_file_exact_token_count() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tokenizer.json");
    let tok = HfTokenizer::from_file(path, "fixture").unwrap();
    assert_eq!(Tokenizer::model(&tok), "fixture");
    let text = Tokenizer::make_text_with_token_count(&tok, 4, "hello ", "token").unwrap();
    assert_eq!(Tokenizer::encode_len(&tok, &text).unwrap(), 4);
    let ids = Tokenizer::make_ids_with_token_count(&tok, 8, "uniq", " tok").unwrap();
    assert_eq!(ids.len(), 8);
}
