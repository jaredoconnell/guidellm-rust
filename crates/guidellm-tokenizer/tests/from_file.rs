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

/// Piecewise hash-id decode is enabled only when the probe matches at load time.
///
/// ## WRITTEN BY AI ##
#[test]
fn piecewise_decode_probe_matches_runtime_flag() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tokenizer.json");
    let tok = HfTokenizer::from_file(path, "fixture").unwrap();
    let a = Tokenizer::make_ids_with_token_count(&tok, 4, "probe-piece-a", " tok").unwrap();
    let b = Tokenizer::make_ids_with_token_count(&tok, 4, "probe-piece-b", " tok").unwrap();
    let mut both = a.clone();
    both.extend(&b);
    let joined = format!(
        "{}{}",
        Tokenizer::decode(&tok, &a).unwrap(),
        Tokenizer::decode(&tok, &b).unwrap()
    );
    let piecewise_ok = Tokenizer::decode(&tok, &both).unwrap() == joined;
    assert_eq!(
        Tokenizer::decode_joins_across_boundaries(&tok),
        piecewise_ok
    );
}

/// A large target grows through doubling blocks and lands exactly on count.
///
/// ## WRITTEN BY AI ##
#[test]
fn large_target_grows_geometrically_and_lands_exactly() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tokenizer.json");
    let tok = HfTokenizer::from_file(path, "fixture").unwrap();
    let target = 100_000;
    let text = Tokenizer::make_text_with_token_count(&tok, target, "", "token").expect("grow text");
    assert_eq!(
        Tokenizer::encode_len(&tok, &text).unwrap(),
        target,
        "make_text_with_token_count must return exactly the requested token count"
    );
}
