//! ArgString parse-error behavior.
//!
//! ## WRITTEN BY AI ##

use guidellm_config::{parse_arguments, ArgStringParseError, ArgStringParser};
use serde_json::json;

/// A key whose value cannot be parsed is a usage error, not a raw string.
///
/// ## WRITTEN BY AI ##
#[test]
fn malformed_value_is_a_value_error() {
    let error = parse_arguments("tool_call_turns=[0,2]").unwrap_err();
    assert!(matches!(error, ArgStringParseError::Value(_)));
    assert!(error.to_string().contains("cannot be parsed"), "{error}");
}

/// YAML-unparseable input without `=` falls through to a generic ArgString error.
///
/// ## WRITTEN BY AI ##
#[test]
fn yaml_failure_without_equals_is_generic_error() {
    let error = parse_arguments("[0").unwrap_err();
    assert!(matches!(error, ArgStringParseError::InvalidPair(_)));
}

/// A YAML plain scalar with `=` whose ArgString decode fails generically is
/// kept as the original string.
///
/// ## WRITTEN BY AI ##
#[test]
fn plain_scalar_with_equals_stays_a_string() {
    let parsed = parse_arguments("=value").expect("plain scalar");
    assert_eq!(parsed, json!("=value"));
}

/// JSON/YAML objects and ArgString pairs still parse.
///
/// ## WRITTEN BY AI ##
#[test]
fn valid_inputs_still_parse() {
    let json_value =
        parse_arguments(r#"{"kind": "synthetic_text", "prompt_tokens": 8}"#).expect("json object");
    assert_eq!(json_value["kind"], json!("synthetic_text"));
    assert_eq!(json_value["prompt_tokens"], json!(8));

    let pairs = parse_arguments("kind=concurrent,streams=8").expect("argstring");
    assert_eq!(pairs["kind"], json!("concurrent"));
    assert_eq!(pairs["streams"], json!(8));
}

/// `skip_invalid` drops malformed pairs, including value-parse failures.
///
/// ## WRITTEN BY AI ##
#[test]
fn skip_invalid_drops_malformed_values() {
    let parser = ArgStringParser {
        skip_invalid: true,
        ..Default::default()
    };
    let map = parser
        .decode("tool_call_turns=[0,2],turns=4")
        .expect("decode");
    assert_eq!(map["turns"], json!(4));
}
