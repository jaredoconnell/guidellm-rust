//! Port of Python `guidellm.utils.arg_string` for `key=value` CLI fragments.

use serde_json::{Map, Number, Value};
use thiserror::Error;

/// Errors raised while decoding `key=value` ArgString expressions.
#[derive(Debug, Error)]
pub enum ArgStringParseError {
    #[error("invalid key=value expression: {0}")]
    InvalidPair(String),
    #[error("empty key in key=value expression: {0}")]
    EmptyKey(String),
    #[error("cannot overwrite existing value at '{0}'")]
    Overwrite(String),
    #[error("path error: {0}")]
    Path(String),
}

/// Configurable decoder for the upstream GuideLLM "ArgString" mini-DSL
/// (comma-separated `key=value` pairs, with dotted/bracketed paths such as
/// `items[0].weight=10`) used throughout the CLI for `--backend`, `--data`, etc.
#[derive(Debug, Clone)]
pub struct ArgStringParser {
    /// If true, malformed pairs (missing `=`, empty key) are silently dropped
    /// instead of returning an error.
    pub skip_invalid: bool,
    /// If true, a later `key=value` pair may overwrite a value set by an earlier one.
    pub allow_overwrite: bool,
    /// Placeholder used to pad array indices that are skipped (e.g. setting
    /// `a[2]` without first setting `a[0]`/`a[1]`).
    pub fill_value: Value,
    /// Delimiter between path segments in a key, e.g. `.` in `a.b.c`.
    pub key_delimiter: char,
    /// Delimiter between separate `key=value` pairs, e.g. `,`.
    pub split_delimiter: char,
}

impl Default for ArgStringParser {
    fn default() -> Self {
        Self {
            skip_invalid: false,
            allow_overwrite: false,
            fill_value: Value::Null,
            key_delimiter: '.',
            split_delimiter: ',',
        }
    }
}

impl ArgStringParser {
    /// Decode a full ArgString, e.g. `"kind=openai_http,target=http://host"`,
    /// into a nested JSON object. Scalars are type-coerced (see [`parse_scalar`]).
    pub fn decode(&self, s: &str) -> Result<Map<String, Value>, ArgStringParseError> {
        let mut result = Map::new();
        if s.trim().is_empty() {
            return Ok(result);
        }
        for (idx, pair_raw) in s.split(self.split_delimiter).enumerate() {
            let pair = pair_raw.trim();
            if pair.is_empty() || !pair.contains('=') {
                if self.skip_invalid {
                    continue;
                }
                return Err(ArgStringParseError::InvalidPair(format!("at {idx}: '{s}'")));
            }
            let (key_raw, value_raw) = pair
                .split_once('=')
                .expect("contains('=') was checked above");
            let key = key_raw.trim();
            if key.is_empty() {
                if self.skip_invalid {
                    continue;
                }
                return Err(ArgStringParseError::EmptyKey(s.to_string()));
            }
            let parsed_value = parse_scalar(value_raw.trim());
            let segments = parse_key(key, self.key_delimiter);
            set_path(
                &mut result,
                &segments,
                parsed_value,
                self.allow_overwrite,
                &self.fill_value,
            )?;
        }
        Ok(result)
    }

    /// Set a single dotted/bracketed `path` (e.g. `constraints[0].seconds`) on an
    /// existing object, always allowing overwrite regardless of `self.allow_overwrite`.
    /// Used by `--override` to patch a previously-parsed scenario.
    pub fn set(
        &self,
        obj: &mut Map<String, Value>,
        path: &str,
        value: Value,
    ) -> Result<(), ArgStringParseError> {
        let segments = parse_key(path, self.key_delimiter);
        set_path(obj, &segments, value, true, &self.fill_value)
    }
}

/// Walk `segments` from `root`, creating intermediate objects/arrays as needed so
/// that the final segment's parent container exists. Does not set the leaf value
/// itself (except padding array slots with `fill`); that's left to the caller.
fn ensure_container(
    root: &mut Map<String, Value>,
    segments: &[(String, Option<usize>)],
    fill: &Value,
) -> Result<(), ArgStringParseError> {
    for i in 0..segments.len() {
        let (name, index) = &segments[i];
        let is_last = i + 1 == segments.len();
        let parent = if i == 0 {
            // operate on root directly below
            None
        } else {
            Some(i)
        };

        // Get parent map
        let map: &mut Map<String, Value> = if let Some(end) = parent {
            walk_to(root, &segments[..end])?
        } else {
            root
        };

        if is_last {
            if let Some(idx) = *index {
                let list = map
                    .entry(name.clone())
                    .or_insert_with(|| Value::Array(vec![]));
                if !list.is_array() {
                    *list = Value::Array(vec![]);
                }
                let arr = list
                    .as_array_mut()
                    .expect("just coerced to Value::Array above");
                while arr.len() <= idx {
                    arr.push(fill.clone());
                }
            } else if !map.contains_key(name) {
                // leaf will be set by caller
            }
        } else if let Some(idx) = *index {
            let list = map
                .entry(name.clone())
                .or_insert_with(|| Value::Array(vec![]));
            if !list.is_array() {
                *list = Value::Array(vec![]);
            }
            let arr = list
                .as_array_mut()
                .expect("just coerced to Value::Array above");
            while arr.len() <= idx {
                arr.push(Value::Object(Map::new()));
            }
            if !arr[idx].is_object() {
                arr[idx] = Value::Object(Map::new());
            }
        } else {
            let entry = map
                .entry(name.clone())
                .or_insert_with(|| Value::Object(Map::new()));
            if !entry.is_object() {
                *entry = Value::Object(Map::new());
            }
        }
    }
    Ok(())
}

/// Set `value` at the leaf described by `segments`, creating containers along the
/// way via [`ensure_container`]. Rejects overwriting an existing non-fill value
/// unless `allow_overwrite` is set.
fn set_path(
    root: &mut Map<String, Value>,
    segments: &[(String, Option<usize>)],
    value: Value,
    allow_overwrite: bool,
    fill: &Value,
) -> Result<(), ArgStringParseError> {
    if segments.is_empty() {
        return Err(ArgStringParseError::Path("empty path".into()));
    }
    ensure_container(root, segments, fill)?;

    let (name, index) = segments.last().expect("checked non-empty above");
    let parent = if segments.len() == 1 {
        root
    } else {
        walk_to(root, &segments[..segments.len() - 1])?
    };

    if let Some(idx) = *index {
        let arr = parent
            .get_mut(name)
            .and_then(|v| v.as_array_mut())
            .ok_or_else(|| ArgStringParseError::Path(format!("expected list at {name}")))?;
        while arr.len() <= idx {
            arr.push(fill.clone());
        }
        if !allow_overwrite && arr[idx] != *fill && !arr[idx].is_null() {
            return Err(ArgStringParseError::Overwrite(format!("{name}[{idx}]")));
        }
        arr[idx] = value;
    } else {
        if !allow_overwrite && parent.contains_key(name) {
            return Err(ArgStringParseError::Overwrite(name.clone()));
        }
        parent.insert(name.clone(), value);
    }
    Ok(())
}

/// Follow existing (already-created) `segments` from `root` and return the
/// object found at the end. Unlike [`ensure_container`], this does not create
/// anything and errors if a segment is missing or not of the expected type.
fn walk_to<'a>(
    root: &'a mut Map<String, Value>,
    segments: &[(String, Option<usize>)],
) -> Result<&'a mut Map<String, Value>, ArgStringParseError> {
    let mut current = root;
    for (name, index) in segments {
        current = match index {
            Some(idx) => {
                let arr = current
                    .get_mut(name)
                    .and_then(|v| v.as_array_mut())
                    .ok_or_else(|| ArgStringParseError::Path(format!("missing list {name}")))?;
                arr.get_mut(*idx)
                    .and_then(|v| v.as_object_mut())
                    .ok_or_else(|| {
                        ArgStringParseError::Path(format!("missing object {name}[{idx}]"))
                    })?
            }
            None => current
                .get_mut(name)
                .and_then(|v| v.as_object_mut())
                .ok_or_else(|| ArgStringParseError::Path(format!("missing object {name}")))?,
        };
    }
    Ok(current)
}

/// Split a key like `items[0].weight` on `delim` into path segments, extracting
/// an optional array index (e.g. `("items", Some(0))`, `("weight", None)`).
fn parse_key(key: &str, delim: char) -> Vec<(String, Option<usize>)> {
    key.split(delim)
        .map(|part| {
            let part = part.trim();
            if let Some((name, rest)) = part.split_once('[') {
                if let Some(idx_str) = rest.strip_suffix(']') {
                    if let Ok(idx) = idx_str.parse::<usize>() {
                        return (name.to_string(), Some(idx));
                    }
                }
            }
            (part.to_string(), None)
        })
        .collect()
}

/// Coerce a raw ArgString value fragment into a typed JSON scalar: bool, null,
/// int, float, quoted string, inline JSON object/array, or fallback plain string.
/// Order matters (e.g. ints are tried before floats) to match Python's parsing.
pub fn parse_scalar(raw: &str) -> Value {
    if raw.eq_ignore_ascii_case("true") {
        return Value::Bool(true);
    }
    if raw.eq_ignore_ascii_case("false") {
        return Value::Bool(false);
    }
    if raw.eq_ignore_ascii_case("null") || raw == "~" {
        return Value::Null;
    }
    if let Ok(i) = raw.parse::<i64>() {
        return Value::Number(i.into());
    }
    if let Ok(f) = raw.parse::<f64>() {
        if let Some(n) = Number::from_f64(f) {
            return Value::Number(n);
        }
    }
    if (raw.starts_with('"') && raw.ends_with('"'))
        || (raw.starts_with('\'') && raw.ends_with('\''))
    {
        return Value::String(raw[1..raw.len() - 1].to_string());
    }
    if (raw.starts_with('{') && raw.ends_with('}')) || (raw.starts_with('[') && raw.ends_with(']'))
    {
        if let Ok(v) = serde_json::from_str::<Value>(raw) {
            return v;
        }
    }
    Value::String(raw.to_string())
}

/// Decode `key=value` pairs, or keep the original scalar when decode fails.
fn decode_key_values_or_string(trimmed: &str) -> Value {
    match ArgStringParser::default().decode(trimmed) {
        Ok(map) => Value::Object(map),
        Err(_) => Value::String(trimmed.to_string()),
    }
}

/// Parse a CLI argument value using the same precedence as upstream Python
/// `cli.parse_arguments`: try JSON first, then YAML, then fall back to the
/// ArgString `key=value` decoder, and finally a plain string.
pub fn parse_arguments(value: &str) -> Result<Value, ArgStringParseError> {
    let trimmed = value.trim();
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        if let Value::String(s) = &v {
            if s.as_str() == trimmed && trimmed.contains('=') {
                return Ok(Value::Object(ArgStringParser::default().decode(trimmed)?));
            }
        }
        return Ok(v);
    }
    if let Ok(v) = serde_yaml::from_str::<Value>(trimmed) {
        if let Value::String(s) = &v {
            if s.as_str() == trimmed && trimmed.contains('=') {
                // YAML accepted a plain scalar. A failed ArgString decode keeps
                // that string so registry options can report a kind-usage error
                // (Python `cli.parse_arguments`).
                return Ok(decode_key_values_or_string(trimmed));
            }
        } else {
            return Ok(v);
        }
    }
    if trimmed.contains('=') {
        return Ok(Value::Object(ArgStringParser::default().decode(trimmed)?));
    }
    Ok(Value::String(trimmed.to_string()))
}

/// Decode `s` using a default [`ArgStringParser`].
pub fn loads(s: &str) -> Result<Map<String, Value>, ArgStringParseError> {
    ArgStringParser::default().decode(s)
}

/// Recursively rewrite all object keys from kebab-case to snake_case (e.g.
/// `request-format` -> `request_format`) so CLI input accepts either style.
pub fn normalize_keys(value: &mut Value) {
    match value {
        Value::Object(map) => {
            let keys: Vec<String> = map.keys().cloned().collect();
            for k in keys {
                let snake = k.replace('-', "_");
                if snake != k {
                    if let Some(v) = map.remove(&k) {
                        map.insert(snake, v);
                    }
                }
            }
            for v in map.values_mut() {
                normalize_keys(v);
            }
        }
        Value::Array(arr) => {
            for v in arr {
                normalize_keys(v);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_simple_pairs() {
        let m = loads("kind=openai_http,target=http://localhost:8000").unwrap();
        assert_eq!(m["kind"], "openai_http");
        assert_eq!(m["target"], "http://localhost:8000");
    }

    #[test]
    fn parses_nested_and_list() {
        let m = loads("fruit[0]=apple,fruit[1]=orange,items[0].weight=10").unwrap();
        assert_eq!(m["fruit"][0], "apple");
        assert_eq!(m["items"][0]["weight"], 10);
    }

    #[test]
    fn parses_json_data() {
        let v = parse_arguments(
            r#"{"kind":"synthetic_text","prompt_tokens":256,"branches":[{"at_turn":3}]}"#,
        )
        .unwrap();
        assert_eq!(v["kind"], "synthetic_text");
        assert_eq!(v["prompt_tokens"], 256);
    }

    /// Hyphenated keys become snake_case; invalid pairs can be skipped.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn normalize_keys_and_skip_invalid() {
        let mut v = parse_arguments("request-format=/v1/chat/completions").unwrap();
        normalize_keys(&mut v);
        assert_eq!(v["request_format"], "/v1/chat/completions");
        let parser = ArgStringParser {
            skip_invalid: true,
            ..Default::default()
        };
        let m = parser.decode("kind=openai_http,,target=http://x").unwrap();
        assert_eq!(m["kind"], "openai_http");
        assert_eq!(m["target"], "http://x");
    }

    /// Overwrite is rejected unless the parser allows it.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn overwrite_rejected() {
        let err = loads("a=1,a=2").unwrap_err();
        assert!(err.to_string().contains("overwrite"));
        let parser = ArgStringParser {
            allow_overwrite: true,
            ..Default::default()
        };
        let m = parser.decode("a=1,a=2").unwrap();
        assert_eq!(m["a"], 2);
    }

    #[test]
    fn set_override_path() {
        let mut obj = Map::new();
        obj.insert(
            "constraints".into(),
            serde_json::json!([{"kind":"max_duration","seconds":0}]),
        );
        let p = ArgStringParser::default();
        p.set(&mut obj, "constraints[0].seconds", Value::from(120))
            .unwrap();
        assert_eq!(obj["constraints"][0]["seconds"], 120);
    }
}
