//! Port of Python `guidellm.utils.arg_string` for `key=value` CLI fragments.

use serde_json::{Map, Value};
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
    /// A `key=value` value fragment could not be parsed (upstream
    /// `ArgStringValueError`). Surfaces as a usage error (exit code 2).
    #[error("{0}")]
    Value(String),
    /// A bracketed array index would expand the array past the safety bound.
    #[error("array index {index} in '{path}' exceeds the supported maximum ({max})")]
    IndexTooLarge {
        path: String,
        index: usize,
        max: usize,
    },
}

/// Largest array length an ArgString path may request.
///
/// The Python parser grows arrays with `None` padding for sparse indices, so a
/// short input like `items[1000000000].weight=1` asks for a billion slots.
/// Legitimate overrides address a handful of elements; this bound only rejects
/// pathological input before allocation instead of exhausting memory.
const MAX_ARG_ARRAY_LEN: usize = 100_000;

/// Reject an array index that would grow the array beyond [`MAX_ARG_ARRAY_LEN`].
fn check_array_index(path: &str, index: usize) -> Result<(), ArgStringParseError> {
    if index >= MAX_ARG_ARRAY_LEN {
        return Err(ArgStringParseError::IndexTooLarge {
            path: path.to_string(),
            index,
            max: MAX_ARG_ARRAY_LEN,
        });
    }
    Ok(())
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
            let parsed_value = match parse_scalar_checked(value_raw.trim(), key, s, pair) {
                Ok(value) => value,
                Err(_) if self.skip_invalid => continue,
                Err(err) => return Err(err),
            };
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
///
/// Existing non-container values are replaced only when `allow_overwrite` is set;
/// otherwise the path would silently destroy data (e.g. `a=1,a.b=2`). Null/fill
/// values are always replaceable because they are padding, not user data.
fn ensure_container(
    root: &mut Map<String, Value>,
    segments: &[(String, Option<usize>)],
    fill: &Value,
    allow_overwrite: bool,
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
                    if !allow_overwrite && !list.is_null() {
                        return Err(ArgStringParseError::Overwrite(name.clone()));
                    }
                    *list = Value::Array(vec![]);
                }
                let arr = list
                    .as_array_mut()
                    .expect("just coerced to Value::Array above");
                check_array_index(name, idx)?;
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
                if !allow_overwrite && !list.is_null() {
                    return Err(ArgStringParseError::Overwrite(name.clone()));
                }
                *list = Value::Array(vec![]);
            }
            let arr = list
                .as_array_mut()
                .expect("just coerced to Value::Array above");
            check_array_index(name, idx)?;
            while arr.len() <= idx {
                arr.push(Value::Object(Map::new()));
            }
            if !arr[idx].is_object() {
                if !allow_overwrite && !arr[idx].is_null() {
                    return Err(ArgStringParseError::Overwrite(format!("{name}[{idx}]")));
                }
                arr[idx] = Value::Object(Map::new());
            }
        } else {
            let entry = map
                .entry(name.clone())
                .or_insert_with(|| Value::Object(Map::new()));
            if !entry.is_object() {
                if !allow_overwrite && !entry.is_null() {
                    return Err(ArgStringParseError::Overwrite(name.clone()));
                }
                *entry = Value::Object(Map::new());
            }
        }
    }
    Ok(())
}

/// Set `value` at the leaf described by `segments`, creating containers along the
/// way via [`ensure_container`]. Rejects overwriting an existing non-fill value
/// unless `allow_overwrite` is set.
///
/// Array indices are clamped to the last element by callers that read them, but
/// writes grow the array with `fill` padding so `a[2]=x` creates slots 0 and 1.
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
    ensure_container(root, segments, fill, allow_overwrite)?;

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
        check_array_index(name, idx)?;
        while arr.len() <= idx {
            arr.push(fill.clone());
        }
        if !allow_overwrite && arr[idx] != *fill && !arr[idx].is_null() {
            return Err(ArgStringParseError::Overwrite(format!("{name}[{idx}]")));
        }
        arr[idx] = value;
    } else {
        if !allow_overwrite
            && parent
                .get(name)
                .is_some_and(|existing| existing != fill && !existing.is_null())
        {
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

/// YAML 1.1 booleans that PyYAML's `safe_load` recognizes but YAML 1.2
/// (`serde_yaml`) leaves as strings.
fn yaml11_bool(raw: &str) -> Option<Value> {
    match raw.to_ascii_lowercase().as_str() {
        "y" | "yes" | "on" => Some(Value::Bool(true)),
        "n" | "no" | "off" => Some(Value::Bool(false)),
        _ => None,
    }
}

/// Parse one YAML scalar with the YAML 1.1 boolean compatibility needed for
/// upstream parity. Quoted strings are untouched because their parsed text no
/// longer equals the raw fragment.
fn parse_yaml_scalar(raw: &str) -> Result<Value, serde_yaml::Error> {
    let parsed = serde_yaml::from_str::<Value>(raw)?;
    if let Value::String(text) = &parsed {
        if text == raw {
            if let Some(value) = yaml11_bool(text) {
                return Ok(value);
            }
        }
    }
    Ok(parsed)
}

/// Coerce a raw ArgString value fragment into a typed JSON scalar using YAML
/// parsing (matching Python `yaml.safe_load`, including YAML 1.1 booleans),
/// falling back to a plain string.
///
/// Lenient variant for already-parsed inputs; [`parse_scalar_checked`] is what
/// the decoder uses so malformed values can produce a usage error.
pub fn parse_scalar(raw: &str) -> Value {
    parse_yaml_scalar(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
}

/// Checked scalar parse: a fragment that YAML cannot parse is an
/// [`ArgStringParseError::Value`], mirroring upstream `ArgStringValueError`.
fn parse_scalar_checked(
    raw: &str,
    key: &str,
    full: &str,
    pair: &str,
) -> Result<Value, ArgStringParseError> {
    parse_yaml_scalar(raw).map_err(|_| {
        ArgStringParseError::Value(format!(
            "key '{key}' was assigned a value that cannot be parsed in '{full}' \
             (read as '{pair}')"
        ))
    })
}

/// Parse a CLI argument value using the same precedence as upstream Python
/// `cli.parse_arguments`: try YAML first, then fall back to the ArgString
/// `key=value` decoder. A YAML-unparseable `key=value` value is a hard parse
/// error; a generic ArgString failure on a YAML plain scalar keeps the scalar.
pub fn parse_arguments(value: &str) -> Result<Value, ArgStringParseError> {
    let trimmed = value.trim();
    match serde_yaml::from_str::<Value>(trimmed) {
        Ok(parsed) => {
            if let Value::String(text) = &parsed {
                if text == trimmed && trimmed.contains('=') {
                    return match ArgStringParser::default().decode(trimmed) {
                        Ok(map) => Ok(Value::Object(map)),
                        // A malformed value is a usage error regardless of YAML.
                        Err(err @ ArgStringParseError::Value(_)) => Err(err),
                        // YAML accepted a plain scalar; keep it (upstream
                        // `yaml_parsed=True` swallows generic ArgString errors).
                        Err(_) => Ok(Value::String(trimmed.to_string())),
                    };
                }
            }
            Ok(parsed)
        }
        // YAML failed: the ArgString decoder's error is fatal, matching
        // upstream's "must be a valid YAML, JSON, or key=value string".
        Err(_) => Ok(Value::Object(ArgStringParser::default().decode(trimmed)?)),
    }
}

/// Decode `s` using a default [`ArgStringParser`].
pub fn loads(s: &str) -> Result<Map<String, Value>, ArgStringParseError> {
    ArgStringParser::default().decode(s)
}

/// Object keys whose children are user-defined maps rather than config field
/// names. Normalizing inside them would corrupt header names, loader kwargs,
/// column mappings, labels, and metadata.
const PRESERVE_MAP_KEYS: &[&str] = &[
    "headers",
    "extras",
    "load_kwargs",
    "column_mappings",
    "labels",
    "metadata",
    "request_args",
];

/// Recursively rewrite config field names from kebab-case to snake_case (e.g.
/// `request-format` -> `request_format`) so CLI input accepts either style.
///
/// Recursion stops at user-defined map fields listed in [`PRESERVE_MAP_KEYS`];
/// their keys are data, not schema.
pub fn normalize_keys(value: &mut Value) {
    normalize_keys_inner(value, false);
}

fn normalize_keys_inner(value: &mut Value, preserve: bool) {
    match value {
        Value::Object(map) => {
            if preserve {
                return;
            }
            let keys: Vec<String> = map.keys().cloned().collect();
            for k in keys {
                let snake = k.replace('-', "_");
                if snake != k {
                    if let Some(v) = map.remove(&k) {
                        map.insert(snake, v);
                    }
                }
            }
            for (key, v) in map.iter_mut() {
                normalize_keys_inner(v, PRESERVE_MAP_KEYS.contains(&key.as_str()));
            }
        }
        Value::Array(arr) => {
            for v in arr {
                normalize_keys_inner(v, preserve);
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

    /// User-defined map keys keep their spelling; config fields do not.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn normalize_keys_preserves_user_maps() {
        let mut v = serde_json::json!({
            "request-format": "/v1/chat/completions",
            "extras": {"headers": {"x-api-key": "secret"}, "custom-key": 1},
            "load_kwargs": {"some-key": true},
            "column_mappings": {"input-length": "tokens"},
            "labels": {"team-name": "perf"},
            "nested": {"request-format": "/v1/responses"}
        });
        normalize_keys(&mut v);
        assert_eq!(v["request_format"], "/v1/chat/completions");
        assert_eq!(v["nested"]["request_format"], "/v1/responses");
        assert_eq!(v["extras"]["headers"]["x-api-key"], "secret");
        assert_eq!(v["extras"]["custom-key"], 1);
        assert_eq!(v["load_kwargs"]["some-key"], true);
        assert_eq!(v["column_mappings"]["input-length"], "tokens");
        assert_eq!(v["labels"]["team-name"], "perf");
    }

    /// YAML 1.1 booleans match PyYAML, while quoted strings stay strings.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn parses_yaml11_booleans() {
        let m = loads("verify=no,stream=on,word=maybe").unwrap();
        assert_eq!(m["verify"], Value::Bool(false));
        assert_eq!(m["stream"], Value::Bool(true));
        assert_eq!(m["word"], Value::String("maybe".into()));
        assert_eq!(parse_scalar("\"yes\""), Value::String("yes".into()));
    }

    /// A nested path may not silently replace an existing scalar.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn nested_path_rejects_scalar_replacement() {
        let err = loads("a=1,a.b=2").unwrap_err();
        assert!(err.to_string().contains("overwrite"));
        let parser = ArgStringParser {
            allow_overwrite: true,
            ..Default::default()
        };
        let m = parser.decode("a=1,a.b=2").unwrap();
        assert_eq!(m["a"]["b"], 2);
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

#[cfg(test)]
mod index_bound_tests {
    use super::*;

    /// Pathological sparse indices are rejected before allocating.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn sparse_index_expansion_is_bounded() {
        let err = loads("items[1000000000].weight=1").unwrap_err();
        assert!(
            matches!(err, ArgStringParseError::IndexTooLarge { .. }),
            "{err}"
        );
    }

    /// Normal sparse indices still pad with the configured fill value.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn small_sparse_index_still_pads() {
        let m = loads("items[3]=x").unwrap();
        assert_eq!(m["items"], serde_json::json!([null, null, null, "x"]));
    }
}
