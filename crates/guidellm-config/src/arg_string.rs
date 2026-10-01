//! Port of Python `guidellm.utils.arg_string` for `key=value` CLI fragments.

use serde_json::{Map, Number, Value};
use thiserror::Error;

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

#[derive(Debug, Clone)]
pub struct ArgStringParser {
    pub skip_invalid: bool,
    pub allow_overwrite: bool,
    pub fill_value: Value,
    pub key_delimiter: char,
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

pub fn loads(s: &str) -> Result<Map<String, Value>, ArgStringParseError> {
    ArgStringParser::default().decode(s)
}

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
