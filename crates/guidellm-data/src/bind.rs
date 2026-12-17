//! Turn columnar rows into single-turn conversation graphs.
//!
//! This is a role-to-column map. It is not applied to synthetic, trace, or tar data.

use std::sync::Arc;

use base64::{engine::general_purpose::STANDARD, Engine as _};
use bytes::Bytes;
use guidellm_config::DataColumnMapperArgs;
use guidellm_schemas::{
    AudioInput, ConversationGraph, ConversationTurnData, GenerationRequest, UsageMetrics,
};
use serde_json::{json, Map, Value};
use tracing::warn;
use uuid::Uuid;

use crate::DataError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FieldBinding {
    pub prompt: Option<String>,
    pub prefix: Option<String>,
    pub messages: Option<String>,
    pub input_tokens: Option<String>,
    pub output_tokens: Option<String>,
    pub tools: Option<String>,
    pub audio: Option<String>,
    pub ref_text: Option<String>,
}

const PROMPT_COLUMNS: &[&str] = &["prompt", "instruction", "question", "input", "text"];
const PREFIX_COLUMNS: &[&str] = &["system_prompt", "system", "prefix"];
const MESSAGE_COLUMNS: &[&str] = &["messages", "chat_messages"];
const INPUT_TOKEN_COLUMNS: &[&str] = &["prompt_tokens_count", "input_tokens_count"];
const OUTPUT_TOKEN_COLUMNS: &[&str] = &["output_tokens_count", "completion_tokens_count"];
const TOOL_COLUMNS: &[&str] = &["tools", "functions", "tool_definitions"];
const AUDIO_COLUMNS: &[&str] = &["audio", "sound", "voice", "speech", "wav", "mp3"];
const REF_TEXT_COLUMNS: &[&str] = &["ref_text", "reference_text"];

impl FieldBinding {
    /// Resolve which column fills each request role, preferring an explicit
    /// mapping (`--data-column-mapper`) over the built-in default column names.
    /// Fails if a required role (prompt or messages) can't be resolved.
    pub(crate) fn resolve(
        columns: &[String],
        mapper: Option<&DataColumnMapperArgs>,
        force_text_prompt: bool,
    ) -> Result<Self, DataError> {
        let explicit = explicit_roles(mapper);
        let mut binding = Self {
            prompt: pick(columns, &explicit.prompt, PROMPT_COLUMNS)?,
            prefix: pick(columns, &explicit.prefix, PREFIX_COLUMNS)?,
            messages: pick(columns, &explicit.messages, MESSAGE_COLUMNS)?,
            input_tokens: pick(columns, &explicit.input_tokens, INPUT_TOKEN_COLUMNS)?,
            output_tokens: pick(columns, &explicit.output_tokens, OUTPUT_TOKEN_COLUMNS)?,
            tools: pick(columns, &explicit.tools, TOOL_COLUMNS)?,
            audio: pick(columns, &explicit.audio, AUDIO_COLUMNS)?,
            ref_text: pick(columns, &explicit.ref_text, REF_TEXT_COLUMNS)?,
        };
        if force_text_prompt && explicit.prompt.is_empty() {
            binding.prompt = Some("text".into());
        }
        if binding.prompt.is_none() && binding.messages.is_none() && binding.audio.is_none() {
            return Err(DataError::Message(format!(
                "no prompt, messages, or audio column in [{}]",
                columns.join(", ")
            )));
        }
        Ok(binding)
    }
}

struct ExplicitRoles {
    prompt: Vec<String>,
    prefix: Vec<String>,
    messages: Vec<String>,
    input_tokens: Vec<String>,
    output_tokens: Vec<String>,
    tools: Vec<String>,
    audio: Vec<String>,
    ref_text: Vec<String>,
}

/// Extract user-configured column names per role from a `generative_column_mapper`.
fn explicit_roles(mapper: Option<&DataColumnMapperArgs>) -> ExplicitRoles {
    let Some(DataColumnMapperArgs::Generative {
        column_mappings: Some(mappings),
    }) = mapper
    else {
        return ExplicitRoles {
            prompt: Vec::new(),
            prefix: Vec::new(),
            messages: Vec::new(),
            input_tokens: Vec::new(),
            output_tokens: Vec::new(),
            tools: Vec::new(),
            audio: Vec::new(),
            ref_text: Vec::new(),
        };
    };
    ExplicitRoles {
        prompt: mapping_names(mappings, "text_column"),
        prefix: mapping_names(mappings, "prefix_column"),
        messages: mapping_names(mappings, "raw_messages_column"),
        input_tokens: mapping_names(mappings, "prompt_tokens_count_column"),
        output_tokens: mapping_names(mappings, "output_tokens_count_column"),
        tools: mapping_names(mappings, "tools_column"),
        audio: mapping_names(mappings, "audio_column"),
        ref_text: mapping_names(mappings, "ref_text_column"),
    }
}

/// Normalize a mapping value (single column name or list of names) to a list.
fn mapping_names(mappings: &Map<String, Value>, role: &str) -> Vec<String> {
    let Some(value) = mappings.get(role) else {
        return Vec::new();
    };
    if let Some(name) = value.as_str() {
        return vec![name.to_string()];
    }
    value
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// Choose a column for one role: an explicit name must exist in `columns` (or
/// error), otherwise fall back to the first matching default column name.
fn pick(
    columns: &[String],
    explicit: &[String],
    defaults: &[&str],
) -> Result<Option<String>, DataError> {
    if !explicit.is_empty() {
        if let Some(name) = explicit
            .iter()
            .find(|name| columns.iter().any(|column| column == *name))
        {
            return Ok(Some(name.clone()));
        }
        return Err(DataError::Message(format!(
            "column '{}' was not found in [{}]",
            explicit.join(", "),
            columns.join(", ")
        )));
    }
    Ok(defaults
        .iter()
        .find_map(|candidate| columns.iter().find(|column| column.as_str() == *candidate))
        .cloned())
}

pub(crate) fn column_names(rows: &[Map<String, Value>]) -> Vec<String> {
    let mut names = Vec::new();
    if let Some(row) = rows.first() {
        names.extend(row.keys().cloned());
    }
    names
}

struct PartialRequest {
    text: Option<String>,
    prefix: Option<String>,
    messages: Option<Vec<Value>>,
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    tools: Option<Vec<Value>>,
    audio: Vec<AudioInput>,
    ref_text: Option<String>,
}

/// Zip rows across one or more columnar tables (same index across tables
/// merges into one request, letting role data span separate files) into
/// single-turn conversation graphs. Rows that fail to parse are skipped
/// with a warning rather than failing the whole load.
pub(crate) fn graphs_from_tables(
    tables: Vec<(Vec<Map<String, Value>>, FieldBinding)>,
) -> Result<Vec<ConversationGraph>, DataError> {
    let mut iter = TableGraphs::new(tables)?;
    let mut graphs = Vec::new();
    while let Some(graph) = iter.next_graph()? {
        graphs.push(graph);
    }
    if graphs.is_empty() {
        return Err(DataError::Message(format!(
            "dataset produced no requests ({} rows skipped)",
            iter.skipped
        )));
    }
    Ok(graphs)
}

/// One conversation graph per aligned columnar row.
pub(crate) struct TableGraphs {
    tables: Vec<(Vec<Map<String, Value>>, FieldBinding)>,
    index: usize,
    count: usize,
    emitted: usize,
    skipped: u64,
}

impl TableGraphs {
    pub(crate) fn new(
        tables: Vec<(Vec<Map<String, Value>>, FieldBinding)>,
    ) -> Result<Self, DataError> {
        if tables.is_empty() {
            return Err(DataError::Message("no columnar datasets".into()));
        }
        if tables.iter().any(|(rows, _)| rows.is_empty()) {
            return Err(DataError::Message(
                "columnar dataset produced no rows".into(),
            ));
        }
        let count = tables.iter().map(|(rows, _)| rows.len()).min().unwrap_or(0);
        Ok(Self {
            tables,
            index: 0,
            count,
            emitted: 0,
            skipped: 0,
        })
    }

    pub(crate) fn next_graph(&mut self) -> Result<Option<ConversationGraph>, DataError> {
        while self.index < self.count {
            let index = self.index;
            self.index += 1;
            let mut parts = Vec::new();
            let mut row_error = None;
            for (rows, binding) in &self.tables {
                match partial_from_row(&rows[index], binding) {
                    Ok(partial) => parts.push(partial),
                    Err(err) => {
                        row_error = Some(err);
                        break;
                    }
                }
            }
            if let Some(err) = row_error {
                self.skipped += 1;
                warn!(row = index, error = %err, "skipping data row");
                continue;
            }
            match merge_partials(parts) {
                Some(request) => {
                    let graph = single_turn_graph(self.emitted, request)?;
                    self.emitted += 1;
                    return Ok(Some(graph));
                }
                None => self.skipped += 1,
            }
        }
        Ok(None)
    }
}

/// Extract one table's contribution to a merged row (text/prefix/messages/
/// tokens/tools), without yet knowing what the other tables provide.
fn partial_from_row(
    row: &Map<String, Value>,
    binding: &FieldBinding,
) -> Result<PartialRequest, DataError> {
    let prompt = binding.prompt.as_deref().and_then(|name| row.get(name));
    let (text, prompt_messages) = match prompt {
        Some(value) if value.is_null() || value.as_str().is_some_and(|text| text.is_empty()) => {
            (None, None)
        }
        Some(value) => match message_list(value) {
            Some(messages) => (None, Some(messages)),
            None => (Some(string_value(value)?), None),
        },
        None => (None, None),
    };
    let messages = match (
        prompt_messages,
        binding.messages.as_deref().and_then(|name| row.get(name)),
    ) {
        (Some(messages), _) => Some(messages),
        (None, Some(value)) if !value.is_null() => Some(message_list(value).ok_or_else(|| {
            DataError::Message("messages column is not a list of message objects".into())
        })?),
        _ => None,
    };
    let prefix = match binding.prefix.as_deref().and_then(|name| row.get(name)) {
        Some(value) if !value.is_null() => Some(string_value(value)?),
        _ => None,
    };
    let audio = match binding.audio.as_deref().and_then(|name| row.get(name)) {
        Some(value) if !value.is_null() => parse_audio_column(value)?,
        _ => Vec::new(),
    };
    let ref_text = match binding.ref_text.as_deref().and_then(|name| row.get(name)) {
        Some(value) if !value.is_null() => Some(string_value(value)?),
        _ => None,
    };
    Ok(PartialRequest {
        text,
        prefix,
        messages,
        input_tokens: optional_u64(row, binding.input_tokens.as_deref())?,
        output_tokens: optional_u64(row, binding.output_tokens.as_deref())?,
        tools: optional_tools(row, binding.tools.as_deref())?,
        audio,
        ref_text,
    })
}

/// Combine per-table [`PartialRequest`]s into one request, first-table-wins
/// per field. Returns `None` if no table supplied text or messages (an empty row).
fn merge_partials(parts: Vec<PartialRequest>) -> Option<GenerationRequest> {
    let mut text = None;
    let mut prefix = None;
    let mut messages = None;
    let mut input_tokens = None;
    let mut output_tokens = None;
    let mut tools = None;
    let mut audio = Vec::new();
    let mut ref_text = None;
    for part in parts {
        if text.is_none() {
            text = part.text;
        }
        if prefix.is_none() {
            prefix = part.prefix;
        }
        if messages.is_none() {
            messages = part.messages;
        }
        if input_tokens.is_none() {
            input_tokens = part.input_tokens;
        }
        if output_tokens.is_none() {
            output_tokens = part.output_tokens;
        }
        if tools.is_none() {
            tools = part.tools;
        }
        audio.extend(part.audio);
        if ref_text.is_none() {
            ref_text = part.ref_text;
        }
    }
    let text_empty = text.as_deref().is_none_or(str::is_empty);
    if text_empty && messages.is_none() && audio.is_empty() {
        return None;
    }
    let mut input = UsageMetrics::default();
    add_text_metrics(&mut input, prefix.as_deref().unwrap_or(""));
    add_text_metrics(&mut input, text.as_deref().unwrap_or(""));
    for item in &audio {
        input.add_audio_metrics(item);
    }
    if let Some(tokens) = input_tokens {
        input.text_tokens = Some(tokens);
        input.total_tokens = Some(tokens);
    }
    // `text` is overwritten right below either way; `new()`'s placeholder is discarded.
    let mut request = GenerationRequest::new(String::new(), 0, output_tokens);
    if text_empty {
        request.text = None;
    } else {
        request.text = text;
    }
    request.prefix = prefix.filter(|value| !value.is_empty());
    request.messages = messages;
    request.input_metrics = input;
    request.tools = tools;
    request.audio = audio;
    request.ref_text = ref_text;
    Some(request)
}

/// Accumulate character/word counts for `text` onto `metrics` (used to combine
/// a prefix and a prompt into one input-size estimate).
fn add_text_metrics(metrics: &mut UsageMetrics, text: &str) {
    if text.is_empty() {
        return;
    }
    metrics.text_characters =
        Some(metrics.text_characters.unwrap_or(0) + text.chars().count() as u64);
    metrics.text_words =
        Some(metrics.text_words.unwrap_or(0) + text.split_whitespace().count() as u64);
}

fn parse_audio_column(value: &Value) -> Result<Vec<AudioInput>, DataError> {
    match value {
        Value::Null => Ok(Vec::new()),
        Value::Array(items) => {
            let mut out = Vec::new();
            for item in items {
                if let Some(input) = parse_audio_item(item)? {
                    out.push(input);
                }
            }
            Ok(out)
        }
        other => Ok(parse_audio_item(other)?.into_iter().collect()),
    }
}

fn parse_audio_item(value: &Value) -> Result<Option<AudioInput>, DataError> {
    match value {
        Value::Null => Ok(None),
        Value::String(text) => parse_audio_string(text),
        Value::Object(map) => parse_audio_object(map),
        _ => Err(DataError::Message(
            "audio column items must be strings or objects".into(),
        )),
    }
}

fn parse_audio_string(text: &str) -> Result<Option<AudioInput>, DataError> {
    if text.is_empty() {
        return Ok(None);
    }
    if let Some((bytes, mime_format)) = decode_data_uri(text) {
        let format = mime_format.unwrap_or_else(|| "wav".into());
        return Ok(Some(build_audio_input(Bytes::from(bytes), format, None)));
    }
    // A local path is accepted; URLs are not fetched by this port.
    let path = std::path::Path::new(text);
    if path.is_file() {
        let bytes = std::fs::read(path).map_err(|err| {
            DataError::Message(format!("failed to read audio file '{text}': {err}"))
        })?;
        let format = audio_format_from_path(path);
        return Ok(Some(build_audio_input(Bytes::from(bytes), format, None)));
    }
    if let Some(payload) = decode_base64(text) {
        return Ok(Some(build_audio_input(
            Bytes::from(payload),
            "wav".into(),
            None,
        )));
    }
    // Slice by chars, not bytes: a 32-byte prefix can split a multi-byte
    // character and panic on untrusted column text.
    let preview: String = text.chars().take(32).collect();
    Err(DataError::Message(format!(
        "audio string is not a data URI, existing file, or base64 payload: {preview}"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Invalid audio strings are previewed by chars, not raw bytes.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn invalid_audio_preview_is_char_safe() {
        // 31 ASCII bytes followed by a two-byte character: a 32-byte slice would
        // split the character.
        let text = format!("{}é", "x".repeat(31));
        let error = parse_audio_string(&text).unwrap_err().to_string();
        assert!(error.contains('é'));
    }

    /// Audio metadata sums into the request input metrics.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn merge_partials_sums_audio_metrics() {
        let audio = |samples, seconds, bytes| AudioInput {
            data: Bytes::from_static(b"abcd"),
            format: "wav".into(),
            audio_samples: Some(samples),
            audio_seconds: Some(seconds),
            audio_bytes: Some(bytes),
            ..Default::default()
        };
        let request = merge_partials(vec![PartialRequest {
            text: None,
            prefix: None,
            messages: None,
            input_tokens: None,
            output_tokens: None,
            tools: None,
            audio: vec![audio(1000, 0.5, 4), audio(600, 0.1, 4)],
            ref_text: None,
        }])
        .expect("request");
        assert_eq!(request.input_metrics.audio_samples, Some(1600));
        assert!((request.input_metrics.audio_seconds.unwrap_or_default() - 0.6).abs() < 1e-12);
        assert_eq!(request.input_metrics.audio_bytes, Some(8));
    }
}

fn parse_audio_object(map: &Map<String, Value>) -> Result<Option<AudioInput>, DataError> {
    if let Some(path) = map
        .get("path")
        .or_else(|| map.get("file"))
        .or_else(|| map.get("url"))
        .and_then(Value::as_str)
    {
        if path.starts_with("http://") || path.starts_with("https://") {
            return Err(DataError::Message(
                "audio URLs are not fetched by this port; use a local path or base64 data".into(),
            ));
        }
        let bytes = std::fs::read(path).map_err(|err| {
            DataError::Message(format!("failed to read audio file '{path}': {err}"))
        })?;
        let format = map
            .get("format")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| audio_format_from_path(std::path::Path::new(path)));
        return Ok(Some(build_audio_input(
            Bytes::from(bytes),
            format,
            Some(map),
        )));
    }

    let raw = map
        .get("bytes")
        .or_else(|| map.get("data"))
        .or_else(|| map.get("audio"));
    let Some(raw) = raw else {
        return Ok(None);
    };
    match raw {
        Value::String(text) => {
            if let Some((bytes, mime_format)) = decode_data_uri(text) {
                let format = map
                    .get("format")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .or(mime_format)
                    .unwrap_or_else(|| "wav".into());
                return Ok(Some(build_audio_input(
                    Bytes::from(bytes),
                    format,
                    Some(map),
                )));
            }
            let Some(bytes) = decode_base64(text) else {
                return Err(DataError::Message(
                    "audio object data is not valid base64".into(),
                ));
            };
            let format = map
                .get("format")
                .and_then(Value::as_str)
                .unwrap_or("wav")
                .to_string();
            Ok(Some(build_audio_input(
                Bytes::from(bytes),
                format,
                Some(map),
            )))
        }
        Value::Array(items) => {
            let mut bytes = Vec::with_capacity(items.len());
            for item in items {
                let Some(byte) = item.as_u64().and_then(|n| u8::try_from(n).ok()) else {
                    return Err(DataError::Message(
                        "audio object byte arrays must contain 0..=255 integers".into(),
                    ));
                };
                bytes.push(byte);
            }
            let format = map
                .get("format")
                .and_then(Value::as_str)
                .unwrap_or("wav")
                .to_string();
            Ok(Some(build_audio_input(
                Bytes::from(bytes),
                format,
                Some(map),
            )))
        }
        Value::Object(_) => parse_audio_object(raw.as_object().unwrap_or(map)),
        _ => Err(DataError::Message(
            "audio object data must be a string, byte array, or nested object".into(),
        )),
    }
}

fn build_audio_input(data: Bytes, format: String, map: Option<&Map<String, Value>>) -> AudioInput {
    let map = map.cloned().unwrap_or_default();
    let file_name = map
        .get("file_name")
        .and_then(Value::as_str)
        .map(str::to_string);
    let mimetype = map
        .get("mimetype")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| format!("audio/{format}"));
    AudioInput {
        audio_bytes: Some(data.len() as u64),
        data,
        format,
        file_name,
        mimetype: Some(mimetype),
        audio_samples: map.get("audio_samples").and_then(Value::as_u64),
        audio_seconds: map.get("audio_seconds").and_then(Value::as_f64),
        transcript: map
            .get("transcript")
            .and_then(Value::as_str)
            .map(str::to_string),
    }
}

fn decode_data_uri(text: &str) -> Option<(Vec<u8>, Option<String>)> {
    let rest = text.strip_prefix("data:")?;
    let (meta, payload) = rest.split_once(";base64,")?;
    let bytes = decode_base64(payload)?;
    let format = meta
        .strip_prefix("audio/")
        .or_else(|| meta.split('/').nth(1))
        .map(str::to_string);
    Some((bytes, format))
}

fn decode_base64(text: &str) -> Option<Vec<u8>> {
    STANDARD.decode(text.trim()).ok()
}

fn audio_format_from_path(path: &std::path::Path) -> String {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.to_ascii_lowercase())
        .filter(|ext| matches!(ext.as_str(), "wav" | "mp3" | "flac" | "ogg" | "aac"))
        .unwrap_or_else(|| "wav".into())
}

fn string_value(value: &Value) -> Result<String, DataError> {
    match value {
        Value::String(text) => Ok(text.clone()),
        Value::Number(number) => Ok(number.to_string()),
        Value::Bool(flag) => Ok(flag.to_string()),
        _ => Err(DataError::Message(
            "prompt column must be a string or a message list".into(),
        )),
    }
}

/// Read an optional non-negative integer column, tolerating numeric strings
/// and whole-number floats (common when a dataset stores counts as JSON floats).
fn optional_u64(row: &Map<String, Value>, column: Option<&str>) -> Result<Option<u64>, DataError> {
    let Some(name) = column else {
        return Ok(None);
    };
    let Some(value) = row.get(name) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    if let Some(number) = value.as_u64() {
        return Ok(Some(number));
    }
    if let Some(number) = value.as_i64() {
        if number < 0 {
            return Err(DataError::Message(format!(
                "column '{name}' token count is negative"
            )));
        }
        return Ok(Some(number as u64));
    }
    if let Some(number) = value.as_f64() {
        if number >= 0.0 && number.fract() == 0.0 {
            return Ok(Some(number as u64));
        }
    }
    if let Some(text) = value.as_str() {
        if text.is_empty() {
            return Ok(None);
        }
        return text.parse::<u64>().map(Some).map_err(|_| {
            DataError::Message(format!("column '{name}' is not an integer token count"))
        });
    }
    Err(DataError::Message(format!(
        "column '{name}' is not an integer token count"
    )))
}

/// Read an optional tools column, which may be a JSON string, a single tool
/// object, or an array of tool objects; normalized to a `Vec<Value>` of tools.
fn optional_tools(
    row: &Map<String, Value>,
    column: Option<&str>,
) -> Result<Option<Vec<Value>>, DataError> {
    let Some(name) = column else {
        return Ok(None);
    };
    let Some(value) = row.get(name) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let parsed = if let Some(text) = value.as_str() {
        if text.is_empty() {
            return Ok(None);
        }
        serde_json::from_str::<Value>(text)
            .map_err(|e| DataError::Message(format!("column '{name}' is not JSON tools: {e}")))?
    } else {
        value.clone()
    };
    match parsed {
        Value::Array(items) => Ok(Some(items)),
        Value::Object(_) => Ok(Some(vec![parsed])),
        _ => Err(DataError::Message(format!(
            "column '{name}' tools value must be a JSON array or object"
        ))),
    }
}

/// Normalize a JSON array into chat messages: accepts both OpenAI
/// `{role, content}` and ShareGPT-style `{from, value}` turn formats.
/// Returns `None` if the value isn't a non-empty list of recognizable turns.
fn message_list(value: &Value) -> Option<Vec<Value>> {
    let items = value.as_array()?;
    if items.is_empty() {
        return None;
    }
    let mut messages = Vec::with_capacity(items.len());
    for item in items {
        let object = item.as_object()?;
        if object.contains_key("role") && object.contains_key("content") {
            messages.push(json!({
                "role": object.get("role").cloned().unwrap_or(Value::Null),
                "content": object.get("content").cloned().unwrap_or(Value::Null),
            }));
        } else if object.contains_key("from") && object.contains_key("value") {
            let role = match object.get("from").and_then(Value::as_str)? {
                "human" | "user" => "user",
                "gpt" | "assistant" => "assistant",
                "system" => "system",
                other => other,
            };
            messages.push(json!({
                "role": role,
                "content": object.get("value").cloned().unwrap_or(Value::Null),
            }));
        } else {
            return None;
        }
    }
    Some(messages)
}

/// Wrap one request as a one-node conversation graph (used by columnar/tar
/// sources, which have no multi-turn structure).
pub(crate) fn single_turn_graph(
    index: usize,
    request: GenerationRequest,
) -> Result<ConversationGraph, DataError> {
    let turn = ConversationTurnData {
        node_id: format!("turn_{index}"),
        agent_id: "default".into(),
        parents: Vec::new(),
        columns: Map::new(),
        settings: None,
    };
    ConversationGraph::from_turns(
        Some(format!("row-{index}-{}", Uuid::new_v4())),
        vec![(turn, request)],
    )
    .map_err(Into::into)
}

/// Finite dataset cursor. `cycle` repeats `graphs` forever.
#[derive(Debug)]
pub struct GraphSequence {
    graphs: Vec<ConversationGraph>,
    shared: Option<Arc<Vec<ConversationGraph>>>,
    index: usize,
    cycle: bool,
}

impl GraphSequence {
    /// Yield each graph exactly once, then stop.
    pub fn once(graphs: Vec<ConversationGraph>) -> Self {
        Self {
            graphs,
            shared: None,
            index: 0,
            cycle: false,
        }
    }

    /// Yield each graph exactly once from a shared cache (no full-vector clone per consumer).
    pub fn once_shared(graphs: Arc<Vec<ConversationGraph>>) -> Self {
        Self {
            graphs: Vec::new(),
            shared: Some(graphs),
            index: 0,
            cycle: false,
        }
    }

    /// Repeat `graphs` forever by wrapping the index (used when `--data-loader
    /// samples` requests more iterations than the dataset has rows).
    pub fn cycling(graphs: Vec<ConversationGraph>) -> Self {
        Self {
            graphs,
            shared: None,
            index: 0,
            cycle: true,
        }
    }

    /// Take back the underlying graphs, discarding cursor state. Lets a caller
    /// cache the loaded data and build a fresh `GraphSequence` per use (e.g. once
    /// per sweep strategy) without re-reading/re-tokenizing the source.
    pub fn into_graphs(self) -> Vec<ConversationGraph> {
        match self.shared {
            Some(arc) => arc.as_ref().clone(),
            None => self.graphs,
        }
    }

    fn len(&self) -> usize {
        match &self.shared {
            Some(arc) => arc.len(),
            None => self.graphs.len(),
        }
    }

    fn graph_at(&self, index: usize) -> ConversationGraph {
        match &self.shared {
            Some(arc) => arc[index].clone(),
            None => self.graphs[index].clone(),
        }
    }

    pub fn next_graph(&mut self) -> Option<ConversationGraph> {
        let len = self.len();
        if len == 0 {
            return None;
        }
        if self.cycle {
            let graph = self.graph_at(self.index % len);
            self.index += 1;
            Some(graph)
        } else if self.index < len {
            let graph = self.graph_at(self.index);
            self.index += 1;
            Some(graph)
        } else {
            None
        }
    }
}

/// Build a [`GraphSequence`] from loaded graphs per `--data-loader samples`:
/// a positive count truncates to that many rows and cycles them; `-1`/absent
/// means one pass over everything.
pub(crate) fn apply_samples(
    mut graphs: Vec<ConversationGraph>,
    samples: i64,
) -> Result<GraphSequence, DataError> {
    if samples > 0 {
        let samples = samples as usize;
        if graphs.len() < samples {
            return Err(DataError::Message(format!(
                "requested {samples} samples, but only {} available",
                graphs.len()
            )));
        }
        graphs.truncate(samples);
        Ok(GraphSequence::cycling(graphs))
    } else {
        Ok(GraphSequence::once(graphs))
    }
}
