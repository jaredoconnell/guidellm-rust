//! `openai_http` backend: chat + text completions with cancel-safe usage.

use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use futures::StreamExt;
use guidellm_config::{OpenaiHttpBackendArgs, RequestFormat, BLANK};
use guidellm_schemas::{
    GenerationRequest, GenerationRequestArguments, GenerationResponse, RequestInfo, RequestStatus,
    ToolCall, ToolCallFunction, ToolResultMessage, TurnType, UsageMetrics,
    DEFAULT_SYNTHETIC_TOOL_RESPONSE, TOOL_CALL_MISSING_STOP,
};
use reqwest::header::{HeaderMap, HeaderName, HeaderValue, AUTHORIZATION};
use reqwest::Client;
use serde_json::{json, Map, Value};
use tracing::{debug, info, warn};

use crate::formats::{
    build_embeddings_body, build_pooling_body, build_responses_body, decode_embeddings,
    decode_pooling, decode_responses, responses_sse_line, UsageStyle,
};
use crate::{Backend, BackendError, HistoryMessage, ResolveOutcome};

fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Display text plus each `source()` cause.
///
/// reqwest's `Display` stops at "error sending request for url (...)". The OS
/// error (for example "Too many open files") is only on the source chain.
fn error_chain(err: &dyn std::error::Error) -> String {
    let mut parts = Vec::new();
    let mut current = Some(err);
    while let Some(err) = current {
        let text = err.to_string();
        if parts.last().map(String::as_str) != Some(text.as_str()) {
            parts.push(text);
        }
        current = err.source();
    }
    parts.join(": ")
}

fn http_error(err: &dyn std::error::Error) -> BackendError {
    BackendError::Http(error_chain(err))
}

/// Bytes of an error response body kept in a status error.
const ERROR_BODY_LIMIT: usize = 1000;

/// Upstream's rejection message for a completion with more than one choice.
const MULTIPLE_CHOICES: &str = "Multiple completion choices are not supported";

/// Reject multi-choice or non-zero-index completion responses. Only the first
/// index is inspected, matching upstream's constant-time check.
fn ensure_single_choice(data: &Value) -> Result<(), &'static str> {
    let Some(choices) = data.get("choices").and_then(Value::as_array) else {
        return Ok(());
    };
    if choices.is_empty() {
        return Ok(());
    }
    let first_is_zero = choices[0]
        .get("index")
        .is_none_or(|value| value.as_i64() == Some(0));
    if choices.len() > 1 || !first_is_zero {
        Err(MULTIPLE_CHOICES)
    } else {
        Ok(())
    }
}

/// Decode up to [`ERROR_BODY_LIMIT`] bytes as UTF-8, escaping invalid bytes as
/// `\xNN`. An incomplete trailing sequence is dropped, matching upstream's
/// unflushed incremental decoder.
fn decode_error_body(raw: &[u8]) -> String {
    let raw = &raw[..raw.len().min(ERROR_BODY_LIMIT)];
    let mut out = String::new();
    let mut rest = raw;
    while !rest.is_empty() {
        match std::str::from_utf8(rest) {
            Ok(text) => {
                out.push_str(text);
                break;
            }
            Err(err) => {
                let valid = err.valid_up_to();
                if let Ok(text) = std::str::from_utf8(&rest[..valid]) {
                    out.push_str(text);
                }
                let Some(bad_len) = err.error_len() else {
                    break;
                };
                for byte in &rest[valid..valid + bad_len] {
                    out.push_str(&format!("\\x{byte:02x}"));
                }
                rest = &rest[valid + bad_len..];
            }
        }
    }
    out.trim().to_string()
}

/// Read at most [`ERROR_BODY_LIMIT`] bytes from a non-success response.
async fn read_error_body(resp: &mut reqwest::Response) -> String {
    let mut raw = Vec::with_capacity(ERROR_BODY_LIMIT);
    while raw.len() < ERROR_BODY_LIMIT {
        match resp.chunk().await {
            Ok(Some(chunk)) => raw.extend_from_slice(&chunk),
            Ok(None) | Err(_) => break,
        }
    }
    decode_error_body(&raw)
}

/// Human-readable status error in the same shape as httpx's
/// `HTTPStatusError` display text.
fn status_error(status: reqwest::StatusCode, url: &str) -> String {
    let kind = if status.is_redirection() {
        "Redirect error"
    } else if status.is_client_error() {
        "Client error"
    } else {
        "Server error"
    };
    format!("{kind} '{status}' for url '{url}'")
}

fn status_error_with_body(status: reqwest::StatusCode, url: &str, body: &str) -> String {
    let error = status_error(status, url);
    if body.is_empty() {
        error
    } else {
        format!("{error}\nResponse body: {body}")
    }
}

/// Soft open-file target for a replay burst. One HTTP/1.1 request holds one
/// socket, and macOS defaults the soft limit to 256.
const NOFILE_TARGET: u64 = 65_536;

/// Raise this process's soft `RLIMIT_NOFILE` so a burst can open one socket
/// per in-flight request. A hard limit below the target, or a kernel that
/// rejects the first value, keeps the highest limit that was accepted.
fn raise_nofile_limit() {
    #[cfg(unix)]
    {
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: getrlimit writes one rlimit for this process.
        if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } != 0 {
            warn!(
                error = %std::io::Error::last_os_error(),
                "could not read the open-file limit"
            );
            return;
        }
        let cap = if limit.rlim_max == libc::RLIM_INFINITY {
            NOFILE_TARGET
        } else {
            NOFILE_TARGET.min(limit.rlim_max)
        };
        let floor = limit.rlim_cur;
        let mut candidate = cap.max(floor);
        if candidate == floor {
            return;
        }
        let mut last_err = None;
        while candidate > floor {
            limit.rlim_cur = candidate;
            // SAFETY: setrlimit changes only this process's soft NOFILE limit.
            if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &limit) } == 0 {
                info!(open_files = candidate, "raised the open-file limit");
                return;
            }
            last_err = Some(std::io::Error::last_os_error());
            let next = (candidate / 2).max(floor);
            if next == candidate {
                break;
            }
            candidate = next;
        }
        warn!(
            error = last_err.map(|err| err.to_string()).unwrap_or_default(),
            current = floor,
            "could not raise the open-file limit"
        );
    }
}

/// A generation request after applying `extras` (method/stream/headers/params/
/// body/files/content), ready to send and record in `request_args`.
struct PreparedRequest {
    body: Value,
    stream: bool,
    method: Option<String>,
    headers: Option<Map<String, Value>>,
    params: Option<Map<String, Value>>,
    files: Option<Map<String, Value>>,
    content: Option<Map<String, Value>>,
}

/// Effective streaming flag: `extras.stream` overrides `args.stream`.
pub(crate) fn effective_stream(args: &OpenaiHttpBackendArgs) -> bool {
    args.extras
        .as_ref()
        .and_then(|extras| extras.stream)
        .unwrap_or(args.stream)
}

/// HTTP backend for any OpenAI-compatible server. One instance per benchmark
/// run; `client` is built in `process_startup` and torn down in `process_shutdown`.
#[derive(Clone)]
pub struct OpenaiHttpBackend {
    args: OpenaiHttpBackendArgs,
    client: Option<Client>,
}

impl OpenaiHttpBackend {
    pub fn new(args: OpenaiHttpBackendArgs) -> Self {
        Self {
            args: normalize_args(args),
            client: None,
        }
    }

    /// Full URL for `request_format`, resolved through `api_routes`.
    fn endpoint(&self) -> String {
        self.url_for(self.args.request_format.as_str())
    }

    /// Full URL for a logical route, using `api_routes` when present.
    fn url_for(&self, route: &str) -> String {
        let base = self.args.target.trim_end_matches('/');
        let path = self
            .args
            .api_routes
            .get(route)
            .map(String::as_str)
            .unwrap_or_else(|| route.trim_start_matches('/'));
        format!("{base}/{path}")
    }

    /// Merge bearer auth with user/extras headers. User headers override the
    /// bearer `Authorization` value (upstream `_build_headers`).
    fn build_headers(
        &self,
        existing: Option<&Map<String, Value>>,
    ) -> Result<HeaderMap, BackendError> {
        let mut headers = HeaderMap::new();
        if let Some(key) = &self.args.api_key {
            let value = HeaderValue::from_str(&format!("Bearer {key}"))
                .map_err(|e| BackendError::Other(format!("invalid api key header: {e}")))?;
            headers.insert(AUTHORIZATION, value);
        }
        if let Some(existing) = existing {
            for (name, value) in existing {
                let header_name = HeaderName::from_bytes(name.as_bytes()).map_err(|e| {
                    BackendError::Other(format!("invalid header name '{name}': {e}"))
                })?;
                let text = value_to_text(value);
                let header_value = HeaderValue::from_str(&text).map_err(|e| {
                    BackendError::Other(format!("invalid header value for '{name}': {e}"))
                })?;
                headers.insert(header_name, header_value);
            }
        }
        Ok(headers)
    }

    /// Build the body and collect `extras` request arguments.
    fn prepare_request(
        &self,
        request: &GenerationRequest,
        history: &[HistoryMessage],
    ) -> Result<PreparedRequest, BackendError> {
        let (body, mut stream) = self.build_body(request, history)?;
        let extras = self.args.extras.as_ref();
        if let Some(extra_stream) = extras.and_then(|extras| extras.stream) {
            stream = extra_stream;
        }
        Ok(PreparedRequest {
            body,
            stream,
            method: extras.and_then(|extras| extras.method.clone()),
            headers: extras.and_then(|extras| extras.headers.clone()),
            params: extras.and_then(|extras| extras.params.clone()),
            files: extras.and_then(|extras| extras.files.clone()),
            content: extras.and_then(|extras| extras.content.clone()),
        })
    }

    /// Body plus whether this call should read an SSE stream.
    /// Embeddings ignore `args.stream` and always use one JSON response.
    fn build_body(
        &self,
        request: &GenerationRequest,
        history: &[HistoryMessage],
    ) -> Result<(Value, bool), BackendError> {
        match self.args.request_format {
            RequestFormat::ChatCompletions => Ok((
                build_chat_body(&self.args, request, history),
                effective_stream(&self.args),
            )),
            RequestFormat::Completions => {
                if matches!(
                    request.turn_type,
                    TurnType::ClientToolCall | TurnType::ToolResponseInjection
                ) {
                    return Err(BackendError::UnsupportedFormat(
                        "tool turns require request_format=/v1/chat/completions or /v1/responses"
                            .into(),
                    ));
                }
                Ok((
                    build_completions_body(&self.args, request, history),
                    effective_stream(&self.args),
                ))
            }
            RequestFormat::Responses => Ok((
                build_responses_body(&self.args, request, history),
                effective_stream(&self.args),
            )),
            RequestFormat::Embeddings => Ok((build_embeddings_body(&self.args, request), false)),
            RequestFormat::Pooling => Ok((
                build_pooling_body(&self.args, request),
                effective_stream(&self.args),
            )),
            RequestFormat::AudioTranscriptions | RequestFormat::AudioTranslations => {
                Err(BackendError::UnsupportedFormat(
                    "audio request formats are accepted in saved configs but not executed by this port"
                        .into(),
                ))
            }
        }
    }
}

impl OpenaiHttpBackend {
    /// Best-effort first model id from `/v1/models` when CLI omitted `model=`.
    pub async fn discover_model(&self) -> Result<Option<String>, BackendError> {
        if !self.args.model.is_empty() {
            return Ok(Some(self.args.model.clone()));
        }
        let client = self.client.as_ref().ok_or(BackendError::NotStarted)?;
        let url = self.url_for("/v1/models");
        let extras = self.args.extras.as_ref();
        let headers = self.build_headers(extras.and_then(|extras| extras.headers.as_ref()))?;
        let mut req = client.get(&url).headers(headers);
        if let Some(params) = extras.and_then(|extras| extras.params.as_ref()) {
            req = req.query(&query_pairs(params));
        }
        let resp = req.send().await.map_err(|e| http_error(&e))?;
        if !resp.status().is_success() {
            return Ok(None);
        }
        let data: Value = resp.json().await.map_err(|e| http_error(&e))?;
        let id = data
            .pointer("/data/0/id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        Ok(id)
    }
}

/// Strip a trailing `/v1` or `/` from the configured target, since each
/// `RequestFormat` path already starts with `/v1/...` where applicable.
fn normalize_args(mut args: OpenaiHttpBackendArgs) -> OpenaiHttpBackendArgs {
    args.target = args
        .target
        .trim_end_matches('/')
        .trim_end_matches("/v1")
        .to_string();
    args
}

/// Wrap plain text in the chat-completions content-parts array shape, merging
/// any `extras.content` keys into the text part.
pub(crate) fn text_content_parts(text: &str, extras: Option<&Map<String, Value>>) -> Value {
    let mut part = Map::new();
    part.insert("type".into(), json!("text"));
    part.insert("text".into(), json!(text));
    if let Some(extras) = extras {
        for (key, value) in extras {
            part.insert(key.clone(), value.clone());
        }
    }
    Value::Array(vec![Value::Object(part)])
}

/// Serialize the outbound request shape for `GenerativeRequestStats.request_args`
/// (Python-compatible wire record of what was sent, for report round-tripping).
fn encode_request_args(prepared: &PreparedRequest) -> String {
    serde_json::to_string(&json!({
        "method": prepared.method,
        "stream": prepared.stream,
        "headers": prepared.headers,
        "params": prepared.params,
        "body": prepared.body,
        "files": prepared.files,
        "content": prepared.content,
    }))
    .unwrap_or_else(|_| "{}".into())
}

/// Stringify a JSON value for a header/query/form field.
fn value_to_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// Flatten query params, repeating arrays and skipping nulls.
fn query_pairs(params: &Map<String, Value>) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    for (key, value) in params {
        match value {
            Value::Null => {}
            Value::Array(items) => {
                for item in items {
                    if !item.is_null() {
                        pairs.push((key.clone(), value_to_text(item)));
                    }
                }
            }
            other => pairs.push((key.clone(), value_to_text(other))),
        }
    }
    pairs
}

/// Recursively merge `overlay` into `base`, skipping `BLANK` sentinels.
fn deep_update_map(base: &mut Map<String, Value>, overlay: &Map<String, Value>) {
    for (key, value) in overlay {
        if value.as_str() == Some(BLANK) {
            continue;
        }
        match (base.get_mut(key), value) {
            (Some(Value::Object(base_map)), Value::Object(overlay_map)) => {
                deep_update_map(base_map, overlay_map);
            }
            _ => {
                base.insert(key.clone(), value.clone());
            }
        }
    }
}

/// Apply `extras.body` at the caller-specified point.
pub(crate) fn apply_extras_body(
    body: &mut Map<String, Value>,
    extras: Option<&GenerationRequestArguments>,
) {
    if let Some(extra_body) = extras.and_then(|extras| extras.body.as_ref()) {
        deep_update_map(body, extra_body);
    }
}

/// Build a multipart form from the JSON body plus `files` entries.
fn build_multipart(
    body: &Value,
    files: &Map<String, Value>,
) -> Result<reqwest::multipart::Form, BackendError> {
    let mut form = reqwest::multipart::Form::new();
    if let Some(body) = body.as_object() {
        for (key, value) in body {
            match value {
                Value::Null => {}
                Value::Array(items) => {
                    for item in items {
                        if !item.is_null() {
                            form = form.text(key.clone(), value_to_text(item));
                        }
                    }
                }
                other => {
                    form = form.text(key.clone(), value_to_text(other));
                }
            }
        }
    }
    for (key, value) in files {
        match value {
            Value::String(text) => {
                form = form.text(key.clone(), text.clone());
            }
            Value::Object(spec) => {
                if let Some(path) = spec.get("path").and_then(Value::as_str) {
                    let bytes = std::fs::read(path)
                        .map_err(|e| BackendError::Other(format!("read file '{path}': {e}")))?;
                    let file_name = spec
                        .get("file_name")
                        .and_then(Value::as_str)
                        .unwrap_or(path)
                        .to_string();
                    let mut part = reqwest::multipart::Part::bytes(bytes).file_name(file_name);
                    if let Some(content_type) = spec.get("content_type").and_then(Value::as_str) {
                        part = part.mime_str(content_type).map_err(|e| {
                            BackendError::Other(format!("invalid content type: {e}"))
                        })?;
                    }
                    form = form.part(key.clone(), part);
                } else if let Some(data) = spec.get("data").and_then(Value::as_str) {
                    form = form.part(
                        key.clone(),
                        reqwest::multipart::Part::text(data.to_string()),
                    );
                } else {
                    return Err(BackendError::UnsupportedFormat(format!(
                        "files['{key}'] must be a string or an object with 'path' or 'data'"
                    )));
                }
            }
            _ => {
                return Err(BackendError::UnsupportedFormat(format!(
                    "files['{key}'] must be a string or an object"
                )));
            }
        }
    }
    Ok(form)
}

/// Render one replayed history turn into chat-completions message JSON.
fn history_message_json(message: &HistoryMessage, extras: Option<&Map<String, Value>>) -> Value {
    if message.role == "tool" {
        return json!({
            "role": "tool",
            "tool_call_id": message.tool_call_id.as_deref().unwrap_or(""),
            "content": message.content,
        });
    }
    if message.role == "assistant" {
        if let Some(calls) = &message.tool_calls {
            let content = if message.content.is_empty() {
                Value::Null
            } else {
                text_content_parts(&message.content, extras)
            };
            return json!({
                "role": "assistant",
                "content": content,
                "tool_calls": calls,
            });
        }
    }
    json!({"role": message.role, "content": text_content_parts(&message.content, extras)})
}

/// Live tool-call ids from the previous assistant turn, not ids stored in a trace.
fn pending_tool_calls(history: &[HistoryMessage]) -> Vec<ToolCall> {
    history
        .iter()
        .rev()
        .find(|message| message.role == "assistant")
        .and_then(|message| message.tool_calls.clone())
        .unwrap_or_default()
}

/// Build `tool`-role result messages for an injection turn, pairing each
/// pending tool call (from the live preceding assistant turn) with a
/// dataset-provided response or a default placeholder.
fn injection_tool_messages(
    request: &GenerationRequest,
    history: &[HistoryMessage],
) -> Vec<ToolResultMessage> {
    if request.turn_type != TurnType::ToolResponseInjection {
        return Vec::new();
    }
    pending_tool_calls(history)
        .into_iter()
        .enumerate()
        .map(|(index, call)| ToolResultMessage {
            tool_call_id: call.id,
            content: request
                .tool_responses
                .get(index)
                .cloned()
                .unwrap_or_else(|| DEFAULT_SYNTHETIC_TOOL_RESPONSE.to_string()),
        })
        .collect()
}

/// Build the `/v1/chat/completions` request body: replays history (or uses
/// `request.messages` verbatim if recorded), appends tool-result messages for
/// an injection turn, and sets length caps unless this turn expects tool calls.
fn build_chat_body(
    args: &OpenaiHttpBackendArgs,
    request: &GenerationRequest,
    history: &[HistoryMessage],
) -> Value {
    let content_extras = args
        .extras
        .as_ref()
        .and_then(|extras| extras.content.as_ref());
    let injected = injection_tool_messages(request, history);
    let mut messages = if let Some(recorded) = &request.messages {
        recorded.clone()
    } else {
        let mut messages = Vec::new();
        if let Some(prefix) = &request.prefix {
            if history.is_empty() {
                messages.push(json!({
                    "role": "system",
                    "content": text_content_parts(prefix, content_extras),
                }));
            }
        }
        for message in history {
            messages.push(history_message_json(message, content_extras));
        }
        if let Some(text) = &request.text {
            messages.push(json!({
                "role": "user",
                "content": text_content_parts(text, content_extras),
            }));
        }
        messages
    };
    for injected in &injected {
        messages.push(json!({
            "role": "tool",
            "tool_call_id": injected.tool_call_id,
            "content": injected.content,
        }));
    }

    let mut body = Map::new();
    if !args.model.is_empty() {
        body.insert("model".into(), json!(args.model));
    }
    let stream = effective_stream(args);
    body.insert("stream".into(), json!(stream));
    if stream {
        body.insert(
            "stream_options".into(),
            json!({
                "include_usage": true,
                "continuous_usage_stats": true,
            }),
        );
    }
    let chained = request.tools.is_some() && request.turn_type == TurnType::ToolResponseInjection;
    let constrain = request.turn_type == TurnType::ClientToolCall || chained;
    if !constrain {
        if let Some(max) = request.output_metrics.text_tokens.or(args.max_tokens) {
            body.insert("max_completion_tokens".into(), json!(max));
            // Match Python synthetic fixed-output behavior on vLLM.
            body.insert("ignore_eos".into(), json!(true));
            body.insert("stop".into(), Value::Null);
        }
    }
    // Extras merge after model/stream/limits but before generated messages.
    apply_extras_body(&mut body, args.extras.as_ref());
    if constrain {
        // Tool-call turns must not carry length caps, even via extras.
        for key in [
            "max_tokens",
            "max_completion_tokens",
            "max_output_tokens",
            "stop",
            "ignore_eos",
        ] {
            body.remove(key);
        }
    }
    body.insert("messages".into(), Value::Array(messages));
    apply_tool_fields(&mut body, request);
    Value::Object(body)
}

/// Set `tools`/`tool_choice` on a chat body for client-side tool turns.
/// Server-side tool calls are configured on the server, so this is a no-op
/// for `ServerToolCall` turns.
fn apply_tool_fields(body: &mut Map<String, Value>, request: &GenerationRequest) {
    let Some(tools) = &request.tools else {
        body.remove("tool_choice");
        return;
    };
    // Server-side tools are configured on the server, not this request.
    if request.turn_type == TurnType::ServerToolCall {
        return;
    }
    body.insert("tools".into(), Value::Array(tools.clone()));
    let requests_tools = request.turn_type == TurnType::ClientToolCall
        || request.turn_type == TurnType::ToolResponseInjection;
    let choice = if requests_tools {
        request.tool_choice.as_deref().unwrap_or("required")
    } else {
        "none"
    };
    body.insert("tool_choice".into(), json!(choice));
}

/// Build the `/v1/completions` request body by flattening prefix + history +
/// current text into one `role: content` prompt string (no chat structure).
fn build_completions_body(
    args: &OpenaiHttpBackendArgs,
    request: &GenerationRequest,
    history: &[HistoryMessage],
) -> Value {
    let mut prompt = String::new();
    if let Some(prefix) = &request.prefix {
        prompt.push_str(prefix);
        prompt.push('\n');
    }
    for h in history {
        prompt.push_str(&h.role);
        prompt.push_str(": ");
        prompt.push_str(&h.content);
        prompt.push('\n');
    }
    if let Some(text) = &request.text {
        prompt.push_str(text);
    }

    let mut body = Map::new();
    if !args.model.is_empty() {
        body.insert("model".into(), json!(args.model));
    }
    let stream = effective_stream(args);
    body.insert("stream".into(), json!(stream));
    if stream {
        body.insert(
            "stream_options".into(),
            json!({
                "include_usage": true,
                "continuous_usage_stats": true,
            }),
        );
    }
    if let Some(max) = request.output_metrics.text_tokens.or(args.max_tokens) {
        body.insert("max_tokens".into(), json!(max));
        body.insert("ignore_eos".into(), json!(true));
        body.insert("stop".into(), Value::Null);
    }
    // Extras merge after model/stream/limits but before the generated prompt.
    apply_extras_body(&mut body, args.extras.as_ref());
    body.insert("prompt".into(), json!(prompt));
    Value::Object(body)
}

/// Accumulates a streamed response (SSE lines) into text, tool calls, usage,
/// and token-arrival timings, so a cancelled stream can still be compiled
/// into a partial [`GenerationResponse`].
#[derive(Default)]
struct StreamState {
    text: String,
    reasoning: String,
    usage: Option<Value>,
    response_metrics: Option<Value>,
    response_id: Option<String>,
    token_iterations: u64,
    first_token_at: Option<f64>,
    first_output_token_at: Option<f64>,
    last_token_at: Option<f64>,
    request_start: Option<f64>,
    /// Partial tool calls keyed by stream index.
    tool_calls: Vec<ToolCall>,
}

impl StreamState {
    /// Process one SSE `data:` line. Returns `Ok(true)` once the stream is done
    /// (`[DONE]` sentinel for chat/completions, or the Responses step `done`
    /// flag), and `Err` when the response violates the completion contract.
    fn add_line(&mut self, line: &str, format: RequestFormat) -> Result<bool, &'static str> {
        if format == RequestFormat::Responses {
            return Ok(self.add_responses_line(line));
        }
        let is_chat = matches!(
            format,
            RequestFormat::ChatCompletions | RequestFormat::Pooling
        );
        let line = line.trim();
        if line.is_empty() {
            return Ok(false);
        }
        if !line.starts_with("data:") {
            return Ok(false);
        }
        let data = line.trim_start_matches("data:").trim();
        if data == "[DONE]" {
            return Ok(true);
        }
        let Ok(chunk) = serde_json::from_str::<Value>(data) else {
            return Ok(false);
        };
        if matches!(
            format,
            RequestFormat::ChatCompletions | RequestFormat::Completions
        ) {
            ensure_single_choice(&chunk)?;
        }
        if self.response_id.is_none() {
            self.response_id = chunk.get("id").and_then(|v| v.as_str()).map(str::to_string);
        }
        if let Some(usage) = chunk.get("usage") {
            if !usage.is_null() {
                self.usage = Some(usage.clone());
            }
        }
        if let Some(metrics) = chunk.get("metrics") {
            if !metrics.is_null() {
                self.response_metrics = Some(metrics.clone());
            }
        }
        let content = if is_chat {
            chunk
                .pointer("/choices/0/delta/content")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        } else {
            chunk
                .pointer("/choices/0/text")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        };
        if is_chat {
            if let Some(reasoning) = reasoning_field(chunk.pointer("/choices/0/delta")) {
                self.note_reasoning();
                self.reasoning.push_str(&reasoning);
            }
        }
        if let Some(content) = content {
            if !content.is_empty() {
                self.note_token();
                self.text.push_str(&content);
            }
        }
        if is_chat {
            if let Some(deltas) = chunk
                .pointer("/choices/0/delta/tool_calls")
                .and_then(|v| v.as_array())
            {
                if !deltas.is_empty() {
                    self.note_token();
                }
                for delta in deltas {
                    self.merge_tool_delta(delta);
                }
            }
        }
        Ok(false)
    }

    /// Handle one `/v1/responses` SSE event, delegating parsing to
    /// [`responses_sse_line`] and merging its step into accumulated state.
    fn add_responses_line(&mut self, line: &str) -> bool {
        let Some(step) = responses_sse_line(line) else {
            return false;
        };
        if self.response_id.is_none() {
            self.response_id = step.response_id;
        }
        if let Some(usage) = step.usage {
            self.usage = Some(usage);
        }
        if let Some(delta) = step.reasoning_delta {
            self.note_reasoning();
            self.reasoning.push_str(&delta);
        }
        if let Some(delta) = step.text_delta {
            self.note_token();
            self.text.push_str(&delta);
        }
        if let Some(start) = step.tool_start {
            self.note_token();
            self.ensure_tool_slot(start.index);
            let call = &mut self.tool_calls[start.index];
            call.id = start.id;
            call.function.name = start.name;
            call.function.arguments = start.arguments;
        }
        if let Some(arguments) = step.tool_arguments {
            self.note_token();
            self.ensure_tool_slot(arguments.index);
            let call = &mut self.tool_calls[arguments.index];
            if arguments.replace {
                call.function.arguments = arguments.text;
            } else {
                call.function.arguments.push_str(&arguments.text);
            }
        }
        step.done
    }

    /// Grow `tool_calls` so index `index` exists, backfilling empty slots
    /// (stream deltas can arrive for tool calls in any order).
    fn ensure_tool_slot(&mut self, index: usize) {
        if self.tool_calls.len() <= index {
            self.tool_calls.resize(
                index + 1,
                ToolCall {
                    id: String::new(),
                    type_: "function".into(),
                    function: ToolCallFunction {
                        name: String::new(),
                        arguments: String::new(),
                    },
                },
            );
        }
    }

    /// Record a content/tool token for TTFT, TTFOT, and ITL timings.
    fn note_token(&mut self) {
        let t = now();
        if self.first_token_at.is_none() {
            self.first_token_at = Some(t);
        }
        if self.first_output_token_at.is_none() {
            self.first_output_token_at = Some(t);
        }
        self.last_token_at = Some(t);
        self.token_iterations += 1;
    }

    /// Record a reasoning delta: it counts as an iteration for TTFT but is
    /// not user-visible content, so it never sets the TTFOT timestamp.
    fn note_reasoning(&mut self) {
        let t = now();
        if self.first_token_at.is_none() {
            self.first_token_at = Some(t);
        }
        self.last_token_at = Some(t);
        self.token_iterations += 1;
    }

    /// Apply one chat-completions streamed tool-call delta onto the
    /// accumulated call at the delta's index (id/type set once; name and
    /// arguments append across chunks).
    fn merge_tool_delta(&mut self, delta: &Value) {
        let index = delta.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        if self.tool_calls.len() <= index {
            self.tool_calls.resize(
                index + 1,
                ToolCall {
                    id: String::new(),
                    type_: "function".into(),
                    function: ToolCallFunction {
                        name: String::new(),
                        arguments: String::new(),
                    },
                },
            );
        }
        let call = &mut self.tool_calls[index];
        if let Some(id) = delta.get("id").and_then(|v| v.as_str()) {
            if !id.is_empty() {
                call.id = id.to_string();
            }
        }
        if let Some(kind) = delta.get("type").and_then(|v| v.as_str()) {
            call.type_ = kind.to_string();
        }
        if let Some(function) = delta.get("function") {
            if let Some(name) = function.get("name").and_then(|v| v.as_str()) {
                call.function.name.push_str(name);
            }
            if let Some(arguments) = function.get("arguments").and_then(|v| v.as_str()) {
                call.function.arguments.push_str(arguments);
            }
        }
    }

    /// Build the final (possibly partial, if cancelled) [`GenerationResponse`]
    /// from accumulated stream state.
    fn compile(
        &self,
        request: &GenerationRequest,
        history: &[HistoryMessage],
        usage_style: UsageStyle,
    ) -> GenerationResponse {
        let text = if self.text.is_empty() {
            None
        } else {
            Some(self.text.clone())
        };
        let tool_calls = if self.tool_calls.is_empty() {
            None
        } else {
            Some(self.tool_calls.clone())
        };
        let reasoning = if self.reasoning.is_empty() {
            None
        } else {
            Some(self.reasoning.clone())
        };
        let decoded = crate::formats::Decoded {
            text,
            reasoning,
            tool_calls,
            response_id: self.response_id.clone(),
            usage: self.usage.clone(),
            response_metrics: self.response_metrics.clone(),
            usage_style,
        };
        finish_response(request, history, &decoded)
    }
}

/// Read `reasoning` (preferred) or `reasoning_content` from a chat message
/// or delta, ignoring empty strings.
fn reasoning_field(value: Option<&Value>) -> Option<String> {
    let value = value?;
    ["reasoning", "reasoning_content"].iter().find_map(|key| {
        value
            .get(*key)
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
            .map(str::to_string)
    })
}

/// Decode a non-streamed `/v1/chat/completions` JSON response.
fn decode_chat(data: &Value) -> crate::formats::Decoded {
    let raw_text = data
        .pointer("/choices/0/message/content")
        .and_then(|v| v.as_str());
    crate::formats::Decoded {
        text: raw_text.filter(|text| !text.is_empty()).map(str::to_string),
        reasoning: reasoning_field(data.pointer("/choices/0/message")),
        tool_calls: parse_tool_calls(data.pointer("/choices/0/message/tool_calls")),
        response_id: data.get("id").and_then(|v| v.as_str()).map(str::to_string),
        usage: data.get("usage").filter(|v| !v.is_null()).cloned(),
        response_metrics: data.get("metrics").filter(|v| !v.is_null()).cloned(),
        usage_style: UsageStyle::Chat,
    }
}

/// Decode a non-streamed `/v1/completions` JSON response.
fn decode_completions(data: &Value) -> crate::formats::Decoded {
    let raw_text = data.pointer("/choices/0/text").and_then(|v| v.as_str());
    crate::formats::Decoded {
        text: raw_text.filter(|text| !text.is_empty()).map(str::to_string),
        reasoning: None,
        tool_calls: None,
        response_id: data.get("id").and_then(|v| v.as_str()).map(str::to_string),
        usage: data.get("usage").filter(|v| !v.is_null()).cloned(),
        response_metrics: data.get("metrics").filter(|v| !v.is_null()).cloned(),
        usage_style: UsageStyle::Chat,
    }
}

/// Parse a `tool_calls` JSON array, treating an empty array the same as absent.
fn parse_tool_calls(value: Option<&Value>) -> Option<Vec<ToolCall>> {
    let calls = serde_json::from_value::<Vec<ToolCall>>(value?.clone()).ok()?;
    if calls.is_empty() {
        None
    } else {
        Some(calls)
    }
}

/// Assemble a [`GenerationResponse`] from a decoded completion, classifying
/// output tokens as tool-only vs. mixed-content-with-tools when tool calls are present.
fn finish_response(
    request: &GenerationRequest,
    history: &[HistoryMessage],
    decoded: &crate::formats::Decoded,
) -> GenerationResponse {
    let text_for_metrics = decoded.text.as_deref().unwrap_or("");
    let (input, mut output) = extract_metrics(
        decoded.usage.as_ref(),
        text_for_metrics,
        decoded.usage_style,
    );
    if let Some(calls) = &decoded.tool_calls {
        output.tool_call_count = Some(calls.len() as u64);
        if decoded.text.is_none() {
            output.tool_call_tokens = output.text_tokens;
        } else {
            output.mixed_content_tool_tokens = output.text_tokens;
        }
    }
    GenerationResponse {
        request_id: Some(request.request_id.clone()),
        response_id: decoded.response_id.clone(),
        text: decoded.text.clone(),
        reasoning_text: decoded.reasoning.clone(),
        input_metrics: input,
        output_metrics: output,
        response_metrics: decoded.response_metrics.clone(),
        tool_calls: decoded.tool_calls.clone(),
        injected_tool_messages: injection_tool_messages(request, history),
    }
}

/// Apply `tool_call_missing_behavior` when a client tool-call turn's response
/// contains no tool calls: error the request, cancel it silently, or ignore.
fn apply_missing_tool_call(
    info: &mut RequestInfo,
    request: &GenerationRequest,
    response: &GenerationResponse,
    behavior: &str,
) {
    if request.turn_type != TurnType::ClientToolCall || response.tool_calls.is_some() {
        return;
    }
    match behavior {
        "ignore_continue" => {}
        "ignore_stop" => {
            info.status = RequestStatus::Cancelled;
            info.error = Some(TOOL_CALL_MISSING_STOP.to_string());
        }
        _ => {
            info.status = RequestStatus::Errored;
            info.error = Some("expected a tool call but the model returned none".into());
        }
    }
}

/// Prefer a token count nested under a `*_details` object, falling back to
/// a top-level field (servers vary in which shape they report).
fn token_field(usage: &Value, details: &str, detail_key: &str, top_key: &str) -> Option<u64> {
    usage
        .get(details)
        .and_then(|d| d.get(detail_key))
        .and_then(Value::as_u64)
        .or_else(|| usage.get(top_key).and_then(|v| v.as_u64()))
}

/// Map a server `usage` object (shape depends on `style`) plus the decoded
/// text into input/output [`UsageMetrics`].
fn extract_metrics(
    usage: Option<&Value>,
    text: &str,
    style: UsageStyle,
) -> (UsageMetrics, UsageMetrics) {
    let mut input = UsageMetrics::default();
    let mut output = UsageMetrics::default();
    if let Some(u) = usage {
        match style {
            UsageStyle::Embeddings => {
                if let Some(p) = u.get("prompt_tokens").and_then(|v| v.as_u64()) {
                    input.text_tokens = Some(p);
                    input.total_tokens = Some(p);
                }
                return (input, output);
            }
            UsageStyle::Chat => {
                if let Some(p) =
                    token_field(u, "prompt_tokens_details", "prompt_tokens", "prompt_tokens")
                {
                    input.text_tokens = Some(p);
                    input.total_tokens = Some(p);
                }
                if let Some(c) = u
                    .get("prompt_tokens_details")
                    .and_then(|d| d.get("cached_tokens"))
                    .and_then(|v| v.as_u64())
                {
                    input.cached_tokens = Some(c);
                }
                if let Some(c) = token_field(
                    u,
                    "completion_tokens_details",
                    "completion_tokens",
                    "completion_tokens",
                ) {
                    output.text_tokens = Some(c);
                    output.total_tokens = Some(c);
                }
            }
            UsageStyle::Responses => {
                if let Some(p) =
                    token_field(u, "input_tokens_details", "text_tokens", "input_tokens")
                {
                    input.text_tokens = Some(p);
                    input.total_tokens = Some(p);
                }
                if let Some(c) = u
                    .get("input_tokens_details")
                    .and_then(|d| d.get("cached_tokens"))
                    .and_then(|v| v.as_u64())
                {
                    input.cached_tokens = Some(c);
                }
                if let Some(c) =
                    token_field(u, "output_tokens_details", "text_tokens", "output_tokens")
                {
                    output.text_tokens = Some(c);
                    output.total_tokens = Some(c);
                }
            }
        }
    }
    if !text.is_empty() {
        output.text_characters = Some(text.chars().count() as u64);
        output.text_words = Some(text.split_whitespace().count() as u64);
    }
    (input, output)
}

#[async_trait]
impl Backend for OpenaiHttpBackend {
    async fn process_startup(&mut self) -> Result<(), BackendError> {
        // Cleartext HTTP/1.1 uses one socket per in-flight request. Raise the
        // soft open-file limit before the pool starts opening them.
        raise_nofile_limit();
        // reqwest uses HTTP/1.1 for cleartext and HTTP/2 via ALPN on HTTPS when
        // the `http2` feature is enabled. Connection pooling is unbounded-ish via
        // a high idle pool so high-concurrency profiles are not client-limited.
        let mut builder = Client::builder()
            .pool_max_idle_per_host(10_000)
            .tcp_nodelay(true)
            .redirect(if self.args.follow_redirects {
                reqwest::redirect::Policy::limited(10)
            } else {
                reqwest::redirect::Policy::none()
            });

        if let Some(connect) = self.args.timeout_connect {
            builder = builder.connect_timeout(std::time::Duration::from_secs_f64(connect));
        }
        if let Some(timeout) = self.args.timeout {
            builder = builder.timeout(std::time::Duration::from_secs_f64(timeout));
        }
        if !self.args.verify {
            builder = builder.danger_accept_invalid_certs(true);
        }

        self.client = Some(builder.build().map_err(|e| http_error(&e))?);
        Ok(())
    }

    async fn process_shutdown(&mut self) -> Result<(), BackendError> {
        self.client = None;
        Ok(())
    }

    async fn validate(&self) -> Result<(), BackendError> {
        if !self.args.validate_backend {
            return Ok(());
        }
        let client = self.client.as_ref().ok_or(BackendError::NotStarted)?;
        let url = self.url_for("/health");
        let extras = self.args.extras.as_ref();
        let headers = self.build_headers(extras.and_then(|extras| extras.headers.as_ref()))?;
        let mut req = client.get(&url).headers(headers);
        if let Some(params) = extras.and_then(|extras| extras.params.as_ref()) {
            req = req.query(&query_pairs(params));
        }
        let mut resp = match req.send().await {
            Ok(resp) => resp,
            Err(err) => {
                let detail = error_chain(&err);
                warn!(detail = %detail, "backend validation request failed");
                return Err(BackendError::ValidationFailed { detail });
            }
        };
        if !resp.status().is_success() {
            let status = resp.status();
            let body = read_error_body(&mut resp).await;
            let detail = status_error_with_body(status, &url, &body);
            warn!(detail = %detail, "backend validation request failed");
            return Err(BackendError::ValidationFailed { detail });
        }
        Ok(())
    }

    fn default_model(&self) -> Option<String> {
        if self.args.model.is_empty() {
            None
        } else {
            Some(self.args.model.clone())
        }
    }

    async fn discover_model(&self) -> Result<Option<String>, BackendError> {
        OpenaiHttpBackend::discover_model(self).await
    }

    /// Send one request and resolve its response. Cancellation is checked
    /// before sending and racing the stream read loop (`tokio::select!`), so a
    /// cancelled streaming request still compiles whatever partial text/usage
    /// it received before the cancel landed, rather than discarding it.
    async fn resolve(
        &self,
        request: &GenerationRequest,
        mut info: RequestInfo,
        history: &[HistoryMessage],
        cancel: tokio_util::sync::CancellationToken,
    ) -> Result<ResolveOutcome, BackendError> {
        let client = self.client.as_ref().ok_or(BackendError::NotStarted)?;
        let prepared = self.prepare_request(request, history)?;
        let request_args = Some(encode_request_args(&prepared));
        let url = self.endpoint();

        info.status = RequestStatus::InProgress;
        info.timings.resolve_start = Some(now());
        info.history_len = history.len() as u64;

        let mut req = match prepared.method.as_deref() {
            Some(method) => {
                let method = reqwest::Method::from_bytes(method.as_bytes()).map_err(|e| {
                    BackendError::Other(format!("invalid request method '{method}': {e}"))
                })?;
                client.request(method, &url)
            }
            None => client.post(&url),
        };
        req = req.headers(self.build_headers(prepared.headers.as_ref())?);
        if let Some(params) = &prepared.params {
            req = req.query(&query_pairs(params));
        }
        if let Some(files) = prepared.files.as_ref().filter(|files| !files.is_empty()) {
            req = req.multipart(build_multipart(&prepared.body, files)?);
        } else {
            req = req.json(&prepared.body);
        }

        let format = self.args.request_format;
        let usage_style = match format {
            RequestFormat::Responses => UsageStyle::Responses,
            RequestFormat::Embeddings => UsageStyle::Embeddings,
            _ => UsageStyle::Chat,
        };

        if !prepared.stream {
            info.timings.request_start = Some(now());
            let send = req.send();
            let mut resp = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    info.status = RequestStatus::Cancelled;
                    info.timings.resolve_end = Some(now());
                    return Ok(ResolveOutcome {
                        response: GenerationResponse {
                            request_id: Some(request.request_id.clone()),
                            ..Default::default()
                        },
                        info,
                        request_args: request_args.clone(),
                    });
                }
                r = send => r.map_err(|e| http_error(&e))?,
            };
            let status = resp.status();
            if !status.is_success() {
                let body = read_error_body(&mut resp).await;
                info.timings.request_end = Some(now());
                info.timings.resolve_end = Some(now());
                info.status = RequestStatus::Errored;
                info.error = Some(status_error_with_body(status, &url, &body));
                return Ok(ResolveOutcome {
                    response: GenerationResponse::default(),
                    info,
                    request_args: request_args.clone(),
                });
            }
            let raw = resp.bytes().await.map_err(|e| http_error(&e))?;
            info.timings.request_end = Some(now());
            info.timings.resolve_end = Some(now());
            let data: Value = serde_json::from_slice(&raw).map_err(|e| http_error(&e))?;
            if matches!(
                format,
                RequestFormat::ChatCompletions | RequestFormat::Completions
            ) {
                if let Err(message) = ensure_single_choice(&data) {
                    info.status = RequestStatus::Errored;
                    info.error = Some(message.to_string());
                    return Ok(ResolveOutcome {
                        response: GenerationResponse::default(),
                        info,
                        request_args: request_args.clone(),
                    });
                }
            }
            let decoded = match format {
                RequestFormat::Responses => decode_responses(&data),
                RequestFormat::Embeddings => decode_embeddings(&data),
                RequestFormat::Pooling => decode_pooling(&data),
                RequestFormat::ChatCompletions => decode_chat(&data),
                RequestFormat::Completions => decode_completions(&data),
                RequestFormat::AudioTranscriptions | RequestFormat::AudioTranslations => {
                    return Err(BackendError::UnsupportedFormat(
                        "audio request formats are accepted in saved configs but not executed by this port"
                            .into(),
                    ));
                }
            };
            info.status = RequestStatus::Completed;
            let response = finish_response(request, history, &decoded);
            apply_missing_tool_call(
                &mut info,
                request,
                &response,
                &self.args.tool_call_missing_behavior,
            );
            return Ok(ResolveOutcome {
                response,
                info,
                request_args: request_args.clone(),
            });
        }

        // Streaming path with cancel-safe partial compile.
        info.timings.request_start = Some(now());
        let send = req.send();
        let mut resp = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                info.status = RequestStatus::Cancelled;
                info.timings.resolve_end = Some(now());
                return Ok(ResolveOutcome {
                    response: GenerationResponse {
                        request_id: Some(request.request_id.clone()),
                        ..Default::default()
                    },
                    info,
                    request_args: request_args.clone(),
                });
            }
            r = send => r.map_err(|e| http_error(&e))?,
        };

        let status = resp.status();
        if !status.is_success() {
            let body = read_error_body(&mut resp).await;
            info.status = RequestStatus::Errored;
            info.error = Some(status_error_with_body(status, &url, &body));
            info.timings.request_end = Some(now());
            info.timings.resolve_end = Some(now());
            return Ok(ResolveOutcome {
                response: GenerationResponse::default(),
                info,
                request_args: request_args.clone(),
            });
        }

        let mut state = StreamState {
            request_start: info.timings.request_start,
            ..Default::default()
        };
        let mut byte_stream = resp.bytes_stream();
        let mut buffer = String::new();
        let mut cancelled = false;

        loop {
            tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    cancelled = true;
                    break;
                }
                next = byte_stream.next() => {
                    match next {
                        Some(Ok(chunk)) => {
                            buffer.push_str(&String::from_utf8_lossy(&chunk));
                            // Scan with a cursor and drain all fully-consumed
                            // lines once per chunk, instead of once per line.
                            let mut consumed = 0;
                            while let Some(idx) = buffer[consumed..].find('\n') {
                                let line_end = consumed + idx;
                                let completed = match state.add_line(
                                    &buffer[consumed..line_end],
                                    format,
                                ) {
                                    Ok(completed) => completed,
                                    Err(message) => {
                                        info.timings.request_end = Some(now());
                                        info.timings.resolve_end = Some(now());
                                        apply_stream_timings(&mut info, &state);
                                        info.status = RequestStatus::Errored;
                                        info.error = Some(message.to_string());
                                        return Ok(ResolveOutcome {
                                            response: state.compile(
                                                request,
                                                history,
                                                usage_style,
                                            ),
                                            info,
                                            request_args,
                                        });
                                    }
                                };
                                consumed = line_end + 1;
                                if completed {
                                    // Stream completed normally; `buffer` is
                                    // dropped on return, so no need to drain it.
                                    info.timings.request_end = Some(now());
                                    apply_stream_timings(&mut info, &state);
                                    info.status = RequestStatus::Completed;
                                    info.timings.resolve_end = Some(now());
                                    let response = state.compile(request, history, usage_style);
                                    apply_missing_tool_call(
                                        &mut info,
                                        request,
                                        &response,
                                        &self.args.tool_call_missing_behavior,
                                    );
                                    return Ok(ResolveOutcome {
                                        response,
                                        info,
                                        request_args,
                                    });
                                }
                            }
                            buffer.drain(..consumed);
                        }
                        Some(Err(e)) => {
                            if cancel.is_cancelled() {
                                cancelled = true;
                                break;
                            }
                            warn!(error = %e, "stream read error");
                            info.status = RequestStatus::Errored;
                            info.error = Some(error_chain(&e));
                            info.timings.request_end = Some(now());
                            info.timings.resolve_end = Some(now());
                            apply_stream_timings(&mut info, &state);
                            return Ok(ResolveOutcome {
                                response: state.compile(request, history, usage_style),
                                info,
                                request_args: request_args.clone(),
                            });
                        }
                        None => break,
                    }
                }
            }
        }

        // Process any remaining buffered lines.
        let mut contract_error = None;
        for line in buffer.lines() {
            match state.add_line(line, format) {
                Ok(true) => break,
                Ok(false) => {}
                Err(message) => {
                    contract_error = Some(message);
                    break;
                }
            }
        }

        apply_stream_timings(&mut info, &state);
        info.timings.request_end = Some(now());
        info.timings.resolve_end = Some(now());

        // Critical: compile partial usage before surfacing cancel.
        let response = state.compile(request, history, usage_style);
        if let Some(message) = contract_error {
            info.status = RequestStatus::Errored;
            info.error = Some(message.to_string());
        } else if cancelled || cancel.is_cancelled() {
            debug!(
                tokens = ?response.output_metrics.text_tokens,
                "compiled partial streaming response on cancel"
            );
            info.status = RequestStatus::Cancelled;
        } else {
            info.status = RequestStatus::Completed;
            apply_missing_tool_call(
                &mut info,
                request,
                &response,
                &self.args.tool_call_missing_behavior,
            );
        }
        Ok(ResolveOutcome {
            response,
            info,
            request_args: request_args.clone(),
        })
    }
}

/// Copy token-arrival timings accumulated during streaming onto `info`.
fn apply_stream_timings(info: &mut RequestInfo, state: &StreamState) {
    info.timings.first_token_iteration = state.first_token_at;
    info.timings.first_output_token_iteration = state.first_output_token_at;
    info.timings.last_token_iteration = state.last_token_at;
    info.timings.token_iterations = state.token_iterations;
    if state.token_iterations > 0 {
        info.timings.request_iterations = 1;
        info.timings.first_request_iteration = state.request_start;
        info.timings.last_request_iteration = state.last_token_at.or(info.timings.request_end);
    }
}

#[cfg(test)]
mod body_tests {
    use super::*;
    use guidellm_config::OpenaiHttpBackendArgs;

    /// Chat bodies include history, stream usage options, and max tokens.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn chat_body_snapshot() {
        let args = OpenaiHttpBackendArgs {
            model: "m".into(),
            stream: true,
            ..Default::default()
        };
        let request = GenerationRequest::new("next", 3, Some(5));
        let history = [HistoryMessage {
            role: "user".into(),
            content: "prev".into(),
            ..Default::default()
        }];
        let body = build_chat_body(&args, &request, &history);
        assert_eq!(body["model"], "m");
        assert_eq!(body["stream"], true);
        assert_eq!(body["stream_options"]["include_usage"], true);
        assert_eq!(body["max_completion_tokens"], 5);
        assert!(body.get("max_tokens").is_none());
        assert_eq!(body["messages"][0]["content"][0]["text"], "prev");
        assert_eq!(body["messages"][1]["content"][0]["text"], "next");
    }

    /// Client tool turns send tools, omit length caps, and injection rebinds live ids.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn tool_call_body_and_live_id_rebinding() {
        let args = OpenaiHttpBackendArgs {
            model: "m".into(),
            stream: false,
            max_tokens: Some(9),
            ..Default::default()
        };
        let mut call = GenerationRequest::new("ask", 2, Some(8));
        call.turn_type = TurnType::ClientToolCall;
        call.tools = Some(guidellm_schemas::default_synthetic_tools());
        call.tool_choice = Some("required".into());
        let body = build_chat_body(&args, &call, &[]);
        assert_eq!(body["tool_choice"], "required");
        assert_eq!(body["tools"][0]["function"]["name"], "get_data");
        assert!(body.get("max_tokens").is_none());
        assert!(body.get("ignore_eos").is_none());

        let mut standard = GenerationRequest::new("later", 2, Some(3));
        standard.tools = Some(guidellm_schemas::default_synthetic_tools());
        let plain = build_chat_body(&args, &standard, &[]);
        assert_eq!(plain["tool_choice"], "none");
        assert_eq!(plain["max_completion_tokens"], 3);

        let mut injection = GenerationRequest::new("", 0, Some(4));
        injection.turn_type = TurnType::ToolResponseInjection;
        injection.text = None;
        injection.tool_responses = vec!["{\"status\": \"ok\"}".into()];
        let history = [HistoryMessage {
            role: "assistant".into(),
            content: String::new(),
            tool_calls: Some(vec![ToolCall {
                id: "call_live".into(),
                type_: "function".into(),
                function: ToolCallFunction {
                    name: "get_data".into(),
                    arguments: "{}".into(),
                },
            }]),
            tool_call_id: None,
            response_id: None,
        }];
        let injected = build_chat_body(&args, &injection, &history);
        assert_eq!(injected["messages"][1]["role"], "tool");
        assert_eq!(injected["messages"][1]["tool_call_id"], "call_live");
        assert_eq!(injected["messages"][1]["content"], "{\"status\": \"ok\"}");
    }

    /// Streamed tool-call fragments assemble into one call, and a miss can fail the turn.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn stream_tool_calls_and_missing_behavior() {
        let mut state = StreamState::default();
        assert!(!state
            .add_line(
                r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_data","arguments":""}}]}}]}"#,
                RequestFormat::ChatCompletions,
            )
            .unwrap());
        assert!(!state
            .add_line(
                r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{}"}}]}}]}"#,
                RequestFormat::ChatCompletions,
            )
            .unwrap());
        let request = GenerationRequest::new("ask", 1, None);
        let response = state.compile(&request, &[], UsageStyle::Chat);
        let calls = response.tool_calls.unwrap();
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(calls[0].function.name, "get_data");
        assert_eq!(calls[0].function.arguments, "{}");

        let mut info = RequestInfo {
            status: RequestStatus::Completed,
            ..Default::default()
        };
        let mut missing = GenerationRequest::new("ask", 1, None);
        missing.turn_type = TurnType::ClientToolCall;
        let empty = GenerationResponse::default();
        apply_missing_tool_call(&mut info, &missing, &empty, "error_stop");
        assert_eq!(info.status, RequestStatus::Errored);
        apply_missing_tool_call(&mut info, &missing, &empty, "ignore_stop");
        assert_eq!(info.status, RequestStatus::Cancelled);
        assert_eq!(info.error.as_deref(), Some(TOOL_CALL_MISSING_STOP));
        info.status = RequestStatus::Completed;
        info.error = None;
        apply_missing_tool_call(&mut info, &missing, &empty, "ignore_continue");
        assert_eq!(info.status, RequestStatus::Completed);
    }
}

#[cfg(test)]
mod limit_tests {
    use std::error::Error;
    use std::fmt;

    use super::*;

    #[derive(Debug)]
    struct Cause(&'static str);

    impl fmt::Display for Cause {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(self.0)
        }
    }

    impl Error for Cause {}

    #[derive(Debug)]
    struct Wrap {
        text: &'static str,
        source: Option<Cause>,
    }

    impl fmt::Display for Wrap {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(self.text)
        }
    }

    impl Error for Wrap {
        fn source(&self) -> Option<&(dyn Error + 'static)> {
            self.source.as_ref().map(|cause| cause as _)
        }
    }

    /// Send failures keep the OS cause that reqwest hides from Display.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn error_chain_includes_the_source() {
        let err = Wrap {
            text: "error sending request for url (http://localhost:8000/v1/chat/completions)",
            source: Some(Cause("Too many open files (os error 24)")),
        };
        let msg = error_chain(&err);
        assert!(msg.contains("error sending request"));
        assert!(msg.contains("Too many open files (os error 24)"));
        assert_eq!(http_error(&err).to_string(), format!("http error: {msg}"));
    }

    /// Identical adjacent Display and source text is not repeated.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn error_chain_skips_a_repeated_message() {
        let err = Wrap {
            text: "error sending request",
            source: Some(Cause("error sending request")),
        };
        assert_eq!(error_chain(&err), "error sending request");
    }

    /// A soft limit of 256 is raised, then the previous limit is restored.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    #[cfg(unix)]
    fn raise_nofile_limit_lifts_a_low_soft_limit() {
        let mut saved = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: getrlimit writes one rlimit for this process.
        assert_eq!(
            unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut saved) },
            0
        );
        let low = 256u64.min(saved.rlim_cur);
        if saved.rlim_max < low || saved.rlim_cur <= low {
            raise_nofile_limit();
            let mut after = saved;
            // SAFETY: getrlimit writes one rlimit for this process.
            assert_eq!(
                unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut after) },
                0
            );
            assert!(after.rlim_cur >= saved.rlim_cur);
            return;
        }
        let mut lowered = saved;
        lowered.rlim_cur = low;
        // SAFETY: setrlimit changes only this process's soft NOFILE limit.
        assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &lowered) }, 0);
        struct Restore(libc::rlimit);
        impl Drop for Restore {
            fn drop(&mut self) {
                // SAFETY: restores the soft limit saved at the start of the test.
                unsafe {
                    libc::setrlimit(libc::RLIMIT_NOFILE, &self.0);
                }
            }
        }
        let _restore = Restore(saved);
        raise_nofile_limit();
        let mut after = saved;
        // SAFETY: getrlimit writes one rlimit for this process.
        assert_eq!(
            unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut after) },
            0
        );
        assert!(
            after.rlim_cur > low,
            "soft limit stayed at {} (hard {})",
            after.rlim_cur,
            saved.rlim_max
        );
    }
}

#[cfg(test)]
mod parity_tests {
    use super::*;

    /// Only a non-empty, index-0, single-choice response is accepted.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn choice_contract() {
        assert!(ensure_single_choice(&json!({"choices": []})).is_ok());
        assert!(ensure_single_choice(&json!({"choices": [{"delta": {}}]})).is_ok());
        assert!(ensure_single_choice(&json!({"choices": [{"index": 0}]})).is_ok());
        assert_eq!(
            ensure_single_choice(&json!({"choices": [{"index": 0}, {"index": 1}]})),
            Err(MULTIPLE_CHOICES)
        );
        assert_eq!(
            ensure_single_choice(&json!({"choices": [{"index": 1}]})),
            Err(MULTIPLE_CHOICES)
        );
    }

    /// A chat reasoning delta advances TTFT but leaves TTFOT unset.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn chat_stream_reasoning_is_ttft_only() {
        let mut state = StreamState::default();
        state
            .add_line(
                r#"data: {"choices":[{"index":0,"delta":{"reasoning_content":"think"}}]}"#,
                RequestFormat::ChatCompletions,
            )
            .unwrap();
        assert!(state.first_token_at.is_some());
        assert!(state.first_output_token_at.is_none());
        assert_eq!(state.reasoning, "think");

        state
            .add_line(
                r#"data: {"choices":[{"index":0,"delta":{"content":"Hi"}}]}"#,
                RequestFormat::ChatCompletions,
            )
            .unwrap();
        assert!(state.first_output_token_at.is_some());

        let response = state.compile(
            &GenerationRequest::new("q", 1, Some(1)),
            &[],
            UsageStyle::Chat,
        );
        assert_eq!(response.text.as_deref(), Some("Hi"));
        assert_eq!(response.reasoning_text.as_deref(), Some("think"));
    }

    /// A Responses reasoning delta advances TTFT but leaves TTFOT unset.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn responses_stream_reasoning_is_ttft_only() {
        let mut state = StreamState::default();
        state
            .add_line(
                r#"data: {"type":"response.reasoning_summary_text.delta","delta":"why"}"#,
                RequestFormat::Responses,
            )
            .unwrap();
        assert!(state.first_token_at.is_some());
        assert!(state.first_output_token_at.is_none());
        assert_eq!(state.reasoning, "why");

        state
            .add_line(
                r#"data: {"type":"response.output_text.delta","delta":"Hi"}"#,
                RequestFormat::Responses,
            )
            .unwrap();
        assert!(state.first_output_token_at.is_some());
    }

    /// Chat decoding prefers `reasoning` and falls back to `reasoning_content`.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn chat_decode_reasoning_fields() {
        let decoded = decode_chat(&json!({
            "choices": [{"index": 0, "message": {"content": "a", "reasoning": "why"}}]
        }));
        assert_eq!(decoded.reasoning.as_deref(), Some("why"));

        let decoded = decode_chat(&json!({
            "choices": [{
                "index": 0,
                "message": {"content": "a", "reasoning": "", "reasoning_content": "fallback"}
            }]
        }));
        assert_eq!(decoded.reasoning.as_deref(), Some("fallback"));
    }

    /// Responses decoding uses reasoning content parts and ignores summaries
    /// when the full reasoning is present.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn responses_decode_reasoning_prefers_content() {
        let decoded = decode_responses(&json!({
            "output": [{
                "type": "reasoning",
                "content": [{"type": "reasoning_text", "text": "full"}],
                "summary": [{"type": "summary_text", "text": "short"}]
            }]
        }));
        assert_eq!(decoded.reasoning.as_deref(), Some("full"));

        let decoded = decode_responses(&json!({
            "output": [{
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "short"}]
            }]
        }));
        assert_eq!(decoded.reasoning.as_deref(), Some("short"));
    }

    /// Responses `.done` replaces fragments only when `arguments` is present.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn responses_tool_done_arguments_semantics() {
        let mut state = StreamState::default();
        state
            .add_line(
                r#"data: {"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","call_id":"c","name":"f","arguments":""}}"#,
                RequestFormat::Responses,
            )
            .unwrap();
        state
            .add_line(
                r#"data: {"type":"response.function_call_arguments.delta","output_index":0,"delta":"{\"a\":"}"#,
                RequestFormat::Responses,
            )
            .unwrap();
        state
            .add_line(
                r#"data: {"type":"response.function_call_arguments.done","output_index":0}"#,
                RequestFormat::Responses,
            )
            .unwrap();
        assert_eq!(state.tool_calls[0].function.arguments, "{\"a\":");

        state
            .add_line(
                r#"data: {"type":"response.function_call_arguments.done","output_index":0,"arguments":""}"#,
                RequestFormat::Responses,
            )
            .unwrap();
        assert_eq!(state.tool_calls[0].function.arguments, "");

        state
            .add_line(
                r#"data: {"type":"response.function_call_arguments.done","output_index":0,"arguments":"{\"a\":1}"}"#,
                RequestFormat::Responses,
            )
            .unwrap();
        assert_eq!(state.tool_calls[0].function.arguments, "{\"a\":1}");
    }

    /// Error bodies are capped, trimmed, and escape invalid UTF-8 bytes.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn error_body_decoding() {
        assert_eq!(decode_error_body(b"  fail \n"), "fail");
        assert_eq!(decode_error_body(b"ok\xffbad"), "ok\\xffbad");
        assert_eq!(decode_error_body(&[b'a', 0xe2, 0x82]), "a");
        assert_eq!(
            decode_error_body(&vec![b'a'; ERROR_BODY_LIMIT + 20]).len(),
            ERROR_BODY_LIMIT
        );
    }

    /// Status errors keep the HTTP status text and response body.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn status_error_shape() {
        let message =
            status_error_with_body(reqwest::StatusCode::BAD_REQUEST, "http://host/v1", "boom");
        assert!(message.contains("Client error '400 Bad Request' for url 'http://host/v1'"));
        assert!(message.contains("\nResponse body: boom"));
        let message = status_error_with_body(reqwest::StatusCode::BAD_GATEWAY, "http://host", "");
        assert!(!message.contains("Response body"));
    }
}

#[cfg(test)]
mod extras_tests {
    use super::*;

    fn map(value: Value) -> Map<String, Value> {
        value.as_object().cloned().unwrap_or_default()
    }

    /// User route paths strip exactly one leading slash; defaults remain.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn api_routes_strip_one_leading_slash() {
        let args: OpenaiHttpBackendArgs = serde_json::from_value(json!({
            "target": "http://localhost:8000",
            "api_routes": {
                "/health": "//ready",
                "/v1/chat/completions": "custom/chat"
            }
        }))
        .expect("deserialize");
        assert_eq!(args.api_routes["/health"], "/ready");
        assert_eq!(args.api_routes["/v1/chat/completions"], "custom/chat");
        assert_eq!(args.api_routes["/v1/models"], "v1/models");
    }

    /// Extras body merges before generated messages; content extras reach parts.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn extras_body_merges_before_messages_and_content_applies() {
        let extras = GenerationRequestArguments {
            body: Some(map(json!({
                "temperature": 0.5,
                "messages": [{"role": "user", "content": "extra"}]
            }))),
            content: Some(map(json!({"cache_control": {"type": "ephemeral"}}))),
            ..Default::default()
        };
        let args = OpenaiHttpBackendArgs {
            model: "m".into(),
            stream: false,
            extras: Some(extras),
            ..Default::default()
        };
        let request = GenerationRequest::new("next", 1, Some(4));
        let body = build_chat_body(&args, &request, &[]);
        assert_eq!(body["temperature"], json!(0.5));
        assert_eq!(body["messages"][0]["content"][0]["text"], json!("next"));
        assert_eq!(
            body["messages"][0]["content"][0]["cache_control"]["type"],
            json!("ephemeral")
        );
        assert_eq!(body["max_completion_tokens"], json!(4));
    }

    /// Tool-call turns strip length caps even when extras add them.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn extras_cannot_add_caps_to_tool_turns() {
        let extras = GenerationRequestArguments {
            body: Some(map(json!({"max_tokens": 9, "stop": ["x"]}))),
            ..Default::default()
        };
        let args = OpenaiHttpBackendArgs {
            model: "m".into(),
            stream: false,
            max_tokens: Some(9),
            extras: Some(extras),
            ..Default::default()
        };
        let mut request = GenerationRequest::new("ask", 1, Some(8));
        request.turn_type = TurnType::ClientToolCall;
        request.tools = Some(guidellm_schemas::default_synthetic_tools());
        let body = build_chat_body(&args, &request, &[]);
        assert!(body.get("max_tokens").is_none());
        assert!(body.get("max_completion_tokens").is_none());
        assert!(body.get("stop").is_none());
    }

    /// `request_args` records applied extras and never the bearer token.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn request_args_record_extras_without_bearer() {
        let prepared = PreparedRequest {
            body: json!({"model": "m"}),
            stream: true,
            method: Some("PUT".into()),
            headers: Some(map(json!({"x-extra": "1"}))),
            params: Some(map(json!({"probe": "1"}))),
            files: None,
            content: None,
        };
        let value: Value =
            serde_json::from_str(&encode_request_args(&prepared)).expect("request args");
        assert_eq!(value["method"], json!("PUT"));
        assert_eq!(value["headers"]["x-extra"], json!("1"));
        assert_eq!(value["params"]["probe"], json!("1"));
        assert_eq!(value["body"]["model"], json!("m"));
        assert!(value["files"].is_null());
        assert!(value["content"].is_null());
    }
}
