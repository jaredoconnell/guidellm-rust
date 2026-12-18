//! `openai_http` backend: chat + text completions with cancel-safe usage.

use std::collections::BTreeMap;
use std::future::Future;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use base64::{engine::general_purpose::STANDARD, Engine as _};
use futures::StreamExt;
use guidellm_config::{OpenaiHttpBackendArgs, RequestFormat, BLANK};
use guidellm_schemas::{
    AudioCapture, AudioMetadata, CaptureMode, CapturedChatAudio, CapturedChunk, CapturedEvent,
    GenerationRequest, GenerationRequestArguments, GenerationResponse, OutputMetricPolicy,
    RequestInfo, RequestStatus, ToolCall, ToolCallFunction, ToolResultMessage, TurnType,
    UsageMetrics, DEFAULT_SYNTHETIC_TOOL_RESPONSE, TOOL_CALL_MISSING_STOP,
};
use reqwest::header::{HeaderMap, HeaderName, HeaderValue, AUTHORIZATION};
use reqwest::Client;
use serde::Serialize;
use serde_json::{json, Map, Value};
use tracing::{debug, info, warn};

use crate::formats::{
    build_audio_transcription_body, build_embeddings_body, build_pooling_body,
    build_responses_body, decode_audio, decode_embeddings, decode_pooling, decode_responses,
    responses_sse_line, AudioUpload, UsageStyle,
};
use crate::{Backend, BackendError, HistoryMessage, ResolveOutcome};

fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Convert a configured timeout without panicking.
///
/// Python/httpx treat non-positive timeouts as immediate, while values beyond
/// `Duration`'s representable range behave as "never" in practice. Both map to
/// Tokio/reqwest-compatible durations here instead of rejecting the config.
fn timeout_duration(seconds: f64) -> Duration {
    if seconds <= 0.0 {
        Duration::ZERO
    } else {
        Duration::try_from_secs_f64(seconds).unwrap_or(Duration::MAX)
    }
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
///
/// Each chunk is truncated to the remaining limit so an oversized body is not
/// copied in full. A read failure is logged and ends the best-effort read.
async fn read_error_body(resp: &mut reqwest::Response) -> String {
    let mut raw = Vec::with_capacity(ERROR_BODY_LIMIT);
    while raw.len() < ERROR_BODY_LIMIT {
        match resp.chunk().await {
            Ok(Some(chunk)) => {
                let remaining = ERROR_BODY_LIMIT - raw.len();
                raw.extend_from_slice(&chunk[..chunk.len().min(remaining)]);
            }
            Ok(None) => break,
            Err(err) => {
                debug!(error = %err, "error response body read failed");
                break;
            }
        }
    }
    decode_error_body(&raw)
}

/// Race `operation` against `cancel`, preferring cancellation when both are
/// ready. Returns `None` once the token fires.
async fn until_cancelled<F>(
    cancel: &tokio_util::sync::CancellationToken,
    operation: F,
) -> Option<F::Output>
where
    F: Future,
{
    tokio::select! {
        biased;
        _ = cancel.cancelled() => None,
        output = operation => Some(output),
    }
}

/// Outcome of sending a request while racing cancellation.
enum Sent {
    Response(reqwest::Response),
    Cancelled,
}

/// Send `req`, returning `Cancelled` instead of waiting when the token fires.
async fn send_with_cancel(
    req: reqwest::RequestBuilder,
    cancel: &tokio_util::sync::CancellationToken,
) -> Result<Sent, BackendError> {
    match until_cancelled(cancel, req.send()).await {
        None => Ok(Sent::Cancelled),
        Some(response) => Ok(Sent::Response(response.map_err(|e| http_error(&e))?)),
    }
}

/// Non-success handling shared by streaming and non-streaming responses.
enum StatusCheck {
    Success,
    Error(String),
    Cancelled,
}

/// Classify `resp`; for a non-success status, read the (truncated) body while
/// honoring cancellation.
async fn check_status(
    resp: &mut reqwest::Response,
    cancel: &tokio_util::sync::CancellationToken,
    url: &str,
) -> StatusCheck {
    let status = resp.status();
    if status.is_success() {
        return StatusCheck::Success;
    }
    let body = match until_cancelled(cancel, read_error_body(resp)).await {
        None => return StatusCheck::Cancelled,
        Some(body) => body,
    };
    StatusCheck::Error(status_error_with_body(status, url, &body))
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResponseMode {
    Json,
    RawBody,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamMode {
    Lines,
    RawBytes,
}

/// Endpoint-independent audio hints captured once per request.
#[derive(Debug, Clone, Default)]
struct AudioRequestContext {
    sample_rate_hint: Option<u32>,
    channels_hint: Option<u32>,
    requested_format: String,
    stream_format: Option<String>,
    audio_requested: bool,
    speech: bool,
}

impl AudioRequestContext {
    fn capture(&self, mode: CaptureMode, streaming: bool) -> AudioCapture {
        AudioCapture {
            mode,
            sample_rate_hint: self.sample_rate_hint,
            channels_hint: self.channels_hint,
            requested_format: if self.requested_format.is_empty() {
                "wav".into()
            } else {
                self.requested_format.clone()
            },
            stream_format: self.stream_format.clone(),
            audio_requested: self.audio_requested,
            streaming,
            speech: self.speech,
        }
    }
}

struct PreparedRequest {
    body: Value,
    stream: bool,
    method: Option<String>,
    headers: Option<Map<String, Value>>,
    params: Option<Map<String, Value>>,
    files: Option<Map<String, Value>>,
    /// Audio file for transcription/translation multipart requests. Replaces
    /// any `extras.files`, matching upstream's audio handler.
    audio_file: Option<AudioUpload>,
    content: Option<Map<String, Value>>,
    response_mode: ResponseMode,
    stream_mode: StreamMode,
    output_policy: OutputMetricPolicy,
    audio: AudioRequestContext,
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
        let extras = self.args.extras.as_ref();
        let format = self.args.request_format;
        let mut files = extras.and_then(|extras| extras.files.clone());
        let mut audio_file = None;
        let (body, mut stream, response_mode, stream_mode, output_policy, audio) = match format {
            RequestFormat::AudioSpeech => {
                let (body, stream, audio) = self.build_speech_body(request)?;
                let stream_mode = if audio.stream_format.as_deref() == Some("audio") {
                    StreamMode::RawBytes
                } else {
                    StreamMode::Lines
                };
                (
                    body,
                    stream,
                    ResponseMode::RawBody,
                    stream_mode,
                    OutputMetricPolicy::ServerOnly,
                    audio,
                )
            }
            RequestFormat::AudioTranscriptions | RequestFormat::AudioTranslations => {
                let (body, upload) = build_audio_transcription_body(&self.args, request, history)?;
                // Upstream's audio handler replaces the whole files dict, so
                // extras files cannot add a second upload.
                files = None;
                audio_file = Some(upload);
                (
                    body,
                    self.args.stream,
                    ResponseMode::Json,
                    StreamMode::Lines,
                    OutputMetricPolicy::AllowRequestFallback,
                    AudioRequestContext::default(),
                )
            }
            _ => {
                let (body, stream) = self.build_body(request, history)?;
                let audio = AudioRequestContext {
                    sample_rate_hint: self.args.audio_output_sample_rate,
                    channels_hint: self.args.audio_output_channels,
                    requested_format: body
                        .pointer("/audio/format")
                        .and_then(Value::as_str)
                        .unwrap_or("wav")
                        .to_string(),
                    stream_format: None,
                    audio_requested: body
                        .get("modalities")
                        .and_then(Value::as_array)
                        .is_some_and(|items| {
                            items.iter().any(|item| item.as_str() == Some("audio"))
                        }),
                    speech: false,
                };
                (
                    body,
                    stream,
                    ResponseMode::Json,
                    StreamMode::Lines,
                    OutputMetricPolicy::AllowRequestFallback,
                    audio,
                )
            }
        };
        if let Some(extra_stream) = extras.and_then(|extras| extras.stream) {
            stream = extra_stream;
        }
        Ok(PreparedRequest {
            body,
            stream,
            method: extras.and_then(|extras| extras.method.clone()),
            headers: extras.and_then(|extras| extras.headers.clone()),
            params: extras.and_then(|extras| extras.params.clone()),
            files,
            audio_file,
            content: extras.and_then(|extras| extras.content.clone()),
            response_mode,
            stream_mode,
            output_policy,
            audio,
        })
    }

    /// Build the `/v1/audio/speech` body plus its streaming mode and audio hints.
    fn build_speech_body(
        &self,
        request: &GenerationRequest,
    ) -> Result<(Value, bool, AudioRequestContext), BackendError> {
        if request.turn_type != TurnType::Standard {
            return Err(BackendError::Other(
                "SpeechRequestHandler does not support multiturn".into(),
            ));
        }

        let mut body = Map::new();
        if !self.args.model.is_empty() {
            body.insert("model".into(), json!(self.args.model));
        }
        let mut text_parts = Vec::new();
        if let Some(prefix) = request.prefix.as_deref().filter(|text| !text.is_empty()) {
            text_parts.push(prefix);
        }
        if let Some(text) = request.text.as_deref().filter(|text| !text.is_empty()) {
            text_parts.push(text);
        }
        if !text_parts.is_empty() {
            body.insert("input".into(), json!(text_parts.join(" ")));
        }

        let mut references = Vec::new();
        for audio in &request.audio {
            if audio.data.is_empty() {
                return Err(BackendError::Other(
                    "Reference audio must contain non-empty bytes".into(),
                ));
            }
            let format = if audio.format.is_empty() {
                "wav"
            } else {
                audio.format.as_str()
            };
            let payload = STANDARD.encode(&audio.data);
            references.push(format!("data:audio/{format};base64,{payload}"));
        }
        if let Some(reference) = references.first() {
            let value = if references.len() == 1 {
                json!(reference)
            } else {
                json!(references)
            };
            body.insert("ref_audio".into(), value);
        }

        let max_new_tokens = request.output_metrics.text_tokens.or(self.args.max_tokens);
        if let Some(tokens) = max_new_tokens {
            body.insert("max_new_tokens".into(), json!(tokens));
        }
        if let Some(ref_text) = request.ref_text.as_deref().filter(|text| !text.is_empty()) {
            body.insert("ref_text".into(), json!(ref_text));
        }

        // Extras merge last so they can override input/ref_audio/ref_text/limits.
        apply_extras_body(&mut body, self.args.extras.as_ref());

        let response_format = body
            .get("response_format")
            .and_then(Value::as_str)
            .unwrap_or("wav")
            .to_string();
        let stream_format = body
            .get("stream_format")
            .and_then(Value::as_str)
            .map(str::to_string);
        let mut stream = false;
        match stream_format.as_deref() {
            Some("audio") => stream = true,
            Some("sse") => {
                stream = true;
                body.insert("stream".into(), json!(true));
            }
            _ => {
                if let Some(explicit) = body.get("stream").and_then(Value::as_bool) {
                    stream = explicit;
                } else if self.args.stream {
                    stream = true;
                    body.insert("stream".into(), json!(true));
                }
            }
        }

        let audio = AudioRequestContext {
            sample_rate_hint: self.args.audio_output_sample_rate,
            channels_hint: self.args.audio_output_channels,
            requested_format: response_format,
            stream_format,
            audio_requested: false,
            speech: true,
        };
        Ok((Value::Object(body), stream, audio))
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
            RequestFormat::AudioTranscriptions
            | RequestFormat::AudioTranslations
            | RequestFormat::AudioSpeech => Err(BackendError::UnsupportedFormat(
                "audio request formats are dispatched by prepare_request".into(),
            )),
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

/// Borrowed mirror of the fields recorded in `request_args`. Declaration order
/// is alphabetical so direct serialization matches the sorted `serde_json::Map`
/// ordering the previous `json!` construction produced.
#[derive(Serialize)]
struct RecordedRequest<'a> {
    body: &'a Value,
    content: Option<&'a Map<String, Value>>,
    files: Option<RecordedFiles<'a>>,
    headers: Option<&'a Map<String, Value>>,
    method: Option<&'a str>,
    params: Option<&'a Map<String, Value>>,
    stream: bool,
}

/// Either the user's `extras.files` map or the audio upload tuple, which Python
/// records as `{"file": [name, base64, content_type]}`.
#[derive(Serialize)]
#[serde(untagged)]
enum RecordedFiles<'a> {
    Extras(&'a Map<String, Value>),
    Audio(AudioFileRecord<'a>),
}

#[derive(Serialize)]
struct AudioFileRecord<'a> {
    file: (&'a str, String, Option<&'a str>),
}

/// Serialize the outbound request shape for `GenerativeRequestStats.request_args`
/// (Python-compatible wire record of what was sent, for report round-tripping).
fn encode_request_args(prepared: &PreparedRequest) -> String {
    let files = match &prepared.audio_file {
        // Python serializes bytes as base64 (`ser_json_bytes="base64"`) and a
        // files tuple as a JSON array.
        Some(upload) => Some(RecordedFiles::Audio(AudioFileRecord {
            file: (
                upload.file_name.as_str(),
                STANDARD.encode(&upload.data),
                upload.content_type.as_deref(),
            ),
        })),
        None => prepared.files.as_ref().map(RecordedFiles::Extras),
    };
    let recorded = RecordedRequest {
        body: &prepared.body,
        content: prepared.content.as_ref(),
        files,
        headers: prepared.headers.as_ref(),
        method: prepared.method.as_deref(),
        params: prepared.params.as_ref(),
        stream: prepared.stream,
    };
    serde_json::to_string(&recorded).unwrap_or_else(|err| {
        warn!(error = %err, "failed to serialize request args");
        "{}".into()
    })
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

/// Build a multipart form from the JSON body, `files` entries, and an optional
/// audio upload.
async fn build_multipart(
    body: &Value,
    files: Option<&Map<String, Value>>,
    audio_file: Option<&AudioUpload>,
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
    if let Some(files) = files {
        for (key, value) in files {
            match value {
                Value::String(text) => {
                    form = form.text(key.clone(), text.clone());
                }
                Value::Object(spec) => {
                    if let Some(path) = spec.get("path").and_then(Value::as_str) {
                        let bytes = tokio::fs::read(path)
                            .await
                            .map_err(|e| BackendError::Other(format!("read file '{path}': {e}")))?;
                        let file_name = spec
                            .get("file_name")
                            .and_then(Value::as_str)
                            .unwrap_or(path)
                            .to_string();
                        let mut part = reqwest::multipart::Part::bytes(bytes).file_name(file_name);
                        if let Some(content_type) = spec.get("content_type").and_then(Value::as_str)
                        {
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
    }
    if let Some(upload) = audio_file {
        let mut part = reqwest::multipart::Part::bytes(upload.data.to_vec())
            .file_name(upload.file_name.clone());
        if let Some(content_type) = &upload.content_type {
            part = part
                .mime_str(content_type)
                .map_err(|e| BackendError::Other(format!("invalid audio content type: {e}")))?;
        }
        form = form.part("file", part);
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
/// User content for chat: text parts plus any `input_audio` parts.
fn chat_user_content(
    text: Option<&str>,
    audio: &[guidellm_schemas::AudioInput],
    extras: Option<&Map<String, Value>>,
) -> Option<Value> {
    let text = text.filter(|text| !text.is_empty());
    if audio.is_empty() {
        return text.map(|text| text_content_parts(text, extras));
    }
    let mut parts = Vec::new();
    if let Some(text) = text {
        if let Value::Array(text_parts) = text_content_parts(text, extras) {
            parts.extend(text_parts);
        }
    }
    for item in audio {
        let payload = STANDARD.encode(&item.data);
        let format = if item.format.is_empty() {
            "wav"
        } else {
            item.format.as_str()
        };
        parts.push(json!({
            "type": "input_audio",
            "input_audio": {"data": payload, "format": format},
        }));
    }
    Some(Value::Array(parts))
}

/// Fields shared by every chat/completions body: model, stream, and (while
/// streaming) the usage options both formats request.
fn completion_body_base(args: &OpenaiHttpBackendArgs) -> Map<String, Value> {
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
    body
}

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
        if let Some(content) =
            chat_user_content(request.text.as_deref(), &request.audio, content_extras)
        {
            messages.push(json!({
                "role": "user",
                "content": content,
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

    let mut body = completion_body_base(args);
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

    let mut body = completion_body_base(args);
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

/// Human-readable message from a streamed `error` object or string.
fn stream_error_message(error: &Value) -> String {
    error
        .get("message")
        .and_then(Value::as_str)
        .or_else(|| error.as_str())
        .map(str::to_string)
        .unwrap_or_else(|| error.to_string())
}

/// Token/request arrival timings produced by a streaming decoder.
#[derive(Clone, Copy, Default)]
struct StreamTimings {
    first_token_iteration: Option<f64>,
    first_output_token_iteration: Option<f64>,
    last_token_iteration: Option<f64>,
    token_iterations: u64,
    request_iterations: u64,
    first_request_iteration: Option<f64>,
    last_request_iteration: Option<f64>,
}

/// Terminal result of a streaming decoder, before `RequestInfo` is filled in.
struct StreamResult {
    response: GenerationResponse,
    status: RequestStatus,
    error: Option<String>,
    timings: StreamTimings,
}

impl StreamResult {
    /// A result with no token timings (raw-byte and speech streams).
    fn without_token_timings(
        response: GenerationResponse,
        status: RequestStatus,
        error: Option<String>,
        timings: StreamTimings,
    ) -> Self {
        Self {
            response,
            status,
            error,
            timings,
        }
    }
}

/// Upper bound for a single SSE line, including an unterminated tail.
///
/// Legitimate chat/audio events are orders of magnitude smaller; the bound
/// only keeps a misbehaving backend from growing the line buffer without end.
const MAX_SSE_LINE_BYTES: usize = 64 * 1024 * 1024;

/// Why [`SseLineBuffer::next_line`] could not return a line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SseLineError {
    /// The complete line was not valid UTF-8.
    InvalidUtf8,
    /// The line exceeded [`SseLineBuffer::max_line_bytes`].
    TooLarge,
}

fn sse_line_too_large_message() -> String {
    format!("SSE line exceeded the {MAX_SSE_LINE_BYTES}-byte limit")
}

/// Incremental newline-delimited byte buffer for SSE responses.
///
/// Bytes are decoded only once a complete `\n`-terminated line is available,
/// so multi-byte UTF-8 characters split across network chunks stay intact.
/// The scan cursor is preserved across chunks, and the unterminated line is
/// capped so an endless event cannot exhaust memory.
struct SseLineBuffer {
    buf: Vec<u8>,
    /// Offset of the first byte not yet returned as part of a line.
    start: usize,
    /// Offset up to which `buf` has been searched without finding `\n`.
    scanned: usize,
    max_line_bytes: usize,
}

impl SseLineBuffer {
    fn with_limit(max_line_bytes: usize) -> Self {
        Self {
            buf: Vec::new(),
            start: 0,
            scanned: 0,
            max_line_bytes,
        }
    }

    fn push(&mut self, chunk: &[u8]) {
        if self.start > 0 {
            self.buf.drain(..self.start);
            self.scanned -= self.start;
            self.start = 0;
        }
        self.buf.extend_from_slice(chunk);
    }

    /// Return the next complete line, excluding the trailing `\n`.
    fn next_line(&mut self) -> Result<Option<&str>, SseLineError> {
        if let Some(offset) = self.buf[self.scanned..]
            .iter()
            .position(|byte| *byte == b'\n')
        {
            let line_start = self.start;
            let line_end = self.scanned + offset;
            if line_end - line_start > self.max_line_bytes {
                return Err(SseLineError::TooLarge);
            }
            let line = std::str::from_utf8(&self.buf[line_start..line_end])
                .map_err(|_| SseLineError::InvalidUtf8)?;
            self.start = line_end + 1;
            self.scanned = self.start;
            return Ok(Some(line));
        }
        self.scanned = self.buf.len();
        if self.buf.len() - self.start > self.max_line_bytes {
            return Err(SseLineError::TooLarge);
        }
        Ok(None)
    }

    /// Bytes remaining after the last complete line (no trailing `\n`).
    fn tail(&self) -> &[u8] {
        &self.buf[self.start..]
    }
}

impl StreamState {
    fn timing_snapshot(&self) -> StreamTimings {
        StreamTimings {
            first_token_iteration: self.first_token_at,
            first_output_token_iteration: self.first_output_token_at,
            last_token_iteration: self.last_token_at,
            token_iterations: self.token_iterations,
            request_iterations: self.request_iterations,
            first_request_iteration: self.first_request_iteration,
            last_request_iteration: self.last_request_iteration,
        }
    }
}

/// Accumulates a streamed response (SSE lines) into text, tool calls, usage,
/// and token-arrival timings, so a cancelled stream can still be compiled
/// into a partial [`GenerationResponse`].
#[derive(Default)]
struct StreamState {
    text: String,
    /// A transcript event carried a text field (even when empty), so an empty
    /// buffer still means "empty transcription", not "no text".
    text_seen: bool,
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
    /// Cheap audio capture for deferred finalization.
    audio_events: Vec<CapturedEvent>,
    /// Arrival timestamp of the chunk currently being processed.
    arrival_s: f64,
    audio_requested: bool,
    /// A terminal SSE event (`[DONE]`, `finish_reason`, or a Responses
    /// `response.completed`/`failed`/`incomplete`) has been observed.
    stream_done: bool,
    /// Failure carried by a terminal event, or a protocol violation.
    terminal_error: Option<String>,
    request_iterations: u64,
    first_request_iteration: Option<f64>,
    last_request_iteration: Option<f64>,
}

impl StreamState {
    /// Compile text/tool output and attach any cheap audio capture.
    ///
    /// The optional error is a metric/usage contract failure raised while
    /// compiling; callers decide whether it overrides their current status.
    fn into_response(
        mut self,
        request: &GenerationRequest,
        history: &[HistoryMessage],
        usage_style: UsageStyle,
        audio: &AudioRequestContext,
        policy: OutputMetricPolicy,
    ) -> (GenerationResponse, Option<String>) {
        // Capture events before compiling so a compilation failure still keeps
        // the audio alongside the partial response.
        let audio_requested = self.audio_requested;
        let events = std::mem::take(&mut self.audio_events);
        let (mut response, error) = match self.compile(request, history, usage_style) {
            Ok(response) => (response, None),
            Err(message) => (GenerationResponse::default(), Some(message)),
        };
        response.output_policy = policy;
        if !events.is_empty() || audio_requested {
            response.audio_capture = Some(audio.capture(CaptureMode::Sse { events }, true));
        }
        (response, error)
    }

    /// Process one SSE `data:` line. Returns `Ok(true)` once the stream is done
    /// (`[DONE]` sentinel for chat/completions, or the Responses step `done`
    /// flag), and `Err` when the response violates the completion contract.
    fn add_line(&mut self, line: &str, format: RequestFormat) -> Result<bool, &'static str> {
        if format == RequestFormat::Responses {
            return Ok(self.add_responses_line(line));
        }
        let is_chat = matches!(
            format,
            RequestFormat::ChatCompletions
                | RequestFormat::Pooling
                | RequestFormat::AudioTranscriptions
                | RequestFormat::AudioTranslations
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
            self.stream_done = true;
            if is_chat && (self.audio_requested || !self.audio_events.is_empty()) {
                self.audio_events.push(CapturedEvent::ChatDone);
            }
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

        // OpenAI transcription/translation streaming uses `transcript.text.*`
        // events rather than chat `choices`. Servers that return chat-shaped
        // chunks for the audio endpoints still fall through below.
        if matches!(
            format,
            RequestFormat::AudioTranscriptions | RequestFormat::AudioTranslations
        ) {
            if let Some(kind) = chunk.get("type").and_then(Value::as_str) {
                if kind.starts_with("transcript.text.") {
                    return Ok(self.add_transcript_event(kind, &chunk));
                }
            }
            if let Some(error) = chunk.get("error").filter(|value| !value.is_null()) {
                self.terminal_error = Some(format!(
                    "Streaming transcription response returned an error: {}",
                    stream_error_message(error)
                ));
                self.stream_done = true;
                return Ok(true);
            }
        }

        // Some servers omit the `[DONE]` sentinel but still send a
        // `finish_reason`; treat either as a terminal event.
        if matches!(
            format,
            RequestFormat::ChatCompletions
                | RequestFormat::Completions
                | RequestFormat::AudioTranscriptions
                | RequestFormat::AudioTranslations
        ) && chunk
            .pointer("/choices/0/finish_reason")
            .is_some_and(|value| !value.is_null())
        {
            self.stream_done = true;
        }

        let audio_chat = format == RequestFormat::ChatCompletions;
        let choice_index = chunk
            .pointer("/choices/0/index")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let audio_metadata = audio_chat
            .then(|| chunk.pointer("/choices/0/audio_metadata"))
            .flatten()
            .and_then(parse_audio_metadata);
        if audio_chat {
            if let Some(finish) = chunk.pointer("/choices/0/finish_reason") {
                if !finish.is_null() && (self.audio_requested || !self.audio_events.is_empty()) {
                    self.audio_events.push(CapturedEvent::ChatChoiceFinished);
                }
            }
        }

        let mut content = if is_chat {
            chunk
                .pointer("/choices/0/delta/content")
                .and_then(|v| v.as_str())
                .map(str::to_string)
        } else {
            chunk
                .pointer("/choices/0/text")
                .and_then(|v| v.as_str())
                .map(str::to_string)
        };

        if audio_chat {
            let modality_audio = chunk.get("modality").and_then(Value::as_str) == Some("audio");
            if modality_audio {
                if let Some(audio) = content.take() {
                    if !audio.is_empty() {
                        self.audio_requested = true;
                        self.audio_events.push(CapturedEvent::ChatAudio {
                            arrival_s: self.arrival_s,
                            choice_index,
                            data_base64: Some(audio),
                            audio: None,
                            metadata: audio_metadata.clone(),
                            malformed: None,
                        });
                    }
                }
            }
            if let Some(audio) = chunk
                .pointer("/choices/0/delta/audio")
                .and_then(Value::as_object)
            {
                let data = audio
                    .get("data")
                    .and_then(Value::as_str)
                    .filter(|data| !data.is_empty())
                    .map(str::to_string);
                let captured = CapturedChatAudio {
                    id: audio.get("id").and_then(Value::as_str).map(str::to_string),
                    transcript: audio
                        .get("transcript")
                        .and_then(Value::as_str)
                        .filter(|text| !text.is_empty())
                        .map(str::to_string),
                    expires_at: audio.get("expires_at").and_then(Value::as_f64),
                    format: audio
                        .get("format")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                };
                if data.is_some()
                    || captured.id.is_some()
                    || captured.transcript.is_some()
                    || captured.expires_at.is_some()
                {
                    self.audio_requested = true;
                    self.audio_events.push(CapturedEvent::ChatAudio {
                        arrival_s: self.arrival_s,
                        choice_index,
                        data_base64: data,
                        audio: Some(captured),
                        metadata: audio_metadata.clone(),
                        malformed: None,
                    });
                }
            }
        }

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
        if step.done {
            self.stream_done = true;
        }
        if let Some(error) = step.error {
            self.terminal_error = Some(error);
            return true;
        }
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

    /// Apply one OpenAI `transcript.text.*` event. Returns `true` once the
    /// stream is terminal.
    fn add_transcript_event(&mut self, kind: &str, chunk: &Value) -> bool {
        match kind {
            "transcript.text.delta" => {
                self.text_seen = true;
                if let Some(delta) = chunk.get("delta").and_then(Value::as_str) {
                    if !delta.is_empty() {
                        self.note_token();
                        self.text.push_str(delta);
                    }
                }
                false
            }
            "transcript.text.done" => {
                self.text_seen = true;
                if let Some(text) = chunk.get("text").and_then(Value::as_str) {
                    // The done event carries the authoritative full text. If no
                    // deltas arrived, count it as the first output token.
                    if self.text.is_empty() && !text.is_empty() {
                        self.note_token();
                    }
                    self.text.clear();
                    self.text.push_str(text);
                }
                self.stream_done = true;
                true
            }
            "transcript.text.segment" => false,
            kind if kind.ends_with(".error") || kind == "error" => {
                let message = chunk
                    .get("error")
                    .filter(|value| !value.is_null())
                    .map(stream_error_message)
                    .or_else(|| {
                        chunk
                            .get("message")
                            .and_then(Value::as_str)
                            .map(str::to_string)
                    })
                    .unwrap_or_else(|| "unknown error".into());
                self.terminal_error = Some(format!(
                    "Streaming transcription response returned an error: {message}"
                ));
                self.stream_done = true;
                true
            }
            _ => false,
        }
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
    /// from accumulated stream state. Consumes the accumulator so text, tool
    /// calls, usage, and metrics move into the response instead of cloning.
    fn compile(
        self,
        request: &GenerationRequest,
        history: &[HistoryMessage],
        usage_style: UsageStyle,
    ) -> Result<GenerationResponse, String> {
        let text = if self.text.is_empty() && !self.text_seen {
            None
        } else {
            Some(self.text)
        };
        let tool_calls = if self.tool_calls.is_empty() {
            None
        } else {
            Some(self.tool_calls)
        };
        let reasoning = if self.reasoning.is_empty() {
            None
        } else {
            Some(self.reasoning)
        };
        let decoded = crate::formats::Decoded {
            text,
            reasoning,
            tool_calls,
            response_id: self.response_id,
            usage: self.usage,
            response_metrics: self.response_metrics,
            usage_style,
            audio_events: Vec::new(),
        };
        finish_response(request, history, decoded)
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

enum SpeechEvent {
    Delta {
        audio_base64: String,
        format: Option<String>,
        sample_rate: Option<u32>,
        channels: Option<u32>,
    },
    Done {
        usage: Option<Value>,
        duration: Option<f64>,
    },
    DoneMarker,
}

/// Parse one speech SSE `data:` line. Non-data/blank lines yield `None`.
fn speech_sse_event(line: &str) -> Result<Option<SpeechEvent>, String> {
    let line = line.trim();
    if line.is_empty() || !line.starts_with("data:") {
        return Ok(None);
    }
    let payload = line.trim_start_matches("data:").trim();
    if payload == "[DONE]" {
        return Ok(Some(SpeechEvent::DoneMarker));
    }
    let data: Value = serde_json::from_str(payload)
        .map_err(|err| format!("invalid speech SSE payload: {err}"))?;
    match data.get("type").and_then(Value::as_str) {
        Some("speech.audio.delta") => {
            let audio = data.get("audio").and_then(Value::as_str).ok_or_else(|| {
                "[UNUSABLE_BACKEND_RESPONSE] speech audio delta missing base64 'audio'".to_string()
            })?;
            if audio.is_empty() {
                return Ok(None);
            }
            Ok(Some(SpeechEvent::Delta {
                audio_base64: audio.to_string(),
                format: data
                    .get("response_format")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                sample_rate: data
                    .get("sample_rate")
                    .and_then(Value::as_u64)
                    .and_then(|rate| u32::try_from(rate).ok()),
                channels: data
                    .get("channels")
                    .and_then(Value::as_u64)
                    .and_then(|channels| u32::try_from(channels).ok()),
            }))
        }
        Some("speech.audio.done") => Ok(Some(SpeechEvent::Done {
            usage: data.get("usage").filter(|usage| !usage.is_null()).cloned(),
            duration: data
                .get("duration")
                .and_then(Value::as_f64)
                .filter(|duration| duration.is_finite() && *duration >= 0.0),
        })),
        Some("speech.audio.error") => Err(format!(
            "Streaming speech response returned an error: {}",
            data.get("error")
                .map(Value::to_string)
                .unwrap_or_else(|| "unknown".into())
        )),
        _ => {
            if let Some(error) = data.get("error").filter(|error| !error.is_null()) {
                let message = error
                    .get("message")
                    .and_then(Value::as_str)
                    .or_else(|| error.as_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| error.to_string());
                return Err(format!("Streaming response returned an error: {message}"));
            }
            Ok(None)
        }
    }
}

fn speech_stream_usage(
    usage: Option<&Value>,
    duration: Option<f64>,
    audio_bytes: Option<usize>,
) -> (UsageMetrics, UsageMetrics) {
    let mut input = UsageMetrics::default();
    let mut output = UsageMetrics {
        audio_bytes: audio_bytes.map(|bytes| bytes as u64),
        ..Default::default()
    };
    if let Some(usage) = usage {
        if let Some(details) = usage.get("input_token_details") {
            input.text_tokens = details.get("text_tokens").and_then(Value::as_u64);
            input.audio_tokens = details.get("audio_tokens").and_then(Value::as_u64);
        }
        output.audio_tokens = usage.get("output_tokens").and_then(Value::as_u64);
    }
    output.audio_seconds = duration;
    (input, output)
}

fn lower_headers(headers: &HeaderMap) -> BTreeMap<String, String> {
    headers
        .iter()
        .filter_map(|(name, value)| {
            value
                .to_str()
                .ok()
                .map(|value| (name.as_str().to_ascii_lowercase(), value.to_string()))
        })
        .collect()
}

fn header_u64(headers: &BTreeMap<String, String>, name: &str) -> Option<u64> {
    headers.get(name)?.trim().parse().ok()
}

fn header_f64(headers: &BTreeMap<String, String>, name: &str) -> Option<f64> {
    let value = headers.get(name)?.trim().parse::<f64>().ok()?;
    value.is_finite().then_some(value)
}

/// Measured usage from vLLM-Omni speech response headers.
fn speech_usage_from_headers(
    headers: &BTreeMap<String, String>,
    body_len: usize,
) -> (UsageMetrics, UsageMetrics) {
    let input = UsageMetrics {
        text_tokens: header_u64(headers, "x-vllm-omni-input-text-tokens"),
        audio_tokens: header_u64(headers, "x-vllm-omni-input-audio-tokens"),
        ..Default::default()
    };
    let output = UsageMetrics {
        audio_tokens: header_u64(headers, "x-vllm-omni-output-tokens"),
        audio_seconds: header_f64(headers, "x-audio-duration-seconds"),
        audio_bytes: Some(body_len as u64),
        ..Default::default()
    };
    (input, output)
}

/// Parse chat `choice.audio_metadata`; invalid fields stay unknown.
fn parse_audio_metadata(value: &Value) -> Option<AudioMetadata> {
    let map = value.as_object()?;
    Some(AudioMetadata {
        format: map
            .get("format")
            .and_then(Value::as_str)
            .filter(|format| !format.is_empty())
            .map(str::to_string),
        sample_rate_hz: map
            .get("sample_rate_hz")
            .and_then(Value::as_u64)
            .and_then(|rate| u32::try_from(rate).ok())
            .filter(|rate| *rate > 0),
        frame_count: map.get("frame_count").and_then(Value::as_u64),
        channels: map
            .get("channels")
            .and_then(Value::as_u64)
            .and_then(|channels| u32::try_from(channels).ok())
            .filter(|channels| *channels > 0),
    })
}

/// Decode a non-streamed `/v1/chat/completions` JSON response.
fn decode_chat(data: &Value) -> crate::formats::Decoded {
    let choice = data.pointer("/choices/0");
    let message = choice.and_then(|choice| choice.get("message"));
    let mut text_parts = Vec::new();
    if let Some(content) = message.and_then(|message| message.get("content")) {
        match content {
            Value::String(text) => {
                if !text.is_empty() {
                    text_parts.push(text.clone());
                }
            }
            Value::Array(parts) => {
                for part in parts {
                    if part.get("type").and_then(Value::as_str) == Some("text") {
                        if let Some(text) = part.get("text").and_then(Value::as_str) {
                            if !text.is_empty() {
                                text_parts.push(text.to_string());
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let text = {
        let joined = text_parts.join("");
        (!joined.is_empty()).then_some(joined)
    };

    let mut audio_events = Vec::new();
    if let Some(audio) = message.and_then(|message| message.get("audio")) {
        let metadata = choice
            .and_then(|choice| choice.get("audio_metadata"))
            .and_then(parse_audio_metadata);
        match audio {
            Value::Object(map) => {
                let data = map
                    .get("data")
                    .and_then(Value::as_str)
                    .filter(|data| !data.is_empty());
                let captured = CapturedChatAudio {
                    id: map.get("id").and_then(Value::as_str).map(str::to_string),
                    transcript: map
                        .get("transcript")
                        .and_then(Value::as_str)
                        .filter(|text| !text.is_empty())
                        .map(str::to_string),
                    expires_at: map.get("expires_at").and_then(Value::as_f64),
                    format: map
                        .get("format")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                };
                let malformed = if data.is_none() {
                    Some(
                        "[UNUSABLE_BACKEND_RESPONSE] message.audio present but missing a non-empty string 'data' field"
                            .to_string(),
                    )
                } else {
                    None
                };
                audio_events.push(CapturedEvent::ChatAudio {
                    arrival_s: 0.0,
                    choice_index: choice
                        .and_then(|choice| choice.get("index"))
                        .and_then(Value::as_u64)
                        .unwrap_or(0) as u32,
                    data_base64: data.map(str::to_string),
                    audio: Some(captured),
                    metadata,
                    malformed,
                });
            }
            _ => audio_events.push(CapturedEvent::ChatAudio {
                arrival_s: 0.0,
                choice_index: 0,
                data_base64: None,
                audio: None,
                metadata,
                malformed: Some(
                    "[UNUSABLE_BACKEND_RESPONSE] message.audio present but not a dictionary object"
                        .to_string(),
                ),
            }),
        }
    }

    crate::formats::Decoded {
        text,
        reasoning: reasoning_field(message),
        tool_calls: parse_tool_calls(message.and_then(|message| message.get("tool_calls"))),
        response_id: data.get("id").and_then(|v| v.as_str()).map(str::to_string),
        usage: data.get("usage").filter(|v| !v.is_null()).cloned(),
        response_metrics: data.get("metrics").filter(|v| !v.is_null()).cloned(),
        usage_style: UsageStyle::Chat,
        audio_events,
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
        audio_events: Vec::new(),
    }
}

/// Parse a `tool_calls` JSON array, treating an empty array the same as absent.
fn parse_tool_calls(value: Option<&Value>) -> Option<Vec<ToolCall>> {
    let calls = match serde_json::from_value::<Vec<ToolCall>>(value?.clone()) {
        Ok(calls) => calls,
        Err(err) => {
            warn!(error = %err, "failed to parse tool_calls");
            return None;
        }
    };
    if calls.is_empty() {
        None
    } else {
        Some(calls)
    }
}

/// Assemble a [`GenerationResponse`] from a decoded completion, classifying
/// output tokens as tool-only vs. mixed-content-with-tools when tool calls are present.
///
/// Takes ownership of `decoded` so text, tool calls, usage, and response
/// metrics move into the response. Audio events are not part of the response
/// body and are captured by the caller.
fn finish_response(
    request: &GenerationRequest,
    history: &[HistoryMessage],
    decoded: crate::formats::Decoded,
) -> Result<GenerationResponse, String> {
    let crate::formats::Decoded {
        text,
        reasoning,
        tool_calls,
        response_id,
        usage,
        response_metrics,
        usage_style,
        ..
    } = decoded;
    let (input, mut output) = extract_metrics(usage.as_ref(), text.as_deref(), usage_style)?;
    if let Some(calls) = &tool_calls {
        output.tool_call_count = Some(calls.len() as u64);
        if text.is_none() {
            output.tool_call_tokens = output.text_tokens;
        } else {
            output.mixed_content_tool_tokens = output.text_tokens;
        }
    }
    Ok(GenerationResponse {
        request_id: Some(request.request_id.clone()),
        response_id,
        text,
        reasoning_text: reasoning,
        input_metrics: input,
        output_metrics: output,
        response_metrics,
        tool_calls,
        injected_tool_messages: injection_tool_messages(request, history),
        ..Default::default()
    })
}

/// A default response that keeps audio capture from `response`.
///
/// Compilation and validation failures discard text/usage, but captured audio
/// remains available for measurement and retention.
fn default_keeping_audio(mut response: GenerationResponse) -> GenerationResponse {
    GenerationResponse {
        audio_capture: response.audio_capture.take(),
        ..Default::default()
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

/// Map a server `usage` object (shape depends on `style`) plus the decoded
/// text into input/output [`UsageMetrics`].
fn usage_details<'a>(usage: &'a Value, key: &str) -> Option<&'a Map<String, Value>> {
    usage.get(key).and_then(Value::as_object)
}

fn modality_tokens(details: Option<&Map<String, Value>>, name: &str) -> Option<u64> {
    let details = details?;
    details
        .get("multimodal_tokens")
        .and_then(Value::as_object)
        .and_then(|multimodal| multimodal.get(name))
        .and_then(Value::as_u64)
        .or_else(|| {
            let key = format!("{name}_tokens");
            details.get(key.as_str()).and_then(Value::as_u64)
        })
}

fn split_text_tokens(
    details: Option<&Map<String, Value>>,
    text_key: &str,
    aggregate: Option<u64>,
) -> Option<u64> {
    if let Some(text) = details
        .and_then(|details| details.get(text_key))
        .and_then(Value::as_u64)
    {
        return Some(text);
    }
    let aggregate = aggregate?;
    let modality_sum = ["image", "video", "audio"]
        .iter()
        .filter_map(|name| modality_tokens(details, name))
        .sum::<u64>();
    Some(aggregate.saturating_sub(modality_sum))
}

/// Alignment/classification failure for audio usage.
const UNUSABLE_INPUT_COUNTS: &str =
    "[UNUSABLE_BACKEND_RESPONSE] input token counts are negative or exceed the \
     reported prompt_tokens total";

/// Align Audio/Realtime usage keys with Chat Completions keys.
///
/// Mirrors upstream `_align_audio_usage_for_chat_completions`: alias aggregate
/// counts and token-detail objects, reject contradictory values, and map a
/// detail `text_tokens` key to the aggregate's text key.
fn align_audio_usage(usage: &Value) -> Result<Value, String> {
    let mut chat = usage
        .as_object()
        .cloned()
        .ok_or_else(|| "[UNUSABLE_BACKEND_RESPONSE] usage must be a JSON object".to_string())?;

    for (audio_key, chat_key) in [
        ("input_tokens", "prompt_tokens"),
        ("output_tokens", "completion_tokens"),
    ] {
        let audio_value = usage.get(audio_key).filter(|value| !value.is_null());
        let chat_value = usage.get(chat_key).filter(|value| !value.is_null());
        if let (Some(audio), Some(chat)) = (audio_value, chat_value) {
            if audio != chat {
                return Err(format!(
                    "[UNUSABLE_BACKEND_RESPONSE] conflicting usage fields \
                     '{audio_key}' and '{chat_key}'"
                ));
            }
        }
        if chat_value.is_none() {
            if let Some(audio) = audio_value {
                chat.insert(chat_key.to_string(), audio.clone());
            }
        }
    }

    for (audio_key, chat_key, chat_text_key) in [
        (
            "input_token_details",
            "prompt_tokens_details",
            "prompt_tokens",
        ),
        (
            "output_token_details",
            "completion_tokens_details",
            "completion_tokens",
        ),
    ] {
        let audio_details = usage.get(audio_key).filter(|value| !value.is_null());
        let chat_details = usage.get(chat_key).filter(|value| !value.is_null());
        if audio_details.is_some_and(|value| !value.is_object()) {
            return Err(format!(
                "[UNUSABLE_BACKEND_RESPONSE] invalid usage details '{audio_key}'"
            ));
        }
        if chat_details.is_some_and(|value| !value.is_object()) {
            return Err(format!(
                "[UNUSABLE_BACKEND_RESPONSE] invalid usage details '{chat_key}'"
            ));
        }
        let Some(audio_details) = audio_details.and_then(Value::as_object) else {
            continue;
        };

        let mut aligned = chat_details
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        for (key, value) in audio_details {
            let chat_detail_key = if key == "text_tokens" {
                chat_text_key
            } else {
                key.as_str()
            };
            let chat_value = aligned
                .get(chat_detail_key)
                .filter(|value| !value.is_null());
            if !value.is_null() && chat_value.is_some_and(|chat| chat != value) {
                return Err(format!(
                    "[UNUSABLE_BACKEND_RESPONSE] conflicting usage fields \
                     '{audio_key}.{key}' and '{chat_key}.{chat_detail_key}'"
                ));
            }
            if chat_value.is_none() && !value.is_null() {
                aligned.insert(chat_detail_key.to_string(), value.clone());
            }
        }
        chat.insert(chat_key.to_string(), Value::Object(aligned));
    }

    Ok(Value::Object(chat))
}

/// ASR classification applied after chat-shaped extraction.
fn apply_transcription_metrics(
    usage: &Value,
    input: &mut UsageMetrics,
    output: &mut UsageMetrics,
) -> Result<(), String> {
    let input_details = usage_details(usage, "prompt_tokens_details");
    let output_details = usage_details(usage, "completion_tokens_details");
    let input_total = usage.get("prompt_tokens").and_then(Value::as_u64);

    // An unsplit ASR input total is not evidence of text tokens.
    if input_details
        .and_then(|details| details.get("prompt_tokens"))
        .is_none()
        && (input_total.is_none() || input.audio_tokens.is_none())
    {
        input.text_tokens = None;
    }

    if input.audio_tokens.is_none() {
        if let Some(total) = input_total {
            if let Some(text) = input.text_tokens {
                let audio = total as i128 - text as i128;
                if audio < 0 {
                    return Err(UNUSABLE_INPUT_COUNTS.to_string());
                }
                input.audio_tokens = Some(audio as u64);
            } else if total == 0 {
                input.text_tokens = Some(0);
                input.audio_tokens = Some(0);
            }
        }
    }

    if let Some(seconds) = usage.get("seconds").and_then(Value::as_f64) {
        input.audio_seconds = Some(seconds);
    }

    // Duration-only usage must not inherit the parent's missing-count zero.
    if output_details
        .and_then(|details| details.get("completion_tokens"))
        .is_none()
        && usage
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .is_none()
    {
        output.text_tokens = None;
    }

    if let Some(total) = input_total {
        if [
            input.text_tokens,
            input.image_tokens,
            input.video_tokens,
            input.audio_tokens,
        ]
        .iter()
        .all(Option::is_none)
        {
            input.unclassified_total_tokens = Some(total);
        }
    }

    let sum: u128 = [
        input.text_tokens,
        input.image_tokens,
        input.video_tokens,
        input.audio_tokens,
    ]
    .iter()
    .flatten()
    .map(|count| u128::from(*count))
    .sum();
    if let Some(total) = input_total {
        if sum > u128::from(total) {
            return Err(UNUSABLE_INPUT_COUNTS.to_string());
        }
    }
    Ok(())
}

/// Apply the chat-shaped usage fields to input/output metrics.
fn extract_chat_metrics(usage: &Value, input: &mut UsageMetrics, output: &mut UsageMetrics) {
    let input_details = usage_details(usage, "prompt_tokens_details");
    let output_details = usage_details(usage, "completion_tokens_details");
    let prompt_aggregate = usage.get("prompt_tokens").and_then(Value::as_u64);
    let completion_aggregate = usage.get("completion_tokens").and_then(Value::as_u64);

    input.image_tokens = modality_tokens(input_details, "image");
    input.video_tokens = modality_tokens(input_details, "video");
    input.audio_tokens = modality_tokens(input_details, "audio");
    input.audio_seconds = input_details
        .and_then(|details| details.get("seconds"))
        .and_then(Value::as_f64);
    input.text_tokens = split_text_tokens(input_details, "prompt_tokens", prompt_aggregate);
    input.total_tokens = prompt_aggregate.or(input.known_total_tokens());
    input.cached_tokens = input_details
        .and_then(|details| details.get("cached_tokens"))
        .and_then(Value::as_u64);

    output.image_tokens = modality_tokens(output_details, "image");
    output.video_tokens = modality_tokens(output_details, "video");
    output.audio_tokens = modality_tokens(output_details, "audio");
    output.audio_seconds = output_details
        .and_then(|details| details.get("seconds"))
        .and_then(Value::as_f64);
    output.text_tokens =
        split_text_tokens(output_details, "completion_tokens", completion_aggregate);
    output.total_tokens = completion_aggregate.or(output.known_total_tokens());
}

/// Extract input/output usage from the accepted response shapes.
///
/// `Chat` uses `prompt_tokens`/`completion_tokens`, `Responses` uses
/// `input_tokens`/`output_tokens`, `Embeddings` has prompt tokens only, and
/// `Transcription` aligns Audio/Realtime keys before applying Chat extraction
/// plus ASR-specific token classification.
/// Text-token counts may also arrive under modality details (`text_tokens`), so
/// those are preferred; aggregate counts then subtract image/video/audio tokens.
/// Missing fields stay `None` rather than being zero-filled.
fn extract_metrics(
    usage: Option<&Value>,
    text: Option<&str>,
    style: UsageStyle,
) -> Result<(UsageMetrics, UsageMetrics), String> {
    let mut input = UsageMetrics::default();
    let mut output = UsageMetrics::default();
    if let Some(u) = usage {
        match style {
            UsageStyle::Embeddings => {
                if let Some(p) = u.get("prompt_tokens").and_then(|v| v.as_u64()) {
                    input.text_tokens = Some(p);
                    input.total_tokens = Some(p);
                }
            }
            UsageStyle::Chat => extract_chat_metrics(u, &mut input, &mut output),
            UsageStyle::Transcription => {
                let aligned = align_audio_usage(u)?;
                extract_chat_metrics(&aligned, &mut input, &mut output);
                apply_transcription_metrics(&aligned, &mut input, &mut output)?;
            }
            UsageStyle::Responses => {
                let input_details = usage_details(u, "input_tokens_details");
                let output_details = usage_details(u, "output_tokens_details");
                input.image_tokens = modality_tokens(input_details, "image");
                input.video_tokens = modality_tokens(input_details, "video");
                input.audio_tokens = modality_tokens(input_details, "audio");
                input.audio_seconds = input_details
                    .and_then(|details| details.get("seconds"))
                    .and_then(Value::as_f64);
                input.text_tokens = split_text_tokens(
                    input_details,
                    "text_tokens",
                    u.get("input_tokens").and_then(Value::as_u64),
                );
                input.total_tokens = u.get("input_tokens").and_then(Value::as_u64);
                input.cached_tokens = input_details
                    .and_then(|details| details.get("cached_tokens"))
                    .and_then(Value::as_u64);

                output.image_tokens = modality_tokens(output_details, "image");
                output.video_tokens = modality_tokens(output_details, "video");
                output.audio_tokens = modality_tokens(output_details, "audio");
                output.audio_seconds = output_details
                    .and_then(|details| details.get("seconds"))
                    .and_then(Value::as_f64);
                output.text_tokens = split_text_tokens(
                    output_details,
                    "text_tokens",
                    u.get("output_tokens").and_then(Value::as_u64),
                );
                output.total_tokens = u.get("output_tokens").and_then(Value::as_u64);
            }
        }
    }
    if let Some(text) = text {
        output.text_characters = Some(text.chars().count() as u64);
        output.text_words = Some(text.split_whitespace().count() as u64);
    }
    Ok((input, output))
}

/// Reject a transcription response that omitted the top-level text field.
/// An explicitly empty transcript is valid.
fn validate_transcription_response(
    format: RequestFormat,
    response: &GenerationResponse,
) -> Result<(), String> {
    if matches!(
        format,
        RequestFormat::AudioTranscriptions | RequestFormat::AudioTranslations
    ) && response.text.is_none()
    {
        return Err(
            "[UNUSABLE_BACKEND_RESPONSE] backend resolved with empty response payload".into(),
        );
    }
    Ok(())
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
            builder = builder.connect_timeout(timeout_duration(connect));
        }
        if let Some(timeout) = self.args.timeout {
            builder = builder.timeout(timeout_duration(timeout));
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

    /// Send one request and resolve its response.
    ///
    /// Path selection: non-streaming JSON, non-streaming raw audio body, audio
    /// speech SSE, or text SSE; `format` decides the chunk parser and usage
    /// style. Cancellation is checked before sending and raced against every
    /// network read (headers, non-stream body, and stream chunks), so a
    /// cancelled request still compiles whatever partial text/usage arrived.
    /// A stream is only `Completed` after a terminal event; `response.failed`
    /// and `response.incomplete` surface as `Errored`.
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
        let has_files = prepared
            .files
            .as_ref()
            .is_some_and(|files| !files.is_empty());
        if prepared.audio_file.is_some() || has_files {
            req = req.multipart(
                build_multipart(
                    &prepared.body,
                    prepared.files.as_ref(),
                    prepared.audio_file.as_ref(),
                )
                .await?,
            );
        } else {
            req = req.json(&prepared.body);
        }

        let format = self.args.request_format;
        let usage_style = match format {
            RequestFormat::Responses => UsageStyle::Responses,
            RequestFormat::Embeddings => UsageStyle::Embeddings,
            RequestFormat::AudioTranscriptions | RequestFormat::AudioTranslations => {
                UsageStyle::Transcription
            }
            _ => UsageStyle::Chat,
        };

        if !prepared.stream {
            info.timings.request_start = Some(now());
            let mut resp = match send_with_cancel(req, &cancel).await? {
                Sent::Response(resp) => resp,
                Sent::Cancelled => {
                    info.status = RequestStatus::Cancelled;
                    info.timings.resolve_end = Some(now());
                    return Ok(ResolveOutcome {
                        response: GenerationResponse {
                            request_id: Some(request.request_id.clone()),
                            ..Default::default()
                        },
                        info,
                        request_args,
                    });
                }
            };
            match check_status(&mut resp, &cancel, &url).await {
                StatusCheck::Success => {}
                StatusCheck::Cancelled => {
                    info.status = RequestStatus::Cancelled;
                    info.timings.request_end = Some(now());
                    info.timings.resolve_end = Some(now());
                    return Ok(ResolveOutcome {
                        response: GenerationResponse::default(),
                        info,
                        request_args,
                    });
                }
                StatusCheck::Error(message) => {
                    info.timings.request_end = Some(now());
                    info.timings.resolve_end = Some(now());
                    info.status = RequestStatus::Errored;
                    info.error = Some(message);
                    return Ok(ResolveOutcome {
                        response: GenerationResponse::default(),
                        info,
                        request_args,
                    });
                }
            }
            let headers = lower_headers(resp.headers());
            // Body download is part of the request; honor cancellation while
            // the bytes are still arriving instead of waiting for the timeout.
            let raw = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    info.status = RequestStatus::Cancelled;
                    info.timings.request_end = Some(now());
                    info.timings.resolve_end = Some(now());
                    return Ok(ResolveOutcome {
                        response: GenerationResponse {
                            request_id: Some(request.request_id.clone()),
                            ..Default::default()
                        },
                        info,
                        request_args,
                    });
                }
                raw = resp.bytes() => raw.map_err(|e| http_error(&e))?,
            };
            info.timings.request_end = Some(now());
            info.timings.resolve_end = Some(now());

            if prepared.response_mode == ResponseMode::RawBody {
                info.status = RequestStatus::Completed;
                let (input, output) = speech_usage_from_headers(&headers, raw.len());
                let capture = prepared
                    .audio
                    .capture(CaptureMode::Body { data: raw, headers }, false);
                return Ok(ResolveOutcome {
                    response: GenerationResponse {
                        request_id: Some(request.request_id.clone()),
                        input_metrics: input,
                        output_metrics: output,
                        output_policy: prepared.output_policy,
                        audio_capture: Some(capture),
                        ..Default::default()
                    },
                    info,
                    request_args,
                });
            }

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
                        request_args,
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
                    decode_audio(&data)
                }
                RequestFormat::AudioSpeech => {
                    return Err(BackendError::UnsupportedFormat(
                        "audio speech responses are handled by the raw-body path".into(),
                    ));
                }
            };
            // Audio capture is independent of response compilation and media
            // retention, so take it before consuming the decoded payload and
            // attach it even when compilation or validation fails.
            let mut decoded = decoded;
            let audio_events = std::mem::take(&mut decoded.audio_events);
            let (mut response, compile_error) = match finish_response(request, history, decoded) {
                Ok(response) => (response, None),
                Err(message) => (GenerationResponse::default(), Some(message)),
            };
            if !audio_events.is_empty() || prepared.audio.audio_requested {
                response.audio_capture = Some(prepared.audio.capture(
                    CaptureMode::Sse {
                        events: audio_events,
                    },
                    false,
                ));
            }
            if let Some(message) = compile_error {
                info.status = RequestStatus::Errored;
                info.error = Some(message);
                return Ok(ResolveOutcome {
                    response,
                    info,
                    request_args,
                });
            }
            response.output_policy = prepared.output_policy;
            if let Err(message) = validate_transcription_response(format, &response) {
                info.status = RequestStatus::Errored;
                info.error = Some(message);
                return Ok(ResolveOutcome {
                    response,
                    info,
                    request_args,
                });
            }
            info.status = RequestStatus::Completed;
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

        // Streaming path with cancel-safe partial compile.
        info.timings.request_start = Some(now());
        let mut resp = match send_with_cancel(req, &cancel).await? {
            Sent::Response(resp) => resp,
            Sent::Cancelled => {
                info.status = RequestStatus::Cancelled;
                info.timings.resolve_end = Some(now());
                return Ok(ResolveOutcome {
                    response: GenerationResponse {
                        request_id: Some(request.request_id.clone()),
                        ..Default::default()
                    },
                    info,
                    request_args,
                });
            }
        };
        match check_status(&mut resp, &cancel, &url).await {
            StatusCheck::Success => {}
            StatusCheck::Cancelled => {
                info.status = RequestStatus::Cancelled;
                info.timings.request_end = Some(now());
                info.timings.resolve_end = Some(now());
                return Ok(ResolveOutcome {
                    response: GenerationResponse::default(),
                    info,
                    request_args,
                });
            }
            StatusCheck::Error(message) => {
                info.status = RequestStatus::Errored;
                info.error = Some(message);
                info.timings.request_end = Some(now());
                info.timings.resolve_end = Some(now());
                return Ok(ResolveOutcome {
                    response: GenerationResponse::default(),
                    info,
                    request_args,
                });
            }
        }

        let apply_tool_call_check =
            prepared.stream_mode != StreamMode::RawBytes && format != RequestFormat::AudioSpeech;
        let result = if prepared.stream_mode == StreamMode::RawBytes {
            collect_raw_stream(
                resp,
                request,
                &prepared,
                info.timings.request_start,
                &cancel,
            )
            .await
        } else if format == RequestFormat::AudioSpeech {
            collect_speech_stream(
                resp,
                request,
                &prepared,
                info.timings.request_start,
                &cancel,
            )
            .await
        } else {
            collect_sse_stream(
                resp,
                request,
                history,
                format,
                usage_style,
                &prepared,
                info.timings.request_start,
                &cancel,
            )
            .await
        };

        info.timings.request_end = Some(now());
        apply_stream_result_timings(&mut info, &result.timings);
        info.timings.resolve_end = Some(now());
        info.status = result.status;
        info.error = result.error;
        let response = result.response;
        if apply_tool_call_check && info.status == RequestStatus::Completed {
            apply_missing_tool_call(
                &mut info,
                request,
                &response,
                &self.args.tool_call_missing_behavior,
            );
        }
        // Keep the compiler's unused-mut warning away when the response is
        // moved below; the value itself is final at this point.
        Ok(ResolveOutcome {
            response,
            info,
            request_args,
        })
    }
}

/// Copy a streaming decoder's timing snapshot onto `info`.
fn apply_stream_result_timings(info: &mut RequestInfo, timings: &StreamTimings) {
    info.timings.first_token_iteration = timings.first_token_iteration;
    info.timings.first_output_token_iteration = timings.first_output_token_iteration;
    info.timings.last_token_iteration = timings.last_token_iteration;
    info.timings.token_iterations = timings.token_iterations;
    info.timings.request_iterations = timings.request_iterations;
    info.timings.first_request_iteration = timings.first_request_iteration;
    info.timings.last_request_iteration = timings.last_request_iteration;
}

/// Drain a raw-byte stream into captured chunks (audio and other binaries).
async fn collect_raw_stream(
    resp: reqwest::Response,
    request: &GenerationRequest,
    prepared: &PreparedRequest,
    request_start: Option<f64>,
    cancel: &tokio_util::sync::CancellationToken,
) -> StreamResult {
    let start = request_start.unwrap_or_else(now);
    let headers = lower_headers(resp.headers());
    let mut byte_stream = resp.bytes_stream();
    let mut chunks: Vec<CapturedChunk> = Vec::new();
    let mut cancelled = false;
    let mut error = None;
    let mut first_iteration = None;
    let mut last_iteration = None;
    let mut iterations = 0u64;
    loop {
        let Some(next) = until_cancelled(cancel, byte_stream.next()).await else {
            cancelled = true;
            break;
        };
        match next {
            Some(Ok(chunk)) => {
                if chunk.is_empty() {
                    continue;
                }
                let iter_time = now();
                first_iteration.get_or_insert(iter_time);
                last_iteration = Some(iter_time);
                iterations += 1;
                chunks.push(CapturedChunk {
                    arrival_s: (iter_time - start).max(0.0),
                    data: chunk,
                });
            }
            Some(Err(err)) => {
                if cancel.is_cancelled() {
                    cancelled = true;
                } else {
                    error = Some(error_chain(&err));
                }
                break;
            }
            None => break,
        }
    }
    let total_bytes: usize = chunks.iter().map(|chunk| chunk.data.len()).sum();
    // Raw streaming carries no usage event/headers upstream; leave input tokens
    // to the request estimate so prompt accounting works.
    let input = UsageMetrics::default();
    let output = UsageMetrics {
        audio_bytes: Some(total_bytes as u64),
        ..Default::default()
    };
    let capture = prepared
        .audio
        .capture(CaptureMode::Raw { chunks, headers }, true);
    let (status, error) = match error {
        Some(message) => (RequestStatus::Errored, Some(message)),
        None if cancelled => (RequestStatus::Cancelled, None),
        None => (RequestStatus::Completed, None),
    };
    StreamResult::without_token_timings(
        GenerationResponse {
            request_id: Some(request.request_id.clone()),
            input_metrics: input,
            output_metrics: output,
            output_policy: prepared.output_policy,
            audio_capture: Some(capture),
            ..Default::default()
        },
        status,
        error,
        StreamTimings {
            request_iterations: iterations,
            first_request_iteration: first_iteration,
            last_request_iteration: last_iteration,
            ..Default::default()
        },
    )
}

/// Drain a speech SSE byte stream into speech capture events.
async fn collect_speech_stream(
    resp: reqwest::Response,
    request: &GenerationRequest,
    prepared: &PreparedRequest,
    request_start: Option<f64>,
    cancel: &tokio_util::sync::CancellationToken,
) -> StreamResult {
    let start = request_start.unwrap_or_else(now);
    let mut byte_stream = resp.bytes_stream();
    // Keep raw bytes: a multi-byte UTF-8 character can be split across TCP
    // chunks, and decoding each chunk separately corrupts it.
    let mut lines = SseLineBuffer::with_limit(MAX_SSE_LINE_BYTES);
    let mut events = Vec::new();
    let mut usage = None;
    let mut duration = None;
    let mut cancelled = false;
    let mut error = None;
    let mut first_iteration = None;
    let mut last_iteration = None;
    let mut iterations = 0u64;
    loop {
        let Some(next) = until_cancelled(cancel, byte_stream.next()).await else {
            cancelled = true;
            break;
        };
        match next {
            Some(Ok(chunk)) => {
                let iter_time = now();
                first_iteration.get_or_insert(iter_time);
                last_iteration = Some(iter_time);
                iterations += 1;
                lines.push(&chunk);
                let mut terminal = false;
                loop {
                    let line = match lines.next_line() {
                        Ok(Some(line)) => line,
                        Ok(None) => break,
                        Err(SseLineError::InvalidUtf8) => {
                            error = Some("invalid UTF-8 in audio SSE stream".into());
                            terminal = true;
                            break;
                        }
                        Err(SseLineError::TooLarge) => {
                            error = Some(sse_line_too_large_message());
                            terminal = true;
                            break;
                        }
                    };
                    match speech_sse_event(line) {
                        Ok(Some(SpeechEvent::Delta {
                            audio_base64,
                            format,
                            sample_rate,
                            channels,
                        })) => events.push(CapturedEvent::SpeechDelta {
                            arrival_s: (iter_time - start).max(0.0),
                            audio_base64,
                            format,
                            sample_rate,
                            channels,
                        }),
                        Ok(Some(SpeechEvent::Done {
                            usage: stream_usage,
                            duration: stream_duration,
                        })) => {
                            usage = stream_usage.clone();
                            duration = stream_duration;
                            events.push(CapturedEvent::SpeechDone {
                                usage: stream_usage,
                                duration: stream_duration,
                            });
                            terminal = true;
                            break;
                        }
                        Ok(Some(SpeechEvent::DoneMarker)) => {
                            terminal = true;
                            break;
                        }
                        Ok(None) => {}
                        Err(message) => {
                            error = Some(message);
                            terminal = true;
                            break;
                        }
                    }
                }
                if terminal {
                    break;
                }
            }
            Some(Err(err)) => {
                if cancel.is_cancelled() {
                    cancelled = true;
                } else {
                    error = Some(error_chain(&err));
                }
                break;
            }
            None => break,
        }
    }
    let (input, output) = speech_stream_usage(usage.as_ref(), duration, None);
    let capture = prepared.audio.capture(CaptureMode::Sse { events }, true);
    let (status, error) = match error {
        Some(message) => (RequestStatus::Errored, Some(message)),
        None if cancelled => (RequestStatus::Cancelled, None),
        None => (RequestStatus::Completed, None),
    };
    StreamResult::without_token_timings(
        GenerationResponse {
            request_id: Some(request.request_id.clone()),
            input_metrics: input,
            output_metrics: output,
            output_policy: prepared.output_policy,
            audio_capture: Some(capture),
            ..Default::default()
        },
        status,
        error,
        StreamTimings {
            request_iterations: iterations,
            first_request_iteration: first_iteration,
            last_request_iteration: last_iteration,
            ..Default::default()
        },
    )
}

#[allow(clippy::too_many_arguments)]
/// Drain a line-oriented SSE stream (chat/completions/responses/pooling).
async fn collect_sse_stream(
    resp: reqwest::Response,
    request: &GenerationRequest,
    history: &[HistoryMessage],
    format: RequestFormat,
    usage_style: UsageStyle,
    prepared: &PreparedRequest,
    request_start: Option<f64>,
    cancel: &tokio_util::sync::CancellationToken,
) -> StreamResult {
    let mut state = StreamState {
        request_start,
        audio_requested: prepared.audio.audio_requested,
        ..Default::default()
    };
    let mut byte_stream = resp.bytes_stream();
    // Raw bytes preserve multi-byte characters split across chunks; only
    // complete `\n`-terminated lines are decoded as UTF-8.
    let mut lines = SseLineBuffer::with_limit(MAX_SSE_LINE_BYTES);
    let mut cancelled = false;

    loop {
        let Some(next) = until_cancelled(cancel, byte_stream.next()).await else {
            cancelled = true;
            break;
        };
        match next {
            Some(Ok(chunk)) => {
                let iter_time = now();
                state.first_request_iteration.get_or_insert(iter_time);
                state.last_request_iteration = Some(iter_time);
                state.request_iterations += 1;
                state.arrival_s = (iter_time - state.request_start.unwrap_or(iter_time)).max(0.0);
                lines.push(&chunk);
                loop {
                    let line = match lines.next_line() {
                        Ok(Some(line)) => line,
                        Ok(None) => break,
                        Err(err) => {
                            let message = match err {
                                SseLineError::InvalidUtf8 => {
                                    "stream is not valid UTF-8".to_string()
                                }
                                SseLineError::TooLarge => sse_line_too_large_message(),
                            };
                            let timings = state.timing_snapshot();
                            let (response, _) = state.into_response(
                                request,
                                history,
                                usage_style,
                                &prepared.audio,
                                prepared.output_policy,
                            );
                            return StreamResult {
                                response,
                                status: RequestStatus::Errored,
                                error: Some(message),
                                timings,
                            };
                        }
                    };
                    let completed = match state.add_line(line, format) {
                        Ok(completed) => completed,
                        Err(message) => {
                            let timings = state.timing_snapshot();
                            let (response, _) = state.into_response(
                                request,
                                history,
                                usage_style,
                                &prepared.audio,
                                prepared.output_policy,
                            );
                            return StreamResult {
                                response,
                                status: RequestStatus::Errored,
                                error: Some(message.to_string()),
                                timings,
                            };
                        }
                    };
                    if completed {
                        // Stream completed; the line buffer is dropped on
                        // return, so no need to clear it.
                        let timings = state.timing_snapshot();
                        let terminal_error = state.terminal_error.take();
                        let (response, compile_error) = state.into_response(
                            request,
                            history,
                            usage_style,
                            &prepared.audio,
                            prepared.output_policy,
                        );
                        let validation_error =
                            validate_transcription_response(format, &response).err();
                        let error = terminal_error.or(compile_error).or(validation_error);
                        let (status, error, response) = match error {
                            Some(message) => (
                                RequestStatus::Errored,
                                Some(message),
                                GenerationResponse::default(),
                            ),
                            None => (RequestStatus::Completed, None, response),
                        };
                        return StreamResult {
                            response,
                            status,
                            error,
                            timings,
                        };
                    }
                }
            }
            Some(Err(e)) => {
                if cancel.is_cancelled() {
                    cancelled = true;
                    break;
                }
                warn!(error = %e, "stream read error");
                let timings = state.timing_snapshot();
                let (response, _) = state.into_response(
                    request,
                    history,
                    usage_style,
                    &prepared.audio,
                    prepared.output_policy,
                );
                return StreamResult {
                    response,
                    status: RequestStatus::Errored,
                    error: Some(error_chain(&e)),
                    timings,
                };
            }
            None => break,
        }
    }

    // Process any remaining buffered line. A trailing partial byte sequence
    // after a natural end means the stream ended mid-character, which is a
    // contract violation rather than something to decode lossily. A locally
    // cancelled request is different: the partial suffix is simply the part we
    // asked not to receive, so discard it (Python's incremental decoder is
    // never flushed on cancellation either).
    let locally_cancelled = cancelled || cancel.is_cancelled();
    let mut contract_error = None;
    match std::str::from_utf8(lines.tail()) {
        Ok(tail) => {
            for line in tail.lines() {
                match state.add_line(line, format) {
                    Ok(true) => break,
                    Ok(false) => {}
                    Err(message) => {
                        contract_error = Some(message);
                        break;
                    }
                }
            }
        }
        Err(err) if locally_cancelled && err.error_len().is_none() => {}
        Err(_) => contract_error = Some("stream is not valid UTF-8"),
    }

    let timings = state.timing_snapshot();
    // Capture terminal state before `into_response` consumes `state`.
    let stream_done = state.stream_done;
    let terminal_error = state.terminal_error.take();
    // Critical: compile partial usage before surfacing cancel.
    let (response, compile_error) = state.into_response(
        request,
        history,
        usage_style,
        &prepared.audio,
        prepared.output_policy,
    );
    let (status, error, response) = if let Some(message) = contract_error {
        (RequestStatus::Errored, Some(message.to_string()), response)
    } else if let Some(message) = terminal_error {
        (RequestStatus::Errored, Some(message), response)
    } else if cancelled || cancel.is_cancelled() {
        debug!(
            tokens = ?response.output_metrics.text_tokens,
            "compiled partial streaming response on cancel"
        );
        (RequestStatus::Cancelled, None, response)
    } else if let Some(message) = compile_error {
        (
            RequestStatus::Errored,
            Some(message),
            default_keeping_audio(response),
        )
    } else if !stream_done {
        (
            RequestStatus::Errored,
            Some("stream ended without a terminal event".into()),
            response,
        )
    } else if let Err(message) = validate_transcription_response(format, &response) {
        (
            RequestStatus::Errored,
            Some(message),
            default_keeping_audio(response),
        )
    } else {
        (RequestStatus::Completed, None, response)
    };
    StreamResult {
        response,
        status,
        error,
        timings,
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
            ..Default::default()
        }];
        let injected = build_chat_body(&args, &injection, &history);
        assert_eq!(injected["messages"][1]["role"], "tool");
        assert_eq!(injected["messages"][1]["tool_call_id"], "call_live");
        assert_eq!(injected["messages"][1]["content"], "{\"status\": \"ok\"}");
    }

    fn weather_call(id: &str, city: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            type_: "function".into(),
            function: ToolCallFunction {
                name: "get_weather".into(),
                arguments: format!(r#"{{"city": "{city}"}}"#),
            },
        }
    }

    /// A multi-step injection turn keeps assistant text alongside its follow-up
    /// tool call, and the next tool result pairs with that call's id.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn chat_injection_history_preserves_follow_up_tool_calls() {
        let args = OpenaiHttpBackendArgs {
            model: "m".into(),
            stream: false,
            ..Default::default()
        };
        let mut request = GenerationRequest::new("", 0, None);
        request.turn_type = TurnType::ToolResponseInjection;
        request.text = None;
        request.tool_responses = vec!["sunny, 70F".into()];

        let history = [
            HistoryMessage {
                role: "user".into(),
                content: "Weather in Paris and London?".into(),
                ..Default::default()
            },
            HistoryMessage {
                role: "assistant".into(),
                tool_calls: Some(vec![weather_call("call_1", "Paris")]),
                turn_type: TurnType::ClientToolCall,
                ..Default::default()
            },
            HistoryMessage {
                role: "tool".into(),
                content: "rainy, 57F".into(),
                tool_call_id: Some("call_1".into()),
                ..Default::default()
            },
            HistoryMessage {
                role: "assistant".into(),
                content: "Checking London.".into(),
                tool_calls: Some(vec![weather_call("call_2", "London")]),
                turn_type: TurnType::ToolResponseInjection,
                ..Default::default()
            },
        ];

        let body = build_chat_body(&args, &request, &history);
        let messages = body["messages"].as_array().unwrap();
        let roles: Vec<_> = messages
            .iter()
            .map(|message| message["role"].as_str().unwrap())
            .collect();
        assert_eq!(roles, ["user", "assistant", "tool", "assistant", "tool"]);
        assert_eq!(messages[1]["tool_calls"][0]["id"], "call_1");
        assert_eq!(messages[2]["tool_call_id"], "call_1");
        assert_eq!(messages[2]["content"], "rainy, 57F");
        assert_eq!(messages[3]["content"][0]["text"], "Checking London.");
        assert_eq!(messages[3]["tool_calls"][0]["id"], "call_2");
        assert_eq!(
            messages[3]["tool_calls"][0]["function"]["name"],
            "get_weather"
        );
        assert_eq!(
            messages[3]["tool_calls"][0]["function"]["arguments"],
            r#"{"city": "London"}"#
        );
        assert_eq!(messages[4]["tool_call_id"], "call_2");
        assert_eq!(messages[4]["content"], "sunny, 70F");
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
        let response = state
            .compile(&request, &[], UsageStyle::Chat)
            .expect("compile");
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

    /// Audio capture survives a response-compilation failure.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn compile_failure_keeps_captured_audio() {
        // Conflicting usage fields make transcription compilation fail.
        let state = StreamState {
            audio_requested: true,
            usage: Some(json!({"input_tokens": 5, "prompt_tokens": 7})),
            ..Default::default()
        };
        let audio = AudioRequestContext {
            audio_requested: true,
            ..Default::default()
        };
        let (response, error) = state.into_response(
            &GenerationRequest::new("p", 4, None),
            &[],
            UsageStyle::Transcription,
            &audio,
            OutputMetricPolicy::ServerOnly,
        );
        assert!(error.is_some(), "conflicting usage must fail compilation");
        let capture = response
            .audio_capture
            .expect("audio capture survives failure");
        assert!(capture.audio_requested);
    }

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

        let response = state
            .compile(
                &GenerationRequest::new("q", 1, Some(1)),
                &[],
                UsageStyle::Chat,
            )
            .expect("compile");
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
            audio_file: None,
            content: None,
            response_mode: ResponseMode::Json,
            stream_mode: StreamMode::Lines,
            output_policy: OutputMetricPolicy::AllowRequestFallback,
            audio: AudioRequestContext::default(),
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

    /// Serialized `request_args` keep the alphabetical key order the previous
    /// `json!` construction produced, so raw records remain byte-identical.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn request_args_keep_python_key_order() {
        let prepared = PreparedRequest {
            body: json!({"model": "m"}),
            stream: false,
            method: Some("PUT".into()),
            headers: Some(map(json!({"x-extra": "1"}))),
            params: Some(map(json!({"probe": "1"}))),
            files: Some(map(json!({"f": "2"}))),
            audio_file: None,
            content: Some(map(json!({"c": "1"}))),
            response_mode: ResponseMode::Json,
            stream_mode: StreamMode::Lines,
            output_policy: OutputMetricPolicy::AllowRequestFallback,
            audio: AudioRequestContext::default(),
        };
        assert_eq!(
            encode_request_args(&prepared),
            concat!(
                r#"{"body":{"model":"m"},"content":{"c":"1"},"files":{"f":"2"},"#,
                r#""headers":{"x-extra":"1"},"method":"PUT","params":{"probe":"1"},"stream":false}"#,
            )
        );
    }

    /// Audio uploads record Python's `{"file": [name, base64, content_type]}`
    /// tuple and ignore `extras.files`.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn request_args_record_audio_upload_tuple() {
        let prepared = PreparedRequest {
            body: json!({"model": "whisper"}),
            stream: false,
            method: None,
            headers: None,
            params: None,
            files: Some(map(json!({"ignored": "yes"}))),
            audio_file: Some(AudioUpload {
                file_name: "clip.wav".into(),
                data: bytes::Bytes::from_static(b"abc"),
                content_type: Some("audio/wav".into()),
            }),
            content: None,
            response_mode: ResponseMode::Json,
            stream_mode: StreamMode::Lines,
            output_policy: OutputMetricPolicy::ServerOnly,
            audio: AudioRequestContext::default(),
        };
        let value: Value =
            serde_json::from_str(&encode_request_args(&prepared)).expect("request args");
        assert_eq!(
            value["files"],
            json!({"file": ["clip.wav", "YWJj", "audio/wav"]})
        );
    }

    /// Cancellation wins over an already-ready operation, matching the biased
    /// `select!` sites this helper replaced.
    ///
    /// ## WRITTEN BY AI ##
    #[tokio::test]
    async fn until_cancelled_prefers_cancel_and_passes_output() {
        let cancel = tokio_util::sync::CancellationToken::new();
        assert_eq!(until_cancelled(&cancel, async { 7 }).await, Some(7));

        cancel.cancel();
        assert_eq!(until_cancelled(&cancel, async { 7 }).await, None);
    }

    /// An unsplit ASR prompt total is unclassified, not text.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn transcription_metrics_leave_unsplit_total_unclassified() {
        let usage = json!({"prompt_tokens": 10, "completion_tokens": 2});
        let (input, output) =
            extract_metrics(Some(&usage), Some("Hello world"), UsageStyle::Transcription)
                .expect("metrics");
        assert_eq!(input.text_tokens, None);
        assert_eq!(input.audio_tokens, None);
        assert_eq!(input.unclassified_total_tokens, Some(10));
        assert_eq!(input.known_total_tokens(), Some(10));
        assert_eq!(output.text_tokens, Some(2));
        assert_eq!(output.text_words, Some(2));
        assert_eq!(output.text_characters, Some(11));
    }

    /// Known audio details let the ASR split infer text tokens.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn transcription_metrics_split_known_audio_tokens() {
        let usage = json!({"prompt_tokens": 100, "prompt_tokens_details": {"audio_tokens": 60}});
        let (input, _) =
            extract_metrics(Some(&usage), Some("x"), UsageStyle::Transcription).expect("metrics");
        assert_eq!(input.text_tokens, Some(40));
        assert_eq!(input.audio_tokens, Some(60));
        assert_eq!(input.unclassified_total_tokens, None);
        assert_eq!(input.known_total_tokens(), Some(100));
    }

    /// Audio/Realtime `input_tokens` keys align to chat keys first.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn transcription_metrics_align_audio_usage_keys() {
        let usage = json!({
            "input_tokens": 538,
            "input_token_details": {"audio_tokens": 538},
            "output_tokens": 444,
            "total_tokens": 982
        });
        let (input, output) =
            extract_metrics(Some(&usage), Some("x"), UsageStyle::Transcription).expect("metrics");
        assert_eq!(input.audio_tokens, Some(538));
        assert_eq!(input.text_tokens, Some(0));
        assert_eq!(output.text_tokens, Some(444));
    }

    /// Top-level `seconds` becomes input audio duration.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn transcription_metrics_read_top_level_seconds() {
        let usage = json!({"prompt_tokens": 5, "seconds": 1.5});
        let (input, _) =
            extract_metrics(Some(&usage), Some("x"), UsageStyle::Transcription).expect("metrics");
        assert_eq!(input.audio_seconds, Some(1.5));
    }

    /// An explicitly empty transcript contributes zero text metrics.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn transcription_metrics_empty_text_is_zero() {
        let (_, output) = extract_metrics(Some(&json!({})), Some(""), UsageStyle::Transcription)
            .expect("metrics");
        assert_eq!(output.text_words, Some(0));
        assert_eq!(output.text_characters, Some(0));
        assert_eq!(output.text_tokens, None);
    }

    /// Conflicting or over-total input counts are rejected.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn transcription_metrics_reject_invalid_usage() {
        let conflict = json!({"prompt_tokens": 1, "input_tokens": 2});
        let error =
            extract_metrics(Some(&conflict), Some("x"), UsageStyle::Transcription).unwrap_err();
        assert!(error.contains("conflicting usage fields"));

        let over_total =
            json!({"prompt_tokens": 10, "prompt_tokens_details": {"prompt_tokens": 20}});
        let error =
            extract_metrics(Some(&over_total), Some("x"), UsageStyle::Transcription).unwrap_err();
        assert!(error.contains("negative or exceed"));
    }

    /// A missing transcript text field is unusable; empty text is valid.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn transcription_validation_requires_text_field() {
        let missing = GenerationResponse::default();
        assert!(
            validate_transcription_response(RequestFormat::AudioTranscriptions, &missing).is_err()
        );
        let empty = GenerationResponse {
            text: Some(String::new()),
            ..Default::default()
        };
        assert!(validate_transcription_response(RequestFormat::AudioTranslations, &empty).is_ok());
    }

    /// Streaming transcript deltas and the authoritative done text compile.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn transcription_stream_parses_transcript_events() {
        let mut state = StreamState::default();
        for payload in [
            r#"{"type":"transcript.text.delta","delta":"Hello "}"#,
            r#"{"type":"transcript.text.delta","delta":"world"}"#,
        ] {
            assert!(!state
                .add_line(
                    &format!("data: {payload}"),
                    RequestFormat::AudioTranscriptions
                )
                .unwrap());
        }
        assert!(state
            .add_line(
                r#"data: {"type":"transcript.text.done","text":"Hello world","usage":{"input_tokens":96,"output_tokens":31,"total_tokens":127}}"#,
                RequestFormat::AudioTranslations,
            )
            .unwrap());
        assert!(state.stream_done);

        let response = state
            .compile(
                &GenerationRequest::new("", 0, None),
                &[],
                UsageStyle::Transcription,
            )
            .expect("compile");
        assert_eq!(response.text.as_deref(), Some("Hello world"));
        assert_eq!(response.input_metrics.unclassified_total_tokens, Some(96));
        assert_eq!(response.output_metrics.text_tokens, Some(31));

        let mut empty = StreamState::default();
        assert!(empty
            .add_line(
                r#"data: {"type":"transcript.text.done","text":""}"#,
                RequestFormat::AudioTranscriptions,
            )
            .unwrap());
        let response = empty
            .compile(
                &GenerationRequest::new("", 0, None),
                &[],
                UsageStyle::Transcription,
            )
            .expect("compile");
        assert_eq!(response.text.as_deref(), Some(""));
    }

    /// Chat-shaped audio chunks still fall back to the chat delta parser.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn transcription_stream_accepts_chat_shaped_chunks() {
        let mut state = StreamState::default();
        assert!(!state
            .add_line(
                r#"data: {"choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":null}]}"#,
                RequestFormat::AudioTranscriptions,
            )
            .unwrap());
        assert!(!state
            .add_line(
                r#"data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
                RequestFormat::AudioTranscriptions,
            )
            .unwrap());
        assert!(state.stream_done);
        let response = state
            .compile(
                &GenerationRequest::new("", 0, None),
                &[],
                UsageStyle::Transcription,
            )
            .expect("compile");
        assert_eq!(response.text.as_deref(), Some("Hi"));
    }

    /// Transcript error events terminate the stream with an error.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn transcription_stream_marks_error_events() {
        let mut state = StreamState::default();
        assert!(state
            .add_line(
                r#"data: {"type":"transcript.text.error","error":{"message":"boom"}}"#,
                RequestFormat::AudioTranscriptions,
            )
            .unwrap());
        assert!(state.stream_done);
        assert!(state
            .terminal_error
            .as_deref()
            .unwrap_or("")
            .contains("boom"));
    }
}

#[cfg(test)]
mod sse_buffer_tests {
    use super::*;

    fn lines_of(buffer: &mut SseLineBuffer) -> Result<Vec<String>, SseLineError> {
        let mut out = Vec::new();
        while let Some(line) = buffer.next_line()? {
            out.push(line.to_string());
        }
        Ok(out)
    }

    /// Complete lines are assembled across chunk boundaries.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn assembles_lines_across_chunks() {
        let mut buffer = SseLineBuffer::with_limit(16);
        buffer.push(b"hel");
        assert_eq!(lines_of(&mut buffer).unwrap(), Vec::<String>::new());
        buffer.push(b"lo\nwor");
        assert_eq!(lines_of(&mut buffer).unwrap(), vec!["hello"]);
        buffer.push(b"ld\n");
        assert_eq!(lines_of(&mut buffer).unwrap(), vec!["world"]);
    }

    /// A multi-byte character split across chunks is decoded once whole.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn preserves_split_multibyte_utf8() {
        let mut buffer = SseLineBuffer::with_limit(16);
        buffer.push(b"caf\xc3");
        assert_eq!(lines_of(&mut buffer).unwrap(), Vec::<String>::new());
        buffer.push(b"\xa9\n");
        assert_eq!(lines_of(&mut buffer).unwrap(), vec!["café"]);
    }

    /// An unterminated line above the limit is rejected instead of buffered
    /// without bound.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn rejects_oversized_unterminated_tail() {
        let mut buffer = SseLineBuffer::with_limit(4);
        buffer.push(b"abcde");
        assert_eq!(buffer.next_line(), Err(SseLineError::TooLarge));
    }

    /// A complete line above the limit is rejected too.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn rejects_oversized_complete_line() {
        let mut buffer = SseLineBuffer::with_limit(4);
        buffer.push(b"abcde\n");
        assert_eq!(buffer.next_line(), Err(SseLineError::TooLarge));
    }

    /// The limit applies per line, not to the size of one network chunk.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn large_chunk_with_small_lines_is_allowed() {
        let mut buffer = SseLineBuffer::with_limit(4);
        buffer.push(b"ab\ncd\nef\n");
        assert_eq!(lines_of(&mut buffer).unwrap(), vec!["ab", "cd", "ef"]);
    }

    /// Invalid UTF-8 in a complete line is a contract error.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn rejects_invalid_utf8_line() {
        let mut buffer = SseLineBuffer::with_limit(4);
        buffer.push(&[0xff, b'\n']);
        assert_eq!(buffer.next_line(), Err(SseLineError::InvalidUtf8));
    }

    /// Timeout values Python tolerates convert without panicking.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn timeout_duration_handles_python_values() {
        assert_eq!(timeout_duration(-1.0), Duration::ZERO);
        assert_eq!(timeout_duration(0.0), Duration::ZERO);
        assert_eq!(timeout_duration(2.5), Duration::from_secs_f64(2.5));
        assert_eq!(timeout_duration(1e30), Duration::MAX);
        assert_eq!(timeout_duration(f64::NAN), Duration::MAX);
    }
}
