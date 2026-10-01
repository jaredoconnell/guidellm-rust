//! `openai_http` backend: chat + text completions with cancel-safe usage.

use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use futures::StreamExt;
use guidellm_config::{OpenaiHttpBackendArgs, RequestFormat};
use guidellm_schemas::{
    GenerationRequest, GenerationResponse, RequestInfo, RequestStatus, UsageMetrics,
};
use reqwest::Client;
use serde_json::{json, Map, Value};
use tracing::{debug, warn};

use crate::{Backend, BackendError, HistoryMessage, ResolveOutcome};

fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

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

    fn endpoint(&self) -> String {
        let base = self.args.target.trim_end_matches('/');
        let path = self.args.request_format.as_str().trim_start_matches('/');
        format!("{base}/{path}")
    }

    fn build_body(
        &self,
        request: &GenerationRequest,
        history: &[HistoryMessage],
    ) -> Result<Value, BackendError> {
        match self.args.request_format {
            RequestFormat::ChatCompletions => Ok(build_chat_body(&self.args, request, history)),
            RequestFormat::Completions => Ok(build_completions_body(&self.args, request, history)),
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
        let url = format!("{}/v1/models", self.args.target.trim_end_matches('/'));
        let mut req = client.get(&url);
        if let Some(key) = &self.args.api_key {
            req = req.bearer_auth(key);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| BackendError::Http(e.to_string()))?;
        if !resp.status().is_success() {
            return Ok(None);
        }
        let data: Value = resp
            .json()
            .await
            .map_err(|e| BackendError::Http(e.to_string()))?;
        let id = data
            .pointer("/data/0/id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        Ok(id)
    }
}

fn normalize_args(mut args: OpenaiHttpBackendArgs) -> OpenaiHttpBackendArgs {
    args.target = args
        .target
        .trim_end_matches('/')
        .trim_end_matches("/v1")
        .to_string();
    args
}

fn text_content_parts(text: &str) -> Value {
    // Match Python GuideLLM chat message content shape for extract scripts.
    json!([{ "type": "text", "text": text }])
}

fn encode_request_args(body: &Value, stream: bool) -> String {
    serde_json::to_string(&json!({
        "method": null,
        "stream": stream,
        "headers": null,
        "params": null,
        "body": body,
        "files": null,
        "content": null,
    }))
    .unwrap_or_else(|_| "{}".into())
}

fn build_chat_body(
    args: &OpenaiHttpBackendArgs,
    request: &GenerationRequest,
    history: &[HistoryMessage],
) -> Value {
    if let Some(recorded) = &request.messages {
        let mut body = Map::new();
        if !args.model.is_empty() {
            body.insert("model".into(), json!(args.model));
        }
        body.insert("messages".into(), Value::Array(recorded.clone()));
        body.insert("stream".into(), json!(args.stream));
        if args.stream {
            body.insert(
                "stream_options".into(),
                json!({
                    "include_usage": true,
                    "continuous_usage_stats": true,
                }),
            );
        }
        if let Some(max) = request.output_metrics.text_tokens.or(args.max_tokens) {
            body.insert("max_completion_tokens".into(), json!(max));
            body.insert("max_tokens".into(), json!(max));
            body.insert("ignore_eos".into(), json!(true));
            body.insert("stop".into(), Value::Null);
        }
        return Value::Object(body);
    }

    let mut messages = Vec::new();
    if let Some(prefix) = &request.prefix {
        if history.is_empty() {
            messages.push(json!({"role": "system", "content": text_content_parts(prefix)}));
        }
    }
    for h in history {
        messages.push(json!({"role": h.role, "content": text_content_parts(&h.content)}));
    }
    if let Some(text) = &request.text {
        messages.push(json!({"role": "user", "content": text_content_parts(text)}));
    }

    let mut body = Map::new();
    if !args.model.is_empty() {
        body.insert("model".into(), json!(args.model));
    }
    body.insert("messages".into(), Value::Array(messages));
    body.insert("stream".into(), json!(args.stream));
    if args.stream {
        body.insert(
            "stream_options".into(),
            json!({
                "include_usage": true,
                "continuous_usage_stats": true,
            }),
        );
    }
    if let Some(max) = request.output_metrics.text_tokens.or(args.max_tokens) {
        body.insert("max_completion_tokens".into(), json!(max));
        body.insert("max_tokens".into(), json!(max));
        // Match Python synthetic fixed-output behavior on vLLM.
        body.insert("ignore_eos".into(), json!(true));
        body.insert("stop".into(), Value::Null);
    }
    Value::Object(body)
}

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
        prompt.push_str(&format!("{}: {}\n", h.role, h.content));
    }
    if let Some(text) = &request.text {
        prompt.push_str(text);
    }

    let mut body = Map::new();
    if !args.model.is_empty() {
        body.insert("model".into(), json!(args.model));
    }
    body.insert("prompt".into(), json!(prompt));
    body.insert("stream".into(), json!(args.stream));
    if args.stream {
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
    Value::Object(body)
}

#[derive(Default)]
struct StreamState {
    text: String,
    usage: Option<Value>,
    response_metrics: Option<Value>,
    response_id: Option<String>,
    token_iterations: u64,
    first_token_at: Option<f64>,
    first_output_token_at: Option<f64>,
    last_token_at: Option<f64>,
    request_start: Option<f64>,
}

impl StreamState {
    fn add_line(&mut self, line: &str, is_chat: bool) -> bool {
        let line = line.trim();
        if line.is_empty() {
            return false;
        }
        if !line.starts_with("data:") {
            return false;
        }
        let data = line.trim_start_matches("data:").trim();
        if data == "[DONE]" {
            return true;
        }
        let Ok(chunk) = serde_json::from_str::<Value>(data) else {
            return false;
        };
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
        if let Some(content) = content {
            if !content.is_empty() {
                let t = now();
                if self.first_token_at.is_none() {
                    self.first_token_at = Some(t);
                }
                if self.first_output_token_at.is_none() {
                    self.first_output_token_at = Some(t);
                }
                self.last_token_at = Some(t);
                self.token_iterations += 1;
                self.text.push_str(&content);
            }
        }
        false
    }

    fn compile(&self, request: &GenerationRequest) -> GenerationResponse {
        let (input, output) = extract_metrics(self.usage.as_ref(), &self.text);
        GenerationResponse {
            request_id: Some(request.request_id.clone()),
            response_id: self.response_id.clone(),
            text: Some(self.text.clone()),
            input_metrics: input,
            output_metrics: output,
            response_metrics: self.response_metrics.clone(),
        }
    }
}

fn extract_metrics(usage: Option<&Value>, text: &str) -> (UsageMetrics, UsageMetrics) {
    let mut input = UsageMetrics::default();
    let mut output = UsageMetrics::default();
    if let Some(u) = usage {
        if let Some(p) = u
            .pointer("/prompt_tokens_details/prompt_tokens")
            .and_then(|v| v.as_u64())
            .or_else(|| u.get("prompt_tokens").and_then(|v| v.as_u64()))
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
        if let Some(c) = u
            .pointer("/completion_tokens_details/completion_tokens")
            .and_then(|v| v.as_u64())
            .or_else(|| u.get("completion_tokens").and_then(|v| v.as_u64()))
        {
            output.text_tokens = Some(c);
            output.total_tokens = Some(c);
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

        self.client = Some(
            builder
                .build()
                .map_err(|e| BackendError::Http(e.to_string()))?,
        );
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
        let url = format!("{}/v1/models", self.args.target.trim_end_matches('/'));
        let mut req = client.get(&url);
        if let Some(key) = &self.args.api_key {
            req = req.bearer_auth(key);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| BackendError::Validation(e.to_string()))?;
        if !resp.status().is_success() {
            return Err(BackendError::Validation(format!(
                "models endpoint returned {}",
                resp.status()
            )));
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

    async fn resolve(
        &self,
        request: &GenerationRequest,
        mut info: RequestInfo,
        history: &[HistoryMessage],
        cancel: tokio_util::sync::CancellationToken,
    ) -> Result<ResolveOutcome, BackendError> {
        let client = self.client.as_ref().ok_or(BackendError::NotStarted)?;
        let body = self.build_body(request, history)?;
        let request_args = Some(encode_request_args(&body, self.args.stream));
        let url = self.endpoint();

        info.status = RequestStatus::InProgress;
        info.timings.resolve_start = Some(now());
        info.history_len = history.len() as u64;

        let mut req = client.post(&url).json(&body);
        if let Some(key) = &self.args.api_key {
            req = req.bearer_auth(key);
        }

        let is_chat = matches!(self.args.request_format, RequestFormat::ChatCompletions);

        if !self.args.stream {
            let send = req.send();
            let resp = tokio::select! {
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
                r = send => r.map_err(|e| BackendError::Http(e.to_string()))?,
            };
            info.timings.request_start = Some(now());
            let status = resp.status();
            let data: Value = resp
                .json()
                .await
                .map_err(|e| BackendError::Http(e.to_string()))?;
            info.timings.request_end = Some(now());
            info.timings.resolve_end = Some(now());
            if !status.is_success() {
                info.status = RequestStatus::Errored;
                info.error = Some(format!("HTTP {status}: {data}"));
                return Ok(ResolveOutcome {
                    response: GenerationResponse::default(),
                    info,
                    request_args: request_args.clone(),
                });
            }
            let text = if is_chat {
                data.pointer("/choices/0/message/content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string()
            } else {
                data.pointer("/choices/0/text")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string()
            };
            let response_id = data.get("id").and_then(|v| v.as_str()).map(str::to_string);
            let (input, output) = extract_metrics(data.get("usage"), &text);
            info.status = RequestStatus::Completed;
            return Ok(ResolveOutcome {
                response: GenerationResponse {
                    request_id: Some(request.request_id.clone()),
                    response_id,
                    text: Some(text),
                    input_metrics: input,
                    output_metrics: output,
                    response_metrics: data.get("metrics").filter(|v| !v.is_null()).cloned(),
                },
                info,
                request_args: request_args.clone(),
            });
        }

        // Streaming path with cancel-safe partial compile.
        let send = req.send();
        let resp = tokio::select! {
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
            r = send => r.map_err(|e| BackendError::Http(e.to_string()))?,
        };

        info.timings.request_start = Some(now());
        if !resp.status().is_success() {
            let status = resp.status();
            let err_body = resp.text().await.unwrap_or_default();
            info.status = RequestStatus::Errored;
            info.error = Some(format!("HTTP {status}: {err_body}"));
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
                            while let Some(idx) = buffer.find('\n') {
                                let line = buffer[..idx].to_string();
                                buffer.drain(..=idx);
                                if state.add_line(&line, is_chat) {
                                    // Stream completed normally.
                                    info.timings.request_end = Some(now());
                                    apply_stream_timings(&mut info, &state);
                                    info.status = RequestStatus::Completed;
                                    info.timings.resolve_end = Some(now());
                                    return Ok(ResolveOutcome {
                                        response: state.compile(request),
                                        info,
                                        request_args: request_args.clone(),
                                    });
                                }
                            }
                        }
                        Some(Err(e)) => {
                            if cancel.is_cancelled() {
                                cancelled = true;
                                break;
                            }
                            warn!(error = %e, "stream read error");
                            info.status = RequestStatus::Errored;
                            info.error = Some(e.to_string());
                            info.timings.request_end = Some(now());
                            info.timings.resolve_end = Some(now());
                            apply_stream_timings(&mut info, &state);
                            return Ok(ResolveOutcome {
                                response: state.compile(request),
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
        for line in buffer.lines() {
            let _ = state.add_line(line, is_chat);
        }

        apply_stream_timings(&mut info, &state);
        info.timings.request_end = Some(now());
        info.timings.resolve_end = Some(now());

        // Critical: compile partial usage before surfacing cancel.
        let response = state.compile(request);
        if cancelled || cancel.is_cancelled() {
            debug!(
                tokens = ?response.output_metrics.text_tokens,
                "compiled partial streaming response on cancel"
            );
            info.status = RequestStatus::Cancelled;
        } else {
            info.status = RequestStatus::Completed;
        }
        Ok(ResolveOutcome {
            response,
            info,
            request_args: request_args.clone(),
        })
    }
}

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
        }];
        let body = build_chat_body(&args, &request, &history);
        assert_eq!(body["model"], "m");
        assert_eq!(body["stream"], true);
        assert_eq!(body["stream_options"]["include_usage"], true);
        assert_eq!(body["max_tokens"], 5);
        assert_eq!(body["messages"][0]["content"][0]["text"], "prev");
        assert_eq!(body["messages"][1]["content"][0]["text"], "next");
    }
}
