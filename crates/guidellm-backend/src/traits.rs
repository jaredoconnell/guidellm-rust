use async_trait::async_trait;
use guidellm_schemas::{GenerationRequest, GenerationResponse, RequestInfo, ToolCall, TurnType};
use serde_json::Value;

#[derive(Debug, thiserror::Error)]
pub enum BackendError {
    #[error("http error: {0}")]
    Http(String),
    #[error("backend not started")]
    NotStarted,
    #[error("validation failed: {0}")]
    Validation(String),
    /// Health validation failure. Display matches upstream's fixed message;
    /// `detail` keeps the transport/status information for logs.
    #[error(
        "Backend validation request failed. Could not connect to the server or \
         validate the backend configuration."
    )]
    ValidationFailed { detail: String },
    #[error("unsupported request format: {0}")]
    UnsupportedFormat(String),
    #[error("cancelled")]
    Cancelled,
    #[error("{0}")]
    Other(String),
}

/// Completed or partially completed resolve result.
#[derive(Debug)]
pub struct ResolveOutcome {
    pub response: GenerationResponse,
    pub info: RequestInfo,
    /// JSON string of outbound args (`method`/`stream`/`body`/...), Python-compatible.
    pub request_args: Option<String>,
}

#[async_trait]
pub trait Backend: Send + Sync {
    async fn process_startup(&mut self) -> Result<(), BackendError>;
    async fn process_shutdown(&mut self) -> Result<(), BackendError>;
    async fn validate(&self) -> Result<(), BackendError>;
    fn default_model(&self) -> Option<String>;

    /// Best-effort model id when the CLI omitted `model=`.
    ///
    /// The default returns [`Self::default_model`]. HTTP backends may query `/v1/models`.
    async fn discover_model(&self) -> Result<Option<String>, BackendError> {
        Ok(self.default_model())
    }

    /// Resolve one generation request with optional conversation history.
    /// On cancel, still returns Ok with partial response when possible and
    /// `info.status == Cancelled`.
    async fn resolve(
        &self,
        request: &GenerationRequest,
        info: RequestInfo,
        history: &[HistoryMessage],
        cancel: tokio_util::sync::CancellationToken,
    ) -> Result<ResolveOutcome, BackendError>;
}

#[derive(Debug, Clone, Default)]
pub struct HistoryMessage {
    pub role: String,
    pub content: String,
    pub tool_calls: Option<Vec<ToolCall>>,
    pub tool_call_id: Option<String>,
    /// Server id of this turn's response, used as `previous_response_id`.
    pub response_id: Option<String>,
    /// Turn type of the request that produced this message, so formats that
    /// split assistant text from tool calls can replay both for injection turns.
    pub turn_type: TurnType,
}

/// One recorded chat message, preserving tool calls and tool-role ids.
pub fn history_from_recorded(value: &Value) -> Option<HistoryMessage> {
    let role = value.get("role")?.as_str()?.to_string();
    let content = match value.get("content") {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| {
                part.get("text")
                    .and_then(Value::as_str)
                    .or_else(|| part.get("content").and_then(Value::as_str))
            })
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    };
    let tool_calls = value
        .get("tool_calls")
        .and_then(|calls| serde_json::from_value(calls.clone()).ok());
    let tool_call_id = value
        .get("tool_call_id")
        .and_then(Value::as_str)
        .map(str::to_string);
    Some(HistoryMessage {
        role,
        content,
        tool_calls,
        tool_call_id,
        response_id: None,
        turn_type: TurnType::Standard,
    })
}
