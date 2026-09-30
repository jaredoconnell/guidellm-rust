use async_trait::async_trait;
use guidellm_schemas::{GenerationRequest, GenerationResponse, RequestInfo};

#[derive(Debug, thiserror::Error)]
pub enum BackendError {
    #[error("http error: {0}")]
    Http(String),
    #[error("backend not started")]
    NotStarted,
    #[error("validation failed: {0}")]
    Validation(String),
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

#[derive(Debug, Clone)]
pub struct HistoryMessage {
    pub role: String,
    pub content: String,
}
