//! Deterministic backend for scheduler and benchmark tests.

use async_trait::async_trait;
use guidellm_schemas::{
    GenerationRequest, GenerationResponse, RequestInfo, RequestStatus, UsageMetrics,
};
use tokio_util::sync::CancellationToken;

use crate::{Backend, BackendError, HistoryMessage, ResolveOutcome};

/// Returns a fixed successful (or errored) completion for every resolve.
#[derive(Debug, Clone)]
pub struct ScriptedBackend {
    pub model: Option<String>,
    /// When true, `resolve` returns [`BackendError::Http`].
    pub fail: bool,
}

impl Default for ScriptedBackend {
    fn default() -> Self {
        Self {
            model: Some("scripted".into()),
            fail: false,
        }
    }
}

#[async_trait]
impl Backend for ScriptedBackend {
    async fn process_startup(&mut self) -> Result<(), BackendError> {
        Ok(())
    }

    async fn process_shutdown(&mut self) -> Result<(), BackendError> {
        Ok(())
    }

    async fn validate(&self) -> Result<(), BackendError> {
        Ok(())
    }

    fn default_model(&self) -> Option<String> {
        self.model.clone()
    }

    async fn resolve(
        &self,
        request: &GenerationRequest,
        mut info: RequestInfo,
        _history: &[HistoryMessage],
        cancel: CancellationToken,
    ) -> Result<ResolveOutcome, BackendError> {
        if cancel.is_cancelled() {
            info.status = RequestStatus::Cancelled;
            return Ok(ResolveOutcome {
                response: GenerationResponse::default(),
                info,
                request_args: None,
            });
        }
        if self.fail {
            return Err(BackendError::Http("scripted failure".into()));
        }
        let in_tokens = request.input_metrics.total_tokens.unwrap_or(1);
        let out_tokens = request.output_metrics.total_tokens.unwrap_or(1).max(1);
        let start = 1_000.0;
        info.status = RequestStatus::Completed;
        info.timings.request_start = Some(start);
        info.timings.first_token_iteration = Some(start + 0.05);
        info.timings.last_token_iteration = Some(start + 0.05 + 0.01 * out_tokens as f64);
        info.timings.request_end = Some(start + 0.2);
        info.timings.resolve_start = Some(start);
        info.timings.resolve_end = Some(start + 0.2);
        Ok(ResolveOutcome {
            response: GenerationResponse {
                text: Some("ok".into()),
                input_metrics: UsageMetrics::from_text_tokens(in_tokens),
                output_metrics: UsageMetrics::from_text_tokens(out_tokens),
                ..Default::default()
            },
            info,
            request_args: Some(
                r#"{"method":null,"stream":true,"headers":null,"params":null,"body":{},"files":null,"content":null}"#
                    .into(),
            ),
        })
    }
}
