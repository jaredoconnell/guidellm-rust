//! Per-endpoint request bodies and response decoding.

mod audio;
mod embeddings;
mod pooling;
mod responses;

pub(crate) use audio::{build_audio_transcription_body, decode_audio, AudioUpload};
pub(crate) use embeddings::build_embeddings_body;
pub(crate) use pooling::build_pooling_body;
pub(crate) use responses::build_responses_body;

use guidellm_schemas::{CapturedEvent, ToolCall};
use serde_json::Value;

/// Which usage field names a decoded payload uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UsageStyle {
    /// `prompt_tokens` / `completion_tokens`.
    Chat,
    /// `input_tokens` / `output_tokens`.
    Responses,
    /// `prompt_tokens` only. Output metrics stay unset.
    Embeddings,
    /// Audio transcription/translation usage, aligned to chat keys first.
    Transcription,
}

/// Fields pulled out of one HTTP response body.
#[derive(Debug, Clone)]
pub(crate) struct Decoded {
    pub text: Option<String>,
    pub reasoning: Option<String>,
    pub tool_calls: Option<Vec<ToolCall>>,
    pub response_id: Option<String>,
    pub usage: Option<Value>,
    pub response_metrics: Option<Value>,
    pub usage_style: UsageStyle,
    /// Raw audio events captured for deferred finalization.
    pub audio_events: Vec<CapturedEvent>,
}

/// One Responses SSE `data:` line, applied by the shared stream accumulator.
#[derive(Debug, Clone)]
pub(crate) struct SseStep {
    pub done: bool,
    /// Terminal failure carried by the event (e.g. `response.failed`), or a
    /// contract violation such as malformed JSON.
    pub error: Option<String>,
    pub text_delta: Option<String>,
    pub reasoning_delta: Option<String>,
    pub tool_start: Option<ToolStart>,
    pub tool_arguments: Option<ToolArguments>,
    pub usage: Option<Value>,
    pub response_id: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct ToolStart {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone)]
pub(crate) struct ToolArguments {
    pub index: usize,
    /// Replace the accumulated string when the server sends the final payload.
    pub replace: bool,
    pub text: String,
}

pub(crate) fn decode_responses(data: &Value) -> Decoded {
    responses::decode(data)
}

pub(crate) fn decode_embeddings(data: &Value) -> Decoded {
    embeddings::decode(data)
}

pub(crate) fn decode_pooling(data: &Value) -> Decoded {
    pooling::decode(data)
}

pub(crate) fn responses_sse_line(line: &str) -> Option<SseStep> {
    responses::sse_line(line)
}
