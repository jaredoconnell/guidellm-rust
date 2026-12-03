use serde::{Deserialize, Serialize};

use crate::{GenerationRequest, RequestInfo, ToolCall, ToolResultMessage, UsageMetrics};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct GenerationResponse {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    /// Server response id when available (e.g. chatcmpl-...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Reasoning/chain-of-thought text emitted before content.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_text: Option<String>,
    #[serde(default)]
    pub input_metrics: UsageMetrics,
    #[serde(default)]
    pub output_metrics: UsageMetrics,
    /// Backend `metrics` object, passed through when the server sends one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_metrics: Option<serde_json::Value>,
    /// Parsed assistant tool calls. Omitted from JSON when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Tool-role messages this turn sent, so later history can replay them.
    /// Not part of the report schema.
    #[serde(default, skip_serializing)]
    pub injected_tool_messages: Vec<ToolResultMessage>,
}

impl GenerationResponse {
    /// Compile stats preferring server-reported metrics when available.
    pub fn compile_stats(
        &self,
        request: &GenerationRequest,
        prefer_response_metrics: bool,
        completed: bool,
        token_iterations: u64,
    ) -> (UsageMetrics, UsageMetrics) {
        let mut input = request.input_metrics.clone();
        let mut output = if completed {
            request.output_metrics.clone()
        } else {
            // Incomplete: do not count planned max_tokens as produced.
            UsageMetrics::default()
        };

        if prefer_response_metrics {
            input.merge_prefer_other(&self.input_metrics);
            output.merge_prefer_other(&self.output_metrics);
        } else {
            let mut resp_in = self.input_metrics.clone();
            resp_in.merge_prefer_other(&input);
            input = resp_in;
            let mut resp_out = self.output_metrics.clone();
            resp_out.merge_prefer_other(&output);
            output = resp_out;
        }

        // Fallback: assume each stream iteration is one token.
        if output.total_tokens.is_none() && output.text_tokens.is_none() && token_iterations > 0 {
            output.text_tokens = Some(token_iterations);
            output.total_tokens = Some(token_iterations);
        }

        if let Some(text) = &self.text {
            if output.text_characters.is_none() {
                output.text_characters = Some(text.chars().count() as u64);
            }
            if output.text_words.is_none() {
                output.text_words = Some(text.split_whitespace().count() as u64);
            }
        }

        (input, output)
    }
}

/// One completed request event for the accumulator.
#[derive(Debug, Clone)]
pub struct RequestResult {
    pub request: GenerationRequest,
    pub response: Option<GenerationResponse>,
    pub info: RequestInfo,
    /// JSON string of the outbound backend arguments (Python `request_args`).
    pub request_args: Option<String>,
}
