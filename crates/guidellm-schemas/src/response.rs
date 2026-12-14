use serde::{Deserialize, Serialize};

use crate::{
    AudioCapture, FinalizedAudio, GenerationRequest, OutputMedia, OutputMetricPolicy, RequestInfo,
    ToolCall, ToolResultMessage, UsageMetrics, UsageSource,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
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
    /// Whether request-side output estimates may fill missing server values.
    #[serde(default)]
    pub output_policy: OutputMetricPolicy,
    /// Backend `metrics` object, passed through when the server sends one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_metrics: Option<serde_json::Value>,
    /// Parsed assistant tool calls. Omitted from JSON when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Generated non-text media (audio packets), populated by the finalizer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_media: Option<Vec<OutputMedia>>,
    /// Post-computed audio measurements. Internal; the report DTO carries them.
    #[serde(skip)]
    pub audio: Option<FinalizedAudio>,
    /// Raw capture recorded on the hot path; consumed by the finalizer.
    #[serde(skip)]
    pub audio_capture: Option<AudioCapture>,
    /// Tool-role messages this turn sent, so later history can replay them.
    /// Not part of the report schema.
    #[serde(default, skip_serializing)]
    pub injected_tool_messages: Vec<ToolResultMessage>,
}

impl Default for GenerationResponse {
    fn default() -> Self {
        Self {
            request_id: None,
            response_id: None,
            text: None,
            reasoning_text: None,
            input_metrics: UsageMetrics::default(),
            output_metrics: UsageMetrics::default(),
            output_policy: OutputMetricPolicy::AllowRequestFallback,
            response_metrics: None,
            tool_calls: None,
            output_media: None,
            audio: None,
            audio_capture: None,
            injected_tool_messages: Vec::new(),
        }
    }
}

/// Explicit result of combining measured response usage with request estimates.
#[derive(Debug, Clone, Default)]
pub struct ResolvedUsage {
    pub input: UsageMetrics,
    pub output: UsageMetrics,
    pub output_text_tokens: Option<u64>,
    pub input_source: UsageSource,
    pub output_source: UsageSource,
}

fn has_values(usage: &UsageMetrics) -> bool {
    usage.text_tokens.is_some()
        || usage.text_words.is_some()
        || usage.text_characters.is_some()
        || usage.image_tokens.is_some()
        || usage.audio_tokens.is_some()
        || usage.video_tokens.is_some()
        || usage.total_tokens.is_some()
        || usage.unclassified_total_tokens.is_some()
        || usage.audio_samples.is_some()
        || usage.audio_seconds.is_some()
        || usage.audio_bytes.is_some()
        || usage.cached_tokens.is_some()
}

fn source_of(server: bool, request: bool) -> UsageSource {
    match (server, request) {
        (true, true) => UsageSource::Mixed,
        (true, false) => UsageSource::Server,
        (false, true) => UsageSource::RequestEstimate,
        (false, false) => UsageSource::None,
    }
}

impl GenerationResponse {
    /// Resolve measured usage against request estimates under an explicit policy.
    ///
    /// This is the only place request-side budgets may fill missing output
    /// values; derived audio measurements are never written here.
    pub fn resolve_usage(
        &self,
        request: &GenerationRequest,
        prefer_response_metrics: bool,
        completed: bool,
        token_iterations: u64,
        policy: OutputMetricPolicy,
    ) -> ResolvedUsage {
        let input_source = source_of(
            has_values(&self.input_metrics),
            has_values(&request.input_metrics),
        );
        let mut input = request.input_metrics.clone();
        if prefer_response_metrics {
            input.merge_prefer_other(&self.input_metrics);
        } else {
            let mut resp_in = self.input_metrics.clone();
            resp_in.merge_prefer_other(&input);
            input = resp_in;
        }

        let output_source;
        let mut output;
        match (completed, policy) {
            (false, _) => {
                // Incomplete: never count planned max_tokens as produced.
                output = UsageMetrics::default();
                output_source = UsageSource::None;
            }
            (true, OutputMetricPolicy::ServerOnly) => {
                output = self.output_metrics.clone();
                output_source = if has_values(&output) {
                    UsageSource::Server
                } else {
                    UsageSource::None
                };
            }
            (true, OutputMetricPolicy::AllowRequestFallback) => {
                let server = has_values(&self.output_metrics);
                let request_side = has_values(&request.output_metrics);
                if prefer_response_metrics {
                    output = request.output_metrics.clone();
                    output.merge_prefer_other(&self.output_metrics);
                } else {
                    output = self.output_metrics.clone();
                    output.merge_prefer_other(&request.output_metrics);
                }
                output_source = source_of(server, request_side);
            }
        }

        // Fallback: assume each stream iteration is one text token.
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

        let output_text_tokens = output.text_tokens.or_else(|| {
            let n = token_iterations;
            if n > 0 {
                Some(n)
            } else {
                None
            }
        });

        ResolvedUsage {
            input,
            output,
            output_text_tokens,
            input_source,
            output_source,
        }
    }

    /// Compatibility wrapper using the response's own policy.
    pub fn compile_stats(
        &self,
        request: &GenerationRequest,
        prefer_response_metrics: bool,
        completed: bool,
        token_iterations: u64,
    ) -> (UsageMetrics, UsageMetrics) {
        let resolved = self.resolve_usage(
            request,
            prefer_response_metrics,
            completed,
            token_iterations,
            self.output_policy,
        );
        (resolved.input, resolved.output)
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
