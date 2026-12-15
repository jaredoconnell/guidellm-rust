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

        let mut output_source;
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

        // Fallback: assume each stream iteration is one text token. This is a
        // request-side estimate, so it may not override the policy above: the
        // incomplete arm deliberately zeroes output, and `ServerOnly` responses
        // (including audio-only speech) must not invent text tokens.
        if completed
            && policy == OutputMetricPolicy::AllowRequestFallback
            && output.total_tokens.is_none()
            && output.text_tokens.is_none()
            && token_iterations > 0
        {
            output.text_tokens = Some(token_iterations);
            output.total_tokens = Some(token_iterations);
            if output_source == UsageSource::None {
                output_source = UsageSource::RequestEstimate;
            }
        }

        if let Some(text) = &self.text {
            if output.text_characters.is_none() {
                output.text_characters = Some(text.chars().count() as u64);
            }
            if output.text_words.is_none() {
                output.text_words = Some(text.split_whitespace().count() as u64);
            }
        }

        // `output_text_tokens` feeds token-weighted ITL/TPOT metrics, so it must
        // obey the same policy as `output`: no fabricated text for incomplete or
        // server-only responses.
        let output_text_tokens = output.text_tokens.or_else(|| {
            if completed
                && policy == OutputMetricPolicy::AllowRequestFallback
                && token_iterations > 0
            {
                Some(token_iterations)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> GenerationRequest {
        GenerationRequest::new("prompt", 4, Some(8))
    }

    /// A request with no output estimate, so the token-iteration fallback is the
    /// only possible source of output tokens.
    fn request_without_output() -> GenerationRequest {
        let mut request = request();
        request.output_metrics = UsageMetrics::default();
        request
    }

    /// The token-iteration fallback only applies to completed requests using the
    /// request-estimate policy; incomplete and server-only responses stay empty.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn token_iteration_fallback_respects_policy() {
        let response = GenerationResponse::default();
        let request = request_without_output();

        let incomplete = response.resolve_usage(
            &request,
            true,
            false,
            5,
            OutputMetricPolicy::AllowRequestFallback,
        );
        assert_eq!(incomplete.output.total_tokens, None);
        assert_eq!(incomplete.output.text_tokens, None);
        assert_eq!(incomplete.output_text_tokens, None);

        let server_only =
            response.resolve_usage(&request, true, true, 5, OutputMetricPolicy::ServerOnly);
        assert_eq!(server_only.output.total_tokens, None);
        assert_eq!(server_only.output.text_tokens, None);
        assert_eq!(server_only.output_text_tokens, None);

        let fallback = response.resolve_usage(
            &request,
            true,
            true,
            5,
            OutputMetricPolicy::AllowRequestFallback,
        );
        assert_eq!(fallback.output.total_tokens, Some(5));
        assert_eq!(fallback.output.text_tokens, Some(5));
        assert_eq!(fallback.output_text_tokens, Some(5));
    }

    fn result(status: crate::RequestStatus, policy: OutputMetricPolicy) -> RequestResult {
        RequestResult {
            request: request_without_output(),
            response: Some(GenerationResponse {
                output_policy: policy,
                ..Default::default()
            }),
            info: RequestInfo {
                status,
                timings: crate::RequestTimings {
                    resolve_start: Some(1.0),
                    resolve_end: Some(2.0),
                    request_start: Some(1.0),
                    request_end: Some(2.0),
                    token_iterations: 7,
                    ..Default::default()
                },
                ..Default::default()
            },
            request_args: None,
        }
    }

    /// `GenerativeRequestStats` must not re-introduce token-iteration output for
    /// incomplete or `ServerOnly` responses.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn request_stats_respect_output_policy() {
        let incomplete = crate::request_stats::GenerativeRequestStats::from_result(
            &result(
                crate::RequestStatus::Cancelled,
                OutputMetricPolicy::AllowRequestFallback,
            ),
            true,
        );
        assert_eq!(incomplete.output_tokens, None);

        let server_only = crate::request_stats::GenerativeRequestStats::from_result(
            &result(
                crate::RequestStatus::Completed,
                OutputMetricPolicy::ServerOnly,
            ),
            true,
        );
        assert_eq!(server_only.output_tokens, None);

        let fallback = crate::request_stats::GenerativeRequestStats::from_result(
            &result(
                crate::RequestStatus::Completed,
                OutputMetricPolicy::AllowRequestFallback,
            ),
            true,
        );
        assert_eq!(fallback.output_tokens, Some(7));
    }
}
