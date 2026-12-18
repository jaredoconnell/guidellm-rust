//! Per-request stats matching Python `GenerativeRequestStats` JSON shape.
//!
//! Measured wire values and post-computed audio values stay separate at
//! runtime (`ReportUsageMetrics`); the custom serializer joins them only when
//! producing the Python-shaped report.

use serde::de::{self, MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use crate::{
    DerivedAudioMetrics, OutputMedia, RequestInfo, RequestResult, RequestStatus, ResolvedUsage,
    UsageMetrics,
};

/// Measured usage plus derived audio measurements for one direction.
#[derive(Debug, Clone, Default)]
pub struct ReportUsageMetrics {
    /// Wire-reported / request-estimated usage.
    pub measured: UsageMetrics,
    /// Post-computed audio values. Kept separate on purpose.
    pub derived_audio: DerivedAudioMetrics,
}

impl ReportUsageMetrics {
    pub fn measured_only(measured: UsageMetrics) -> Self {
        Self {
            measured,
            derived_audio: DerivedAudioMetrics::default(),
        }
    }

    /// Precedence for overlapping fields: server-reported wins over derived.
    pub fn resolved_audio_samples(&self) -> Option<u64> {
        self.measured
            .audio_samples
            .or_else(|| self.derived_audio.resolved_samples())
    }

    pub fn resolved_audio_seconds(&self) -> Option<f64> {
        self.measured
            .audio_seconds
            .or_else(|| self.derived_audio.resolved_seconds())
    }

    pub fn resolved_audio_bytes(&self) -> Option<u64> {
        self.measured
            .audio_bytes
            .or_else(|| self.derived_audio.resolved_bytes())
    }

    fn to_value(&self) -> Value {
        let mut map = match serde_json::to_value(&self.measured) {
            Ok(Value::Object(map)) => map,
            _ => Map::new(),
        };
        if let Some(value) = self.resolved_audio_samples() {
            map.insert("audio_samples".into(), Value::from(value));
        }
        if let Some(value) = self.resolved_audio_seconds() {
            map.insert("audio_seconds".into(), Value::from(value));
        }
        if let Some(value) = self.resolved_audio_bytes() {
            map.insert("audio_bytes".into(), Value::from(value));
        }
        if let Some(value) = self.derived_audio.ttfp_ms {
            map.insert("audio_ttfp_ms".into(), Value::from(value));
        }
        if let Some(value) = self.derived_audio.rtf {
            map.insert("audio_rtf".into(), Value::from(value));
        }
        if let Some(value) = self.derived_audio.underrun_seconds {
            map.insert("audio_underrun_seconds".into(), Value::from(value));
        }
        if let Some(value) = self.derived_audio.continuity_ok {
            map.insert("audio_continuity_ok".into(), Value::from(u8::from(value)));
        }
        Value::Object(map)
    }

    fn from_value(value: Value) -> Self {
        let measured: UsageMetrics = serde_json::from_value(value.clone()).unwrap_or_default();
        let mut derived = DerivedAudioMetrics::default();
        if let Some(v) = value.get("audio_ttfp_ms").and_then(Value::as_f64) {
            derived.ttfp_ms = Some(v);
        }
        if let Some(v) = value.get("audio_rtf").and_then(Value::as_f64) {
            derived.rtf = Some(v);
        }
        if let Some(v) = value.get("audio_underrun_seconds").and_then(Value::as_f64) {
            derived.underrun_seconds = Some(v);
        }
        if let Some(v) = value.get("audio_continuity_ok").and_then(Value::as_u64) {
            derived.continuity_ok = Some(v != 0);
        }
        Self {
            measured,
            derived_audio: derived,
        }
    }
}

impl Serialize for ReportUsageMetrics {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.to_value() {
            Value::Object(map) => {
                let mut ser = serializer.serialize_map(Some(map.len()))?;
                for (key, value) in map {
                    ser.serialize_entry(&key, &value)?;
                }
                ser.end()
            }
            other => other.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for ReportUsageMetrics {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = ReportUsageMetrics;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a usage metrics object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Self::Value, A::Error> {
                let mut map = Map::new();
                while let Some((key, value)) = access.next_entry::<String, Value>()? {
                    map.insert(key, value);
                }
                Ok(ReportUsageMetrics::from_value(Value::Object(map)))
            }
        }
        deserializer.deserialize_map(V).map_err(de::Error::custom)
    }
}

/// One request's stats as written under `benchmark.requests.{successful,errored,incomplete}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerativeRequestStats {
    #[serde(rename = "type_")]
    pub type_: String,
    pub request_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_id: Option<String>,
    /// JSON string of backend arguments (`{"method", "stream", "body", ...}`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_args: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_output: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<serde_json::Value>,
    /// Generated media packets (retention policy may clear these).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_media: Option<Vec<OutputMedia>>,
    pub info: RequestInfo,
    pub input_metrics: ReportUsageMetrics,
    pub output_metrics: ReportUsageMetrics,
    /// Backend-reported per-request metrics, unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_metrics: Option<serde_json::Value>,
    // Computed fields (Python @computed_field) — stored so JSON matches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_start_time: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_end_time: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_latency: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_cache_hit_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_to_first_token_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_per_output_token_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inter_token_latency_ms: Option<f64>,
    /// Report-only audio RTF: derived value or request-latency fallback.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_rtf: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens_per_second: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tokens_per_second: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_to_first_output_token_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iter_tokens_per_iteration: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tokens_per_iteration: Option<f64>,
    /// `request_start - targeted_start`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_dispatch_delay: Option<f64>,
    /// Wait caused by a predecessor that was still running at the target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_predecessor_delay: Option<f64>,
    /// Dispatch delay that is not predecessor delay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_scheduling_delay: Option<f64>,
    /// `request_end - targeted_start`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_scheduled_latency: Option<f64>,
    /// Text-token fallback used for TPOT/ITL; internal, not serialized.
    #[serde(skip)]
    pub output_text_tokens: Option<u64>,
}

/// Status-bucketed request samples, matching Python `benchmark.requests`.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BenchmarkRequests {
    #[serde(default)]
    pub successful: Vec<GenerativeRequestStats>,
    #[serde(default)]
    pub errored: Vec<GenerativeRequestStats>,
    #[serde(default)]
    pub incomplete: Vec<GenerativeRequestStats>,
    /// Python writes `null` for the combined bucket.
    #[serde(default)]
    pub total: Option<()>,
}

impl GenerativeRequestStats {
    /// Build report-ready stats from a terminal request result.
    ///
    /// Input usage merges the request estimate and the response, preferring
    /// whichever side `prefer_response_metrics` selects. Output usage is stricter:
    /// incomplete requests keep no output, audio-only responses force
    /// `ServerOnly`, and only `AllowRequestFallback` may use request estimates.
    pub fn from_result(result: &RequestResult, prefer_response_metrics: bool) -> Self {
        let completed = result.info.status == RequestStatus::Completed;
        let resolved = match &result.response {
            Some(resp) => {
                let policy = if resp.audio.as_ref().is_some_and(|audio| audio.audio_only) {
                    crate::OutputMetricPolicy::ServerOnly
                } else {
                    resp.output_policy
                };
                resp.resolve_usage(
                    &result.request,
                    prefer_response_metrics,
                    completed,
                    result.info.timings.token_iterations,
                    policy,
                )
            }
            None if completed => ResolvedUsage {
                input: result.request.input_metrics.clone(),
                output: result.request.output_metrics.clone(),
                output_text_tokens: result.request.output_metrics.text_tokens,
                input_source: crate::UsageSource::RequestEstimate,
                output_source: crate::UsageSource::RequestEstimate,
            },
            None => ResolvedUsage {
                input: result.request.input_metrics.clone(),
                output: UsageMetrics::default(),
                output_text_tokens: None,
                input_source: crate::UsageSource::RequestEstimate,
                output_source: crate::UsageSource::None,
            },
        };
        Self::from_resolved(result, resolved)
    }

    /// Build stats from usage that a caller already resolved (avoids a second
    /// policy resolution in the accumulator).
    ///
    /// `resolved` is authoritative: it must already reflect the output policy.
    /// Computed fields come from request timings, and missing token counts stay
    /// `None` rather than being zero-filled. The only fallback is stream
    /// iterations for completed requests whose policy allows request estimates.
    pub fn from_resolved(result: &RequestResult, resolved: ResolvedUsage) -> Self {
        Self::from_resolved_with_payloads(result, resolved, true)
    }

    /// Like [`Self::from_resolved`], but optionally omits the heavyweight
    /// payload fields (`request_args`, output text, reasoning, tool calls, and
    /// media). Metrics aggregation and non-sampled report records pass `false`
    /// so rejected samples never retain payload copies.
    pub fn from_resolved_with_payloads(
        result: &RequestResult,
        resolved: ResolvedUsage,
        include_payloads: bool,
    ) -> Self {
        let mut info = result.info.clone();
        info.started_at = info.timings.request_start.or(info.timings.resolve_start);
        info.completed_at = info.timings.request_end.or(info.timings.resolve_end);

        let response = result.response.as_ref();
        let completed = result.info.status == RequestStatus::Completed;
        let finalized = response.and_then(|resp| resp.audio.as_ref());
        let audio_only = finalized.is_some_and(|audio| audio.audio_only);
        let derived_audio = finalized
            .map(|audio| audio.metrics.clone())
            .unwrap_or_default();

        let prompt_tokens = resolved.input.known_total_tokens();
        // Fall back to stream iterations only for completed requests where the
        // request-estimate policy applies. Incomplete and `ServerOnly` responses
        // (including audio-only speech) must not report fabricated text tokens.
        let allow_request_fallback = match response {
            Some(resp) => {
                !audio_only && resp.output_policy == crate::OutputMetricPolicy::AllowRequestFallback
            }
            None => completed,
        };
        let output_tokens = resolved.output.known_total_tokens().or_else(|| {
            let n = result.info.timings.token_iterations;
            if completed && allow_request_fallback && n > 0 {
                Some(n)
            } else {
                None
            }
        });
        let total_tokens = match (prompt_tokens, output_tokens) {
            (None, None) => None,
            (p, o) => Some(p.unwrap_or(0) + o.unwrap_or(0)),
        };
        let cached_tokens = resolved.input.cached_tokens;
        let prefix_cache_hit_rate = match (cached_tokens, prompt_tokens) {
            (Some(cached), Some(prompt)) if prompt > 0 => Some(cached as f64 / prompt as f64),
            _ => None,
        };

        let start = result.info.timings.request_start;
        let end = result.info.timings.request_end;
        let request_latency = match (start, end) {
            (Some(s), Some(e)) => Some(e - s),
            _ => None,
        };
        let request_start_time = start.or(result.info.timings.resolve_start);
        let request_end_time = end.or(result.info.timings.resolve_end);

        let first_token = result.info.timings.first_token_iteration;
        let last_token = result.info.timings.last_token_iteration;
        let first_output = result.info.timings.first_output_token_iteration;
        let token_iterations = result.info.timings.token_iterations;
        let output_text_tokens = resolved.output_text_tokens;

        let time_to_first_token_ms = match (first_token, start) {
            (Some(f), Some(s)) => Some(1000.0 * (f - s)),
            _ => None,
        };
        let time_to_first_output_token_ms = match (first_output, start) {
            (Some(f), Some(s)) => Some(1000.0 * (f - s)),
            _ => None,
        };
        let time_per_output_token_ms =
            match (start, last_token.or(request_end_time), output_text_tokens) {
                (Some(s), Some(last), Some(out)) if out > 0 => {
                    Some(1000.0 * (last - s) / out as f64)
                }
                _ => None,
            };
        let inter_token_latency_ms = match (first_token, last_token, output_text_tokens) {
            (Some(f), Some(l), Some(out)) if out > 1 => Some(1000.0 * (l - f) / (out - 1) as f64),
            _ => None,
        };
        let tokens_per_second = match (request_latency, total_tokens) {
            (Some(lat), Some(tok)) if lat > 0.0 => Some(tok as f64 / lat),
            _ => None,
        };
        let output_tokens_per_second = match (request_latency, output_tokens) {
            (Some(lat), Some(tok)) if lat > 0.0 => Some(tok as f64 / lat),
            _ => None,
        };
        let iter_tokens_per_iteration = match (output_tokens, token_iterations) {
            (Some(out), iters) if out > 1 && iters > 1 => {
                Some((out - 1) as f64 / (iters - 1) as f64)
            }
            _ => None,
        };
        let output_tokens_per_iteration = match (output_tokens, token_iterations) {
            (Some(out), iters) if iters >= 1 => Some(out as f64 / iters as f64),
            _ => None,
        };
        let targeted = result.info.timings.targeted_start;
        let request_dispatch_delay = match (start, targeted) {
            (Some(s), Some(t)) => Some(s - t),
            _ => None,
        };
        let turn_predecessor_delay =
            request_dispatch_delay.map(|_| match result.info.timings.predecessor_completed {
                None => 0.0,
                Some(pred) => (start.unwrap_or(pred).min(pred) - targeted.unwrap_or(pred)).max(0.0),
            });
        let turn_scheduling_delay = match (request_dispatch_delay, turn_predecessor_delay) {
            (Some(dispatch), Some(pred)) => Some(dispatch - pred),
            _ => None,
        };
        let request_scheduled_latency = match (end, targeted) {
            (Some(e), Some(t)) => Some(e - t),
            _ => None,
        };

        // Report-only resolution for overlapping audio fields.
        let mut output_report = ReportUsageMetrics {
            measured: resolved.output.clone(),
            derived_audio,
        };
        if audio_only {
            output_report.measured.text_tokens = None;
            output_report.measured.text_words = None;
            output_report.measured.text_characters = None;
        }
        let audio_rtf = output_report.derived_audio.rtf.or_else(|| {
            let duration = output_report.resolved_audio_seconds()?;
            if duration <= 0.0 {
                return None;
            }
            request_latency.map(|latency| latency / duration)
        });
        if audio_rtf.is_some() {
            output_report.derived_audio.rtf = audio_rtf;
        }

        let response_id = response
            .and_then(|r| r.response_id.clone())
            .or_else(|| response.and_then(|r| r.request_id.clone()));

        Self {
            type_: "generative_request_stats".into(),
            request_id: result.request.request_id.clone(),
            response_id,
            request_args: include_payloads
                .then(|| {
                    result.request_args.clone().or_else(|| {
                        // Fallback: serialize stored request arguments if backend didn't set args.
                        serde_json::to_string(&result.request.arguments).ok()
                    })
                })
                .flatten(),
            output: include_payloads
                .then(|| response.and_then(|r| r.text.clone()))
                .flatten(),
            reasoning_output: include_payloads
                .then(|| response.and_then(|r| r.reasoning_text.clone()))
                .flatten(),
            tool_calls: include_payloads
                .then(|| {
                    response.and_then(|response| {
                        response.tool_calls.as_ref().and_then(|calls| {
                            if calls.is_empty() {
                                None
                            } else {
                                serde_json::to_value(calls).ok()
                            }
                        })
                    })
                })
                .flatten(),
            output_media: include_payloads
                .then(|| response.and_then(|r| r.output_media.clone()))
                .flatten(),
            info,
            input_metrics: ReportUsageMetrics::measured_only(resolved.input),
            output_metrics: output_report,
            response_metrics: response.and_then(|r| r.response_metrics.clone()),
            request_start_time,
            request_end_time,
            request_latency,
            prompt_tokens,
            output_tokens,
            total_tokens,
            cached_tokens,
            prefix_cache_hit_rate,
            time_to_first_token_ms,
            time_per_output_token_ms,
            inter_token_latency_ms,
            audio_rtf,
            tokens_per_second,
            output_tokens_per_second,
            time_to_first_output_token_ms,
            iter_tokens_per_iteration,
            output_tokens_per_iteration,
            request_dispatch_delay,
            turn_predecessor_delay,
            turn_scheduling_delay,
            request_scheduled_latency,
            output_text_tokens,
        }
    }

    /// Drop payload fields that metrics and non-sampled report records do not
    /// need, keeping identifiers, timings, usage, metrics, and metadata.
    pub fn clear_payload(&mut self) {
        self.request_args = None;
        self.output = None;
        self.reasoning_output = None;
        self.tool_calls = None;
        self.output_media = None;
    }

    /// `(timestamp, token_count)` for prompt processing, or `None` when no
    /// timestamp is available.
    pub fn prompt_tokens_timing(&self) -> Option<(f64, f64)> {
        let at = self
            .info
            .timings
            .first_token_iteration
            .or(self.request_end_time)?;
        Some((at, self.prompt_tokens.unwrap_or(0) as f64))
    }

    /// `(timestamp, token_count)` for streamed iterations after the first.
    pub fn iter_tokens_timings(&self) -> Vec<(f64, f64)> {
        let (Some(first), Some(last)) = (
            self.info.timings.first_token_iteration,
            self.info.timings.last_token_iteration,
        ) else {
            return Vec::new();
        };
        let iterations = self.info.timings.token_iterations;
        let Some(per_iteration) = self.iter_tokens_per_iteration else {
            return Vec::new();
        };
        if iterations <= 1 {
            return Vec::new();
        }
        (1..iterations)
            .map(|index| {
                (
                    first + (last - first) * index as f64 / (iterations - 1) as f64,
                    per_iteration,
                )
            })
            .collect()
    }

    /// `(timestamp, token_count)` for output generation, matching Python's
    /// `output_tokens_timings` fallback when iteration timing is unavailable.
    pub fn output_tokens_timings(&self) -> Vec<(f64, f64)> {
        let first = self.info.timings.first_token_iteration;
        let last = self.info.timings.last_token_iteration;
        let iterations = self.info.timings.token_iterations;
        match (first, last) {
            (Some(first), Some(_)) if iterations > 1 => {
                let mut timings = vec![(
                    first,
                    if self.output_tokens.unwrap_or(0) > 0 {
                        1.0
                    } else {
                        0.0
                    },
                )];
                timings.extend(self.iter_tokens_timings());
                timings
            }
            (_, last) => {
                let Some(at) = last.or(self.request_end_time) else {
                    return Vec::new();
                };
                vec![(at, self.output_tokens.unwrap_or(0) as f64)]
            }
        }
    }

    /// Prompt timing followed by output timings.
    pub fn total_tokens_timings(&self) -> Vec<(f64, f64)> {
        let mut timings: Vec<(f64, f64)> = self.prompt_tokens_timing().into_iter().collect();
        timings.extend(self.output_tokens_timings());
        timings
    }
}
