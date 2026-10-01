//! Metric-first report metrics matching Python `GenerativeMetrics`.
//!
//! The live run loop keeps the flat [`crate::GenerativeMetrics`] shape. This
//! module is what `benchmarks.json` stores so Python `model_validate` accepts it.

use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{json, Value};

use crate::{GenerativeRequestStats, PyDistribution, StatusDistribution, TurnMetrics, TurnTotals};

/// Input / output / total distributions inside a modality summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricsSummary {
    pub input: Option<StatusDistribution>,
    pub input_per_second: Option<StatusDistribution>,
    pub input_concurrency: Option<StatusDistribution>,
    pub output: Option<StatusDistribution>,
    pub output_per_second: Option<StatusDistribution>,
    pub output_concurrency: Option<StatusDistribution>,
    pub total: Option<StatusDistribution>,
    pub total_per_second: Option<StatusDistribution>,
    pub total_concurrency: Option<StatusDistribution>,
}

/// Python `GenerativeMetrics` as stored on each benchmark.
#[derive(Debug, Clone, Serialize)]
pub struct PythonGenerativeMetrics {
    pub request_totals: TurnTotals,
    pub requests_per_second: StatusDistribution,
    pub request_concurrency: StatusDistribution,
    pub request_latency: StatusDistribution,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_dispatch_delay: Option<StatusDistribution>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_scheduled_latency: Option<StatusDistribution>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_predecessor_delay: Option<StatusDistribution>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_scheduling_delay: Option<StatusDistribution>,
    pub request_streaming_iterations_count: StatusDistribution,
    pub prompt_token_count: StatusDistribution,
    pub output_token_count: StatusDistribution,
    pub total_token_count: StatusDistribution,
    pub time_to_first_token_ms: StatusDistribution,
    pub time_to_first_output_token_ms: StatusDistribution,
    pub time_per_output_token_ms: StatusDistribution,
    pub inter_token_latency_ms: StatusDistribution,
    pub time_to_last_round_trip_ms: StatusDistribution,
    pub avg_round_trip_time_ms: StatusDistribution,
    pub prompt_tokens_per_second: StatusDistribution,
    pub output_tokens_per_second: StatusDistribution,
    pub tokens_per_second: StatusDistribution,
    pub output_tokens_per_iteration: StatusDistribution,
    pub iter_tokens_per_iteration: StatusDistribution,
    pub text: Value,
    pub image: Value,
    pub video: Value,
    pub audio: Value,
    pub tool_call: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turns: Option<Vec<TurnMetrics>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slo_attainment: Option<f64>,
    #[serde(default)]
    pub slo_determined_requests: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_goodput: Option<StatusDistribution>,
}

impl<'de> Deserialize<'de> for PythonGenerativeMetrics {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        from_metrics_value(&value).map_err(serde::de::Error::custom)
    }
}

/// Field-by-field load. The derived deserializer builds every distribution in
/// one function, which overflows the debug-test stack.
fn from_metrics_value(value: &Value) -> Result<PythonGenerativeMetrics, String> {
    Ok(PythonGenerativeMetrics {
        request_totals: take(value, "request_totals")?,
        requests_per_second: take(value, "requests_per_second")?,
        request_concurrency: take(value, "request_concurrency")?,
        request_latency: take(value, "request_latency")?,
        request_dispatch_delay: take_opt(value, "request_dispatch_delay")?,
        request_scheduled_latency: take_opt(value, "request_scheduled_latency")?,
        turn_predecessor_delay: take_opt(value, "turn_predecessor_delay")?,
        turn_scheduling_delay: take_opt(value, "turn_scheduling_delay")?,
        request_streaming_iterations_count: take(value, "request_streaming_iterations_count")?,
        prompt_token_count: take(value, "prompt_token_count")?,
        output_token_count: take(value, "output_token_count")?,
        total_token_count: take(value, "total_token_count")?,
        time_to_first_token_ms: take(value, "time_to_first_token_ms")?,
        time_to_first_output_token_ms: take(value, "time_to_first_output_token_ms")?,
        time_per_output_token_ms: take(value, "time_per_output_token_ms")?,
        inter_token_latency_ms: take(value, "inter_token_latency_ms")?,
        time_to_last_round_trip_ms: take(value, "time_to_last_round_trip_ms")?,
        avg_round_trip_time_ms: take(value, "avg_round_trip_time_ms")?,
        prompt_tokens_per_second: take(value, "prompt_tokens_per_second")?,
        output_tokens_per_second: take(value, "output_tokens_per_second")?,
        tokens_per_second: take(value, "tokens_per_second")?,
        output_tokens_per_iteration: take(value, "output_tokens_per_iteration")?,
        iter_tokens_per_iteration: take(value, "iter_tokens_per_iteration")?,
        text: value.get("text").cloned().unwrap_or(Value::Null),
        image: value.get("image").cloned().unwrap_or(Value::Null),
        video: value.get("video").cloned().unwrap_or(Value::Null),
        audio: value.get("audio").cloned().unwrap_or(Value::Null),
        tool_call: value.get("tool_call").cloned().unwrap_or(Value::Null),
        turns: take_opt(value, "turns")?,
        slo_attainment: take_opt(value, "slo_attainment")?,
        slo_determined_requests: take_opt(value, "slo_determined_requests")?.unwrap_or(0),
        request_goodput: take_opt(value, "request_goodput")?,
    })
}

fn take<T: DeserializeOwned>(value: &Value, key: &str) -> Result<T, String> {
    let field = value
        .get(key)
        .ok_or_else(|| format!("metrics.{key} is required"))?;
    serde_json::from_value(field.clone()).map_err(|e| format!("metrics.{key}: {e}"))
}

fn take_opt<T: DeserializeOwned>(value: &Value, key: &str) -> Result<Option<T>, String> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(field) => serde_json::from_value(field.clone())
            .map(Some)
            .map_err(|e| format!("metrics.{key}: {e}")),
    }
}

impl Default for PythonGenerativeMetrics {
    fn default() -> Self {
        compile_python_metrics(PythonMetricSources {
            successful: &[],
            incomplete: &[],
            errored: &[],
            measure_start: 0.0,
            measure_end: 0.0,
            confidence: None,
            slo_attainment: None,
            slo_determined_requests: 0,
            goodput_per_second: None,
            turns: None,
            schedule: None,
        })
    }
}

/// Inputs for [`compile_python_metrics`].
pub struct PythonMetricSources<'a> {
    pub successful: &'a [GenerativeRequestStats],
    pub incomplete: &'a [GenerativeRequestStats],
    pub errored: &'a [GenerativeRequestStats],
    pub measure_start: f64,
    pub measure_end: f64,
    pub confidence: Option<f64>,
    pub slo_attainment: Option<f64>,
    pub slo_determined_requests: u64,
    pub goodput_per_second: Option<f64>,
    pub turns: Option<Vec<TurnMetrics>>,
    pub schedule: Option<ScheduleDists>,
}

/// Build the Python metrics tree from the requests kept for the report.
pub fn compile_python_metrics(src: PythonMetricSources<'_>) -> PythonGenerativeMetrics {
    let PythonMetricSources {
        successful,
        incomplete,
        errored,
        measure_start,
        measure_end,
        confidence,
        slo_attainment,
        slo_determined_requests,
        goodput_per_second,
        turns,
        schedule,
    } = src;
    let duration = (measure_end - measure_start).max(0.0);
    let request_totals = TurnTotals {
        successful: successful.len() as u64,
        incomplete: incomplete.len() as u64,
        errored: errored.len() as u64,
        total: (successful.len() + incomplete.len() + errored.len()) as u64,
    };
    // One sample (count/duration), not a time-weighted PDF. Enough for the schema.
    let rate = |items: &[GenerativeRequestStats]| {
        if duration <= 0.0 {
            Vec::new()
        } else {
            vec![items.len() as f64 / duration]
        }
    };
    let requests_per_second = from_groups(
        &rate(successful),
        &rate(incomplete),
        &rate(errored),
        confidence,
    );
    let request_concurrency = concurrency_dist(
        successful,
        incomplete,
        errored,
        measure_start,
        measure_end,
        confidence,
    );
    let pick = |f: fn(&GenerativeRequestStats) -> Option<f64>| {
        status_from(successful, incomplete, errored, confidence, f)
    };
    let prompt_token_count = pick(|s| s.prompt_tokens.map(|n| n as f64));
    let output_token_count = pick(|s| s.output_tokens.map(|n| n as f64));
    let total_token_count = pick(|s| s.total_tokens.map(|n| n as f64));
    let request_latency = pick(|s| s.request_latency);
    let text_tokens = summary_pair(&prompt_token_count, &output_token_count, &total_token_count);
    let text = json!({
        "tokens": text_tokens,
        "words": word_char_summary(successful, incomplete, errored, confidence, true),
        "characters": word_char_summary(successful, incomplete, errored, confidence, false),
    });
    let tool_call = json!({
        "tokens": tool_summary(successful, incomplete, errored, confidence, |s| {
            s.output_metrics.tool_call_tokens.map(|n| n as f64)
        }),
        "mixed_tokens": tool_summary(successful, incomplete, errored, confidence, |s| {
            s.output_metrics.mixed_content_tool_tokens.map(|n| n as f64)
        }),
        "count": tool_summary(successful, incomplete, errored, confidence, |s| {
            s.output_metrics.tool_call_count.map(|n| n as f64)
        }),
    });
    PythonGenerativeMetrics {
        request_totals,
        requests_per_second,
        request_concurrency,
        request_latency,
        request_dispatch_delay: schedule.as_ref().map(|s| s.dispatch.clone()),
        request_scheduled_latency: schedule.as_ref().map(|s| s.scheduled.clone()),
        turn_predecessor_delay: schedule.as_ref().map(|s| s.predecessor.clone()),
        turn_scheduling_delay: schedule.as_ref().map(|s| s.scheduling.clone()),
        request_streaming_iterations_count: pick(|s| Some(s.info.timings.token_iterations as f64)),
        prompt_token_count,
        output_token_count,
        total_token_count,
        time_to_first_token_ms: pick(|s| s.time_to_first_token_ms),
        time_to_first_output_token_ms: pick(|s| s.time_to_first_output_token_ms),
        time_per_output_token_ms: pick(|s| s.time_per_output_token_ms),
        inter_token_latency_ms: pick(|s| s.inter_token_latency_ms),
        // Websocket RTT is unused. The keys are still required, so they are zeros.
        time_to_last_round_trip_ms: zero_status(),
        avg_round_trip_time_ms: zero_status(),
        prompt_tokens_per_second: rate_status(successful, incomplete, errored, confidence, |s| {
            token_rate(s.prompt_tokens, s.request_latency)
        }),
        output_tokens_per_second: rate_status(successful, incomplete, errored, confidence, |s| {
            token_rate(s.output_tokens, s.request_latency)
        }),
        tokens_per_second: rate_status(successful, incomplete, errored, confidence, |s| {
            token_rate(s.total_tokens, s.request_latency)
        }),
        output_tokens_per_iteration: pick(|s| s.output_tokens_per_iteration),
        iter_tokens_per_iteration: pick(|s| s.iter_tokens_per_iteration),
        text,
        // Modality blocks are raw JSON so unused inners stay null without extra types.
        image: json!({"tokens": null, "images": null, "pixels": null, "bytes": null}),
        video: json!({"tokens": null, "frames": null, "seconds": null, "bytes": null}),
        audio: json!({"tokens": null, "samples": null, "seconds": null, "bytes": null}),
        tool_call,
        turns,
        slo_attainment,
        slo_determined_requests,
        request_goodput: goodput_per_second.map(point_status),
    }
}

/// Schedule-relative distributions already compiled for open-loop profiles.
#[derive(Debug, Clone)]
pub struct ScheduleDists {
    pub dispatch: StatusDistribution,
    pub scheduled: StatusDistribution,
    pub predecessor: StatusDistribution,
    pub scheduling: StatusDistribution,
}

/// `tokens / latency`, or `None` if either is missing/non-positive.
fn token_rate(tokens: Option<u64>, latency: Option<f64>) -> Option<f64> {
    match (tokens, latency) {
        (Some(n), Some(lat)) if lat > 0.0 => Some(n as f64 / lat),
        _ => None,
    }
}

fn status_from(
    successful: &[GenerativeRequestStats],
    incomplete: &[GenerativeRequestStats],
    errored: &[GenerativeRequestStats],
    confidence: Option<f64>,
    pick: impl Fn(&GenerativeRequestStats) -> Option<f64>,
) -> StatusDistribution {
    let s = values(successful, &pick);
    let i = values(incomplete, &pick);
    let e = values(errored, &pick);
    from_groups(&s, &i, &e, confidence)
}

fn rate_status(
    successful: &[GenerativeRequestStats],
    incomplete: &[GenerativeRequestStats],
    errored: &[GenerativeRequestStats],
    confidence: Option<f64>,
    pick: impl Fn(&GenerativeRequestStats) -> Option<f64>,
) -> StatusDistribution {
    status_from(successful, incomplete, errored, confidence, pick)
}

fn values(
    items: &[GenerativeRequestStats],
    pick: &impl Fn(&GenerativeRequestStats) -> Option<f64>,
) -> Vec<f64> {
    items.iter().filter_map(pick).collect()
}

fn from_groups(s: &[f64], i: &[f64], e: &[f64], confidence: Option<f64>) -> StatusDistribution {
    let mut all = Vec::with_capacity(s.len() + i.len() + e.len());
    all.extend_from_slice(s);
    all.extend_from_slice(i);
    all.extend_from_slice(e);
    StatusDistribution {
        successful: Some(PyDistribution::from_samples(s, confidence)),
        incomplete: Some(PyDistribution::from_samples(i, confidence)),
        errored: Some(PyDistribution::from_samples(e, confidence)),
        total: Some(PyDistribution::from_samples(&all, confidence)),
    }
}

fn zero_status() -> StatusDistribution {
    from_groups(&[], &[], &[], None)
}

fn point_status(value: f64) -> StatusDistribution {
    from_groups(&[value], &[], &[], None)
}

/// For each request starting inside the window, count how many requests
/// (across all statuses) were in flight at that start time; distribute per status.
fn concurrency_dist(
    successful: &[GenerativeRequestStats],
    incomplete: &[GenerativeRequestStats],
    errored: &[GenerativeRequestStats],
    measure_start: f64,
    measure_end: f64,
    confidence: Option<f64>,
) -> StatusDistribution {
    let sample = |items: &[GenerativeRequestStats]| -> Vec<f64> {
        let mut out = Vec::new();
        for item in items {
            let Some(start) = item.request_start_time else {
                continue;
            };
            if start < measure_start || start > measure_end {
                continue;
            }
            let n = successful
                .iter()
                .chain(incomplete)
                .chain(errored)
                .filter(
                    |other| match (other.request_start_time, other.request_end_time) {
                        (Some(s), Some(e)) => s <= start && e >= start,
                        _ => false,
                    },
                )
                .count();
            out.push(n as f64);
        }
        out
    };
    from_groups(
        &sample(successful),
        &sample(incomplete),
        &sample(errored),
        confidence,
    )
}

fn summary_pair(
    input: &StatusDistribution,
    output: &StatusDistribution,
    total: &StatusDistribution,
) -> MetricsSummary {
    MetricsSummary {
        input: Some(input.clone()),
        input_per_second: None,
        input_concurrency: None,
        output: Some(output.clone()),
        output_per_second: None,
        output_concurrency: None,
        total: Some(total.clone()),
        total_per_second: None,
        total_concurrency: None,
    }
}

fn word_char_summary(
    successful: &[GenerativeRequestStats],
    incomplete: &[GenerativeRequestStats],
    errored: &[GenerativeRequestStats],
    confidence: Option<f64>,
    words: bool,
) -> Option<MetricsSummary> {
    let input = if words {
        status_from(successful, incomplete, errored, confidence, |s| {
            s.input_metrics.text_words.map(|n| n as f64)
        })
    } else {
        status_from(successful, incomplete, errored, confidence, |s| {
            s.input_metrics.text_characters.map(|n| n as f64)
        })
    };
    if input.total.as_ref().is_some_and(|p| p.count == 0) {
        return None;
    }
    let output = if words {
        status_from(successful, incomplete, errored, confidence, |s| {
            s.output_metrics.text_words.map(|n| n as f64)
        })
    } else {
        status_from(successful, incomplete, errored, confidence, |s| {
            s.output_metrics.text_characters.map(|n| n as f64)
        })
    };
    Some(MetricsSummary {
        input: Some(input),
        input_per_second: None,
        input_concurrency: None,
        output: Some(output),
        output_per_second: None,
        output_concurrency: None,
        total: None,
        total_per_second: None,
        total_concurrency: None,
    })
}

fn tool_summary(
    successful: &[GenerativeRequestStats],
    incomplete: &[GenerativeRequestStats],
    errored: &[GenerativeRequestStats],
    confidence: Option<f64>,
    pick: impl Fn(&GenerativeRequestStats) -> Option<f64>,
) -> Option<MetricsSummary> {
    let dist = status_from(successful, incomplete, errored, confidence, pick);
    if dist.total.as_ref().is_some_and(|p| p.count == 0) {
        return None;
    }
    Some(MetricsSummary {
        input: None,
        input_per_second: None,
        input_concurrency: None,
        output: Some(dist),
        output_per_second: None,
        output_concurrency: None,
        total: None,
        total_per_second: None,
        total_concurrency: None,
    })
}
