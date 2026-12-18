//! Metric-first report metrics matching Python `GenerativeMetrics`.
//!
//! The live run loop keeps the flat [`crate::GenerativeMetrics`] shape. This
//! module is what `benchmarks.json` stores so Python `model_validate` accepts it.

use indexmap::IndexMap;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{json, Value};

use crate::metrics::rate_distribution;
use crate::{
    evaluate_goodput, event_overlaps, GenerativeRequestStats, GoodputOutcome, GoodputSlo,
    PyDistribution, SloAttainmentSummary, StatusDistribution, TurnMetrics, TurnTotals,
};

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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_dispatch_delay: Option<PyDistribution>,
    pub request_streaming_iterations_count: StatusDistribution,
    pub prompt_token_count: StatusDistribution,
    pub output_token_count: StatusDistribution,
    pub total_token_count: StatusDistribution,
    pub cached_token_count: StatusDistribution,
    pub prefix_cache_hit_rate: StatusDistribution,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_token_goodput: Option<StatusDistribution>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slo_attainment_by_metric: Option<IndexMap<String, SloAttainmentSummary>>,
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
        root_dispatch_delay: take_opt(value, "root_dispatch_delay")?,
        request_streaming_iterations_count: take(value, "request_streaming_iterations_count")?,
        prompt_token_count: take(value, "prompt_token_count")?,
        output_token_count: take(value, "output_token_count")?,
        total_token_count: take(value, "total_token_count")?,
        cached_token_count: take_opt(value, "cached_token_count")?.unwrap_or_else(zero_status),
        prefix_cache_hit_rate: take_opt(value, "prefix_cache_hit_rate")?
            .unwrap_or_else(zero_status),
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
        output_token_goodput: take_opt(value, "output_token_goodput")?,
        slo_attainment_by_metric: take_opt(value, "slo_attainment_by_metric")?,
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
            slo: None,
            defines_arrival_schedule: false,
            root_dispatch_delay: None,
            schedule: None,
        })
    }
}

impl PythonGenerativeMetrics {
    /// Serialize for warning path resolution, keeping optional fields as null.
    ///
    /// Upstream Python's `model_dump` includes absent optional fields as null.
    /// The derived serializer here skips them, which would make the warning
    /// analyzer treat a present-but-null field as an unknown metric.
    pub fn analysis_value(&self) -> Value {
        let mut value = serde_json::to_value(self).unwrap_or(Value::Null);
        if let Value::Object(map) = &mut value {
            for key in [
                "request_dispatch_delay",
                "request_scheduled_latency",
                "turn_predecessor_delay",
                "turn_scheduling_delay",
                "root_dispatch_delay",
                "turns",
                "slo_attainment",
                "request_goodput",
                "output_token_goodput",
                "slo_attainment_by_metric",
            ] {
                map.entry(key.to_string()).or_insert(Value::Null);
            }
        }
        value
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
    pub slo: Option<&'a GoodputSlo>,
    pub defines_arrival_schedule: bool,
    pub root_dispatch_delay: Option<PyDistribution>,
    pub schedule: Option<ScheduleDists>,
}

/// Build the canonical Python-schema metrics tree from **all** in-window
/// requests, independent of `metrics.sample_size`.
///
/// Families, in evaluation order:
/// - request totals plus throughput/rate distributions,
/// - token counts and per-request token rates,
/// - concurrency and latency families (latency, TTFT, ITL/TPOT),
/// - cache and tool-call counters,
/// - optional SLO attainment and schedule-relative delays,
/// - optional per-turn aggregates.
///
/// Callers must pass the unsampled sets from
/// [`crate::metrics::CompiledWindow::metric_requests`]; passing the sampled
/// report arrays would make `sample_size` change the stats.
pub fn compile_python_metrics(src: PythonMetricSources<'_>) -> PythonGenerativeMetrics {
    let PythonMetricSources {
        successful,
        incomplete,
        errored,
        measure_start,
        measure_end,
        confidence,
        slo,
        defines_arrival_schedule,
        root_dispatch_delay,
        schedule,
    } = src;
    let request_totals = TurnTotals {
        successful: successful.len() as u64,
        incomplete: incomplete.len() as u64,
        errored: errored.len() as u64,
        total: (successful.len() + incomplete.len() + errored.len()) as u64,
    };
    let requests_per_second = rate_status(
        successful.iter(),
        incomplete.iter(),
        errored.iter(),
        measure_start,
        measure_end,
        |stats| {
            stats
                .request_end_time
                .map(|time| vec![(time, 1.0)])
                .unwrap_or_default()
        },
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
    // Event-filtered sets mirror Python's first-token / after-first-token /
    // first-output selections. They are shared by aggregate and per-turn
    // metrics so a turn partitions the aggregate exactly.
    let first_ok = first_token_requests(successful, measure_start, measure_end);
    let first_inc = first_token_requests(incomplete, measure_start, measure_end);
    let first_err = first_token_requests(errored, measure_start, measure_end);
    let output_ok = first_output_requests(successful, measure_start, measure_end);
    let output_inc = first_output_requests(incomplete, measure_start, measure_end);
    let output_err = first_output_requests(errored, measure_start, measure_end);
    let after_ok = after_first_token_requests(successful, measure_start, measure_end);
    let after_inc = after_first_token_requests(incomplete, measure_start, measure_end);
    let after_err = after_first_token_requests(errored, measure_start, measure_end);
    // Missing token counts are omitted, not recorded as invented zeros.
    let prompt_token_count = pick(|s| s.prompt_tokens.map(|n| n as f64));
    let output_token_count = pick(|s| s.output_tokens.map(|n| n as f64));
    let total_token_count = pick(|s| s.total_tokens.map(|n| n as f64));
    let cached_token_count = pick(|s| s.cached_tokens.map(|n| n as f64));
    let prefix_cache_hit_rate = pick(|s| s.prefix_cache_hit_rate);
    // E2E latency records a zero for a request whose timings are incomplete,
    // matching Python's `request_latency or 0.0`.
    let request_latency = pick(|s| Some(s.request_latency.unwrap_or(0.0)));
    let time_to_first_token_ms =
        status_from_refs(&first_ok, &first_inc, &first_err, confidence, |s| {
            s.time_to_first_token_ms
        });
    let time_to_first_output_token_ms =
        status_from_refs(&output_ok, &output_inc, &output_err, confidence, |s| {
            Some(s.time_to_first_output_token_ms.unwrap_or(0.0))
        });
    // TPOT is weighted by output text tokens; a missing TPOT becomes a zero
    // observation, which drops when the weight is zero, as upstream does.
    let time_per_output_token_ms = weighted_status(successful, incomplete, errored, |s| {
        Some((
            s.time_per_output_token_ms.unwrap_or(0.0),
            s.output_text_tokens.unwrap_or(0) as f64,
        ))
    });
    // ITL requires streamed token timings and is weighted by output text
    // tokens minus one, over the first-token → end selection.
    let inter_token_latency_ms = weighted_status_refs(&after_ok, &after_inc, &after_err, |s| {
        s.inter_token_latency_ms
            .zip(s.output_text_tokens)
            .map(|(itl, tokens)| (itl, (tokens as f64 - 1.0).max(0.0)))
    });
    let turns = compile_turns_metrics(
        (successful, incomplete, errored),
        (&first_ok, &first_inc, &first_err),
        (&after_ok, &after_inc, &after_err),
    );
    let prompt_tokens_per_second = rate_status(
        successful.iter(),
        incomplete.iter(),
        errored.iter(),
        measure_start,
        measure_end,
        |stats| stats.prompt_tokens_timing().into_iter().collect(),
    );
    let output_tokens_per_second = rate_status(
        successful.iter(),
        incomplete.iter(),
        errored.iter(),
        measure_start,
        measure_end,
        |stats| stats.output_tokens_timings(),
    );
    let tokens_per_second = rate_status(
        successful.iter(),
        incomplete.iter(),
        errored.iter(),
        measure_start,
        measure_end,
        |stats| stats.total_tokens_timings(),
    );
    let text_tokens = summary_pair(
        &prompt_token_count,
        &output_token_count,
        &total_token_count,
        Some(&prompt_tokens_per_second),
        Some(&output_tokens_per_second),
        Some(&tokens_per_second),
    );
    let text = json!({
        "tokens": text_tokens,
        "words": word_char_summary(
            successful,
            incomplete,
            errored,
            confidence,
            measure_start,
            measure_end,
            true,
        ),
        "characters": word_char_summary(
            successful,
            incomplete,
            errored,
            confidence,
            measure_start,
            measure_end,
            false,
        ),
    });
    let tool_call = json!({
        "tokens": tool_summary(successful, incomplete, errored, confidence, |s| {
            s.output_metrics.measured.tool_call_tokens.map(|n| n as f64)
        }),
        "mixed_tokens": tool_summary(successful, incomplete, errored, confidence, |s| {
            s.output_metrics.measured.mixed_content_tool_tokens.map(|n| n as f64)
        }),
        "count": tool_summary(successful, incomplete, errored, confidence, |s| {
            s.output_metrics.measured.tool_call_count.map(|n| n as f64)
        }),
    });

    let GoodputOutcome {
        conforming,
        attainment,
        determined,
        by_metric,
    } = evaluate_goodput(slo, successful, errored);
    let request_goodput = (determined > 0).then(|| {
        rate_status(
            conforming.iter().copied(),
            std::iter::empty(),
            std::iter::empty(),
            measure_start,
            measure_end,
            |stats| {
                stats
                    .request_end_time
                    .map(|time| vec![(time, 1.0)])
                    .unwrap_or_default()
            },
        )
    });
    // Missing usage becomes a zero-token timing, matching upstream, so the
    // token goodput distribution is still emitted once attainment is known.
    let output_token_goodput = (determined > 0).then(|| {
        rate_status(
            conforming.iter().copied(),
            std::iter::empty(),
            std::iter::empty(),
            measure_start,
            measure_end,
            |stats| stats.output_tokens_timings(),
        )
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
        root_dispatch_delay: if defines_arrival_schedule {
            root_dispatch_delay
        } else {
            None
        },
        request_streaming_iterations_count: pick(|s| Some(s.info.timings.token_iterations as f64)),
        prompt_token_count,
        output_token_count,
        total_token_count,
        cached_token_count,
        prefix_cache_hit_rate,
        time_to_first_token_ms,
        time_to_first_output_token_ms,
        time_per_output_token_ms,
        inter_token_latency_ms,
        // Websocket RTT is unused. The keys are still required, so they are empty.
        time_to_last_round_trip_ms: zero_status(),
        avg_round_trip_time_ms: zero_status(),
        prompt_tokens_per_second,
        output_tokens_per_second,
        tokens_per_second,
        output_tokens_per_iteration: flat_status(successful, incomplete, errored, None, |s| {
            s.output_tokens_timings()
                .into_iter()
                .map(|(_, tokens)| tokens)
                .collect()
        }),
        iter_tokens_per_iteration: flat_status(successful, incomplete, errored, None, |s| {
            s.iter_tokens_timings()
                .into_iter()
                .map(|(_, tokens)| tokens)
                .collect()
        }),
        text,
        // Modality blocks are raw JSON so unused inners stay null without extra types.
        image: json!({"tokens": null, "images": null, "pixels": null, "bytes": null}),
        video: json!({"tokens": null, "frames": null, "seconds": null, "bytes": null}),
        audio: audio_summary(
            successful,
            incomplete,
            errored,
            confidence,
            measure_start,
            measure_end,
        ),
        tool_call,
        turns,
        slo_attainment: attainment,
        slo_determined_requests: determined,
        request_goodput,
        output_token_goodput,
        slo_attainment_by_metric: by_metric,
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

/// Flatten a list of values per request into one distribution per status.
fn flat_status(
    successful: &[GenerativeRequestStats],
    incomplete: &[GenerativeRequestStats],
    errored: &[GenerativeRequestStats],
    confidence: Option<f64>,
    values_of: impl Fn(&GenerativeRequestStats) -> Vec<f64>,
) -> StatusDistribution {
    let values_of = &values_of;
    let collect = |items: &[GenerativeRequestStats]| -> Vec<f64> {
        items.iter().flat_map(values_of).collect()
    };
    from_groups(
        &collect(successful),
        &collect(incomplete),
        &collect(errored),
        confidence,
    )
}

/// Weighted per-request distribution (ITL/TPOT), excluding missing values.
fn weighted_status(
    successful: &[GenerativeRequestStats],
    incomplete: &[GenerativeRequestStats],
    errored: &[GenerativeRequestStats],
    pick: impl Fn(&GenerativeRequestStats) -> Option<(f64, f64)>,
) -> StatusDistribution {
    let collect = |items: &[GenerativeRequestStats]| -> Vec<(f64, f64)> {
        items
            .iter()
            .filter_map(&pick)
            .filter(|(_, weight)| *weight > 0.0)
            .collect()
    };
    from_groups_weighted(
        &collect(successful),
        &collect(incomplete),
        &collect(errored),
    )
}

fn from_groups_weighted(
    s: &[(f64, f64)],
    i: &[(f64, f64)],
    e: &[(f64, f64)],
) -> StatusDistribution {
    let mut all = Vec::with_capacity(s.len() + i.len() + e.len());
    all.extend_from_slice(s);
    all.extend_from_slice(i);
    all.extend_from_slice(e);
    StatusDistribution {
        successful: Some(PyDistribution::from_weighted_values(
            s.iter().copied(),
            None,
            None,
        )),
        incomplete: Some(PyDistribution::from_weighted_values(
            i.iter().copied(),
            None,
            None,
        )),
        errored: Some(PyDistribution::from_weighted_values(
            e.iter().copied(),
            None,
            None,
        )),
        total: Some(PyDistribution::from_weighted_values(
            all.iter().copied(),
            None,
            None,
        )),
    }
}

/// Time-weighted per-second distribution over extracted event timings.
fn rate_status<'a>(
    successful: impl IntoIterator<Item = &'a GenerativeRequestStats>,
    incomplete: impl IntoIterator<Item = &'a GenerativeRequestStats>,
    errored: impl IntoIterator<Item = &'a GenerativeRequestStats>,
    start: f64,
    end: f64,
    extract: impl Fn(&GenerativeRequestStats) -> Vec<(f64, f64)>,
) -> StatusDistribution {
    let ok: Vec<&GenerativeRequestStats> = successful.into_iter().collect();
    let inc: Vec<&GenerativeRequestStats> = incomplete.into_iter().collect();
    let err: Vec<&GenerativeRequestStats> = errored.into_iter().collect();
    let total: Vec<&GenerativeRequestStats> = ok
        .iter()
        .chain(inc.iter())
        .chain(err.iter())
        .copied()
        .collect();
    let build = |items: &[&GenerativeRequestStats]| {
        let events: Vec<(f64, f64)> = items.iter().flat_map(|stats| extract(stats)).collect();
        rate_distribution(&events, start, end)
    };
    StatusDistribution {
        successful: Some(build(&ok)),
        incomplete: Some(build(&inc)),
        errored: Some(build(&err)),
        total: Some(build(&total)),
    }
}

fn values(
    items: &[GenerativeRequestStats],
    pick: &impl Fn(&GenerativeRequestStats) -> Option<f64>,
) -> Vec<f64> {
    items.iter().filter_map(pick).collect()
}

/// Requests whose request-start → first-token interval overlaps the window,
/// matching Python `get_within_range(..., end_func=first_token_iteration)`.
fn first_token_requests(
    items: &[GenerativeRequestStats],
    start: f64,
    end: f64,
) -> Vec<&GenerativeRequestStats> {
    items
        .iter()
        .filter(|stats| {
            event_overlaps(
                stats.request_start_time,
                stats.info.timings.first_token_iteration,
                start,
                end,
            )
        })
        .collect()
}

/// Requests whose request-start → first-output-token interval overlaps the
/// window.
fn first_output_requests(
    items: &[GenerativeRequestStats],
    start: f64,
    end: f64,
) -> Vec<&GenerativeRequestStats> {
    items
        .iter()
        .filter(|stats| {
            event_overlaps(
                stats.request_start_time,
                stats.info.timings.first_output_token_iteration,
                start,
                end,
            )
        })
        .collect()
}

/// Requests whose first-token → request-end interval overlaps the window,
/// matching Python `get_within_range(..., start_func=first_token_iteration)`.
fn after_first_token_requests(
    items: &[GenerativeRequestStats],
    start: f64,
    end: f64,
) -> Vec<&GenerativeRequestStats> {
    items
        .iter()
        .filter(|stats| {
            event_overlaps(
                stats.info.timings.first_token_iteration,
                stats.request_end_time,
                start,
                end,
            )
        })
        .collect()
}

/// Status distribution over already-filtered request references.
fn status_from_refs(
    successful: &[&GenerativeRequestStats],
    incomplete: &[&GenerativeRequestStats],
    errored: &[&GenerativeRequestStats],
    confidence: Option<f64>,
    pick: impl Fn(&GenerativeRequestStats) -> Option<f64>,
) -> StatusDistribution {
    let collect = |items: &[&GenerativeRequestStats]| -> Vec<f64> {
        items.iter().filter_map(|stats| pick(stats)).collect()
    };
    from_groups(
        &collect(successful),
        &collect(incomplete),
        &collect(errored),
        confidence,
    )
}

/// Weighted status distribution over already-filtered request references.
fn weighted_status_refs(
    successful: &[&GenerativeRequestStats],
    incomplete: &[&GenerativeRequestStats],
    errored: &[&GenerativeRequestStats],
    pick: impl Fn(&GenerativeRequestStats) -> Option<(f64, f64)>,
) -> StatusDistribution {
    let collect = |items: &[&GenerativeRequestStats]| -> Vec<(f64, f64)> {
        items
            .iter()
            .filter_map(|stats| pick(stats))
            .filter(|(_, weight)| *weight > 0.0)
            .collect()
    };
    from_groups_weighted(
        &collect(successful),
        &collect(incomplete),
        &collect(errored),
    )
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
    input_per_second: Option<&StatusDistribution>,
    output_per_second: Option<&StatusDistribution>,
    total_per_second: Option<&StatusDistribution>,
) -> MetricsSummary {
    MetricsSummary {
        input: Some(input.clone()),
        input_per_second: input_per_second.cloned(),
        input_concurrency: None,
        output: Some(output.clone()),
        output_per_second: output_per_second.cloned(),
        output_concurrency: None,
        total: Some(total.clone()),
        total_per_second: total_per_second.cloned(),
        total_concurrency: None,
    }
}

fn word_char_summary(
    successful: &[GenerativeRequestStats],
    incomplete: &[GenerativeRequestStats],
    errored: &[GenerativeRequestStats],
    confidence: Option<f64>,
    measure_start: f64,
    measure_end: f64,
    words: bool,
) -> Option<MetricsSummary> {
    let input = if words {
        status_from(successful, incomplete, errored, confidence, |s| {
            s.input_metrics.measured.text_words.map(|n| n as f64)
        })
    } else {
        status_from(successful, incomplete, errored, confidence, |s| {
            s.input_metrics.measured.text_characters.map(|n| n as f64)
        })
    };
    if input.total.as_ref().is_some_and(|p| p.count == 0) {
        return None;
    }
    let output = if words {
        status_from(successful, incomplete, errored, confidence, |s| {
            s.output_metrics.measured.text_words.map(|n| n as f64)
        })
    } else {
        status_from(successful, incomplete, errored, confidence, |s| {
            s.output_metrics.measured.text_characters.map(|n| n as f64)
        })
    };
    let rate = |input_side: bool| {
        rate_status(
            successful.iter(),
            incomplete.iter(),
            errored.iter(),
            measure_start,
            measure_end,
            move |stats| {
                let value = if input_side {
                    if words {
                        stats.input_metrics.measured.text_words
                    } else {
                        stats.input_metrics.measured.text_characters
                    }
                } else if words {
                    stats.output_metrics.measured.text_words
                } else {
                    stats.output_metrics.measured.text_characters
                };
                match (stats.request_end_time, value) {
                    (Some(at), Some(value)) => vec![(at, value as f64)],
                    _ => Vec::new(),
                }
            },
        )
    };
    let input_per_second = rate(true);
    let output_per_second = rate(false);
    Some(MetricsSummary {
        input: Some(input),
        input_per_second: dist_if_any(input_per_second),
        input_concurrency: None,
        output: Some(output),
        output_per_second: dist_if_any(output_per_second),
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

fn dist_if_any(dist: StatusDistribution) -> Option<StatusDistribution> {
    if dist.total.as_ref().is_some_and(|value| value.count > 0) {
        Some(dist)
    } else {
        None
    }
}

fn combined_status(
    successful: &[GenerativeRequestStats],
    incomplete: &[GenerativeRequestStats],
    errored: &[GenerativeRequestStats],
    confidence: Option<f64>,
    input: impl Fn(&GenerativeRequestStats) -> Option<f64>,
    output: impl Fn(&GenerativeRequestStats) -> Option<f64>,
) -> StatusDistribution {
    let collect = |items: &[GenerativeRequestStats]| {
        let mut samples = values(items, &input);
        samples.extend(values(items, &output));
        samples
    };
    from_groups(
        &collect(successful),
        &collect(incomplete),
        &collect(errored),
        confidence,
    )
}

fn metric_rate(
    successful: &[GenerativeRequestStats],
    incomplete: &[GenerativeRequestStats],
    errored: &[GenerativeRequestStats],
    start: f64,
    end: f64,
    pick: impl Fn(&GenerativeRequestStats) -> Option<f64> + Copy,
) -> Option<StatusDistribution> {
    dist_if_any(rate_status(
        successful.iter(),
        incomplete.iter(),
        errored.iter(),
        start,
        end,
        |stats| match (stats.request_end_time, pick(stats)) {
            (Some(at), Some(value)) => vec![(at, value)],
            _ => Vec::new(),
        },
    ))
}

#[allow(clippy::too_many_arguments)]
fn audio_metric_summary(
    successful: &[GenerativeRequestStats],
    incomplete: &[GenerativeRequestStats],
    errored: &[GenerativeRequestStats],
    confidence: Option<f64>,
    measure_start: f64,
    measure_end: f64,
    input_pick: impl Fn(&GenerativeRequestStats) -> Option<f64> + Copy,
    output_pick: impl Fn(&GenerativeRequestStats) -> Option<f64> + Copy,
) -> Value {
    let input = dist_if_any(status_from(
        successful, incomplete, errored, confidence, input_pick,
    ));
    let output = dist_if_any(status_from(
        successful,
        incomplete,
        errored,
        confidence,
        output_pick,
    ));
    let total = if input.is_some() && output.is_some() {
        Some(combined_status(
            successful,
            incomplete,
            errored,
            confidence,
            input_pick,
            output_pick,
        ))
    } else {
        None
    };
    let input_per_second = metric_rate(
        successful,
        incomplete,
        errored,
        measure_start,
        measure_end,
        input_pick,
    );
    let output_per_second = metric_rate(
        successful,
        incomplete,
        errored,
        measure_start,
        measure_end,
        output_pick,
    );
    json!({
        "input": input,
        "input_per_second": input_per_second,
        "input_concurrency": Value::Null,
        "output": output,
        "output_per_second": output_per_second,
        "output_concurrency": Value::Null,
        "total": total,
        "total_per_second": Value::Null,
        "total_concurrency": Value::Null,
    })
}

fn audio_summary(
    successful: &[GenerativeRequestStats],
    incomplete: &[GenerativeRequestStats],
    errored: &[GenerativeRequestStats],
    confidence: Option<f64>,
    measure_start: f64,
    measure_end: f64,
) -> Value {
    let tokens = audio_metric_summary(
        successful,
        incomplete,
        errored,
        confidence,
        measure_start,
        measure_end,
        |stats| {
            stats
                .input_metrics
                .measured
                .audio_tokens
                .map(|value| value as f64)
        },
        |stats| {
            stats
                .output_metrics
                .measured
                .audio_tokens
                .map(|value| value as f64)
        },
    );
    let samples = audio_metric_summary(
        successful,
        incomplete,
        errored,
        confidence,
        measure_start,
        measure_end,
        |stats| {
            stats
                .input_metrics
                .resolved_audio_samples()
                .map(|value| value as f64)
        },
        |stats| {
            stats
                .output_metrics
                .resolved_audio_samples()
                .map(|value| value as f64)
        },
    );
    let seconds = audio_metric_summary(
        successful,
        incomplete,
        errored,
        confidence,
        measure_start,
        measure_end,
        |stats| stats.input_metrics.resolved_audio_seconds(),
        |stats| stats.output_metrics.resolved_audio_seconds(),
    );
    let bytes = audio_metric_summary(
        successful,
        incomplete,
        errored,
        confidence,
        measure_start,
        measure_end,
        |stats| {
            stats
                .input_metrics
                .resolved_audio_bytes()
                .map(|value| value as f64)
        },
        |stats| {
            stats
                .output_metrics
                .resolved_audio_bytes()
                .map(|value| value as f64)
        },
    );
    let ttfp_ms = audio_metric_summary(
        successful,
        incomplete,
        errored,
        confidence,
        measure_start,
        measure_end,
        |_| None,
        |stats| stats.output_metrics.derived_audio.ttfp_ms,
    );
    let rtf = audio_metric_summary(
        successful,
        incomplete,
        errored,
        confidence,
        measure_start,
        measure_end,
        |_| None,
        |stats| stats.output_metrics.derived_audio.rtf.or(stats.audio_rtf),
    );
    let underrun = audio_metric_summary(
        successful,
        incomplete,
        errored,
        confidence,
        measure_start,
        measure_end,
        |_| None,
        |stats| stats.output_metrics.derived_audio.underrun_seconds,
    );
    let continuity = audio_metric_summary(
        successful,
        incomplete,
        errored,
        confidence,
        measure_start,
        measure_end,
        |_| None,
        |stats| {
            stats
                .output_metrics
                .derived_audio
                .continuity_ok
                .map(|ok| u8::from(ok) as f64)
        },
    );

    let output_seconds: Vec<f64> = successful
        .iter()
        .filter_map(|stats| stats.output_metrics.resolved_audio_seconds())
        .collect();
    let window = measure_end - measure_start;
    let audio_throughput = if !output_seconds.is_empty() && window.is_finite() && window > 0.0 {
        let total: f64 = output_seconds.iter().sum();
        total.is_finite().then_some(total / window)
    } else {
        None
    };

    let mut weighted_rtf = 0.0;
    let mut paired_seconds = 0.0;
    for stats in successful {
        let Some(duration) = stats.output_metrics.resolved_audio_seconds() else {
            continue;
        };
        let Some(rtf) = stats.output_metrics.derived_audio.rtf.or(stats.audio_rtf) else {
            continue;
        };
        if duration.is_finite() && duration > 0.0 && rtf.is_finite() && rtf >= 0.0 {
            weighted_rtf += rtf * duration;
            paired_seconds += duration;
        }
    }
    let aggregate_rtf = (paired_seconds > 0.0).then_some(weighted_rtf / paired_seconds);

    json!({
        "tokens": tokens,
        "samples": samples,
        "seconds": seconds,
        "bytes": bytes,
        "ttfp_ms": ttfp_ms,
        "rtf": rtf,
        "underrun_seconds": underrun,
        "continuity_ok_rate": continuity,
        "audio_throughput": audio_throughput,
        "aggregate_rtf": aggregate_rtf,
    })
}

fn at_turn(group: &[GenerativeRequestStats], turn: u64) -> Vec<&GenerativeRequestStats> {
    group
        .iter()
        .filter(|stats| stats.info.turn_index == turn)
        .collect()
}

fn at_turn_refs<'a>(
    group: &'a [&'a GenerativeRequestStats],
    turn: u64,
) -> Vec<&'a GenerativeRequestStats> {
    group
        .iter()
        .copied()
        .filter(|stats| stats.info.turn_index == turn)
        .collect()
}

/// Per-turn metrics using the same event selections as the aggregates.
///
/// Returns `None` when every observed turn is 0, mirroring Python
/// `GenerativeTurnMetrics.compile_by_turn` so single-turn runs omit the field.
fn compile_turns_metrics(
    requests: (
        &[GenerativeRequestStats],
        &[GenerativeRequestStats],
        &[GenerativeRequestStats],
    ),
    first: (
        &[&GenerativeRequestStats],
        &[&GenerativeRequestStats],
        &[&GenerativeRequestStats],
    ),
    after: (
        &[&GenerativeRequestStats],
        &[&GenerativeRequestStats],
        &[&GenerativeRequestStats],
    ),
) -> Option<Vec<TurnMetrics>> {
    use std::collections::BTreeSet;

    let mut indexes = BTreeSet::new();
    for group in [requests.0, requests.1, requests.2] {
        for stats in group {
            indexes.insert(stats.info.turn_index);
        }
    }
    for group in [first.0, first.1, first.2, after.0, after.1, after.2] {
        for stats in group {
            indexes.insert(stats.info.turn_index);
        }
    }
    if indexes.is_empty() || (indexes.len() == 1 && indexes.contains(&0)) {
        return None;
    }

    let at_owned = at_turn;
    let at_refs = at_turn_refs;

    Some(
        indexes
            .into_iter()
            .map(|turn_index| {
                let ok = at_owned(requests.0, turn_index);
                let inc = at_owned(requests.1, turn_index);
                let err = at_owned(requests.2, turn_index);
                let ttft_ok = at_refs(first.0, turn_index);
                let ttft_inc = at_refs(first.1, turn_index);
                let ttft_err = at_refs(first.2, turn_index);
                let itl_ok = at_refs(after.0, turn_index);
                let itl_inc = at_refs(after.1, turn_index);
                let itl_err = at_refs(after.2, turn_index);
                TurnMetrics {
                    turn_index,
                    request_totals: TurnTotals {
                        successful: ok.len() as u64,
                        incomplete: inc.len() as u64,
                        errored: err.len() as u64,
                        total: (ok.len() + inc.len() + err.len()) as u64,
                    },
                    request_latency: status_from_refs(&ok, &inc, &err, None, |s| {
                        Some(s.request_latency.unwrap_or(0.0))
                    }),
                    prompt_token_count: status_from_refs(&ok, &inc, &err, None, |s| {
                        Some(s.prompt_tokens.unwrap_or(0) as f64)
                    }),
                    time_to_first_token_ms: status_from_refs(
                        &ttft_ok,
                        &ttft_inc,
                        &ttft_err,
                        None,
                        |s| Some(s.time_to_first_token_ms.unwrap_or(0.0)),
                    ),
                    inter_token_latency_ms: weighted_status_refs(
                        &itl_ok,
                        &itl_inc,
                        &itl_err,
                        |s| {
                            s.inter_token_latency_ms
                                .zip(s.output_text_tokens)
                                .map(|(itl, tokens)| (itl, (tokens as f64 - 1.0).max(0.0)))
                        },
                    ),
                    cached_token_count: status_from_refs(&ok, &inc, &err, None, |s| {
                        s.cached_tokens.map(|n| n as f64)
                    }),
                    prefix_cache_hit_rate: status_from_refs(&ok, &inc, &err, None, |s| {
                        s.prefix_cache_hit_rate
                    }),
                }
            })
            .collect(),
    )
}

#[cfg(test)]
mod analysis_tests {
    use super::PythonGenerativeMetrics;

    /// The analysis view keeps optional fields present as null.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn analysis_value_keeps_optional_fields_as_null() {
        let value = PythonGenerativeMetrics::default().analysis_value();
        for key in [
            "request_dispatch_delay",
            "request_scheduled_latency",
            "turn_predecessor_delay",
            "turn_scheduling_delay",
            "root_dispatch_delay",
            "turns",
            "slo_attainment",
            "request_goodput",
            "output_token_goodput",
            "slo_attainment_by_metric",
        ] {
            assert!(value.get(key).is_some(), "missing {key}");
            assert!(value[key].is_null(), "{key} should be null");
        }
        assert!(value.get("text").is_some());
        assert!(value.get("request_totals").is_some());
    }
}
