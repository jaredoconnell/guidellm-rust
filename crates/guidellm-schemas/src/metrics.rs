//! Metric aggregates compatible with GuideLLM console / report nesting.

use indexmap::IndexMap;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::{
    event_overlaps, BenchmarkRequests, GenerativeRequestStats, MeasurementWindow, RequestResult,
    RequestSpan, RequestStatus, UsageMetrics,
};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DistributionStats {
    #[serde(default)]
    pub count: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(default)]
    pub percentiles: serde_json::Map<String, serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_ci: Option<ConfidenceInterval>,
}

impl DistributionStats {
    /// Build stats from samples with no confidence interval.
    pub fn from_samples(samples: Vec<f64>) -> Self {
        Self::from_samples_ci(samples, None)
    }

    /// Once-per-request samples. `confidence` adds a mean interval when at least two samples exist.
    pub fn from_samples_ci(mut samples: Vec<f64>, confidence: Option<f64>) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        samples.sort_unstable_by(f64::total_cmp);
        let count = samples.len() as u64;
        let sum: f64 = samples.iter().sum();
        let mean_v = sum / count as f64;
        let mean = Some(mean_v);
        let median = Some(percentile_sorted(&samples, 50.0));
        let min = samples.first().copied();
        let max = samples.last().copied();
        let mut percentiles = serde_json::Map::new();
        for p in [50.0, 90.0, 95.0, 99.0] {
            percentiles.insert(
                format!("p{p}"),
                serde_json::json!(percentile_sorted(&samples, p)),
            );
        }
        let mean_ci = confidence.and_then(|level| {
            if count < 2 {
                return None;
            }
            let variance = samples.iter().map(|v| (v - mean_v).powi(2)).sum::<f64>() / count as f64;
            mean_confidence_interval(count, mean_v, variance.sqrt(), level)
        });
        Self {
            count,
            mean,
            median,
            min,
            max,
            percentiles,
            mean_ci,
        }
    }

    /// Lookup the p95 value; key format varies ("p95" vs "p95.0") between
    /// percentiles computed here and ones round-tripped from Python reports.
    pub fn p95(&self) -> Option<f64> {
        self.percentiles
            .get("p95")
            .and_then(|v| v.as_f64())
            .or_else(|| self.percentiles.get("p95.0").and_then(|v| v.as_f64()))
    }
}

/// `sum / n`, or `None` if there were no samples (avoids div-by-zero / NaN).
fn mean_of(sum: f64, n: u64) -> Option<f64> {
    if n == 0 {
        None
    } else {
        Some(sum / n as f64)
    }
}

/// Percentile `p` (0-100) of an already-sorted sample slice.
///
/// Uses Python's `Percentiles.from_pdf` selection: walk the cumulative
/// probability density and return the first value whose CDF reaches the
/// target (numpy `searchsorted(..., side="left")`). A small tolerance absorbs
/// the cumulative-sum rounding that would otherwise move a percentile one rank.
fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let probability = 1.0 / sorted.len() as f64;
    let tolerance = sorted.len() as f64 * f64::EPSILON;
    let target = p / 100.0 - tolerance;
    let mut cdf = 0.0;
    for value in sorted {
        cdf += probability;
        if cdf >= target {
            return *value;
        }
    }
    sorted[sorted.len() - 1]
}

/// Python `Percentiles.from_pdf` for one target probability `q` in `0.0..=1.0`.
fn percentile_from_pdf(values: &[f64], probabilities: &[f64], q: f64) -> f64 {
    if values.is_empty() || probabilities.is_empty() {
        return 0.0;
    }
    let tolerance = probabilities.len() as f64 * f64::EPSILON;
    let target = q - tolerance;
    let mut cdf = 0.0;
    for (value, probability) in values.iter().zip(probabilities) {
        cdf += probability;
        if cdf >= target {
            return *value;
        }
    }
    values[values.len() - 1]
}

/// Normalized value/probability PDF built from raw samples or weighted pairs.
struct NormalizedPdf {
    values: Vec<f64>,
    probabilities: Vec<f64>,
    /// `round(sum(weights))` from the unmerged input.
    count: u64,
    /// Sorted original values, present when every input weight was exactly 1.0.
    ci_values: Option<Vec<f64>>,
}

/// Merge duplicate values, drop non-positive weights, and normalize.
///
/// Mirrors `DistributionSummary.from_values`: if the remaining total weight is
/// at or below `1e-6`, the distinct values are treated as equally likely.
fn normalize_weighted(
    input: impl IntoIterator<Item = (f64, f64)>,
    count: Option<u64>,
) -> NormalizedPdf {
    let mut raw: Vec<(f64, f64)> = input.into_iter().collect();
    // The declared count and CI eligibility come from the *original*
    // observations, before duplicates merge or non-positive weights drop.
    let weight_sum: f64 = raw.iter().map(|(_, weight)| *weight).sum();
    let count = count.unwrap_or_else(|| weight_sum.round().max(0.0) as u64);
    let all_unit = raw.iter().all(|(_, weight)| *weight == 1.0);
    raw.sort_by(|a, b| a.0.total_cmp(&b.0));
    // The sorted input is already the sorted CI sample set; no second sort.
    let ci_values = all_unit.then(|| raw.iter().map(|(value, _)| *value).collect());

    // Merge equal observations in place, then normalize surviving weights.
    let mut merged: Vec<(f64, f64)> = Vec::with_capacity(raw.len());
    for (value, weight) in raw {
        match merged.last_mut() {
            Some((last, total)) if *last == value => *total += weight,
            _ => merged.push((value, weight)),
        }
    }
    merged.retain(|(_, weight)| *weight > 0.0);
    let total_weight: f64 = merged.iter().map(|(_, weight)| *weight).sum();
    let probabilities = if merged.is_empty() {
        Vec::new()
    } else if total_weight <= 1e-6 {
        let uniform = 1.0 / merged.len() as f64;
        vec![uniform; merged.len()]
    } else {
        merged
            .iter_mut()
            .map(|(_, weight)| {
                let probability = *weight / total_weight;
                *weight = probability;
                probability
            })
            .collect()
    };
    let values = merged.iter().map(|(value, _)| *value).collect();

    NormalizedPdf {
        values,
        probabilities,
        count,
        ci_values,
    }
}

/// Python `_merge_sorted_times_with_weights`: exact duplicates sum, then times
/// within `threshold` of a group's first time collapse into that group.
fn merge_sorted_times(weighted: Vec<(f64, f64)>, threshold: f64) -> Vec<(f64, f64)> {
    let mut unique: Vec<(f64, f64)> = Vec::with_capacity(weighted.len());
    for (time, weight) in weighted {
        match unique.last_mut() {
            Some(last) if last.0 == time => last.1 += weight,
            _ => unique.push((time, weight)),
        }
    }
    if threshold <= 0.0 || unique.len() <= 1 {
        return unique;
    }

    // Distinct times are now sorted and unique. `within[i]` says the gap from
    // time `i` to `i + 1` is close enough to collapse.
    let times: Vec<f64> = unique.iter().map(|(time, _)| *time).collect();
    let weights: Vec<f64> = unique.iter().map(|(_, weight)| *weight).collect();
    let n = times.len();
    let within: Vec<bool> = (0..n - 1)
        .map(|index| times[index + 1] - times[index] <= threshold)
        .collect();
    if !within.iter().any(|value| *value) {
        return unique;
    }

    let mut run_starts = Vec::new();
    for index in 0..n {
        if index == 0 || !within[index - 1] {
            run_starts.push(index);
        }
    }
    let mut run_lengths = Vec::with_capacity(run_starts.len());
    for (index, start) in run_starts.iter().enumerate() {
        let end = run_starts.get(index + 1).copied().unwrap_or(n);
        run_lengths.push(end - start);
    }

    let mut in_long_run = vec![false; n];
    for (run, length) in run_lengths.iter().enumerate() {
        if *length > 1 {
            for offset in 0..*length {
                in_long_run[run_starts[run] + offset] = true;
            }
        }
    }
    // `group_ends[i]` is the first index whose time is more than `threshold`
    // after `long_times[i]`. Walking that forward pointer with
    // `next.max(index + 1)` partitions a run into groups whose span is at most
    // `threshold`, even when a single skip would not advance (hence the max).
    let long_indices: Vec<usize> = (0..n).filter(|index| in_long_run[*index]).collect();
    let long_times: Vec<f64> = long_indices.iter().map(|index| times[*index]).collect();
    let group_ends: Vec<usize> = long_times
        .iter()
        .map(|time| long_times.partition_point(|candidate| *candidate <= time + threshold))
        .collect();

    let mut group_starts = Vec::new();
    let mut run_start = 0usize;
    let mut cumulative = 0usize;
    for length in run_lengths.iter() {
        if *length <= 1 {
            continue;
        }
        cumulative += length;
        let run_end = cumulative;
        let mut index = run_start;
        while index < run_end {
            group_starts.push(index);
            let next = group_ends[index];
            index = next.max(index + 1);
        }
        run_start = run_end;
    }

    // A collapsed group starts at a singleton time or at the first member of a
    // group. Each group's weight is the sum from its start to the next start.
    let mut is_start = in_long_run.iter().map(|value| !*value).collect::<Vec<_>>();
    for index in &group_starts {
        is_start[long_indices[*index]] = true;
    }
    let starts: Vec<usize> = (0..n).filter(|index| is_start[*index]).collect();
    starts
        .iter()
        .enumerate()
        .map(|(position, start)| {
            let end = starts.get(position + 1).copied().unwrap_or(n);
            let weight: f64 = weights[*start..end].iter().sum();
            (times[*start], weight)
        })
        .collect()
}

/// Time-weighted per-second rate distribution from `(timestamp, weight)` events.
///
/// Mirrors Python `rate_distribution_from_timings`: events outside the window
/// are dropped, zero-weight boundary points are inserted, nearby timestamps are
/// merged, and each rate is weighted by the local interval duration.
pub(crate) fn rate_distribution(events: &[(f64, f64)], start: f64, end: f64) -> PyDistribution {
    let mut weighted: Vec<(f64, f64)> = events
        .iter()
        .copied()
        .filter(|(time, _)| *time >= start)
        .collect();
    weighted.insert(0, (start, 0.0));
    let mut weighted: Vec<(f64, f64)> = weighted
        .into_iter()
        .filter(|(time, _)| *time <= end)
        .collect();
    weighted.push((end, 0.0));
    weighted.sort_by(|a, b| a.0.total_cmp(&b.0));

    let weighted = merge_sorted_times(weighted, 1e-4);
    if weighted.len() <= 1 {
        return PyDistribution::from_weighted_values(std::iter::empty(), None, None);
    }

    let times: Vec<f64> = weighted.iter().map(|(time, _)| *time).collect();
    let occurrences: Vec<f64> = weighted.iter().map(|(_, weight)| *weight).collect();
    let n = times.len();
    let mut rates = Vec::with_capacity(n);
    let mut durations = Vec::with_capacity(n);
    for index in 0..n {
        let duration = if index == 0 {
            (times[1] - times[0]) / 2.0
        } else if index == n - 1 {
            ((times[n - 1] - times[n - 2]) / 2.0).max(1e-6)
        } else {
            (times[index + 1] - times[index - 1]) / 2.0
        };
        rates.push(occurrences[index] / duration);
        durations.push(duration);
    }

    let count = occurrences.iter().sum::<f64>().round().max(0.0) as u64;
    PyDistribution::from_weighted_values(rates.into_iter().zip(durations), Some(count), None)
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct StatusMetrics {
    #[serde(default)]
    pub request_count: u64,
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default)]
    pub input_tokens_per_request: DistributionStats,
    #[serde(default)]
    pub output_tokens_per_request: DistributionStats,
    #[serde(default)]
    pub total_tokens_per_request: DistributionStats,
    #[serde(default)]
    pub request_latency_ms: DistributionStats,
    #[serde(default)]
    pub time_to_first_token_ms: DistributionStats,
    #[serde(default)]
    pub time_to_first_output_token_ms: DistributionStats,
    #[serde(default)]
    pub time_per_output_token_ms: DistributionStats,
    #[serde(default)]
    pub inter_token_latency_ms: DistributionStats,
    #[serde(default)]
    pub input_words_per_request: DistributionStats,
    #[serde(default)]
    pub output_words_per_request: DistributionStats,
    #[serde(default)]
    pub input_characters_per_request: DistributionStats,
    #[serde(default)]
    pub output_characters_per_request: DistributionStats,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct GenerativeMetrics {
    #[serde(default)]
    pub successful: StatusMetrics,
    #[serde(default)]
    pub incomplete: StatusMetrics,
    #[serde(default)]
    pub errored: StatusMetrics,
    #[serde(default)]
    pub total: StatusMetrics,
    #[serde(default)]
    pub requests_per_second: f64,
    #[serde(default)]
    pub output_tokens_per_second: f64,
    #[serde(default)]
    pub input_tokens_per_second: f64,
    #[serde(default)]
    pub tokens_per_second: f64,
    #[serde(default)]
    pub duration_seconds: f64,
    /// Null for closed-loop profiles (sync/concurrent).
    #[serde(default)]
    pub request_dispatch_delay: Option<StatusDistribution>,
    #[serde(default)]
    pub request_scheduled_latency: Option<StatusDistribution>,
    #[serde(default)]
    pub turn_predecessor_delay: Option<StatusDistribution>,
    #[serde(default)]
    pub turn_scheduling_delay: Option<StatusDistribution>,
    /// Dispatch delay of the first request in each conversation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_dispatch_delay: Option<PyDistribution>,
    /// Null when every request is turn 0.
    #[serde(default)]
    pub turns: Option<Vec<TurnMetrics>>,
    /// Counts of requests whose lifetime overlaps the measurement window.
    #[serde(default)]
    pub request_totals: TurnTotals,
    /// Fraction of evaluable requests meeting every configured objective.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slo_attainment: Option<f64>,
    /// Requests attainment is averaged over. Zero when no objectives are set.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub slo_determined_requests: u64,
    /// Objective-conforming requests per second over the measurement window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_goodput: Option<f64>,
    /// Tool-call distributions. Empty when the run did not produce tool calls.
    #[serde(default, skip_serializing_if = "ToolCallMetrics::is_empty")]
    pub tool_call: ToolCallMetrics,
}

/// Completed-request tool-call distributions.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ToolCallMetrics {
    #[serde(default)]
    pub tokens: DistributionStats,
    #[serde(default)]
    pub mixed_tokens: DistributionStats,
    #[serde(default)]
    pub count: DistributionStats,
}

impl ToolCallMetrics {
    pub fn is_empty(&self) -> bool {
        self.tokens.count == 0 && self.mixed_tokens.count == 0 && self.count.count == 0
    }

    /// Build distributions of tool-call token/count usage across completed requests.
    fn from_successful(stats: &[GenerativeRequestStats]) -> Self {
        let tokens = stats
            .iter()
            .filter_map(|item| {
                item.output_metrics
                    .measured
                    .tool_call_tokens
                    .map(|n| n as f64)
            })
            .collect();
        let mixed = stats
            .iter()
            .filter_map(|item| {
                item.output_metrics
                    .measured
                    .mixed_content_tool_tokens
                    .map(|n| n as f64)
            })
            .collect();
        let count = stats
            .iter()
            .filter_map(|item| {
                item.output_metrics
                    .measured
                    .tool_call_count
                    .map(|n| n as f64)
            })
            .collect();
        Self {
            tokens: DistributionStats::from_samples(tokens),
            mixed_tokens: DistributionStats::from_samples(mixed),
            count: DistributionStats::from_samples(count),
        }
    }
}

fn is_zero_u64(value: &u64) -> bool {
    *value == 0
}

/// Per-request latency objectives. Unset objectives are ignored.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct GoodputSlo {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tpot_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub e2el_ms: Option<f64>,
}

impl GoodputSlo {
    /// Whether at least one objective is configured.
    pub fn is_active(&self) -> bool {
        !self.objective_names().is_empty()
    }

    /// Configured objective names in Python field order.
    pub fn objective_names(&self) -> Vec<&'static str> {
        let mut names = Vec::new();
        if self.ttft_ms.is_some() {
            names.push("ttft_ms");
        }
        if self.tpot_ms.is_some() {
            names.push("tpot_ms");
        }
        if self.e2el_ms.is_some() {
            names.push("e2el_ms");
        }
        names
    }

    /// Verdict per configured objective; a missing measurement yields `None`
    /// for that objective only.
    pub fn evaluate_objectives(
        &self,
        ttft_ms: Option<f64>,
        tpot_ms: Option<f64>,
        e2el_ms: Option<f64>,
    ) -> Vec<(&'static str, Option<bool>)> {
        let objectives = [
            ("ttft_ms", ttft_ms, self.ttft_ms),
            ("tpot_ms", tpot_ms, self.tpot_ms),
            ("e2el_ms", e2el_ms, self.e2el_ms),
        ];
        objectives
            .into_iter()
            .filter_map(|(name, value, objective)| {
                objective.map(|objective| (name, value.map(|value| !value.gt(&objective))))
            })
            .collect()
    }

    /// `Some(true)` conforming, `Some(false)` violating, `None` undetermined.
    pub fn is_conforming(
        &self,
        ttft_ms: Option<f64>,
        tpot_ms: Option<f64>,
        e2el_ms: Option<f64>,
    ) -> Option<bool> {
        let verdicts = self.evaluate_objectives(ttft_ms, tpot_ms, e2el_ms);
        if verdicts.iter().any(|(_, verdict)| verdict.is_none()) {
            None
        } else {
            Some(verdicts.iter().all(|(_, verdict)| *verdict == Some(true)))
        }
    }
}

/// Counts and attainment for one configured latency objective.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SloAttainmentSummary {
    #[serde(default)]
    pub conforming_requests: u64,
    #[serde(default)]
    pub determined_requests: u64,
    #[serde(default)]
    pub attainment: Option<f64>,
}

/// Result of evaluating every request against the configured objectives.
pub struct GoodputOutcome<'a> {
    pub conforming: Vec<&'a GenerativeRequestStats>,
    pub attainment: Option<f64>,
    pub determined: u64,
    pub by_metric: Option<IndexMap<String, SloAttainmentSummary>>,
}

/// Split requests into conforming/undetermined and build per-objective counts.
///
/// Errored requests are non-conforming but always determined. Incomplete
/// requests are excluded by the caller before evaluation.
pub fn evaluate_goodput<'a>(
    slo: Option<&GoodputSlo>,
    successful: &'a [GenerativeRequestStats],
    errored: &[GenerativeRequestStats],
) -> GoodputOutcome<'a> {
    let Some(slo) = slo.filter(|slo| slo.is_active()) else {
        return GoodputOutcome {
            conforming: Vec::new(),
            attainment: None,
            determined: 0,
            by_metric: None,
        };
    };

    let mut by_metric: IndexMap<String, SloAttainmentSummary> = slo
        .objective_names()
        .into_iter()
        .map(|name| {
            (
                name.to_string(),
                SloAttainmentSummary {
                    determined_requests: errored.len() as u64,
                    ..SloAttainmentSummary::default()
                },
            )
        })
        .collect();

    let mut conforming = Vec::new();
    let mut determined = 0u64;
    for stats in successful {
        let verdicts = slo.evaluate_objectives(
            stats.time_to_first_token_ms,
            stats.inter_token_latency_ms,
            stats.request_latency.map(|secs| secs * 1000.0),
        );
        for (name, verdict) in &verdicts {
            if let Some(summary) = by_metric.get_mut(*name) {
                if verdict.is_some() {
                    summary.determined_requests += 1;
                }
                if *verdict == Some(true) {
                    summary.conforming_requests += 1;
                }
            }
        }
        if verdicts.iter().any(|(_, verdict)| verdict.is_none()) {
            continue;
        }
        determined += 1;
        if verdicts.iter().all(|(_, verdict)| *verdict == Some(true)) {
            conforming.push(stats);
        }
    }
    determined += errored.len() as u64;
    for summary in by_metric.values_mut() {
        summary.attainment = if summary.determined_requests == 0 {
            None
        } else {
            Some(summary.conforming_requests as f64 / summary.determined_requests as f64)
        };
    }

    if determined == 0 {
        return GoodputOutcome {
            conforming,
            attainment: None,
            determined: 0,
            by_metric: Some(by_metric),
        };
    }
    let attainment = conforming.len() as f64 / determined as f64;
    GoodputOutcome {
        conforming,
        attainment: Some(attainment),
        determined,
        by_metric: Some(by_metric),
    }
}

#[derive(Debug, Default)]
struct BucketAcc {
    request_count: u64,
    input_tokens: u64,
    output_tokens: u64,
    /// Running sums so live progress can show means without sorting samples.
    latency_sum_ms: f64,
    latency_n: u64,
    ttft_sum_ms: f64,
    ttft_n: u64,
    /// ITL is weighted by token intervals (`output_text_tokens - 1`), matching
    /// Python's live `RunningMetricStats` weighting.
    itl_weighted_sum_ms: f64,
    itl_weight: f64,
}

impl BucketAcc {
    /// Fold one request's counters and running sums for live progress.
    ///
    /// Per-request samples are intentionally not retained: final distributions
    /// are compiled from the complete measurement records in
    /// [`MetricsAccumulator::compile_window`], so keeping a second copy here
    /// would only duplicate memory during a run.
    fn update(
        &mut self,
        input: &UsageMetrics,
        output: &UsageMetrics,
        info: &crate::RequestInfo,
        output_text_tokens: Option<u64>,
    ) {
        self.request_count += 1;
        if let Some(tokens) = input.known_total_tokens() {
            self.input_tokens += tokens;
        }
        if let Some(tokens) = output.known_total_tokens() {
            self.output_tokens += tokens;
        }

        if let (Some(start), Some(end)) = (info.timings.request_start, info.timings.request_end) {
            let ms = (end - start) * 1000.0;
            self.latency_sum_ms += ms;
            self.latency_n += 1;
        }
        if let (Some(start), Some(first)) = (
            info.timings.request_start,
            info.timings.first_token_iteration,
        ) {
            let ms = (first - start) * 1000.0;
            self.ttft_sum_ms += ms;
            self.ttft_n += 1;
        }
        // ITL is a text-token timing; audio-only output has no text tokens.
        if let (Some(first), Some(last), Some(text_tokens)) = (
            info.timings.first_token_iteration,
            info.timings.last_token_iteration,
            output_text_tokens.or(output.text_tokens),
        ) {
            if text_tokens > 1 {
                let gen_s = (last - first).max(0.0);
                let itl = (gen_s / (text_tokens - 1) as f64) * 1000.0;
                let weight = (text_tokens - 1) as f64;
                self.itl_weighted_sum_ms += itl * weight;
                self.itl_weight += weight;
            }
        }
    }
}

/// Point-in-time progress view for frequent status logs.
#[derive(Debug, Clone, Default)]
pub struct ProgressSnapshot {
    pub elapsed_seconds: f64,
    pub completed: u64,
    pub incomplete: u64,
    pub errored: u64,
    pub total_requests: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub requests_per_second: f64,
    pub input_tokens_per_second: f64,
    pub output_tokens_per_second: f64,
    /// Mean request latency of completed requests, in seconds.
    pub request_latency_s: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub itl_ms: Option<f64>,
    pub prompt_tokens_mean: Option<f64>,
    pub total_tokens_mean: Option<f64>,
}

/// Every in-window request for one status, regardless of `metrics.sample_size`.
///
/// The report's `benchmarks[].requests` arrays are sampled to bound output size,
/// but canonical benchmark metrics must be compiled from all requests so
/// `sample_size` cannot change the statistics.
#[derive(Debug, Clone, Default)]
pub struct MetricRequestSets {
    pub successful: Vec<GenerativeRequestStats>,
    pub incomplete: Vec<GenerativeRequestStats>,
    pub errored: Vec<GenerativeRequestStats>,
}

/// Result of compiling an accumulator over a measurement window.
#[derive(Debug)]
pub struct CompiledWindow {
    pub metrics: GenerativeMetrics,
    /// Sampled per-status arrays serialized as `benchmarks[].requests`.
    pub requests: BenchmarkRequests,
    /// Unsampled in-window requests used to compile Python-compatible metrics.
    pub metric_requests: MetricRequestSets,
}

#[derive(Debug, Default)]
pub struct MetricsAccumulator {
    prefer_response_metrics: bool,
    /// `None` keeps every record with payloads; `Some(0)` keeps every record
    /// without payloads; `Some(n)` reservoir-samples `n` per status.
    sample_size: Option<usize>,
    defines_arrival_schedule: bool,
    confidence: Option<f64>,
    /// Every terminal request, lightweight and in completion order. Compile
    /// filters this list; it is the only complete metric source.
    terminal: Vec<GenerativeRequestStats>,
    successful: BucketAcc,
    incomplete: BucketAcc,
    errored: BucketAcc,
    successful_requests: RequestReservoir,
    incomplete_requests: RequestReservoir,
    errored_requests: RequestReservoir,
    start: Option<f64>,
    end: Option<f64>,
}

/// Seed for the per-status report reservoirs.
///
/// Python draws from the global `random` module; cross-language draws may
/// differ. A fixed seed keeps Rust runs reproducible while preserving the
/// uniform-reservoir distribution.
const RESERVOIR_SEED: u64 = 0x6775_6964_656c_6c6d;

/// One status bucket's report sampling state.
///
/// Mirrors Python `GenerativeRequestsAccumulator.update_estimate`: when the
/// reservoir is full, each new record replaces a uniformly chosen slot with
/// probability `n / seen`, so every observed record has equal retainment
/// probability. Replacing a slot drops the evicted record's payload.
#[derive(Debug)]
struct RequestReservoir {
    sample_size: Option<usize>,
    items: Vec<GenerativeRequestStats>,
    /// Eligible records offered so far, including rejected ones.
    seen: u64,
    rng: StdRng,
}

impl Default for RequestReservoir {
    fn default() -> Self {
        Self {
            sample_size: None,
            items: Vec::new(),
            seen: 0,
            rng: StdRng::seed_from_u64(RESERVOIR_SEED),
        }
    }
}

/// Where an offered record goes in a [`RequestReservoir`].
enum ReservoirSlot {
    Push,
    Replace(usize),
    Drop,
}

impl RequestReservoir {
    fn plan(&mut self) -> ReservoirSlot {
        match self.sample_size {
            // Keep every record: unlimited payloads, or all lightweight records
            // for `Some(0)`.
            None | Some(0) => ReservoirSlot::Push,
            Some(size) => {
                self.seen += 1;
                if self.items.len() < size {
                    ReservoirSlot::Push
                } else if size as f64 / self.seen as f64 >= self.rng.gen::<f64>() {
                    ReservoirSlot::Replace(self.rng.gen_range(0..size))
                } else {
                    ReservoirSlot::Drop
                }
            }
        }
    }

    /// Offer one record. `build_full` runs only when the record is retained
    /// with payloads, so rejected samples never construct heavyweight fields.
    fn offer(
        &mut self,
        lightweight: &GenerativeRequestStats,
        build_full: impl FnOnce() -> GenerativeRequestStats,
    ) {
        match self.plan() {
            ReservoirSlot::Push if self.sample_size == Some(0) => {
                self.items.push(lightweight.clone());
            }
            ReservoirSlot::Push => self.items.push(build_full()),
            ReservoirSlot::Replace(index) => self.items[index] = build_full(),
            ReservoirSlot::Drop => {}
        }
    }
}

impl MetricsAccumulator {
    /// Create an accumulator that ingests [`RequestResult`]s as a benchmark runs.
    pub fn new(prefer_response_metrics: bool) -> Self {
        Self {
            prefer_response_metrics,
            ..Default::default()
        }
    }

    /// Cap how many per-request stats are retained per status bucket for the
    /// final report (`None` = unlimited, `Some(0)` = lightweight records only).
    pub fn with_sample_size(mut self, sample_size: Option<usize>) -> Self {
        self.sample_size = sample_size;
        self.successful_requests.sample_size = sample_size;
        self.incomplete_requests.sample_size = sample_size;
        self.errored_requests.sample_size = sample_size;
        self
    }

    /// Enable schedule-relative metrics (dispatch/scheduled/predecessor delay)
    /// which only make sense for profiles that define an arrival schedule.
    pub fn with_schedule(
        mut self,
        defines_arrival_schedule: bool,
        confidence: Option<f64>,
    ) -> Self {
        self.defines_arrival_schedule = defines_arrival_schedule;
        self.confidence = confidence;
        self
    }

    pub fn start_end(&self) -> (Option<f64>, Option<f64>) {
        (self.start, self.end)
    }

    /// Cheap, approximate progress view for live/periodic status output; does
    /// not sort samples (unlike [`Self::compile_window`]) so it stays O(1) per call.
    pub fn snapshot(&self, now: f64) -> ProgressSnapshot {
        let start = self.start.unwrap_or(now);
        let end = self.end.unwrap_or(now).max(start);
        let elapsed = (now - start).max(end - start).max(0.0);
        let input_tokens =
            self.successful.input_tokens + self.incomplete.input_tokens + self.errored.input_tokens;
        let output_tokens = self.successful.output_tokens
            + self.incomplete.output_tokens
            + self.errored.output_tokens;
        let total_requests = self.successful.request_count
            + self.incomplete.request_count
            + self.errored.request_count;
        let denom = if elapsed > 0.0 { elapsed } else { 1.0 };
        let completed = self.successful.request_count;
        let prompt_tokens_mean = mean_of(self.successful.input_tokens as f64, completed);
        let total_tokens_mean = mean_of(
            (self.successful.input_tokens + self.successful.output_tokens) as f64,
            completed,
        );
        ProgressSnapshot {
            elapsed_seconds: elapsed,
            completed,
            incomplete: self.incomplete.request_count,
            errored: self.errored.request_count,
            total_requests,
            input_tokens,
            output_tokens,
            requests_per_second: total_requests as f64 / denom,
            input_tokens_per_second: input_tokens as f64 / denom,
            output_tokens_per_second: output_tokens as f64 / denom,
            request_latency_s: mean_of(self.successful.latency_sum_ms, self.successful.latency_n)
                .map(|ms| ms / 1000.0),
            ttft_ms: mean_of(self.successful.ttft_sum_ms, self.successful.ttft_n),
            itl_ms: (self.successful.itl_weight > 0.0)
                .then(|| self.successful.itl_weighted_sum_ms / self.successful.itl_weight),
            prompt_tokens_mean,
            total_tokens_mean,
        }
    }

    /// Ingest a terminal (completed/cancelled/errored) request result, updating
    /// the window bounds and the appropriate status bucket.
    ///
    /// Cancelled requests that never started and non-terminal statuses are
    /// ignored, matching Python's routing in `update_estimate`.
    pub fn update(&mut self, result: &RequestResult) {
        let completed = result.info.status == RequestStatus::Completed;
        let eligible = match result.info.status {
            RequestStatus::Completed | RequestStatus::Errored => true,
            RequestStatus::Cancelled => result.info.timings.resolve_start.is_some(),
            _ => false,
        };
        if !eligible {
            return;
        }
        let resolved = match &result.response {
            Some(resp) => {
                let policy = if resp.audio.as_ref().is_some_and(|audio| audio.audio_only) {
                    crate::OutputMetricPolicy::ServerOnly
                } else {
                    resp.output_policy
                };
                resp.resolve_usage(
                    &result.request,
                    self.prefer_response_metrics,
                    completed,
                    result.info.timings.token_iterations,
                    policy,
                )
            }
            None => {
                let (input, output) = if completed {
                    (
                        result.request.input_metrics.clone(),
                        result.request.output_metrics.clone(),
                    )
                } else {
                    (
                        result.request.input_metrics.clone(),
                        UsageMetrics::default(),
                    )
                };
                crate::ResolvedUsage {
                    input,
                    output,
                    output_text_tokens: result.request.output_metrics.text_tokens,
                    input_source: crate::UsageSource::RequestEstimate,
                    output_source: if completed {
                        crate::UsageSource::RequestEstimate
                    } else {
                        crate::UsageSource::None
                    },
                }
            }
        };

        if let Some(t) = result
            .info
            .timings
            .resolve_start
            .or(result.info.timings.queued)
        {
            self.start = Some(self.start.map_or(t, |s| s.min(t)));
        }
        if let Some(t) = result
            .info
            .timings
            .resolve_end
            .or(result.info.timings.finalized)
        {
            self.end = Some(self.end.map_or(t, |e| e.max(t)));
        }

        // Every measurement record is retained lightweight for aggregation;
        // only reservoir-retained report records keep payloads.
        let lightweight =
            GenerativeRequestStats::from_resolved_with_payloads(result, resolved.clone(), false);
        match result.info.status {
            RequestStatus::Completed => {
                self.successful.update(
                    &resolved.input,
                    &resolved.output,
                    &result.info,
                    resolved.output_text_tokens,
                );
                self.successful_requests.offer(&lightweight, || {
                    GenerativeRequestStats::from_resolved_with_payloads(
                        result,
                        resolved.clone(),
                        true,
                    )
                });
            }
            RequestStatus::Cancelled => {
                self.incomplete.update(
                    &resolved.input,
                    &resolved.output,
                    &result.info,
                    resolved.output_text_tokens,
                );
                self.incomplete_requests.offer(&lightweight, || {
                    GenerativeRequestStats::from_resolved_with_payloads(
                        result,
                        resolved.clone(),
                        true,
                    )
                });
            }
            RequestStatus::Errored => {
                self.errored.update(
                    &resolved.input,
                    &resolved.output,
                    &result.info,
                    resolved.output_text_tokens,
                );
                self.errored_requests.offer(&lightweight, || {
                    GenerativeRequestStats::from_resolved_with_payloads(
                        result,
                        resolved.clone(),
                        true,
                    )
                });
            }
            _ => {}
        }
        self.terminal.push(lightweight);
    }

    pub fn spans(&self) -> Vec<RequestSpan> {
        self.terminal
            .iter()
            .map(|stats| RequestSpan {
                start: stats.request_start_time,
                end: stats.request_end_time,
            })
            .collect()
    }

    /// Compile metrics over the request lifetime (no warmup/cooldown trimming).
    pub fn compile(self) -> CompiledWindow {
        let spans = self.spans();
        let window = MeasurementWindow::enclosing(self.start.unwrap_or(0.0), &spans);
        self.compile_window(&window, None)
    }

    /// Compile using a measurement window. `slo` enables attainment and goodput.
    ///
    /// A request counts toward request totals and token throughput when its
    /// lifetime overlaps `[measure_start, measure_end]`. TTFT/TTFOT/ITL
    /// distributions are filtered per *event* instead, so an event outside the
    /// window is excluded even when the request itself overlaps. Warmup and
    /// cooldown therefore trim events, not whole requests.
    ///
    /// `requests` is the sampled array serialized under `benchmarks[].requests`;
    /// `metric_requests` always contains every in-window request so
    /// `metrics.sample_size` cannot change benchmark statistics.
    pub fn compile_window(
        self,
        window: &MeasurementWindow,
        slo: Option<&GoodputSlo>,
    ) -> CompiledWindow {
        let MetricsAccumulator {
            terminal,
            successful_requests,
            incomplete_requests,
            errored_requests,
            defines_arrival_schedule,
            confidence,
            ..
        } = self;
        let in_request = |stats: &GenerativeRequestStats| {
            event_overlaps(
                stats.request_start_time,
                stats.request_end_time,
                window.measure_start,
                window.measure_end,
            )
        };
        // Move each in-window record into one status bucket, preserving the
        // accumulator's completion order.
        let mut successful = Vec::new();
        let mut incomplete = Vec::new();
        let mut errored = Vec::new();
        for stats in terminal {
            if !in_request(&stats) {
                continue;
            }
            match stats.info.status {
                RequestStatus::Completed => successful.push(stats),
                RequestStatus::Cancelled if stats.info.timings.resolve_start.is_some() => {
                    incomplete.push(stats);
                }
                RequestStatus::Errored => errored.push(stats),
                _ => {}
            }
        }

        let ttft = |stats: &GenerativeRequestStats| {
            event_overlaps(
                stats.request_start_time,
                stats.info.timings.first_token_iteration,
                window.measure_start,
                window.measure_end,
            )
        };
        let ttfot = |stats: &GenerativeRequestStats| {
            event_overlaps(
                stats.request_start_time,
                stats.info.timings.first_output_token_iteration,
                window.measure_start,
                window.measure_end,
            )
        };
        let itl = |stats: &GenerativeRequestStats| {
            event_overlaps(
                stats.info.timings.first_token_iteration,
                stats.request_end_time,
                window.measure_start,
                window.measure_end,
            )
        };

        let successful_m = bucket_from(
            &successful,
            successful.iter().filter(|s| ttft(s)),
            successful.iter().filter(|s| ttfot(s)),
            successful.iter().filter(|s| itl(s)),
            confidence,
        );
        let incomplete_m = bucket_from(
            &incomplete,
            incomplete.iter().filter(|s| ttft(s)),
            incomplete.iter().filter(|s| ttfot(s)),
            incomplete.iter().filter(|s| itl(s)),
            confidence,
        );
        let errored_m = bucket_from(
            &errored,
            errored.iter().filter(|s| ttft(s)),
            errored.iter().filter(|s| ttfot(s)),
            errored.iter().filter(|s| itl(s)),
            confidence,
        );

        let duration = window.measure_duration();
        let denom = if duration > 0.0 { duration } else { 1.0 };
        let prompt_tokens = token_weight_in_window(
            successful
                .iter()
                .chain(incomplete.iter())
                .chain(errored.iter()),
            window,
            true,
        );
        let output_tokens = token_weight_in_window(
            successful
                .iter()
                .chain(incomplete.iter())
                .chain(errored.iter()),
            window,
            false,
        );
        let request_ends = successful
            .iter()
            .chain(incomplete.iter())
            .chain(errored.iter())
            .filter(|stats| {
                stats
                    .request_end_time
                    .is_some_and(|end| end >= window.measure_start && end <= window.measure_end)
            })
            .count();
        let rps = request_ends as f64 / denom;
        let itps = prompt_tokens / denom;
        let otps = output_tokens / denom;

        let request_totals = TurnTotals {
            successful: successful.len() as u64,
            incomplete: incomplete.len() as u64,
            errored: errored.len() as u64,
            total: (successful.len() + incomplete.len() + errored.len()) as u64,
        };
        let (slo_attainment, slo_determined_requests, request_goodput) =
            compile_goodput(slo, &successful, &errored, window);

        let samples = schedule_samples(
            successful
                .iter()
                .chain(incomplete.iter())
                .chain(errored.iter()),
        );
        let root_dispatch_delay = if defines_arrival_schedule {
            let delays: Vec<f64> = samples
                .iter()
                .filter(|sample| sample.preceding_nodes == 0)
                .filter_map(|sample| sample.dispatch)
                .collect();
            if delays.is_empty() {
                None
            } else {
                Some(PyDistribution::from_samples(&delays, None))
            }
        } else {
            None
        };
        let total = StatusMetrics {
            request_count: request_totals.total,
            input_tokens: successful_m.input_tokens
                + incomplete_m.input_tokens
                + errored_m.input_tokens,
            output_tokens: successful_m.output_tokens
                + incomplete_m.output_tokens
                + errored_m.output_tokens,
            ..Default::default()
        };
        let mut metrics = GenerativeMetrics {
            successful: successful_m,
            incomplete: incomplete_m,
            errored: errored_m,
            total,
            requests_per_second: rps,
            output_tokens_per_second: otps,
            input_tokens_per_second: itps,
            tokens_per_second: itps + otps,
            duration_seconds: duration,
            request_dispatch_delay: None,
            request_scheduled_latency: None,
            turn_predecessor_delay: None,
            turn_scheduling_delay: None,
            root_dispatch_delay,
            turns: compile_turns(&samples),
            request_totals,
            slo_attainment,
            slo_determined_requests,
            request_goodput,
            tool_call: ToolCallMetrics::from_successful(&successful),
        };
        if defines_arrival_schedule {
            metrics.request_dispatch_delay =
                Some(status_dist(&samples, confidence, |s| s.dispatch));
            metrics.request_scheduled_latency =
                Some(status_dist(&samples, confidence, |s| s.scheduled));
            metrics.turn_predecessor_delay =
                Some(status_dist(&samples, confidence, |s| s.predecessor));
            metrics.turn_scheduling_delay =
                Some(status_dist(&samples, confidence, |s| s.scheduling));
        }
        let requests = BenchmarkRequests {
            successful: successful_requests.items,
            errored: errored_requests.items,
            incomplete: incomplete_requests.items,
            total: None,
        };
        CompiledWindow {
            metrics,
            requests,
            metric_requests: MetricRequestSets {
                successful,
                incomplete,
                errored,
            },
        }
    }
}

/// Build a [`StatusMetrics`] for one status from the complete measurement
/// records. TTFT/TTFOT/ITL samples are restricted to requests whose *event*
/// (not whole lifetime) overlaps the measurement window; counts, token
/// distributions, latency, and TPOT use every in-window request.
fn bucket_from<'a>(
    requests: &[GenerativeRequestStats],
    ttft: impl Iterator<Item = &'a GenerativeRequestStats>,
    ttfot: impl Iterator<Item = &'a GenerativeRequestStats>,
    itl: impl Iterator<Item = &'a GenerativeRequestStats>,
    confidence: Option<f64>,
) -> StatusMetrics {
    let mut input_tokens = 0u64;
    let mut output_tokens = 0u64;
    let mut input_token_samples = Vec::with_capacity(requests.len());
    let mut output_token_samples = Vec::with_capacity(requests.len());
    let mut total_token_samples = Vec::with_capacity(requests.len());
    let mut latencies_ms = Vec::with_capacity(requests.len());
    let mut tpot_ms = Vec::with_capacity(requests.len());
    let mut input_words = Vec::new();
    let mut output_words = Vec::new();
    let mut input_chars = Vec::new();
    let mut output_chars = Vec::new();
    for stats in requests {
        let input = &stats.input_metrics.measured;
        let output = &stats.output_metrics.measured;
        let input_known = input.known_total_tokens();
        let output_known = output.known_total_tokens();
        if let Some(tokens) = input_known {
            input_tokens += tokens;
            input_token_samples.push(tokens as f64);
        }
        if let Some(tokens) = output_known {
            output_tokens += tokens;
            output_token_samples.push(tokens as f64);
        }
        if let (Some(input_tokens), Some(output_tokens)) = (input_known, output_known) {
            total_token_samples.push((input_tokens + output_tokens) as f64);
        }
        if let Some(words) = input.text_words {
            input_words.push(words as f64);
        }
        if let Some(words) = output.text_words {
            output_words.push(words as f64);
        }
        if let Some(chars) = input.text_characters {
            input_chars.push(chars as f64);
        }
        if let Some(chars) = output.text_characters {
            output_chars.push(chars as f64);
        }
        if let Some(seconds) = stats.request_latency {
            latencies_ms.push(seconds * 1000.0);
        }
        // TPOT includes single-token and non-streaming responses; ITL below is
        // streamed-only.
        if let Some(tpot) = stats.time_per_output_token_ms {
            tpot_ms.push(tpot);
        }
    }
    let ttft_ms: Vec<f64> = ttft.filter_map(|s| s.time_to_first_token_ms).collect();
    let ttfo_ms: Vec<f64> = ttfot
        .filter_map(|s| s.time_to_first_output_token_ms)
        .collect();
    let itl_ms: Vec<f64> = itl.filter_map(|s| s.inter_token_latency_ms).collect();

    StatusMetrics {
        request_count: requests.len() as u64,
        input_tokens,
        output_tokens,
        input_tokens_per_request: DistributionStats::from_samples_ci(
            input_token_samples,
            confidence,
        ),
        output_tokens_per_request: DistributionStats::from_samples_ci(
            output_token_samples,
            confidence,
        ),
        total_tokens_per_request: DistributionStats::from_samples_ci(
            total_token_samples,
            confidence,
        ),
        request_latency_ms: DistributionStats::from_samples_ci(latencies_ms, confidence),
        time_to_first_token_ms: DistributionStats::from_samples_ci(ttft_ms, confidence),
        time_to_first_output_token_ms: DistributionStats::from_samples(ttfo_ms),
        time_per_output_token_ms: DistributionStats::from_samples(tpot_ms),
        inter_token_latency_ms: DistributionStats::from_samples(itl_ms),
        input_words_per_request: DistributionStats::from_samples(input_words),
        output_words_per_request: DistributionStats::from_samples(output_words),
        input_characters_per_request: DistributionStats::from_samples(input_chars),
        output_characters_per_request: DistributionStats::from_samples(output_chars),
    }
}

/// Sum prompt or output tokens attributable to the portion of each request
/// that falls inside `window`. Prompt tokens count fully if their defining
/// event is in-window; output tokens are apportioned per-iteration (see
/// [`output_tokens_inside`]).
fn token_weight_in_window<'a>(
    stats: impl Iterator<Item = &'a GenerativeRequestStats>,
    window: &MeasurementWindow,
    prompt: bool,
) -> f64 {
    let mut total = 0.0;
    for stats in stats {
        if prompt {
            let at = stats
                .info
                .timings
                .first_token_iteration
                .or(stats.request_end_time);
            if at.is_some_and(|t| t >= window.measure_start && t <= window.measure_end) {
                total += stats.prompt_tokens.unwrap_or(0) as f64;
            }
        } else {
            total += output_tokens_inside(stats, window);
        }
    }
    total
}

/// Estimate how many of a request's output tokens were generated inside
/// `window`, by assuming tokens are evenly spaced between the first and last
/// token iteration timestamps (matching Python's linspace-based estimate).
///
/// Mirrors `output_tokens_timings` in Python
/// (`guidellm/schemas/base/request_stats.py`): without iteration data, or with
/// a single iteration, every output token is counted at `last_token_iteration`
/// (falling back to `request_end_time`). Only multi-iteration requests are
/// spread between the first and last timestamp.
fn output_tokens_inside(stats: &GenerativeRequestStats, window: &MeasurementWindow) -> f64 {
    let tokens = stats.output_tokens.unwrap_or(0) as f64;
    let first = stats.info.timings.first_token_iteration;
    let last = stats
        .info
        .timings
        .last_token_iteration
        .or(stats.request_end_time);
    let iters = stats.info.timings.token_iterations;
    let Some(last) = last else {
        return 0.0;
    };
    let inside = |t: f64| t >= window.measure_start && t <= window.measure_end;
    // Python's single-timing case: count everything at the last token.
    if iters <= 1 {
        return if inside(last) { tokens } else { 0.0 };
    }
    let Some(first) = first else {
        return if inside(last) { tokens } else { 0.0 };
    };
    // Evenly space iterations from first to last, matching Python linspace.
    let mut sum = 0.0;
    let per = if tokens > 1.0 {
        (tokens - 1.0) / (iters - 1) as f64
    } else {
        0.0
    };
    if inside(first) && tokens > 0.0 {
        sum += 1.0;
    }
    for i in 1..iters {
        let t = first + (last - first) * (i as f64) / (iters - 1) as f64;
        if inside(t) {
            sum += per;
        }
    }
    sum
}

/// Compute SLO attainment fraction, the number of determined requests, and
/// goodput (conforming requests/sec) for an active [`GoodputSlo`]. Errored
/// requests count as determined-but-non-conforming; `None` objectives for a
/// given metric don't affect conformance.
fn compile_goodput(
    slo: Option<&GoodputSlo>,
    successful: &[GenerativeRequestStats],
    errored: &[GenerativeRequestStats],
    window: &MeasurementWindow,
) -> (Option<f64>, u64, Option<f64>) {
    let outcome = evaluate_goodput(slo, successful, errored);
    if outcome.determined == 0 {
        return (None, 0, None);
    }
    let events: Vec<(f64, f64)> = outcome
        .conforming
        .iter()
        .filter_map(|stats| stats.request_end_time.map(|time| (time, 1.0)))
        .collect();
    let goodput = rate_distribution(&events, window.measure_start, window.measure_end).mean;
    (outcome.attainment, outcome.determined, Some(goodput))
}

/// Flatten per-request stats into the lightweight [`ScheduleSample`] rows used
/// by [`status_dist`] and [`compile_turns`] for status/turn-bucketed distributions.
fn schedule_samples<'a>(
    stats: impl Iterator<Item = &'a GenerativeRequestStats>,
) -> Vec<ScheduleSample> {
    stats
        .map(|stats| ScheduleSample {
            successful: stats.info.status == RequestStatus::Completed,
            errored: stats.info.status == RequestStatus::Errored,
            incomplete: stats.info.status == RequestStatus::Cancelled,
            dispatch: stats.request_dispatch_delay,
            scheduled: stats.request_scheduled_latency,
            predecessor: stats.turn_predecessor_delay,
            scheduling: stats.turn_scheduling_delay,
            turn_index: stats.info.turn_index,
            preceding_nodes: stats.info.preceding_nodes,
            latency_ms: stats.request_latency.map(|secs| secs * 1000.0),
            prompt_tokens: stats.prompt_tokens.map(|n| n as f64),
            output_tokens: stats.output_tokens.map(|n| n as f64),
            ttft_ms: stats.time_to_first_token_ms,
            itl_ms: stats.inter_token_latency_ms,
            cached_tokens: stats.cached_tokens.map(|n| n as f64),
            prefix_cache_hit_rate: stats.prefix_cache_hit_rate,
        })
        .collect()
}

#[derive(Clone, Debug)]
struct ScheduleSample {
    successful: bool,
    errored: bool,
    incomplete: bool,
    dispatch: Option<f64>,
    scheduled: Option<f64>,
    predecessor: Option<f64>,
    scheduling: Option<f64>,
    turn_index: u64,
    preceding_nodes: u64,
    latency_ms: Option<f64>,
    prompt_tokens: Option<f64>,
    output_tokens: Option<f64>,
    ttft_ms: Option<f64>,
    itl_ms: Option<f64>,
    cached_tokens: Option<f64>,
    prefix_cache_hit_rate: Option<f64>,
}

/// Python `DistributionSummary` shape for schedule-relative metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PyDistribution {
    pub mean: f64,
    pub median: f64,
    pub mode: f64,
    pub variance: f64,
    pub std_dev: f64,
    pub min: f64,
    pub max: f64,
    pub count: u64,
    pub total_sum: f64,
    pub percentiles: PyPercentiles,
    pub pdf: Option<()>,
    pub mean_ci: Option<ConfidenceInterval>,
    pub percentile_cis: Option<PyPercentileIntervals>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PyPercentiles {
    pub p001: f64,
    pub p01: f64,
    pub p05: f64,
    pub p10: f64,
    pub p25: f64,
    pub p50: f64,
    pub p75: f64,
    pub p90: f64,
    pub p95: f64,
    pub p99: f64,
    pub p999: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfidenceInterval {
    pub lower: f64,
    pub upper: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PyPercentileIntervals {
    pub p001: Option<ConfidenceInterval>,
    pub p01: Option<ConfidenceInterval>,
    pub p05: Option<ConfidenceInterval>,
    pub p10: Option<ConfidenceInterval>,
    pub p25: Option<ConfidenceInterval>,
    pub p50: Option<ConfidenceInterval>,
    pub p75: Option<ConfidenceInterval>,
    pub p90: Option<ConfidenceInterval>,
    pub p95: Option<ConfidenceInterval>,
    pub p99: Option<ConfidenceInterval>,
    pub p999: Option<ConfidenceInterval>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct StatusDistribution {
    pub successful: Option<PyDistribution>,
    pub incomplete: Option<PyDistribution>,
    pub errored: Option<PyDistribution>,
    pub total: Option<PyDistribution>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnMetrics {
    pub turn_index: u64,
    pub request_totals: TurnTotals,
    pub request_latency: StatusDistribution,
    pub prompt_token_count: StatusDistribution,
    pub time_to_first_token_ms: StatusDistribution,
    pub inter_token_latency_ms: StatusDistribution,
    #[serde(default)]
    pub cached_token_count: StatusDistribution,
    #[serde(default)]
    pub prefix_cache_hit_rate: StatusDistribution,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TurnTotals {
    pub successful: u64,
    pub incomplete: u64,
    pub errored: u64,
    pub total: u64,
}

/// Build a [`StatusDistribution`] (per status + total) by extracting one field
/// from each sample via `pick` and computing a Python-shaped [`PyDistribution`].
fn status_dist(
    samples: &[ScheduleSample],
    confidence: Option<f64>,
    pick: impl Fn(&ScheduleSample) -> Option<f64>,
) -> StatusDistribution {
    let ok: Vec<f64> = samples
        .iter()
        .filter(|s| s.successful)
        .filter_map(&pick)
        .collect();
    let inc: Vec<f64> = samples
        .iter()
        .filter(|s| s.incomplete)
        .filter_map(&pick)
        .collect();
    let err: Vec<f64> = samples
        .iter()
        .filter(|s| s.errored)
        .filter_map(&pick)
        .collect();
    let all: Vec<f64> = ok
        .iter()
        .chain(inc.iter())
        .chain(err.iter())
        .copied()
        .collect();
    StatusDistribution {
        successful: Some(py_distribution(&ok, confidence)),
        incomplete: Some(py_distribution(&inc, confidence)),
        errored: Some(py_distribution(&err, confidence)),
        total: Some(py_distribution(&all, confidence)),
    }
}

/// Weighted counterpart of [`status_dist`]. Zero-weight samples are dropped,
/// matching Python `from_values`' `combined_weights > 0` filter.
fn status_dist_weighted(
    samples: &[ScheduleSample],
    confidence: Option<f64>,
    pick: impl Fn(&ScheduleSample) -> Option<(f64, f64)>,
) -> StatusDistribution {
    let collect = |status: fn(&ScheduleSample) -> bool| -> Vec<(f64, f64)> {
        samples
            .iter()
            .filter(|sample| status(sample))
            .filter_map(&pick)
            .filter(|(_, weight)| *weight > 0.0)
            .collect()
    };
    let ok = collect(|sample| sample.successful);
    let inc = collect(|sample| sample.incomplete);
    let err = collect(|sample| sample.errored);
    let all: Vec<(f64, f64)> = ok
        .iter()
        .chain(inc.iter())
        .chain(err.iter())
        .copied()
        .collect();
    StatusDistribution {
        successful: Some(PyDistribution::from_weighted_values(
            ok.iter().copied(),
            None,
            confidence,
        )),
        incomplete: Some(PyDistribution::from_weighted_values(
            inc.iter().copied(),
            None,
            confidence,
        )),
        errored: Some(PyDistribution::from_weighted_values(
            err.iter().copied(),
            None,
            confidence,
        )),
        total: Some(PyDistribution::from_weighted_values(
            all.iter().copied(),
            None,
            confidence,
        )),
    }
}

/// Compute the full Python `DistributionSummary` shape (mean/median/mode/
/// variance/percentiles, plus optional confidence intervals) from raw samples.
fn py_distribution(values: &[f64], confidence: Option<f64>) -> PyDistribution {
    PyDistribution::from_weighted_values(values.iter().map(|value| (*value, 1.0)), None, confidence)
}

impl Default for PyDistribution {
    fn default() -> Self {
        py_distribution(&[], None)
    }
}

impl PyDistribution {
    /// Unweighted samples, one observation per value.
    pub fn from_samples(values: &[f64], confidence: Option<f64>) -> Self {
        py_distribution(values, confidence)
    }

    /// Time-weighted rate distribution from `(timestamp, weight)` events.
    pub fn from_rate_timings(events: &[(f64, f64)], start: f64, end: f64) -> Self {
        rate_distribution(events, start, end)
    }

    /// Weighted samples, mirroring Python `DistributionSummary.from_values`.
    ///
    /// `count` overrides the default `round(sum(weights))`; rate distributions
    /// pass their event count here. Confidence intervals are estimated only
    /// when every original weight is exactly `1.0`, as Python's
    /// `SampleUncertainty` does.
    pub fn from_weighted_values(
        input: impl IntoIterator<Item = (f64, f64)>,
        count: Option<u64>,
        confidence: Option<f64>,
    ) -> Self {
        let pdf = normalize_weighted(input, count);
        if pdf.values.is_empty() {
            return Self {
                mean: 0.0,
                median: 0.0,
                mode: 0.0,
                variance: 0.0,
                std_dev: 0.0,
                min: 0.0,
                max: 0.0,
                count: 0,
                total_sum: 0.0,
                percentiles: PyPercentiles::default(),
                pdf: None,
                mean_ci: None,
                percentile_cis: None,
            };
        }

        let NormalizedPdf {
            values,
            probabilities,
            count,
            ci_values,
        } = pdf;
        let mean = values
            .iter()
            .zip(&probabilities)
            .map(|(value, probability)| value * probability)
            .sum::<f64>();
        let variance = values
            .iter()
            .zip(&probabilities)
            .map(|(value, probability)| (value - mean).powi(2) * probability)
            .sum::<f64>();
        let std_dev = variance.sqrt();
        // numpy argmax: the first value with the largest probability.
        let mut mode = values[0];
        let mut best_probability = probabilities[0];
        for (value, probability) in values.iter().zip(&probabilities).skip(1) {
            if *probability > best_probability {
                best_probability = *probability;
                mode = *value;
            }
        }
        let percentiles = PyPercentiles {
            p001: percentile_from_pdf(&values, &probabilities, 0.001),
            p01: percentile_from_pdf(&values, &probabilities, 0.01),
            p05: percentile_from_pdf(&values, &probabilities, 0.05),
            p10: percentile_from_pdf(&values, &probabilities, 0.10),
            p25: percentile_from_pdf(&values, &probabilities, 0.25),
            p50: percentile_from_pdf(&values, &probabilities, 0.50),
            p75: percentile_from_pdf(&values, &probabilities, 0.75),
            p90: percentile_from_pdf(&values, &probabilities, 0.90),
            p95: percentile_from_pdf(&values, &probabilities, 0.95),
            p99: percentile_from_pdf(&values, &probabilities, 0.99),
            p999: percentile_from_pdf(&values, &probabilities, 0.999),
        };
        let (mean_ci, percentile_cis) = match (confidence, ci_values) {
            (Some(level), Some(sorted)) if sorted.len() >= 2 => (
                mean_confidence_interval(sorted.len() as u64, mean, std_dev, level),
                Some(percentile_intervals(&sorted, level)),
            ),
            _ => (None, None),
        };
        Self {
            mean,
            median: percentiles.p50,
            mode,
            variance,
            std_dev,
            min: values[0],
            max: values[values.len() - 1],
            count,
            total_sum: mean * count as f64,
            percentiles,
            pdf: None,
            mean_ci,
            percentile_cis,
        }
    }
}

/// Two-sided t-distribution confidence interval for the sample mean, using a
/// Bessel-corrected (unbiased) std dev.
///
/// The quantile is obtained by inverting the Student's t CDF, so the bounds
/// match the Python implementation for samples of every size.
fn mean_confidence_interval(
    count: u64,
    mean: f64,
    std_dev: f64,
    confidence: f64,
) -> Option<ConfidenceInterval> {
    if count < 2 {
        return None;
    }
    let confidence = confidence.clamp(0.5, 0.999);
    let unbiased = std_dev * (count as f64 / (count as f64 - 1.0)).sqrt();
    let t = t_ppf((1.0 + confidence) / 2.0, (count - 1) as f64);
    let half = t * unbiased / (count as f64).sqrt();
    Some(ConfidenceInterval {
        lower: mean - half,
        upper: mean + half,
    })
}

/// Degrees of freedom above which the t quantile is taken as the normal one.
///
/// At this point the two differ by roughly `2.4e-7` relative, below the
/// accuracy the quantile is reported at, so the inversion is not worth running.
const NORMAL_LIMIT_DF: f64 = 1.0e7;

/// Iteration cap when inverting the t distribution CDF.
const BISECTION_ITERATIONS: usize = 200;

/// Iteration cap for the incomplete beta continued fraction.
const BETA_CONTINUED_FRACTION_ITERATIONS: usize = 300;

/// Relative change below which the continued fraction is taken as converged.
const CONTINUED_FRACTION_TOLERANCE: f64 = 1e-15;

/// Floor used to keep the continued fraction away from division by zero.
const TINY: f64 = 1e-300;

/// Lanczos coefficients for `ln Γ` with `g = 7`.
const LANCZOS_COEFFICIENTS: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

/// Natural logarithm of the gamma function (Lanczos approximation).
fn ln_gamma(x: f64) -> f64 {
    if x < 0.5 {
        // Reflection: `Γ(x) Γ(1 - x) = π / sin(π x)`.
        let reflected = std::f64::consts::PI / (std::f64::consts::PI * x).sin();
        return reflected.ln() - ln_gamma(1.0 - x);
    }
    let g = 7.0;
    let t = x + g - 0.5;
    let mut series = LANCZOS_COEFFICIENTS[0];
    for (index, coefficient) in LANCZOS_COEFFICIENTS.iter().enumerate().skip(1) {
        series += coefficient / (x - 1.0 + index as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x - 0.5) * t.ln() - t + series.ln()
}

/// Evaluate the continued fraction of the incomplete beta function using the
/// modified Lentz algorithm.
fn beta_continued_fraction(a: f64, b: f64, x: f64) -> f64 {
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut result = d;

    for iteration in 1..=BETA_CONTINUED_FRACTION_ITERATIONS {
        let even = 2 * iteration;
        let numerator = iteration as f64 * (b - iteration as f64) * x
            / ((qam + even as f64) * (a + even as f64));
        d = 1.0 + numerator * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + numerator / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        result *= d * c;

        let numerator = -(a + iteration as f64) * (qab + iteration as f64) * x
            / ((a + even as f64) * (qap + even as f64));
        d = 1.0 + numerator * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + numerator / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let step = d * c;
        result *= step;

        if (step - 1.0).abs() < CONTINUED_FRACTION_TOLERANCE {
            break;
        }
    }

    result
}

/// Regularized incomplete beta function `I_x(a, b)`.
fn regularized_incomplete_beta(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }

    let log_prefactor = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (-x).ln_1p();
    let prefactor = log_prefactor.exp();

    if x < (a + 1.0) / (a + b + 2.0) {
        prefactor * beta_continued_fraction(a, b, x) / a
    } else {
        1.0 - prefactor * beta_continued_fraction(b, a, 1.0 - x) / b
    }
}

/// CDF of Student's t distribution.
fn t_cdf(value: f64, df: f64) -> f64 {
    let x = df / (df + value * value);
    let tail = 0.5 * regularized_incomplete_beta(df / 2.0, 0.5, x);
    if value > 0.0 {
        1.0 - tail
    } else {
        tail
    }
}

/// Student's t quantile, obtained by inverting [`t_cdf`] with a bisection
/// search. Returns `NaN` for probabilities outside `(0, 1)` or non-positive
/// degrees of freedom; callers clamp their inputs, so this stays panic-free.
fn t_ppf(probability: f64, df: f64) -> f64 {
    if !(0.0 < probability && probability < 1.0) || df <= 0.0 {
        return f64::NAN;
    }
    if df >= NORMAL_LIMIT_DF {
        return normal_ppf(probability);
    }
    if probability == 0.5 {
        return 0.0;
    }

    // Widen a bracket until the CDF straddles the target probability.
    let mut bound = normal_ppf(probability).abs().max(1.0);
    while t_cdf(bound, df) < probability {
        bound *= 2.0;
    }
    while t_cdf(-bound, df) > probability {
        bound *= 2.0;
    }

    let mut low = -bound;
    let mut high = bound;
    for _ in 0..BISECTION_ITERATIONS {
        let middle = 0.5 * (low + high);
        if t_cdf(middle, df) < probability {
            low = middle;
        } else {
            high = middle;
        }
        if high - low < 1e-12 * middle.abs().max(1.0) {
            break;
        }
    }
    0.5 * (low + high)
}

/// Inverse CDF (quantile function) of the standard normal distribution.
#[allow(clippy::excessive_precision)]
fn normal_ppf(p: f64) -> f64 {
    // Acklam approximation.
    let a = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    let b = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    let c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    let d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    let plow = 0.02425;
    let phigh = 1.0 - plow;
    if p < plow {
        let q = (-2.0 * p.ln()).sqrt();
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
    if p > phigh {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
    let q = p - 0.5;
    let r = q * q;
    (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
}

/// Confidence intervals for each standard percentile, via [`quantile_ci`].
fn percentile_intervals(sorted: &[f64], confidence: f64) -> PyPercentileIntervals {
    PyPercentileIntervals {
        p001: quantile_ci(sorted, 0.001, confidence),
        p01: quantile_ci(sorted, 0.01, confidence),
        p05: quantile_ci(sorted, 0.05, confidence),
        p10: quantile_ci(sorted, 0.10, confidence),
        p25: quantile_ci(sorted, 0.25, confidence),
        p50: quantile_ci(sorted, 0.50, confidence),
        p75: quantile_ci(sorted, 0.75, confidence),
        p90: quantile_ci(sorted, 0.90, confidence),
        p95: quantile_ci(sorted, 0.95, confidence),
        p99: quantile_ci(sorted, 0.99, confidence),
        p999: quantile_ci(sorted, 0.999, confidence),
    }
}

/// Order-statistic based confidence interval for a given `quantile`: uses a
/// normal approximation to the binomial rank distribution to pick a lower/
/// upper index into `sorted`. Returns `None` if that index would fall outside
/// the sample range (too few samples for the requested confidence).
fn quantile_ci(sorted: &[f64], quantile: f64, confidence: f64) -> Option<ConfidenceInterval> {
    let n = sorted.len();
    if n < 2 {
        return None;
    }
    let z = normal_ppf((1.0 + confidence.clamp(0.5, 0.999)) / 2.0);
    let mean = quantile * n as f64;
    let sd = (n as f64 * quantile * (1.0 - quantile)).sqrt();
    let lo = (mean - z * sd).floor() as isize;
    let hi = (mean + z * sd).ceil() as isize;
    if lo < 0 || hi as usize >= n {
        return None;
    }
    Some(ConfidenceInterval {
        lower: sorted[lo as usize],
        upper: sorted[hi as usize],
    })
}

/// Per-turn-index breakdown of request metrics, or `None` if every request
/// was turn 0 (single-turn benchmark; the field is omitted from the report).
fn compile_turns(samples: &[ScheduleSample]) -> Option<Vec<TurnMetrics>> {
    let mut indexes: Vec<u64> = samples.iter().map(|s| s.turn_index).collect();
    indexes.sort_unstable();
    indexes.dedup();
    if indexes.is_empty() || indexes == [0] {
        return None;
    }
    Some(
        indexes
            .into_iter()
            .map(|turn_index| {
                let at: Vec<ScheduleSample> = samples
                    .iter()
                    .filter(|s| s.turn_index == turn_index)
                    .cloned()
                    .collect();
                TurnMetrics {
                    turn_index,
                    request_totals: TurnTotals {
                        successful: at.iter().filter(|s| s.successful).count() as u64,
                        incomplete: at.iter().filter(|s| s.incomplete).count() as u64,
                        errored: at.iter().filter(|s| s.errored).count() as u64,
                        total: at.len() as u64,
                    },
                    request_latency: status_dist(&at, None, |s| s.latency_ms),
                    prompt_token_count: status_dist(&at, None, |s| s.prompt_tokens),
                    time_to_first_token_ms: status_dist(&at, None, |s| s.ttft_ms),
                    inter_token_latency_ms: status_dist_weighted(&at, None, |s| {
                        s.itl_ms
                            .zip(s.output_tokens)
                            .map(|(itl, tokens)| (itl, (tokens - 1.0).max(0.0)))
                    }),
                    cached_token_count: status_dist(&at, None, |s| s.cached_tokens),
                    prefix_cache_hit_rate: status_dist(&at, None, |s| s.prefix_cache_hit_rate),
                }
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GenerationRequest, GenerationResponse, RequestInfo};
    use serde_json::json;

    fn approx(left: f64, right: f64) {
        assert!((left - right).abs() < 1e-9, "expected {right}, got {left}");
    }

    fn stats(
        ttft_ms: Option<f64>,
        itl_ms: Option<f64>,
        latency_s: Option<f64>,
    ) -> GenerativeRequestStats {
        let mut stats: GenerativeRequestStats = serde_json::from_value(json!({
            "type_": "generative_request_stats",
            "request_id": "r",
            "info": {},
            "input_metrics": {},
            "output_metrics": {},
        }))
        .expect("minimal request stats deserialize");
        stats.time_to_first_token_ms = ttft_ms;
        stats.inter_token_latency_ms = itl_ms;
        stats.request_latency = latency_s;
        stats
    }

    /// Percentiles use Python's CDF nearest-rank selection, not interpolation.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn percentiles_select_from_the_cdf() {
        let distribution = PyDistribution::from_samples(&[1.0, 2.0, 3.0, 4.0, 5.0], None);
        assert_eq!(distribution.median, 3.0);
        assert_eq!(distribution.percentiles.p10, 1.0);
        assert_eq!(distribution.percentiles.p25, 2.0);
        assert_eq!(distribution.percentiles.p50, 3.0);
        assert_eq!(distribution.percentiles.p75, 4.0);
        assert_eq!(distribution.percentiles.p90, 5.0);
        assert_eq!(distribution.percentiles.p95, 5.0);
        assert_eq!(distribution.percentiles.p99, 5.0);
        assert_eq!(distribution.count, 5);
        approx(distribution.total_sum, 15.0);

        let flat = DistributionStats::from_samples(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(flat.median, Some(3.0));
        assert_eq!(flat.p95(), Some(5.0));
    }

    /// Weights merge duplicates, drop non-positive entries, and fall back to
    /// uniform probabilities when the surviving total is negligible.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn weighted_pdf_matches_python_from_values() {
        let weighted = PyDistribution::from_weighted_values([(1.0, 1.0), (2.0, 3.0)], None, None);
        approx(weighted.mean, 1.75);
        assert_eq!(weighted.mode, 2.0);
        assert_eq!(weighted.median, 2.0);
        assert_eq!(weighted.count, 4);
        approx(weighted.total_sum, 7.0);

        let duplicates =
            PyDistribution::from_weighted_values([(1.0, 1.0), (1.0, 1.0), (2.0, 1.0)], None, None);
        assert_eq!(duplicates.count, 3);
        assert_eq!(duplicates.median, 1.0);
        approx(duplicates.mean, 4.0 / 3.0);

        let zero_weight =
            PyDistribution::from_weighted_values([(1.0, 0.0), (2.0, 1.0)], None, None);
        assert_eq!(zero_weight.count, 1);
        assert_eq!(zero_weight.median, 2.0);

        let uniform = PyDistribution::from_weighted_values([(1.0, 1e-7), (2.0, 1e-7)], None, None);
        assert_eq!(uniform.percentiles.p50, 1.0);
        assert_eq!(uniform.count, 0);
    }

    /// Rate samples carry duration weights and use midpoint interval lengths.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn rate_distribution_is_time_weighted() {
        let rate = rate_distribution(&[(1.0, 1.0), (3.0, 1.0)], 0.0, 4.0);
        assert_eq!(rate.count, 2);
        approx(rate.mean, 0.5);
        approx(rate.total_sum, 1.0);
        approx(rate.median, 2.0 / 3.0);
        approx(rate.min, 0.0);
    }

    /// Combined attainment needs every objective evaluable and true; errored
    /// requests stay in each per-objective denominator.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn goodput_denominators_are_per_objective() {
        let slo = GoodputSlo {
            ttft_ms: Some(200.0),
            tpot_ms: Some(100.0),
            e2el_ms: Some(2000.0),
        };
        let conforming = stats(Some(100.0), Some(10.0), Some(1.0));
        let undetermined = stats(None, Some(10.0), Some(1.0));
        let errored = stats(None, None, None);

        let successful = [conforming, undetermined];
        let errored = [errored];
        let outcome = evaluate_goodput(Some(&slo), &successful, &errored);
        assert_eq!(outcome.conforming.len(), 1);
        assert_eq!(outcome.determined, 2);
        approx(outcome.attainment.expect("attainment"), 0.5);

        let by_metric = outcome.by_metric.expect("by-metric summaries");
        let ttft = &by_metric["ttft_ms"];
        assert_eq!(ttft.conforming_requests, 1);
        assert_eq!(ttft.determined_requests, 2);
        approx(ttft.attainment.expect("ttft attainment"), 0.5);
        let tpot = &by_metric["tpot_ms"];
        assert_eq!(tpot.conforming_requests, 2);
        assert_eq!(tpot.determined_requests, 3);
        approx(tpot.attainment.expect("tpot attainment"), 2.0 / 3.0);
    }

    /// Exact t quantiles match published two-sided tables to their precision.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn t_ppf_matches_published_quantiles() {
        let table = [
            (1.0, 12.706205),
            (2.0, 4.302653),
            (3.0, 3.182446),
            (4.0, 2.776445),
            (5.0, 2.570582),
            (6.0, 2.446912),
            (7.0, 2.364624),
            (8.0, 2.306004),
            (9.0, 2.262157),
            (10.0, 2.228139),
            (20.0, 2.085963),
            (30.0, 2.042272),
            (60.0, 2.000298),
            (120.0, 1.979930),
            (1000.0, 1.962339),
        ];
        for (df, expected) in table {
            let actual = t_ppf(0.975, df);
            assert!(
                (actual - expected).abs() < 1e-6,
                "df = {df}: expected {expected}, got {actual}"
            );
        }
    }

    /// The quantile is symmetric about a median of zero and converges to the
    /// normal quantile at large degrees of freedom.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn t_ppf_is_symmetric_and_converges() {
        assert_eq!(t_ppf(0.5, 7.0), 0.0);
        approx(t_ppf(0.3, 7.0), -t_ppf(0.7, 7.0));
        approx(t_ppf(0.975, 1.0e9), normal_ppf(0.975));
        assert!(t_ppf(0.0, 10.0).is_nan());
        assert!(t_ppf(0.975, 0.0).is_nan());
    }

    /// Guards against restoring the small-sample Cornish-Fisher approximation.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn t_ppf_is_exact_for_small_samples() {
        assert!(t_ppf(0.975, 1.0) > 12.0);
        assert!(t_ppf(0.975, 2.0) > 4.3);
    }

    fn output_stats(
        tokens: u64,
        first: Option<f64>,
        last: Option<f64>,
        iters: u64,
        end: Option<f64>,
    ) -> GenerativeRequestStats {
        let mut stats = stats(None, None, None);
        stats.output_tokens = Some(tokens);
        stats.request_start_time = Some(0.0);
        stats.request_end_time = end;
        stats.info.timings.first_token_iteration = first;
        stats.info.timings.last_token_iteration = last;
        stats.info.timings.token_iterations = iters;
        stats
    }

    /// Single-iteration requests count all output tokens at the last token
    /// timestamp, matching Python's `output_tokens_timings`.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn output_tokens_single_iteration_uses_the_last_timestamp() {
        let window = MeasurementWindow {
            request_start: 0.0,
            request_end: 10.0,
            measure_start: 2.0,
            measure_end: 4.0,
        };
        // Distinct first/last timestamps: Python uses `last`, not `first`.
        let stats = output_stats(5, Some(9.0), Some(3.0), 1, Some(10.0));
        approx(output_tokens_inside(&stats, &window), 5.0);

        let outside = output_stats(5, Some(9.0), Some(9.0), 1, Some(10.0));
        approx(output_tokens_inside(&outside, &window), 0.0);

        let no_iterations = output_stats(5, None, None, 0, Some(3.0));
        approx(output_tokens_inside(&no_iterations, &window), 5.0);
    }

    /// Multi-iteration requests spread tokens evenly from first to last.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn output_tokens_multi_iteration_uses_linspace() {
        let window = MeasurementWindow {
            request_start: 0.0,
            request_end: 10.0,
            measure_start: 2.0,
            measure_end: 4.0,
        };
        let stats = output_stats(11, Some(0.0), Some(10.0), 11, Some(10.0));
        // Iterations at t = 0..10; only t = 2, 3, 4 fall inside the window.
        approx(output_tokens_inside(&stats, &window), 3.0);
    }

    fn request_result(
        request_id: &str,
        status: RequestStatus,
        start: f64,
        end: f64,
    ) -> RequestResult {
        let mut info = RequestInfo {
            status,
            ..Default::default()
        };
        info.timings.resolve_start = Some(start);
        info.timings.request_start = Some(start);
        info.timings.request_end = Some(end);
        info.timings.first_token_iteration = Some(start + 0.5);
        info.timings.first_output_token_iteration = Some(start + 0.5);
        info.timings.last_token_iteration = Some(end);
        info.timings.token_iterations = 2;
        let mut request = GenerationRequest::new(request_id, 1, Some(1));
        request.request_id = request_id.to_string();
        RequestResult {
            request,
            response: Some(GenerationResponse::default()),
            info,
            request_args: None,
        }
    }

    /// Compilation keeps per-status ordering and trims whole requests by span.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn compile_window_preserves_status_order_and_filters_requests() {
        let mut accumulator = MetricsAccumulator::new(false);
        accumulator.update(&request_result("a", RequestStatus::Completed, 0.0, 1.0));
        accumulator.update(&request_result("b", RequestStatus::Completed, 2.0, 3.0));
        accumulator.update(&request_result("c", RequestStatus::Errored, 3.0, 4.0));
        let window = MeasurementWindow {
            request_start: 0.0,
            request_end: 4.0,
            measure_start: 2.5,
            measure_end: 3.5,
        };
        let compiled = accumulator.compile_window(&window, None);
        assert_eq!(compiled.metric_requests.successful.len(), 1);
        assert_eq!(compiled.metric_requests.successful[0].request_id, "b");
        assert_eq!(compiled.metric_requests.errored.len(), 1);
        assert_eq!(compiled.metric_requests.errored[0].request_id, "c");
        assert_eq!(compiled.metrics.successful.request_count, 1);
        assert_eq!(compiled.metrics.total.request_count, 2);
    }

    /// Mean confidence intervals match the Python implementation for
    /// samples of two through ten observations.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn mean_confidence_interval_matches_python_for_small_samples() {
        let expected = [
            (2, -4.853_102_368_085_801, 7.853_102_368_085_801),
            (3, -0.484_137_711_750_781_9, 4.484_137_711_750_781_5),
            (4, 0.445_739_743_238_987_35, 4.554_260_256_761_013),
            (5, 1.036_756_838_522_221_4, 4.963_243_161_477_779),
            (6, 1.536_685_693_020_097_8, 5.463_314_306_979_902),
            (7, 2.002_104_839_709_095_3, 5.997_895_160_290_905),
            (8, 2.452_175_327_715_578_2, 6.547_824_672_284_422),
            (9, 2.894_915_862_413_579_3, 7.105_084_137_586_42),
            (10, 3.334_149_410_331_959_6, 7.665_850_589_668_040_4),
        ];
        for (count, lower, upper) in expected {
            let values: Vec<f64> = (1..=count).map(|value| value as f64).collect();
            let distribution = PyDistribution::from_samples(&values, Some(0.95));
            let interval = distribution.mean_ci.expect("mean interval");
            approx(interval.lower, lower);
            approx(interval.upper, upper);
        }
    }
}
