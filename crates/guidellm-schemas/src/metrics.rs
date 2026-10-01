//! Metric aggregates compatible with GuideLLM console / report nesting.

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

/// Linear-interpolated percentile `p` (0-100) of an already-sorted slice.
fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let rank = (p / 100.0) * (sorted.len() as f64 - 1.0);
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let w = rank - lo as f64;
        sorted[lo] * (1.0 - w) + sorted[hi] * w
    }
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
            .filter_map(|item| item.output_metrics.tool_call_tokens.map(|n| n as f64))
            .collect();
        let mixed = stats
            .iter()
            .filter_map(|item| {
                item.output_metrics
                    .mixed_content_tool_tokens
                    .map(|n| n as f64)
            })
            .collect();
        let count = stats
            .iter()
            .filter_map(|item| item.output_metrics.tool_call_count.map(|n| n as f64))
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
        self.ttft_ms.is_some() || self.tpot_ms.is_some() || self.e2el_ms.is_some()
    }

    /// `Some(true)` conforming, `Some(false)` violating, `None` undetermined.
    pub fn is_conforming(
        &self,
        ttft_ms: Option<f64>,
        tpot_ms: Option<f64>,
        e2el_ms: Option<f64>,
    ) -> Option<bool> {
        let pairs = [
            (ttft_ms, self.ttft_ms),
            (tpot_ms, self.tpot_ms),
            (e2el_ms, self.e2el_ms),
        ];
        let mut conforming = true;
        for (value, objective) in pairs {
            let Some(objective) = objective else {
                continue;
            };
            let value = value?;
            if value > objective {
                conforming = false;
            }
        }
        Some(conforming)
    }
}

#[derive(Debug, Default)]
struct BucketAcc {
    request_count: u64,
    input_tokens: u64,
    output_tokens: u64,
    input_token_samples: Vec<f64>,
    output_token_samples: Vec<f64>,
    total_token_samples: Vec<f64>,
    latencies_ms: Vec<f64>,
    ttft_ms: Vec<f64>,
    ttfo_ms: Vec<f64>,
    tpot_ms: Vec<f64>,
    itl_ms: Vec<f64>,
    input_words: Vec<f64>,
    output_words: Vec<f64>,
    input_chars: Vec<f64>,
    output_chars: Vec<f64>,
    /// Running sums so live progress can show means without sorting samples.
    latency_sum_ms: f64,
    latency_n: u64,
    ttft_sum_ms: f64,
    ttft_n: u64,
    itl_sum_ms: f64,
    itl_n: u64,
}

impl BucketAcc {
    /// Fold one request's usage/timings into the running token, latency, and
    /// text-size samples for this status bucket (successful/incomplete/errored).
    fn update(&mut self, input: &UsageMetrics, output: &UsageMetrics, info: &crate::RequestInfo) {
        self.request_count += 1;
        let in_tokens = input.total_tokens.or(input.text_tokens).unwrap_or(0);
        let out_tokens = output.total_tokens.or(output.text_tokens).unwrap_or(0);
        self.input_tokens += in_tokens;
        self.output_tokens += out_tokens;
        self.input_token_samples.push(in_tokens as f64);
        self.output_token_samples.push(out_tokens as f64);
        self.total_token_samples
            .push((in_tokens + out_tokens) as f64);

        if let Some(w) = input.text_words {
            self.input_words.push(w as f64);
        }
        if let Some(w) = output.text_words {
            self.output_words.push(w as f64);
        }
        if let Some(c) = input.text_characters {
            self.input_chars.push(c as f64);
        }
        if let Some(c) = output.text_characters {
            self.output_chars.push(c as f64);
        }

        if let (Some(start), Some(end)) = (info.timings.request_start, info.timings.request_end) {
            let ms = (end - start) * 1000.0;
            self.latencies_ms.push(ms);
            self.latency_sum_ms += ms;
            self.latency_n += 1;
        }
        if let (Some(start), Some(first)) = (
            info.timings.request_start,
            info.timings.first_token_iteration,
        ) {
            let ms = (first - start) * 1000.0;
            self.ttft_ms.push(ms);
            self.ttft_sum_ms += ms;
            self.ttft_n += 1;
        }
        let first_out = info
            .timings
            .first_output_token_iteration
            .or(info.timings.first_token_iteration);
        if let (Some(start), Some(first)) = (info.timings.request_start, first_out) {
            self.ttfo_ms.push((first - start) * 1000.0);
        }
        if let (Some(first), Some(last)) = (
            info.timings.first_token_iteration,
            info.timings.last_token_iteration,
        ) {
            if out_tokens > 1 {
                let gen_s = (last - first).max(0.0);
                let tpot = (gen_s / (out_tokens - 1) as f64) * 1000.0;
                self.tpot_ms.push(tpot);
                self.itl_ms.push(tpot);
                self.itl_sum_ms += tpot;
                self.itl_n += 1;
            }
        }
    }

    /// Finalize accumulated samples into the reportable [`StatusMetrics`] shape.
    fn into_metrics(self, confidence: Option<f64>) -> StatusMetrics {
        StatusMetrics {
            request_count: self.request_count,
            input_tokens: self.input_tokens,
            output_tokens: self.output_tokens,
            input_tokens_per_request: DistributionStats::from_samples_ci(
                self.input_token_samples,
                confidence,
            ),
            output_tokens_per_request: DistributionStats::from_samples_ci(
                self.output_token_samples,
                confidence,
            ),
            total_tokens_per_request: DistributionStats::from_samples_ci(
                self.total_token_samples,
                confidence,
            ),
            request_latency_ms: DistributionStats::from_samples_ci(self.latencies_ms, confidence),
            time_to_first_token_ms: DistributionStats::from_samples_ci(self.ttft_ms, confidence),
            time_to_first_output_token_ms: DistributionStats::from_samples(self.ttfo_ms),
            time_per_output_token_ms: DistributionStats::from_samples(self.tpot_ms),
            inter_token_latency_ms: DistributionStats::from_samples(self.itl_ms),
            input_words_per_request: DistributionStats::from_samples(self.input_words),
            output_words_per_request: DistributionStats::from_samples(self.output_words),
            input_characters_per_request: DistributionStats::from_samples(self.input_chars),
            output_characters_per_request: DistributionStats::from_samples(self.output_chars),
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

#[derive(Debug, Default)]
pub struct MetricsAccumulator {
    prefer_response_metrics: bool,
    /// `None` keeps all requests; `Some(0)` keeps none; otherwise caps each bucket.
    sample_size: Option<usize>,
    defines_arrival_schedule: bool,
    confidence: Option<f64>,
    /// Every terminal request, in completion order. Compile filters this list.
    terminal: Vec<GenerativeRequestStats>,
    successful: BucketAcc,
    incomplete: BucketAcc,
    errored: BucketAcc,
    successful_requests: Vec<GenerativeRequestStats>,
    incomplete_requests: Vec<GenerativeRequestStats>,
    errored_requests: Vec<GenerativeRequestStats>,
    start: Option<f64>,
    end: Option<f64>,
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
    /// final report (`None` = unlimited, `Some(0)` = aggregates only).
    pub fn with_sample_size(mut self, sample_size: Option<usize>) -> Self {
        self.sample_size = sample_size;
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

    /// Push `stats` onto `bucket` while respecting the configured `sample_size` cap.
    fn maybe_keep(
        sample_size: Option<usize>,
        bucket: &mut Vec<GenerativeRequestStats>,
        stats: GenerativeRequestStats,
    ) {
        match sample_size {
            Some(0) => {}
            None => bucket.push(stats),
            Some(n) => {
                if bucket.len() < n {
                    bucket.push(stats);
                }
            }
        }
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
            itl_ms: mean_of(self.successful.itl_sum_ms, self.successful.itl_n),
            prompt_tokens_mean,
            total_tokens_mean,
        }
    }

    /// Ingest a terminal (completed/cancelled/errored) request result, updating
    /// the window bounds and the appropriate status bucket.
    pub fn update(&mut self, result: &RequestResult) {
        let completed = result.info.status == RequestStatus::Completed;
        let (input, output) = match &result.response {
            Some(resp) => resp.compile_stats(
                &result.request,
                self.prefer_response_metrics,
                completed,
                result.info.timings.token_iterations,
            ),
            None => {
                if completed {
                    (
                        result.request.input_metrics.clone(),
                        result.request.output_metrics.clone(),
                    )
                } else {
                    (
                        result.request.input_metrics.clone(),
                        UsageMetrics::default(),
                    )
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

        // `input`/`output` were already computed above; avoid recomputing
        // them inside `from_result` via a second `compile_stats` call.
        let stats =
            GenerativeRequestStats::from_result_with_metrics(result, input.clone(), output.clone());
        self.terminal.push(stats.clone());
        match result.info.status {
            RequestStatus::Completed => {
                self.successful.update(&input, &output, &result.info);
                Self::maybe_keep(self.sample_size, &mut self.successful_requests, stats);
            }
            RequestStatus::Cancelled if result.info.timings.resolve_start.is_some() => {
                self.incomplete.update(&input, &output, &result.info);
                Self::maybe_keep(self.sample_size, &mut self.incomplete_requests, stats);
            }
            RequestStatus::Errored => {
                self.errored.update(&input, &output, &result.info);
                Self::maybe_keep(self.sample_size, &mut self.errored_requests, stats);
            }
            _ => {}
        }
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
    pub fn compile(self) -> (GenerativeMetrics, BenchmarkRequests) {
        let spans = self.spans();
        let window = MeasurementWindow::enclosing(self.start.unwrap_or(0.0), &spans);
        self.compile_window(&window, None)
    }

    /// Compile using a measurement window. `slo` enables attainment and goodput.
    pub fn compile_window(
        self,
        window: &MeasurementWindow,
        slo: Option<&GoodputSlo>,
    ) -> (GenerativeMetrics, BenchmarkRequests) {
        let in_request = |stats: &&GenerativeRequestStats| {
            event_overlaps(
                stats.request_start_time,
                stats.request_end_time,
                window.measure_start,
                window.measure_end,
            )
        };
        let successful: Vec<_> = self
            .terminal
            .iter()
            .filter(|s| s.info.status == RequestStatus::Completed)
            .filter(in_request)
            .cloned()
            .collect();
        let incomplete: Vec<_> = self
            .terminal
            .iter()
            .filter(|s| {
                s.info.status == RequestStatus::Cancelled && s.info.timings.resolve_start.is_some()
            })
            .filter(in_request)
            .cloned()
            .collect();
        let errored: Vec<_> = self
            .terminal
            .iter()
            .filter(|s| s.info.status == RequestStatus::Errored)
            .filter(in_request)
            .cloned()
            .collect();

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
                stats
                    .info
                    .timings
                    .first_output_token_iteration
                    .or(stats.info.timings.first_token_iteration),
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

        let confidence = self.confidence;
        let successful_m = bucket_from(
            &successful,
            &successful
                .iter()
                .filter(|s| ttft(s))
                .cloned()
                .collect::<Vec<_>>(),
            &successful
                .iter()
                .filter(|s| ttfot(s))
                .cloned()
                .collect::<Vec<_>>(),
            &successful
                .iter()
                .filter(|s| itl(s))
                .cloned()
                .collect::<Vec<_>>(),
            confidence,
        );
        let incomplete_m = bucket_from(
            &incomplete,
            &incomplete
                .iter()
                .filter(|s| ttft(s))
                .cloned()
                .collect::<Vec<_>>(),
            &incomplete
                .iter()
                .filter(|s| ttfot(s))
                .cloned()
                .collect::<Vec<_>>(),
            &incomplete
                .iter()
                .filter(|s| itl(s))
                .cloned()
                .collect::<Vec<_>>(),
            confidence,
        );
        let errored_m = bucket_from(
            &errored,
            &errored
                .iter()
                .filter(|s| ttft(s))
                .cloned()
                .collect::<Vec<_>>(),
            &errored
                .iter()
                .filter(|s| ttfot(s))
                .cloned()
                .collect::<Vec<_>>(),
            &errored
                .iter()
                .filter(|s| itl(s))
                .cloned()
                .collect::<Vec<_>>(),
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
            compile_goodput(slo, &successful, &errored, duration);

        let overlapped: Vec<GenerativeRequestStats> = successful
            .iter()
            .cloned()
            .chain(incomplete.iter().cloned())
            .chain(errored.iter().cloned())
            .collect();
        let samples = schedule_samples(&overlapped);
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
            turns: compile_turns(&samples),
            request_totals,
            slo_attainment,
            slo_determined_requests,
            request_goodput,
            tool_call: ToolCallMetrics::from_successful(&successful),
        };
        if self.defines_arrival_schedule {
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
            successful: self.successful_requests,
            errored: self.errored_requests,
            incomplete: self.incomplete_requests,
            total: None,
        };
        (metrics, requests)
    }
}

/// Build a [`StatusMetrics`] for one status, but with ttft/ttfot/itl samples
/// restricted to requests whose *event* (not whole lifetime) overlaps the
/// measurement window, since those events can fall outside the request span.
fn bucket_from(
    requests: &[GenerativeRequestStats],
    ttft: &[GenerativeRequestStats],
    ttfot: &[GenerativeRequestStats],
    itl: &[GenerativeRequestStats],
    confidence: Option<f64>,
) -> StatusMetrics {
    let mut bucket = BucketAcc::default();
    for stats in requests {
        bucket.update(&stats.input_metrics, &stats.output_metrics, &stats.info);
    }
    bucket.ttft_ms.clear();
    bucket.ttft_sum_ms = 0.0;
    bucket.ttft_n = 0;
    bucket.ttfo_ms.clear();
    bucket.itl_ms.clear();
    bucket.itl_sum_ms = 0.0;
    bucket.itl_n = 0;
    bucket.tpot_ms.clear();
    for stats in ttft {
        if let Some(ms) = stats.time_to_first_token_ms {
            bucket.ttft_ms.push(ms);
            bucket.ttft_sum_ms += ms;
            bucket.ttft_n += 1;
        }
    }
    for stats in ttfot {
        if let Some(ms) = stats.time_to_first_output_token_ms {
            bucket.ttfo_ms.push(ms);
        }
    }
    for stats in itl {
        if let Some(ms) = stats.inter_token_latency_ms {
            bucket.itl_ms.push(ms);
            bucket.itl_sum_ms += ms;
            bucket.itl_n += 1;
            // Python's console TPOT column for this port follows inter-token latency.
            bucket.tpot_ms.push(ms);
        }
    }
    bucket.into_metrics(confidence)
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
    let Some(first) = first.filter(|_| iters > 1) else {
        return if inside(last) { tokens } else { 0.0 };
    };
    if iters == 1 {
        return if inside(first) { tokens } else { 0.0 };
    }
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
    duration: f64,
) -> (Option<f64>, u64, Option<f64>) {
    let Some(slo) = slo.filter(|slo| slo.is_active()) else {
        return (None, 0, None);
    };
    let mut conforming = 0u64;
    let mut determined = 0u64;
    for stats in successful {
        match slo.is_conforming(
            stats.time_to_first_token_ms,
            stats.inter_token_latency_ms,
            stats.request_latency.map(|secs| secs * 1000.0),
        ) {
            None => {}
            Some(true) => {
                determined += 1;
                conforming += 1;
            }
            Some(false) => determined += 1,
        }
    }
    determined += errored.len() as u64;
    if determined == 0 {
        return (None, 0, None);
    }
    let attainment = conforming as f64 / determined as f64;
    let goodput = if duration > 0.0 {
        Some(conforming as f64 / duration)
    } else {
        None
    };
    (Some(attainment), determined, goodput)
}

/// Flatten per-request stats into the lightweight [`ScheduleSample`] rows used
/// by [`status_dist`] and [`compile_turns`] for status/turn-bucketed distributions.
fn schedule_samples(stats: &[GenerativeRequestStats]) -> Vec<ScheduleSample> {
    stats
        .iter()
        .map(|stats| ScheduleSample {
            successful: stats.info.status == RequestStatus::Completed,
            errored: stats.info.status == RequestStatus::Errored,
            incomplete: stats.info.status == RequestStatus::Cancelled,
            dispatch: stats.request_dispatch_delay,
            scheduled: stats.request_scheduled_latency,
            predecessor: stats.turn_predecessor_delay,
            scheduling: stats.turn_scheduling_delay,
            turn_index: stats.info.turn_index,
            latency_ms: stats.request_latency.map(|secs| secs * 1000.0),
            prompt_tokens: stats.prompt_tokens.map(|n| n as f64),
            ttft_ms: stats.time_to_first_token_ms,
            itl_ms: stats.inter_token_latency_ms,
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
    latency_ms: Option<f64>,
    prompt_tokens: Option<f64>,
    ttft_ms: Option<f64>,
    itl_ms: Option<f64>,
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

/// Compute the full Python `DistributionSummary` shape (mean/median/mode/
/// variance/percentiles, plus optional confidence intervals) from raw samples.
fn py_distribution(values: &[f64], confidence: Option<f64>) -> PyDistribution {
    if values.is_empty() {
        return PyDistribution {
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
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let count = sorted.len() as u64;
    let total_sum: f64 = sorted.iter().sum();
    let mean = total_sum / count as f64;
    let variance = sorted.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / count as f64;
    let std_dev = variance.sqrt();
    let percentiles = PyPercentiles {
        p001: percentile_sorted(&sorted, 0.1),
        p01: percentile_sorted(&sorted, 1.0),
        p05: percentile_sorted(&sorted, 5.0),
        p10: percentile_sorted(&sorted, 10.0),
        p25: percentile_sorted(&sorted, 25.0),
        p50: percentile_sorted(&sorted, 50.0),
        p75: percentile_sorted(&sorted, 75.0),
        p90: percentile_sorted(&sorted, 90.0),
        p95: percentile_sorted(&sorted, 95.0),
        p99: percentile_sorted(&sorted, 99.0),
        p999: percentile_sorted(&sorted, 99.9),
    };
    let (mean_ci, percentile_cis) = match confidence {
        Some(level) if count >= 2 => (
            mean_confidence_interval(count, mean, std_dev, level),
            Some(percentile_intervals(&sorted, level)),
        ),
        _ => (None, None),
    };
    PyDistribution {
        mean,
        median: percentiles.p50,
        mode: mode_of(&sorted),
        variance,
        std_dev,
        min: sorted[0],
        max: *sorted.last().unwrap_or(&0.0),
        count,
        total_sum,
        percentiles,
        pdf: None,
        mean_ci,
        percentile_cis,
    }
}

impl Default for PyDistribution {
    fn default() -> Self {
        py_distribution(&[], None)
    }
}

impl PyDistribution {
    pub fn from_samples(values: &[f64], confidence: Option<f64>) -> Self {
        py_distribution(values, confidence)
    }
}

/// Most frequent value in a sorted slice (ties broken by first occurrence).
fn mode_of(sorted: &[f64]) -> f64 {
    let mut best = sorted[0];
    let mut best_n = 0usize;
    let mut current = sorted[0];
    let mut current_n = 0usize;
    for value in sorted {
        if (*value - current).abs() <= f64::EPSILON {
            current_n += 1;
        } else {
            current = *value;
            current_n = 1;
        }
        if current_n > best_n {
            best_n = current_n;
            best = current;
        }
    }
    best
}

/// Two-sided t-distribution confidence interval for the sample mean, matching
/// Python's `scipy.stats.t.interval` with a Bessel-corrected (unbiased) std dev.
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

/// Student's t quantile via the normal quantile and a Cornish-Fisher correction.
fn t_ppf(probability: f64, df: f64) -> f64 {
    let z = normal_ppf(probability);
    if df >= 1000.0 {
        return z;
    }
    let g1 = (z.powi(3) + z) / (4.0 * df);
    let g2 = (5.0 * z.powi(5) + 16.0 * z.powi(3) + 3.0 * z) / (96.0 * df * df);
    z + g1 + g2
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
                    inter_token_latency_ms: status_dist(&at, None, |s| s.itl_ms),
                }
            })
            .collect(),
    )
}
