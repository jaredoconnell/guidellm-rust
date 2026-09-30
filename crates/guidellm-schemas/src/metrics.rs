//! Metric aggregates compatible with GuideLLM console / report nesting.

use serde::{Deserialize, Serialize};

use crate::{
    BenchmarkRequests, GenerativeRequestStats, RequestResult, RequestStatus, UsageMetrics,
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
}

impl DistributionStats {
    pub fn from_samples(mut samples: Vec<f64>) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        samples.sort_unstable_by(f64::total_cmp);
        let count = samples.len() as u64;
        let sum: f64 = samples.iter().sum();
        let mean = Some(sum / count as f64);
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
        Self {
            count,
            mean,
            median,
            min,
            max,
            percentiles,
        }
    }

    pub fn p95(&self) -> Option<f64> {
        self.percentiles
            .get("p95")
            .and_then(|v| v.as_f64())
            .or_else(|| self.percentiles.get("p95.0").and_then(|v| v.as_f64()))
    }
}

fn mean_of(sum: f64, n: u64) -> Option<f64> {
    if n == 0 {
        None
    } else {
        Some(sum / n as f64)
    }
}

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

    fn into_metrics(self) -> StatusMetrics {
        StatusMetrics {
            request_count: self.request_count,
            input_tokens: self.input_tokens,
            output_tokens: self.output_tokens,
            input_tokens_per_request: DistributionStats::from_samples(self.input_token_samples),
            output_tokens_per_request: DistributionStats::from_samples(self.output_token_samples),
            total_tokens_per_request: DistributionStats::from_samples(self.total_token_samples),
            request_latency_ms: DistributionStats::from_samples(self.latencies_ms),
            time_to_first_token_ms: DistributionStats::from_samples(self.ttft_ms),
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
    pub fn new(prefer_response_metrics: bool) -> Self {
        Self {
            prefer_response_metrics,
            ..Default::default()
        }
    }

    pub fn with_sample_size(mut self, sample_size: Option<usize>) -> Self {
        self.sample_size = sample_size;
        self
    }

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

        let stats = GenerativeRequestStats::from_result(result, self.prefer_response_metrics);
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

    pub fn compile(self) -> (GenerativeMetrics, BenchmarkRequests) {
        let successful = self.successful.into_metrics();
        let incomplete = self.incomplete.into_metrics();
        let errored = self.errored.into_metrics();
        let duration = match (self.start, self.end) {
            (Some(s), Some(e)) => (e - s).max(0.0),
            _ => 0.0,
        };
        let total = StatusMetrics {
            request_count: successful.request_count
                + incomplete.request_count
                + errored.request_count,
            input_tokens: successful.input_tokens + incomplete.input_tokens + errored.input_tokens,
            output_tokens: successful.output_tokens
                + incomplete.output_tokens
                + errored.output_tokens,
            ..Default::default()
        };
        let rps = if duration > 0.0 {
            total.request_count as f64 / duration
        } else {
            0.0
        };
        let otps = if duration > 0.0 {
            total.output_tokens as f64 / duration
        } else {
            0.0
        };
        let itps = if duration > 0.0 {
            total.input_tokens as f64 / duration
        } else {
            0.0
        };
        let metrics = GenerativeMetrics {
            successful,
            incomplete,
            errored,
            total,
            requests_per_second: rps,
            output_tokens_per_second: otps,
            input_tokens_per_second: itps,
            tokens_per_second: itps + otps,
            duration_seconds: duration,
        };
        let requests = BenchmarkRequests {
            successful: self.successful_requests,
            errored: self.errored_requests,
            incomplete: self.incomplete_requests,
            total: None,
        };
        (metrics, requests)
    }
}
