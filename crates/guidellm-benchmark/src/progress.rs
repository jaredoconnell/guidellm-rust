//! Frequent status logging while a strategy is running.

use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use guidellm_schemas::{BenchmarkRequests, MetricsAccumulator, ProgressSnapshot, RequestResult};
use tokio::sync::mpsc;
use tracing::info;

fn now_unix() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Final metrics plus wall-clock bounds for console Run Summary timestamps.
pub struct StrategyMetrics {
    pub metrics: guidellm_schemas::GenerativeMetrics,
    pub requests: BenchmarkRequests,
    pub start_time: Option<f64>,
    pub end_time: Option<f64>,
}

/// Consume request results, emit ~1Hz progress logs, then compile final metrics.
pub async fn consume_with_progress(
    mut rx: mpsc::UnboundedReceiver<RequestResult>,
    mut accumulator: MetricsAccumulator,
    strategy_label: String,
    strategy_index: usize,
    streams: u64,
    status_interval: Duration,
) -> StrategyMetrics {
    let mut ticker = tokio::time::interval(status_interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    // Skip the immediate first tick so we don't log empty stats at t=0.
    ticker.tick().await;

    let wall_start = Instant::now();
    let mut last_snap = ProgressSnapshot::default();
    let mut last_instant = wall_start;
    let mut received_any = false;

    loop {
        tokio::select! {
            biased;
            maybe = rx.recv() => {
                match maybe {
                    Some(result) => {
                        received_any = true;
                        accumulator.update(&result);
                    }
                    None => break,
                }
            }
            _ = ticker.tick() => {
                if !received_any {
                    info!(
                        strategy = %strategy_label,
                        strategy_index,
                        streams,
                        elapsed_s = format!("{:.1}", wall_start.elapsed().as_secs_f64()),
                        "benchmark progress: waiting for first completed request"
                    );
                    continue;
                }
                let snap = accumulator.snapshot(now_unix());
                let window_s = last_instant.elapsed().as_secs_f64().max(1e-6);
                let recent_reqs = snap.total_requests.saturating_sub(last_snap.total_requests);
                let recent_in = snap.input_tokens.saturating_sub(last_snap.input_tokens);
                let recent_out = snap.output_tokens.saturating_sub(last_snap.output_tokens);
                let recent_rps = recent_reqs as f64 / window_s;
                let recent_itps = recent_in as f64 / window_s;
                let recent_otps = recent_out as f64 / window_s;

                // Put throughput in the message text so it stays readable in dense logs.
                let msg = format!(
                    "benchmark progress: {:.2} req/s | {:.1} out tok/s | {:.1} in tok/s (recent {:.2} req/s, {:.1} out tok/s)",
                    snap.requests_per_second,
                    snap.output_tokens_per_second,
                    snap.input_tokens_per_second,
                    recent_rps,
                    recent_otps,
                );
                info!(
                    strategy = %strategy_label,
                    strategy_index,
                    streams,
                    elapsed_s = format!("{:.1}", snap.elapsed_seconds),
                    req_per_s = format!("{:.2}", snap.requests_per_second),
                    out_tok_per_s = format!("{:.1}", snap.output_tokens_per_second),
                    in_tok_per_s = format!("{:.1}", snap.input_tokens_per_second),
                    recent_req_per_s = format!("{:.2}", recent_rps),
                    recent_out_tok_per_s = format!("{:.1}", recent_otps),
                    recent_in_tok_per_s = format!("{:.1}", recent_itps),
                    completed = snap.completed,
                    incomplete = snap.incomplete,
                    errored = snap.errored,
                    total_requests = snap.total_requests,
                    output_tokens = snap.output_tokens,
                    input_tokens = snap.input_tokens,
                    "{msg}"
                );
                last_snap = snap;
                last_instant = Instant::now();
            }
        }
    }

    let snap = accumulator.snapshot(now_unix());
    info!(
        strategy = %strategy_label,
        strategy_index,
        streams,
        elapsed_s = format!("{:.1}", snap.elapsed_seconds),
        req_per_s = format!("{:.2}", snap.requests_per_second),
        out_tok_per_s = format!("{:.1}", snap.output_tokens_per_second),
        in_tok_per_s = format!("{:.1}", snap.input_tokens_per_second),
        completed = snap.completed,
        incomplete = snap.incomplete,
        errored = snap.errored,
        total_requests = snap.total_requests,
        output_tokens = snap.output_tokens,
        input_tokens = snap.input_tokens,
        "benchmark progress: strategy draining complete"
    );

    let (start_time, end_time) = accumulator.start_end();
    let (metrics, requests) = accumulator.compile();
    StrategyMetrics {
        metrics,
        requests,
        start_time,
        end_time,
    }
}
