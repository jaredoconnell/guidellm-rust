//! Frequent status logging while a strategy is running.

use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use guidellm_schemas::{MetricsAccumulator, ProgressSnapshot, RequestResult};
use indicatif::ProgressBar;
use tokio::sync::mpsc;
use tracing::info;

use crate::live::{ansi, paint_status};

/// How often the live bars redraw. Matches Python Rich `refresh_per_second=4`.
pub const LIVE_REDRAW: Duration = Duration::from_millis(250);

/// Shared bars updated from the result consumer.
pub struct LiveTick {
    pub strategy: ProgressBar,
    pub tokens: ProgressBar,
    pub overall: ProgressBar,
    pub strategy_index: usize,
    pub strategy_count: usize,
    pub max_requests: Option<u64>,
    pub max_seconds: Option<f64>,
    pub start_hm: String,
    pub label: String,
}

/// Request line and token line, matching the Python live summary.
pub fn format_live_lines(label: &str, status: &str, snap: &ProgressSnapshot) -> (String, String) {
    let lat = snap.request_latency_s.unwrap_or(0.0);
    let conc = if lat > 0.0 {
        snap.requests_per_second * lat
    } else {
        0.0
    };
    let ttft = snap.ttft_ms.unwrap_or(0.0);
    let itl = snap.itl_ms.unwrap_or(0.0);
    let prompt = snap.prompt_tokens_mean.unwrap_or(0.0);
    // Python's live "Gen" column is total tokens per request (prompt + output).
    let gen = snap.total_tokens_mean.unwrap_or(0.0);
    let tot_s = snap.input_tokens_per_second + snap.output_tokens_per_second;

    let req = format!(
        "{label} ({}) {} {}, {}, {}, {}, {}, {}",
        paint_status(status),
        ansi(36, "Req:"),
        metric(snap.requests_per_second, 1, " req/s", "", 4),
        metric(lat, 2, "s", "Lat", 4),
        metric(conc, 1, "", "Conc", 4),
        metric(snap.completed as f64, 0, "", "Comp", 5),
        metric(snap.incomplete as f64, 0, "", "Inc", 5),
        metric(snap.errored as f64, 0, "", "Err", 5),
    );
    let tok = format!(
        "{} {}, {}, {}, {}, {}, {}",
        ansi(36, "Tok:"),
        metric(snap.output_tokens_per_second, 1, "", "gen/s", 4),
        metric(tot_s, 1, "", "tot/s", 4),
        metric(ttft, 1, "ms", "TTFT", 5),
        metric(itl, 1, "ms", "ITL", 5),
        metric(prompt, 0, "", "Prompt", 4),
        metric(gen, 0, "", "Gen", 4),
    );
    (req, tok)
}

/// Format one right-aligned metric field, optionally with a colored label
/// (e.g. `  1.5 req/s`, or `0.25s Lat`).
fn metric(value: f64, decimals: usize, units: &str, label: &str, width: usize) -> String {
    let number = format!("{value:width$.decimals$}");
    if label.is_empty() {
        format!("{number}{units}")
    } else {
        format!("{number}{units} {}", ansi(36, label))
    }
}

/// Spaces to prefix the token line with so it visually aligns under the
/// request line's metrics (which start after a timestamp/spinner/label/status).
fn token_indent(label: &str) -> usize {
    // [HH:MM:SS] + spinner + percent + label + padded status, so Tok lines up with Req.
    10 + 1 + 1 + 1 + 4 + 1 + label.chars().count() + 1 + 10 + 1
}

/// Bar fill (0-1000) for this strategy, as the tighter of the request-count
/// and duration fractions (whichever constraint is closer to being hit).
fn progress_units(total_requests: u64, elapsed_s: f64, tick: &LiveTick) -> Option<u64> {
    let mut frac: Option<f64> = None;
    if let Some(n) = tick.max_requests.filter(|n| *n > 0) {
        frac = Some(total_requests as f64 / n as f64);
    }
    if let Some(secs) = tick.max_seconds.filter(|s| *s > 0.0) {
        let d = elapsed_s / secs;
        frac = Some(frac.map(|f| f.max(d)).unwrap_or(d));
    }
    frac.map(|f| (f.clamp(0.0, 1.0) * 1000.0) as u64)
}

/// Redraw this strategy's progress bars and the shared overall bar from a
/// metrics snapshot.
fn paint(tick: &LiveTick, snap: &ProgressSnapshot, status: &str, wall_elapsed: f64) {
    let units = progress_units(snap.total_requests, wall_elapsed, tick).unwrap_or(0);
    tick.strategy.set_position(units);
    tick.strategy.set_prefix(format!("[{}]", tick.start_hm));
    tick.strategy.tick();
    let (req, tok) = format_live_lines(&tick.label, status, snap);
    tick.strategy.set_message(req);
    let indent = " ".repeat(token_indent(&tick.label));
    tick.tokens.set_message(format!("{indent}{tok}"));
    let base = (tick.strategy_index as u64) * 1000;
    tick.overall.set_position(base + units);
    tick.overall.set_message(format!(
        "Generating {}/{}",
        tick.strategy_index + if status == "complete" { 1 } else { 0 },
        tick.strategy_count
    ));
}

fn now_unix() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Accumulated requests plus wall-clock bounds. The report compile applies the
/// measurement window after the run, so this stays unfiltered.
pub struct StrategyMetrics {
    pub accumulator: MetricsAccumulator,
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
    live: Option<LiveTick>,
) -> StrategyMetrics {
    let mut ticker = tokio::time::interval(status_interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    // Skip the immediate first tick so we don't log empty stats at t=0.
    ticker.tick().await;

    let mut redraw = tokio::time::interval(LIVE_REDRAW);
    redraw.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    redraw.tick().await;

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
            _ = redraw.tick(), if live.is_some() => {
                if let Some(tick) = &live {
                    let snap = if received_any {
                        accumulator.snapshot(now_unix())
                    } else {
                        ProgressSnapshot::default()
                    };
                    let status = if received_any { "running" } else { "pending" };
                    paint(tick, &snap, status, wall_start.elapsed().as_secs_f64());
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

    if let Some(tick) = &live {
        paint(tick, &snap, "complete", wall_start.elapsed().as_secs_f64());
        tick.strategy.set_position(1000);
        // Stay in the live group so later pending rows remain underneath.
        // `LiveConsole::clear` finishes every bar when the run ends.
    }

    let (start_time, end_time) = accumulator.start_end();
    StrategyMetrics {
        accumulator,
        start_time,
        end_time,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ## WRITTEN BY AI ##
    #[test]
    fn live_detail_includes_request_and_token_stats() {
        let snap = ProgressSnapshot {
            requests_per_second: 1.5,
            output_tokens_per_second: 10.0,
            input_tokens_per_second: 20.0,
            completed: 3,
            incomplete: 1,
            errored: 0,
            request_latency_s: Some(0.25),
            ttft_ms: Some(12.0),
            itl_ms: Some(4.5),
            ..ProgressSnapshot::default()
        };
        let (req, tok) = format_live_lines("synchronous", "running", &snap);
        assert!(req.contains("synchronous"));
        assert!(req.contains("Req:"));
        assert!(req.contains("Lat"));
        assert!(req.contains("Conc"));
        assert!(req.contains("Comp"));
        assert!(req.contains("Inc"));
        assert!(req.contains("Err"));
        assert!(tok.contains("Tok:"));
        assert!(tok.contains("gen/s"));
        assert!(tok.contains("tot/s"));
        assert!(tok.contains("TTFT"));
        assert!(tok.contains("ITL"));
        assert!(tok.contains("Prompt"));
        assert!(tok.contains("Gen"));
    }

    /// Percent complete is the tighter of the request-count and duration limits.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn progress_units_use_max_fraction() {
        let tick = LiveTick {
            strategy: indicatif::ProgressBar::hidden(),
            tokens: indicatif::ProgressBar::hidden(),
            overall: indicatif::ProgressBar::hidden(),
            strategy_index: 0,
            strategy_count: 1,
            max_requests: Some(10),
            max_seconds: Some(10.0),
            start_hm: "00:00:00".into(),
            label: "s".into(),
        };
        // 8/10 requests is ahead of 5s/10s, so the request limit leads.
        let units = progress_units(8, 5.0, &tick);
        assert_eq!(units, Some(800));
    }
}
