//! Console tables aligned with Python GuideLLM's `GenerativeBenchmarkerConsole`.
//!
//! Titles and column groups mirror the Python output so Rust vs Python runs can
//! be compared side-by-side. Supports both Rust typed reports and raw Python
//! `benchmarks.json` (nested StatusDistributionSummary metrics).

use std::io::{self, Write};

use serde_json::Value;

use guidellm_schemas::{DistributionStats, GenerativeMetrics};

use crate::{GenerativeBenchmark, GenerativeBenchmarksReport};

/// Print the same core tables Python emits (summary, text, tokens, latency, throughput).
pub fn print_console_report(report: &GenerativeBenchmarksReport) -> io::Result<()> {
    let mut out = io::stdout().lock();
    print_console_report_to(&mut out, report)?;
    out.flush()
}

/// Write console tables to an arbitrary writer (shared by run/export and tests).
pub fn print_console_report_to(
    out: &mut impl Write,
    report: &GenerativeBenchmarksReport,
) -> io::Result<()> {
    writeln!(out)?;
    print_run_summary(out, report)?;
    writeln!(out)?;
    print_text_metrics(out, report)?;
    writeln!(out)?;
    print_request_counts(out, report)?;
    writeln!(out)?;
    print_latency(out, report)?;
    writeln!(out)?;
    print_throughput(out, report)?;
    writeln!(out)?;
    Ok(())
}

/// Print console tables from a raw JSON report (Rust or Python GuideLLM shape).
pub fn print_console_from_json_value(root: &Value) -> io::Result<()> {
    let mut out = io::stdout().lock();
    print_console_from_json_value_to(&mut out, root)?;
    out.flush()
}

pub fn print_console_from_json_value_to(out: &mut impl Write, root: &Value) -> io::Result<()> {
    let benches = root
        .get("benchmarks")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    if benches.is_empty() {
        writeln!(out, "(no benchmarks in report)")?;
        return Ok(());
    }

    // Prefer typed path when metrics look like Rust's flat GenerativeMetrics.
    if benches.iter().all(is_rust_shaped_benchmark) {
        if let Ok(report) = serde_json::from_value::<GenerativeBenchmarksReport>(root.clone()) {
            return print_console_report_to(out, &report);
        }
    }

    writeln!(out)?;
    print_python_run_summary(out, &benches)?;
    writeln!(out)?;
    print_python_text_metrics(out, &benches)?;
    writeln!(out)?;
    print_python_request_counts(out, &benches)?;
    writeln!(out)?;
    print_python_latency(out, &benches)?;
    writeln!(out)?;
    print_python_throughput(out, &benches)?;
    writeln!(out)?;
    Ok(())
}

fn is_rust_shaped_benchmark(b: &Value) -> bool {
    b.get("metrics")
        .and_then(|m| m.get("successful"))
        .and_then(|s| s.get("request_count"))
        .is_some()
}

fn strategy_label(bench: &GenerativeBenchmark) -> String {
    let kind = bench
        .strategy
        .get("kind")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");
    match bench.strategy.get("streams").and_then(|v| v.as_u64()) {
        Some(streams) if kind == "concurrent" => format!("concurrent@{streams}"),
        Some(1) if kind == "synchronous" => "synchronous".into(),
        Some(streams) => format!("{kind}@{streams}"),
        None => kind.to_string(),
    }
}

fn strategy_from_value(b: &Value) -> String {
    if let Some(kind) = b
        .pointer("/strategy/kind")
        .and_then(|v| v.as_str())
        .or_else(|| b.pointer("/config/strategy/type_").and_then(|v| v.as_str()))
        .or_else(|| b.get("type_").and_then(|v| v.as_str()))
    {
        let streams = b
            .pointer("/strategy/streams")
            .and_then(|v| v.as_u64())
            .or_else(|| {
                b.pointer("/config/strategy/streams")
                    .and_then(|v| v.as_u64())
            });
        return match (kind, streams) {
            ("concurrent", Some(n)) => format!("concurrent@{n}"),
            ("synchronous", _) => "synchronous".into(),
            (k, Some(n)) => format!("{k}@{n}"),
            (k, None) => k.to_string(),
        };
    }
    "unknown".into()
}

fn fmt_num(v: Option<f64>, precision: usize) -> String {
    match v {
        None => "-".into(),
        Some(x) if !x.is_finite() => "-".into(),
        Some(x) => format!("{x:.precision$}"),
    }
}

fn fmt_timestamp(unix: Option<f64>) -> String {
    let Some(t) = unix else {
        return "-".into();
    };
    // Display local wall-clock HH:MM:SS like Python's rich timestamp column.
    let secs = t.floor() as i64;
    match chrono::DateTime::from_timestamp(secs, 0) {
        Some(dt) => dt
            .with_timezone(&chrono::Local)
            .format("%H:%M:%S")
            .to_string(),
        None => fmt_num(Some(t), 0),
    }
}

fn p95(stats: &DistributionStats) -> Option<f64> {
    stats.p95()
}

fn print_table(
    out: &mut impl Write,
    title: &str,
    headers: &[Vec<&str>],
    rows: &[Vec<String>],
) -> io::Result<()> {
    let ncols = headers.len();
    if ncols == 0 {
        return Ok(());
    }
    let mut widths: Vec<usize> = headers
        .iter()
        .map(|h| h.iter().map(|s| s.len()).max().unwrap_or(0))
        .collect();
    for row in rows {
        for (i, cell) in row.iter().enumerate() {
            if i < widths.len() {
                widths[i] = widths[i].max(cell.len());
            }
        }
    }
    for w in &mut widths {
        *w = (*w).max(4);
    }

    writeln!(out, "ℹ {title}")?;
    write_divider(out, &widths, '=')?;
    for row_idx in 0..3 {
        write!(out, "|")?;
        let mut col = 0;
        while col < ncols {
            let label = headers[col].get(row_idx).copied().unwrap_or("");
            let mut span = 1;
            if !label.is_empty() {
                while col + span < ncols
                    && headers[col + span]
                        .get(row_idx)
                        .copied()
                        .unwrap_or("")
                        .is_empty()
                {
                    span += 1;
                }
            }
            let width: usize = widths[col..col + span].iter().sum::<usize>() + (span - 1) * 3;
            if label.is_empty() && span == 1 {
                write!(out, " {:width$} |", "", width = widths[col])?;
                col += 1;
            } else {
                write!(out, " {label:<width$} |", width = width)?;
                col += span;
            }
        }
        writeln!(out)?;
    }
    write_divider(out, &widths, '-')?;
    for row in rows {
        write!(out, "|")?;
        for (i, cell) in row.iter().enumerate() {
            write!(out, " {cell:>width$} |", width = widths[i])?;
        }
        writeln!(out)?;
    }
    write_divider(out, &widths, '=')?;
    Ok(())
}

fn write_divider(out: &mut impl Write, widths: &[usize], ch: char) -> io::Result<()> {
    write!(out, "|")?;
    for w in widths {
        write!(out, "{s}|", s = ch.to_string().repeat(w + 2))?;
    }
    writeln!(out)
}

// --- Rust typed tables -------------------------------------------------------

fn print_run_summary(out: &mut impl Write, report: &GenerativeBenchmarksReport) -> io::Result<()> {
    let headers = vec![
        vec!["Benchmark", "Strategy", ""],
        vec!["Timings", "Start", ""],
        vec!["", "End", ""],
        vec!["", "Dur", "Sec"],
        vec!["", "Warm", "Sec"],
        vec!["", "Cool", "Sec"],
        vec!["Input Tokens", "Comp", "Tot"],
        vec!["", "Inc", "Tot"],
        vec!["", "Err", "Tot"],
        vec!["Output Tokens", "Comp", "Tot"],
        vec!["", "Inc", "Tot"],
        vec!["", "Err", "Tot"],
    ];
    let mut rows = Vec::new();
    for bench in &report.benchmarks {
        let m = &bench.metrics;
        rows.push(vec![
            strategy_label(bench),
            fmt_timestamp(bench.start_time),
            fmt_timestamp(bench.end_time),
            fmt_num(Some(bench.duration.unwrap_or(m.duration_seconds)), 1),
            fmt_num(Some(bench.warmup_duration.unwrap_or(0.0)), 1),
            fmt_num(Some(bench.cooldown_duration.unwrap_or(0.0)), 1),
            fmt_num(Some(m.successful.input_tokens as f64), 1),
            fmt_num(Some(m.incomplete.input_tokens as f64), 1),
            fmt_num(Some(m.errored.input_tokens as f64), 1),
            fmt_num(Some(m.successful.output_tokens as f64), 1),
            fmt_num(Some(m.incomplete.output_tokens as f64), 1),
            fmt_num(Some(m.errored.output_tokens as f64), 1),
        ]);
    }
    print_table(out, "Run Summary Info", &headers, &rows)
}

fn dist_mdn_p95(d: &DistributionStats) -> (Option<f64>, Option<f64>) {
    (d.median, p95(d))
}

fn rate_from_mdn(mdn: Option<f64>, duration: f64, count: u64) -> Option<f64> {
    if duration <= 0.0 || count == 0 {
        return None;
    }
    // Mean per-second ≈ total / duration; when we only have mdn, use mean-of-totals proxy.
    mdn.map(|m| (m * count as f64) / duration)
}

fn print_text_metrics(out: &mut impl Write, report: &GenerativeBenchmarksReport) -> io::Result<()> {
    // Subset of Python's Text Metrics table (tokens / words / characters).
    let headers = vec![
        vec!["Benchmark", "Strategy", ""],
        vec!["Input Tokens", "Per Request", "Mdn"],
        vec!["", "", "p95"],
        vec!["", "Per Second", "Mdn"],
        vec!["", "", "Mean"],
        vec!["Output Tokens", "Per Request", "Mdn"],
        vec!["", "", "p95"],
        vec!["", "Per Second", "Mdn"],
        vec!["", "", "Mean"],
        vec!["Input Words", "Per Request", "Mdn"],
        vec!["", "", "p95"],
        vec!["Output Words", "Per Request", "Mdn"],
        vec!["", "", "p95"],
        vec!["Input Characters", "Per Request", "Mdn"],
        vec!["", "", "p95"],
        vec!["Output Characters", "Per Request", "Mdn"],
        vec!["", "", "p95"],
    ];
    let mut rows = Vec::new();
    for bench in &report.benchmarks {
        let m = &bench.metrics;
        let s = &m.successful;
        let (in_mdn, in_p95) = dist_mdn_p95(&s.input_tokens_per_request);
        let (out_mdn, out_p95) = dist_mdn_p95(&s.output_tokens_per_request);
        let (iw_mdn, iw_p95) = dist_mdn_p95(&s.input_words_per_request);
        let (ow_mdn, ow_p95) = dist_mdn_p95(&s.output_words_per_request);
        let (ic_mdn, ic_p95) = dist_mdn_p95(&s.input_characters_per_request);
        let (oc_mdn, oc_p95) = dist_mdn_p95(&s.output_characters_per_request);
        let dur = m.duration_seconds;
        rows.push(vec![
            strategy_label(bench),
            fmt_num(in_mdn, 1),
            fmt_num(in_p95, 1),
            fmt_num(rate_from_mdn(in_mdn, dur, s.request_count), 1),
            fmt_num(Some(m.input_tokens_per_second), 1),
            fmt_num(out_mdn, 1),
            fmt_num(out_p95, 1),
            fmt_num(rate_from_mdn(out_mdn, dur, s.request_count), 1),
            fmt_num(Some(m.output_tokens_per_second), 1),
            fmt_num(iw_mdn, 1),
            fmt_num(iw_p95, 1),
            fmt_num(ow_mdn, 1),
            fmt_num(ow_p95, 1),
            fmt_num(ic_mdn, 1),
            fmt_num(ic_p95, 1),
            fmt_num(oc_mdn, 1),
            fmt_num(oc_p95, 1),
        ]);
    }
    print_table(
        out,
        "Text Metrics Statistics (Completed Requests)",
        &headers,
        &rows,
    )
}

fn print_request_counts(
    out: &mut impl Write,
    report: &GenerativeBenchmarksReport,
) -> io::Result<()> {
    let headers = vec![
        vec!["Benchmark", "Strategy", ""],
        vec!["Input Tok", "Per Req", "Mdn"],
        vec!["", "", "p95"],
        vec!["Output Tok", "Per Req", "Mdn"],
        vec!["", "", "p95"],
        vec!["Total Tok", "Per Req", "Mdn"],
        vec!["", "", "p95"],
    ];
    let mut rows = Vec::new();
    for bench in &report.benchmarks {
        let succ = &bench.metrics.successful;
        let (in_mdn, in_p95) = dist_mdn_p95(&succ.input_tokens_per_request);
        let (out_mdn, out_p95) = dist_mdn_p95(&succ.output_tokens_per_request);
        let (tot_mdn, tot_p95) = dist_mdn_p95(&succ.total_tokens_per_request);
        rows.push(vec![
            strategy_label(bench),
            fmt_num(
                in_mdn.or_else(|| avg_tokens(succ.input_tokens, succ.request_count)),
                1,
            ),
            fmt_num(
                in_p95.or_else(|| avg_tokens(succ.input_tokens, succ.request_count)),
                1,
            ),
            fmt_num(
                out_mdn.or_else(|| avg_tokens(succ.output_tokens, succ.request_count)),
                1,
            ),
            fmt_num(
                out_p95.or_else(|| avg_tokens(succ.output_tokens, succ.request_count)),
                1,
            ),
            fmt_num(tot_mdn, 1),
            fmt_num(tot_p95, 1),
        ]);
    }
    print_table(
        out,
        "Request Token Statistics (Completed Requests)",
        &headers,
        &rows,
    )
}

fn avg_tokens(tokens: u64, requests: u64) -> Option<f64> {
    if requests == 0 {
        None
    } else {
        Some(tokens as f64 / requests as f64)
    }
}

fn print_latency(out: &mut impl Write, report: &GenerativeBenchmarksReport) -> io::Result<()> {
    let headers = vec![
        vec!["Benchmark", "Strategy", ""],
        vec!["Request Latency", "Sec", "Mdn"],
        vec!["", "", "p95"],
        vec!["TTFT", "ms", "Mdn"],
        vec!["", "", "p95"],
        vec!["TTFOT", "ms", "Mdn"],
        vec!["", "", "p95"],
        vec!["ITL", "ms", "Mdn"],
        vec!["", "", "p95"],
        vec!["TPOT", "ms", "Mdn"],
        vec!["", "", "p95"],
    ];
    let mut rows = Vec::new();
    for bench in &report.benchmarks {
        let s = &bench.metrics.successful;
        rows.push(vec![
            strategy_label(bench),
            fmt_num(s.request_latency_ms.median.map(|ms| ms / 1000.0), 3),
            fmt_num(p95(&s.request_latency_ms).map(|ms| ms / 1000.0), 3),
            fmt_num(s.time_to_first_token_ms.median, 1),
            fmt_num(p95(&s.time_to_first_token_ms), 1),
            fmt_num(s.time_to_first_output_token_ms.median, 1),
            fmt_num(p95(&s.time_to_first_output_token_ms), 1),
            fmt_num(s.inter_token_latency_ms.median, 1),
            fmt_num(p95(&s.inter_token_latency_ms), 1),
            fmt_num(s.time_per_output_token_ms.median, 1),
            fmt_num(p95(&s.time_per_output_token_ms), 1),
        ]);
    }
    print_table(
        out,
        "Request Latency Statistics (Completed Requests)",
        &headers,
        &rows,
    )
}

fn print_throughput(out: &mut impl Write, report: &GenerativeBenchmarksReport) -> io::Result<()> {
    let headers = vec![
        vec!["Benchmark", "Strategy", ""],
        vec!["Requests", "Per Sec", "Mean"],
        vec!["Input Tokens", "Per Sec", "Mean"],
        vec!["Output Tokens", "Per Sec", "Mean"],
        vec!["Total Tokens", "Per Sec", "Mean"],
    ];
    let mut rows = Vec::new();
    for bench in &report.benchmarks {
        let m: &GenerativeMetrics = &bench.metrics;
        let total_tps = if m.tokens_per_second > 0.0 {
            m.tokens_per_second
        } else {
            m.input_tokens_per_second + m.output_tokens_per_second
        };
        rows.push(vec![
            strategy_label(bench),
            fmt_num(Some(m.requests_per_second), 2),
            fmt_num(Some(m.input_tokens_per_second), 1),
            fmt_num(Some(m.output_tokens_per_second), 1),
            fmt_num(Some(total_tps), 1),
        ]);
    }
    print_table(
        out,
        "Server Throughput Statistics (All Requests)",
        &headers,
        &rows,
    )
}

// --- Python JSON tables ------------------------------------------------------

fn py_f64(v: Option<&Value>) -> Option<f64> {
    v.and_then(|x| x.as_f64().or_else(|| x.as_u64().map(|u| u as f64)))
}

fn py_status_dist<'a>(metrics: &'a Value, name: &str, status: &str) -> Option<&'a Value> {
    metrics.pointer(&format!("/{name}/{status}"))
}

fn py_median(dist: Option<&Value>) -> Option<f64> {
    dist.and_then(|d| py_f64(d.get("median")))
}

fn py_p95(dist: Option<&Value>) -> Option<f64> {
    dist.and_then(|d| {
        d.pointer("/percentiles/p95")
            .and_then(|v| py_f64(Some(v)))
            .or_else(|| {
                d.pointer("/percentiles/p95.0")
                    .and_then(|v| py_f64(Some(v)))
            })
    })
}

fn py_total_sum(dist: Option<&Value>) -> Option<f64> {
    dist.and_then(|d| py_f64(d.get("total_sum")))
}

fn py_mean(dist: Option<&Value>) -> Option<f64> {
    dist.and_then(|d| py_f64(d.get("mean")))
}

fn print_python_run_summary(out: &mut impl Write, benches: &[Value]) -> io::Result<()> {
    let headers = vec![
        vec!["Benchmark", "Strategy", ""],
        vec!["Timings", "Start", ""],
        vec!["", "End", ""],
        vec!["", "Dur", "Sec"],
        vec!["", "Warm", "Sec"],
        vec!["", "Cool", "Sec"],
        vec!["Input Tokens", "Comp", "Tot"],
        vec!["", "Inc", "Tot"],
        vec!["", "Err", "Tot"],
        vec!["Output Tokens", "Comp", "Tot"],
        vec!["", "Inc", "Tot"],
        vec!["", "Err", "Tot"],
    ];
    let mut rows = Vec::new();
    for b in benches {
        let m = b.get("metrics").unwrap_or(&Value::Null);
        rows.push(vec![
            strategy_from_value(b),
            fmt_timestamp(py_f64(b.get("start_time"))),
            fmt_timestamp(py_f64(b.get("end_time"))),
            fmt_num(py_f64(b.get("duration")), 1),
            fmt_num(py_f64(b.get("warmup_duration")).or(Some(0.0)), 1),
            fmt_num(py_f64(b.get("cooldown_duration")).or(Some(0.0)), 1),
            fmt_num(
                py_total_sum(py_status_dist(m, "prompt_token_count", "successful")),
                1,
            ),
            fmt_num(
                py_total_sum(py_status_dist(m, "prompt_token_count", "incomplete")),
                1,
            ),
            fmt_num(
                py_total_sum(py_status_dist(m, "prompt_token_count", "errored")),
                1,
            ),
            fmt_num(
                py_total_sum(py_status_dist(m, "output_token_count", "successful")),
                1,
            ),
            fmt_num(
                py_total_sum(py_status_dist(m, "output_token_count", "incomplete")),
                1,
            ),
            fmt_num(
                py_total_sum(py_status_dist(m, "output_token_count", "errored")),
                1,
            ),
        ]);
    }
    print_table(out, "Run Summary Info", &headers, &rows)
}

fn print_python_text_metrics(out: &mut impl Write, benches: &[Value]) -> io::Result<()> {
    let headers = vec![
        vec!["Benchmark", "Strategy", ""],
        vec!["Input Tokens", "Per Request", "Mdn"],
        vec!["", "", "p95"],
        vec!["", "Per Second", "Mdn"],
        vec!["", "", "Mean"],
        vec!["Output Tokens", "Per Request", "Mdn"],
        vec!["", "", "p95"],
        vec!["", "Per Second", "Mdn"],
        vec!["", "", "Mean"],
        vec!["Input Words", "Per Request", "Mdn"],
        vec!["", "", "p95"],
        vec!["Output Words", "Per Request", "Mdn"],
        vec!["", "", "p95"],
        vec!["Input Characters", "Per Request", "Mdn"],
        vec!["", "", "p95"],
        vec!["Output Characters", "Per Request", "Mdn"],
        vec!["", "", "p95"],
    ];
    let mut rows = Vec::new();
    for b in benches {
        let m = b.get("metrics").unwrap_or(&Value::Null);
        let in_tok = py_status_dist(m, "text/tokens/input", "successful")
            .or_else(|| m.pointer("/text/tokens/input/successful"));
        // Prefer modality path; fall back to prompt/output_token_count.
        let in_tok = in_tok.or_else(|| py_status_dist(m, "prompt_token_count", "successful"));
        let out_tok = m
            .pointer("/text/tokens/output/successful")
            .or_else(|| py_status_dist(m, "output_token_count", "successful"));
        let in_tok_s = m.pointer("/text/tokens/input_per_second/successful");
        let out_tok_s = m.pointer("/text/tokens/output_per_second/successful");
        let in_w = m.pointer("/text/words/input/successful");
        let out_w = m.pointer("/text/words/output/successful");
        let in_c = m.pointer("/text/characters/input/successful");
        let out_c = m.pointer("/text/characters/output/successful");
        rows.push(vec![
            strategy_from_value(b),
            fmt_num(py_median(in_tok), 1),
            fmt_num(py_p95(in_tok), 1),
            fmt_num(py_median(in_tok_s), 1),
            fmt_num(py_mean(in_tok_s), 1),
            fmt_num(py_median(out_tok), 1),
            fmt_num(py_p95(out_tok), 1),
            fmt_num(py_median(out_tok_s), 1),
            fmt_num(py_mean(out_tok_s), 1),
            fmt_num(py_median(in_w), 1),
            fmt_num(py_p95(in_w), 1),
            fmt_num(py_median(out_w), 1),
            fmt_num(py_p95(out_w), 1),
            fmt_num(py_median(in_c), 1),
            fmt_num(py_p95(in_c), 1),
            fmt_num(py_median(out_c), 1),
            fmt_num(py_p95(out_c), 1),
        ]);
    }
    print_table(
        out,
        "Text Metrics Statistics (Completed Requests)",
        &headers,
        &rows,
    )
}

fn print_python_request_counts(out: &mut impl Write, benches: &[Value]) -> io::Result<()> {
    let headers = vec![
        vec!["Benchmark", "Strategy", ""],
        vec!["Input Tok", "Per Req", "Mdn"],
        vec!["", "", "p95"],
        vec!["Output Tok", "Per Req", "Mdn"],
        vec!["", "", "p95"],
        vec!["Total Tok", "Per Req", "Mdn"],
        vec!["", "", "p95"],
    ];
    let mut rows = Vec::new();
    for b in benches {
        let m = b.get("metrics").unwrap_or(&Value::Null);
        let inp = py_status_dist(m, "prompt_token_count", "successful");
        let outp = py_status_dist(m, "output_token_count", "successful");
        let tot = py_status_dist(m, "total_token_count", "successful");
        rows.push(vec![
            strategy_from_value(b),
            fmt_num(py_median(inp), 1),
            fmt_num(py_p95(inp), 1),
            fmt_num(py_median(outp), 1),
            fmt_num(py_p95(outp), 1),
            fmt_num(py_median(tot), 1),
            fmt_num(py_p95(tot), 1),
        ]);
    }
    print_table(
        out,
        "Request Token Statistics (Completed Requests)",
        &headers,
        &rows,
    )
}

fn print_python_latency(out: &mut impl Write, benches: &[Value]) -> io::Result<()> {
    let headers = vec![
        vec!["Benchmark", "Strategy", ""],
        vec!["Request Latency", "Sec", "Mdn"],
        vec!["", "", "p95"],
        vec!["TTFT", "ms", "Mdn"],
        vec!["", "", "p95"],
        vec!["TTFOT", "ms", "Mdn"],
        vec!["", "", "p95"],
        vec!["ITL", "ms", "Mdn"],
        vec!["", "", "p95"],
        vec!["TPOT", "ms", "Mdn"],
        vec!["", "", "p95"],
    ];
    let mut rows = Vec::new();
    for b in benches {
        let m = b.get("metrics").unwrap_or(&Value::Null);
        let lat = py_status_dist(m, "request_latency", "successful");
        let ttft = py_status_dist(m, "time_to_first_token_ms", "successful");
        let ttfo = py_status_dist(m, "time_to_first_output_token_ms", "successful");
        let itl = py_status_dist(m, "inter_token_latency_ms", "successful");
        let tpot = py_status_dist(m, "time_per_output_token_ms", "successful");
        rows.push(vec![
            strategy_from_value(b),
            fmt_num(py_median(lat), 3),
            fmt_num(py_p95(lat), 3),
            fmt_num(py_median(ttft), 1),
            fmt_num(py_p95(ttft), 1),
            fmt_num(py_median(ttfo), 1),
            fmt_num(py_p95(ttfo), 1),
            fmt_num(py_median(itl), 1),
            fmt_num(py_p95(itl), 1),
            fmt_num(py_median(tpot), 1),
            fmt_num(py_p95(tpot), 1),
        ]);
    }
    print_table(
        out,
        "Request Latency Statistics (Completed Requests)",
        &headers,
        &rows,
    )
}

fn print_python_throughput(out: &mut impl Write, benches: &[Value]) -> io::Result<()> {
    let headers = vec![
        vec!["Benchmark", "Strategy", ""],
        vec!["Requests", "Concurrency", "Mdn"],
        vec!["", "", "Mean"],
        vec!["", "Per Sec", "Mean"],
        vec!["Input Tokens", "Per Sec", "Mean"],
        vec!["Output Tokens", "Per Sec", "Mean"],
        vec!["Total Tokens", "Per Sec", "Mean"],
    ];
    let mut rows = Vec::new();
    for b in benches {
        let m = b.get("metrics").unwrap_or(&Value::Null);
        let conc = py_status_dist(m, "request_concurrency", "total")
            .or_else(|| py_status_dist(m, "request_concurrency", "successful"));
        let rps = py_status_dist(m, "requests_per_second", "total")
            .or_else(|| py_status_dist(m, "requests_per_second", "successful"));
        let ips = py_status_dist(m, "prompt_tokens_per_second", "total")
            .or_else(|| py_status_dist(m, "prompt_tokens_per_second", "successful"));
        let ops = py_status_dist(m, "output_tokens_per_second", "total")
            .or_else(|| py_status_dist(m, "output_tokens_per_second", "successful"));
        let tps = py_status_dist(m, "tokens_per_second", "total")
            .or_else(|| py_status_dist(m, "tokens_per_second", "successful"));
        rows.push(vec![
            strategy_from_value(b),
            fmt_num(py_median(conc), 1),
            fmt_num(py_mean(conc), 1),
            fmt_num(py_mean(rps), 2),
            fmt_num(py_mean(ips), 1),
            fmt_num(py_mean(ops), 1),
            fmt_num(py_mean(tps), 1),
        ]);
    }
    print_table(
        out,
        "Server Throughput Statistics (All Requests)",
        &headers,
        &rows,
    )
}
