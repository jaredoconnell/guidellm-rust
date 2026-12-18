//! Console tables aligned with Python GuideLLM's `GenerativeBenchmarkerConsole`.
//!
//! Titles and column groups mirror the Python output so Rust vs Python runs can
//! be compared side-by-side. Supports both Rust typed reports and raw Python
//! `benchmarks.json` (nested StatusDistributionSummary metrics).
//!
//! When stdout is a color terminal, styles follow Rich's console: the title uses
//! the info style (bold light steel blue), rules and headers are bold, and
//! numbers use the `repr.number` style (bold cyan). Captured writers stay plain.

use std::io::{self, IsTerminal, Write};

use serde::Deserialize;
use serde_json::Value;

use guidellm_schemas::{DistributionStats, GenerativeMetrics};

use crate::{strategy_label_from_strategy, GenerativeBenchmarksReport};

/// Rich `StatusStyles["info"]`: bold `Colors.info` (`light_steel_blue`, `#B0C4DE`).
const INFO_TITLE: &str = "\x1b[1;38;2;176;196;222m";
/// Rich default theme `repr.number`: bold cyan.
const REPR_NUMBER: &str = "\x1b[1;36m";
const BOLD: &str = "\x1b[1m";
const RESET: &str = "\x1b[0m";
/// Rich `Colors.success` (`chartreuse1`) in bold, matching `StatusStyles["success"]`.
const SUCCESS: &str = "\x1b[1;38;2;127;255;0m";
/// Rich `StatusStyles["debug"]`.
const DIM: &str = "\x1b[2m";
/// Rich `Colors.warning` (`#FDB516`), matching upstream's warning style.
const WARNING: &str = "\x1b[38;2;253;181;22m";

/// One finalized output, shown after the console tables.
///
/// `kind` is the output discriminator (`console`, `json`, …) and `value` is the
/// finalize result (`printed to console` or the saved path).
pub struct GeneratedOutput {
    pub kind: String,
    pub value: String,
}

/// Print the post-report summary Python emits after `finalize`.
///
/// When `benchmark_count` is set (a `run`, not `export`), the success line is
/// `Benchmarking complete, generated N benchmark(s)`. Each output is a dim
/// line `  {kind:<8}: {value}`.
pub fn print_generated_outputs(
    benchmark_count: Option<usize>,
    outputs: &[GeneratedOutput],
) -> io::Result<()> {
    let mut out = io::stdout().lock();
    render_generated_outputs(&mut out, benchmark_count, outputs, stdout_wants_color())?;
    out.flush()
}

pub fn print_generated_outputs_to(
    out: &mut impl Write,
    benchmark_count: Option<usize>,
    outputs: &[GeneratedOutput],
) -> io::Result<()> {
    render_generated_outputs(out, benchmark_count, outputs, false)
}

fn render_generated_outputs(
    out: &mut impl Write,
    benchmark_count: Option<usize>,
    outputs: &[GeneratedOutput],
    color: bool,
) -> io::Result<()> {
    writeln!(out)?;
    writeln!(out)?;
    if let Some(count) = benchmark_count {
        let title = format!("Benchmarking complete, generated {count} benchmark(s)");
        write_status_line(out, "✔", &title, SUCCESS, color)?;
    }
    for output in outputs {
        let title = format!("  {:<8}: {}", output.kind, output.value);
        write_status_line(out, "…", &title, DIM, color)?;
    }
    Ok(())
}

fn write_status_line(
    out: &mut impl Write,
    icon: &str,
    title: &str,
    style: &str,
    color: bool,
) -> io::Result<()> {
    if color {
        writeln!(out, "{icon} {style}{title}{RESET}")
    } else {
        writeln!(out, "{icon} {title}")
    }
}

/// Print the same core tables Python emits (summary, text, tokens, latency, throughput).
pub fn print_console_report(report: &GenerativeBenchmarksReport) -> io::Result<()> {
    let mut out = io::stdout().lock();
    render_console_report(&mut out, report, stdout_wants_color())?;
    out.flush()
}

/// Write plain console tables to an arbitrary writer (shared by tests and capture).
pub fn print_console_report_to(
    out: &mut impl Write,
    report: &GenerativeBenchmarksReport,
) -> io::Result<()> {
    render_console_report(out, report, false)
}

fn render_console_report(
    out: &mut impl Write,
    report: &GenerativeBenchmarksReport,
    color: bool,
) -> io::Result<()> {
    let value = serde_json::to_value(report).unwrap_or(Value::Null);
    render_python_console(out, &value, color)
}

/// Print console tables from a raw JSON report (Rust or Python GuideLLM shape).
pub fn print_console_from_json_value(root: &Value) -> io::Result<()> {
    let mut out = io::stdout().lock();
    render_console_from_json(&mut out, root, stdout_wants_color())?;
    out.flush()
}

pub fn print_console_from_json_value_to(out: &mut impl Write, root: &Value) -> io::Result<()> {
    render_console_from_json(out, root, false)
}

fn render_console_from_json(out: &mut impl Write, root: &Value, color: bool) -> io::Result<()> {
    let benches = root
        .get("benchmarks")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    if benches.is_empty() {
        writeln!(out, "(no benchmarks in report)")?;
        return Ok(());
    }

    // Older Rust files used a flat StatusMetrics tree. New files and Python
    // files share the metric-first tree.
    if benches.iter().all(is_rust_shaped_benchmark) {
        let flat = flat_benches(&benches);
        render_flat_console(out, &flat, color)?;
        print_python_knee_results(out, root, color)?;
        return print_python_warnings(out, &benches, color);
    }

    render_python_console(out, root, color)
}

fn print_python_warnings(out: &mut impl Write, benches: &[Value], color: bool) -> io::Result<()> {
    for bench in benches {
        let Some(list) = bench.get("warnings").and_then(|v| v.as_array()) else {
            continue;
        };
        if list.is_empty() {
            continue;
        }
        let label = bench
            .get("config")
            .and_then(|config| config.get("strategy"))
            .or_else(|| bench.get("strategy"))
            .map(strategy_label_from_strategy)
            .unwrap_or_else(|| "unknown".into());
        writeln!(out)?;
        if color {
            writeln!(out, "{WARNING}Warnings{RESET} ({label})")?;
        } else {
            writeln!(out, "Warnings ({label})")?;
        }
        for warning in list {
            let (message, note) = match warning {
                Value::String(text) => (text.as_str(), ""),
                Value::Object(_) => (
                    warning.get("message").and_then(Value::as_str).unwrap_or(""),
                    warning.get("note").and_then(Value::as_str).unwrap_or(""),
                ),
                _ => continue,
            };
            if message.is_empty() {
                continue;
            }
            if color {
                writeln!(out, "{WARNING}⚠{RESET} {message}")?;
            } else {
                writeln!(out, "⚠ {message}")?;
            }
            if !note.is_empty() {
                writeln!(out, "  {note}")?;
            }
        }
    }
    Ok(())
}

fn render_python_console(out: &mut impl Write, root: &Value, color: bool) -> io::Result<()> {
    // Borrow the array in-place instead of cloning it; nothing below mutates it.
    let empty = Vec::new();
    let benches: &[Value] = root
        .get("benchmarks")
        .and_then(|v| v.as_array())
        .unwrap_or(&empty);
    if benches.is_empty() {
        writeln!(out, "(no benchmarks in report)")?;
        return Ok(());
    }
    writeln!(out)?;
    print_python_run_summary(out, benches, color)?;
    writeln!(out)?;
    print_python_text_metrics(out, benches, color)?;
    writeln!(out)?;
    print_python_audio_metrics(out, benches, color)?;
    writeln!(out)?;
    print_python_request_counts(out, benches, color)?;
    writeln!(out)?;
    print_python_latency(out, benches, color)?;
    writeln!(out)?;
    print_python_throughput(out, benches, color)?;
    if python_has_slo(benches) {
        writeln!(out)?;
        print_python_slo_attainment(out, benches, color)?;
    }
    print_python_knee_results(out, root, color)?;
    print_python_warnings(out, benches, color)
}

/// Same policy as Rich: `NO_COLOR` disables, `FORCE_COLOR` (other than `0`) enables,
/// `TERM=dumb` disables, otherwise color only when stdout is a terminal.
fn stdout_wants_color() -> bool {
    let force = std::env::var("FORCE_COLOR").ok();
    wants_color(
        std::env::var_os("NO_COLOR").is_some(),
        force.as_deref(),
        std::env::var("TERM").ok().as_deref() == Some("dumb"),
        io::stdout().is_terminal(),
    )
}

fn wants_color(no_color: bool, force_color: Option<&str>, term_dumb: bool, is_tty: bool) -> bool {
    if no_color {
        return false;
    }
    if let Some(force) = force_color {
        return force != "0";
    }
    if term_dumb {
        return false;
    }
    is_tty
}

/// Detect the legacy flat `StatusMetrics` report shape (vs. the current
/// metric-first tree shared with Python), so old saved reports still render.
fn is_rust_shaped_benchmark(b: &Value) -> bool {
    b.get("metrics")
        .and_then(|m| m.get("successful"))
        .and_then(|s| s.get("request_count"))
        .is_some()
}

/// One benchmark flattened out of the legacy flat-report JSON shape.
struct FlatBench {
    strategy: Value,
    start_time: Option<f64>,
    end_time: Option<f64>,
    duration: Option<f64>,
    warmup_duration: Option<f64>,
    cooldown_duration: Option<f64>,
    metrics: GenerativeMetrics,
}

/// Extract [`FlatBench`] rows from legacy-shaped benchmark JSON values.
fn flat_benches(benches: &[Value]) -> Vec<FlatBench> {
    benches
        .iter()
        .map(|b| FlatBench {
            strategy: b.get("strategy").cloned().unwrap_or(Value::Null),
            start_time: b.get("start_time").and_then(|v| v.as_f64()),
            end_time: b.get("end_time").and_then(|v| v.as_f64()),
            duration: b.get("duration").and_then(|v| v.as_f64()),
            warmup_duration: b.get("warmup_duration").and_then(|v| v.as_f64()),
            cooldown_duration: b.get("cooldown_duration").and_then(|v| v.as_f64()),
            // Deserialize directly from the borrowed `&Value` instead of cloning
            // it first for `serde_json::from_value`.
            metrics: b
                .get("metrics")
                .and_then(|m| GenerativeMetrics::deserialize(m).ok())
                .unwrap_or_default(),
        })
        .collect()
}

fn render_flat_console(out: &mut impl Write, benches: &[FlatBench], color: bool) -> io::Result<()> {
    writeln!(out)?;
    print_run_summary(out, benches, color)?;
    writeln!(out)?;
    print_text_metrics(out, benches, color)?;
    writeln!(out)?;
    print_request_counts(out, benches, color)?;
    writeln!(out)?;
    print_latency(out, benches, color)?;
    writeln!(out)?;
    print_throughput(out, benches, color)?;
    if benches
        .iter()
        .any(|bench| !bench.metrics.tool_call.is_empty())
    {
        writeln!(out)?;
        print_tool_call_metrics(out, benches, color)?;
    }
    writeln!(out)?;
    Ok(())
}

/// Format a strategy label like `concurrent@8` from a legacy-shaped bench.
fn strategy_label(bench: &FlatBench) -> String {
    crate::strategy_label_from_strategy(&bench.strategy)
}

/// Same label format as [`strategy_label`], but reading from either the
/// current (`/strategy`) or legacy (`/config/strategy`, `type_`) JSON shape.
fn strategy_from_value(b: &Value) -> String {
    let strategy = b
        .pointer("/strategy")
        .or_else(|| b.pointer("/config/strategy"))
        .or_else(|| b.get("type_").map(|_| b));
    match strategy {
        Some(strategy) => crate::strategy_label_from_strategy(strategy),
        None => "unknown".into(),
    }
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

/// Render a boxed ASCII table with up to 3 header rows (allowing merged
/// multi-column group labels, like `Timings | Start | End | Dur`) and
/// right-aligned data rows, matching Python's Rich table layout.
fn print_table(
    out: &mut impl Write,
    title: &str,
    headers: &[Vec<&str>],
    rows: &[Vec<String>],
    color: bool,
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

    let title_line = if color {
        // Icon stays unstyled, matching `Text.assemble(icon, (title, info style))`.
        format!("ℹ {INFO_TITLE}{title}{RESET}")
    } else {
        format!("ℹ {title}")
    };
    writeln!(out, "{title_line}")?;
    write_divider(out, &widths, '=', color)?;
    for row_idx in 0..3 {
        let mut line = String::from("|");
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
                line.push_str(&format!(" {:width$} |", "", width = widths[col]));
                col += 1;
            } else {
                line.push_str(&format!(" {label:<width$} |", width = width));
                col += span;
            }
        }
        write_bold_line(out, &line, color)?;
    }
    write_divider(out, &widths, '-', color)?;
    for row in rows {
        let mut line = String::from("|");
        for (i, cell) in row.iter().enumerate() {
            line.push_str(&format!(" {cell:>width$} |", width = widths[i]));
        }
        write_value_line(out, &line, color)?;
    }
    write_divider(out, &widths, '=', color)?;
    Ok(())
}

fn write_divider(out: &mut impl Write, widths: &[usize], ch: char, color: bool) -> io::Result<()> {
    let mut line = String::from("|");
    for w in widths {
        // Extend `line` directly with repeated `ch` instead of allocating a
        // throwaway `String` via `ch.to_string().repeat(...)`.
        line.extend(std::iter::repeat_n(ch, w + 2));
        line.push('|');
    }
    write_bold_line(out, &line, color)
}

fn write_bold_line(out: &mut impl Write, line: &str, color: bool) -> io::Result<()> {
    if color {
        writeln!(out, "{BOLD}{line}{RESET}")
    } else {
        writeln!(out, "{line}")
    }
}

fn write_value_line(out: &mut impl Write, line: &str, color: bool) -> io::Result<()> {
    if color {
        writeln!(out, "{}", style_value_row(line))
    } else {
        writeln!(out, "{line}")
    }
}

/// Bold the outer edges and paint numbers the way Rich's `ReprHighlighter` does.
///
/// The number pattern is Rich's `repr.number` expression: an optional sign,
/// digits, an optional fraction, and an optional exponent, not glued to a word
/// character. Timestamps therefore color each field (`12:34:56`) and `p95`
/// stays plain because `p` is a word character.
fn style_value_row(line: &str) -> String {
    let Some(rest) = line.strip_prefix('|') else {
        return highlight_numbers(line);
    };
    let (middle, bold_tail) = match rest.strip_suffix('|') {
        Some(middle) => (middle, true),
        None => (rest, false),
    };
    let mut styled = String::new();
    styled.push_str(BOLD);
    styled.push('|');
    styled.push_str(RESET);
    styled.push_str(&highlight_numbers(middle));
    if bold_tail {
        styled.push_str(BOLD);
        styled.push('|');
        styled.push_str(RESET);
    }
    styled
}

/// Wrap each number-like substring of `text` in the `repr.number` color code.
fn highlight_numbers(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if let Some(end) = number_end(&chars, i) {
            out.push_str(REPR_NUMBER);
            for ch in &chars[i..end] {
                out.push(*ch);
            }
            out.push_str(RESET);
            i = end;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

/// If a number (matching Rich's `repr.number` regex: optional sign, digits,
/// optional fraction, optional exponent, word-boundary delimited) starts at
/// `start`, return the index just past it; otherwise `None`.
fn number_end(chars: &[char], start: usize) -> Option<usize> {
    if start > 0 && is_word(chars[start - 1]) {
        return None;
    }
    let mut j = start;
    if chars.get(j) == Some(&'-') {
        j += 1;
    }
    if j >= chars.len() || !chars[j].is_ascii_digit() {
        return None;
    }
    while j < chars.len() && chars[j].is_ascii_digit() {
        j += 1;
    }
    if chars.get(j) == Some(&'.') && chars.get(j + 1).is_some_and(|c| c.is_ascii_digit()) {
        j += 1;
        while j < chars.len() && chars[j].is_ascii_digit() {
            j += 1;
        }
    }
    if matches!(chars.get(j), Some('e' | 'E')) {
        let mut k = j + 1;
        if matches!(chars.get(k), Some('+' | '-')) {
            k += 1;
        }
        if chars.get(k).is_some_and(|c| c.is_ascii_digit()) {
            while k < chars.len() && chars[k].is_ascii_digit() {
                k += 1;
            }
            j = k;
        }
    }
    // `\b` requires a word/non-word edge. A match that ends inside a word fails.
    // `\b` requires a word/non-word edge. The match ends on a digit, so it fails
    // when the next character is also a word character (for example `10e`).
    if chars.get(j).is_some_and(|c| is_word(*c)) {
        return None;
    }
    Some(j)
}

fn is_word(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}

// --- Rust typed tables -------------------------------------------------------

/// `Run Summary Info` table (timings + per-status request/token totals).
fn print_run_summary(out: &mut impl Write, benches: &[FlatBench], color: bool) -> io::Result<()> {
    let headers = vec![
        vec!["Benchmark", "Strategy", ""],
        vec!["Timings", "Start", ""],
        vec!["", "End", ""],
        vec!["", "Dur", "Sec"],
        vec!["", "Warm", "Sec"],
        vec!["", "Cool", "Sec"],
        vec!["Requests", "Comp", "Tot"],
        vec!["", "Inc", "Tot"],
        vec!["", "Err", "Tot"],
        vec!["Input Tokens", "Comp", "Tot"],
        vec!["", "Inc", "Tot"],
        vec!["", "Err", "Tot"],
        vec!["Output Tokens", "Comp", "Tot"],
        vec!["", "Inc", "Tot"],
        vec!["", "Err", "Tot"],
    ];
    let mut rows = Vec::new();
    for bench in benches {
        let m = &bench.metrics;
        rows.push(vec![
            strategy_label(bench),
            fmt_timestamp(bench.start_time),
            fmt_timestamp(bench.end_time),
            fmt_num(Some(bench.duration.unwrap_or(m.duration_seconds)), 1),
            fmt_num(Some(bench.warmup_duration.unwrap_or(0.0)), 1),
            fmt_num(Some(bench.cooldown_duration.unwrap_or(0.0)), 1),
            fmt_num(Some(m.request_totals.successful as f64), 0),
            fmt_num(Some(m.request_totals.incomplete as f64), 0),
            fmt_num(Some(m.request_totals.errored as f64), 0),
            fmt_num(Some(m.successful.input_tokens as f64), 1),
            fmt_num(Some(m.incomplete.input_tokens as f64), 1),
            fmt_num(Some(m.errored.input_tokens as f64), 1),
            fmt_num(Some(m.successful.output_tokens as f64), 1),
            fmt_num(Some(m.incomplete.output_tokens as f64), 1),
            fmt_num(Some(m.errored.output_tokens as f64), 1),
        ]);
    }
    print_table(out, "Run Summary Info", &headers, &rows, color)
}

fn dist_mdn_p95(d: &DistributionStats) -> (Option<f64>, Option<f64>) {
    (d.median, p95(d))
}

/// Approximate a per-second rate from a per-request median: `median * count /
/// duration`. This is a proxy (medians don't sum like means do), used only
/// when no direct per-second metric is available.
fn rate_from_mdn(mdn: Option<f64>, duration: f64, count: u64) -> Option<f64> {
    if duration <= 0.0 || count == 0 {
        return None;
    }
    // Mean per-second ≈ total / duration; when we only have mdn, use mean-of-totals proxy.
    mdn.map(|m| (m * count as f64) / duration)
}

/// `Text Metrics Statistics` table (tokens/words/characters per request & sec).
fn print_text_metrics(out: &mut impl Write, benches: &[FlatBench], color: bool) -> io::Result<()> {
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
    for bench in benches {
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
        color,
    )
}

/// `Tool Call Metrics Statistics` table (tool-call token/count distributions).
fn print_tool_call_metrics(
    out: &mut impl Write,
    benches: &[FlatBench],
    color: bool,
) -> io::Result<()> {
    let headers = vec![
        vec!["Benchmark", "Strategy", ""],
        vec!["Tokens", "Per Request", "Mdn"],
        vec!["", "", "p95"],
        vec!["Mixed Tokens", "Per Request", "Mdn"],
        vec!["", "", "p95"],
        vec!["Count", "Per Request", "Mdn"],
        vec!["", "", "p95"],
    ];
    let mut rows = Vec::new();
    for bench in benches {
        let tool = &bench.metrics.tool_call;
        let (tok_mdn, tok_p95) = dist_mdn_p95(&tool.tokens);
        let (mix_mdn, mix_p95) = dist_mdn_p95(&tool.mixed_tokens);
        let (cnt_mdn, cnt_p95) = dist_mdn_p95(&tool.count);
        rows.push(vec![
            strategy_label(bench),
            fmt_num(tok_mdn, 1),
            fmt_num(tok_p95, 1),
            fmt_num(mix_mdn, 1),
            fmt_num(mix_p95, 1),
            fmt_num(cnt_mdn, 1),
            fmt_num(cnt_p95, 1),
        ]);
    }
    print_table(
        out,
        "Tool Call Metrics Statistics (Completed Requests)",
        &headers,
        &rows,
        color,
    )
}

/// `Request Token Statistics` table; falls back to a mean (`tokens/requests`)
/// when the distribution has no median, e.g. older saved reports.
fn print_request_counts(
    out: &mut impl Write,
    benches: &[FlatBench],
    color: bool,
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
    for bench in benches {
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
        color,
    )
}

fn avg_tokens(tokens: u64, requests: u64) -> Option<f64> {
    if requests == 0 {
        None
    } else {
        Some(tokens as f64 / requests as f64)
    }
}

/// `Request Latency Statistics` table (end-to-end latency, TTFT/TTFOT/ITL/TPOT).
fn print_latency(out: &mut impl Write, benches: &[FlatBench], color: bool) -> io::Result<()> {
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
    for bench in benches {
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
        color,
    )
}

/// `Server Throughput Statistics` table (all requests, not just completed).
fn print_throughput(out: &mut impl Write, benches: &[FlatBench], color: bool) -> io::Result<()> {
    let headers = vec![
        vec!["Benchmark", "Strategy", ""],
        vec!["Requests", "Per Sec", "Mean"],
        vec!["Input Tokens", "Per Sec", "Mean"],
        vec!["Output Tokens", "Per Sec", "Mean"],
        vec!["Total Tokens", "Per Sec", "Mean"],
    ];
    let mut rows = Vec::new();
    for bench in benches {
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
        color,
    )
}

// --- Python JSON tables ------------------------------------------------------

/// JSON number coercion that accepts either a float or integer encoding.
fn py_f64(v: Option<&Value>) -> Option<f64> {
    v.and_then(|x| x.as_f64().or_else(|| x.as_u64().map(|u| u as f64)))
}

/// Look up `metrics.{name}.{status}` (e.g. `"input_tokens"."successful"`) in
/// a raw Python-shaped metrics JSON tree.
fn py_status_dist<'a>(metrics: &'a Value, name: &str, status: &str) -> Option<&'a Value> {
    metrics.pointer(&format!("/{name}/{status}"))
}

fn py_median(dist: Option<&Value>) -> Option<f64> {
    dist.and_then(|d| py_f64(d.get("median")))
}

/// Python's distribution JSON encodes percentile keys inconsistently across
/// versions (`p95` vs `p95.0`); try both.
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

fn py_count(dist: Option<&Value>) -> u64 {
    dist.and_then(|d| d.get("count"))
        .and_then(Value::as_u64)
        .unwrap_or(0)
}

/// Whether any benchmark has a measured prefix-cache hit-rate distribution.
fn python_has_cache_stats(benches: &[Value]) -> bool {
    benches.iter().any(|bench| {
        let metrics = bench.get("metrics").unwrap_or(&Value::Null);
        py_count(py_status_dist(
            metrics,
            "prefix_cache_hit_rate",
            "successful",
        )) > 0
    })
}

/// Whether any benchmark configured latency objectives.
fn python_has_slo(benches: &[Value]) -> bool {
    benches
        .iter()
        .any(|bench| bench.pointer("/config/slo").is_some_and(Value::is_object))
}

/// `Run Summary Info` table, reading directly from raw Python-shaped JSON
/// (used when rendering a `benchmarks.json` without the typed Rust schema).
fn print_python_run_summary(
    out: &mut impl Write,
    benches: &[Value],
    color: bool,
) -> io::Result<()> {
    let headers = vec![
        vec!["Benchmark", "Strategy", ""],
        vec!["Timings", "Start", ""],
        vec!["", "End", ""],
        vec!["", "Dur", "Sec"],
        vec!["", "Warm", "Sec"],
        vec!["", "Cool", "Sec"],
        vec!["Requests", "Comp", "Tot"],
        vec!["", "Inc", "Tot"],
        vec!["", "Err", "Tot"],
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
            fmt_num(py_f64(m.pointer("/request_totals/successful")), 0),
            fmt_num(py_f64(m.pointer("/request_totals/incomplete")), 0),
            fmt_num(py_f64(m.pointer("/request_totals/errored")), 0),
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
    print_table(out, "Run Summary Info", &headers, &rows, color)
}

/// `Text Metrics Statistics` table from raw Python-shaped JSON.
///
/// Groups with no observations are omitted, matching Rich's empty-column drop.
fn print_python_text_metrics(
    out: &mut impl Write,
    benches: &[Value],
    color: bool,
) -> io::Result<()> {
    let groups = ["tokens", "words", "characters"];
    let selected: Vec<(&str, &str)> = groups
        .iter()
        .flat_map(|group| {
            ["input", "output"].into_iter().filter_map(move |side| {
                let present = benches.iter().any(|bench| {
                    let metrics = bench.get("metrics").unwrap_or(&Value::Null);
                    let dist = metrics
                        .pointer(&format!("/text/{group}/{side}/successful"))
                        .or_else(|| match (*group, side) {
                            ("tokens", "input") => {
                                metrics.pointer("/prompt_token_count/successful")
                            }
                            ("tokens", "output") => {
                                metrics.pointer("/output_token_count/successful")
                            }
                            _ => None,
                        });
                    let rate =
                        metrics.pointer(&format!("/text/{group}/{side}_per_second/successful"));
                    py_count(dist) > 0 || py_count(rate) > 0
                });
                present.then_some((*group, side))
            })
        })
        .collect();

    let label_for = |group: &str| match group {
        "tokens" => "Tokens",
        "words" => "Words",
        _ => "Characters",
    };
    let mut headers: Vec<Vec<String>> =
        vec![vec!["Benchmark".into(), "Strategy".into(), "".into()]];
    for &(group, side) in &selected {
        let label = format!("{} {}", title_case(side), label_for(group));
        headers.push(vec![label, "Per Request".into(), "Mdn".into()]);
        headers.push(vec!["".into(), "".into(), "p95".into()]);
        headers.push(vec!["".into(), "Per Second".into(), "Mdn".into()]);
        headers.push(vec!["".into(), "".into(), "Mean".into()]);
    }
    let mut rows = Vec::new();
    for bench in benches {
        let metrics = bench.get("metrics").unwrap_or(&Value::Null);
        let mut row = vec![strategy_from_value(bench)];
        for &(group, side) in &selected {
            let dist = metrics
                .pointer(&format!("/text/{group}/{side}/successful"))
                .or_else(|| match (group, side) {
                    ("tokens", "input") => metrics.pointer("/prompt_token_count/successful"),
                    ("tokens", "output") => metrics.pointer("/output_token_count/successful"),
                    _ => None,
                });
            let rate = metrics.pointer(&format!("/text/{group}/{side}_per_second/successful"));
            row.push(fmt_num(py_median(dist), 1));
            row.push(fmt_num(py_p95(dist), 1));
            row.push(fmt_num(py_median(rate), 1));
            row.push(fmt_num(py_mean(rate), 1));
        }
        rows.push(row);
    }
    print_owned_table(
        out,
        "Text Metrics Statistics (Completed Requests)",
        &headers,
        &rows,
        color,
    )
}

/// Audio usage and generation tables from raw Python-shaped JSON.
fn print_python_audio_metrics(
    out: &mut impl Write,
    benches: &[Value],
    color: bool,
) -> io::Result<()> {
    let groups = [
        ("tokens", "Tokens"),
        ("samples", "Frames"),
        ("seconds", "Seconds"),
        ("bytes", "Bytes"),
    ];
    let has_audio = benches.iter().any(|bench| {
        let metrics = bench.get("metrics").unwrap_or(&Value::Null);
        groups.iter().any(|(key, _)| {
            py_count(metrics.pointer(&format!("/audio/{key}/output/successful"))) > 0
                || py_count(metrics.pointer(&format!("/audio/{key}/input/successful"))) > 0
        }) || py_count(metrics.pointer("/audio/ttfp_ms/output/successful")) > 0
    });
    if !has_audio {
        return Ok(());
    }

    // Python drops columns/groups that have no observations (Rich removes
    // empty columns). Only include a direction when at least one benchmark
    // reported it.
    let selected: Vec<(&str, &str)> = groups
        .iter()
        .flat_map(|(key, _)| {
            ["input", "output"].into_iter().filter_map(move |side| {
                let present = benches.iter().any(|bench| {
                    let metrics = bench.get("metrics").unwrap_or(&Value::Null);
                    py_count(metrics.pointer(&format!("/audio/{key}/{side}/successful"))) > 0
                        || py_count(
                            metrics.pointer(&format!("/audio/{key}/{side}_per_second/successful")),
                        ) > 0
                });
                present.then_some((*key, side))
            })
        })
        .collect();

    if !selected.is_empty() {
        let mut headers: Vec<Vec<String>> =
            vec![vec!["Benchmark".into(), "Strategy".into(), "".into()]];
        for &(key, side) in &selected {
            let label = match key {
                "tokens" => "Tokens",
                "samples" => "Frames",
                "seconds" => "Seconds",
                _ => "Bytes",
            };
            let group = format!("{} {}", title_case(side), label);
            headers.push(vec![group.clone(), "Per Request".into(), "Mdn".into()]);
            headers.push(vec!["".into(), "".into(), "p95".into()]);
            headers.push(vec!["".into(), "Per Second".into(), "Mdn".into()]);
            headers.push(vec!["".into(), "".into(), "Mean".into()]);
        }
        let mut rows = Vec::new();
        for bench in benches {
            let metrics = bench.get("metrics").unwrap_or(&Value::Null);
            let mut row = vec![strategy_from_value(bench)];
            for &(key, side) in &selected {
                let dist = metrics.pointer(&format!("/audio/{key}/{side}/successful"));
                let rate = metrics.pointer(&format!("/audio/{key}/{side}_per_second/successful"));
                row.push(fmt_num(py_median(dist), 1));
                row.push(fmt_num(py_p95(dist), 1));
                row.push(fmt_num(py_median(rate), 1));
                row.push(fmt_num(py_mean(rate), 1));
            }
            rows.push(row);
        }
        print_owned_table(
            out,
            "Audio Metrics Statistics (Completed Requests)",
            &headers,
            &rows,
            color,
        )?;
    }

    let generation = [
        ("ttfp_ms", "Audio TTFP", "ms"),
        ("rtf", "Audio RTF", "Ratio"),
        ("underrun_seconds", "Audio Underrun", "Sec"),
    ];
    let mut headers: Vec<Vec<String>> =
        vec![vec!["Benchmark".into(), "Strategy".into(), "".into()]];
    for (_, label, unit) in generation {
        headers.push(vec![label.into(), unit.into(), "Mdn".into()]);
        headers.push(vec!["".into(), "".into(), "Mean".into()]);
        headers.push(vec!["".into(), "".into(), "p95".into()]);
    }
    headers.push(vec![
        "Continuity OK".into(),
        "Rate 0-1".into(),
        "Mean".into(),
    ]);
    let mut rows = Vec::new();
    for bench in benches {
        let metrics = bench.get("metrics").unwrap_or(&Value::Null);
        let mut row = vec![strategy_from_value(bench)];
        for (key, _, _) in generation {
            let dist = metrics.pointer(&format!("/audio/{key}/output/successful"));
            if py_count(dist) == 0 {
                row.push("-".into());
                row.push("-".into());
                row.push("-".into());
            } else {
                row.push(fmt_num(py_median(dist), 3));
                row.push(fmt_num(py_mean(dist), 3));
                row.push(fmt_num(py_p95(dist), 3));
            }
        }
        let continuity = metrics.pointer("/audio/continuity_ok_rate/output/successful");
        row.push(if py_count(continuity) == 0 {
            "-".into()
        } else {
            fmt_num(py_mean(continuity), 3)
        });
        rows.push(row);
    }
    print_owned_table(
        out,
        "Audio Generation Statistics (Completed Requests)",
        &headers,
        &rows,
        color,
    )?;

    let mut summary_rows = Vec::new();
    for bench in benches {
        let metrics = bench.get("metrics").unwrap_or(&Value::Null);
        let seconds = metrics.pointer("/audio/seconds/output/successful");
        let generated = (py_count(seconds) > 0)
            .then(|| py_total_sum(seconds))
            .flatten();
        let throughput = py_f64(metrics.pointer("/audio/audio_throughput"));
        let aggregate_rtf = py_f64(metrics.pointer("/audio/aggregate_rtf"));
        if generated.is_none() && throughput.is_none() && aggregate_rtf.is_none() {
            continue;
        }
        summary_rows.push(vec![
            strategy_from_value(bench),
            fmt_num(generated, 3),
            fmt_num(py_f64(bench.get("duration")), 3),
            fmt_num(throughput, 3),
            fmt_num(aggregate_rtf, 3),
        ]);
    }
    if !summary_rows.is_empty() {
        let headers = vec![
            vec![
                "Benchmark".to_string(),
                "Strategy".to_string(),
                "".to_string(),
            ],
            vec![
                "Audio summary".into(),
                "Generated output audio".into(),
                "Sec".into(),
            ],
            vec![
                "Audio summary".into(),
                "Measured duration".into(),
                "Sec".into(),
            ],
            vec![
                "Audio summary".into(),
                "Audio throughput".into(),
                "audio s / wall s".into(),
            ],
            vec![
                "Audio summary".into(),
                "Aggregate RTF".into(),
                "Ratio".into(),
            ],
        ];
        print_owned_table(
            out,
            "Audio Benchmark Summary",
            &headers,
            &summary_rows,
            color,
        )?;
    }
    Ok(())
}

fn print_owned_table(
    out: &mut impl Write,
    title: &str,
    headers: &[Vec<String>],
    rows: &[Vec<String>],
    color: bool,
) -> io::Result<()> {
    let borrowed: Vec<Vec<&str>> = headers
        .iter()
        .map(|header| header.iter().map(String::as_str).collect())
        .collect();
    print_table(out, title, &borrowed, rows, color)
}

fn title_case(side: &str) -> &'static str {
    match side {
        "input" => "Input",
        _ => "Output",
    }
}

/// `Request Token Statistics` table from raw Python-shaped JSON.
fn print_python_request_counts(
    out: &mut impl Write,
    benches: &[Value],
    color: bool,
) -> io::Result<()> {
    let show_cache = python_has_cache_stats(benches);
    let mut headers = vec![
        vec!["Benchmark", "Strategy", ""],
        vec!["Input Tok", "Per Req", "Mdn"],
        vec!["", "", "p95"],
    ];
    if show_cache {
        headers.extend([
            vec!["Prefix Cache", "Hit Rate", "Mean"],
            vec!["", "", "Mdn"],
            vec!["", "", "p95"],
        ]);
    }
    headers.extend([
        vec!["Output Tok", "Per Req", "Mdn"],
        vec!["", "", "p95"],
        vec!["Total Tok", "Per Req", "Mdn"],
        vec!["", "", "p95"],
    ]);
    let mut rows = Vec::new();
    for b in benches {
        let m = b.get("metrics").unwrap_or(&Value::Null);
        let inp = py_status_dist(m, "prompt_token_count", "successful");
        let outp = py_status_dist(m, "output_token_count", "successful");
        let tot = py_status_dist(m, "total_token_count", "successful");
        let mut row = vec![
            strategy_from_value(b),
            fmt_num(py_median(inp), 1),
            fmt_num(py_p95(inp), 1),
        ];
        if show_cache {
            let hit = py_status_dist(m, "prefix_cache_hit_rate", "successful")
                .filter(|dist| py_count(Some(*dist)) > 0);
            row.extend([
                fmt_num(py_mean(hit), 3),
                fmt_num(py_median(hit), 3),
                fmt_num(py_p95(hit), 3),
            ]);
        }
        row.extend([
            fmt_num(py_median(outp), 1),
            fmt_num(py_p95(outp), 1),
            fmt_num(py_median(tot), 1),
            fmt_num(py_p95(tot), 1),
        ]);
        rows.push(row);
    }
    print_table(
        out,
        "Request Token Statistics (Completed Requests)",
        &headers,
        &rows,
        color,
    )
}

/// `Request Latency Statistics` table from raw Python-shaped JSON.
fn print_python_latency(out: &mut impl Write, benches: &[Value], color: bool) -> io::Result<()> {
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
        color,
    )
}

/// `Server Throughput Statistics` table from raw Python-shaped JSON.
fn print_python_throughput(out: &mut impl Write, benches: &[Value], color: bool) -> io::Result<()> {
    let show_goodput = python_has_slo(benches);
    let mut headers = vec![
        vec!["Benchmark", "Strategy", ""],
        vec!["Requests", "Concurrency", "Mdn"],
        vec!["", "", "Mean"],
        vec!["", "Per Sec", "Mean"],
        vec!["Input Tokens", "Per Sec", "Mean"],
        vec!["Output Tokens", "Per Sec", "Mean"],
        vec!["Total Tokens", "Per Sec", "Mean"],
    ];
    if show_goodput {
        headers.extend([
            vec!["Goodput", "Attainment", "%"],
            vec!["", "Per Sec", "Mean"],
            vec!["", "Output Tok/Sec", "Mean"],
        ]);
    }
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
        let mut row = vec![
            strategy_from_value(b),
            fmt_num(py_median(conc), 1),
            fmt_num(py_mean(conc), 1),
            fmt_num(py_mean(rps), 2),
            fmt_num(py_mean(ips), 1),
            fmt_num(py_mean(ops), 1),
            fmt_num(py_mean(tps), 1),
        ];
        if show_goodput {
            let attainment = py_f64(m.get("slo_attainment")).map(|value| value * 100.0);
            let goodput = py_status_dist(m, "request_goodput", "total")
                .or_else(|| py_status_dist(m, "request_goodput", "successful"));
            let token_goodput = py_status_dist(m, "output_token_goodput", "successful");
            row.extend([
                fmt_num(attainment, 1),
                fmt_num(py_mean(goodput), 2),
                fmt_num(py_mean(token_goodput), 1),
            ]);
        }
        rows.push(row);
    }
    print_table(
        out,
        "Server Throughput Statistics (All Requests)",
        &headers,
        &rows,
        color,
    )
}

/// `Per-Objective SLO Attainment` table from raw Python-shaped JSON.
fn print_python_slo_attainment(
    out: &mut impl Write,
    benches: &[Value],
    color: bool,
) -> io::Result<()> {
    let headers = vec![
        vec!["Benchmark", "Strategy", ""],
        vec!["SLO", "Objective", ""],
        vec!["", "Limit", ""],
        vec!["", "Units", ""],
        vec!["Requests", "Passing", ""],
        vec!["", "Evaluated", ""],
        vec!["", "Attainment", "%"],
    ];
    let mut rows = Vec::new();
    for bench in benches {
        let Some(slo) = bench.pointer("/config/slo").filter(|v| v.is_object()) else {
            continue;
        };
        let metrics = bench.get("metrics").unwrap_or(&Value::Null);
        let by_metric = metrics.get("slo_attainment_by_metric");
        let mut first = true;
        for name in ["ttft_ms", "tpot_ms", "e2el_ms"] {
            let Some(threshold) = slo.get(name) else {
                continue;
            };
            let summary = by_metric.and_then(|value| value.get(name));
            let attainment = summary
                .and_then(|value| py_f64(value.get("attainment")))
                .map(|value| value * 100.0);
            rows.push(vec![
                if first {
                    first = false;
                    strategy_from_value(bench)
                } else {
                    String::new()
                },
                name.trim_end_matches("_ms").to_uppercase(),
                fmt_num(py_f64(Some(threshold)), 0),
                if name == "tpot_ms" {
                    "ms/token".to_string()
                } else {
                    "ms".to_string()
                },
                fmt_num(
                    summary.and_then(|value| py_f64(value.get("conforming_requests"))),
                    0,
                ),
                fmt_num(
                    summary.and_then(|value| py_f64(value.get("determined_requests"))),
                    0,
                ),
                fmt_num(attainment, 1),
            ]);
        }
    }
    if rows.is_empty() {
        return Ok(());
    }
    print_table(out, "Per-Objective SLO Attainment", &headers, &rows, color)
}

/// Knee conclusion block emitted after the SLO table, matching Python's
/// `GenerativeBenchmarkerConsole.print_knee_profile_results`.
fn print_python_knee_results(out: &mut impl Write, root: &Value, color: bool) -> io::Result<()> {
    let Some(conclusions) = root.get("conclusions").and_then(Value::as_array) else {
        return Ok(());
    };
    for conclusion in conclusions {
        if conclusion.get("kind").and_then(Value::as_str) != Some("knee_detection") {
            continue;
        }
        let throughput = conclusion.pointer("/final/throughput");
        let status = throughput
            .and_then(|value| value.get("status"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let knee = throughput
            .and_then(|value| value.get("knee"))
            .and_then(Value::as_f64);
        let mut details = Vec::new();
        let (icon, title, style) = if status == "ok" && knee.is_some() {
            if let Some(saturation) = throughput
                .and_then(|value| value.get("saturation_concurrency"))
                .and_then(Value::as_f64)
            {
                details.push(format!(
                    "First measured point at/above knee: {} concurrent streams",
                    fmt_num(Some(saturation), 0)
                ));
            }
            (
                "✔",
                format!("Throughput knee: {} concurrent streams", fmt_num(knee, 2)),
                SUCCESS,
            )
        } else {
            let reason = throughput
                .and_then(|value| value.get("reason"))
                .and_then(Value::as_str)
                .unwrap_or("");
            details.push(format!("Reason: {reason}"));
            ("ℹ", "Throughput knee: not detected".to_string(), INFO_TITLE)
        };

        let plan = conclusion.get("adaptive_plan");
        if plan
            .and_then(|value| value.get("status"))
            .and_then(Value::as_str)
            == Some("ready")
        {
            let concurrencies = plan
                .and_then(|value| value.get("concurrencies"))
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .map(|item| {
                            item.as_u64()
                                .map(|number| number.to_string())
                                .unwrap_or_else(|| item.to_string())
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_default();
            details.push(format!("Adaptive points selected: {concurrencies}"));
        } else {
            let reason = plan
                .and_then(|value| value.get("reason"))
                .and_then(Value::as_str)
                .unwrap_or("");
            details.push(format!("Adaptive refinement skipped: {reason}"));
        }

        writeln!(out)?;
        write_status_line(out, icon, &title, style, color)?;
        for detail in details {
            if color {
                writeln!(out, "  {DIM}{detail}{RESET}")?;
            } else {
                writeln!(out, "  {detail}")?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Result rows color numbers the way Rich's repr highlighter does.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn value_rows_highlight_numbers_like_rich() {
        let styled = style_value_row("| concurrent@1 | 10.0 | 12:34:56 | - | p95 |");
        assert!(styled.starts_with("\x1b[1m|\x1b[0m"));
        assert!(styled.ends_with("\x1b[1m|\x1b[0m"));
        assert!(styled.contains("concurrent@\x1b[1;36m1\x1b[0m"));
        assert!(styled.contains("\x1b[1;36m10.0\x1b[0m"));
        assert!(styled.contains("\x1b[1;36m12\x1b[0m:\x1b[1;36m34\x1b[0m:\x1b[1;36m56\x1b[0m"));
        assert!(styled.contains("| - |"));
        assert!(styled.contains("p95"));
        assert!(!styled.contains("\x1b[1;36m95"));
        assert!(!styled.contains("\x1b[1;36m-"));
    }

    /// Titles use Rich's info style and rules are bold. Plain mode emits no ANSI.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn colored_table_matches_rich_title_and_rules() {
        let headers = vec![
            vec!["Benchmark", "Strategy", ""],
            vec!["Requests", "Per Sec", "Mean"],
        ];
        let rows = vec![vec!["concurrent@1".into(), "3.5".into()]];
        let mut colored = Vec::new();
        print_table(
            &mut colored,
            "Server Throughput Statistics (All Requests)",
            &headers,
            &rows,
            true,
        )
        .unwrap();
        let text = String::from_utf8(colored).unwrap();
        assert!(text.contains(
            "ℹ \x1b[1;38;2;176;196;222mServer Throughput Statistics (All Requests)\x1b[0m"
        ));
        assert!(text.contains("\x1b[1m|"));
        assert!(text.contains("\x1b[1;36m3.5\x1b[0m"));
        assert!(text.contains("concurrent@\x1b[1;36m1\x1b[0m"));

        let mut plain = Vec::new();
        print_table(
            &mut plain,
            "Server Throughput Statistics (All Requests)",
            &headers,
            &rows,
            false,
        )
        .unwrap();
        let plain_text = String::from_utf8(plain).unwrap();
        assert!(!plain_text.contains('\u{1b}'));
        assert!(plain_text.contains("Server Throughput Statistics (All Requests)"));
        assert!(plain_text.contains("3.5"));
    }

    /// Color follows Rich: NO_COLOR wins, FORCE_COLOR overrides a non-tty, dumb TERM disables.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn color_policy_matches_rich() {
        assert!(!wants_color(true, Some("1"), false, true));
        assert!(wants_color(false, Some("1"), true, false));
        assert!(wants_color(false, Some(""), false, false));
        assert!(!wants_color(false, Some("0"), false, true));
        assert!(!wants_color(false, None, true, true));
        assert!(wants_color(false, None, false, true));
        assert!(!wants_color(false, None, false, false));
    }
}
