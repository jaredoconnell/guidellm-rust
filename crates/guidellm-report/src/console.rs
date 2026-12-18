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
    render_console_report(
        &mut out,
        report,
        stdout_wants_color(),
        TableLayout::stdout(),
    )?;
    out.flush()
}

/// Write plain console tables to an arbitrary writer (shared by tests and capture).
pub fn print_console_report_to(
    out: &mut impl Write,
    report: &GenerativeBenchmarksReport,
) -> io::Result<()> {
    render_console_report(out, report, false, TableLayout::unbounded())
}

fn render_console_report(
    out: &mut impl Write,
    report: &GenerativeBenchmarksReport,
    color: bool,
    layout: TableLayout,
) -> io::Result<()> {
    let value = serde_json::to_value(report).unwrap_or(Value::Null);
    render_python_console(out, &value, color, layout)
}

/// Print console tables from a raw JSON report (Rust or Python GuideLLM shape).
pub fn print_console_from_json_value(root: &Value) -> io::Result<()> {
    let mut out = io::stdout().lock();
    render_console_from_json(&mut out, root, stdout_wants_color(), TableLayout::stdout())?;
    out.flush()
}

pub fn print_console_from_json_value_to(out: &mut impl Write, root: &Value) -> io::Result<()> {
    render_console_from_json(out, root, false, TableLayout::unbounded())
}

fn render_console_from_json(
    out: &mut impl Write,
    root: &Value,
    color: bool,
    layout: TableLayout,
) -> io::Result<()> {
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
        render_flat_console(out, &flat, color, layout)?;
        print_python_knee_results(out, root, color)?;
        return print_python_warnings(out, &benches, color);
    }

    render_python_console(out, root, color, layout)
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

fn render_python_console(
    out: &mut impl Write,
    root: &Value,
    color: bool,
    layout: TableLayout,
) -> io::Result<()> {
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
    print_python_run_summary(out, benches, color, layout)?;
    writeln!(out)?;
    print_python_text_metrics(out, benches, color, layout)?;
    writeln!(out)?;
    print_python_audio_metrics(out, benches, color, layout)?;
    writeln!(out)?;
    print_python_request_counts(out, benches, color, layout)?;
    writeln!(out)?;
    print_python_latency(out, benches, color, layout)?;
    writeln!(out)?;
    print_python_throughput(out, benches, color, layout)?;
    if python_has_slo(benches) {
        writeln!(out)?;
        print_python_slo_attainment(out, benches, color, layout)?;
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

fn render_flat_console(
    out: &mut impl Write,
    benches: &[FlatBench],
    color: bool,
    layout: TableLayout,
) -> io::Result<()> {
    writeln!(out)?;
    print_run_summary(out, benches, color, layout)?;
    writeln!(out)?;
    print_text_metrics(out, benches, color, layout)?;
    writeln!(out)?;
    print_request_counts(out, benches, color, layout)?;
    writeln!(out)?;
    print_latency(out, benches, color, layout)?;
    writeln!(out)?;
    print_throughput(out, benches, color, layout)?;
    if benches
        .iter()
        .any(|bench| !bench.metrics.tool_call.is_empty())
    {
        writeln!(out)?;
        print_tool_call_metrics(out, benches, color, layout)?;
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

/// Narrowest table column, keeping at least one space of cell padding.
const MIN_COLUMN_WIDTH: usize = 4;
/// Narrowest numeric column, so a clipped value still carries significant digits.
const MIN_VALUE_WIDTH: usize = 6;
/// Characters a numeric cell may lose to `…` before a table overflows.
const MAX_ELLIPSIS_CHARS: usize = 2;

/// Width budget for console tables.
///
/// [`TableLayout::stdout`] carries the terminal width so wide tables wrap,
/// clip, or stack their column groups instead of running past the right edge;
/// [`TableLayout::unbounded`] keeps the natural width for captured writers.
#[derive(Clone, Copy)]
struct TableLayout {
    max_width: Option<usize>,
}

impl TableLayout {
    fn unbounded() -> Self {
        Self { max_width: None }
    }

    fn stdout() -> Self {
        Self {
            max_width: stdout_terminal_width(),
        }
    }
}

/// Rich's `Console.width`: `COLUMNS` overrides the terminal size, and piped
/// output is not width-limited because scripts read it, not people.
fn stdout_terminal_width() -> Option<usize> {
    if !io::stdout().is_terminal() {
        return None;
    }
    std::env::var("COLUMNS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|width| *width > 0)
        .or_else(terminal_columns)
}

/// Width of the stdout terminal, queried with `TIOCGWINSZ`.
#[cfg(unix)]
fn terminal_columns() -> Option<usize> {
    use std::os::fd::AsRawFd;

    let mut size: libc::winsize = unsafe { std::mem::zeroed() };
    // SAFETY: TIOCGWINSZ only writes the `winsize` it is handed, for stdout's fd.
    let status = unsafe { libc::ioctl(io::stdout().as_raw_fd(), libc::TIOCGWINSZ, &mut size) };
    (status == 0 && size.ws_col > 0).then_some(size.ws_col as usize)
}

#[cfg(not(unix))]
fn terminal_columns() -> Option<usize> {
    None
}

/// Number of characters a cell occupies. Cells are ASCII today; counting
/// characters keeps `…` clipping honest.
fn display_width(text: &str) -> usize {
    text.chars().count()
}

/// Printed width of a table with these column widths: the leading border plus
/// a one-space gutter, the cell, and a divider for every column.
fn table_width(widths: &[usize]) -> usize {
    1 + widths.iter().map(|width| width + 3).sum::<usize>()
}

/// Widest printed width of a header label kept on one line.
fn longest_word(text: &str) -> usize {
    text.split(' ').map(display_width).max().unwrap_or(0)
}

/// Grow the columns in `start..start + span` until a label of `label_width`
/// fits across them, spreading the extra width evenly. A group label spanning
/// several columns must not widen its first column alone.
fn ensure_span(widths: &mut [usize], start: usize, span: usize, label_width: usize) {
    let end = (start + span).min(widths.len());
    if end <= start {
        return;
    }
    let gutters = (end - start - 1) * 3;
    let mut deficit =
        label_width.saturating_sub(widths[start..end].iter().sum::<usize>() + gutters);
    let mut col = start;
    while deficit > 0 {
        widths[col] += 1;
        deficit -= 1;
        col += 1;
        if col == end {
            col = start;
        }
    }
}

/// Header cells of one logical row as `(start column, span, label)`, where a
/// label spans every following column whose cell in this row is empty.
fn header_row_cells<'a>(headers: &'a [Vec<&'a str>], row: usize) -> Vec<(usize, usize, &'a str)> {
    let mut cells = Vec::new();
    let mut col = 0;
    while col < headers.len() {
        let label = headers[col].get(row).copied().unwrap_or("");
        let mut span = 1;
        if !label.is_empty() {
            while col + span < headers.len()
                && headers[col + span]
                    .get(row)
                    .copied()
                    .unwrap_or("")
                    .is_empty()
            {
                span += 1;
            }
        }
        cells.push((col, span, label));
        col += span;
    }
    cells
}

/// Logical header rows; tables always print three (group, name, units).
fn header_row_count(headers: &[Vec<&str>]) -> usize {
    headers.iter().map(Vec::len).max().unwrap_or(0).max(3)
}

/// Printed width of a label spanning `span` columns.
fn span_width(widths: &[usize], start: usize, span: usize) -> usize {
    let end = (start + span).min(widths.len());
    if end <= start {
        return 0;
    }
    widths[start..end].iter().sum::<usize>() + (end - start - 1) * 3
}

/// Clip `text` to `width` characters, marking the cut with `…`.
fn ellipsize(text: &str, width: usize) -> String {
    if display_width(text) <= width {
        return text.to_string();
    }
    if width == 0 {
        return String::new();
    }
    let mut clipped: String = text.chars().take(width - 1).collect();
    clipped.push('…');
    clipped
}

/// Break `text` into lines no wider than `width`, splitting at spaces. A word
/// wider than `width` is clipped with `…`.
fn wrap_cell(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut lines = Vec::new();
    let mut current = String::new();
    for word in text.split(' ') {
        let word = ellipsize(word, width);
        let word_width = display_width(&word);
        if current.is_empty() {
            current = word;
        } else if display_width(&current) + 1 + word_width <= width {
            current.push(' ');
            current.push_str(&word);
        } else {
            lines.push(std::mem::take(&mut current));
            current = word;
        }
    }
    lines.push(current);
    lines
}

/// True for cells holding a measured value; strategy labels and timestamps
/// keep their text intact because their meaning is in the characters.
fn is_numeric_cell(cell: &str) -> bool {
    let cell = cell.trim();
    cell.is_empty() || cell == "-" || cell.parse::<f64>().is_ok()
}

/// Column widths for one table, narrowest last.
struct WidthPlans {
    /// Every cell on one line.
    natural: Vec<usize>,
    /// Header labels wrapped at spaces; values intact.
    wrapped: Vec<usize>,
    /// Numeric values may also lose up to [`MAX_ELLIPSIS_CHARS`] characters.
    clipped: Vec<usize>,
}

fn width_plans(headers: &[Vec<&str>], rows: &[Vec<&str>]) -> WidthPlans {
    let ncols = headers.len();
    let mut data = vec![0usize; ncols];
    let mut numeric = vec![true; ncols];
    for row in rows {
        for (col, cell) in row.iter().enumerate().take(ncols) {
            data[col] = data[col].max(display_width(cell));
            numeric[col] &= is_numeric_cell(cell);
        }
    }
    let mut natural = vec![MIN_COLUMN_WIDTH; ncols];
    let mut header_words = vec![MIN_COLUMN_WIDTH; ncols];
    for row in 0..header_row_count(headers) {
        for (start, span, label) in header_row_cells(headers, row) {
            ensure_span(&mut natural, start, span, display_width(label));
            ensure_span(&mut header_words, start, span, longest_word(label));
        }
    }
    let natural: Vec<usize> = (0..ncols).map(|col| natural[col].max(data[col])).collect();
    let wrapped: Vec<usize> = (0..ncols)
        .map(|col| header_words[col].max(data[col]))
        .collect();
    let clipped: Vec<usize> = (0..ncols)
        .map(|col| {
            if numeric[col] {
                header_words[col]
                    .max(data[col].saturating_sub(MAX_ELLIPSIS_CHARS))
                    .max(MIN_VALUE_WIDTH)
            } else {
                wrapped[col]
            }
        })
        .collect();
    WidthPlans {
        natural,
        wrapped,
        clipped,
    }
}

/// Column widths for one table: natural when it fits, else header labels
/// wrapped, else numeric cells clipped with `…`, else the narrowest plan (the
/// caller then stacks column groups so each table fits).
fn plan_table_widths(
    headers: &[Vec<&str>],
    rows: &[Vec<&str>],
    max_width: Option<usize>,
) -> Vec<usize> {
    let plans = width_plans(headers, rows);
    let Some(max_width) = max_width else {
        return plans.natural;
    };
    if table_width(&plans.natural) <= max_width {
        return plans.natural;
    }
    let budget = max_width.saturating_sub(1 + 3 * headers.len());
    if plans.wrapped.iter().sum::<usize>() <= budget {
        return shrink_widths(&plans.natural, &plans.wrapped, budget);
    }
    if plans.clipped.iter().sum::<usize>() <= budget {
        return shrink_widths(&plans.wrapped, &plans.clipped, budget);
    }
    // Even clipping cannot fit; the caller splits the table.
    shrink_widths(&plans.wrapped, &plans.clipped, budget)
}

/// Reduce columns from `natural` toward `floor` until their total fits
/// `budget`, always taking width from the widest column.
fn shrink_widths(natural: &[usize], floor: &[usize], budget: usize) -> Vec<usize> {
    let mut widths = natural.to_vec();
    let mut total: usize = widths.iter().sum();
    while total > budget {
        let mut widest = None;
        for col in 0..widths.len() {
            if widths[col] <= floor[col] {
                continue;
            }
            if widest.is_none_or(|best| widths[best] < widths[col]) {
                widest = Some(col);
            }
        }
        let Some(col) = widest else { break };
        widths[col] -= 1;
        total -= 1;
    }
    widths
}

/// Column ranges of the table's row-0 groups, in header order.
fn group_ranges(headers: &[Vec<&str>]) -> Vec<std::ops::Range<usize>> {
    let starts: Vec<usize> = header_row_cells(headers, 0)
        .into_iter()
        .filter(|(_, _, label)| !label.is_empty())
        .map(|(start, _, _)| start)
        .collect();
    starts
        .iter()
        .enumerate()
        .map(|(index, &start)| {
            let end = starts.get(index + 1).copied().unwrap_or(headers.len());
            start..end
        })
        .collect()
}

/// Select `columns` out of a table, keeping the original cell borrows.
fn slice_columns<'a>(
    headers: &'a [Vec<&'a str>],
    rows: &'a [Vec<&'a str>],
    columns: &[usize],
) -> (Vec<Vec<&'a str>>, Vec<Vec<&'a str>>) {
    let chunk_headers = columns.iter().map(|&col| headers[col].to_vec()).collect();
    let chunk_rows = rows
        .iter()
        .map(|row| {
            columns
                .iter()
                .map(|&col| row.get(col).copied().unwrap_or(""))
                .collect()
        })
        .collect();
    (chunk_headers, chunk_rows)
}

/// Column sets to print, one per stacked table. A table that fits once its
/// headers wrap stays whole; otherwise its groups are split across tables that
/// repeat the leading label columns, so values keep their digits. A single
/// group that cannot fit is left to the width planner.
fn table_chunks(
    headers: &[Vec<&str>],
    rows: &[Vec<&str>],
    max_width: Option<usize>,
) -> Vec<Vec<usize>> {
    let all: Vec<usize> = (0..headers.len()).collect();
    let Some(max_width) = max_width else {
        return vec![all];
    };
    let plans = width_plans(headers, rows);
    if table_width(&plans.natural) <= max_width || table_width(&plans.wrapped) <= max_width {
        return vec![all];
    }
    let groups = group_ranges(headers);
    if groups.len() < 3 {
        // A label group plus at least two metric groups are needed to split.
        return vec![all];
    }
    let prefix: Vec<usize> = (0..groups[1].start).collect();
    let mut chunks: Vec<Vec<usize>> = Vec::new();
    let mut current = prefix.clone();
    for group in &groups[1..] {
        let mut candidate = current.clone();
        candidate.extend(group.clone());
        let (chunk_headers, chunk_rows) = slice_columns(headers, rows, &candidate);
        let fits = table_width(&width_plans(&chunk_headers, &chunk_rows).wrapped) <= max_width;
        if !fits && current.len() > prefix.len() {
            // Start the next table with this group rather than widening this one.
            let mut next = prefix.clone();
            next.extend(group.clone());
            chunks.push(std::mem::replace(&mut current, next));
        } else {
            current = candidate;
        }
    }
    if current.len() > prefix.len() {
        chunks.push(current);
    }
    if chunks.is_empty() {
        vec![all]
    } else {
        chunks
    }
}

/// Render a boxed ASCII table with merged multi-column group labels (like
/// `Timings | Start | End | Dur`) and right-aligned data rows, matching
/// Python's Rich table layout. Tables wider than the layout budget wrap their
/// headers, clip numeric cells, or stack column groups into several tables.
fn print_table(
    out: &mut impl Write,
    title: &str,
    headers: &[Vec<&str>],
    rows: &[Vec<String>],
    color: bool,
    layout: TableLayout,
) -> io::Result<()> {
    if headers.is_empty() {
        return Ok(());
    }
    let title_line = if color {
        // Icon stays unstyled, matching `Text.assemble(icon, (title, info style))`.
        format!("ℹ {INFO_TITLE}{title}{RESET}")
    } else {
        format!("ℹ {title}")
    };
    writeln!(out, "{title_line}")?;

    // Borrow the data cells once; chunking and width planning only read them.
    let borrowed_rows: Vec<Vec<&str>> = rows
        .iter()
        .map(|row| row.iter().map(String::as_str).collect())
        .collect();
    let chunks = table_chunks(headers, &borrowed_rows, layout.max_width);
    for (index, columns) in chunks.iter().enumerate() {
        if index > 0 {
            // Stacked tables can differ in width; a blank line keeps their
            // borders from reading as one table's double rule.
            writeln!(out)?;
        }
        let (chunk_headers, chunk_rows) = slice_columns(headers, &borrowed_rows, columns);
        let widths = plan_table_widths(&chunk_headers, &chunk_rows, layout.max_width);
        write_table_body(out, &chunk_headers, &chunk_rows, &widths, color)?;
    }
    Ok(())
}

/// One table: dividers, wrapped header rows, and data rows clipped to their
/// column width, matching Python's table layout. Stacked tables each get their
/// own bottom border, since they can be different widths.
fn write_table_body(
    out: &mut impl Write,
    headers: &[Vec<&str>],
    rows: &[Vec<&str>],
    widths: &[usize],
    color: bool,
) -> io::Result<()> {
    write_divider(out, widths, '=', color)?;
    for row in 0..header_row_count(headers) {
        let cells: Vec<(Vec<String>, usize)> = header_row_cells(headers, row)
            .into_iter()
            .map(|(start, span, label)| {
                let width = span_width(widths, start, span);
                (wrap_cell(label, width), width)
            })
            .collect();
        let lines = cells
            .iter()
            .map(|(lines, _)| lines.len())
            .max()
            .unwrap_or(1);
        for line in 0..lines {
            let mut text = String::from("|");
            for (wrapped, width) in &cells {
                let content = wrapped.get(line).map(String::as_str).unwrap_or("");
                push_padded(&mut text, content, *width, false);
            }
            write_bold_line(out, &text, color)?;
        }
    }
    write_divider(out, widths, '-', color)?;
    for row in rows {
        let mut line = String::from("|");
        for (col, width) in widths.iter().enumerate() {
            let cell = row.get(col).copied().unwrap_or("");
            push_padded(&mut line, &ellipsize(cell, *width), *width, true);
        }
        write_value_line(out, &line, color)?;
    }
    write_divider(out, widths, '=', color)
}

/// Append `content` as a padded cell (one space of gutter on each side).
fn push_padded(line: &mut String, content: &str, width: usize, align_right: bool) {
    let padding = width.saturating_sub(display_width(content));
    line.push(' ');
    if align_right {
        line.extend(std::iter::repeat_n(' ', padding));
    }
    line.push_str(content);
    if !align_right {
        line.extend(std::iter::repeat_n(' ', padding));
    }
    line.push_str(" |");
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
fn print_run_summary(
    out: &mut impl Write,
    benches: &[FlatBench],
    color: bool,
    layout: TableLayout,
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
    print_table(out, "Run Summary Info", &headers, &rows, color, layout)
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
fn print_text_metrics(
    out: &mut impl Write,
    benches: &[FlatBench],
    color: bool,
    layout: TableLayout,
) -> io::Result<()> {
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
        layout,
    )
}

/// `Tool Call Metrics Statistics` table (tool-call token/count distributions).
fn print_tool_call_metrics(
    out: &mut impl Write,
    benches: &[FlatBench],
    color: bool,
    layout: TableLayout,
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
        layout,
    )
}

/// `Request Token Statistics` table; falls back to a mean (`tokens/requests`)
/// when the distribution has no median, e.g. older saved reports.
fn print_request_counts(
    out: &mut impl Write,
    benches: &[FlatBench],
    color: bool,
    layout: TableLayout,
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
        layout,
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
fn print_latency(
    out: &mut impl Write,
    benches: &[FlatBench],
    color: bool,
    layout: TableLayout,
) -> io::Result<()> {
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
        layout,
    )
}

/// `Server Throughput Statistics` table (all requests, not just completed).
fn print_throughput(
    out: &mut impl Write,
    benches: &[FlatBench],
    color: bool,
    layout: TableLayout,
) -> io::Result<()> {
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
        layout,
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
    layout: TableLayout,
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
    print_table(out, "Run Summary Info", &headers, &rows, color, layout)
}

/// `Text Metrics Statistics` table from raw Python-shaped JSON.
///
/// Groups with no observations are omitted, matching Rich's empty-column drop.
fn print_python_text_metrics(
    out: &mut impl Write,
    benches: &[Value],
    color: bool,
    layout: TableLayout,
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
        layout,
    )
}

/// Audio usage and generation tables from raw Python-shaped JSON.
fn print_python_audio_metrics(
    out: &mut impl Write,
    benches: &[Value],
    color: bool,
    layout: TableLayout,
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
            layout,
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
        layout,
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
            layout,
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
    layout: TableLayout,
) -> io::Result<()> {
    let borrowed: Vec<Vec<&str>> = headers
        .iter()
        .map(|header| header.iter().map(String::as_str).collect())
        .collect();
    print_table(out, title, &borrowed, rows, color, layout)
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
    layout: TableLayout,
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
        layout,
    )
}

/// `Request Latency Statistics` table from raw Python-shaped JSON.
fn print_python_latency(
    out: &mut impl Write,
    benches: &[Value],
    color: bool,
    layout: TableLayout,
) -> io::Result<()> {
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
        layout,
    )
}

/// `Server Throughput Statistics` table from raw Python-shaped JSON.
fn print_python_throughput(
    out: &mut impl Write,
    benches: &[Value],
    color: bool,
    layout: TableLayout,
) -> io::Result<()> {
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
        layout,
    )
}

/// `Per-Objective SLO Attainment` table from raw Python-shaped JSON.
fn print_python_slo_attainment(
    out: &mut impl Write,
    benches: &[Value],
    color: bool,
    layout: TableLayout,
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
    print_table(
        out,
        "Per-Objective SLO Attainment",
        &headers,
        &rows,
        color,
        layout,
    )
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
            TableLayout::unbounded(),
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
            TableLayout::unbounded(),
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

    /// A group label spanning columns is spread across them instead of
    /// widening the first column on its own.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn spanning_group_labels_do_not_widen_the_first_column() {
        let headers = vec![
            vec!["Benchmark", "Strategy", ""],
            vec!["Input Characters", "Per Request", "Mdn"],
            vec!["", "", "p95"],
        ];
        let rows = [vec!["concurrent@8".to_string(), "1.0".into(), "2.0".into()]];
        let borrowed: Vec<Vec<&str>> = rows
            .iter()
            .map(|row| row.iter().map(String::as_str).collect())
            .collect();
        let widths = plan_table_widths(&headers, &borrowed, None);
        // The 16-character group label is shared by both value columns, so the
        // first one is not widened to 16 on its own. "Per Request" also spans
        // both columns, so 7 + 6 + 3 divider characters hold it.
        assert_eq!(widths, vec![12, 7, 6]);
        assert_eq!(widths[1] + widths[2] + 3, 16);
    }

    /// A table longer than the width budget wraps its header labels and keeps
    /// every value intact when that is enough to fit.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn narrow_layout_wraps_headers_before_clipping_values() {
        let headers = vec![
            vec!["Benchmark", "Strategy", ""],
            vec!["Input Tokens Statistics", "Per Request", "Mdn"],
            vec!["", "", "p95"],
        ];
        let rows = vec![vec![
            "concurrent@8".to_string(),
            "1812.0".into(),
            "1823.0".into(),
        ]];
        let mut out = Vec::new();
        print_table(
            &mut out,
            "Text Metrics Statistics (Completed Requests)",
            &headers,
            &rows,
            false,
            TableLayout {
                max_width: Some(38),
            },
        )
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        let table_lines: Vec<&str> = text.lines().filter(|line| line.starts_with('|')).collect();
        assert!(
            table_lines.iter().all(|line| line.chars().count() <= 38),
            "table overflowed the width:\n{text}"
        );
        assert!(!text.contains('…'), "values were clipped:\n{text}");
        assert!(text.contains("1812.0"));
        // The group label no longer fits one line, so it wraps at the space.
        assert!(
            text.contains("Statistics"),
            "label was not wrapped:\n{text}"
        );
    }

    /// A table too wide for its groups to share one table stacks them, repeats
    /// the label column, and keeps every value intact.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn wide_tables_stack_column_groups_to_fit() {
        let group_headers = |label: &'static str| {
            vec![
                vec![label, "Per Request", "Mdn"],
                vec!["", "", "p95"],
                vec!["", "Per Second", "Mdn"],
                vec!["", "", "Mean"],
            ]
        };
        let mut headers = vec![vec!["Benchmark", "Strategy", ""]];
        headers.extend(group_headers("Input Tokens"));
        headers.extend(group_headers("Output Tokens"));
        let rows = vec![vec![
            "concurrent@8".to_string(),
            "1812.0".into(),
            "1823.0".into(),
            "2696.8".into(),
            "648645.7".into(),
            "128.0".into(),
            "128.0".into(),
            "4038.8".into(),
            "45823.9".into(),
        ]];
        let mut out = Vec::new();
        print_table(
            &mut out,
            "Text Metrics Statistics (Completed Requests)",
            &headers,
            &rows,
            false,
            TableLayout {
                max_width: Some(70),
            },
        )
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        let table_lines: Vec<&str> = text.lines().filter(|line| line.starts_with('|')).collect();
        assert!(table_lines.iter().all(|line| line.chars().count() <= 70));
        assert_eq!(
            table_lines
                .iter()
                .filter(|line| line.contains("Benchmark"))
                .count(),
            2,
            "groups were not stacked:\n{text}"
        );
        // Each stacked table is closed by its own top and bottom rule.
        assert_eq!(
            table_lines
                .iter()
                .filter(|line| line.starts_with("|==="))
                .count(),
            4,
            "stacked tables are missing a bottom border:\n{text}"
        );
        assert!(!text.contains('…'), "values were clipped:\n{text}");
        assert!(text.contains("648645.7"));
        assert!(text.contains("45823.9"));
        assert_eq!(text.matches("concurrent@8").count(), 2);
    }

    /// A table that cannot be split clips numeric values with `…` so the
    /// remaining columns stay inside the width budget.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn unsplittable_tables_clip_numeric_values_to_fit() {
        let headers = vec![
            vec!["Benchmark", "Strategy", ""],
            vec!["Input Tokens", "Per Request", "Mdn"],
            vec!["", "", "p95"],
        ];
        let rows = vec![vec![
            "concurrent@8".to_string(),
            "2374371.4".into(),
            "12345678.9".into(),
        ]];
        let mut out = Vec::new();
        print_table(
            &mut out,
            "Request Token Statistics (Completed Requests)",
            &headers,
            &rows,
            false,
            TableLayout {
                max_width: Some(40),
            },
        )
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        let table_lines: Vec<&str> = text.lines().filter(|line| line.starts_with('|')).collect();
        assert!(table_lines.iter().all(|line| line.chars().count() <= 40));
        assert!(text.contains('…'), "values were not clipped:\n{text}");
        assert!(text.contains("concurrent@8"), "labels must not be clipped");
    }
}
