//! HTML report renderer.
//!
//! `html_report/template.html`, `report.css`, and `report.js` are the same files
//! as `guidellm.benchmark.outputs.html_report` in the Python package. This module
//! only rebuilds the JSON view those assets already consume (`build_report_view`
//! in Python `outputs/html.py`). When the Python assets change, copy them here;
//! `html_assets_match_python_when_checkout_present` fails if a sibling checkout
//! has drifted.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::{json, Map, Value};

use crate::{strategy_label_from_strategy, ReportError};

const TEMPLATE: &str = include_str!("../html_report/template.html");
const CSS: &str = include_str!("../html_report/report.css");
const JS: &str = include_str!("../html_report/report.js");

const MODALITIES: &[(&str, &[(&str, &str)])] = &[
    (
        "text",
        &[
            ("tokens", "Tokens"),
            ("words", "Words"),
            ("characters", "Characters"),
        ],
    ),
    (
        "image",
        &[
            ("tokens", "Tokens"),
            ("images", "Images"),
            ("pixels", "Pixels"),
            ("bytes", "Bytes"),
        ],
    ),
    (
        "video",
        &[
            ("tokens", "Tokens"),
            ("frames", "Frames"),
            ("seconds", "Seconds"),
            ("bytes", "Bytes"),
        ],
    ),
    (
        "audio",
        &[
            ("tokens", "Tokens"),
            ("samples", "Frames"),
            ("seconds", "Seconds"),
            ("bytes", "Bytes"),
            ("ttfp_ms", "TTFP (ms)"),
            ("rtf", "RTF"),
            ("underrun_seconds", "Underrun (seconds)"),
            ("continuity_ok_rate", "Continuity OK rate (0-1)"),
        ],
    ),
    (
        "tool_call",
        &[
            ("tokens", "Tokens"),
            ("mixed_tokens", "Mixed Tokens"),
            ("count", "Count"),
        ],
    ),
];

/// Rust `StatusMetrics` field names that correspond to Python modality groups.
const RUST_TEXT_ATTRS: &[(&str, &str, &str)] = &[
    (
        "tokens",
        "input_tokens_per_request",
        "output_tokens_per_request",
    ),
    (
        "words",
        "input_words_per_request",
        "output_words_per_request",
    ),
    (
        "characters",
        "input_characters_per_request",
        "output_characters_per_request",
    ),
];

/// Write a self-contained HTML report. A directory path gets `benchmarks.html`.
pub fn write_html_file(report: &Value, path: &Path) -> Result<PathBuf, ReportError> {
    let file_path = if path.as_os_str().is_empty() || path.is_dir() {
        let dir = if path.as_os_str().is_empty() {
            Path::new(".")
        } else {
            path
        };
        dir.join("benchmarks.html")
    } else {
        path.to_path_buf()
    };
    if let Some(parent) = file_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let html = render_html_report(&build_report_view(report));
    std::fs::write(&file_path, html)?;
    Ok(file_path)
}

/// Fill the shared template. Placeholders match Python `render_html_report`.
///
/// All template substitutions happen before the report JSON is inserted, so a
/// user-controlled model/label/message containing a placeholder token is not
/// rewritten inside `window.GUIDELLM_REPORT`.
pub fn render_html_report(view: &Value) -> String {
    let payload = serde_json::to_string(view)
        .unwrap_or_else(|_| "{}".to_string())
        .replace('<', "\\u003c");
    let runs = view.get("runs").and_then(Value::as_array);
    let mut html = TEMPLATE
        .replace("__GUIDELLM_REPORT_CSS__", CSS)
        .replace("__GUIDELLM_REPORT_JS__", JS)
        .replace("__GUIDELLM_WARNINGS__", &build_warnings_html(view))
        .replace(
            "__GUIDELLM_STATIC_TABLE__",
            &static_summary_table(runs.map(|r| r.as_slice()).unwrap_or(&[])),
        );
    for (token, value) in static_text_defaults(view) {
        html = html.replace(token, &value);
    }
    html.replace("__GUIDELLM_REPORT_JSON__", &payload)
}

/// Compact chart/table JSON embedded in the report. Field names match Python.
pub fn build_report_view(report: &Value) -> Value {
    let benchmarks = report
        .get("benchmarks")
        .and_then(Value::as_array)
        .map(|b| b.as_slice())
        .unwrap_or(&[]);
    let runs: Vec<Value> = benchmarks
        .iter()
        .enumerate()
        .map(|(index, bench)| build_run_row(bench, index))
        .collect();
    let peak_index = peak_throughput_index(&runs);
    let peak_run = runs.get(peak_index);

    let mut by_turn = Value::Null;
    let mut turn_note = Value::Null;
    let mut turn_agents = Value::Null;
    let mut turn_samples = Value::Null;
    let mut turn_peak_note = Value::Null;
    if let Some(source) = benchmarks.get(peak_index) {
        if let Some(bundle) = build_metrics_by_turn(source) {
            by_turn = json!(bundle.rows);
            turn_agents = json!(bundle.turn_agents);
            turn_samples = json!(bundle.turn_samples);
            let mut note_parts: Vec<String> = Vec::new();
            if bundle.has_subagents {
                note_parts.push(bundle.default_note);
            }
            if benchmarks.len() > 1 {
                let label = peak_run
                    .and_then(|run| run.get("label"))
                    .and_then(Value::as_str)
                    .unwrap_or("n/a");
                let note = format!(
                    "Peak-throughput run (#{run}: {label}).",
                    run = peak_index + 1
                );
                turn_peak_note = json!(note);
                note_parts.push(note);
            }
            if !note_parts.is_empty() {
                turn_note = json!(note_parts.join(" "));
            }
        }
    }

    let header = build_header(report, &runs, peak_index, !by_turn.is_null());
    let details = build_details(benchmarks, &runs);
    json!({
        "header": header,
        "runs": runs,
        "by_turn": by_turn,
        "turn_note": turn_note,
        "turn_agents": turn_agents,
        "turn_samples": turn_samples,
        "turn_peak_note": turn_peak_note,
        "details": details,
        "warnings": build_warning_cards(benchmarks, &runs),
    })
}

/// Collect warning records shown as cards and stored in the report view.
fn build_warning_cards(benchmarks: &[Value], runs: &[Value]) -> Vec<Value> {
    let mut cards = Vec::new();
    for (index, benchmark) in benchmarks.iter().enumerate() {
        let strategy = benchmark
            .get("config")
            .and_then(|config| config.get("strategy"))
            .map(strategy_label_from_strategy)
            .or_else(|| {
                runs.get(index)
                    .and_then(|run| run.get("label"))
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .unwrap_or_default();
        let Some(warnings) = benchmark.get("warnings").and_then(Value::as_array) else {
            continue;
        };
        for warning in warnings {
            let card = match warning {
                Value::String(message) => json!({
                    "strategy": strategy.clone(),
                    "code": "legacy",
                    "message": message,
                    "observed": 0.0,
                    "operator": "gt",
                    "target": 0.0,
                    "unit": "seconds",
                    "sample_count": 0,
                    "note": "",
                }),
                Value::Object(_) => json!({
                    "strategy": strategy.clone(),
                    "code": warning.get("code").cloned().unwrap_or(Value::Null),
                    "message": warning.get("message").cloned().unwrap_or(Value::Null),
                    "observed": warning.get("observed").cloned().unwrap_or(Value::Null),
                    "operator": warning.get("operator").cloned().unwrap_or(Value::Null),
                    "target": warning.get("target").cloned().unwrap_or(Value::Null),
                    "unit": warning.get("unit").cloned().unwrap_or(Value::Null),
                    "sample_count": warning.get("sample_count").cloned().unwrap_or(Value::Null),
                    "note": warning.get("note").cloned().unwrap_or(Value::Null),
                }),
                _ => continue,
            };
            cards.push(card);
        }
    }
    cards
}

/// Render warning cards for the top of the report.
fn build_warnings_html(view: &Value) -> String {
    let Some(warnings) = view.get("warnings").and_then(Value::as_array) else {
        return String::new();
    };
    if warnings.is_empty() {
        return String::new();
    }
    let show_strategy = view
        .get("header")
        .and_then(|header| header.get("multi_run"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut cards = String::new();
    for warning in warnings {
        let strategy = if show_strategy {
            let label = html_escape(
                warning
                    .get("strategy")
                    .and_then(Value::as_str)
                    .unwrap_or(""),
            );
            format!("<p class=\"warning-card-context\">{label}</p>")
        } else {
            String::new()
        };
        let note = warning.get("note").and_then(Value::as_str).unwrap_or("");
        let note_html = if note.is_empty() {
            String::new()
        } else {
            format!("<p class=\"warning-card-note\">{}</p>", html_escape(note))
        };
        let message = html_escape(warning.get("message").and_then(Value::as_str).unwrap_or(""));
        cards.push_str(
            "<article class=\"warning-card\">\
             <div class=\"warning-card-icon\" aria-hidden=\"true\">⚠</div>\
             <div class=\"warning-card-body\">",
        );
        cards.push_str(&strategy);
        cards.push_str(&format!(
            "<p class=\"warning-card-message\">{message}</p>{note_html}</div></article>"
        ));
    }
    format!("<section class=\"warnings\" aria-label=\"Warnings\">{cards}</section>")
}

/// Top-of-report summary block: model/backend info plus headline numbers
/// (sourced from the peak-throughput run, since a sweep has no single "the"
/// run to summarize).
fn build_header(report: &Value, runs: &[Value], peak_index: usize, has_multi_turn: bool) -> Value {
    let backend = report
        .pointer("/config/spec/backend")
        .cloned()
        .unwrap_or(Value::Null);
    let target = nonempty_str(backend.get("target")).unwrap_or_else(|| "N/A".into());
    let profile = report
        .pointer("/config/spec/profile/kind")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("N/A");
    let timestamps: Vec<f64> = report
        .get("benchmarks")
        .and_then(Value::as_array)
        .map(|benches| {
            benches
                .iter()
                .filter_map(|b| b.get("start_time").and_then(Value::as_f64))
                .collect()
        })
        .unwrap_or_default();
    let timestamp = timestamps
        .iter()
        .copied()
        .reduce(f64::max)
        .and_then(iso_utc);
    json!({
        "model": resolve_report_model(report),
        "target": target,
        "profile": profile,
        "timestamp": timestamp,
        "guidellm_version": nonempty_str(report.pointer("/metadata/guidellm_version")).unwrap_or_else(|| "N/A".into()),
        "peak_index": peak_index,
        "multi_run": runs.len() > 1,
        "has_multi_turn": has_multi_turn,
        "run_count": runs.len(),
    })
}

fn resolve_report_model(report: &Value) -> String {
    if let Some(benches) = report.get("benchmarks").and_then(Value::as_array) {
        for bench in benches {
            if let Some(model) = nonempty_str(bench.pointer("/config/backend/model")) {
                return model;
            }
        }
    }
    if let Some(model) = nonempty_str(report.pointer("/config/spec/backend/model")) {
        return model;
    }
    if let Some(model) = nonempty_str(report.pointer("/config/spec/tokenizer/model")) {
        return model;
    }
    "N/A".into()
}

fn iso_utc(seconds: f64) -> Option<String> {
    let secs = seconds.trunc() as i64;
    let nanos = ((seconds - secs as f64) * 1_000_000_000.0).round() as u32;
    let dt = chrono::DateTime::from_timestamp(secs, nanos)?;
    let formatted = if nanos == 0 {
        dt.format("%Y-%m-%dT%H:%M:%S%:z").to_string()
    } else {
        dt.format("%Y-%m-%dT%H:%M:%S%.6f%:z").to_string()
    };
    Some(formatted)
}

/// One row of the per-strategy summary table/chart data (requests/sec,
/// latency, token throughput, etc.), handling both Rust and Python metric shapes.
fn build_run_row(benchmark: &Value, index: usize) -> Value {
    let metrics = benchmark.get("metrics").unwrap_or(&Value::Null);
    let strategy = benchmark.get("strategy").unwrap_or(&Value::Null);
    let (strategy_name, label, configured_concurrency, configured_request_rate) =
        strategy_display(strategy);
    let python = is_python_metrics(metrics);

    let (successful, incomplete, errored, total) = request_counts(metrics);
    let total = if total > 0.0 {
        total
    } else {
        successful + incomplete + errored
    };
    let error_rate = if total > 0.0 { errored / total } else { 0.0 };

    let req_lat_p95 = latency_percentile(
        metrics,
        "request_latency",
        "request_latency_ms",
        "p95",
        python,
    );
    let req_lat_p99 = latency_percentile(
        metrics,
        "request_latency",
        "request_latency_ms",
        "p99",
        python,
    );

    json!({
        "index": index,
        "strategy": strategy_name,
        "label": label,
        "request_rate": rate_mean(metrics, "requests_per_second", python),
        "concurrency": if python {
            dist_mean(metrics.get("request_concurrency"), "total")
        } else {
            Value::Null
        },
        "configured_concurrency": configured_concurrency,
        "configured_request_rate": configured_request_rate,
        "total_tps": rate_mean(metrics, "tokens_per_second", python),
        "input_tps": if python {
            dist_mean(metrics.get("prompt_tokens_per_second"), "total")
        } else {
            num_or_null(metrics.get("input_tokens_per_second").and_then(Value::as_f64))
        },
        "output_tps": rate_mean(metrics, "output_tokens_per_second", python),
        "request_latency_p95_ms": if python { ms(as_opt_f64(&req_lat_p95)) } else { req_lat_p95 },
        "request_latency_p99_ms": if python { ms(as_opt_f64(&req_lat_p99)) } else { req_lat_p99 },
        "ttft_p95_ms": latency_percentile(metrics, "time_to_first_token_ms", "time_to_first_token_ms", "p95", python),
        "ttft_p99_ms": latency_percentile(metrics, "time_to_first_token_ms", "time_to_first_token_ms", "p99", python),
        "ttfot_p95_ms": latency_percentile(metrics, "time_to_first_output_token_ms", "time_to_first_output_token_ms", "p95", python),
        "ttfot_p99_ms": latency_percentile(metrics, "time_to_first_output_token_ms", "time_to_first_output_token_ms", "p99", python),
        "itl_p95_ms": latency_percentile(metrics, "inter_token_latency_ms", "inter_token_latency_ms", "p95", python),
        "itl_p99_ms": latency_percentile(metrics, "inter_token_latency_ms", "inter_token_latency_ms", "p99", python),
        "tpot_p95_ms": latency_percentile(metrics, "time_per_output_token_ms", "time_per_output_token_ms", "p95", python),
        "tpot_p99_ms": latency_percentile(metrics, "time_per_output_token_ms", "time_per_output_token_ms", "p99", python),
        "prompt_tokens_median": token_stat(metrics, "prompt_token_count", "input_tokens_per_request", true, python),
        "prompt_tokens_p95": token_stat(metrics, "prompt_token_count", "input_tokens_per_request", false, python),
        "output_tokens_median": token_stat(metrics, "output_token_count", "output_tokens_per_request", true, python),
        "output_tokens_p95": token_stat(metrics, "output_token_count", "output_tokens_per_request", false, python),
        "rtt_avg_p95_ms": dist_percentile(metrics.get("avg_round_trip_time_ms"), "p95", "successful"),
        "rtt_avg_p99_ms": dist_percentile(metrics.get("avg_round_trip_time_ms"), "p99", "successful"),
        "rtt_last_p95_ms": dist_percentile(metrics.get("time_to_last_round_trip_ms"), "p95", "successful"),
        "rtt_last_p99_ms": dist_percentile(metrics.get("time_to_last_round_trip_ms"), "p99", "successful"),
        "successful": successful,
        "incomplete": incomplete,
        "errored": errored,
        "total": total,
        "error_rate": error_rate,
    })
}

/// Detect whether `metrics` uses the Python schema's nested dist shape vs the
/// Rust schema's flatter shape, so downstream helpers pick the right paths.
fn is_python_metrics(metrics: &Value) -> bool {
    metrics
        .get("requests_per_second")
        .is_some_and(Value::is_object)
        || metrics.get("request_latency").is_some_and(Value::is_object)
}

fn rate_mean(metrics: &Value, key: &str, python: bool) -> Value {
    let node = metrics.get(key);
    if python {
        dist_mean(node, "total")
    } else {
        num_or_null(node.and_then(Value::as_f64))
    }
}

fn latency_percentile(
    metrics: &Value,
    python_key: &str,
    rust_key: &str,
    name: &str,
    python: bool,
) -> Value {
    if python {
        dist_percentile(metrics.get(python_key), name, "successful")
    } else {
        let dist = metrics.pointer(&format!("/successful/{rust_key}"));
        dist_percentile(dist, name, "successful")
    }
}

fn token_stat(
    metrics: &Value,
    python_key: &str,
    rust_key: &str,
    median: bool,
    python: bool,
) -> Value {
    if python {
        if median {
            dist_median(metrics.get(python_key), "successful")
        } else {
            dist_percentile(metrics.get(python_key), "p95", "successful")
        }
    } else if median {
        dist_median(
            metrics.pointer(&format!("/successful/{rust_key}")),
            "successful",
        )
    } else {
        dist_percentile(
            metrics.pointer(&format!("/successful/{rust_key}")),
            "p95",
            "successful",
        )
    }
}

fn request_counts(metrics: &Value) -> (f64, f64, f64, f64) {
    if let Some(totals) = metrics.get("request_totals").filter(|v| v.is_object()) {
        return (
            status_total(totals, "successful"),
            status_total(totals, "incomplete"),
            status_total(totals, "errored"),
            status_total(totals, "total"),
        );
    }
    (
        metrics
            .pointer("/successful/request_count")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        metrics
            .pointer("/incomplete/request_count")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        metrics
            .pointer("/errored/request_count")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        metrics
            .pointer("/total/request_count")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
    )
}

/// Human-readable `(label, kind, rate_value, concurrency_value)` for a
/// strategy JSON value, used in both the chart axis labels and detail panels.
fn strategy_display(strategy: &Value) -> (String, String, Value, Value) {
    let name = strategy
        .get("type_")
        .or_else(|| strategy.get("kind"))
        .and_then(Value::as_str)
        .unwrap_or("strategy")
        .to_string();
    let streams = strategy.get("streams").and_then(json_f64);
    let users = strategy.get("users").and_then(json_f64);
    let rate = strategy.get("rate").and_then(json_f64);
    let max_concurrency = strategy
        .get("max_concurrency")
        .and_then(json_f64)
        .or_else(|| strategy.get("requests_limit").and_then(json_f64));
    let time_scale = strategy.get("time_scale").and_then(json_f64).unwrap_or(1.0);
    let label = match name.as_str() {
        "synchronous" => "synchronous".into(),
        "concurrent" => format!("concurrent@{}", streams.unwrap_or(0.0) as i64),
        "users" => format!("users@{}", users.unwrap_or(0.0) as i64),
        "throughput" => match max_concurrency {
            Some(n) => format!("throughput@{}", n as i64),
            None => "throughput@unlimited".into(),
        },
        "constant" => format!("constant@{:.2}", rate.unwrap_or(0.0)),
        "poisson" => format!("poisson@{:.2}", rate.unwrap_or(0.0)),
        "trace" => format!("trace@{time_scale:.2}"),
        other => other.to_string(),
    };
    let configured_concurrency = match name.as_str() {
        "synchronous" => json!(1),
        "concurrent" => streams.map(|n| json!(n as i64)).unwrap_or(Value::Null),
        "users" => users.map(|n| json!(n as i64)).unwrap_or(Value::Null),
        "throughput" | "constant" | "poisson" => max_concurrency
            .map(|n| json!(n as i64))
            .unwrap_or(Value::Null),
        _ => Value::Null,
    };
    let configured_rate = match name.as_str() {
        "constant" | "poisson" => rate.map(|n| json!(n)).unwrap_or(Value::Null),
        _ => Value::Null,
    };
    (name, label, configured_concurrency, configured_rate)
}

/// Expanded per-run detail panels (distributions, modality breakdowns,
/// Stable row shapes in the `details` view. `serde_json::Map` is a `BTreeMap`,
/// so `row_value` emits the same key-sorted objects the previous `json!`
/// construction produced.
#[derive(Serialize)]
struct MetricRow {
    strategy: Value,
    input_mean: Value,
    input_p95: Value,
    output_mean: Value,
    output_p95: Value,
}

#[derive(Serialize)]
struct MetricSection<'a> {
    key: &'a str,
    label: &'a str,
    rows: Vec<MetricRow>,
}

#[derive(Serialize)]
struct AudioSummaryRow {
    strategy: Value,
    generated_audio_s: Option<f64>,
    measurement_duration_s: Option<Value>,
    audio_throughput: Option<f64>,
    aggregate_rtf: Option<f64>,
}

#[derive(Serialize)]
struct ExtraLatencyRow {
    strategy: Value,
    tpot_p95_ms: Value,
    tpot_p99_ms: Value,
    ttfot_p95_ms: Value,
    ttfot_p99_ms: Value,
}

#[derive(Serialize)]
struct RequestSizeRow {
    strategy: Value,
    prompt_tokens_median: Value,
    prompt_tokens_p95: Value,
    output_tokens_median: Value,
    output_tokens_p95: Value,
}

#[derive(Serialize)]
struct RttRow {
    strategy: Value,
    avg_p95_ms: Value,
    avg_p99_ms: Value,
    last_p95_ms: Value,
    last_p99_ms: Value,
}

#[derive(Serialize)]
struct DetailsView {
    benchmark_count: usize,
    extra_latency_rows: Vec<ExtraLatencyRow>,
    modality_sections: Map<String, Value>,
    request_size_rows: Vec<RequestSizeRow>,
    rtt_rows: Vec<RttRow>,
    show_rtt: bool,
    show_ttfot: bool,
}

fn row_value<T: Serialize>(row: T) -> Value {
    serde_json::to_value(row).unwrap_or(Value::Null)
}

/// Cloned object field, or JSON `null` when it is absent.
fn field_or_null(value: &Value, key: &str) -> Value {
    value.get(key).cloned().unwrap_or(Value::Null)
}

/// Build the `runs[].details` view consumed by the vendored `report.js`.
///
/// Groups metrics by modality and appends audio/summary sections. Keep the
/// shape in sync with the Python HTML assets; the JS reads these field names
/// directly.
fn build_details(benchmarks: &[Value], runs: &[Value]) -> Value {
    let show_ttfot = runs.iter().any(|run| {
        ttfot_differs(
            run.get("ttft_p95_ms").and_then(Value::as_f64),
            run.get("ttfot_p95_ms").and_then(Value::as_f64),
        ) || ttfot_differs(
            run.get("ttft_p99_ms").and_then(Value::as_f64),
            run.get("ttfot_p99_ms").and_then(Value::as_f64),
        )
    });
    let show_rtt = runs.iter().any(|run| {
        run.get("rtt_avg_p95_ms")
            .and_then(Value::as_f64)
            .unwrap_or(0.0)
            > 0.0
            || run
                .get("rtt_last_p95_ms")
                .and_then(Value::as_f64)
                .unwrap_or(0.0)
                > 0.0
    });

    let mut modality_sections = Map::new();
    for (modality, groups) in MODALITIES {
        let mut metrics_out: Vec<MetricSection> = Vec::new();
        for (attr, label) in *groups {
            let mut metric_rows = Vec::new();
            for (index, benchmark) in benchmarks.iter().enumerate() {
                let run = runs.get(index);
                let stats = modality_attr(
                    benchmark.get("metrics").unwrap_or(&Value::Null),
                    modality,
                    attr,
                );
                let input = stats.get("input").cloned().unwrap_or(Value::Null);
                let output = stats.get("output").cloned().unwrap_or(Value::Null);
                let input_mean = field_or_null(&input, "mean");
                let input_p95 = field_or_null(&input, "p95");
                let output_mean = field_or_null(&output, "mean");
                let output_p95 = field_or_null(&output, "p95");
                let values = [&input_mean, &input_p95, &output_mean, &output_p95];
                let all_null = values.iter().all(|v| v.is_null());
                let all_zero = values
                    .iter()
                    .all(|v| v.is_null() || v.as_f64() == Some(0.0));
                if all_null || (*modality != "audio" && all_zero) {
                    continue;
                }
                let strategy = run.map(run_label).unwrap_or(Value::Null);
                metric_rows.push(MetricRow {
                    strategy,
                    input_mean,
                    input_p95,
                    output_mean,
                    output_p95,
                });
            }
            if !metric_rows.is_empty() {
                metrics_out.push(MetricSection {
                    key: attr,
                    label,
                    rows: metric_rows,
                });
            }
        }
        if !metrics_out.is_empty() || *modality == "audio" {
            let mut section = json!({
                "label": title_modality(modality),
                "metrics": metrics_out,
            });
            if *modality == "audio" {
                let summary_rows: Vec<AudioSummaryRow> = benchmarks
                    .iter()
                    .enumerate()
                    .filter_map(|(index, benchmark)| {
                        let run = runs.get(index);
                        let audio = benchmark
                            .get("metrics")
                            .and_then(|metrics| metrics.get("audio"))?;
                        let seconds = audio
                            .pointer("/seconds/output/successful")
                            .filter(|dist| {
                                dist.get("count").and_then(Value::as_u64).unwrap_or(0) > 0
                            })
                            .and_then(|dist| dist.get("total_sum"))
                            .and_then(Value::as_f64);
                        let throughput = audio.get("audio_throughput").and_then(Value::as_f64);
                        let aggregate_rtf = audio.get("aggregate_rtf").and_then(Value::as_f64);
                        if seconds.is_none() && throughput.is_none() && aggregate_rtf.is_none() {
                            return None;
                        }
                        let strategy = run.map(run_label).unwrap_or(Value::Null);
                        Some(AudioSummaryRow {
                            strategy,
                            generated_audio_s: seconds,
                            measurement_duration_s: benchmark.get("duration").cloned(),
                            audio_throughput: throughput,
                            aggregate_rtf,
                        })
                    })
                    .collect();
                if !summary_rows.is_empty() {
                    section["summary_rows"] = row_value(summary_rows);
                }
            }
            if section
                .get("metrics")
                .and_then(Value::as_array)
                .is_some_and(|metrics| !metrics.is_empty())
                || section
                    .get("summary_rows")
                    .and_then(Value::as_array)
                    .is_some_and(|rows| !rows.is_empty())
            {
                modality_sections.insert((*modality).to_string(), section);
            }
        }
    }

    let extra_latency_rows: Vec<ExtraLatencyRow> = runs
        .iter()
        .map(|run| ExtraLatencyRow {
            strategy: run_label(run),
            tpot_p95_ms: field_or_null(run, "tpot_p95_ms"),
            tpot_p99_ms: field_or_null(run, "tpot_p99_ms"),
            ttfot_p95_ms: field_or_null(run, "ttfot_p95_ms"),
            ttfot_p99_ms: field_or_null(run, "ttfot_p99_ms"),
        })
        .collect();
    let request_size_rows: Vec<RequestSizeRow> = runs
        .iter()
        .map(|run| RequestSizeRow {
            strategy: run_label(run),
            prompt_tokens_median: field_or_null(run, "prompt_tokens_median"),
            prompt_tokens_p95: field_or_null(run, "prompt_tokens_p95"),
            output_tokens_median: field_or_null(run, "output_tokens_median"),
            output_tokens_p95: field_or_null(run, "output_tokens_p95"),
        })
        .collect();
    let rtt_rows: Vec<RttRow> = if show_rtt {
        runs.iter()
            .map(|run| RttRow {
                strategy: run_label(run),
                avg_p95_ms: field_or_null(run, "rtt_avg_p95_ms"),
                avg_p99_ms: field_or_null(run, "rtt_avg_p99_ms"),
                last_p95_ms: field_or_null(run, "rtt_last_p95_ms"),
                last_p99_ms: field_or_null(run, "rtt_last_p99_ms"),
            })
            .collect()
    } else {
        Vec::new()
    };

    row_value(DetailsView {
        benchmark_count: benchmarks.len(),
        extra_latency_rows,
        modality_sections,
        request_size_rows,
        rtt_rows,
        show_rtt,
        show_ttfot,
    })
}

/// Dispatch to the Python- or Rust-shaped modality (text/image/audio/video)
/// attribute extractor depending on which metrics schema `metrics` is in.
fn modality_attr(metrics: &Value, modality: &str, attr: &str) -> Map<String, Value> {
    if is_python_metrics(metrics) {
        return python_modality_attr(metrics, modality, attr);
    }
    rust_modality_attr(metrics, modality, attr)
}

fn python_modality_attr(metrics: &Value, modality: &str, attr: &str) -> Map<String, Value> {
    let mut entry = Map::new();
    let metric_obj = metrics.pointer(&format!("/{modality}/{attr}"));
    for side in ["input", "output"] {
        if let Some(side_entry) = side_stats(metric_obj, side, modality) {
            entry.insert(side.to_string(), side_entry);
        }
    }
    entry
}

fn side_stats(metric_obj: Option<&Value>, side: &str, modality: &str) -> Option<Value> {
    let dist = metric_obj?.get(side)?;
    let successful = select_distribution(Some(dist), "successful")?;
    let mean_val = successful.get("mean").and_then(Value::as_f64);
    let p95_val = percentile_from_dist(Some(successful), "p95").as_f64();
    if mean_val.is_none() && p95_val.is_none() {
        return None;
    }
    let count = successful
        .get("count")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    if count <= 0.0 {
        return None;
    }
    // Audio keeps measured zeros; other modalities skip all-zero rows.
    if modality != "audio" && mean_val.unwrap_or(0.0) == 0.0 && p95_val.unwrap_or(0.0) == 0.0 {
        return None;
    }
    Some(json!({
        "mean": mean_val,
        "p95": p95_val,
        "count": count,
    }))
}

fn rust_modality_attr(metrics: &Value, modality: &str, attr: &str) -> Map<String, Value> {
    let mut entry = Map::new();
    if modality == "text" {
        if let Some((_, input_key, output_key)) =
            RUST_TEXT_ATTRS.iter().find(|(name, _, _)| *name == attr)
        {
            push_rust_side(&mut entry, metrics, "input", input_key);
            push_rust_side(&mut entry, metrics, "output", output_key);
        }
        return entry;
    }
    if modality == "tool_call" {
        // Rust stores tool-call samples from output metrics only.
        let dist = metrics.pointer(&format!("/tool_call/{attr}"));
        if let Some(side) = distribution_side(dist) {
            entry.insert("output".into(), side);
        }
    }
    entry
}

fn push_rust_side(entry: &mut Map<String, Value>, metrics: &Value, side: &str, key: &str) {
    let dist = metrics.pointer(&format!("/successful/{key}"));
    if let Some(side_entry) = distribution_side(dist) {
        entry.insert(side.to_string(), side_entry);
    }
}

fn distribution_side(dist: Option<&Value>) -> Option<Value> {
    let dist = dist?;
    let mean_val = dist.get("mean").and_then(Value::as_f64);
    let p95_val = percentile_from_dist(Some(dist), "p95").as_f64();
    if mean_val.is_none() && p95_val.is_none() {
        return None;
    }
    let count = dist.get("count").and_then(json_f64).unwrap_or(0.0);
    if count <= 0.0 && mean_val.unwrap_or(0.0) == 0.0 {
        return None;
    }
    Some(json!({"mean": mean_val, "p95": p95_val, "count": count}))
}

/// Aggregated multi-turn view for one benchmark.
struct TurnMetricsBundle {
    rows: Vec<Value>,
    turn_agents: Vec<Value>,
    turn_samples: Vec<Value>,
    has_subagents: bool,
    default_note: String,
}

/// Aggregate request stats by conversation turn number (for multi-turn DAG
/// benchmarks), so the report can chart how latency/tokens evolve over a
/// conversation. Returns `None` for single-turn benchmarks.
fn build_metrics_by_turn(benchmark: &Value) -> Option<TurnMetricsBundle> {
    let successful = benchmark
        .pointer("/requests/successful")
        .and_then(Value::as_array)?;
    if successful.is_empty() {
        return None;
    }
    let turn_samples: Vec<Value> = successful.iter().map(turn_sample_from_request).collect();
    // Missing turn indexes default to 0 here and in `turn_sample_from_request`,
    // so detection and grouping agree.
    let distinct_turn_indexes = turn_samples
        .iter()
        .map(|s| s.get("turn_index").and_then(Value::as_i64).unwrap_or(0))
        .collect::<std::collections::HashSet<_>>();
    if distinct_turn_indexes.len() <= 1 {
        return None;
    }

    let mut by_agent_count: BTreeMap<String, (Value, i64)> = BTreeMap::new();
    for sample in &turn_samples {
        let id = sample.get("agent_id").cloned().unwrap_or(Value::Null);
        let key = agent_key(&id);
        by_agent_count.entry(key).or_insert((id, 0)).1 += 1;
    }
    let mut turn_agents: Vec<(Value, String, i64, bool)> = by_agent_count
        .into_values()
        .map(|(id, count)| {
            let label = agent_display_label(&id);
            let sub = is_subagent(&id);
            (id, label, count, sub)
        })
        .collect();
    turn_agents.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
    let has_subagents = turn_agents.iter().any(|a| a.3);
    let has_parents = turn_agents.iter().any(|a| !a.3);
    let total_successful = successful.len();
    // Filter by borrowed samples so the parent-only branch does not clone the
    // request views it still needs for the bundle below.
    let (rows, default_note) = if has_subagents && has_parents {
        let is_parent =
            |sample: &&Value| !is_subagent(sample.get("agent_id").unwrap_or(&Value::Null));
        let rows = aggregate_turn_rows(turn_samples.iter().filter(is_parent));
        let parents = turn_samples.iter().filter(is_parent).count();
        let note =
            format!("Turn curves use parent agents only ({parents}/{total_successful} requests).");
        (rows, note)
    } else {
        let note = format!(
            "Turn curves use all requests ({total_successful}/{total_successful} requests)."
        );
        (aggregate_turn_rows(turn_samples.iter()), note)
    };
    let agents: Vec<Value> = turn_agents
        .into_iter()
        .map(|(id, label, count, is_subagent)| {
            json!({
                "id": id,
                "label": label,
                "count": count,
                "is_subagent": is_subagent,
            })
        })
        .collect();
    Some(TurnMetricsBundle {
        rows,
        turn_agents: agents,
        turn_samples,
        has_subagents,
        default_note,
    })
}

fn turn_sample_from_request(req: &Value) -> Value {
    json!({
        "turn_index": req.pointer("/info/turn_index").and_then(Value::as_i64).unwrap_or(0),
        "agent_id": req.pointer("/info/agent_id").cloned().unwrap_or(Value::Null),
        "latency_ms": req.get("request_latency").and_then(Value::as_f64).map(|s| s * 1000.0),
        "ttft_ms": req.get("time_to_first_token_ms").and_then(Value::as_f64),
        "itl_ms": req.get("inter_token_latency_ms").and_then(Value::as_f64),
        "prompt_tokens": req.get("prompt_tokens").and_then(json_f64),
        "history_len": req.pointer("/info/history_len").and_then(json_f64).unwrap_or(0.0),
    })
}

/// Group per-request turn samples by turn index and compute median/percentile
/// stats within each group for [`build_metrics_by_turn`].
fn aggregate_turn_rows<'a>(samples: impl Iterator<Item = &'a Value>) -> Vec<Value> {
    let mut buckets: BTreeMap<i64, Vec<&Value>> = BTreeMap::new();
    for sample in samples {
        let index = sample
            .get("turn_index")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        buckets.entry(index).or_default().push(sample);
    }
    buckets
        .into_iter()
        .map(|(turn_index, group)| {
            // Sort each metric once, then reuse the ordering for every median
            // and empirical percentile in this turn group.
            let mut latencies = nums(&group, "latency_ms");
            let mut ttfts = nums(&group, "ttft_ms");
            let mut itls = nums(&group, "itl_ms");
            let mut prompt_tokens = nums(&group, "prompt_tokens");
            let mut history = nums(&group, "history_len");
            for values in [
                &mut latencies,
                &mut ttfts,
                &mut itls,
                &mut prompt_tokens,
                &mut history,
            ] {
                values.sort_by(f64::total_cmp);
            }
            json!({
                "turn_index": turn_index,
                "count": group.len(),
                "history_len_median": median_sorted(&history),
                "prompt_tokens_median": median_sorted(&prompt_tokens),
                "prompt_tokens_p95": empirical_percentile_sorted(&prompt_tokens, 0.95),
                "request_latency_p95_ms": empirical_percentile_sorted(&latencies, 0.95),
                "request_latency_p99_ms": empirical_percentile_sorted(&latencies, 0.99),
                "ttft_p95_ms": empirical_percentile_sorted(&ttfts, 0.95),
                "ttft_p99_ms": empirical_percentile_sorted(&ttfts, 0.99),
                "itl_p95_ms": empirical_percentile_sorted(&itls, 0.95),
                "itl_p99_ms": empirical_percentile_sorted(&itls, 0.99),
            })
        })
        .collect()
}

fn nums(group: &[&Value], key: &str) -> Vec<f64> {
    group
        .iter()
        .filter_map(|s| s.get(key).and_then(Value::as_f64))
        .filter(|v| v.is_finite())
        .collect()
}

/// Empirical CDF percentile over an already-sorted slice, matching Python
/// `Percentiles.from_pdf` (`searchsorted` left).
fn empirical_percentile_sorted(sorted: &[f64], quantile: f64) -> Value {
    if sorted.is_empty() {
        return Value::Null;
    }
    let n = sorted.len() as f64;
    let mut cdf = 0.0;
    for value in sorted {
        cdf += 1.0 / n;
        if cdf + f64::EPSILON >= quantile {
            return json!(value);
        }
    }
    Value::Null
}

/// Median of an already-sorted slice.
fn median_sorted(sorted: &[f64]) -> Value {
    if sorted.is_empty() {
        return Value::Null;
    }
    let mid = sorted.len() / 2;
    let median = if sorted.len().is_multiple_of(2) {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    } else {
        sorted[mid]
    };
    json!(median)
}

fn agent_key(id: &Value) -> String {
    match id.as_str() {
        None => "\0".into(),
        Some("default") => "\0default".into(),
        Some(other) => other.to_string(),
    }
}

fn agent_display_label(id: &Value) -> String {
    match id.as_str() {
        None | Some("default") => "default".into(),
        Some(other) => other.to_string(),
    }
}

fn is_subagent(id: &Value) -> bool {
    !matches!(id.as_str(), None | Some("default")) && !id.is_null()
}

/// Index of the run with the highest requests/sec, used to pick the "headline"
/// run for the report's summary header.
fn peak_throughput_index(runs: &[Value]) -> usize {
    let mut best_index = 0;
    let mut best_tps = f64::NEG_INFINITY;
    for (index, run) in runs.iter().enumerate() {
        let value = run
            .get("total_tps")
            .and_then(Value::as_f64)
            .unwrap_or(f64::NEG_INFINITY);
        if value > best_tps {
            best_tps = value;
            best_index = index;
        }
    }
    best_index
}

fn select_distribution<'a>(metric: Option<&'a Value>, status: &str) -> Option<&'a Value> {
    let metric = metric?;
    if metric.get("mean").is_some() || metric.get("percentiles").is_some() {
        return Some(metric);
    }
    metric.get(status).filter(|v| !v.is_null())
}

fn dist_mean(metric: Option<&Value>, status: &str) -> Value {
    num_or_null(
        select_distribution(metric, status)
            .and_then(|d| d.get("mean"))
            .and_then(Value::as_f64),
    )
}

fn dist_median(metric: Option<&Value>, status: &str) -> Value {
    num_or_null(
        select_distribution(metric, status)
            .and_then(|d| d.get("median"))
            .and_then(Value::as_f64),
    )
}

fn dist_percentile(metric: Option<&Value>, name: &str, status: &str) -> Value {
    percentile_from_dist(select_distribution(metric, status), name)
}

fn percentile_from_dist(distribution: Option<&Value>, name: &str) -> Value {
    let Some(distribution) = distribution else {
        return Value::Null;
    };
    let percentiles = distribution.get("percentiles");
    let value = percentiles
        .and_then(|p| p.get(name))
        .or_else(|| percentiles.and_then(|p| p.get(format!("{name}.0"))));
    num_or_null(value.and_then(Value::as_f64))
}

fn status_total(totals: &Value, status: &str) -> f64 {
    totals.get(status).and_then(json_f64).unwrap_or(0.0)
}

fn ms(seconds: Option<f64>) -> Value {
    num_or_null(seconds.map(|s| s * 1000.0))
}

fn ttfot_differs(ttft: Option<f64>, ttfot: Option<f64>) -> bool {
    let (Some(ttft), Some(ttfot)) = (ttft, ttfot) else {
        return false;
    };
    if ttft == 0.0 && ttfot == 0.0 {
        return false;
    }
    // Python math.isclose(..., rel_tol=0.01, abs_tol=0.5).
    (ttft - ttfot).abs() > 0.5_f64.max(0.01 * ttft.abs().max(ttfot.abs()))
}

fn num_or_null(value: Option<f64>) -> Value {
    match value {
        Some(n) if n.is_finite() => json!(n),
        _ => Value::Null,
    }
}

fn as_opt_f64(value: &Value) -> Option<f64> {
    value.as_f64()
}

fn json_f64(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_i64().map(|n| n as f64))
        .or_else(|| value.as_u64().map(|n| n as f64))
}

fn nonempty_str(value: Option<&Value>) -> Option<String> {
    let text = value?.as_str()?.trim();
    if text.is_empty() {
        None
    } else {
        Some(text.to_string())
    }
}

fn title_modality(name: &str) -> String {
    name.split('_')
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                None => String::new(),
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Fallback plain-text/HTML content for the `<noscript>` fallback view, so the
/// report is still somewhat readable with JavaScript disabled.
fn static_text_defaults(view: &Value) -> Vec<(&'static str, String)> {
    let header = view.get("header").unwrap_or(&Value::Null);
    let runs = view
        .get("runs")
        .and_then(Value::as_array)
        .map(|r| r.as_slice())
        .unwrap_or(&[]);
    let peak_index = header
        .get("peak_index")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let run = runs
        .get(peak_index)
        .or_else(|| runs.first())
        .cloned()
        .unwrap_or(Value::Null);
    vec![
        (
            "__GUIDELLM_META_MODEL__",
            html_escape(&text_or(header.get("model"), "N/A")),
        ),
        (
            "__GUIDELLM_META_TARGET__",
            html_escape(&text_or(header.get("target"), "N/A")),
        ),
        (
            "__GUIDELLM_META_PROFILE__",
            html_escape(&text_or(header.get("profile"), "N/A")),
        ),
        (
            "__GUIDELLM_META_TIME__",
            html_escape(&text_or(header.get("timestamp"), "N/A")),
        ),
        (
            "__GUIDELLM_META_VERSION__",
            html_escape(&text_or(header.get("guidellm_version"), "N/A")),
        ),
        (
            "__GUIDELLM_KPI_RPS__",
            html_escape(&fmt_num(run.get("request_rate"))),
        ),
        (
            "__GUIDELLM_KPI_OUT_TPS__",
            html_escape(&fmt_num(run.get("output_tps"))),
        ),
        (
            "__GUIDELLM_KPI_TOTAL_TPS__",
            html_escape(&fmt_num(run.get("total_tps"))),
        ),
        (
            "__GUIDELLM_KPI_LAT_P95__",
            html_escape(&fmt_num(run.get("request_latency_p95_ms"))),
        ),
        (
            "__GUIDELLM_KPI_LAT_P99__",
            html_escape(&fmt_num(run.get("request_latency_p99_ms"))),
        ),
        (
            "__GUIDELLM_KPI_TTFT_P95__",
            html_escape(&fmt_num(run.get("ttft_p95_ms"))),
        ),
        (
            "__GUIDELLM_KPI_TTFT_P99__",
            html_escape(&fmt_num(run.get("ttft_p99_ms"))),
        ),
        (
            "__GUIDELLM_KPI_ITL_P95__",
            html_escape(&fmt_num(run.get("itl_p95_ms"))),
        ),
        (
            "__GUIDELLM_KPI_ITL_P99__",
            html_escape(&fmt_num(run.get("itl_p99_ms"))),
        ),
        (
            "__GUIDELLM_KPI_ERROR__",
            html_escape(&fmt_pct(run.get("error_rate"))),
        ),
    ]
}

fn text_or(value: Option<&Value>, default: &str) -> String {
    value
        .and_then(|v| match v {
            Value::String(s) if !s.is_empty() => Some(s.clone()),
            Value::Number(n) => Some(n.to_string()),
            _ => None,
        })
        .unwrap_or_else(|| default.to_string())
}

fn static_summary_table(runs: &[Value]) -> String {
    if runs.is_empty() {
        return "<p>No benchmark runs in this report.</p>".into();
    }
    let mut rows = String::new();
    for run in runs {
        let label = run
            .get("label")
            .or_else(|| run.get("strategy"))
            .map(|v| text_or(Some(v), "—"))
            .unwrap_or_else(|| "—".into());
        rows.push_str("<tr>");
        for cell in [
            label,
            fmt_num(run.get("request_rate")),
            fmt_num(run.get("total_tps")),
            fmt_pct(run.get("error_rate")),
        ] {
            rows.push_str("<td>");
            rows.push_str(&html_escape(&cell));
            rows.push_str("</td>");
        }
        rows.push_str("</tr>");
    }
    format!(
        "<table><thead><tr><th>Strategy</th><th>Req/s</th><th>Total tok/s</th><th>Error rate</th></tr></thead><tbody>{rows}</tbody></table>"
    )
}

fn fmt_num(value: Option<&Value>) -> String {
    let Some(number) = value.and_then(Value::as_f64) else {
        return "—".into();
    };
    if !number.is_finite() {
        return "—".into();
    }
    let abs_n = number.abs();
    if abs_n >= 100.0 {
        format!("{number:.0}")
    } else if abs_n >= 10.0 {
        format!("{number:.1}")
    } else {
        format!("{number:.2}")
    }
}

fn fmt_pct(value: Option<&Value>) -> String {
    let Some(number) = value.and_then(Value::as_f64) else {
        return "—".into();
    };
    if !number.is_finite() {
        return "—".into();
    }
    format!("{:.2}%", number * 100.0)
}

fn html_escape(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn run_label(run: &Value) -> Value {
    run.get("label")
        .or_else(|| run.get("strategy"))
        .cloned()
        .unwrap_or(Value::Null)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Placeholder-like text inside the JSON payload is not rewritten.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn payload_tokens_are_not_rewritten() {
        let view = serde_json::json!({
            "runs": [{"label": "__GUIDELLM_STATIC_TABLE__"}]
        });
        let html = render_html_report(&view);
        assert!(
            html.contains("__GUIDELLM_STATIC_TABLE__"),
            "placeholder inside the report payload was rewritten"
        );
    }
}
